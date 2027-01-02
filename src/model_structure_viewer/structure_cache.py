"""Bounded UTF-8 byte cache with single-flight coalescing and generation isolation."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Callable

from pydantic import TypeAdapter

from .schemas import ModelStructure

DEFAULT_STRUCTURE_CACHE_SIZE = 8
DEFAULT_STRUCTURE_CACHE_MAX_BYTES = 64 * 1024 * 1024

_MODEL_STRUCTURE_ADAPTER: TypeAdapter[ModelStructure] = TypeAdapter(ModelStructure)


def serialize_model_structure(structure: ModelStructure) -> bytes:
    """Serialize ``ModelStructure`` directly to UTF-8 JSON bytes via cached TypeAdapter."""
    return _MODEL_STRUCTURE_ADAPTER.dump_json(structure)


def structure_cache_size() -> int:
    raw = os.environ.get("MSV_STRUCTURE_CACHE_SIZE")
    if raw is None:
        return DEFAULT_STRUCTURE_CACHE_SIZE
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_STRUCTURE_CACHE_SIZE


def structure_cache_max_bytes() -> int:
    raw = os.environ.get("MSV_STRUCTURE_CACHE_MAX_BYTES")
    if raw is None:
        return DEFAULT_STRUCTURE_CACHE_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_STRUCTURE_CACHE_MAX_BYTES


class _InFlightBuild:
    """Single-flight coordinator tagged with its cache generation."""

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self.done = threading.Event()
        self.json_bytes: bytes = b""
        self.error: BaseException | None = None


class StructureByteCache:
    """Thread-safe LRU byte cache with generation-isolated clear and single-flight misses."""

    def __init__(self) -> None:
        self.entries: OrderedDict[str, bytes] = OrderedDict()
        self.in_flight: dict[str, _InFlightBuild] = {}
        self.lock = threading.Lock()
        self.total_bytes = 0
        self.generation = 0

    def clear(self) -> None:
        """Clear cached entries and advance generation so stale in-flight builds cannot write back."""
        with self.lock:
            self.generation += 1
            self.entries.clear()
            self.in_flight.clear()
            self.total_bytes = 0

    def _lookup_locked(self, cache_key: str) -> bytes | None:
        if not structure_cache_size() or not structure_cache_max_bytes():
            return None
        entry = self.entries.get(cache_key)
        if entry is None:
            return None
        self.entries.move_to_end(cache_key)
        return entry

    def get_json(self, cache_key: str) -> bytes | None:
        """Return cached immutable UTF-8 JSON bytes or ``None``."""
        with self.lock:
            return self._lookup_locked(cache_key)

    def get_model(self, cache_key: str) -> ModelStructure | None:
        """Return a fresh ``ModelStructure`` deserialized outside the cache lock."""
        json_bytes = self.get_json(cache_key)
        if json_bytes is None:
            return None
        return ModelStructure.model_validate_json(json_bytes)

    def put_entry(
        self,
        cache_key: str,
        structure: ModelStructure,
        *,
        expected_generation: int | None = None,
    ) -> tuple[ModelStructure, bytes]:
        """Serialize and store ``structure`` unless disabled, oversized, or from an older generation."""
        limit = structure_cache_size()
        max_bytes = structure_cache_max_bytes()
        json_bytes = serialize_model_structure(structure)
        if limit <= 0 or max_bytes <= 0 or len(json_bytes) > max_bytes:
            return structure, json_bytes
        with self.lock:
            if expected_generation is not None and self.generation != expected_generation:
                return structure, json_bytes
            current_limit = structure_cache_size()
            current_max_bytes = structure_cache_max_bytes()
            if current_limit <= 0 or current_max_bytes <= 0 or len(json_bytes) > current_max_bytes:
                return structure, json_bytes
            previous = self.entries.pop(cache_key, None)
            if previous is not None:
                self.total_bytes -= len(previous)
            self.entries[cache_key] = json_bytes
            self.total_bytes += len(json_bytes)
            self.entries.move_to_end(cache_key)
            while len(self.entries) > current_limit or self.total_bytes > current_max_bytes:
                _, evicted = self.entries.popitem(last=False)
                self.total_bytes -= len(evicted)
        return structure, json_bytes

    def build_or_join(
        self,
        cache_key: str,
        builder: Callable[[], ModelStructure],
    ) -> tuple[ModelStructure | None, bytes]:
        """Return cached bytes, join a same-generation in-flight build, or run ``builder`` once."""
        is_owner = False
        with self.lock:
            cached = self._lookup_locked(cache_key)
            if cached is not None:
                return None, cached
            flight = self.in_flight.get(cache_key)
            if flight is None:
                flight = _InFlightBuild(self.generation)
                self.in_flight[cache_key] = flight
                is_owner = True

        if not is_owner:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return None, flight.json_bytes

        try:
            structure = builder()
            _, json_bytes = self.put_entry(
                cache_key,
                structure,
                expected_generation=flight.generation,
            )
            flight.json_bytes = json_bytes
            return structure, json_bytes
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self.lock:
                if self.in_flight.get(cache_key) is flight:
                    self.in_flight.pop(cache_key, None)
            flight.done.set()
