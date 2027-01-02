"""Unit tests for generation-isolated StructureByteCache and TypeAdapter JSON serialization."""
from __future__ import annotations

import json
import threading

from model_structure_viewer.schemas import ModelStructure
from model_structure_viewer.structure_cache import (
    DEFAULT_STRUCTURE_CACHE_MAX_BYTES,
    DEFAULT_STRUCTURE_CACHE_SIZE,
    StructureByteCache,
    serialize_model_structure,
    structure_cache_max_bytes,
    structure_cache_size,
)


def _model(tag: str) -> ModelStructure:
    return ModelStructure(
        summary={"tag": tag, "note": "中文-unicode-🚀", "optional": None},
        source={"kind": "test", "revision": None},
        graph={"version": 2, "root_id": "root", "nodes": [{"id": "root", "name": tag}], "edges": []},
    )


def test_serialize_model_structure_matches_model_dump_json_byte_for_byte() -> None:
    sample = _model("parity-check")
    expected = sample.model_dump_json().encode("utf-8")
    actual = serialize_model_structure(sample)
    assert isinstance(actual, bytes)
    assert actual == expected
    assert json.loads(actual)["summary"]["note"] == "中文-unicode-🚀"
    assert json.loads(actual)["summary"]["optional"] is None


def test_clear_advances_generation_and_blocks_stale_inflight_writeback() -> None:
    cache = StructureByteCache()
    started = threading.Event()
    release = threading.Event()
    old_model = _model("old")
    new_model = _model("new")

    def slow_old():
        started.set()
        assert release.wait(timeout=2.0)
        return old_model

    holder: list[bytes] = []
    worker = threading.Thread(target=lambda: holder.append(cache.build_or_join("same", slow_old)[1]))
    worker.start()
    assert started.wait(timeout=2.0)

    # Clear while build is in flight: generation increments and in_flight map resets
    cache.clear()
    assert len(cache.entries) == 0
    assert len(cache.in_flight) == 0

    release.set()
    worker.join(timeout=2.0)
    # Original caller still receives its bytes, but stale build did NOT poison the cleared cache
    assert json.loads(holder[0])["summary"]["tag"] == "old"
    assert len(cache.entries) == 0

    # Subsequent request builds and caches the new generation cleanly
    _, fresh_bytes = cache.build_or_join("same", lambda: new_model)
    assert json.loads(fresh_bytes)["summary"]["tag"] == "new"
    assert len(cache.entries) == 1
    assert cache.get_model("same").summary["tag"] == "new"


def test_structure_cache_env_parsers_and_edge_cases(monkeypatch) -> None:
    monkeypatch.delenv("MSV_STRUCTURE_CACHE_SIZE", raising=False)
    monkeypatch.delenv("MSV_STRUCTURE_CACHE_MAX_BYTES", raising=False)
    assert structure_cache_size() == DEFAULT_STRUCTURE_CACHE_SIZE
    assert structure_cache_max_bytes() == DEFAULT_STRUCTURE_CACHE_MAX_BYTES

    monkeypatch.setenv("MSV_STRUCTURE_CACHE_SIZE", "bad")
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", "bad")
    assert structure_cache_size() == DEFAULT_STRUCTURE_CACHE_SIZE
    assert structure_cache_max_bytes() == DEFAULT_STRUCTURE_CACHE_MAX_BYTES

    cache = StructureByteCache()
    m1 = _model("one")
    m2 = _model("two")
    assert cache.get_model("missing") is None

    # Overwriting same key updates total_bytes cleanly
    cache.put_entry("k", m1)
    size_m1 = cache.total_bytes
    cache.put_entry("k", m2)
    assert cache.total_bytes == len(serialize_model_structure(m2))
    assert size_m1 > 0

    # Oversized entry is skipped without crashing
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", "4")
    _, raw = cache.put_entry("big", m1)
    assert len(raw) > 4
    assert "big" not in cache.entries
    assert cache.get_json("k") is not None

    # Disabling cache via max_bytes=0 bypasses lookup
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", "0")
    assert cache.get_json("k") is None
