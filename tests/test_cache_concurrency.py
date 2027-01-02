"""Concurrency, single-flight coalescing, byte-budget, and isolation tests for the structure cache."""
from __future__ import annotations

import json
import threading
from unittest.mock import patch

import pytest

from model_structure_viewer import service
from model_structure_viewer.schemas import ModelStructure, StructureRequest
from model_structure_viewer.settings import AppSettings


def _sample_structure(name: str = "demo") -> ModelStructure:
    return ModelStructure(
        summary={"model_type": name, "architecture": "DemoForCausalLM"},
        source={"kind": "uploaded config"},
        graph={
            "version": 2,
            "root_id": "root",
            "nodes": [
                {
                    "id": "root",
                    "canonical_id": "model",
                    "module_id": "model",
                    "parent_id": None,
                    "order": 0,
                    "name": name,
                    "type": "model",
                }
            ],
            "edges": [],
        },
    )


def test_structure_cache_releases_lock_during_deserialization() -> None:
    service.clear_structure_cache()
    try:
        sample = _sample_structure("lock-check")
        entered = threading.Event()
        release = threading.Event()
        orig_validate = ModelStructure.model_validate_json

        @classmethod
        def slow_validate(cls, data, *args, **kwargs):
            entered.set()
            assert release.wait(timeout=2.0), "lock remained held during model_validate_json"
            return orig_validate.__func__(cls, data, *args, **kwargs)

        service._put_cached_structure("k1", sample)
        assert isinstance(service._STRUCTURE_CACHE["k1"], bytes)

        results: list[ModelStructure | None] = []
        ModelStructure.model_validate_json = slow_validate  # type: ignore[method-assign]
        try:
            reader = threading.Thread(target=lambda: results.append(service._get_cached_structure("k1")))
            reader.start()
            assert entered.wait(timeout=2.0)

            # While reader is deserializing k1, another thread must acquire the lock immediately!
            acquired = service._STRUCTURE_CACHE_LOCK.acquire(timeout=0.5)
            try:
                assert acquired, "_STRUCTURE_CACHE_LOCK must not be held during model_validate_json"
            finally:
                if acquired:
                    service._STRUCTURE_CACHE_LOCK.release()
                release.set()
            reader.join(timeout=2.0)
            assert len(results) == 1 and results[0] is not None
            # Mutating returned copy must not affect cached immutable bytes.
            results[0].summary["model_type"] = "mutated"
            assert json.loads(service._STRUCTURE_CACHE["k1"])["summary"]["model_type"] == "lock-check"
        finally:
            ModelStructure.model_validate_json = orig_validate  # type: ignore[method-assign]
    finally:
        service.clear_structure_cache()


def test_put_cached_structure_respects_disable_during_insert(monkeypatch) -> None:
    service.clear_structure_cache()
    try:
        sample = _sample_structure("disabled-race")
        monkeypatch.setenv("MSV_STRUCTURE_CACHE_SIZE", "0")
        out = service._put_cached_structure("k-disabled", sample)
        assert out is sample
        assert len(service._STRUCTURE_CACHE) == 0
    finally:
        service.clear_structure_cache()


def test_structure_cache_enforces_byte_budget_and_serves_zero_copy_json(monkeypatch) -> None:
    service.clear_structure_cache()
    try:
        s1 = _sample_structure("entry-1")
        s2 = _sample_structure("entry-2")
        single_size = len(s1.model_dump_json().encode("utf-8"))
        # Budget fits one entry but not two -> inserting k2 evicts k1 by byte budget
        monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", str(single_size + 32))
        service._put_cached_structure("k1", s1)
        assert "k1" in service._STRUCTURE_CACHE
        service._put_cached_structure("k2", s2)
        assert "k1" not in service._STRUCTURE_CACHE
        assert "k2" in service._STRUCTURE_CACHE

        # Zero-copy JSON cache hit serves exact UTF-8 bytes
        cached_bytes = service._get_cached_structure_json("k2")
        assert cached_bytes is not None
        assert json.loads(cached_bytes)["summary"]["model_type"] == "entry-2"

        # Invalid env value falls back to default budget cleanly
        monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", "not-a-number")
        assert service._structure_cache_max_bytes() == service._DEFAULT_STRUCTURE_CACHE_MAX_BYTES

        # build_structure_json_response populates cache on miss and serves cached bytes on hit
        service.clear_structure_cache()
        req = StructureRequest(source="config", config_json={"model_type": "demo"})
        with patch.object(service, "_build_layered_structure", return_value=s1) as build_mock:
            first = service.build_structure_json_response(req, AppSettings())
            second = service.build_structure_json_response(req, AppSettings())
            assert build_mock.call_count == 1
            assert first == second
    finally:
        service.clear_structure_cache()


def test_single_flight_coalesces_concurrent_misses_and_propagates_errors() -> None:
    service.clear_structure_cache()
    try:
        req = StructureRequest(source="config", config_json={"model_type": "single-flight"})
        sample = _sample_structure("single-flight")
        started = threading.Event()
        release = threading.Event()
        call_count = 0

        def slow_build(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            started.set()
            assert release.wait(timeout=2.0)
            return sample

        results: list[object] = [None, None, None]
        with patch.object(service, "_build_layered_structure", side_effect=slow_build):
            t0 = threading.Thread(target=lambda: results.__setitem__(0, service.build_structure_json_response(req, AppSettings())))
            t1 = threading.Thread(target=lambda: results.__setitem__(1, service.build_structure_response(req, AppSettings())))
            t2 = threading.Thread(target=lambda: results.__setitem__(2, service.build_structure_json_response(req, AppSettings())))
            t0.start()
            assert started.wait(timeout=2.0)
            t1.start()
            t2.start()
            # Give followers a moment to block on the in-flight event before releasing.
            threading.Event().wait(0.05)
            release.set()
            for thread in (t0, t1, t2):
                thread.join(timeout=2.0)

        assert call_count == 1
        assert isinstance(results[0], bytes)
        assert isinstance(results[1], ModelStructure)
        assert results[0] == results[2]
        assert results[1].summary["model_type"] == "single-flight"

        # Error propagation to all waiting callers without leaking in-flight entries
        service.clear_structure_cache()
        err_started = threading.Event()
        err_release = threading.Event()
        errors: list[BaseException] = []

        def failing_build(*_args, **_kwargs):
            err_started.set()
            assert err_release.wait(timeout=2.0)
            raise RuntimeError("boom-single-flight")

        def run_expect_error() -> None:
            try:
                service.build_structure_json_response(req, AppSettings())
            except RuntimeError as exc:
                errors.append(exc)

        with patch.object(service, "_build_layered_structure", side_effect=failing_build):
            e0 = threading.Thread(target=run_expect_error)
            e1 = threading.Thread(target=run_expect_error)
            e0.start()
            assert err_started.wait(timeout=2.0)
            e1.start()
            threading.Event().wait(0.05)
            err_release.set()
            e0.join(timeout=2.0)
            e1.join(timeout=2.0)

        assert len(errors) == 2
        assert len(service._IN_FLIGHT_BUILDS) == 0
    finally:
        service.clear_structure_cache()
