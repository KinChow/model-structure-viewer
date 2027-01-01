"""Offline contract tests for service caching, subprocess workers, and error handling."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from model_structure_viewer import service
from model_structure_viewer.errors import IntrospectionError
from model_structure_viewer.schemas import StructureRequest, VerifyRequest
from model_structure_viewer.settings import AppSettings


def _tiny_bert_config(*, num_hidden_layers: int = 1) -> dict[str, object]:
    return {
        "model_type": "bert",
        "architectures": ["BertModel"],
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "vocab_size": 128,
    }


def _seed_local_bert(tmp_path: Path, model_id: str = "Org/TinyBert", *, num_hidden_layers: int = 1) -> Path:
    model_dir = tmp_path.joinpath(*model_id.split("/"))
    model_dir.mkdir(parents=True, exist_ok=True)
    config_path = model_dir / "config.json"
    config_path.write_text(json.dumps(_tiny_bert_config(num_hidden_layers=num_hidden_layers)), encoding="utf-8")
    return model_dir


@pytest.fixture(autouse=True)
def _reset_service_cache():
    service.clear_structure_cache()
    yield
    service.clear_structure_cache()


def test_service_real_subprocess_structure_and_verify_on_local_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "0")
    _seed_local_bert(tmp_path, "Org/TinyBert")
    settings = AppSettings(model_root=tmp_path, offline=True, auto_fetch_remote_code=False)

    structure = service.build_structure_response(
        StructureRequest(source="local", model_id="Org/TinyBert", detail_level="compressed"),
        settings,
    )
    assert structure.summary["model_type"] == "bert"
    assert structure.summary["text_layers"] == 1
    assert structure.graph.nodes

    verify_res = service.verify_structure_response(
        VerifyRequest(source="local", model_id="Org/TinyBert"),
        settings,
    )
    assert verify_res.ok is True
    assert verify_res.status == "passed"
    assert verify_res.strategy == "transformers-meta"
    assert verify_res.evidence is not None
    assert verify_res.evidence.summary["constructed"] is True
    assert verify_res.evidence.modules


def test_service_cache_differentiates_detail_level_refresh_and_local_metadata(tmp_path, monkeypatch):
    model_dir = _seed_local_bert(tmp_path, "Org/CacheBert")
    (model_dir / "notes.txt").write_text("ignored", encoding="utf-8")
    (model_dir / "subdir").mkdir()
    settings = AppSettings(model_root=tmp_path, offline=True, auto_fetch_remote_code=False)

    calls = {"count": 0}

    def fake_worker(config, **kwargs):
        calls["count"] += 1
        return {
            "ok": True,
            "structure": service.build_model_structure(
                config,
                source=kwargs["source"],
                detail_level=kwargs["detail_level"],
                local_dir=kwargs["local_dir"],
            ).model_dump(mode="json"),
        }

    monkeypatch.setattr(service, "_run_introspection_worker", fake_worker)

    req_compressed = StructureRequest(source="local", model_id="Org/CacheBert", detail_level="compressed")
    first = service.build_structure_response(req_compressed, settings)
    second = service.build_structure_response(req_compressed, settings)
    assert first == second and first is not second
    assert first.summary is not second.summary
    assert second.summary is not service.build_structure_response(req_compressed, settings).summary
    with monkeypatch.context() as disabled:
        disabled.setenv("MSV_STRUCTURE_CACHE_SIZE", "0")
        assert service._get_cached_structure(next(iter(service._STRUCTURE_CACHE))) is None
    assert calls["count"] == 1

    # Different detail_level misses cache.
    req_expanded = StructureRequest(source="local", model_id="Org/CacheBert", detail_level="expanded")
    service.build_structure_response(req_expanded, settings)
    assert calls["count"] == 2

    # Explicit refresh cache_policy creates a distinct cache key.
    req_refresh = StructureRequest(
        source="local",
        model_id="Org/CacheBert",
        detail_level="compressed",
        cache_policy="refresh",
    )
    service.build_structure_response(req_refresh, settings)
    assert calls["count"] == 3

    # Touching a cacheable metadata file invalidates the fingerprint.
    config_file = model_dir / "config.json"
    updated = _tiny_bert_config(num_hidden_layers=2)
    config_file.write_text(json.dumps(updated), encoding="utf-8")
    os.utime(config_file, (time.time() + 5, time.time() + 5))
    res = service.build_structure_response(req_compressed, settings)
    assert res.summary["text_layers"] == 2
    assert calls["count"] == 4


def test_service_cache_lru_eviction_and_zero_disable(monkeypatch):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "1")
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_SIZE", "2")

    calls: list[int] = []
    real_build = service.build_model_structure

    def spy_build(config, **kwargs):
        calls.append(config["num_hidden_layers"])
        return real_build(config, **kwargs)

    monkeypatch.setattr(service, "build_model_structure", spy_build)
    settings = AppSettings(offline=True)

    r1 = StructureRequest(source="config", config_json=_tiny_bert_config(num_hidden_layers=1))
    r2 = StructureRequest(source="config", config_json=_tiny_bert_config(num_hidden_layers=2))
    r3 = StructureRequest(source="config", config_json=_tiny_bert_config(num_hidden_layers=3))

    service.build_structure_response(r1, settings)
    service.build_structure_response(r2, settings)
    # Hit r1 so r2 becomes the least recently used entry.
    service.build_structure_response(r1, settings)
    # Inserting r3 evicts r2, keeping r1 and r3.
    service.build_structure_response(r3, settings)
    service.build_structure_response(r1, settings)
    service.build_structure_response(r2, settings)
    assert calls == [1, 2, 3, 2]

    # Cache size 0 disables caching entirely.
    service.clear_structure_cache()
    calls.clear()
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_SIZE", "0")
    service.build_structure_response(r1, settings)
    service.build_structure_response(r1, settings)
    assert calls == [1, 1]

    # Invalid cache size falls back to default positive limit.
    monkeypatch.setenv("MSV_STRUCTURE_CACHE_SIZE", "not-an-int")
    assert service._structure_cache_size() == service._DEFAULT_STRUCTURE_CACHE_SIZE


def test_service_direct_mode_failure_contracts(monkeypatch):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "1")
    settings = AppSettings(offline=True)

    with pytest.raises(IntrospectionError, match="AutoConfig.for_model failed"):
        service.build_structure_response(
            StructureRequest(
                source="config",
                config_json={"model_type": "unknown_tiny", "architectures": ["UnknownTiny"]},
            ),
            settings,
        )

    def boom(*args, **kwargs):
        raise RuntimeError("verify exploded")

    monkeypatch.setattr(service, "verify_transformers_structure", boom)
    res = service.verify_structure_response(
        VerifyRequest(source="config", model_id="Org/Boom", config_json={"model_type": "bert"}),
        settings,
    )
    assert res.ok is False
    assert res.status == "failed"
    assert res.diagnostics["failure_kind"] == "worker_failed"
    assert res.diagnostics["error_type"] == "RuntimeError"
    assert "verify exploded" in (res.error or "")


def test_service_worker_entrypoints_direct_success_and_error(tmp_path, monkeypatch):
    in_struct = tmp_path / "struct_in.json"
    out_struct = tmp_path / "struct_out.json"
    in_struct.write_text(
        json.dumps({"config": _tiny_bert_config(), "source": {"kind": "test"}, "detail_level": "compressed"}),
        encoding="utf-8",
    )
    service._structure_worker_entrypoint(in_struct, out_struct)
    struct_payload = json.loads(out_struct.read_text(encoding="utf-8"))
    assert struct_payload["ok"] is True
    assert struct_payload["structure"]["summary"]["model_type"] == "bert"

    in_bad = tmp_path / "bad_in.json"
    out_bad = tmp_path / "bad_out.json"
    in_bad.write_text(
        json.dumps({"config": {"model_type": "unknown_x"}, "source": {"kind": "test"}, "detail_level": "compressed"}),
        encoding="utf-8",
    )
    service._structure_worker_entrypoint(in_bad, out_bad)
    bad_payload = json.loads(out_bad.read_text(encoding="utf-8"))
    assert bad_payload["ok"] is False
    assert bad_payload["failure_kind"] == "worker_failed"

    in_verify = tmp_path / "verify_in.json"
    out_verify = tmp_path / "verify_out.json"
    in_verify.write_text(
        json.dumps({"config": _tiny_bert_config(), "source": {"kind": "test", "model_id": "Org/TinyBert"}}),
        encoding="utf-8",
    )
    service._verify_worker_entrypoint(in_verify, out_verify)
    verify_payload = json.loads(out_verify.read_text(encoding="utf-8"))
    assert verify_payload["ok"] is True
    assert verify_payload["status"] == "passed"

    monkeypatch.setattr(
        service,
        "verify_transformers_structure",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad verify")),
    )
    service._verify_worker_entrypoint(in_verify, out_verify)
    verify_err = json.loads(out_verify.read_text(encoding="utf-8"))
    assert verify_err["ok"] is False
    assert verify_err["diagnostics"]["error_type"] == "ValueError"
    assert "bad verify" in verify_err["error"]


class _FakeProcess:
    def __init__(self, *, alive_steps: list[bool], exitcode: int | None, write_output: str | None = None, output_path: Path | None = None):
        self._alive_steps = list(alive_steps)
        self.exitcode = exitcode
        self._write_output = write_output
        self._output_path = output_path
        self.terminated = False
        self.killed = False

    def start(self) -> None:
        if self._write_output is not None and self._output_path is not None:
            self._output_path.write_text(self._write_output, encoding="utf-8")

    def join(self, timeout: float | None = None) -> None:
        return None

    def is_alive(self) -> bool:
        if self._alive_steps:
            return self._alive_steps.pop(0)
        return False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def _patch_spawn(monkeypatch, factory):
    class _Ctx:
        def Process(self, target, args):
            return factory(target, args)

    monkeypatch.setattr(service, "get_context", lambda method: _Ctx())


@pytest.mark.parametrize(
    ("alive_steps", "exitcode", "output_text", "expected_kind", "expected_substr"),
    [
        ([True, False], -15, None, "worker_timeout", "timed out"),
        ([True, True], -9, None, "worker_timeout", "timed out"),
        ([False], 0, "{not-valid-json", "worker_failed", "invalid JSON"),
        ([False], 2, None, "worker_failed", "exited with code 2"),
        ([False], -9, None, "worker_killed", "exited with code -9"),
    ],
)
def test_service_run_worker_process_failure_modes(
    monkeypatch,
    alive_steps,
    exitcode,
    output_text,
    expected_kind,
    expected_substr,
):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "0")
    proc_holder: dict[str, _FakeProcess] = {}

    def factory(target, args):
        proc = _FakeProcess(
            alive_steps=alive_steps,
            exitcode=exitcode,
            write_output=output_text,
            output_path=args[1],
        )
        proc_holder["proc"] = proc
        return proc

    _patch_spawn(monkeypatch, factory)

    verify_res = service.verify_structure_response(
        VerifyRequest(source="config", model_id="Org/Demo", config_json=_tiny_bert_config()),
        AppSettings(offline=True),
    )
    assert verify_res.ok is False
    assert verify_res.status == "failed"
    assert verify_res.diagnostics["failure_kind"] == expected_kind
    assert expected_substr in (verify_res.error or "")
    if expected_kind == "worker_timeout":
        assert proc_holder["proc"].terminated is True
        assert proc_holder["proc"].killed is (alive_steps == [True, True])

    # Same subprocess failures surface as IntrospectionError on build_structure_response.
    _patch_spawn(
        monkeypatch,
        lambda target, args: _FakeProcess(
            alive_steps=alive_steps,
            exitcode=exitcode,
            write_output=output_text,
            output_path=args[1],
        ),
    )
    with pytest.raises(IntrospectionError, match=expected_substr):
        service.build_structure_response(
            StructureRequest(source="config", config_json=_tiny_bert_config()),
            AppSettings(offline=True),
        )


def test_worker_timeout_seconds_and_flush_streams(monkeypatch):
    monkeypatch.delenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", raising=False)
    assert service._worker_timeout_seconds() == service._DEFAULT_WORKER_TIMEOUT_SECONDS

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "0.2")
    assert service._worker_timeout_seconds() == 1.0

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "12.5")
    assert service._worker_timeout_seconds() == 12.5

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "invalid")
    assert service._worker_timeout_seconds() == service._DEFAULT_WORKER_TIMEOUT_SECONDS

    class _BrokenStream:
        def flush(self):
            raise OSError("broken pipe")

    monkeypatch.setattr(sys, "stdout", _BrokenStream())
    service._flush_standard_streams()
