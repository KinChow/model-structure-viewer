"""Comprehensive HTTP contract tests covering all 9 routes in api.py."""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_structure_viewer import service
from model_structure_viewer.api import app, get_settings, set_settings
from model_structure_viewer.settings import AppSettings


client = TestClient(app)


class _FakeResponse:
    def __init__(self, body: str):
        self._data = body.encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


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


@pytest.fixture(autouse=True)
def _isolate_api_state(tmp_path):
    original_settings = get_settings()
    service.clear_structure_cache()
    set_settings(AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=False))
    try:
        yield tmp_path
    finally:
        set_settings(original_settings)
        service.clear_structure_cache()


def test_health_and_settings_read_update_isolation(tmp_path):
    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data == {
        "ok": True,
        "model_root": str(tmp_path),
        "hf_endpoint": "https://huggingface.co",
        "cache_policy": "prefer-local",
        "offline": False,
        "auto_fetch_remote_code": False,
    }

    current = client.get("/api/settings")
    assert current.status_code == 200
    assert current.json() == health_data

    # Partial update toggles offline and updates hf_endpoint without clobbering model_root.
    partial = client.post(
        "/api/settings",
        json={"offline": True, "hf_endpoint": "https://hf-mirror.example.com/"},
    )
    assert partial.status_code == 200
    assert partial.json() == {
        "ok": True,
        "model_root": str(tmp_path),
        "hf_endpoint": "https://hf-mirror.example.com",
        "cache_policy": "prefer-local",
        "offline": True,
        "auto_fetch_remote_code": False,
    }

    # Full field update + read-back verification.
    new_root = tmp_path / "custom-models"
    updated = client.post(
        "/api/settings",
        json={
            "model_root": str(new_root),
            "cache_policy": "refresh",
            "auto_fetch_remote_code": True,
        },
    )
    assert updated.status_code == 200
    readback = client.get("/api/settings")
    assert readback.status_code == 200
    assert readback.json() == {
        "ok": True,
        "model_root": str(new_root),
        "hf_endpoint": "https://hf-mirror.example.com",
        "cache_policy": "refresh",
        "offline": True,
        "auto_fetch_remote_code": True,
    }

    invalid = client.post("/api/settings", json={"cache_policy": "invalid-policy"})
    assert invalid.status_code == 422


def test_models_route_empty_vs_populated(tmp_path):
    empty_res = client.get("/api/models")
    assert empty_res.status_code == 200
    assert empty_res.json() == []

    model_dir = tmp_path / "Org" / "TinyBert"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")

    pop_res = client.get("/api/models")
    assert pop_res.status_code == 200
    entries = pop_res.json()
    assert len(entries) == 1
    assert entries[0]["model_id"] == "Org/TinyBert"
    assert entries[0]["load_by"] == "model_id"


def test_local_config_route_all_branches(tmp_path):
    # Missing both model_id and config_path -> 400
    missing_both = client.get("/api/local/config")
    assert missing_both.status_code == 400
    assert "required" in missing_both.json()["detail"].lower()

    # Valid config_path lookup
    standalone = tmp_path / "standalone-config.json"
    standalone.write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")
    by_path = client.get("/api/local/config", params={"config_path": str(standalone)})
    assert by_path.status_code == 200
    assert by_path.json()["source"]["kind"] == "local file"
    assert by_path.json()["config"]["model_type"] == "bert"

    # Missing config_path -> 404
    missing_path = client.get("/api/local/config", params={"config_path": str(tmp_path / "nope.json")})
    assert missing_path.status_code == 404

    # Builtin valid and missing
    builtin_ok = client.get("/api/local/config", params={"source": "builtin", "model_id": "Qwen/Qwen3.5-0.8B"})
    assert builtin_ok.status_code == 200
    assert builtin_ok.json()["source"]["kind"] == "built-in config"

    builtin_missing = client.get("/api/local/config", params={"source": "builtin", "model_id": "NoOrg/NoModel"})
    assert builtin_missing.status_code == 404

    # Local valid and missing
    local_dir = tmp_path / "Org" / "LocalBert"
    local_dir.mkdir(parents=True)
    (local_dir / "config.json").write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")

    local_ok = client.get("/api/local/config", params={"source": "local", "model_id": "Org/LocalBert"})
    assert local_ok.status_code == 200
    assert local_ok.json()["source"]["kind"] == "local cache"

    local_missing = client.get("/api/local/config", params={"source": "local", "model_id": "Org/DoesNotExist"})
    assert local_missing.status_code == 404


def test_hf_search_route_validation_success_and_error_mapping(monkeypatch):
    # Empty query -> 422
    assert client.get("/api/hf/search", params={"q": ""}).status_code == 422
    # ModelScope endpoint rejected -> 400
    ms_res = client.get("/api/hf/search", params={"q": "qwen", "endpoint": "modelscope"})
    assert ms_res.status_code == 400
    assert "ModelScope" in ms_res.json()["detail"]

    # Success via fake HTTP transport
    seen_urls: list[str] = []

    def fake_urlopen(request, timeout=0):
        seen_urls.append(request.full_url)
        return _FakeResponse(
            json.dumps(
                [
                    {
                        "modelId": "Qwen/Qwen3.5-0.8B",
                        "pipeline_tag": "text-generation",
                        "tags": ["transformers"],
                        "downloads": 100,
                        "likes": 10,
                    }
                ]
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ok_res = client.get("/api/hf/search", params={"q": "qwen", "limit": 5})
    assert ok_res.status_code == 200
    assert ok_res.json()[0]["model_id"] == "Qwen/Qwen3.5-0.8B"
    assert seen_urls == ["https://huggingface.co/api/models?search=qwen&limit=5"]

    # Remote HTTP failure -> 502
    def fail_http(request, timeout=0):
        raise urllib.error.HTTPError(request.full_url, 500, "boom", None, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", fail_http)
    remote_err = client.get("/api/hf/search", params={"q": "qwen"})
    assert remote_err.status_code == 502

    # Offline mode -> 400 (ConfigError)
    client.post("/api/settings", json={"offline": True})
    offline_err = client.get("/api/hf/search", params={"q": "qwen"})
    assert offline_err.status_code == 400
    assert "offline" in offline_err.json()["detail"].lower()


def test_hf_config_route_endpoints_revisions_and_error_mapping(monkeypatch):
    seen_urls: list[str] = []

    def fake_urlopen(request, timeout=0):
        seen_urls.append(request.full_url)
        return _FakeResponse(json.dumps({"model_type": "bert", "url": request.full_url}))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # Default huggingface + main
    hf_res = client.get("/api/hf/config", params={"model_id": "Org/Bert"})
    assert hf_res.status_code == 200
    assert seen_urls[-1] == "https://huggingface.co/Org/Bert/resolve/main/config.json"

    # ModelScope defaults "main" -> "master", keeps explicit revision intact.
    ms_default = client.get("/api/hf/config", params={"model_id": "Org/Bert", "endpoint": "modelscope"})
    assert ms_default.status_code == 200
    assert seen_urls[-1] == "https://www.modelscope.cn/models/Org/Bert/resolve/master/config.json"

    ms_custom = client.get(
        "/api/hf/config",
        params={"model_id": "Org/Bert", "endpoint": "modelscope", "revision": "v2.0"},
    )
    assert ms_custom.status_code == 200
    assert seen_urls[-1] == "https://www.modelscope.cn/models/Org/Bert/resolve/v2.0/config.json"

    # Remote error -> 502
    def fail_url(request, timeout=0):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fail_url)
    assert client.get("/api/hf/config", params={"model_id": "Org/Bert"}).status_code == 502

    # Offline mode -> 400
    client.post("/api/settings", json={"offline": True})
    assert client.get("/api/hf/config", params={"model_id": "Org/Bert"}).status_code == 400


def test_structure_route_cache_miss_on_detail_refresh_and_metadata(tmp_path, monkeypatch):
    model_dir = tmp_path / "Org" / "BertCache"
    model_dir.mkdir(parents=True)
    config_path = model_dir / "config.json"
    config_path.write_text(json.dumps(_tiny_bert_config(num_hidden_layers=1)), encoding="utf-8")
    client.post("/api/settings", json={"offline": True})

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

    r1 = client.post("/api/structure", json={"source": "local", "model_id": "Org/BertCache", "detail_level": "compressed"})
    assert r1.status_code == 200
    r2 = client.post("/api/structure", json={"source": "local", "model_id": "Org/BertCache", "detail_level": "compressed"})
    assert r2.status_code == 200
    assert calls["count"] == 1

    # Changing detail_level triggers cache miss.
    r3 = client.post("/api/structure", json={"source": "local", "model_id": "Org/BertCache", "detail_level": "expanded"})
    assert r3.status_code == 200
    assert calls["count"] == 2

    # Refresh policy triggers distinct cache key.
    r4 = client.post(
        "/api/structure",
        json={"source": "local", "model_id": "Org/BertCache", "detail_level": "compressed", "cache_policy": "refresh"},
    )
    assert r4.status_code == 200
    assert calls["count"] == 3

    # Changing metadata in local_dir invalidates cache fingerprint.
    config_path.write_text(json.dumps(_tiny_bert_config(num_hidden_layers=2)), encoding="utf-8")
    os.utime(config_path, (time.time() + 5, time.time() + 5))
    r5 = client.post("/api/structure", json={"source": "local", "model_id": "Org/BertCache", "detail_level": "compressed"})
    assert r5.status_code == 200
    assert r5.json()["summary"]["text_layers"] == 2
    assert calls["count"] == 4

    # Error mapping on /api/structure: missing local model -> 404, hf offline -> 400, remote -> 502.
    not_found = client.post("/api/structure", json={"source": "local", "model_id": "Org/Missing"})
    assert not_found.status_code == 404

    hf_offline = client.post("/api/structure", json={"source": "hf", "model_id": "Org/Missing", "offline": True})
    assert hf_offline.status_code == 400

    def fail_urlopen(request, timeout=0):
        raise urllib.error.HTTPError(request.full_url, 502, "bad gateway", None, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    hf_remote = client.post(
        "/api/structure",
        json={"source": "hf", "model_id": "Org/Missing", "offline": False, "cache_policy": "refresh"},
    )
    assert hf_remote.status_code == 502


def test_verify_route_real_local_worker_and_error_contracts(tmp_path, monkeypatch):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "0")
    model_dir = tmp_path / "Org" / "VerifyBert"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")
    client.post("/api/settings", json={"offline": True})

    # Real subprocess verification with local config (zero network).
    real_res = client.post("/api/verify", json={"source": "local", "model_id": "Org/VerifyBert"})
    assert real_res.status_code == 200
    real_payload = real_res.json()
    assert real_payload["ok"] is True
    assert real_payload["status"] == "passed"
    assert real_payload["strategy"] == "transformers-meta"
    assert real_payload["evidence"]["summary"]["constructed"] is True

    # Worker failure modes via simulated Process on _run_worker_process.
    class _FakeProcess:
        def __init__(self, *, alive_steps, exitcode, write_output, output_path):
            self._alive_steps = list(alive_steps)
            self.exitcode = exitcode
            self._write_output = write_output
            self._output_path = output_path

        def start(self):
            if self._write_output is not None:
                self._output_path.write_text(self._write_output, encoding="utf-8")

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return self._alive_steps.pop(0) if self._alive_steps else False

        def terminate(self):
            return None

        def kill(self):
            return None

    for alive_steps, exitcode, output_text, expected_kind in [
        ([True, True], -9, None, "worker_timeout"),
        ([False], 0, "{corrupt", "worker_failed"),
        ([False], 1, None, "worker_failed"),
    ]:
        class _Ctx:
            def __init__(self, a=alive_steps, e=exitcode, w=output_text):
                self._a, self._e, self._w = a, e, w

            def Process(self, target, args):
                return _FakeProcess(alive_steps=self._a, exitcode=self._e, write_output=self._w, output_path=args[1])

        monkeypatch.setattr(service, "get_context", lambda _method, ctx=_Ctx(): ctx)
        res = client.post("/api/verify", json={"source": "local", "model_id": "Org/VerifyBert"})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is False
        assert body["status"] == "failed"
        assert body["diagnostics"]["failure_kind"] == expected_kind


def test_verify_route_http_errors_and_omitted_graph_contract(tmp_path):
    # Invalid source enum -> 422 validation error
    bad_source = client.post("/api/verify", json={"source": "invalid-source"})
    assert bad_source.status_code == 422

    # Missing config_json for source=config -> 400 ConfigError
    missing_cfg = client.post("/api/verify", json={"source": "config"})
    assert missing_cfg.status_code == 400

    # Non-existent local model -> 404 NotFoundError
    missing_local = client.post("/api/verify", json={"source": "local", "model_id": "Org/DoesNotExist"})
    assert missing_local.status_code == 404

    # Omitted msv_graph returns evidence with explicit note and structurally_consistent=None
    ok_no_graph = client.post("/api/verify", json={"source": "config", "config_json": _tiny_bert_config()})
    assert ok_no_graph.status_code == 200
    body = ok_no_graph.json()
    assert body["ok"] is True
    assert body["evidence"]["diff"]["note"] == "msv_graph not provided"
    assert body["evidence"]["summary"]["structurally_consistent"] is None
