"""Offline contract tests for HuggingFaceClient and resolver transport behavior."""
from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from model_structure_viewer.errors import RemoteError
from model_structure_viewer.resolve import ModelSourceResolver, SourceResolutionError
from model_structure_viewer.resolve.hf_client import HuggingFaceClient
from model_structure_viewer.settings import AppSettings


class _FakeResponse:
    def __init__(self, body: str | bytes):
        self._data = body.encode("utf-8") if isinstance(body, str) else body

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _http_error(url: str, code: int, msg: str = "err") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url=url, code=code, msg=msg, hdrs=None, fp=io.BytesIO(b""))


def test_hf_client_builds_expected_headers_and_urls(monkeypatch):
    captured: list[tuple[str, dict[str, str], int | float]] = []

    def fake_urlopen(request, timeout=0):
        captured.append((request.full_url, dict(request.header_items()), timeout))
        return _FakeResponse("hello world")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    client = HuggingFaceClient("https://huggingface.co/")
    text = client.download_text("Org/My Model", "sub/config.json", "feat/v1")

    assert text == "hello world"
    assert len(captured) == 1
    url, headers, timeout = captured[0]
    assert url == "https://huggingface.co/Org/My%20Model/resolve/feat%2Fv1/sub/config.json"
    assert headers["User-agent"] == "model-structure-viewer/0.1"
    assert "application/json" in headers["Accept"]
    assert timeout == 30


def test_hf_client_modelscope_resolve_url_uses_models_prefix(monkeypatch):
    seen_urls: list[str] = []

    def fake_urlopen(request, timeout=0):
        seen_urls.append(request.full_url)
        return _FakeResponse(json.dumps({"model_type": "qwen3"}))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    client = HuggingFaceClient("https://www.modelscope.cn/")
    payload = client.download_json("Qwen/Qwen3-0.6B", "config.json", "master")

    assert payload == {"model_type": "qwen3"}
    assert seen_urls == ["https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master/config.json"]


@pytest.mark.parametrize(
    ("body", "expected_msg"),
    [
        ("{not-json", "not valid JSON"),
        (json.dumps(["a", "b"]), "not an object"),
    ],
)
def test_hf_client_download_json_rejects_malformed_or_non_object(monkeypatch, body, expected_msg):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: _FakeResponse(body))
    client = HuggingFaceClient("https://huggingface.co")

    with pytest.raises(RemoteError, match=expected_msg):
        client.download_json("Org/Demo", "config.json", "main")


def test_hf_client_search_models_success_and_query_encoding(monkeypatch):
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
                        "downloads": 1234,
                        "likes": 56,
                    }
                ]
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = HuggingFaceClient("https://huggingface.co")
    results = client.search_models("qwen 3.5", limit=5)

    assert len(results) == 1
    assert results[0]["modelId"] == "Qwen/Qwen3.5-0.8B"
    assert seen_urls == ["https://huggingface.co/api/models?search=qwen+3.5&limit=5"]


@pytest.mark.parametrize(
    ("body", "expected_msg"),
    [
        (json.dumps({"unexpected": "object"}), "Unexpected HF search response"),
        ("{bad json", "HF API returned invalid JSON"),
    ],
)
def test_hf_client_search_models_rejects_bad_payloads(monkeypatch, body, expected_msg):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: _FakeResponse(body))
    client = HuggingFaceClient("https://huggingface.co")

    with pytest.raises(RemoteError, match=expected_msg):
        client.search_models("demo", limit=10)


@pytest.mark.parametrize("status_code", [401, 403, 404, 500])
def test_hf_client_maps_http_errors_to_remote_error(monkeypatch, status_code):
    def fake_urlopen(request, timeout=0):
        raise _http_error(request.full_url, status_code)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = HuggingFaceClient("https://huggingface.co")

    with pytest.raises(RemoteError, match=f"HTTP {status_code}"):
        client.download_json("Org/Private", "config.json", "main")


def test_hf_client_maps_url_error_to_remote_error(monkeypatch):
    def fake_urlopen(request, timeout=0):
        raise urllib.error.URLError("dns lookup failed")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = HuggingFaceClient("https://huggingface.co")

    with pytest.raises(RemoteError, match="dns lookup failed"):
        client.search_models("demo", limit=5)


def test_hf_client_list_tree_handles_success_non_list_and_errors(monkeypatch):
    client = HuggingFaceClient("https://huggingface.co")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=0: _FakeResponse(json.dumps([{"path": "config.json"}])),
    )
    assert client.list_tree("Org/Demo", "main") == [{"path": "config.json"}]

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=0: _FakeResponse(json.dumps({"not": "a-list"})),
    )
    assert client.list_tree("Org/Demo", "main") == []

    def fail_urlopen(req, timeout=0):
        raise _http_error(req.full_url, 404)

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    assert client.list_tree("Org/Demo", "main") == []


def test_hf_client_resolve_revision_for_hf_and_modelscope(monkeypatch):
    seen_urls: list[str] = []

    def fake_hf(req, timeout=0):
        seen_urls.append(req.full_url)
        return _FakeResponse(json.dumps({"sha": "abc123"}))

    monkeypatch.setattr(urllib.request, "urlopen", fake_hf)
    hf_client = HuggingFaceClient("https://huggingface.co")
    assert hf_client.resolve_revision("Org/Demo", "feat/x") == "abc123"
    assert seen_urls[-1] == "https://huggingface.co/api/models/Org/Demo/revision/feat%2Fx"

    def fake_ms(req, timeout=0):
        seen_urls.append(req.full_url)
        return _FakeResponse(
            json.dumps(
                {
                    "Data": {
                        "Files": [
                            {"Path": "README.md", "Revision": "r1"},
                            {"Path": "config.json", "Revision": "ms-rev-42"},
                        ]
                    }
                }
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_ms)
    ms_client = HuggingFaceClient("https://www.modelscope.cn")
    assert ms_client.resolve_revision("Org/Demo", "master") == "ms-rev-42"
    assert "api/v1/models/Org/Demo/repo/files" in seen_urls[-1]

    # Empty or failed revision resolution returns None instead of raising.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=0: _FakeResponse(json.dumps({"sha": ""})),
    )
    assert hf_client.resolve_revision("Org/Demo", "main") is None

    def fail_urlopen(req, timeout=0):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    assert hf_client.resolve_revision("Org/Demo", "main") is None


def test_resolver_offline_and_cache_reuse_vs_refresh_with_fake_transport(tmp_path, monkeypatch):
    offline_resolver = ModelSourceResolver(AppSettings(model_root=tmp_path, offline=True))
    with pytest.raises(SourceResolutionError, match="offline"):
        offline_resolver.search_hf_models("qwen", limit=5)
    with pytest.raises(SourceResolutionError, match="offline"):
        offline_resolver.get_remote_config("Org/Demo", revision="main")

    calls: list[str] = []
    config_v1 = {"model_type": "bert", "num_hidden_layers": 1, "version": 1}
    config_v2 = {"model_type": "bert", "num_hidden_layers": 2, "version": 2}
    active_config = {"data": config_v1, "sha": "sha-v1"}

    def fake_urlopen(request, timeout=0):
        calls.append(request.full_url)
        if "/api/models/Org/Demo/revision/" in request.full_url:
            return _FakeResponse(json.dumps({"sha": active_config["sha"]}))
        if "/resolve/" in request.full_url and request.full_url.endswith("/config.json"):
            return _FakeResponse(json.dumps(active_config["data"]))
        raise AssertionError(f"Unexpected URL: {request.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    resolver = ModelSourceResolver(
        AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=False)
    )

    first = resolver.resolve(source="hf", model_id="Org/Demo", revision="main", cache_policy="prefer-local")
    assert first.source["kind"] == "hf remote"
    assert first.config["version"] == 1
    assert len(calls) == 2

    # Second prefer-local call reuses cached snapshot without HTTP traffic.
    active_config["data"] = config_v2
    active_config["sha"] = "sha-v2"
    cached = resolver.resolve(source="hf", model_id="Org/Demo", revision="main", cache_policy="prefer-local")
    assert cached.source["kind"] == "hf cache"
    assert cached.config["version"] == 1
    assert len(calls) == 2

    # refresh bypasses the snapshot cache and fetches the updated remote config.
    refreshed = resolver.resolve(source="hf", model_id="Org/Demo", revision="main", cache_policy="refresh")
    assert refreshed.source["kind"] == "hf remote"
    assert refreshed.config["version"] == 2
    assert len(calls) == 4
