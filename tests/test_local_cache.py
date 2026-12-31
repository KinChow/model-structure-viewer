from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from model_structure_viewer.errors import ConfigError, NotFoundError
from model_structure_viewer.resolve.local_cache import LocalModelCache, model_id_parts


def test_list_local_models_missing_root_returns_empty(tmp_path: Path):
    cache = LocalModelCache(tmp_path / "does-not-exist")
    assert cache.list_local_models() == []


def test_list_local_models_filters_noise_and_reads_valid_configs(tmp_path: Path):
    # Top-level config.json directly in root should be skipped
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    # Excluded JSON filenames and excluded directories should be skipped
    (tmp_path / "org" / "m1").mkdir(parents=True)
    (tmp_path / "org" / "m1" / "generation_config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (tmp_path / "org" / "m1" / "custom.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    (tmp_path / "assets" / "demo").mkdir(parents=True)
    (tmp_path / "assets" / "demo" / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    # Hidden directory should be skipped
    (tmp_path / ".hidden" / "m").mkdir(parents=True)
    (tmp_path / ".hidden" / "m" / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    # Non-dict JSON and non-model-config dict should be skipped
    (tmp_path / "org" / "bad").mkdir(parents=True)
    (tmp_path / "org" / "bad" / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
    (tmp_path / "org" / "noise").mkdir(parents=True)
    (tmp_path / "org" / "noise" / "config.json").write_text(json.dumps({"unrelated": True}), encoding="utf-8")

    # Valid standard model directory with README and remote config code
    valid_dir = tmp_path / "org" / "valid"
    valid_dir.mkdir(parents=True)
    (valid_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}), encoding="utf-8")
    (valid_dir / "README.md").write_text("# readme\n", encoding="utf-8")
    (valid_dir / "configuration_demo.py").write_text("# remote config\n", encoding="utf-8")

    # Valid custom-named JSON recognized via layer+width heuristic
    alt_dir = tmp_path / "org" / "heuristic"
    alt_dir.mkdir(parents=True)
    (alt_dir / "tiny_model.json").write_text(
        json.dumps({"num_hidden_layers": 2, "hidden_size": 128}),
        encoding="utf-8",
    )

    entries = LocalModelCache(tmp_path).list_local_models()
    by_id = {entry.model_id: entry for entry in entries}
    assert set(by_id) == {"org/valid", "org/heuristic/tiny_model"}
    assert by_id["org/valid"].load_by == "model_id"
    assert by_id["org/valid"].has_readme is True
    assert by_id["org/valid"].has_remote_config_code is True
    assert by_id["org/heuristic/tiny_model"].load_by == "config_path"


def test_remote_snapshot_store_lookup_listing_and_corrupt_ref_handling(tmp_path: Path):
    cache = LocalModelCache(tmp_path)
    endpoint = "https://huggingface.co"

    # Miss before storing
    assert cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="compressed") is None

    # Store and read back
    stored = cache.store_remote_snapshot(
        "org/demo",
        {"model_type": "qwen3"},
        endpoint=endpoint,
        revision="main",
        resolved_revision="abc123",
        detail_level="compressed",
    )
    assert stored.source["kind"] == "hf remote"
    hit = cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="expanded")
    assert hit is not None
    assert hit.source["kind"] == "hf cache"
    assert hit.config == {"model_type": "qwen3"}

    # Listing picks up cached snapshot when not shadowed by local model
    listed = cache.list_local_models()
    assert [e.model_id for e in listed] == ["org/demo"]

    # Add a newer ref for the same model and corrupt/invalid refs alongside it
    refs_dir = cache._remote_ref_path("org/demo", endpoint, "main").parent
    newer_ref = refs_dir / "newer.json"
    older_snap_id = json.loads(cache._remote_ref_path("org/demo", endpoint, "main").read_text(encoding="utf-8"))["snapshot_id"]
    newer_ref.write_text(
        json.dumps({"model_id": "org/demo", "snapshot_id": older_snap_id}),
        encoding="utf-8",
    )
    os.utime(newer_ref, (os.path.getatime(newer_ref) + 10, os.path.getmtime(newer_ref) + 10))
    (refs_dir / "corrupt.json").write_text("[1, 2]", encoding="utf-8")
    (refs_dir / "bad_types.json").write_text(json.dumps({"model_id": 123, "snapshot_id": None}), encoding="utf-8")
    (refs_dir / "missing_snap.json").write_text(json.dumps({"model_id": "org/ghost", "snapshot_id": "no-such-snap"}), encoding="utf-8")

    # Local model shadows cached remote snapshot with the same model_id
    local_dir = tmp_path / "org" / "demo"
    local_dir.mkdir(parents=True)
    (local_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    listed_shadowed = cache.list_local_models()
    assert len([e for e in listed_shadowed if e.model_id == "org/demo"]) == 1

    # Corrupt ref handling in try_remote_snapshot
    ref_path = cache._remote_ref_path("org/demo", endpoint, "main")
    ref_path.write_text("[not-a-dict]", encoding="utf-8")
    assert cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="compressed") is None

    ref_path.write_text(json.dumps({"endpoint": "https://other.example", "requested_revision": "main", "snapshot_id": "x"}), encoding="utf-8")
    assert cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="compressed") is None

    ref_path.write_text(json.dumps({"endpoint": endpoint, "requested_revision": "main", "snapshot_id": ""}), encoding="utf-8")
    assert cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="compressed") is None

    ref_path.write_text(json.dumps({"endpoint": endpoint, "requested_revision": "main", "snapshot_id": "missing"}), encoding="utf-8")
    assert cache.try_remote_snapshot("org/demo", endpoint=endpoint, revision="main", detail_level="compressed") is None


def test_resolve_local_model_and_config_path_errors_and_directories(tmp_path: Path):
    cache = LocalModelCache(tmp_path)
    with pytest.raises(NotFoundError, match="Local model config not found"):
        cache.resolve_local_model("org/missing", detail_level="compressed")

    with pytest.raises(NotFoundError, match="Config file not found"):
        cache.resolve_config_path(str(tmp_path / "missing.json"), detail_level="compressed")

    model_dir = tmp_path / "folder"
    model_dir.mkdir()
    cfg_file = model_dir / "config.json"
    cfg_file.write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")

    from_dir = cache.resolve_config_path(str(model_dir), detail_level="compressed")
    assert from_dir.source["kind"] == "local directory"
    assert from_dir.config == {"model_type": "qwen3"}

    from_file = cache.resolve_config_path(str(cfg_file), detail_level="expanded")
    assert from_file.source["kind"] == "local file"

    bad_file = tmp_path / "array.json"
    bad_file.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be an object"):
        cache.load_json(bad_file)


def test_model_id_parts_handles_urls_and_rejects_invalid_or_traversal():
    assert model_id_parts("org/model") == ["org", "model"]
    assert model_id_parts("https://huggingface.co/org/model/tree/main") == ["org", "model"]
    assert model_id_parts("https://www.modelscope.cn/models/org/model/files") == ["org", "model"]

    with pytest.raises(ConfigError, match="must not be empty"):
        model_id_parts("   ")
    with pytest.raises(ConfigError, match="Hugging Face or ModelScope"):
        model_id_parts("https://evil.example/org/model")
    with pytest.raises(ConfigError, match="path traversal"):
        model_id_parts("../escape")
    with pytest.raises(ConfigError, match="path traversal"):
        model_id_parts("org\\bad")


def test_invalid_utf8_and_corrupt_json_are_skipped_on_list_and_return_400_on_direct_read(tmp_path: Path):
    from fastapi.testclient import TestClient
    from model_structure_viewer.api import app, get_settings

    good_dir = tmp_path / "org" / "good"
    bad_dir = tmp_path / "org" / "bad"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)
    (good_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 2}),
        encoding="utf-8",
    )

    cache = LocalModelCache(tmp_path)
    original_overrides = dict(app.dependency_overrides)
    try:
        override_settings = get_settings().with_overrides(model_root=tmp_path)
        app.dependency_overrides[get_settings] = lambda: override_settings
        with TestClient(app, raise_server_exceptions=False) as client:
            for corrupt_bytes in (b"{", bytes([255, 254])):
                (bad_dir / "config.json").write_bytes(corrupt_bytes)
                entries = cache.list_local_models()
                assert [entry.model_id for entry in entries] == ["org/good"]
                with pytest.raises(ConfigError, match="Invalid JSON"):
                    cache.load_json(bad_dir / "config.json")

                list_res = client.get("/api/models")
                assert list_res.status_code == 200
                assert [row["model_id"] for row in list_res.json()] == ["org/good"]

                bad_res = client.get("/api/local/config?model_id=org%2Fbad")
                assert bad_res.status_code == 400

                good_res = client.get("/api/local/config?model_id=org%2Fgood")
                assert good_res.status_code == 200
                assert good_res.json()["model_id"] == "org/good"
    finally:
        app.dependency_overrides = original_overrides
