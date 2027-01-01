"""Tests verifying offline cache_policy blocks all remote code lookups across source modes."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from model_structure_viewer.resolve.hf_client import HuggingFaceClient
from model_structure_viewer.schemas import StructureRequest
from model_structure_viewer.service import _resolve_request
from model_structure_viewer.settings import AppSettings, DEFAULT_MODEL_ROOT, resolve_effective_cache_policy


def test_offline_cache_policy_blocks_remote_code_fetch_across_sources(tmp_path: Path) -> None:
    model_dir = tmp_path / "Org" / "Demo"
    model_dir.mkdir(parents=True)
    config_file = model_dir / "config.json"
    config_file.write_text(
        json.dumps({"model_type": "example", "auto_map": {"AutoConfig": "configuration_demo.DemoConfig"}}),
        encoding="utf-8",
    )

    with patch.object(HuggingFaceClient, "list_tree", return_value=[]) as list_tree:
        # 1) source=auto with cache_policy=offline even when settings.offline=False & auto_fetch_remote_code=True
        req = StructureRequest(source="auto", model_id="Org/Demo", cache_policy="offline")
        _resolve_request(req, AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=True))
        assert list_tree.call_count == 0

        # 2) source=local with cache_policy=offline
        req_local = StructureRequest(source="local", model_id="Org/Demo", cache_policy="offline")
        _resolve_request(req_local, AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=True))
        assert list_tree.call_count == 0

        # 3) explicit config_path with model_id + cache_policy=offline
        req_path = StructureRequest(
            source="local",
            model_id="Org/Demo",
            config_path=str(config_file),
            cache_policy="offline",
        )
        _resolve_request(req_path, AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=True))
        assert list_tree.call_count == 0

        # 4) inherited settings.cache_policy="offline" without request override
        req_inherit = StructureRequest(source="auto", model_id="Org/Demo")
        _resolve_request(
            req_inherit,
            AppSettings(model_root=tmp_path, offline=False, cache_policy="offline", auto_fetch_remote_code=True),
        )
        assert list_tree.call_count == 0

        # 5) prefer-local with online settings still allows remote code metadata fetch
        req_online = StructureRequest(source="auto", model_id="Org/Demo", cache_policy="prefer-local")
        _resolve_request(req_online, AppSettings(model_root=tmp_path, offline=False, auto_fetch_remote_code=True))
        assert list_tree.call_count == 1


def test_default_model_root_uses_user_cache_directory() -> None:
    assert "zhouzijian01" not in str(DEFAULT_MODEL_ROOT)
    assert DEFAULT_MODEL_ROOT == Path.home() / ".cache" / "model-structure-viewer" / "models"


def test_env_cache_policy_offline_inherited_by_resolver_cli_and_hf_helpers(tmp_path: Path, monkeypatch) -> None:
    import contextlib
    import io
    import pytest
    from model_structure_viewer import cli
    from model_structure_viewer.errors import ConfigError
    from model_structure_viewer.resolve.resolver import ModelSourceResolver
    from model_structure_viewer.schemas import ModelStructure, VerifyResponse

    model_dir = tmp_path / "Org" / "Fixture"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "fake", "auto_map": {"AutoConfig": "configuration_demo.Demo"}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CACHE_POLICY", "offline")
    monkeypatch.setenv("MSV_OFFLINE", "0")
    monkeypatch.setenv("MSV_MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MSV_AUTO_FETCH_REMOTE_CODE", "1")

    stub_structure = ModelStructure(
        summary={},
        source={},
        graph={"version": 2, "root_id": "root", "nodes": [], "edges": []},
    )
    stub_verify = VerifyResponse(ok=True, status="passed", strategy="transformers-meta")

    with (
        patch.object(HuggingFaceClient, "list_tree", return_value=[]) as list_tree,
        patch("model_structure_viewer.service._build_layered_structure", return_value=stub_structure),
        patch("model_structure_viewer.service._run_transformers_verify_worker", return_value=stub_verify.model_dump()),
    ):
        # Direct ModelSourceResolver inherits CACHE_POLICY=offline without explicit cache_policy
        resolver = ModelSourceResolver(AppSettings.from_env())
        resolver.resolve(source="local", model_id="Org/Fixture")
        assert list_tree.call_count == 0

        # Direct HF helpers refuse remote calls under CACHE_POLICY=offline
        with pytest.raises(ConfigError):
            resolver.search_hf_models("qwen")
        with pytest.raises(ConfigError):
            resolver.get_remote_config("Org/Fixture")

        # CLI inspect / verify / dump-source-ref all inherit CACHE_POLICY=offline by default
        with contextlib.redirect_stdout(io.StringIO()):
            assert cli.main(["inspect", "--model", "Org/Fixture", "--source", "local"]) == 0
            assert cli.main(["verify", "--model", "Org/Fixture", "--source", "local"]) == 0
            assert cli.main(["inspect", "--model", "Org/Fixture", "--source", "local", "--cache-policy", "offline"]) == 0
            assert cli.main(["--offline", "inspect", "--model", "Org/Fixture", "--source", "local"]) == 0
        assert list_tree.call_count == 0

        # Explicit --cache-policy prefer-local overrides inherited CACHE_POLICY=offline when MSV_OFFLINE=0
        with contextlib.redirect_stdout(io.StringIO()):
            assert cli.main(["inspect", "--model", "Org/Fixture", "--source", "local", "--cache-policy", "prefer-local"]) == 0
        assert list_tree.call_count == 1


def test_resolve_effective_cache_policy_precedence(tmp_path: Path) -> None:
    online = AppSettings(model_root=tmp_path, offline=False, cache_policy="prefer-local")
    env_offline = AppSettings(model_root=tmp_path, offline=False, cache_policy="offline")
    hard_offline = AppSettings(model_root=tmp_path, offline=True, cache_policy="prefer-local")

    assert resolve_effective_cache_policy(online, None) == "prefer-local"
    assert resolve_effective_cache_policy(online, "offline") == "offline"
    assert resolve_effective_cache_policy(env_offline, None) == "offline"
    assert resolve_effective_cache_policy(env_offline, "prefer-local") == "prefer-local"
    assert resolve_effective_cache_policy(hard_offline, "prefer-local") == "offline"
