"""Targeted branch-coverage tests for Python summary, remote code, exporters,
resolver, local cache, graph, and service edge paths."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from model_structure_viewer import service
from model_structure_viewer.errors import ConfigError
from model_structure_viewer.exporters import export_mermaid, _label
from model_structure_viewer.resolve.hf_client import HuggingFaceClient
from model_structure_viewer.resolve.local_cache import LocalModelCache
from model_structure_viewer.resolve.remote_code import RemoteCodeFetcher
from model_structure_viewer.resolve.resolver import ModelSourceResolver
from model_structure_viewer.schemas import ModelStructure, StructureGraphNode, StructureNode
from model_structure_viewer.settings import AppSettings
from model_structure_viewer.structure import source_ref as source_ref_mod
from model_structure_viewer.structure.graph import GraphDraft
from model_structure_viewer.structure.summary import extract_summary, infer_model_family


def test_summary_and_infer_family_branches() -> None:
    # No model_family, vision_config with num_hidden_layers + extra + strategy=None
    s1 = extract_summary(
        {
            "model_type": "vlm",
            "vision_config": {"num_hidden_layers": 12, "hidden_size": 768},
        },
        model_family=None,
        extra={"custom_key": 42},
        strategy=None,
    )
    assert s1["vision_layers"] == 12
    assert s1["custom_key"] == 42
    assert "model_family" not in s1
    assert "strategy" not in s1

    # No vision_config, no extra, with strategy
    s2 = extract_summary({"model_type": "tiny"}, model_family="Tiny", strategy="meta")
    assert s2["model_family"] == "Tiny"
    assert s2["strategy"] == "meta"

    # infer_model_family falls back to None when neither architectures nor model_type exists
    assert infer_model_family({}) is None
    assert infer_model_family({"model_type": "demo"}) == "demo"
    assert infer_model_family({"architectures": ["DemoForCausalLM"]}) == "DemoForCausalLM"


def test_remote_code_fetcher_edge_branches(tmp_path: Path) -> None:
    hf = HuggingFaceClient("https://example.invalid")
    fetcher = RemoteCodeFetcher(hf)

    # Non-dict auto_map -> skipped no_auto_map
    assert fetcher._auto_map_modules({"auto_map": "not-a-dict"}) == []
    assert fetcher._auto_map_modules({"auto_map": {"A": ["nodot", "bad/mod.Cls", "ok_mod.Cls"]}}) == ["ok_mod"]

    # Tree containing config.json, README.md, weights, already-existing file, and missing auto_map file
    (tmp_path / "existing.py").write_text("# cached", encoding="utf-8")
    tree = [
        {"path": "config.json"},
        {"path": "README.md"},
        {"path": "modeling_foo.py"},
        {"path": "modeling_bad.safetensors"},
        {"path": "other.txt"},
        {"path": "nested/modeling_nested.py"},
        {"path": "existing.py"},
    ]
    with (
        patch.object(hf, "list_tree", return_value=tree),
        patch.object(hf, "download_text", return_value="# fetched") as dl,
    ):
        res = fetcher.ensure_remote_code(
            model_id="Org/Model",
            revision="main",
            local_dir=tmp_path,
            config={"auto_map": {"AutoModel": ["missing_mod.Cls", "existing.Cls"]}},
        )
        assert res["fetched"] == ["modeling_foo.py"]
        assert dl.call_count == 1


def test_exporters_and_graph_edge_branches() -> None:
    # _label with repeat=None and empty type, and export_mermaid with dangling edge
    node = StructureNode(id="x", name="X", type="", repeat=None)
    assert _label(node) == "X"
    node_rep = StructureNode(id="y", name="Y", type="linear", repeat=2)
    assert _label(node_rep) == "Y x2 (linear)"

    structure = ModelStructure(
        summary={},
        source={},
        graph={
            "version": 2,
            "root_id": "root",
            "nodes": [
                {"id": "root", "name": "Root", "type": "model", "parent_id": None, "order": 0},
                {"id": "a", "name": "A", "type": "", "parent_id": "root", "order": 1},
            ],
            "edges": [
                {"id": "e1", "source": "root", "target": "missing_target", "kind": "dataflow"},
                {"id": "e2", "source": "root", "target": "a", "kind": "dataflow"},
            ],
        },
    )
    mmd = export_mermaid(structure)
    assert "root --> a" in mmd
    assert "missing_target" not in mmd

    # _walk_graph when structure.graph is None
    empty = ModelStructure.model_construct(summary={}, source={}, graph=None, extra_config={})
    assert export_mermaid(empty) == "flowchart TD\n"

    # GraphDraft.replace_node appends when node_id is not yet present
    draft = GraphDraft()
    n1 = StructureGraphNode(id="root", canonical_id="model", parent_id=None, order=0, name="Root", type="model")
    draft.replace_node("root", n1)
    assert len(draft.finalize().nodes) == 1


def test_resolver_and_local_cache_edge_branches(tmp_path: Path) -> None:
    settings = AppSettings(model_root=tmp_path, offline=False, cache_policy="prefer-local")
    resolver = ModelSourceResolver(settings)

    # source=config without config_json -> ConfigError
    with pytest.raises(ConfigError):
        resolver.resolve(source="config", config_json=None)

    # Missing model_id and config_path -> ConfigError
    with pytest.raises(ConfigError):
        resolver.resolve(source="local")

    # Unsupported source -> ConfigError
    with pytest.raises(ConfigError):
        resolver.resolve(source="unknown", model_id="Org/X")

    # search_hf_models skips entries without modelId/id
    with patch.object(resolver._hf, "search_models", return_value=[{"downloads": 5}, {"id": "Org/Good"}]):
        found = resolver.search_hf_models("good")
        assert [item.model_id for item in found] == ["Org/Good"]

    # LocalModelCache edge paths
    cache = LocalModelCache(tmp_path)
    # Empty directory -> empty list
    assert cache.list_local_models() == []
    # Corrupt JSON file -> ConfigError
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        cache.load_json(bad_file)
    # Non-dict JSON -> ConfigError
    list_file = tmp_path / "list.json"
    list_file.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError):
        cache.load_json(list_file)


def test_source_ref_and_service_cache_edge_branches(monkeypatch) -> None:
    # collect_source_ref when inspect.getsourcefile returns None
    with patch("inspect.getsourcefile", return_value=None), patch("inspect.getsourcelines", return_value=([], 1)):
        assert source_ref_mod.collect_source_ref(object()) is None

    # Service cache edge paths: cache miss on json, size=0, max_bytes=0, overwrite existing key
    service.clear_structure_cache()
    try:
        assert service._get_cached_structure_json("missing") is None
        s = ModelStructure(
            summary={"model_type": "x"},
            source={},
            graph={"version": 2, "root_id": "root", "nodes": [], "edges": []},
        )
        service._put_cached_structure("dup", s)
        service._put_cached_structure("dup", s)  # exercises replacing previous entry byte accounting
        assert "dup" in service._STRUCTURE_CACHE

        monkeypatch.setenv("MSV_STRUCTURE_CACHE_MAX_BYTES", "0")
        assert service._get_cached_structure("dup") is None
        assert service._get_cached_structure_json("dup") is None
        out = service._put_cached_structure("oversize", s)
        assert out is s
    finally:
        service.clear_structure_cache()
