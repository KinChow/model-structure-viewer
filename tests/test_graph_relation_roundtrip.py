from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import pytest

from model_structure_viewer.schemas import ModelStructure, StructureGraph


def test_graph_relations_and_source_ref_survive_model_serialization():
    payload = {
        "summary": {}, "source": {},
        "graph": {
            "nodes": [
                {
                    "id": "a",
                    "source_ref": {
                        "framework": "transformers",
                        "file": "modeling_demo.py",
                        "line": 42,
                        "version": "5.0.0",
                        "url": "https://example.com/modeling_demo.py#L42",
                    },
                },
                {"id": "b", "source_ref": None},
            ],
            "edges": [{
                "id": "a=>b", "source": "a", "target": "b",
                "source_canonical_id": "layers.2.indexer",
                "target_canonical_id": "layers.3.index_reuse",
                "relation": "index-reuse", "label": "source layer 2",
            }],
        },
    }
    result = ModelStructure.model_validate(payload).model_dump()
    assert result["graph"]["version"] == 2
    assert result["graph"]["schema_version"] == 2
    assert result["graph"]["nodes"][0]["source_ref"]["file"] == "modeling_demo.py"
    assert result["graph"]["nodes"][0]["source_ref"]["line"] == 42
    assert result["graph"]["nodes"][1]["source_ref"] is None
    edge = result["graph"]["edges"][0]
    assert edge["relation"] == "index-reuse"
    assert edge["label"] == "source layer 2"
    assert edge["source_canonical_id"] == "layers.2.indexer"


def _builtin_graphs(repo_root: Path):
    node_bin = shutil.which("node")
    if not node_bin:
        if os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("Node.js is required for the Graph v2 CI contract")
        pytest.skip("node binary not available in PATH")
    # Keep stderr visible to pytest and avoid holding the whole catalog in memory.
    with TemporaryFile(mode="w+", encoding="utf-8") as graphs:
        subprocess.run(
            [node_bin, "tests/fixtures/builtin_graphs.mjs"],
            cwd=repo_root,
            stdout=graphs,
            check=True,
        )
        graphs.seek(0)
        for line in graphs:
            yield json.loads(line)


def test_all_builtin_frontend_graphs_validate_and_roundtrip_without_losing_source_ref():
    repo_root = Path(__file__).resolve().parents[1]
    catalog_ids = {
        entry["model_id"]
        for entry in json.loads((repo_root / "models/catalog.json").read_text(encoding="utf-8"))["models"]
    }
    assert len(catalog_ids) >= 75
    seen_ids = set()
    total_refs = 0
    for model_id, graph_data in _builtin_graphs(repo_root):
        assert model_id not in seen_ids, f"duplicate graph for {model_id}"
        seen_ids.add(model_id)
        validated = StructureGraph.model_validate(graph_data).model_dump()
        orig_nodes = {n["id"]: n for n in graph_data["nodes"]}
        rt_nodes = {n["id"]: n for n in validated["nodes"]}
        assert set(rt_nodes.keys()) == set(orig_nodes.keys()), f"{model_id}: node id mismatch"
        canonical_ids = {n.get("canonical_id") for n in validated["nodes"] if n.get("canonical_id")}

        # Per-node source_ref content and Loop execution metadata / weight_source_path integrity.
        for node_id, orig in orig_nodes.items():
            rt = rt_nodes[node_id]
            assert rt.get("source_ref") == orig.get("source_ref"), f"{model_id}:{node_id} source_ref mismatch"
            if orig.get("source_ref"):
                total_refs += 1
            attrs = rt.get("attributes") or {}
            if attrs.get("weight_source_path"):
                assert attrs["weight_source_path"] in canonical_ids, (
                    f"{model_id}:{node_id} dangling weight_source_path={attrs['weight_source_path']}"
                )
            for range_key in ("physical_range", "execution_range"):
                if attrs.get(range_key):
                    parts = str(attrs[range_key]).split("..")
                    assert len(parts) == 2 and int(parts[0]) <= int(parts[1]), (
                        f"{model_id}:{node_id} invalid {range_key}={attrs[range_key]}"
                    )

        # Every edge (including index-reuse / kv-reuse relations) connects valid graph nodes.
        for edge in validated["edges"]:
            assert edge["source"] in rt_nodes, f"{model_id}: dangling edge source {edge['source']}"
            assert edge["target"] in rt_nodes, f"{model_id}: dangling edge target {edge['target']}"
    assert seen_ids == catalog_ids
    assert total_refs > 0


def test_runtime_ids_and_canonical_paths_are_distinct_after_roundtrip():
    graph = StructureGraph.model_validate({
        "root_id": "r",
        "nodes": [
            {"id": "r", "canonical_id": "model"},
            {"id": "step.a", "parent_id": "r", "canonical_id": "layers.0"},
            {"id": "step.b", "parent_id": "r", "canonical_id": "layers.1",
             "attributes": {"weight_source_path": "layers.0"}},
        ],
        "edges": [{"id": "reuse", "source": "step.a", "target": "step.b",
                   "source_canonical_id": "layers.0", "target_canonical_id": "layers.1",
                   "relation": "weight-reuse"}],
    })
    result = StructureGraph.model_validate_json(graph.model_dump_json())
    edge = result.edges[0]
    assert (edge.source, edge.target) == ("step.a", "step.b")
    assert (edge.source_canonical_id, edge.target_canonical_id) == ("layers.0", "layers.1")
    assert result.nodes[2].attributes["weight_source_path"] == result.nodes[1].canonical_id
