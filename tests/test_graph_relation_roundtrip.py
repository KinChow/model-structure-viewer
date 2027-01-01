from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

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


def test_all_builtin_frontend_graphs_validate_and_roundtrip_without_losing_source_ref():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import fs from "node:fs";
import path from "node:path";
import { buildStructureFromArtifacts } from "./frontend/src/structure/buildStructure.js";
import { createModelArtifacts } from "./frontend/src/model/loadModelArtifacts.js";

const catalog = JSON.parse(fs.readFileSync("models/catalog.json", "utf8")).models;
for (const entry of catalog) {
  const dir = path.dirname(path.join("models", entry.config_path));
  const config = JSON.parse(fs.readFileSync(path.join("models", entry.config_path), "utf8"));
  const readOpt = (name) => {
    const p = path.join(dir, name);
    return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null;
  };
  const truth = readOpt("skeleton-truth.json") || readOpt("header-truth.json");
  const sourceRef = readOpt("source-ref.json");
  const structure = buildStructureFromArtifacts(createModelArtifacts({
    config,
    modelId: entry.model_id,
    revision: entry.revision ?? null,
    checkpointTruth: truth,
    sourceRef,
  }));
  process.stdout.write(JSON.stringify([entry.model_id, structure.graph]) + "\\n");
}
"""
    completed = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    catalog_ids = {
        entry["model_id"]
        for entry in json.loads((repo_root / "models/catalog.json").read_text(encoding="utf-8"))["models"]
    }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == len(catalog_ids) >= 75
    seen_ids = set()
    total_refs = 0
    for line in lines:
        model_id, graph_data = json.loads(line)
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
