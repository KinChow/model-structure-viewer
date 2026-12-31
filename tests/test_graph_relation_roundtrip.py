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
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) >= 69
    total_refs = 0
    for line in lines:
        model_id, graph_data = json.loads(line)
        validated = StructureGraph.model_validate(graph_data).model_dump()
        orig_refs = [n.get("source_ref") for n in graph_data["nodes"] if n.get("source_ref")]
        roundtrip_refs = [n.get("source_ref") for n in validated["nodes"] if n.get("source_ref")]
        assert len(roundtrip_refs) == len(orig_refs), f"{model_id} lost source_ref during Pydantic round-trip"
        total_refs += len(orig_refs)
    assert total_refs > 0
