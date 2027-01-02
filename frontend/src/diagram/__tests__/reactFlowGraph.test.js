import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  buildReactFlowBaseEdges,
  buildReactFlowBaseNodes,
  parentOfPath,
  reactFlowNodeId,
  resolveReactFlowEdgeTargetPath,
  resolveReactFlowNodePath,
} from "../reactFlowGraph.js";
import { buildFocusedLayoutGraph, normalizeFocusedElkGraph } from "../focusGraph.js";
import { layoutGraphWithElkOnly } from "../elkOnlyLayout.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { graphCollapsiblePaths } from "../../structure/graph/selectors.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function loadModel(modelId) {
  const dir = path.join(REPO_ROOT, "models", modelId);
  const read = (f) => fs.existsSync(path.join(dir, `${f}.json`))
    ? JSON.parse(fs.readFileSync(path.join(dir, `${f}.json`), "utf8"))
    : null;
  return buildStructureFromArtifacts(createModelArtifacts({
    config: read("config"),
    modelId,
    checkpointTruth: read("skeleton-truth") ?? read("header-truth"),
  }));
}

function boxOverlapArea(a, b) {
  const dx = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const dy = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  return dx * dy;
}

test("reactFlowGraph resolves node and edge paths via metadata even when IDs start with frame-", () => {
  const parentByPath = new Map([
    ["frame-root", null],
    ["frame-0", "frame-root"],
    ["frame-1", "frame-0"],
    ["frame-2", "frame-root"],
    ["frame-root.9000", "frame-root"],
  ]);
  assert.equal(parentOfPath("frame-1", parentByPath), "frame-0");
  assert.equal(parentOfPath("a.b.c", null), "a.b");

  const graph = {
    rootId: "frame-root",
    containerFrames: [{ id: "frame-0", x: 100, y: 50, width: 300, height: 200, depth: 1, label: "Group" }],
    nodes: [
      { path: "frame-0", x: 100, y: 50, width: 300, height: 200, depth: 1, isCollapsible: true, isExpanded: true },
      { path: "frame-1", x: 120, y: 90, width: 220, height: 64, depth: 2, isCollapsible: false, isExpanded: false },
      { path: "frame-root.9000", originalPath: "frame-2", synthetic: true, x: 500, y: 90, width: 220, height: 64, depth: 1 },
    ],
    edges: [
      { id: "e1", kind: "dataflow", source: "frame-1", target: "frame-root.9000", evidence: "declared", relation: "kv-projection" },
      { id: "e2", kind: "dataflow", source: "frame-0", target: "frame-1", evidence: "declared", bendPoints: [] },
    ],
  };
  const nodeByPath = new Map(graph.nodes.map((n) => [n.path, n]));
  const dataCache = new Map();
  const baseNodes = buildReactFlowBaseNodes({
    graph,
    nodeByPath,
    parentByPath,
    renderInViewport: true,
    diagramHandles: (w, h) => [{ id: "t", x: 0, y: h / 2, width: 0, height: 0 }],
    dataCache,
    english: false,
    showGroupToggle: true,
    selectNode: () => {},
    onToggleGroup: () => {},
    nodeLens: {},
    activeLenses: new Set(),
    matched: new Set(),
    searchActive: false,
    comparisonPaths: new Set(),
  });
  // Frame ID is "frame-frame-0", yet resolveReactFlowNodePath preserves exact "frame-0"!
  const rfFrame = baseNodes.baseNodes.find((n) => n.type === "groupFrame");
  assert.equal(rfFrame.id, "frame-frame-0");
  assert.equal(resolveReactFlowNodePath(rfFrame), "frame-0");

  // Synthetic boundary node resolves directly to originalPath "frame-2"
  const rfBoundary = baseNodes.baseNodes.find((n) => n.id === "frame-root.9000");
  assert.equal(resolveReactFlowNodePath(rfBoundary), "frame-2");
  assert.equal(reactFlowNodeId("frame-0", baseNodes.framePaths), "frame-frame-0");
  assert.equal(reactFlowNodeId("frame-1", graph.containerFrames), "frame-1");
  assert.equal(reactFlowNodeId("frame-1", null), "frame-1");
  assert.equal(resolveReactFlowNodePath(null), null);

  const baseEdges = buildReactFlowBaseEdges({
    renderEdges: graph.edges,
    graph,
    nodeByPath,
    parentByPath,
    english: false,
    markerEnd: { type: "arrow" },
  });
  assert.equal(baseEdges.usesSmartEdges, true);
  assert.equal(resolveReactFlowEdgeTargetPath(baseEdges.baseEdges[0]), "frame-2");
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "contains" } }), null);
});

test("Stage 4: normalizeFocusedElkGraph eliminates all boundary-frame and boundary-leaf overlaps on MiniMax-M3 & Qwen3.5", async () => {
  for (const modelId of ["MiniMaxAI/MiniMax-M3", "Qwen/Qwen3.5-0.8B"]) {
    const structure = loadModel(modelId);
    const graph = structure.graph;
    const collapsible = graphCollapsiblePaths(graph);
    const topLevelGroups = graph.nodes.filter((n) => n.parent_id === graph.root_id && collapsible.has(n.id));
    for (const group of topLevelGroups) {
      const focused = buildFocusedLayoutGraph(structure, collapsible, group.id);
      const laid = normalizeFocusedElkGraph(await layoutGraphWithElkOnly(focused));
      const frame = laid.containerFrames.find((f) => f.id === group.id);
      if (!frame) continue;
      const terminals = laid.nodes.filter((n) => n.synthetic);
      for (const term of terminals) {
        assert.equal(
          boxOverlapArea(frame, term),
          0,
          `${modelId} ${group.name}: terminal ${term.path} overlaps focused frame`,
        );
      }
      for (let i = 0; i < terminals.length; i += 1) {
        for (let j = i + 1; j < terminals.length; j += 1) {
          assert.equal(
            boxOverlapArea(terminals[i], terminals[j]),
            0,
            `${modelId} ${group.name}: terminals overlap`,
          );
        }
      }
    }
  }
});
