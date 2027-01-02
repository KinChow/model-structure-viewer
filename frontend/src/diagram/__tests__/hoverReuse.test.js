import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "vite";
import { relatedDataflowEdgeIds } from "./hoverReference.js";

let diagramMod;
let viteServer;

test.before(async () => {
  viteServer = await createServer({
    appType: "custom",
    server: { middlewareMode: true },
    optimizeDeps: { noDiscovery: true },
  });
  diagramMod = await viteServer.ssrLoadModule("/src/diagram/ReactFlowStructureDiagram.jsx");
});

test.after(async () => {
  await viteServer?.close();
});

function makeTestGraph(nodeCount = 650) {
  const nodes = [
    { path: "root", x: 0, y: 0, width: 1200, height: 900, depth: 0 },
    { path: "root.0", x: 20, y: 20, width: 500, height: 800, depth: 1 },
  ];
  const containerFrames = [
    { id: "root", x: 0, y: 0, width: 1200, height: 900, depth: 0 },
    { id: "root.0", x: 20, y: 20, width: 500, height: 800, depth: 1 },
  ];
  const edges = [];
  for (let i = 0; i < nodeCount; i += 1) {
    const path = i < 10 ? `root.0.${i}` : `root.${i}`;
    nodes.push({ path, x: 40, y: 40 + i * 20, width: 200, height: 60, depth: i < 10 ? 2 : 1 });
    if (i > 0 && i !== 10) {
      const prev = i - 1 < 10 ? `root.0.${i - 1}` : `root.${i - 1}`;
      edges.push({ id: `${prev}=>${path}`, source: prev, target: path, kind: "dataflow" });
    }
  }
  // Disconnected component
  edges.push({ id: "root.extraA=>root.extraB", source: "root.extraA", target: "root.extraB", kind: "dataflow" });
  return { nodes, containerFrames, edges };
}

test("adjacency index collectRelatedEdgeIds matches relatedDataflowEdgeIds for leaves, containers, and components", () => {
  const graph = makeTestGraph(60);
  const index = diagramMod.buildGraphAdjacencyIndex(graph);

  assert.ok(index.incidentEdgesByNode instanceof Map);
  assert.ok(index.neighborPathsByNode instanceof Map);

  for (const probe of [null, "root.0.3", "root.0", "root.25", "root.extraA", "root.999"]) {
    const expected = relatedDataflowEdgeIds(graph.edges, probe);
    const actual = diagramMod.collectRelatedEdgeIds(index, probe);
    assert.deepEqual([...actual].sort(), [...expected].sort(), `mismatch for probe=${probe}`);
  }
});

test("applySelectionToNodes reuses untouched node wrapper references when selectedPath changes", () => {
  const graph = makeTestGraph(650);
  const framePaths = new Set(graph.containerFrames.map((f) => f.id));
  const baseNodes = [
    ...graph.containerFrames.map((f) => ({ id: `frame-${f.id}`, selected: false, data: { id: f.id } })),
    ...graph.nodes.filter((n) => !framePaths.has(n.path)).map((n) => ({ id: n.path, selected: false, data: { id: n.path } })),
  ];
  const nodeIndexById = new Map(baseNodes.map((n, idx) => [n.id, idx]));
  const baseNodesState = { baseNodes, nodeIndexById, framePaths };

  const s0 = diagramMod.applySelectionToNodes(null, baseNodesState, null);
  assert.equal(s0.nodes, baseNodes);

  // Select leaf root.20
  const s1 = diagramMod.applySelectionToNodes(s0, baseNodesState, "root.20");
  const idx20 = nodeIndexById.get("root.20");
  assert.equal(s1.nodes[idx20].selected, true);
  assert.notEqual(s1.nodes[idx20], baseNodes[idx20]);

  let reusedCount = 0;
  for (let i = 0; i < baseNodes.length; i += 1) {
    if (i !== idx20) {
      assert.equal(s1.nodes[i], s0.nodes[i]);
      reusedCount += 1;
    }
  }
  assert.equal(reusedCount, baseNodes.length - 1);

  // Switch selection from root.20 to container frame root.0
  const s2 = diagramMod.applySelectionToNodes(s1, baseNodesState, "root.0");
  const idxFrame0 = nodeIndexById.get("frame-root.0");
  assert.equal(s2.nodes[idx20], baseNodes[idx20]);
  assert.equal(s2.nodes[idx20].selected, false);
  assert.equal(s2.nodes[idxFrame0].selected, true);
  for (let i = 0; i < baseNodes.length; i += 1) {
    if (i !== idx20 && i !== idxFrame0) {
      assert.equal(s2.nodes[i], s1.nodes[i]);
    }
  }

  // Clear selection back to null
  const s3 = diagramMod.applySelectionToNodes(s2, baseNodesState, null);
  assert.equal(s3.nodes[idxFrame0], baseNodes[idxFrame0]);
  assert.equal(s3.nodes[idxFrame0].selected, false);
});

test("applyRelatedToEdges reuses untouched edge wrapper references across hover changes", () => {
  const graph = makeTestGraph(650);
  const index = diagramMod.buildGraphAdjacencyIndex(graph);
  const baseEdges = graph.edges
    .filter((e) => e.kind === "dataflow")
    .map((e) => ({ id: e.id, data: { ...e, related: false } }));
  const edgeIndexById = new Map(baseEdges.map((e, idx) => [e.id, idx]));
  const baseEdgesState = { baseEdges, edgeIndexById, usesSmartEdges: false };

  const e0 = diagramMod.applyRelatedToEdges(null, baseEdgesState, new Set());
  assert.equal(e0.edges, baseEdges);

  // Hover root.extraA (only root.extraA=>root.extraB should become related)
  const relA = diagramMod.collectRelatedEdgeIds(index, "root.extraA");
  assert.deepEqual([...relA], ["root.extraA=>root.extraB"]);
  const e1 = diagramMod.applyRelatedToEdges(e0, baseEdgesState, relA);
  const idxA = edgeIndexById.get("root.extraA=>root.extraB");
  assert.equal(e1.edges[idxA].data.related, true);
  assert.notEqual(e1.edges[idxA], baseEdges[idxA]);

  for (let i = 0; i < baseEdges.length; i += 1) {
    if (i !== idxA) assert.equal(e1.edges[i], e0.edges[i]);
  }

  // Hover root.extraB (same connected component -> identical related set -> exact array reuse)
  const relB = diagramMod.collectRelatedEdgeIds(index, "root.extraB");
  const e2 = diagramMod.applyRelatedToEdges(e1, baseEdgesState, relB);
  assert.equal(e2.edges, e1.edges);

  // Unhover -> restores base edge reference
  const e3 = diagramMod.applyRelatedToEdges(e2, baseEdgesState, new Set());
  assert.equal(e3.edges[idxA], baseEdges[idxA]);
  assert.equal(e3.edges[idxA].data.related, false);
});
