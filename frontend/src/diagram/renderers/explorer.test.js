import test from "node:test";
import assert from "node:assert/strict";
import {
  edgeEvidenceSummary,
  explorerCollections,
  explorerOverlay,
  isDeclaredDataflowEdge,
} from "./explorer.js";

test("Explorer preserves identities, nesting, dataflow and zero values", () => {
  const graph = { root_id: "r", nodes: [
    { id: "r", type: "model" }, { id: "a", parent_id: "r", name: "a/b" },
    { id: "b", parent_id: "a" }, { id: "c", parent_id: "a" },
  ], edges: [{ source: "a", target: "b", kind: "contains" }, { source: "b", target: "c", kind: "dataflow" }] };
  const nodes = explorerCollections(graph)[0].graphs[0].nodes;
  assert.equal(nodes[2].namespace, "a∕b · a");
  assert.deepEqual(nodes[2].incomingEdges, []);
  assert.equal(nodes[3].incomingEdges[0].sourceNodeId, "b");
  assert.deepEqual(explorerOverlay({ a: { metrics: { macs: 0 } }, b: {} }, "macs"), { results: { a: { value: 0 } } });
});

test("Explorer filters inferred edges by default and preserves evidence/relation/label metadata when included", () => {
  const graph = {
    root_id: "root",
    nodes: [
      { id: "root", type: "model", parent_id: null },
      { id: "a", type: "operator", parent_id: "root", canonical_id: "a" },
      { id: "b", type: "operator", parent_id: "root", canonical_id: "b" },
    ],
    edges: [
      { id: "e1", source: "a", target: "b", kind: "dataflow", evidence: "declared", relation: "residual", label: "skip" },
      { id: "e2", source: "a", target: "b", kind: "dataflow", evidence: "module-order", relation: "sequence" },
      { id: "e3", source: "root", target: "a", kind: "contains", evidence: "declared" },
    ],
  };

  assert.equal(isDeclaredDataflowEdge(graph.edges[0]), true);
  assert.equal(isDeclaredDataflowEdge(graph.edges[1]), false);
  assert.equal(isDeclaredDataflowEdge(graph.edges[2]), false);

  const summary = edgeEvidenceSummary(graph);
  assert.deepEqual(summary, { declared: 1, inferred: 1, total: 2, byEvidence: { declared: 1, "module-order": 1 } });

  // Default: only declared edges emitted, node attrs disclose inferred count
  const defaultNodes = explorerCollections(graph)[0].graphs[0].nodes;
  const nodeBDefault = defaultNodes.find((n) => n.id === "b");
  assert.equal(nodeBDefault.incomingEdges.length, 1);
  assert.deepEqual(nodeBDefault.incomingEdges[0].metadata, [
    { key: "evidence", value: "declared" },
    { key: "relation", value: "residual" },
    { key: "label", value: "skip" },
  ]);
  assert.ok(nodeBDefault.attrs.some((attr) => attr.key === "inferred_inputs" && attr.value === "1"));

  // Explicit opt-in: both edges emitted with distinct evidence metadata
  const withInferred = explorerCollections(graph, { includeInferred: true })[0].graphs[0].nodes;
  const nodeBAll = withInferred.find((n) => n.id === "b");
  assert.equal(nodeBAll.incomingEdges.length, 2);
  assert.equal(
    nodeBAll.incomingEdges[1].metadata.find((m) => m.key === "evidence").value,
    "module-order",
  );
});
