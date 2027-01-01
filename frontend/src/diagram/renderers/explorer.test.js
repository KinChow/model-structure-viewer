import test from "node:test";
import assert from "node:assert/strict";
import { explorerCollections, explorerOverlay } from "./explorer.js";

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
