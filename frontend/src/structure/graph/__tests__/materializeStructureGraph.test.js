import test from "node:test";
import assert from "node:assert/strict";
import { materializeStructureGraph } from "../materializeStructureGraph.js";

test("shape-match uses sibling array order instead of lexicographic path order (11-operator repro)", () => {
  const children = Array.from({ length: 11 }, (_, i) => ({
    id: `op${i}`,
    type: "operator",
  }));
  children[8].output_shape = [32];
  children[10].input_shape = [32];
  children[10].output_shape = [64];
  children[2].input_shape = [64];

  const graph = materializeStructureGraph({ id: "probe", children });
  const shapeMatches = graph.edges
    .filter((edge) => edge.evidence === "shape-match")
    .map((edge) => edge.id);

  assert.deepEqual(shapeMatches, ["root.8=>root.10"]);
});

test("shape-match respects 9 -> 10 forward boundary when non-operator separates them", () => {
  const children = Array.from({ length: 12 }, (_, i) => ({
    id: `node_${i}`,
    type: i === 10 ? "module" : "operator",
  }));
  // Operator at root.9 -> operator at root.11 (root.10 is a module, so not adjacent in childItems)
  children[9].output_shape = [128];
  children[11].input_shape = [128];
  // Backward operator root.11 -> root.1 must NOT emit a backward edge
  children[11].output_shape = [256];
  children[1].input_shape = [256];

  const graph = materializeStructureGraph({ id: "boundary", children });
  const shapeMatches = graph.edges
    .filter((edge) => edge.evidence === "shape-match")
    .map((edge) => edge.id);

  assert.deepEqual(shapeMatches, ["root.9=>root.11"]);
});

test("adjacent 9 -> 10 operators produce forward root.9=>root.10 edge", () => {
  const children = Array.from({ length: 11 }, (_, i) => ({
    id: `op_${i}`,
    type: "operator",
  }));
  children[9].output_shape = [16, 64];
  children[10].input_shape = [16, 64];

  const graph = materializeStructureGraph({ id: "adjacent9_10", children });
  const edge = graph.edges.find((e) => e.id === "root.9=>root.10");
  assert.ok(edge, "expected forward edge root.9=>root.10");
  assert.equal(edge.source, "root.9");
  assert.equal(edge.target, "root.10");
});

test("multiple later siblings sharing input_shape picks the nearest subsequent sibling", () => {
  const children = [
    { id: "op0", type: "operator", output_shape: [64] },
    { id: "op1", type: "operator" },
    { id: "op2", type: "operator", input_shape: [64], output_shape: [64] },
    { id: "op3", type: "operator", input_shape: [64] },
  ];

  const graph = materializeStructureGraph({ id: "nearest", children });
  const dataflowIds = graph.edges
    .filter((edge) => edge.source.startsWith("root.") && edge.id.includes("=>"))
    .map((edge) => edge.id);

  assert.deepEqual(dataflowIds, ["root.0=>root.2", "root.2=>root.3"]);
});

test("operator with identical input_shape and output_shape never self-loops", () => {
  const children = [
    { id: "op0", type: "operator", input_shape: [32], output_shape: [32] },
    { id: "op1", type: "operator" },
  ];

  const graph = materializeStructureGraph({ id: "noself", children });
  assert.equal(graph.edges.some((e) => e.source === e.target), false);
});

test("explicit empty declared edges suppresses fallback shape-match", () => {
  const children = [
    { id: "op0", type: "operator", output_shape: [32] },
    { id: "op1", type: "operator" },
    { id: "op2", type: "operator", input_shape: [32] },
  ];

  const graph = materializeStructureGraph({
    id: "empty-declared",
    attributes: { dataflow_edges: [] },
    children,
  });
  assert.deepEqual(graph.edges, []);
});

test("explicit declared edges take precedence over shape-match", () => {
  const children = [
    { id: "op0", type: "operator", output_shape: [32] },
    { id: "op1", type: "operator", input_shape: [32] },
    { id: "op2", type: "operator", input_shape: [32] },
  ];

  const graph = materializeStructureGraph({
    id: "declared-precedence",
    attributes: { dataflow_edges: [["op0", "op2"]] },
    children,
  });
  assert.equal(graph.edges.length, 1);
  assert.equal(graph.edges[0].id, "root.0=>root.2");
  assert.equal(graph.edges[0].evidence, "declared");
});
