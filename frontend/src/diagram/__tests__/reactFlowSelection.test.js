import assert from "node:assert/strict";
import test from "node:test";
import {
  absoluteNodeBox,
  applyRelatedToEdges,
  applySelectionToNodes,
  boxInViewport,
  buildGraphAdjacencyIndex,
  collectRelatedEdgeIds,
  isPathRelated,
} from "../reactFlowSelection.js";

test("isPathRelated handles explicit parent maps, dot-paths, and empty inputs", () => {
  assert.equal(isPathRelated(null, "root.a"), false);
  assert.equal(isPathRelated("root.a", null), false);
  assert.equal(isPathRelated("root.a", "root.a"), true);
  assert.equal(isPathRelated("root.a.b", "root.a"), true);
  assert.equal(isPathRelated("root.a", "root.a.b"), true);
  assert.equal(isPathRelated("root.a", "root.c"), false);

  const parents = new Map([["n0", null], ["n1", "n0"], ["n2", "n1"], ["n3", "n0"]]);
  assert.equal(isPathRelated("n2", "n0", parents), true);
  assert.equal(isPathRelated("n0", "n2", parents), true);
  assert.equal(isPathRelated("n2", "n3", parents), false);
});

test("buildGraphAdjacencyIndex and collectRelatedEdgeIds traverse connected components", () => {
  const graph = {
    nodes: [
      { path: "root", parentId: null },
      { path: "root.a", parentId: "root" },
      { path: "root.a.x", parentId: "root.a" },
      { path: "root.b", parentId: "root" },
      { path: "root.isolated", parentId: "root" },
    ],
    edges: [
      { id: "e1", kind: "dataflow", source: "root.a.x", target: "root.b" },
      { id: "e2", kind: "hierarchy", source: "root", target: "root.a" },
    ],
  };
  const index = buildGraphAdjacencyIndex(graph);
  assert.deepEqual([...collectRelatedEdgeIds(index, null)], []);
  assert.deepEqual([...collectRelatedEdgeIds(index, "root.a")], ["e1"]);
  assert.deepEqual([...collectRelatedEdgeIds(index, "root.b")], ["e1"]);
  assert.deepEqual([...collectRelatedEdgeIds(index, "root.isolated")], []);
});

test("applySelectionToNodes and applyRelatedToEdges reuse untouched objects incrementally", () => {
  const baseNodes = [
    { id: "frame-a", selected: false },
    { id: "b", selected: false },
    { id: "c", selected: false },
  ];
  const baseNodesState = {
    baseNodes,
    nodeIndexById: new Map(baseNodes.map((n, i) => [n.id, i])),
    framePaths: new Set(["a"]),
  };
  const s1 = applySelectionToNodes(null, baseNodesState, "a");
  assert.equal(s1.nodes[0].selected, true);
  assert.equal(s1.nodes[1], baseNodes[1]);
  assert.equal(applySelectionToNodes(s1, baseNodesState, "a"), s1);

  const s2 = applySelectionToNodes(s1, baseNodesState, "b");
  assert.equal(s2.nodes[0], baseNodes[0], "previously selected node restored to base reference");
  assert.equal(s2.nodes[1].selected, true);
  assert.equal(s2.nodes[2], baseNodes[2]);

  const s3 = applySelectionToNodes(s2, baseNodesState, null);
  assert.equal(s3.nodes[1], baseNodes[1]);

  const baseEdges = [
    { id: "e1", data: { related: false } },
    { id: "e2", data: { related: false } },
  ];
  const baseEdgesState = {
    baseEdges,
    edgeIndexById: new Map(baseEdges.map((e, i) => [e.id, i])),
  };
  const e1 = applyRelatedToEdges(null, baseEdgesState, new Set(["e1"]));
  assert.equal(e1.edges[0].data.related, true);
  assert.equal(e1.edges[1], baseEdges[1]);
  assert.equal(applyRelatedToEdges(e1, baseEdgesState, new Set(["e1"])), e1);

  const e2 = applyRelatedToEdges(e1, baseEdgesState, new Set(["e2"]));
  assert.equal(e2.edges[0], baseEdges[0]);
  assert.equal(e2.edges[1].data.related, true);
});

test("absoluteNodeBox and boxInViewport compute nested canvas geometry", () => {
  const nodes = new Map([
    ["parent", { id: "parent", position: { x: 100, y: 50 }, width: 400, height: 300 }],
    ["child", { id: "child", parentId: "parent", position: { x: 20, y: 30 }, measured: { width: 80, height: 40 } }],
  ]);
  const box = absoluteNodeBox(nodes.get("child"), (id) => nodes.get(id));
  assert.deepEqual(box, { x: 120, y: 80, width: 80, height: 40 });
  assert.equal(boxInViewport(box, { x: 0, y: 0, zoom: 1 }, { width: 500, height: 400 }), true);
  assert.equal(boxInViewport(box, { x: -300, y: 0, zoom: 1 }, { width: 500, height: 400 }), false);
  assert.equal(boxInViewport({ x: 0, y: 0, width: 0, height: 40 }, { x: 0, y: 0, zoom: 1 }, { width: 500, height: 400 }), false);
});
