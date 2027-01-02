import test from "node:test";
import assert from "node:assert/strict";
import {
  graphAncestors,
  graphChildren,
  graphCollapsiblePaths,
  graphIncidentEdges,
  graphIsDescendant,
  graphNodeAt,
  graphParentId,
  graphShallowChildren,
  graphShallowNode,
  graphShallowNodeWithChildren,
  graphSupportsForwardAnalysis,
  graphTopLevelAncestor,
  graphViewNode,
  isUnsupportedArchitectureGraph,
} from "../selectors.js";

const graph = {
  root_id: "root",
  nodes: [
    { id: "root", canonical_id: "model", name: "Model", parent_id: null, order: 0, type: "model" },
    { id: "root.1", canonical_id: "head", name: "Head", parent_id: "root", order: 1, type: "output" },
    { id: "root.0", canonical_id: "embed", name: "Embed", parent_id: "root", order: 0, type: "embedding" },
    { id: "root.1.0", canonical_id: "proj", name: "Projection", parent_id: "root.1", order: 0, type: "linear" },
  ],
};

test("graph selectors preserve stable graph paths while exposing view children", () => {
  assert.deepEqual(graphChildren(graph, "root").map((node) => node.id), ["root.0", "root.1"]);
  assert.equal(graphNodeAt(graph, "root.1.0").canonical_id, "proj");
  const root = graphViewNode(graph, "root");
  assert.equal(root.id, "model");
  assert.equal(root.path, "root");
  assert.equal(root.children[1].path, "root.1");
  assert.equal(root.children[1].children[0].path, "root.1.0");
});


test("graph index follows replacement nodes and collects expandable parents", () => {
  const snapshot = { ...graph };
  assert.deepEqual([...graphCollapsiblePaths(snapshot)], ["root", "root.1"]);
  assert.equal(graphChildren(snapshot, "root").length, 2);
  snapshot.nodes = snapshot.nodes.filter((node) => !node.id.startsWith("root.1"));
  assert.equal(graphNodeAt(snapshot, "root.1"), null);
  assert.deepEqual(graphChildren(snapshot, "root").map((node) => node.id), ["root.0"]);
  assert.deepEqual([...graphCollapsiblePaths(snapshot)], ["root"]);
});

test("shallow graph selectors project top-level metadata without recursing into children", () => {
  const topLevel = graphShallowChildren(graph, "root");
  assert.deepEqual(topLevel.map((node) => [node.path, node.id, node.name]), [
    ["root.0", "embed", "Embed"],
    ["root.1", "head", "Head"],
  ]);
  for (const node of topLevel) {
    assert.equal("children" in node, false);
  }
  assert.equal(graphShallowNode(graph, "missing"), null);
  assert.equal(graphShallowNode(null), null);
  assert.deepEqual(graphShallowNode(graph, "root.1.0"), {
    id: "proj",
    canonical_id: "proj",
    name: "Projection",
    parent_id: "root.1",
    order: 0,
    type: "linear",
    path: "root.1.0",
  });
});

test("parent_id graph index helpers and adjacency work on arbitrary non-dotted runtime IDs", () => {
  const renamed = {
    root_id: "N0",
    nodes: [
      { id: "N0", canonical_id: "model", name: "Model", parent_id: null, order: 0, type: "model" },
      { id: "N1", canonical_id: "embed", name: "Embed", parent_id: "N0", order: 0, type: "embedding" },
      { id: "N2", canonical_id: "head", name: "Head", parent_id: "N0", order: 1, type: "output" },
      { id: "N3", canonical_id: "proj", name: "Projection", parent_id: "N2", order: 0, type: "linear" },
    ],
    edges: [
      { id: "e1", source: "N1", target: "N2", kind: "dataflow", evidence: "declared" },
      { id: "e2", source: "N2", target: "N3", kind: "contains", evidence: "declared" },
      { id: "e3", source: "N1", target: "N3", kind: "dataflow", evidence: "module-order" },
    ],
  };
  assert.equal(graphParentId(renamed, "N3"), "N2");
  assert.equal(graphParentId(renamed, "N0"), null);
  assert.deepEqual(graphAncestors(renamed, "N3").map((n) => n.id), ["N0", "N2", "N3"]);
  assert.equal(graphTopLevelAncestor(renamed, "N3"), "N2");
  assert.equal(graphTopLevelAncestor(renamed, "N0"), null);
  assert.equal(graphIsDescendant(renamed, "N3", "N2"), true);
  assert.equal(graphIsDescendant(renamed, "N3", "N1"), false);
  assert.equal(graphIncidentEdges(renamed, "N2", { kind: "dataflow" }).length, 1);
  assert.equal(graphIncidentEdges(renamed, "N2").length, 2);
  const shallowParent = graphShallowNodeWithChildren(renamed, "N2");
  assert.equal(shallowParent.children.length, 1);
  assert.equal(shallowParent.children[0].path, "N3");
  assert.equal("children" in shallowParent.children[0], false);
});

test("isUnsupportedArchitectureGraph and graphSupportsForwardAnalysis detect unsupported/skeleton graphs", () => {
  const normal = {
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "model", name: "Model", parent_id: null, order: 0, type: "model" },
      { id: "root.0", canonical_id: "embed", name: "Embed", parent_id: "root", order: 0, type: "embedding" },
    ],
  };
  const unsupported = {
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "model", name: "Model", parent_id: null, order: 0, type: "model", attributes: { structure_scope: "unsupported-architecture" } },
      { id: "root.0", canonical_id: "unsupported_architecture", name: "Unsupported", parent_id: "root", order: 0, type: "unsupported" },
    ],
  };
  assert.equal(isUnsupportedArchitectureGraph(normal), false);
  assert.equal(graphSupportsForwardAnalysis(normal), true);
  assert.equal(isUnsupportedArchitectureGraph(unsupported), true);
  assert.equal(graphSupportsForwardAnalysis(unsupported), false);
  assert.equal(graphSupportsForwardAnalysis(null), false);
});
