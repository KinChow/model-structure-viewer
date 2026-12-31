import test from "node:test";
import assert from "node:assert/strict";
import { graphChildren, graphCollapsiblePaths, graphNodeAt, graphShallowChildren, graphShallowNode, graphViewNode } from "./selectors.js";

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
