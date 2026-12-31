import assert from "node:assert/strict";
import test from "node:test";
import { computeMatches, nodeMatches } from "../match.js";

test("nodeMatches matches name, type, and attributes.class case-insensitively and rejects blank terms", () => {
  const node = { name: "q_proj", type: "linear", attributes: { class: "Qwen3Attention" } };
  assert.equal(nodeMatches(node, ""), false);
  assert.equal(nodeMatches(node, "   "), false);
  assert.equal(nodeMatches(node, null), false);
  assert.equal(nodeMatches(node, "Q_PROJ"), true);
  assert.equal(nodeMatches(node, "LIN"), true);
  assert.equal(nodeMatches(node, "qwen3att"), true);
  assert.equal(nodeMatches(node, "mlp"), false);
  assert.equal(nodeMatches({}, "anything"), false);
});

test("computeMatches supports both Graph IR nodes arrays and legacy tree roots", () => {
  assert.deepEqual([...computeMatches(null, "proj")], []);
  assert.deepEqual([...computeMatches({ nodes: [] }, "   ")], []);

  const graph = {
    nodes: [
      { id: "root", name: "Model", type: "model" },
      { id: "root.0", name: "q_proj", type: "linear" },
      { id: "root.1", name: "mlp", type: "mlp", attributes: { class: "SwiGLUMLP" } },
    ],
  };
  assert.deepEqual([...computeMatches(graph, "proj")], ["root.0"]);
  assert.deepEqual([...computeMatches(graph, "swiglu")], ["root.1"]);

  const tree = {
    name: "Model",
    type: "model",
    children: [
      { name: "embed_tokens", type: "embedding" },
      {
        name: "layers",
        type: "module",
        children: [{ name: "q_proj", type: "linear" }],
      },
    ],
  };
  assert.deepEqual([...computeMatches(tree, "q_proj")], ["root.1.0"]);
  assert.deepEqual([...computeMatches(tree, "embedding")], ["root.0"]);
});
