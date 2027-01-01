import test from "node:test";
import assert from "node:assert/strict";
import { navigate, focusForSelection } from "./navigation.js";

test("cross-module selection releases focus and branches history", () => {
  const graph = { nodes: [{ id: "a" }, { id: "b", parent_id: "a" }, { id: "ab" }] };
  assert.equal(focusForSelection(graph, "a", "b"), "a");
  assert.equal(focusForSelection(graph, "a", "ab"), null);
  assert.equal(focusForSelection(graph, null, "a"), null);
  let state = { paths: [], index: -1 };
  for (const path of ["a", "b", "b"]) state = navigate(state, { path });
  assert.equal(navigate(state, { step: 1 }), state);
  state = navigate(navigate(state, { step: -1 }), { path: "ab" });
  assert.deepEqual(state, { paths: ["a", "ab"], index: 1 });
});
