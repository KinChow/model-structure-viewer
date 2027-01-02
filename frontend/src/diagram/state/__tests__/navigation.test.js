import assert from "node:assert/strict";
import test from "node:test";
import {
  createNavigationState,
  focusForSelection,
  modelIdentityForStructure,
  navigate,
  navigationReducer,
} from "../navigation.js";

const sampleGraph = {
  root_id: "root",
  nodes: [
    { id: "root", parent_id: null, name: "Model" },
    { id: "root.0", parent_id: "root", name: "Embed" },
    { id: "root.1", parent_id: "root", name: "Decoder" },
    { id: "root.1.0", parent_id: "root.1", name: "Layer 0" },
  ],
};

test("navigate and focusForSelection preserve existing history and focus contracts", () => {
  let h = { paths: [], index: -1 };
  h = navigate(h, { path: "root.0" });
  h = navigate(h, { path: "root.1" });
  assert.deepEqual(h, { paths: ["root.0", "root.1"], index: 1 });
  assert.equal(navigate(h, { path: "root.1" }), h);
  const back = navigate(h, { step: -1 });
  assert.equal(back.index, 0);
  assert.equal(navigate(back, { step: -1 }), back);
  assert.equal(focusForSelection(sampleGraph, "root.1", "root.1.0"), "root.1");
  assert.equal(focusForSelection(sampleGraph, "root.1", "root.0"), null);
});

test("navigationReducer handles selection, focus, history restore, and preserves state on same-model graph refresh", () => {
  const idA = modelIdentityForStructure({ source: { kind: "hf", model_id: "org/a" } });
  const idB = modelIdentityForStructure({ source: { kind: "hf", model_id: "org/b" } });
  assert.equal(modelIdentityForStructure(null), null);

  let state = createNavigationState(idA);
  state = navigationReducer(state, { type: "FOCUS_MODULE", path: "root.1" });
  assert.equal(state.focusPath, "root.1");

  state = navigationReducer(state, { type: "SELECT_NODE", graph: sampleGraph, path: "root.1.0" });
  assert.equal(state.selectedPath, "root.1.0");
  assert.equal(state.focusPath, "root.1");
  assert.deepEqual(state.history, { paths: ["root.1.0"], index: 0 });

  // Selecting outside focused module clears focusPath automatically
  state = navigationReducer(state, { type: "SELECT_NODE", graph: sampleGraph, path: "root.0" });
  assert.equal(state.selectedPath, "root.0");
  assert.equal(state.focusPath, null);
  assert.deepEqual(state.history, { paths: ["root.1.0", "root.0"], index: 1 });

  // Missing node in graph is ignored
  assert.equal(navigationReducer(state, { type: "SELECT_NODE", graph: sampleGraph, path: "root.999" }), state);

  // Back in history restores selection
  state = navigationReducer(state, { type: "RESTORE_HISTORY", graph: sampleGraph, step: -1 });
  assert.equal(state.selectedPath, "root.1.0");
  assert.equal(state.history.index, 0);

  // Toggle group pushes to history
  state = navigationReducer(state, { type: "TOGGLE_GROUP", path: "root.1" });
  assert.equal(state.selectedPath, "root.1");
  assert.deepEqual(state.history, { paths: ["root.1.0", "root.1"], index: 1 });

  // Same-model refresh (e.g. background checkpoint truth) preserves history, selection, and valid focus
  state = navigationReducer(state, { type: "FOCUS_MODULE", path: "root.1" });
  const refreshed = navigationReducer(state, {
    type: "REPLACE_GRAPH",
    graph: { ...sampleGraph, nodes: [...sampleGraph.nodes] },
    modelIdentity: idA,
  });
  assert.equal(refreshed.selectedPath, "root.1");
  assert.equal(refreshed.focusPath, "root.1");
  assert.deepEqual(refreshed.history, { paths: ["root.1.0", "root.1"], index: 1 });

  // Switching to a different model resets navigation state completely
  const switched = navigationReducer(refreshed, {
    type: "REPLACE_GRAPH",
    graph: sampleGraph,
    modelIdentity: idB,
  });
  assert.equal(switched.modelIdentity, idB);
  assert.equal(switched.selectedPath, null);
  assert.equal(switched.focusPath, null);
  assert.deepEqual(switched.history, { paths: [], index: -1 });

  // Unknown action is a no-op
  assert.equal(navigationReducer(switched, { type: "UNKNOWN" }), switched);
});

test("navigationReducer preserves history cursor on refresh after back and resets across revision switches", () => {
  // Select a -> b -> c, go back to b (index 1), then refresh graph where a disappeared -> [b, c], index 0 (b)
  let state = createNavigationState("hf::org/X@rev1");
  for (const path of ["a", "b", "c"]) {
    state = navigationReducer(state, { type: "SELECT_NODE", path });
  }
  state = navigationReducer(state, { type: "RESTORE_HISTORY", step: -1 });
  assert.equal(state.selectedPath, "b");
  assert.equal(state.history.index, 1);

  const shrunkGraph = { nodes: [{ id: "b" }, { id: "c" }] };
  const after = navigationReducer(state, {
    type: "REPLACE_GRAPH",
    modelIdentity: "hf::org/X@rev1",
    graph: shrunkGraph,
  });
  assert.deepEqual(after.history, { paths: ["b", "c"], index: 0 });
  assert.equal(after.selectedPath, "b");
  assert.equal(after.history.paths[after.history.index], "b");

  // Going back from index 0 is a no-op (never repeats 'b'); going forward reaches 'c'
  assert.equal(navigationReducer(after, { type: "RESTORE_HISTORY", graph: shrunkGraph, step: -1 }), after);
  const fwd = navigationReducer(after, { type: "RESTORE_HISTORY", graph: shrunkGraph, step: 1 });
  assert.equal(fwd.selectedPath, "c");
  assert.equal(fwd.history.index, 1);

  // Removing intermediate node collapses adjacent duplicate [a, b, a] -> [a]
  let dupState = createNavigationState("hf::org/X@rev1");
  for (const p of ["a", "b", "a"]) dupState = navigationReducer(dupState, { type: "SELECT_NODE", path: p });
  const collapsed = navigationReducer(dupState, {
    type: "REPLACE_GRAPH",
    modelIdentity: "hf::org/X@rev1",
    graph: { nodes: [{ id: "a" }] },
  });
  assert.deepEqual(collapsed.history, { paths: ["a"], index: 0 });
  assert.equal(collapsed.selectedPath, "a");

  // Deleting currently selected node falls back to surviving history cursor
  const deletedSelected = navigationReducer(fwd, {
    type: "REPLACE_GRAPH",
    modelIdentity: "hf::org/X@rev1",
    graph: { nodes: [{ id: "b" }] },
  });
  assert.equal(deletedSelected.selectedPath, "b");
  assert.deepEqual(deletedSelected.history, { paths: ["b"], index: 0 });

  // Different revisions of the same model produce distinct identities and reset navigation
  const idRevA = modelIdentityForStructure({ source: { kind: "hf", model_id: "org/X", revision: "revA" } });
  const idRevB = modelIdentityForStructure({ source: { kind: "hf", model_id: "org/X", revision: "revB" } });
  assert.notEqual(idRevA, idRevB);
  const revReset = navigationReducer(after, {
    type: "REPLACE_GRAPH",
    modelIdentity: "hf::org/X@rev2",
    graph: shrunkGraph,
  });
  assert.equal(revReset.selectedPath, null);
  assert.deepEqual(revReset.history, { paths: [], index: -1 });
});
