import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { PRESET_VIEWS, useWorkspaceViewState } from "../useWorkspaceViewState.js";

test("useWorkspaceViewState applies presets, persists custom transitions, and resets focusPath on structure change", () => {
  const storage = new Map();
  const prevLocalStorage = globalThis.localStorage;
  globalThis.localStorage = {
    getItem: (key) => (storage.has(key) ? storage.get(key) : null),
    setItem: (key, value) => storage.set(key, String(value)),
  };

  try {
    storage.set("msv-view-preset", "planning");
    const s1 = { graph: { nodes: [] } };
    const s2 = { graph: { nodes: [{ id: "root" }] } };
    const hook = mountHook((props) => useWorkspaceViewState(props), { structure: s1 });

    // Restores saved preset on mount
    assert.equal(hook.result().viewPreset, "planning");
    assert.equal(hook.result().costOpen, PRESET_VIEWS.planning.cost);
    assert.deepEqual([...hook.result().activeLenses], ["vram"]);

    // Focus path sets and resets when structure identity changes
    hook.result().setFocusPath("root.0");
    assert.equal(hook.result().focusPath, "root.0");
    hook.render({ structure: s2 });
    assert.equal(hook.result().focusPath, null);

    // Apply perf preset
    hook.result().applyViewPreset("perf");
    assert.equal(hook.result().viewPreset, "perf");
    assert.equal(hook.result().costOpen, true);
    assert.deepEqual([...hook.result().activeLenses], ["compute", "memory"]);
    assert.equal(storage.get("msv-view-preset"), "perf");

    // Apply structure preset collapses cost and clears lenses
    hook.result().applyViewPreset("structure");
    assert.equal(hook.result().costOpen, false);
    assert.deepEqual([...hook.result().activeLenses], []);

    // Custom preset keeps current state and markViewCustom transitions cleanly
    hook.result().setCostOpen(true);
    hook.result().markViewCustom();
    assert.equal(hook.result().viewPreset, "custom");
    assert.equal(hook.result().costOpen, true);
    hook.result().applyViewPreset("custom");
    assert.equal(hook.result().costOpen, true);

    hook.unmount();
  } finally {
    globalThis.localStorage = prevLocalStorage;
  }
});

test("useWorkspaceViewState tolerates throwing localStorage cleanly", () => {
  const prevLocalStorage = globalThis.localStorage;
  globalThis.localStorage = {
    getItem() { throw new Error("storage blocked"); },
    setItem() { throw new Error("storage blocked"); },
  };
  try {
    const hook = mountHook(() => useWorkspaceViewState());
    assert.equal(hook.result().viewPreset, "custom");
    hook.result().applyViewPreset("planning");
    assert.equal(hook.result().costOpen, true);
    hook.unmount();
  } finally {
    globalThis.localStorage = prevLocalStorage;
  }
});
