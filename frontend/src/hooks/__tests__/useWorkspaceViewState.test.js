import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { PRESET_VIEWS, useWorkspaceViewState } from "../useWorkspaceViewState.js";

test("useWorkspaceViewState applies presets and persists custom transitions without owning focusPath", () => {
  const storage = new Map();
  const prevLocalStorage = globalThis.localStorage;
  globalThis.localStorage = {
    getItem: (key) => (storage.has(key) ? storage.get(key) : null),
    setItem: (key, value) => storage.set(key, String(value)),
  };

  try {
    storage.set("msv-view-preset", "planning");
    const hook = mountHook(() => useWorkspaceViewState());

    // Restores saved preset on mount
    assert.equal(hook.result().viewPreset, "planning");
    assert.equal(hook.result().costOpen, PRESET_VIEWS.planning.cost);
    assert.deepEqual([...hook.result().activeLenses], ["vram"]);
    assert.equal("focusPath" in hook.result(), false);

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
