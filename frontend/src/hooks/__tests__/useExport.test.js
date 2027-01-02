import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { useExport } from "../useExport.js";

function mountHook(renderHook) {
  const states = [];
  const refs = [];
  let stateCursor = 0;
  let refCursor = 0;
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE;
  const prevDispatcher = internals.H;
  const dispatcher = {
    useState(initial) {
      const idx = stateCursor++;
      if (!(idx in states)) states[idx] = typeof initial === "function" ? initial() : initial;
      const setState = (next) => {
        states[idx] = typeof next === "function" ? next(states[idx]) : next;
      };
      return [states[idx], setState];
    },
    useRef(initial) {
      const idx = refCursor++;
      if (!(idx in refs)) refs[idx] = { current: initial };
      return refs[idx];
    },
    useCallback(fn) {
      return fn;
    },
  };
  const render = () => {
    stateCursor = 0;
    refCursor = 0;
    internals.H = dispatcher;
    try {
      return renderHook();
    } finally {
      internals.H = prevDispatcher;
    }
  };
  return { render };
}

test("Stage 5: useExport recovers from transient dynamic import failure and guards async races", async () => {
  let calls = 0;
  let resolveSlow;
  const loadModule = () => {
    calls += 1;
    if (calls === 1) return Promise.reject(new Error("chunk load failed"));
    if (calls === 2) {
      return new Promise((resolve) => {
        resolveSlow = () => resolve({ exportStructure: () => "stale-output" });
      });
    }
    return Promise.resolve({ exportStructure: (_, fmt) => `fresh-${fmt}` });
  };

  const { render } = mountHook(() => useExport({ loadModule }));
  let hook = render();
  await hook.run({ graph: { nodes: [] } }, "mermaid");
  hook = render();
  assert.equal(hook.error, "chunk load failed");

  // Launch slow request, then supersede with fast request -> slow must not overwrite fast
  const slowPromise = hook.run({ graph: { nodes: [] } }, "mermaid");
  hook = render();
  await hook.run({ graph: { nodes: [] } }, "dot");
  resolveSlow();
  await slowPromise;
  hook = render();
  assert.equal(hook.error, "");
  assert.equal(hook.text, "fresh-dot");

  hook.reset();
  hook = render();
  assert.equal(hook.text, "");
});
