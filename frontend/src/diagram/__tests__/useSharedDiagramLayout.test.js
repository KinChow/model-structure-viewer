import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { createSharedLayoutController, useSharedDiagramLayout } from "../useSharedDiagramLayout.js";
import { materializeStructureGraph } from "../../structure/graph/materializeStructureGraph.js";

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeGraph(label) {
  return {
    label,
    layoutReady: false,
    nodes: [{ path: "root", fullName: label, x: 0, y: 0, width: 100, height: 60 }],
    edges: [],
    containerFrames: [],
  };
}

function makeStructure(name = "ModelA") {
  return {
    summary: { model_family: name },
    graph: materializeStructureGraph({
      id: name,
      type: "model",
      children: [
        { id: "embed", type: "embedding", children: [] },
        { id: "head", type: "output", children: [] },
      ],
    }),
  };
}

function mountHook(renderFn) {
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE;
  const hooks = [];
  const pendingEffects = [];
  let hookIndex = 0;
  let currentProps;
  let currentResult;

  const dispatcher = {
    useState(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) {
        hooks[idx] = { value: typeof initial === "function" ? initial() : initial };
      }
      const cell = hooks[idx];
      const setState = (next) => {
        const value = typeof next === "function" ? next(cell.value) : next;
        if (!Object.is(cell.value, value)) {
          cell.value = value;
          rerender(currentProps);
        }
      };
      return [cell.value, setState];
    },
    useRef(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) hooks[idx] = { current: initial };
      return hooks[idx];
    },
    useMemo(factory, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        hooks[idx] = { value: factory(), deps };
      }
      return hooks[idx].value;
    },
    useCallback(fn, deps) {
      return dispatcher.useMemo(() => fn, deps);
    },
    useEffect(effect, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        pendingEffects.push({ idx, effect, deps, prevCleanup: prev?.cleanup });
      }
    },
  };

  function depsEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    return a.every((value, i) => Object.is(value, b[i]));
  }

  function runEffects() {
    while (pendingEffects.length > 0) {
      const item = pendingEffects.shift();
      item.prevCleanup?.();
      const cleanup = item.effect();
      hooks[item.idx] = { deps: item.deps, cleanup: typeof cleanup === "function" ? cleanup : undefined };
    }
  }

  function rerender(props) {
    currentProps = props;
    hookIndex = 0;
    const prevH = internals.H;
    internals.H = dispatcher;
    try {
      currentResult = renderFn(props);
    } finally {
      internals.H = prevH;
    }
    runEffects();
    return currentResult;
  }

  function unmount() {
    for (const hook of hooks) {
      if (hook && typeof hook.cleanup === "function") hook.cleanup();
    }
  }

  return {
    render: rerender,
    result: () => currentResult,
    unmount,
  };
}

test("shared layout controller deduplicates requests across subscribers and compare mode toggles", async () => {
  let layoutCalls = 0;
  const controller = createSharedLayoutController({
    layoutFn: async (baseGraph) => {
      layoutCalls += 1;
      return { ...baseGraph, layoutReady: true, tag: `elk-${baseGraph.label}` };
    },
    normalizeFn: (graph) => graph,
  });

  const baseGraph = makeGraph("kimi-k3");
  const seenByPaneA = [];
  const seenByPaneB = [];
  const unsubA = controller.subscribe((state) => seenByPaneA.push(state));
  const unsubB = controller.subscribe((state) => seenByPaneB.push(state));

  await controller.requestLayout(baseGraph);
  // Toggling compare mode / adding another subscriber with the exact same baseGraph
  // must dispatch 0 extra layout jobs.
  await controller.requestLayout(baseGraph);
  await controller.requestLayout(baseGraph);

  assert.equal(layoutCalls, 1);
  assert.equal(controller.getState().graph.layoutReady, true);
  assert.equal(controller.getState().graph.layoutSource, baseGraph);
  assert.equal(seenByPaneA.at(-1), seenByPaneB.at(-1));
  assert.equal(seenByPaneA.at(-1).graph.tag, "elk-kimi-k3");

  unsubA();
  unsubB();
});

test("shared layout controller coalesces queued intermediate updates to the latest request", async () => {
  const calls = [];
  const gates = new Map();
  const controller = createSharedLayoutController({
    layoutFn: (baseGraph) => {
      calls.push(baseGraph.label);
      const gate = deferred();
      gates.set(baseGraph.label, gate);
      return gate.promise;
    },
    normalizeFn: (graph) => graph,
  });

  const g1 = makeGraph("g1");
  const g2 = makeGraph("g2");
  const g3 = makeGraph("g3");
  const g4 = makeGraph("g4");

  const p1 = controller.requestLayout(g1);
  controller.requestLayout(g2);
  controller.requestLayout(g3);
  const p4 = controller.requestLayout(g4);
  assert.equal(p1, p4);

  // Only g1 has started; g2 and g3 were superseded before execution.
  assert.deepEqual(calls, ["g1"]);

  gates.get("g1").resolve({ ...g1, layoutReady: true, tag: "stale-g1" });
  await new Promise((resolve) => setImmediate(resolve));

  // Stale g1 completion must not overwrite g4's baseGraph, and queue moves straight to g4.
  assert.deepEqual(calls, ["g1", "g4"]);
  assert.equal(controller.getState().baseGraph, g4);
  assert.notEqual(controller.getState().graph.tag, "stale-g1");

  gates.get("g4").resolve({ ...g4, layoutReady: true, tag: "final-g4" });
  await p4;

  assert.deepEqual(calls, ["g1", "g4"]);
  assert.equal(controller.getState().baseGraph, g4);
  assert.equal(controller.getState().graph.layoutSource, g4);
  assert.equal(controller.getState().graph.tag, "final-g4");
});

test("shared layout controller propagates errors and recovers cleanly on subsequent layout", async () => {
  let attempt = 0;
  const controller = createSharedLayoutController({
    layoutFn: async (baseGraph) => {
      attempt += 1;
      if (attempt === 1) throw new Error("ELK worker crashed");
      return { ...baseGraph, layoutReady: true, tag: `ok-${baseGraph.label}` };
    },
    normalizeFn: (graph) => graph,
  });

  const badGraph = makeGraph("bad");
  await controller.requestLayout(badGraph);
  assert.equal(controller.getState().layoutError, "ELK worker crashed");
  assert.equal(controller.getState().graph, badGraph);

  const goodGraph = makeGraph("good");
  await controller.requestLayout(goodGraph);
  assert.equal(controller.getState().layoutError, null);
  assert.equal(controller.getState().graph.layoutReady, true);
  assert.equal(controller.getState().graph.layoutSource, goodGraph);
  assert.equal(controller.getState().graph.tag, "ok-good");
});

test("shared layout controller clears references on null or structure change and ignores stale in-flight work", async () => {
  const gates = [];
  const controller = createSharedLayoutController({
    layoutFn: (baseGraph) => {
      const gate = deferred();
      gates.push({ label: baseGraph.label, gate });
      return gate.promise;
    },
    normalizeFn: (graph) => graph,
  });

  const g1 = makeGraph("model-1");
  const p1 = controller.requestLayout(g1);
  gates[0].gate.resolve({ ...g1, layoutReady: true, bigPayload: new Array(10).fill(1) });
  await p1;
  assert.ok(controller.getState().graph.bigPayload);

  // Switching to a new structure drops the previous large layout immediately.
  const g2 = makeGraph("model-2");
  const p2 = controller.requestLayout(g2, { resetPrevious: true });
  assert.equal(controller.getState().graph, g2);
  assert.equal(controller.getState().graph.bigPayload, undefined);

  // Clearing while g2 is in-flight drops everything and ignores g2's late completion.
  controller.requestLayout(null);
  assert.deepEqual(controller.getState(), { baseGraph: null, graph: null, layoutError: null });

  gates[1].gate.resolve({ ...g2, layoutReady: true });
  await p2;
  assert.deepEqual(controller.getState(), { baseGraph: null, graph: null, layoutError: null });
});

test("useSharedDiagramLayout hook computes layout once and dispatches 0 extra jobs on compare/lens changes", async () => {
  let layoutCalls = 0;
  const structureA = makeStructure("ModelA");
  const structureB = makeStructure("ModelB");
  const expanded = new Set(["root"]);

  const hook = mountHook((props) => useSharedDiagramLayout({
    structure: props.structure,
    expandedGroups: props.expandedGroups,
    focusPath: props.focusPath,
    layoutFn: async (baseGraph) => {
      layoutCalls += 1;
      return { ...baseGraph, layoutReady: true, pass: layoutCalls };
    },
  }));

  hook.render({ structure: structureA, expandedGroups: expanded, focusPath: null, compareMode: "off", lens: "vram" });
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(layoutCalls, 1);
  const firstResult = hook.result();
  assert.equal(firstResult.graph.layoutReady, true);
  assert.equal(firstResult.graph.layoutSource, firstResult.baseGraph);

  // Simulate compare toggle, chip/plan change, and lens change: 0 new layout jobs.
  hook.render({ structure: structureA, expandedGroups: expanded, focusPath: null, compareMode: "chip", lens: "compute" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(layoutCalls, 1);
  assert.equal(hook.result().graph, firstResult.graph);

  // Switching back from compare mode: 0 new layout jobs.
  hook.render({ structure: structureA, expandedGroups: expanded, focusPath: null, compareMode: "off", lens: "vram" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(layoutCalls, 1);

  // Changing structure drops previous graph and dispatches 1 new job.
  hook.render({ structure: structureB, expandedGroups: expanded, focusPath: null, compareMode: "chip", lens: "vram" });
  assert.notEqual(hook.result().graph, firstResult.graph);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(layoutCalls, 2);
  assert.equal(hook.result().graph.layoutReady, true);

  // Clearing structure drops references.
  hook.render({ structure: null, expandedGroups: expanded, focusPath: null, compareMode: "off", lens: "vram" });
  assert.deepEqual(hook.result(), { baseGraph: null, graph: null, layoutError: null });

  hook.unmount();
});
