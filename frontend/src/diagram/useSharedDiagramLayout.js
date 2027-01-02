import { useEffect, useMemo, useRef, useState } from "react";
import { layoutGraphWithElkOnly } from "./elkOnlyLayout.js";
import { buildFocusedLayoutGraph, normalizeFocusedElkGraph } from "./focusGraph.js";

/**
 * Pure controller managing deduplicated, single-flight ELK layout requests.
 *
 * Keeps the last completed layout visible across same-structure updates,
 * coalesces queued intermediate requests to the latest graph, and drops large
 * graph references immediately when cleared or reset for a new structure.
 */
export function createSharedLayoutController({
  layoutFn = layoutGraphWithElkOnly,
  normalizeFn = normalizeFocusedElkGraph,
} = {}) {
  let state = {
    baseGraph: null,
    graph: null,
    layoutError: null,
  };
  let running = false;
  let pending = null;
  let activeToken = 0;
  let lastDispatchedBaseGraph = null;
  let currentPromise = Promise.resolve(state);
  const listeners = new Set();

  function notify() {
    for (const listener of [...listeners]) listener(state);
  }

  function setState(next) {
    state = next;
    notify();
  }

  function subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  function clear() {
    activeToken += 1;
    pending = null;
    lastDispatchedBaseGraph = null;
    if (state.baseGraph !== null || state.graph !== null || state.layoutError !== null) {
      setState({ baseGraph: null, graph: null, layoutError: null });
    }
    return state;
  }

  function drainQueue() {
    if (running) return currentPromise;
    running = true;
    currentPromise = (async () => {
      try {
        while (pending) {
          const job = pending;
          pending = null;
          const { baseGraph, token } = job;
          try {
            const laidOut = await layoutFn(baseGraph);
            if (token === activeToken) {
              const normalized = normalizeFn && laidOut ? normalizeFn(laidOut) : laidOut;
              setState({
                baseGraph,
                graph: { ...normalized, layoutSource: baseGraph },
                layoutError: null,
              });
            }
          } catch (error) {
            if (token === activeToken) {
              setState({
                baseGraph: state.baseGraph,
                graph: state.graph,
                layoutError: String(error?.message || error),
              });
            }
          }
        }
      } finally {
        running = false;
      }
      return state;
    })();
    return currentPromise;
  }

  function requestLayout(baseGraph, { resetPrevious = false, force = false } = {}) {
    if (!baseGraph) {
      clear();
      return Promise.resolve(state);
    }
    if (!force && baseGraph === lastDispatchedBaseGraph) {
      return currentPromise;
    }
    lastDispatchedBaseGraph = baseGraph;
    activeToken += 1;
    const token = activeToken;
    const nextGraph = resetPrevious || !state.graph ? baseGraph : state.graph;
    setState({
      baseGraph,
      graph: nextGraph,
      layoutError: resetPrevious ? null : state.layoutError,
    });
    pending = { baseGraph, token };
    return drainQueue();
  }

  return {
    getState: () => state,
    subscribe,
    requestLayout,
    clear,
  };
}

/** True iff the layout graph is settled for the current baseGraph with no layout error. */
export function isLayoutGraphReady(layoutState) {
  const graph = layoutState?.graph;
  const baseGraph = layoutState?.baseGraph;
  return Boolean(
    graph
    && baseGraph
    && graph.layoutReady === true
    && graph.layoutSource === baseGraph
    && !layoutState.layoutError,
  );
}

/**
 * Compute and share one ELK layout across single and compare diagram panes.
 *
 * Only invalidates when `structure`, `expandedGroups`, or `focusPath` changes;
 * compare mode toggles, chip/plan edits, lens switches, and node selection
 * reuse the already-computed layout without dispatching new worker jobs.
 */
export function useSharedDiagramLayout({
  structure,
  expandedGroups,
  focusPath,
  layoutFn = layoutGraphWithElkOnly,
} = {}) {
  const layoutFnRef = useRef(layoutFn);
  layoutFnRef.current = layoutFn;

  const controllerRef = useRef(null);
  if (!controllerRef.current) {
    controllerRef.current = createSharedLayoutController({
      layoutFn: (graph) => layoutFnRef.current(graph),
      normalizeFn: normalizeFocusedElkGraph,
    });
  }
  const controller = controllerRef.current;

  const [snapshot, setSnapshot] = useState(() => controller.getState());
  const committedStructureRef = useRef(structure);

  const baseGraph = useMemo(
    () => (structure?.graph ? buildFocusedLayoutGraph(structure, expandedGroups, focusPath) : null),
    [structure, expandedGroups, focusPath],
  );

  useEffect(() => controller.subscribe(setSnapshot), [controller]);

  useEffect(() => {
    const structureChanged = committedStructureRef.current !== structure;
    committedStructureRef.current = structure;
    if (!baseGraph) {
      controller.clear();
      return;
    }
    void controller.requestLayout(baseGraph, { resetPrevious: structureChanged });
  }, [controller, baseGraph, structure]);

  useEffect(() => () => {
    controller.clear();
  }, [controller]);

  const structureChanged = committedStructureRef.current !== structure;
  return useMemo(() => {
    if (!baseGraph) {
      return { baseGraph: null, graph: null, layoutError: null };
    }
    if (snapshot.baseGraph === baseGraph) {
      return snapshot;
    }
    return {
      baseGraph,
      graph: structureChanged || !snapshot.graph ? baseGraph : snapshot.graph,
      layoutError: structureChanged ? null : snapshot.layoutError,
    };
  }, [baseGraph, snapshot, structureChanged]);
}
