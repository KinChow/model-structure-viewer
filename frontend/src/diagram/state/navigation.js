import { graphNodeAt } from "../../structure/graph/selectors.js";

// One history per model. Drop forward entries after a new selection.
export function navigate(history, action) {
  if (action.step) {
    const index = history.index + action.step;
    return index >= 0 && index < history.paths.length ? { ...history, index } : history;
  }
  if (!action.path || history.paths[history.index] === action.path) return history;
  const paths = [...history.paths.slice(0, history.index + 1), action.path].slice(-100);
  return { paths, index: paths.length - 1 };
}

export function focusForSelection(graph, focus, path) {
  if (!focus || !path) return focus;
  for (let current = graphNodeAt(graph, path); current; current = graphNodeAt(graph, current.parent_id)) {
    if (current.id === focus) return focus;
  }
  return null;
}

/**
 * Stable model identity used to distinguish same-model evidence refreshes from
 * model or revision switches. Includes revision so switching revisions resets
 * selection/focus/history while late-arriving checkpoint truth preserves them.
 */
export function modelIdentityForStructure(structure) {
  if (!structure) return null;
  const source = structure.source || {};
  const summary = structure.summary || {};
  const id = source.model_id
    || summary.architecture
    || summary.model_family
    || summary.model_type
    || null;
  if (!id) return null;
  const kind = source.kind || "";
  const revision = source.config_revision || source.revision || "";
  return revision ? `${kind}::${id}@${revision}` : `${kind}::${id}`;
}

export function createNavigationState(modelIdentity = null) {
  return {
    modelIdentity,
    selectedPath: null,
    focusPath: null,
    history: { paths: [], index: -1 },
  };
}

/**
 * Filter history against a refreshed graph while preserving the cursor's
 * semantic position (entries before/at the old cursor remain before/at the new
 * cursor, and adjacent duplicates created by removing intermediate nodes collapse).
 */
function filterHistoryForGraph(history, graph) {
  const oldPaths = history?.paths || [];
  const oldIndex = history?.index ?? -1;
  if (!graph?.nodes) {
    return {
      paths: oldPaths,
      index: oldPaths.length > 0 ? Math.min(oldIndex, oldPaths.length - 1) : -1,
    };
  }
  const validPaths = [];
  let nextIndex = -1;
  for (let i = 0; i < oldPaths.length; i += 1) {
    const entry = oldPaths[i];
    if (!graphNodeAt(graph, entry)) continue;
    if (validPaths.length > 0 && validPaths[validPaths.length - 1] === entry) {
      if (i <= oldIndex) nextIndex = validPaths.length - 1;
      continue;
    }
    validPaths.push(entry);
    if (i <= oldIndex) nextIndex = validPaths.length - 1;
  }
  return { paths: validPaths, index: nextIndex };
}

/**
 * Local reducer unifying node selection, module focus, group toggle history,
 * back/forward restoration, and graph replacement (preserving state across
 * same-model late-arriving checkpoint updates).
 */
export function navigationReducer(state, action) {
  if (!action || !action.type) return state;
  switch (action.type) {
    case "SELECT_NODE": {
      const { graph, path } = action;
      if (!path) return { ...state, selectedPath: null };
      if (graph?.nodes && !graphNodeAt(graph, path)) return state;
      return {
        ...state,
        selectedPath: path,
        focusPath: focusForSelection(graph, state.focusPath, path),
        history: navigate(state.history, { path }),
      };
    }
    case "FOCUS_MODULE": {
      const nextFocus = typeof action.path === "function"
        ? action.path(state.focusPath)
        : (action.path ?? null);
      if (nextFocus === state.focusPath) return state;
      return { ...state, focusPath: nextFocus };
    }
    case "TOGGLE_GROUP": {
      if (!action.path) return state;
      return {
        ...state,
        selectedPath: action.path,
        history: navigate(state.history, { path: action.path }),
      };
    }
    case "RESTORE_HISTORY": {
      const nextHistory = navigate(state.history, { step: action.step });
      if (nextHistory === state.history) return state;
      const targetPath = nextHistory.paths[nextHistory.index] ?? null;
      return {
        ...state,
        selectedPath: targetPath,
        focusPath: focusForSelection(action.graph, state.focusPath, targetPath),
        history: nextHistory,
      };
    }
    case "REPLACE_GRAPH": {
      const { graph, modelIdentity } = action;
      const sameModel = Boolean(modelIdentity && state.modelIdentity && modelIdentity === state.modelIdentity);
      if (!sameModel) {
        return createNavigationState(modelIdentity ?? null);
      }
      const nextFocus = state.focusPath && (!graph?.nodes || graphNodeAt(graph, state.focusPath))
        ? state.focusPath
        : null;
      const nextHistory = filterHistoryForGraph(state.history, graph);
      const selectedSurvives = Boolean(state.selectedPath && (!graph?.nodes || graphNodeAt(graph, state.selectedPath)));
      const nextSelected = selectedSurvives
        ? state.selectedPath
        : (nextHistory.index >= 0 ? nextHistory.paths[nextHistory.index] : null);
      return {
        ...state,
        modelIdentity,
        focusPath: nextFocus,
        selectedPath: nextSelected,
        history: nextHistory,
      };
    }
    default:
      return state;
  }
}
