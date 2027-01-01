import { graphNodeAt } from "../../structure/graph/selectors.js";

// One history per published graph. Drop forward entries after a new selection.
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
