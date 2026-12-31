const indexesByNodes = new WeakMap();
const EMPTY_NODES = Object.freeze([]);

function graphNodes(graph) {
  return Array.isArray(graph?.nodes) ? graph.nodes : EMPTY_NODES;
}

// Published graphs replace their node array when the topology changes.
function graphIndex(graph) {
  const nodes = graphNodes(graph);
  const cached = indexesByNodes.get(nodes);
  if (cached) return cached;

  const byId = new Map();
  const childrenByParent = new Map();
  for (const node of nodes) {
    if (!byId.has(node.id)) byId.set(node.id, node);
    const siblings = childrenByParent.get(node.parent_id);
    if (siblings) siblings.push(node);
    else childrenByParent.set(node.parent_id, [node]);
  }
  for (const children of childrenByParent.values()) {
    children.sort((left, right) => (left.order || 0) - (right.order || 0) || left.id.localeCompare(right.id));
    Object.freeze(children);
  }
  const index = { byId, childrenByParent };
  indexesByNodes.set(nodes, index);
  return index;
}

export function graphNodeAt(graph, path) {
  return path ? graphIndex(graph).byId.get(path) ?? null : null;
}

export function graphChildren(graph, parentId) {
  return graphIndex(graph).childrenByParent.get(parentId) ?? EMPTY_NODES;
}

export function graphCollapsiblePaths(graph) {
  const paths = new Set();
  for (const node of graphNodes(graph)) {
    if (node.parent_id != null) paths.add(node.parent_id);
  }
  return paths;
}

/** Shallow node projection without recursing into descendant subtrees. */
export function graphShallowNode(graphOrNode, path) {
  const node = typeof path === "string" ? graphNodeAt(graphOrNode, path) : (path ?? graphOrNode);
  if (!node) return null;
  return {
    ...node,
    path: node.id,
    id: node.canonical_id || node.module_id || node.id,
  };
}

/** Shallow projection of a parent's direct children for summary lists. */
export function graphShallowChildren(graph, parentId) {
  return graphChildren(graph, parentId).map((node) => graphShallowNode(node));
}

export function graphViewNode(graph, path) {
  const node = typeof path === "string" ? graphNodeAt(graph, path) : path;
  if (!node) return null;
  return {
    ...node,
    path: node.id,
    id: node.canonical_id || node.module_id || node.id,
    children: graphChildren(graph, node.id).map((child) => graphViewNode(graph, child)),
  };
}

export function graphRoot(graph) {
  return graphViewNode(graph, graph?.root_id || "root");
}

/** Physical checkpoint hierarchy without a verified forward model. */
export function isCheckpointSkeletonGraph(graph) {
  const root = graphNodeAt(graph, graph?.root_id ?? "root");
  return root?.attributes?.structure_scope === "checkpoint-skeleton";
}
