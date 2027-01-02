const indexesByNodes = new WeakMap();
const adjacencyByEdges = new WeakMap();
const EMPTY_NODES = Object.freeze([]);
const EMPTY_EDGES = Object.freeze([]);

function graphNodes(graph) {
  return Array.isArray(graph?.nodes) ? graph.nodes : EMPTY_NODES;
}

function graphEdges(graph) {
  return Array.isArray(graph?.edges) ? graph.edges : EMPTY_EDGES;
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

function edgeAdjacency(graph) {
  const edges = graphEdges(graph);
  const cached = adjacencyByEdges.get(edges);
  if (cached) return cached;

  const byNode = new Map();
  const push = (nodeId, edge) => {
    if (!nodeId) return;
    let bucket = byNode.get(nodeId);
    if (!bucket) {
      bucket = [];
      byNode.set(nodeId, bucket);
    }
    bucket.push(edge);
  };
  for (const edge of edges) {
    push(edge.source, edge);
    if (edge.target !== edge.source) push(edge.target, edge);
  }
  for (const list of byNode.values()) Object.freeze(list);
  adjacencyByEdges.set(edges, byNode);
  return byNode;
}

export function graphNodeAt(graph, path) {
  return path ? graphIndex(graph).byId.get(path) ?? null : null;
}

export function graphChildren(graph, parentId) {
  return graphIndex(graph).childrenByParent.get(parentId) ?? EMPTY_NODES;
}

export function graphParentId(graph, id) {
  return graphNodeAt(graph, id)?.parent_id ?? null;
}

export function graphAncestors(graph, id) {
  if (!graph?.nodes || !id) return [];
  const chain = [];
  const seen = new Set();
  let current = graphNodeAt(graph, id);
  while (current && !seen.has(current.id)) {
    seen.add(current.id);
    chain.unshift(current);
    current = current.parent_id ? graphNodeAt(graph, current.parent_id) : null;
  }
  return chain;
}

/** Resolve the direct child of root that contains `id`, using `parent_id` links. */
export function graphTopLevelAncestor(graph, id) {
  if (!graph?.nodes || !id) return null;
  const rootId = graph.root_id || graph.nodes.find((node) => node.parent_id == null)?.id || "root";
  if (id === rootId) return null;
  const seen = new Set();
  let current = graphNodeAt(graph, id);
  while (current && !seen.has(current.id)) {
    seen.add(current.id);
    if (current.parent_id === rootId) return current.id;
    current = current.parent_id ? graphNodeAt(graph, current.parent_id) : null;
  }
  return null;
}

/** True when `nodeId` is `ancestorId` or descends from it via `parent_id` links. */
export function graphIsDescendant(graph, nodeId, ancestorId) {
  if (!nodeId || !ancestorId) return false;
  if (nodeId === ancestorId) return true;
  if (!graph?.nodes) return false;
  const seen = new Set();
  let current = graphNodeAt(graph, nodeId);
  while (current && !seen.has(current.id)) {
    seen.add(current.id);
    if (current.parent_id === ancestorId) return true;
    current = current.parent_id ? graphNodeAt(graph, current.parent_id) : null;
  }
  return false;
}

/** Cached incident edges for a node (optionally filtered by edge.kind). */
export function graphIncidentEdges(graph, nodeId, { kind } = {}) {
  if (!nodeId) return EMPTY_EDGES;
  const all = edgeAdjacency(graph).get(nodeId) ?? EMPTY_EDGES;
  return kind ? all.filter((edge) => edge.kind === kind) : all;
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

/** Shallow node projection with only direct shallow children (avoids recursive subtree cloning). */
export function graphShallowNodeWithChildren(graph, path) {
  const node = typeof path === "string" ? graphNodeAt(graph, path) : path;
  if (!node) return null;
  return {
    ...graphShallowNode(node),
    children: graphShallowChildren(graph, node.id),
  };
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

/** Empty placeholder graph produced for an unregistered/unsupported architecture. */
export function isUnsupportedArchitectureGraph(graph) {
  const root = graphNodeAt(graph, graph?.root_id ?? "root");
  return root?.attributes?.structure_scope === "unsupported-architecture";
}

/** Partial graph built from a supported architecture whose config lacks valid required dimensions. */
export function isIncompleteConfigGraph(graph) {
  const root = graphNodeAt(graph, graph?.root_id ?? "root");
  return root?.attributes?.structure_scope === "incomplete-config";
}

/** True when a Graph IR represents a forward-analyzable model (not skeleton, unsupported, or incomplete). */
export function graphSupportsForwardAnalysis(graph) {
  return Boolean(graph?.nodes?.length)
    && !isCheckpointSkeletonGraph(graph)
    && !isUnsupportedArchitectureGraph(graph)
    && !isIncompleteConfigGraph(graph);
}
