// Pure React-free graph adjacency indexing, related-edge traversal, viewport box
// math, and incremental selection/related snapshot diffing for React Flow.
import { parentOfPath } from "./reactFlowGraph.js";

const EMPTY_SET = new Set();

function dotParentPath(path) {
  const index = String(path || "").lastIndexOf(".");
  return index > 0 ? String(path).slice(0, index) : null;
}

function explicitParentOfNode(node) {
  if (node?.parentId !== undefined) return node.parentId;
  if (node?.node?.parent_id !== undefined) return node.node.parent_id;
  if (node?.parent_id !== undefined) return node.parent_id;
  return undefined;
}

function isAncestorOf(candidateAncestor, path, parentByPath) {
  let current = path;
  const seen = new Set();
  while (current && !seen.has(current)) {
    if (current === candidateAncestor) return true;
    seen.add(current);
    current = parentOfPath(current, parentByPath);
  }
  return false;
}

/** Return true if `path` equals, contains, or is contained by `hoveredPath`. */
export function isPathRelated(path, hoveredPath, parentByPath = null) {
  if (!hoveredPath || !path) return false;
  if (path === hoveredPath) return true;
  if (parentByPath && (parentByPath.has(path) || parentByPath.has(hoveredPath))) {
    return isAncestorOf(hoveredPath, path, parentByPath) || isAncestorOf(path, hoveredPath, parentByPath);
  }
  return path.startsWith(`${hoveredPath}.`) || hoveredPath.startsWith(`${path}.`);
}

function setsEqual(a, b) {
  if (a === b) return true;
  if (!a || !b || a.size !== b.size) return false;
  for (const item of a) if (!b.has(item)) return false;
  return true;
}

/** Prebuild per-graph dataflow adjacency and hierarchy indices for fast hover/select lookups. */
export function buildGraphAdjacencyIndex(graph) {
  const incidentEdgesByNode = new Map();
  const neighborPathsByNode = new Map();
  const childrenByParent = new Map();
  const parentByPath = new Map();
  const indexedPaths = new Set();

  const graphNodes = graph?.nodes || [];
  const hasExplicitParents = graphNodes.some((node) => explicitParentOfNode(node) !== undefined);
  for (const node of graphNodes) {
    const path = node?.path || node?.id;
    if (!path) continue;
    const explicit = explicitParentOfNode(node);
    const parent = explicit !== undefined
      ? explicit
      : (hasExplicitParents ? null : dotParentPath(path));
    parentByPath.set(path, parent ?? null);
  }

  const ensurePathTree = (path) => {
    let current = path;
    while (current && !indexedPaths.has(current)) {
      indexedPaths.add(current);
      const parent = parentOfPath(current, parentByPath);
      if (!parentByPath.has(current)) parentByPath.set(current, parent ?? null);
      if (parent) {
        let list = childrenByParent.get(parent);
        if (!list) {
          list = [];
          childrenByParent.set(parent, list);
        }
        list.push(current);
      }
      current = parent;
    }
  };

  for (const node of graphNodes) {
    if (node?.path) ensurePathTree(node.path);
  }
  for (const edge of graph?.edges || []) {
    if (edge?.kind !== "dataflow") continue;
    const { id, source, target } = edge;
    if (!source || !target) continue;
    ensurePathTree(source);
    ensurePathTree(target);
    let srcEdges = incidentEdgesByNode.get(source);
    if (!srcEdges) {
      srcEdges = [];
      incidentEdgesByNode.set(source, srcEdges);
    }
    srcEdges.push(id);
    let tgtEdges = incidentEdgesByNode.get(target);
    if (!tgtEdges) {
      tgtEdges = [];
      incidentEdgesByNode.set(target, tgtEdges);
    }
    tgtEdges.push(id);
    let srcNeighbors = neighborPathsByNode.get(source);
    if (!srcNeighbors) {
      srcNeighbors = [];
      neighborPathsByNode.set(source, srcNeighbors);
    }
    srcNeighbors.push(target);
    let tgtNeighbors = neighborPathsByNode.get(target);
    if (!tgtNeighbors) {
      tgtNeighbors = [];
      neighborPathsByNode.set(target, tgtNeighbors);
    }
    tgtNeighbors.push(source);
  }
  return { incidentEdgesByNode, neighborPathsByNode, childrenByParent, parentByPath };
}

/** Collect all connected dataflow edge IDs reachable from `focusedPath` (and its ancestors/descendants). */
export function collectRelatedEdgeIds(adjacencyIndex, focusedPath) {
  if (!focusedPath || !adjacencyIndex) return EMPTY_SET;
  const { incidentEdgesByNode, neighborPathsByNode, childrenByParent, parentByPath } = adjacencyIndex;
  const visitedNodes = new Set();
  const queue = [];
  const enqueue = (path) => {
    if (!path || visitedNodes.has(path)) return;
    visitedNodes.add(path);
    queue.push(path);
  };
  let current = focusedPath;
  const seenAncestors = new Set();
  while (current && !seenAncestors.has(current)) {
    seenAncestors.add(current);
    enqueue(current);
    current = parentOfPath(current, parentByPath);
  }
  const descStack = [focusedPath];
  while (descStack.length > 0) {
    const nodePath = descStack.pop();
    const children = childrenByParent.get(nodePath);
    if (!children) continue;
    for (const child of children) {
      enqueue(child);
      descStack.push(child);
    }
  }
  const relatedEdges = new Set();
  for (let head = 0; head < queue.length; head += 1) {
    const nodePath = queue[head];
    const incident = incidentEdgesByNode.get(nodePath);
    if (incident) {
      for (const edgeId of incident) relatedEdges.add(edgeId);
    }
    const neighbors = neighborPathsByNode.get(nodePath);
    if (neighbors) {
      for (const neighbor of neighbors) enqueue(neighbor);
    }
  }
  return relatedEdges;
}

/** Incrementally apply `selectedId` to cached base nodes, reusing untouched wrapper objects. */
export function applySelectionToNodes(prevSnapshot, baseNodesState, selectedPath) {
  const { baseNodes, nodeIndexById, framePaths } = baseNodesState;
  const selectedId = selectedPath
    ? (framePaths.has(selectedPath) ? `frame-${selectedPath}` : selectedPath)
    : null;
  if (prevSnapshot && prevSnapshot.baseNodes === baseNodes) {
    if (prevSnapshot.selectedId === selectedId) return prevSnapshot;
    const next = prevSnapshot.nodes.slice();
    if (prevSnapshot.selectedId !== null) {
      const prevIdx = nodeIndexById.get(prevSnapshot.selectedId);
      if (prevIdx !== undefined) next[prevIdx] = baseNodes[prevIdx];
    }
    if (selectedId !== null) {
      const nextIdx = nodeIndexById.get(selectedId);
      if (nextIdx !== undefined) next[nextIdx] = { ...baseNodes[nextIdx], selected: true };
    }
    return { baseNodes, nodes: next, selectedId };
  }
  let next = baseNodes;
  if (selectedId !== null) {
    const nextIdx = nodeIndexById.get(selectedId);
    if (nextIdx !== undefined) {
      next = baseNodes.slice();
      next[nextIdx] = { ...baseNodes[nextIdx], selected: true };
    }
  }
  return { baseNodes, nodes: next, selectedId };
}

/** Incrementally apply `relatedIds` to cached base edges, reusing untouched edge wrappers. */
export function applyRelatedToEdges(prevSnapshot, baseEdgesState, relatedIds) {
  const { baseEdges, edgeIndexById } = baseEdgesState;
  if (prevSnapshot && prevSnapshot.baseEdges === baseEdges) {
    if (setsEqual(prevSnapshot.relatedIds, relatedIds)) return prevSnapshot;
    const next = prevSnapshot.edges.slice();
    for (const id of prevSnapshot.relatedIds) {
      if (!relatedIds.has(id)) {
        const idx = edgeIndexById.get(id);
        if (idx !== undefined) next[idx] = baseEdges[idx];
      }
    }
    for (const id of relatedIds) {
      if (!prevSnapshot.relatedIds.has(id)) {
        const idx = edgeIndexById.get(id);
        if (idx !== undefined) {
          const base = baseEdges[idx];
          next[idx] = { ...base, data: { ...base.data, related: true } };
        }
      }
    }
    return { baseEdges, edges: next, relatedIds: relatedIds.size > 0 ? new Set(relatedIds) : EMPTY_SET };
  }
  let next = baseEdges;
  if (relatedIds.size > 0) {
    next = baseEdges.slice();
    for (const id of relatedIds) {
      const idx = edgeIndexById.get(id);
      if (idx !== undefined) {
        const base = baseEdges[idx];
        next[idx] = { ...base, data: { ...base.data, related: true } };
      }
    }
  }
  return { baseEdges, edges: next, relatedIds: relatedIds.size > 0 ? new Set(relatedIds) : EMPTY_SET };
}

/** Compute absolute canvas coordinates of a possibly nested React Flow node. */
export function absoluteNodeBox(node, getNode) {
  let x = node.position?.x || 0;
  let y = node.position?.y || 0;
  let parentId = node.parentId;
  while (parentId) {
    const parent = getNode(parentId);
    if (!parent) break;
    x += parent.position?.x || 0;
    y += parent.position?.y || 0;
    parentId = parent.parentId;
  }
  return {
    x,
    y,
    width: node.measured?.width || node.width || 0,
    height: node.measured?.height || node.height || 0,
  };
}

/** Return true if a box in canvas coordinates lies fully within the viewport pane. */
export function boxInViewport(box, viewport, pane) {
  const width = pane?.width || 0;
  const height = pane?.height || 0;
  if (!width || !height || !box.width || !box.height) return false;
  const left = box.x * viewport.zoom + viewport.x;
  const top = box.y * viewport.zoom + viewport.y;
  const right = left + box.width * viewport.zoom;
  const bottom = top + box.height * viewport.zoom;
  return left >= 0 && top >= 0 && right <= width && bottom <= height;
}
