/**
 * Layout-only projection.
 *
 * Graph IR remains the source of truth. This projection adds virtual compound
 * parents and lane metadata for ELK; virtual nodes must never be consumed by
 * cost, checkpoint, export, or structure APIs.
 *
 * Hierarchy is derived from explicit `rootId` / `parentId` / `parent_id` / `order`
 * metadata rather than splitting node ID strings on dots. Dot-path splitting is
 * kept solely as a fallback for legacy synthetic fixtures that omit parent links.
 */

const VIRTUAL_ROOT = "__layout_root__";
const LANES = ["input", "main", "auxiliary"];

function nodeType(node) {
  return String(node?.node?.type || node?.type || "").toLowerCase();
}

function laneFor(node) {
  const type = nodeType(node);
  if (type.includes("mtp") || type.includes("dspark") || type.includes("draft")) return "auxiliary";
  if (
    type.includes("embedding")
    || type.includes("vision")
    || type.includes("projector")
    || type.includes("merger")
    || type.includes("encoder")
    || type.includes("fusion")
  ) return "input";
  return "main";
}

function dotParentPath(path) {
  const index = String(path || "").lastIndexOf(".");
  return index < 0 ? null : String(path).slice(0, index);
}

function explicitParentOf(node) {
  if (node?.parentId !== undefined) return node.parentId;
  if (node?.node?.parent_id !== undefined) return node.node.parent_id;
  if (node?.parent_id !== undefined) return node.parent_id;
  return undefined;
}

function resolveGraphRootId(graph, nodes, nodeByPath) {
  if (graph?.rootId && nodeByPath.has(graph.rootId)) return graph.rootId;
  if (graph?.root_id && nodeByPath.has(graph.root_id)) return graph.root_id;
  const explicitRoot = nodes.find((node) => explicitParentOf(node) === null);
  if (explicitRoot) return explicitRoot.path || explicitRoot.id;
  const depthZero = nodes.find((node) => node.depth === 0);
  if (depthZero) return depthZero.path || depthZero.id;
  if (nodeByPath.has("root")) return "root";
  return graph?.rootId || graph?.root_id || (nodes[0] ? (nodes[0].path || nodes[0].id) : "root");
}

function numericOrderHint(node, fallbackIndex) {
  const explicit = node?.order ?? node?.node?.order;
  if (Number.isFinite(explicit)) return explicit;
  const path = String(node?.path || node?.id || "");
  const dot = path.lastIndexOf(".");
  if (dot >= 0) {
    const tail = Number(path.slice(dot + 1));
    if (Number.isFinite(tail)) return tail;
  }
  return fallbackIndex;
}

/**
 * Build a layout-only hierarchy while preserving every Graph IR node path.
 *
 * `parentByPath` is consumed only by layout construction. `laneByPath` is
 * diagnostic metadata and intentionally does not modify Graph IR nodes.
 */
export function buildLayoutProjection(graph, options = {}) {
  const linearTopLevel = options.topLevelFlow === "linear";
  const nodes = graph?.nodes || [];
  const nodeByPath = new Map(nodes.map((node) => [node.path || node.id, node]));
  const indexByPath = new Map(nodes.map((node, index) => [node.path || node.id, index]));
  const graphRootId = resolveGraphRootId(graph, nodes, nodeByPath);
  const hasExplicitParents = nodes.some((node) => explicitParentOf(node) !== undefined);

  const parentByPath = new Map();
  for (const node of nodes) {
    const path = node.path || node.id;
    if (path === graphRootId) continue;
    const explicit = explicitParentOf(node);
    const parent = explicit !== undefined
      ? explicit
      : (hasExplicitParents ? null : dotParentPath(path));
    if (parent != null) parentByPath.set(path, parent);
  }

  const topLevel = nodes
    .filter((node) => {
      const path = node.path || node.id;
      return path !== graphRootId && parentByPath.get(path) === graphRootId;
    })
    .sort((a, b) => {
      const pathA = a.path || a.id;
      const pathB = b.path || b.id;
      const orderDiff = numericOrderHint(a, indexByPath.get(pathA)) - numericOrderHint(b, indexByPath.get(pathB));
      return orderDiff !== 0 ? orderDiff : (indexByPath.get(pathA) - indexByPath.get(pathB));
    });
  const topLevelSet = new Set(topLevel.map((node) => node.path || node.id));

  const virtualNodes = [{
    id: VIRTUAL_ROOT,
    virtual: true,
    kind: "layout-root",
    lane: null,
  }];
  const layoutParentByPath = new Map();
  const layoutChildrenByParent = new Map();
  const laneByPath = new Map();
  const laneIds = new Map(LANES.map((lane) => [lane, `${VIRTUAL_ROOT}.${lane}`]));
  for (const lane of LANES) {
    virtualNodes.push({
      id: laneIds.get(lane),
      parent_id: VIRTUAL_ROOT,
      virtual: true,
      kind: "layout-lane",
      lane,
    });
  }

  for (const node of topLevel) {
    const path = node.path || node.id;
    const lane = laneFor(node);
    laneByPath.set(path, lane);
    layoutParentByPath.set(path, linearTopLevel ? graphRootId : laneIds.get(lane));
  }
  // The model frame remains the visible owner of the virtual lanes. The
  // virtual root is only a projection namespace; it is never rendered.
  for (const lane of LANES) layoutParentByPath.set(laneIds.get(lane), graphRootId);
  layoutParentByPath.set(graphRootId, null);

  // Descendants retain their Graph IR hierarchy. Their top-level ancestor
  // inherits the lane solely for layout constraints and diagnostics.
  const findTopLevelAncestor = (startPath) => {
    let current = startPath;
    const seen = new Set();
    while (current && !seen.has(current)) {
      if (topLevelSet.has(current)) return current;
      seen.add(current);
      current = parentByPath.get(current) ?? null;
    }
    return null;
  };

  for (const node of nodes) {
    const path = node.path || node.id;
    if (path === graphRootId || topLevelSet.has(path)) continue;
    const top = findTopLevelAncestor(path);
    if (top && laneByPath.has(top)) laneByPath.set(path, laneByPath.get(top));
    if (!layoutParentByPath.has(path)) {
      const parent = parentByPath.get(path) ?? null;
      if (parent != null) layoutParentByPath.set(path, parent);
    }
  }
  for (const node of topLevel) {
    const path = node.path || node.id;
    layoutParentByPath.set(path, linearTopLevel ? graphRootId : laneIds.get(laneByPath.get(path)));
  }

  const orderedNodes = [
    ...topLevel,
    ...nodes.filter((node) => {
      const path = node.path || node.id;
      return path !== graphRootId && !topLevelSet.has(path);
    }),
  ];
  for (const node of orderedNodes) {
    const path = node.path || node.id;
    const parent = layoutParentByPath.get(path);
    if (!parent) continue;
    const children = layoutChildrenByParent.get(parent) || [];
    children.push(path);
    layoutChildrenByParent.set(parent, children);
  }
  if (linearTopLevel) {
    const rootChildren = layoutChildrenByParent.get(graphRootId) || [];
    rootChildren.sort((left, right) => {
      const leftAuxiliary = laneByPath.get(left) === "auxiliary" ? 1 : 0;
      const rightAuxiliary = laneByPath.get(right) === "auxiliary" ? 1 : 0;
      return leftAuxiliary - rightAuxiliary;
    });
    layoutChildrenByParent.set(graphRootId, rootChildren);
  }
  for (const lane of LANES) {
    const laneId = laneIds.get(lane);
    const rootChildren = layoutChildrenByParent.get(graphRootId) || [];
    if (!linearTopLevel && !rootChildren.includes(laneId)) rootChildren.push(laneId);
    layoutChildrenByParent.set(graphRootId, rootChildren);
    layoutChildrenByParent.set(laneId, layoutChildrenByParent.get(laneId) || []);
  }
  return {
    version: 1,
    graphVersion: graph.version || graph.graphVersion || 2,
    root_id: VIRTUAL_ROOT,
    graphRootId,
    virtualNodes,
    parentByPath,
    layoutParentByPath,
    layoutChildrenByParent,
    laneByPath,
    laneIds,
    nodeByPath,
  };
}

export { LANES, VIRTUAL_ROOT };
