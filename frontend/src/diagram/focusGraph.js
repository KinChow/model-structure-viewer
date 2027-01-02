import {
  graphChildren,
  graphIsDescendant,
  graphParentId,
  graphTopLevelAncestor,
} from "../structure/graph/selectors.js";
import { layoutGraph } from "./layout.js";

function parentPath(path, graph = null) {
  if (graph?.nodes) return graphParentId(graph, path);
  const index = String(path || "").lastIndexOf(".");
  return index > 0 ? path.slice(0, index) : null;
}

export function focusTopLevelPath(path, graph = null) {
  if (!path) return null;
  if (graph?.nodes) return graphTopLevelAncestor(graph, path);
  if (path === "root") return null;
  const parts = String(path).split(".");
  return parts.length >= 2 ? parts.slice(0, 2).join(".") : null;
}

function isDescendant(path, ancestor, graph = null) {
  if (graph?.nodes) return graphIsDescendant(graph, path, ancestor);
  return path === ancestor || path.startsWith(`${ancestor}.`);
}

function nearestIncluded(path, included, graph = null) {
  let current = path;
  const seen = new Set();
  while (current && !included.has(current)) {
    if (seen.has(current)) return null;
    seen.add(current);
    current = parentPath(current, graph);
  }
  return current;
}

function syntheticBoundaryPath(rootId, index) {
  return `${rootId}.${9000 + index}`;
}

/**
 * Restrict expanded group set to the focused top-level subtree so layoutGraph
 * only expands the active subtree while keeping all external top-level siblings
 * collapsed to O(1) boundary representatives.
 */
function focusedExpandedSet(graph, rootId, focusRoot, expandedGroups) {
  const expanded = new Set([rootId, focusRoot]);
  if (!(expandedGroups instanceof Set) || expandedGroups.size === 0) return expanded;
  if (graph?.nodes) {
    const stack = [focusRoot];
    while (stack.length > 0) {
      const current = stack.pop();
      for (const child of graphChildren(graph, current)) {
        if (expandedGroups.has(child.id)) {
          expanded.add(child.id);
          stack.push(child.id);
        }
      }
    }
    return expanded;
  }
  for (const path of expandedGroups) {
    if (isDescendant(path, focusRoot, null)) expanded.add(path);
  }
  return expanded;
}

/**
 * Build a bounded detail graph for one top-level module.
 *
 * The overview remains the complete ELK graph. Focus mode deliberately keeps
 * only the selected module subtree plus synthetic boundary terminals. Sibling
 * subtrees are never expanded during projection, so deep global expansions stay
 * O(focused subtree) instead of laying out unrelated subtrees.
 */
export function buildFocusedLayoutGraph(structure, expandedGroups, focusPath) {
  const graph = structure?.graph ?? null;
  const rootId = graph?.root_id || "root";
  const focusRoot = focusTopLevelPath(focusPath, graph);
  if (!focusRoot) return layoutGraph(structure, expandedGroups);

  const expanded = focusedExpandedSet(graph, rootId, focusRoot, expandedGroups);
  const laidOut = layoutGraph(structure, expanded);
  const topLevelNodes = laidOut.nodes.filter((node) => (
    graph?.nodes ? graphParentId(graph, node.path) === rootId : node.path.split(".").length === 2
  ));
  const topLevelPaths = new Set(topLevelNodes.map((node) => node.path));
  const included = new Set(
    laidOut.nodes
      .filter((node) => isDescendant(node.path, focusRoot, graph))
      .map((node) => node.path),
  );
  const focusedNodes = laidOut.nodes.filter((node) => included.has(node.path));
  const focusedPaths = new Set(focusedNodes.map((node) => node.path));
  const boundaryNodes = new Map();
  let boundaryIndex = 0;

  const ensureBoundary = (topLevel, direction) => {
    if (!topLevelPaths.has(topLevel) || topLevel === focusRoot) return null;
    const key = `${topLevel}:${direction}`;
    if (!boundaryNodes.has(key)) {
      const source = topLevelNodes.find((node) => node.path === topLevel);
      const order = 9000 + boundaryIndex;
      const path = syntheticBoundaryPath(rootId, boundaryIndex++);
      boundaryNodes.set(key, {
        ...source,
        path,
        parentId: rootId,
        order,
        fullName: source?.fullName || source?.displayName || topLevel,
        displayName: `${direction === "in" ? "input" : "output"} · ${source?.displayName || topLevel}`,
        metaLines: ["external module boundary"],
        width: Math.max(220, source?.width || 220),
        height: 64,
        depth: 1,
        isCollapsible: false,
        isExpanded: false,
        synthetic: true,
        boundaryDirection: direction,
        originalPath: topLevel,
      });
    }
    return boundaryNodes.get(key).path;
  };

  const projected = new Map();
  const addEdge = (edge, source, target) => {
    if (!source || !target || source === target || source === rootId || target === rootId) return;
    const key = JSON.stringify([source, target, edge.kind, edge.relation, edge.label, edge.evidence]);
    const existing = projected.get(key);
    if (existing) {
      existing.originalEdges = [...(existing.originalEdges || [existing.id]), edge.id];
      return;
    }
    const changed = source !== edge.source || target !== edge.target;
    projected.set(key, changed
      ? {
        ...edge,
        source,
        target,
        originalSource: edge.originalSource || edge.source,
        originalTarget: edge.originalTarget || edge.target,
        originalEdges: [edge.id],
      }
      : { ...edge });
  };

  for (const edge of laidOut.edges) {
    const sourceInside = nearestIncluded(edge.source, focusedPaths, graph);
    const targetInside = nearestIncluded(edge.target, focusedPaths, graph);
    const sourceTop = focusTopLevelPath(edge.source, graph);
    const targetTop = focusTopLevelPath(edge.target, graph);
    const sourceExternal = sourceTop && sourceTop !== focusRoot && topLevelPaths.has(sourceTop);
    const targetExternal = targetTop && targetTop !== focusRoot && topLevelPaths.has(targetTop);
    if (targetInside && sourceExternal) {
      addEdge(edge, ensureBoundary(sourceTop, "in"), targetInside);
    } else if (sourceInside && targetExternal) {
      addEdge(edge, sourceInside, ensureBoundary(targetTop, "out"));
    } else if (sourceInside && targetInside) {
      addEdge(edge, sourceInside, targetInside);
    }
  }

  const rootNode = laidOut.nodes.find((node) => node.path === rootId);
  const nodes = [rootNode, ...focusedNodes, ...boundaryNodes.values()].filter(Boolean);
  const nodePaths = new Set(nodes.map((node) => node.path));
  const containerFrames = laidOut.containerFrames.filter((frame) =>
    frame.id === rootId || nodePaths.has(frame.id),
  );
  return {
    ...laidOut,
    rootId,
    nodes,
    edges: [...projected.values()],
    containerFrames,
    focusPath: focusRoot,
    focusMode: true,
  };
}

const FOCUS_FRAME_X = 420;
const FOCUS_FRAME_Y = 120;
const FOCUS_INPUT_X = 80;
const FOCUS_OUTPUT_X = 1240;
const FOCUS_BOUNDARY_Y = 180;
const FOCUS_BOUNDARY_GAP_X = 64;
const FOCUS_BOUNDARY_GAP_Y = 26;

function shiftPoints(points, dx, dy) {
  return points?.map((point) => ({ x: point.x + dx, y: point.y + dy }));
}

function stackBoundaryColumn(nodes, x, startY) {
  const map = new Map();
  let cursorY = startY;
  for (const node of nodes) {
    map.set(node.path, { x, y: cursorY });
    cursorY += Math.max(64, node.height || 64) + FOCUS_BOUNDARY_GAP_Y;
  }
  return map;
}

/**
 * Anchor a focused viewport after ELK has solved its local graph.
 *
 * This is a viewport normalization, not a second layout algorithm: the local
 * ELK geometry and routes are preserved, while the focused shell and external
 * terminals get non-overlapping canvas anchors derived from actual frame and
 * terminal dimensions.
 */
export function normalizeFocusedElkGraph(graph) {
  if (!graph.focusMode) return graph;
  const rootId = graph.rootId || graph.root_id || "root";
  const frame = graph.containerFrames.find((candidate) => candidate.id === graph.focusPath);
  if (!frame) return graph;
  const boundaryNodes = graph.nodes.filter((node) => node.synthetic);
  const incoming = boundaryNodes.filter((node) => node.boundaryDirection === "in");
  const outgoing = boundaryNodes.filter((node) => node.boundaryDirection === "out");
  const maxInputWidth = incoming.reduce((max, node) => Math.max(max, node.width || 220), 0);
  const anchoredFrameX = incoming.length > 0
    ? Math.max(FOCUS_FRAME_X, FOCUS_INPUT_X + maxInputWidth + FOCUS_BOUNDARY_GAP_X)
    : FOCUS_FRAME_X;
  const anchoredOutputX = Math.max(FOCUS_OUTPUT_X, anchoredFrameX + frame.width + FOCUS_BOUNDARY_GAP_X);
  const dx = anchoredFrameX - frame.x;
  const dy = FOCUS_FRAME_Y - frame.y;
  const positions = new Map([
    ...stackBoundaryColumn(incoming, FOCUS_INPUT_X, FOCUS_BOUNDARY_Y),
    ...stackBoundaryColumn(outgoing, anchoredOutputX, FOCUS_BOUNDARY_Y),
  ]);
  const nodes = graph.nodes
    .filter((node) => node.path !== rootId)
    .map((node) => {
      const fixed = positions.get(node.path);
      return fixed
        ? { ...node, ...fixed }
        : { ...node, x: (node.x || 0) + dx, y: (node.y || 0) + dy };
    });
  const frames = graph.containerFrames
    .filter((candidate) => candidate.id !== rootId)
    .map((candidate) => ({
      ...candidate,
      x: candidate.x + dx,
      y: candidate.y + dy,
    }));
  const frameAfter = frames.find((candidate) => candidate.id === graph.focusPath);
  const pointFor = (path, side) => {
    if (path === graph.focusPath && frameAfter) {
      return {
        x: frameAfter.x + (side === "out" ? frameAfter.width : 0),
        y: frameAfter.y + frameAfter.height / 2,
      };
    }
    const node = nodes.find((candidate) => candidate.path === path);
    if (node) {
      return {
        x: node.x + (side === "out" ? node.width : 0),
        y: node.y + node.height / 2,
      };
    }
    return null;
  };
  const edges = graph.edges.map((edge) => {
    const sourceBoundary = positions.has(edge.source);
    const targetBoundary = positions.has(edge.target);
    if (sourceBoundary || targetBoundary) {
      const source = pointFor(edge.source, "out");
      const target = pointFor(edge.target, "in");
      const routePoints = source && target ? [source, target] : undefined;
      return {
        ...edge,
        routePoints,
        bendPoints: routePoints ? [] : undefined,
      };
    }
    return {
      ...edge,
      routePoints: shiftPoints(edge.routePoints, dx, dy),
      bendPoints: shiftPoints(edge.bendPoints, dx, dy),
    };
  });
  return { ...graph, nodes, containerFrames: frames, edges };
}
