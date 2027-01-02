import { metaForNode, typeClass } from "./meta.js";
import { graphChildren, graphNodeAt } from "../structure/graph/selectors.js";

const NODE_WIDTH = 260;
const NODE_HEIGHTS = [64, 84, 108];
const NODE_GAP_Y = 18;
const LAYOUT_TOP = 28;
const LAYOUT_LEFT = 28;

function stageForType(type) {
  if (type.includes("embedding") || type.includes("vision")) return "input";
  if (type.includes("projector")) return "representation";
  if (type.includes("decoder") || type.includes("layer")) return "decoder";
  if (type.includes("output") || type.includes("head")) return "output";
  return "model";
}

function projectEdges(graph, visiblePaths) {
  // Memoize the collapsed ancestor for shared edge endpoints and their parents.
  const ancestors = new Map();
  function visibleAncestor(path) {
    if (visiblePaths.has(path)) return path;
    if (!path) return null;
    if (ancestors.has(path)) return ancestors.get(path);
    ancestors.set(path, null);
    const ancestor = visibleAncestor(graphNodeAt(graph, path)?.parent_id);
    ancestors.set(path, ancestor);
    return ancestor;
  }

  const projected = new Map();
  for (const edge of graph.edges || []) {
    const source = visibleAncestor(edge.source);
    const target = visibleAncestor(edge.target);
    if (!source || !target || source === target) continue;
    const key = JSON.stringify([source, target, edge.kind, edge.relation, edge.label, edge.evidence]);
    const existing = projected.get(key);
    if (existing) {
      (existing.originalEdges ??= [existing.id]).push(edge.id);
      continue;
    }
    const changed = source !== edge.source || target !== edge.target;
    projected.set(key, changed ? {
      ...edge, source, target, originalSource: edge.source, originalTarget: edge.target, originalEdges: [edge.id],
    } : { ...edge });
  }
  return [...projected.values()];
}

/** Project the expanded Graph IR hierarchy and assign fallback coordinates while ELK loads. */
export function layoutGraph(structure, expandedGroups) {
  const graph = structure?.graph;
  if (!graph) throw new Error("layoutGraph requires structure.graph");
  const expanded = expandedGroups instanceof Set ? expandedGroups : new Set();
  const nodes = [];
  const framesByPath = new Map();

  function visit(raw, depth, column, stage, row, siblingIndex = 0) {
    const path = raw.id;
    const parentId = raw.parent_id ?? null;
    const order = raw.order ?? siblingIndex;
    const children = graphChildren(graph, path);
    const childCount = children.length;
    const isCollapsible = childCount > 0;
    const isExpanded = !isCollapsible || expanded.has(path);
    const node = { ...raw, id: raw.canonical_id || raw.module_id || path };
    const metaLines = metaForNode(node);
    const height = NODE_HEIGHTS[Math.min(metaLines.length + 1, NODE_HEIGHTS.length - 1)];
    const x = depth === 0 ? LAYOUT_LEFT : LAYOUT_LEFT + 300 + column * 300;
    const y = depth === 0 ? LAYOUT_TOP + 48 : LAYOUT_TOP + row.value++ * (height + NODE_GAP_Y);
    nodes.push({
      node, path, parentId, order, depth, x, y, height, childCount, stage, metaLines,
      width: NODE_WIDTH, typeClass: typeClass(node.type), repeat: node.repeat,
      fullName: node.name, displayName: node.name, isCollapsible, isExpanded,
    });

    const bounds = { left: x, top: y, right: x + NODE_WIDTH, bottom: y + height };
    if (isExpanded && isCollapsible) {
      children.forEach((child, index) => {
        const childBounds = depth === 0
          ? visit(child, 1, index, stageForType(child.type), { value: 0 }, index)
          : visit(child, depth + 1, column, stage, row, index);
        bounds.left = Math.min(bounds.left, childBounds.left);
        bounds.top = Math.min(bounds.top, childBounds.top);
        bounds.right = Math.max(bounds.right, childBounds.right);
        bounds.bottom = Math.max(bounds.bottom, childBounds.bottom);
      });
      framesByPath.set(path, {
        id: path, path, depth, kind: "graph-group",
        x: bounds.left - 14, y: bounds.top - 22,
        width: bounds.right - bounds.left + 28, height: bounds.bottom - bounds.top + 36,
        label: [node.name, node.repeat > 1 ? `×${node.repeat}` : null, node.attributes?.range].filter(Boolean).join(" · "),
      });
    }
    return bounds;
  }

  const rootId = graph.root_id || graph.nodes?.find((candidate) => candidate.parent_id == null)?.id || "root";
  const root = graphNodeAt(graph, rootId);
  if (root) visit(root, 0, 0, stageForType(root.type), null, 0);
  return {
    rootId: root?.id || rootId,
    nodes,
    edges: projectEdges(graph, new Set(nodes.map((node) => node.path))),
    containerFrames: nodes.filter((node) => framesByPath.has(node.path)).map((node) => framesByPath.get(node.path)),
    layoutReady: false,
    graphVersion: graph.version,
  };
}
