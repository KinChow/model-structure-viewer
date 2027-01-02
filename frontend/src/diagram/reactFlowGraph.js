// Pure React Flow graph conversion and interaction path helpers.
// Keeps React Flow node/edge projection, parent-frame nesting, and click
// resolution directly testable without mounting a React Flow canvas.
import { edgePresentation } from "./edgeStyle.js";

const RELATION_HINT = {
  "kv-projection": {
    zh: "CED：解码器全局 KV 由末端编码器隐状态投影",
    en: "CED: decoder global KV projected from final encoder states",
  },
  "index-reuse": {
    zh: "IndexShare：复用前一 full 层生成的 top-k 索引",
    en: "IndexShare: reuse top-k indices from the previous full layer",
  },
};

function dotParentPath(path) {
  const index = String(path || "").lastIndexOf(".");
  return index > 0 ? String(path).slice(0, index) : null;
}

export function parentOfPath(path, parentByPath) {
  if (parentByPath?.has(path)) return parentByPath.get(path);
  return dotParentPath(path);
}

/** Resolve the React Flow internal node ID for a graph path (frames use a disjoint namespace). */
export function reactFlowNodeId(path, framePaths) {
  if (!path) return path;
  if (framePaths instanceof Set) return framePaths.has(path) ? `frame-${path}` : path;
  if (Array.isArray(framePaths)) return framePaths.some((frame) => frame.id === path) ? `frame-${path}` : path;
  return path;
}

/**
 * Resolve the canonical graph path from a React Flow node using explicit metadata
 * (`data.graphPath` / `data.node.originalPath`) rather than stripping string prefixes.
 */
export function resolveReactFlowNodePath(rfNode) {
  if (!rfNode) return null;
  if (rfNode.data?.graphPath) return rfNode.data.graphPath;
  if (rfNode.data?.node?.originalPath) return rfNode.data.node.originalPath;
  if (rfNode.data?.node?.path) return rfNode.data.node.path;
  return rfNode.id ?? null;
}

/** Resolve the target graph path when clicking a React Flow dataflow edge. */
export function resolveReactFlowEdgeTargetPath(rfEdge) {
  if (!rfEdge || rfEdge.data?.kind !== "dataflow") return null;
  return rfEdge.data.targetGraphPath || rfEdge.data.originalTarget || rfEdge.data.target || rfEdge.target || null;
}

/**
 * Convert an ELK/layout graph into React Flow base nodes with stable data caching
 * and explicit `graphPath` metadata (mapping synthetic boundaries to `originalPath`).
 */
export function buildReactFlowBaseNodes({
  graph,
  nodeByPath,
  parentByPath,
  renderInViewport,
  diagramHandles,
  dataCache,
  english,
  showGroupToggle,
  selectNode,
  onToggleGroup,
  nodeLens,
  activeLenses,
  matched,
  searchActive,
  comparisonPaths,
}) {
  const frameByPath = new Map((graph.containerFrames || []).map((frame) => [frame.id, frame]));
  const framePaths = new Set(frameByPath.keys());
  const seen = new Set();
  const stableData = (key, signature, build) => {
    if (!dataCache) return build();
    const prev = dataCache.get(key);
    const reuse = prev && prev.signature.length === signature.length
      && prev.signature.every((value, index) => value === signature[index]);
    const entry = reuse ? prev : { signature, data: build() };
    dataCache.set(key, entry);
    seen.add(key);
    return entry.data;
  };
  const nearestFrame = (path) => {
    let current = parentOfPath(path, parentByPath);
    const seenFrames = new Set();
    while (current && !seenFrames.has(current)) {
      seenFrames.add(current);
      if (frameByPath.has(current)) return current;
      current = parentOfPath(current, parentByPath);
    }
    return null;
  };
  const originForFrame = (frameId) => {
    const frame = frameByPath.get(frameId);
    return frame ? { x: frame.x, y: frame.y } : { x: 0, y: 0 };
  };

  const frames = (graph.containerFrames || []).map((frame) => {
    const parentFrame = nearestFrame(frame.id);
    const parentOrigin = originForFrame(parentFrame);
    const modelNode = nodeByPath.get(frame.id);
    const graphPath = modelNode?.originalPath || frame.id;
    return {
      id: `frame-${frame.id}`,
      type: "groupFrame",
      position: { x: frame.x - parentOrigin.x, y: frame.y - parentOrigin.y },
      parentId: parentFrame ? `frame-${parentFrame}` : undefined,
      width: frame.width,
      height: frame.height,
      measured: { width: frame.width, height: frame.height },
      handles: renderInViewport && diagramHandles
        ? diagramHandles(frame.width, frame.height, frame.depth, frame.edgeAnchorOffset)
        : undefined,
      style: { width: frame.width, height: frame.height },
      data: stableData(
        `frame-${frame.id}`,
        [frame, modelNode, graphPath, english, showGroupToggle, selectNode, onToggleGroup],
        () => ({
          ...frame,
          graphPath,
          node: modelNode,
          english,
          showGroupToggle,
          onSelect: selectNode,
          onToggle: onToggleGroup,
        }),
      ),
      selected: false,
      selectable: true,
      draggable: false,
      connectable: false,
      zIndex: -10,
    };
  });

  const modelNodes = (graph.nodes || []).filter((node) => !frameByPath.has(node.path)).map((node) => {
    const parentFrame = nearestFrame(node.path);
    const parentOrigin = originForFrame(parentFrame);
    const nodeHeight = node.isCollapsible && node.isExpanded ? 28 : node.height;
    const graphPath = node.originalPath || node.path;
    return {
      id: node.path,
      type: "msvNode",
      position: { x: node.x - parentOrigin.x, y: node.y - parentOrigin.y },
      parentId: parentFrame ? `frame-${parentFrame}` : undefined,
      width: node.width,
      height: nodeHeight,
      measured: { width: node.width, height: nodeHeight },
      handles: renderInViewport && diagramHandles
        ? diagramHandles(node.width, nodeHeight, node.depth)
        : undefined,
      style: { width: node.width, height: nodeHeight },
      data: stableData(
        node.path,
        [node, graphPath, english, showGroupToggle, selectNode, onToggleGroup, nodeLens?.[node.path], activeLenses, matched, searchActive, comparisonPaths],
        () => ({
          node,
          graphPath,
          english,
          showGroupToggle,
          onSelect: selectNode,
          onToggle: onToggleGroup,
          nodeLens,
          activeLenses,
          matched,
          searchActive,
          comparisonPaths,
        }),
      ),
      selected: false,
      draggable: false,
      zIndex: 1,
    };
  });

  if (dataCache) {
    for (const key of [...dataCache.keys()]) {
      if (!seen.has(key)) dataCache.delete(key);
    }
  }
  const baseNodes = [...frames, ...modelNodes];
  const nodeIndexById = new Map(baseNodes.map((node, index) => [node.id, index]));
  return { baseNodes, nodeIndexById, framePaths };
}

/** Convert dataflow layout edges into React Flow base edges with explicit target graph metadata. */
export function buildReactFlowBaseEdges({
  renderEdges,
  graph,
  nodeByPath,
  parentByPath,
  english,
  markerEnd,
}) {
  const framePaths = new Set((graph.containerFrames || []).map((frame) => frame.id));
  const targetId = (path) => (framePaths.has(path) ? `frame-${path}` : path);
  const graphRootId = graph.rootId || graph.root_id || "root";
  let usesSmartEdges = false;
  const baseEdges = (renderEdges || []).map((edge) => {
    const sourceNode = nodeByPath.get(edge.source);
    const targetNode = nodeByPath.get(edge.target);
    const presentation = edgePresentation(edge, sourceNode, { english });
    const type = Array.isArray(edge.bendPoints)
      ? "msvRoutedEdge"
      : (framePaths.has(edge.source) || framePaths.has(edge.target) ? "msvNativeEdge" : "msvEdge");
    if (type === "msvEdge") usesSmartEdges = true;
    const sourceParent = parentOfPath(edge.source, parentByPath);
    const isNestedFlow = Boolean(sourceParent && sourceParent !== graphRootId);
    const sourceGraphPath = edge.originalSource || sourceNode?.originalPath || edge.source;
    const targetGraphPath = edge.originalTarget || targetNode?.originalPath || edge.target;
    return {
      id: edge.id,
      source: targetId(edge.source),
      target: targetId(edge.target),
      sourceHandle: "source",
      targetHandle: "target",
      type,
      markerEnd,
      zIndex: 0,
      data: {
        ...edge,
        evidence: presentation.evidence,
        originalSource: sourceGraphPath,
        originalTarget: targetGraphPath,
        sourceGraphPath,
        targetGraphPath,
        flowDirection: isNestedFlow ? "vertical" : "horizontal",
        related: false,
        width: presentation.width,
        presentationClass: presentation.className,
        hint: edge.relation && RELATION_HINT[edge.relation]
          ? RELATION_HINT[edge.relation][english ? "en" : "zh"]
          : presentation.hint,
      },
    };
  });
  const edgeIndexById = new Map(baseEdges.map((edge, index) => [edge.id, index]));
  return { baseEdges, edgeIndexById, usesSmartEdges };
}
