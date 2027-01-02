import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import "@xyflow/react/dist/style.css";
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  useStore,
} from "@xyflow/react";
import { SmartEdgeProvider } from "@tisoap/react-flow-smart-edge";
import { isLayoutGraphReady, useSharedDiagramLayout } from "./useSharedDiagramLayout.js";
import {
  buildReactFlowBaseEdges,
  buildReactFlowBaseNodes,
  reactFlowNodeId,
  resolveReactFlowEdgeTargetPath,
  resolveReactFlowNodePath,
} from "./reactFlowGraph.js";
import {
  absoluteNodeBox,
  applyRelatedToEdges,
  applySelectionToNodes,
  boxInViewport,
  buildGraphAdjacencyIndex,
  collectRelatedEdgeIds,
} from "./reactFlowSelection.js";
import { DiagramHoverProvider, getReactFlowRendererTypes } from "./ReactFlowRenderers.jsx";

export {
  applyRelatedToEdges,
  applySelectionToNodes,
  buildGraphAdjacencyIndex,
  collectRelatedEdgeIds,
};

const EMPTY_SET = new Set();
const DATAFLOW_MARKER = { type: MarkerType.ArrowClosed, width: 10, height: 10, color: "#d08a3a" };
const PROGRAMMATIC_MIN_ZOOM = 0.35;
const PROGRAMMATIC_MAX_ZOOM = 1.2;
const HEADER_CENTER_Y = 14;
const VIEWPORT_RENDER_THRESHOLD = 600;
const NO_ROUTING_OBSTACLES = [];

// Predeclare the ports of fixed-size tiles so React Flow can cull nodes
// on their first render and draw routes whose endpoints are offscreen.
function diagramHandles(width, height, depth, anchor = null) {
  if (depth > 1) return [
    { id: "target", type: "target", position: Position.Top, x: width / 2, y: 0, width: 0, height: 0 },
    { id: "source", type: "source", position: Position.Bottom, x: width / 2, y: height, width: 0, height: 0 },
  ];
  const y = anchor ?? height / 2;
  return [
    { id: "target", type: "target", position: Position.Left, x: 0, y, width: 0, height: 0 },
    { id: "source", type: "source", position: Position.Right, x: width, y, width: 0, height: 0 },
  ];
}

function ReactFlowCanvas({ graph, props }) {
  const { fitView, setCenter, setViewport, getNode, getViewport, zoomTo } = useReactFlow();
  const paneWidth = useStore((state) => state.width);
  const paneHeight = useStore((state) => state.height);
  const lastZoom = useRef(props.zoom);
  const lastFitNonce = useRef(props.fitNonce);
  const lastModelKey = useRef(null);
  const lastFocusedPath = useRef(null);
  const lastFocusedGraph = useRef(null);
  const nodeDataCacheRef = useRef(new Map());
  const nodesSnapshotRef = useRef(null);
  const edgesSnapshotRef = useRef(null);

  useEffect(() => {
    if (!props.scrollSync?.group || !props.scrollSyncId) return undefined;
    const entry = { setViewport: (viewport) => setViewport(viewport, { duration: 0 }) };
    props.scrollSync.group.set(props.scrollSyncId, entry);
    return () => props.scrollSync.group.delete(props.scrollSyncId);
  }, [props.scrollSync, props.scrollSyncId, setViewport]);

  const renderEdges = useMemo(() => graph.edges.filter((edge) => edge.kind === "dataflow"), [graph.edges]);
  const matched = props.matchedPaths instanceof Set ? props.matchedPaths : EMPTY_SET;
  const activeRelationPath = props.externalHoveredPath ?? props.hoveredPath ?? props.selectedPath;
  const renderInViewport = graph.nodes.length >= VIEWPORT_RENDER_THRESHOLD;
  const nodeByPath = useMemo(() => new Map(graph.nodes.map((node) => [node.path, node])), [graph.nodes]);
  const adjacencyIndex = useMemo(() => buildGraphAdjacencyIndex(graph), [graph]);
  const selectNode = useCallback((path) => {
    const modelNode = nodeByPath.get(path);
    props.onSelectNode?.(path);
    if (modelNode?.isCollapsible && !modelNode.isExpanded) props.onToggleGroup?.(path);
  }, [nodeByPath, props.onSelectNode, props.onToggleGroup]);
  const relatedDataflowEdges = useMemo(
    () => collectRelatedEdgeIds(adjacencyIndex, activeRelationPath),
    [adjacencyIndex, activeRelationPath],
  );
  const baseNodesState = useMemo(() => buildReactFlowBaseNodes({
    graph,
    nodeByPath,
    parentByPath: adjacencyIndex.parentByPath,
    renderInViewport,
    diagramHandles,
    dataCache: nodeDataCacheRef.current,
    english: props.english,
    showGroupToggle: props.showGroupToggle,
    selectNode,
    onToggleGroup: props.onToggleGroup,
    nodeLens: props.nodeLens,
    activeLenses: props.activeLenses,
    matched,
    searchActive: props.searchActive,
    comparisonPaths: props.comparisonPaths,
  }), [graph, nodeByPath, adjacencyIndex, renderInViewport, props.english, props.showGroupToggle, props.onToggleGroup, props.nodeLens, props.activeLenses, props.searchActive, props.comparisonPaths, matched, selectNode]);
  const nodes = useMemo(() => {
    const snapshot = applySelectionToNodes(nodesSnapshotRef.current, baseNodesState, props.selectedPath);
    nodesSnapshotRef.current = snapshot;
    return snapshot.nodes;
  }, [baseNodesState, props.selectedPath]);
  const baseEdgesState = useMemo(() => buildReactFlowBaseEdges({
    renderEdges,
    graph,
    nodeByPath,
    parentByPath: adjacencyIndex.parentByPath,
    english: props.english,
    markerEnd: DATAFLOW_MARKER,
  }), [renderEdges, graph, nodeByPath, adjacencyIndex, props.english]);
  const edges = useMemo(() => {
    const snapshot = applyRelatedToEdges(edgesSnapshotRef.current, baseEdgesState, relatedDataflowEdges);
    edgesSnapshotRef.current = snapshot;
    return snapshot.edges;
  }, [baseEdgesState, relatedDataflowEdges]);
  const graphRootId = graph.rootId || graph.root_id || "root";
  const modelKey = graph.nodes.find((node) => node.path === graphRootId)?.fullName || graph.nodes[0]?.fullName || "";
  const usesSmartEdges = baseEdgesState.usesSmartEdges;

  useEffect(() => {
    if (!graph.layoutReady) return;
    const modelChanged = modelKey !== lastModelKey.current;
    const fitRequested = props.fitNonce !== lastFitNonce.current;
    if (!modelChanged && !fitRequested) return;
    lastModelKey.current = modelKey;
    lastFitNonce.current = props.fitNonce;
    lastFocusedPath.current = props.selectedPath;
    lastFocusedGraph.current = graph;
    void fitView({
      padding: 0.12,
      duration: 260,
      minZoom: PROGRAMMATIC_MIN_ZOOM,
      maxZoom: PROGRAMMATIC_MAX_ZOOM,
    });
  }, [graph, modelKey, props.fitNonce, props.selectedPath, fitView]);

  useEffect(() => {
    if (props.zoom === lastZoom.current) return;
    const ratio = props.zoom / Math.max(lastZoom.current, 0.1);
    if (ratio > 0) {
      zoomTo(Math.max(0.1, Math.min(2.5, getViewport().zoom * ratio)), { duration: 120 });
    }
    lastZoom.current = props.zoom;
  }, [props.zoom, getViewport, zoomTo]);

  useEffect(() => {
    if (!graph.layoutReady || !props.selectedPath || !paneWidth || !paneHeight) return;
    if (props.fitNonce !== lastFitNonce.current) return;
    const alreadyFocused = lastFocusedPath.current === props.selectedPath && lastFocusedGraph.current === graph;
    if (alreadyFocused) return;
    const node = getNode(reactFlowNodeId(props.selectedPath, graph.containerFrames));
    if (!node) return;
    const box = absoluteNodeBox(node, getNode);
    if (!box.width || !box.height) return;
    lastFocusedPath.current = props.selectedPath;
    lastFocusedGraph.current = graph;
    const viewport = getViewport();
    const headerBox = { x: box.x, y: box.y, width: box.width, height: Math.min(box.height, HEADER_CENTER_Y * 2) };
    if (boxInViewport(headerBox, viewport, { width: paneWidth, height: paneHeight }) && !renderInViewport) return;
    setCenter(box.x + box.width / 2, box.y + HEADER_CENTER_Y, { duration: renderInViewport ? 0 : 200, zoom: viewport.zoom });
  }, [graph, props.selectedPath, props.fitNonce, getNode, getViewport, setCenter, paneWidth, paneHeight]);

  function handleMove(_, viewport) {
    const group = props.scrollSync?.group;
    if (!group || !props.scrollSyncId || group.busy) return;
    group.busy = true;
    group.forEach((entry, id) => { if (id !== props.scrollSyncId) entry.setViewport(viewport); });
    group.busy = false;
  }

  const hoverContext = useMemo(
    () => ({ activeRelationPath, onHover: props.onHoverPathChange, parentByPath: adjacencyIndex.parentByPath }),
    [activeRelationPath, props.onHoverPathChange, adjacencyIndex.parentByPath],
  );
  const { nodeTypes, edgeTypes } = getReactFlowRendererTypes();
  return <DiagramHoverProvider value={hoverContext}><SmartEdgeProvider nodes={usesSmartEdges ? nodes : NO_ROUTING_OBSTACLES}>
    <ReactFlow nodes={nodes} edges={edges} onlyRenderVisibleElements={renderInViewport} nodeTypes={nodeTypes} edgeTypes={edgeTypes} minZoom={0.1} maxZoom={2.5} onMove={handleMove} onNodeClick={(_, node) => { const target = resolveReactFlowNodePath(node); if (target) selectNode(target); }} onEdgeClick={(_, edge) => { const target = resolveReactFlowEdgeTargetPath(edge); if (target) selectNode(target); }} onPaneClick={() => props.onHoverPathChange?.(null)}>
      <Background gap={20} size={1} color={props.english ? "#d7e1ea" : "#253042"} />
      <MiniMap pannable zoomable nodeColor={(node) => node.type === "groupFrame" ? "#8291a2" : "#93a0b2"} />
      <Controls position="top-left" showInteractive={false} />
    </ReactFlow>
  </SmartEdgeProvider></DiagramHoverProvider>;
}

function ReactFlowStructureDiagram(props) {
  const fallbackLayout = useSharedDiagramLayout({
    structure: props.sharedLayout ? null : props.structure,
    expandedGroups: props.expandedGroups,
    focusPath: props.focusPath,
  });
  const layoutState = props.sharedLayout || fallbackLayout;
  const [hoveredPath, setHoveredPath] = useState(null);
  const onHoverPathChange = useCallback((path) => {
    setHoveredPath(path);
    props.onHoverPathChange?.(path);
  }, [props.onHoverPathChange]);
  const { baseGraph, graph, layoutError } = layoutState;
  const enableKeyboardShortcuts = props.enableKeyboardShortcuts ?? true;
  useEffect(() => {
    if (!enableKeyboardShortcuts || !graph) return undefined;
    const onKeyDown = (event) => {
      const target = event.target;
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement || target?.isContentEditable) return;
      const selected = graph.nodes.find((node) => node.path === props.selectedPath);
      if (event.key === "Escape") {
        event.preventDefault();
        if (props.focusMode) props.onExitFocus?.();
        else props.onSelectNode?.(null);
      } else if (event.key === "0") {
        event.preventDefault();
        props.onFit?.();
      } else if ((event.key === "e" || event.key === "E" || event.key === "c" || event.key === "C") && selected?.isCollapsible) {
        const shouldExpand = event.key.toLowerCase() === "e";
        if (selected.isExpanded !== shouldExpand) {
          event.preventDefault();
          props.onToggleGroup?.(selected.path);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enableKeyboardShortcuts, graph, props.selectedPath, props.focusMode, props.onExitFocus, props.onSelectNode, props.onFit, props.onToggleGroup]);
  if (!graph) return null;
  const layoutReady = isLayoutGraphReady({ baseGraph, graph, layoutError });
  return <div className="diagram-frame react-flow-diagram" data-graph-version={graph.graphVersion || "legacy"} data-layout-ready={layoutReady ? "true" : "false"} data-layout-node-count={graph.nodes.length} data-focus-path={props.focusPath || ""} data-active-lenses={[...props.activeLenses].join(",")}>
    {layoutError && <div className="diagram-layout-error" role="alert" title={layoutError}>{props.language === "en" ? "Diagram routing failed" : "图连线路由失败"}: {layoutError}</div>}
    <ReactFlowProvider><ReactFlowCanvas graph={graph} props={{ ...props, english: props.language === "en", hoveredPath, onHoverPathChange }} /></ReactFlowProvider>
  </div>;
}

export default memo(ReactFlowStructureDiagram);
