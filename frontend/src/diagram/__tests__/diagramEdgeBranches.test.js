import assert from "node:assert/strict";
import test from "node:test";

import {
  buildReactFlowBaseEdges,
  buildReactFlowBaseNodes,
  parentOfPath,
  reactFlowNodeId,
  resolveReactFlowEdgeTargetPath,
  resolveReactFlowNodePath,
} from "../reactFlowGraph.js";
import {
  absoluteNodeBox,
  applyRelatedToEdges,
  applySelectionToNodes,
  boxInViewport,
  buildGraphAdjacencyIndex,
  collectRelatedEdgeIds,
  isPathRelated,
} from "../reactFlowSelection.js";
import { renderLayoutGraphToSvg } from "../exportSvg.js";
import {
  buildFallbackBezier,
  escapeXml,
  fmtSvgNumber,
  resolvePortAnchor,
  roundedOrthoPath,
  truncateSvgText,
} from "../svgGeometry.js";
import {
  buildFocusedLayoutGraph,
  focusTopLevelPath,
  normalizeFocusedElkGraph,
} from "../focusGraph.js";
import { buildLayoutProjection } from "../layoutProjection.js";
import {
  createNavigationState,
  focusForSelection,
  modelIdentityForStructure,
  navigate,
  navigationReducer,
} from "../state/navigation.js";
import { layoutGraphWithElkOnly } from "../elkOnlyLayout.js";

test("reactFlowGraph: edge cases for path/id/edge resolution, nested frames, dataCache, and edge types", () => {
  assert.equal(parentOfPath("a.b.c", null), "a.b");
  assert.equal(parentOfPath("root", null), null);
  assert.equal(parentOfPath("", null), null);
  assert.equal(parentOfPath("opaque_child", new Map([["opaque_child", "opaque_parent"]])), "opaque_parent");

  assert.equal(reactFlowNodeId("", new Set(["a"])), "");
  assert.equal(reactFlowNodeId("a", new Set(["a"])), "frame-a");
  assert.equal(reactFlowNodeId("b", new Set(["a"])), "b");
  assert.equal(reactFlowNodeId("a", [{ id: "a" }]), "frame-a");
  assert.equal(reactFlowNodeId("b", [{ id: "a" }]), "b");
  assert.equal(reactFlowNodeId("a", null), "a");

  assert.equal(resolveReactFlowNodePath(null), null);
  assert.equal(resolveReactFlowNodePath({ data: { graphPath: "g1" } }), "g1");
  assert.equal(resolveReactFlowNodePath({ data: { node: { originalPath: "orig" } } }), "orig");
  assert.equal(resolveReactFlowNodePath({ data: { node: { path: "p1" } } }), "p1");
  assert.equal(resolveReactFlowNodePath({ id: "raw-id" }), "raw-id");
  assert.equal(resolveReactFlowNodePath({}), null);

  assert.equal(resolveReactFlowEdgeTargetPath(null), null);
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "hierarchy" } }), null);
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "dataflow", targetGraphPath: "t1" } }), "t1");
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "dataflow", originalTarget: "t2" } }), "t2");
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "dataflow", target: "t3" } }), "t3");
  assert.equal(resolveReactFlowEdgeTargetPath({ target: "t4", data: { kind: "dataflow" } }), "t4");
  assert.equal(resolveReactFlowEdgeTargetPath({ data: { kind: "dataflow" } }), null);

  const graph = {
    root_id: "root",
    containerFrames: [
      { id: "root", x: 0, y: 0, width: 800, height: 600, depth: 0 },
      { id: "root.enc", x: 20, y: 30, width: 400, height: 300, depth: 1, edgeAnchorOffset: 40 },
    ],
    nodes: [
      { path: "root", x: 0, y: 0, width: 800, height: 600, depth: 0 },
      { path: "root.enc", x: 20, y: 30, width: 400, height: 300, depth: 1, originalPath: "orig.enc" },
      { path: "root.enc.blk", x: 40, y: 60, width: 200, height: 80, depth: 2, isCollapsible: true, isExpanded: true },
      { path: "root.out", x: 500, y: 60, width: 180, height: 64, depth: 1, isCollapsible: false, isExpanded: false },
    ],
  };
  const nodeByPath = new Map(graph.nodes.map((n) => [n.path, n]));
  const parentByPath = new Map([["root", null], ["root.enc", "root"], ["root.enc.blk", "root.enc"], ["root.out", "root"]]);
  const cache = new Map([["stale-key", { signature: [], data: {} }]]);
  const diagramHandles = (w, h, d, off) => [{ id: "source", x: w, y: off ?? h / 2, d }];

  const first = buildReactFlowBaseNodes({
    graph,
    nodeByPath,
    parentByPath,
    renderInViewport: true,
    diagramHandles,
    dataCache: cache,
    english: true,
    showGroupToggle: true,
    selectNode: () => {},
    onToggleGroup: () => {},
    nodeLens: { "root.out": { bound: "compute" } },
    activeLenses: new Set(["compute"]),
    matched: new Set(["root.out"]),
    searchActive: true,
    comparisonPaths: new Set(),
  });
  assert.equal(cache.has("stale-key"), false);
  // Second call hits cache reuse path
  const second = buildReactFlowBaseNodes({
    graph,
    nodeByPath,
    parentByPath,
    renderInViewport: false,
    diagramHandles: null,
    dataCache: cache,
    english: false,
    showGroupToggle: false,
    selectNode: null,
    onToggleGroup: null,
  });
  assert.ok(second.baseNodes.length === first.baseNodes.length);
  // Call without dataCache
  const uncached = buildReactFlowBaseNodes({
    graph: { nodes: graph.nodes },
    nodeByPath,
    parentByPath,
  });
  assert.equal(uncached.framePaths.size, 0);

  const edgeRes = buildReactFlowBaseEdges({
    renderEdges: [
      { id: "e1", kind: "dataflow", source: "root.enc.blk", target: "root.out", bendPoints: [{ x: 1, y: 2 }], relation: "kv-projection" },
      { id: "e2", kind: "dataflow", source: "root.enc", target: "root.out", relation: "index-reuse" },
      { id: "e3", kind: "dataflow", source: "root.out", target: "root.enc.blk" },
    ],
    graph,
    nodeByPath,
    parentByPath,
    english: true,
    markerEnd: { type: "arrow" },
  });
  assert.equal(edgeRes.baseEdges[0].type, "msvRoutedEdge");
  assert.equal(edgeRes.baseEdges[1].type, "msvNativeEdge");
  assert.equal(edgeRes.baseEdges[2].type, "msvEdge");
  assert.equal(edgeRes.usesSmartEdges, true);
});

test("reactFlowSelection: hierarchy, cycle guards, incremental snapshots, and viewport math", () => {
  assert.equal(isPathRelated("", "a"), false);
  assert.equal(isPathRelated("a", ""), false);
  assert.equal(isPathRelated("a", "a"), true);
  assert.equal(isPathRelated("a.b", "a"), true);
  assert.equal(isPathRelated("a", "a.b"), true);
  assert.equal(isPathRelated("a", "c"), false);
  const pMap = new Map([["n1", "p1"], ["p1", "root"], ["root", null], ["c1", "c2"], ["c2", "c1"]]);
  assert.equal(isPathRelated("n1", "root", pMap), true);
  assert.equal(isPathRelated("root", "n1", pMap), true);
  assert.equal(isPathRelated("c1", "root", pMap), false);

  const graph = {
    nodes: [
      { id: "root", path: "root", parentId: null },
      { id: "a", path: "a", node: { parent_id: "root" } },
      { id: "b", path: "b", parent_id: "root" },
      { id: "c", path: "c" },
      { path: "" },
    ],
    edges: [
      { id: "h1", kind: "hierarchy", source: "root", target: "a" },
      { id: "bad", kind: "dataflow", source: "", target: "a" },
      { id: "d1", kind: "dataflow", source: "a", target: "b" },
      { id: "d2", kind: "dataflow", source: "b", target: "c" },
    ],
  };
  const idx = buildGraphAdjacencyIndex(graph);
  assert.equal(collectRelatedEdgeIds(null, "a").size, 0);
  assert.equal(collectRelatedEdgeIds(idx, "").size, 0);
  const rel = collectRelatedEdgeIds(idx, "a");
  assert.ok(rel.has("d1") && rel.has("d2"));

  // Dot-path fallback when no explicit parents exist
  const dotIdx = buildGraphAdjacencyIndex({
    nodes: [{ path: "root" }, { path: "root.x" }, { path: "root.x.y" }],
    edges: [{ id: "e1", kind: "dataflow", source: "root.x.y", target: "root.z" }],
  });
  assert.ok(collectRelatedEdgeIds(dotIdx, "root.x").has("e1"));

  const baseNodes = [
    { id: "frame-root", selected: false },
    { id: "a", selected: false },
    { id: "b", selected: false },
  ];
  const baseNodesState = {
    baseNodes,
    nodeIndexById: new Map(baseNodes.map((n, i) => [n.id, i])),
    framePaths: new Set(["root"]),
  };
  const s0 = applySelectionToNodes(null, baseNodesState, null);
  assert.equal(s0.nodes, baseNodes);
  const s1 = applySelectionToNodes(s0, baseNodesState, "root");
  assert.equal(s1.nodes[0].selected, true);
  assert.equal(applySelectionToNodes(s1, baseNodesState, "root"), s1);
  const s2 = applySelectionToNodes(s1, baseNodesState, "a");
  assert.equal(s2.nodes[0].selected, false);
  assert.equal(s2.nodes[1].selected, true);
  const s3 = applySelectionToNodes(s2, baseNodesState, "missing");
  assert.equal(s3.nodes[1].selected, false);

  const baseEdges = [
    { id: "d1", data: { related: false } },
    { id: "d2", data: { related: false } },
  ];
  const baseEdgesState = {
    baseEdges,
    edgeIndexById: new Map(baseEdges.map((e, i) => [e.id, i])),
  };
  const e0 = applyRelatedToEdges(null, baseEdgesState, new Set());
  assert.equal(e0.edges, baseEdges);
  const e1 = applyRelatedToEdges(e0, baseEdgesState, new Set(["d1"]));
  assert.equal(e1.edges[0].data.related, true);
  assert.equal(applyRelatedToEdges(e1, baseEdgesState, new Set(["d1"])), e1);
  const e2 = applyRelatedToEdges(e1, baseEdgesState, new Set(["d2", "missing"]));
  assert.equal(e2.edges[0].data.related, false);
  assert.equal(e2.edges[1].data.related, true);
  const e3 = applyRelatedToEdges(null, baseEdgesState, new Set(["d1"]));
  assert.equal(e3.edges[0].data.related, true);

  const nodeMap = new Map([
    ["p", { id: "p", position: { x: 10, y: 20 }, parentId: "missing" }],
    ["c", { id: "c", position: { x: 5, y: 6 }, parentId: "p", measured: { width: 100, height: 40 } }],
    ["bare", { id: "bare", width: 50, height: 20 }],
  ]);
  const box = absoluteNodeBox(nodeMap.get("c"), (id) => nodeMap.get(id));
  assert.deepEqual(box, { x: 15, y: 26, width: 100, height: 40 });
  const bareBox = absoluteNodeBox(nodeMap.get("bare"), () => null);
  assert.deepEqual(bareBox, { x: 0, y: 0, width: 50, height: 20 });
  assert.equal(boxInViewport(box, { x: 0, y: 0, zoom: 1 }, { width: 500, height: 500 }), true);
  assert.equal(boxInViewport(box, { x: 0, y: 0, zoom: 1 }, { width: 0, height: 500 }), false);
  assert.equal(boxInViewport({ x: 0, y: 0, width: 0, height: 10 }, { x: 0, y: 0, zoom: 1 }, { width: 500, height: 500 }), false);
});

test("svgGeometry & exportSvg: fallback anchors, bezier/ortho, dark/light themes, lenses, comparison, and empty graph", () => {
  assert.equal(escapeXml(`<a & "b" 'c'>`), "&lt;a &amp; &quot;b&quot; &apos;c&apos;&gt;");
  assert.equal(escapeXml(null), "");
  assert.equal(fmtSvgNumber(NaN), "0");
  assert.equal(fmtSvgNumber(-0), "0");
  assert.equal(fmtSvgNumber(12.345), "12.35");
  assert.equal(roundedOrthoPath([], 6), "");
  assert.equal(roundedOrthoPath([{ x: 0, y: 0 }, { x: 10, y: 0 }], 6), "M 0 0 L 10 0");
  assert.ok(roundedOrthoPath([{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }], 6).includes("Q 10 0"));
  assert.equal(truncateSvgText("", 100), "");
  assert.equal(truncateSvgText("short", 100), "short");
  assert.ok(truncateSvgText("a-very-long-label-that-overflows-width", 40, 6).endsWith("…"));

  assert.equal(resolvePortAnchor(null, "in"), null);
  assert.deepEqual(resolvePortAnchor({ x: 10, y: 20, width: 100, height: 40, depth: 2 }, "out"), { x: 60, y: 60 });
  assert.deepEqual(resolvePortAnchor({ x: 10, y: 20, width: 100, height: 40, depth: 2 }, "in"), { x: 60, y: 20 });
  assert.deepEqual(resolvePortAnchor({ x: 10, y: 20, width: 100, height: 40, depth: 1, edgeAnchorOffset: 12 }, "out"), { x: 110, y: 32 });
  assert.deepEqual(resolvePortAnchor({ x: 10, y: 20, depth: 1 }, "in"), { x: 10, y: 20 });

  assert.ok(buildFallbackBezier({ x: 0, y: 0 }, { x: 0, y: 100 }, true).d.startsWith("M 0 0 C"));
  assert.ok(buildFallbackBezier({ x: 0, y: 0 }, { x: 100, y: 0 }, false).d.startsWith("M 0 0 C"));

  // Empty graph returns null cleanly
  assert.equal(renderLayoutGraphToSvg({ nodes: [], edges: [], containerFrames: [] }), null);
  assert.equal(renderLayoutGraphToSvg(null), null);

  // Rich graph exercising dark/light, open group, badges, lenses, comparison, search dimming, bendPoints, fallback bezier, routePoints
  const richGraph = {
    containerFrames: [
      { id: "f1", x: 0, y: 0, width: 500, height: 300, depth: 1, label: "Decoder", classLabel: "Block" },
      { path: "f2", x: NaN, y: NaN, width: NaN, height: NaN, depth: 5 },
    ],
    nodes: [
      {
        path: "n1", x: 20, y: 40, width: 220, height: 80, depth: 1,
        typeClass: "attention", displayName: "Self Attention", fullName: "Self Attention Full",
        isCollapsible: true, isExpanded: true, childCount: 4,
        metaLines: ["qkv", "rope"],
        node: { id: "n1", type: "attention", repeat: 12, attributes: { quant: "fp8" } },
      },
      {
        id: "n2", x: 300, y: 40, width: 200, height: 70, depth: 2,
        typeClass: "unknown_type",
        node: { id: "n2", name: "FFN", type: "ffn" },
      },
      {
        path: "n3", x: NaN, y: NaN, width: NaN, height: NaN, depth: 2,
      },
    ],
    edges: [
      { id: "e_hier", kind: "hierarchy", source: "n1", target: "n2" },
      { id: "e_route", kind: "dataflow", source: "n1", target: "n2", relation: "kv-projection", routePoints: [{ x: 240, y: 60 }, { x: 270, y: 60 }, { x: 300, y: 60 }] },
      { id: "e_bend", kind: "dataflow", source: "n1", target: "n2", relation: "index-reuse", bendPoints: [{ x: 260, y: 90 }] },
      { id: "e_bez", kind: "dataflow", source: "n2", target: "n1", evidence: "module-order" },
      { id: "e_drop", kind: "dataflow", source: "missing1", target: "missing2" },
    ],
  };
  const svgDark = renderLayoutGraphToSvg(richGraph, {
    theme: "dark",
    language: "en",
    selectedPath: "n1",
    matchedPaths: ["n1"],
    searchActive: true,
    comparisonPaths: ["n1"],
    activeLenses: ["vram", "compute", "memory"],
    nodeLens: {
      n1: { bound: "compute", metrics: { vramBytes: 1e9, macs: 1e12, memoryBytes: 5e8 } },
      n2: { bound: "unknown", metrics: { vramBytes: null, macs: null, memoryBytes: null } },
    },
  });
  assert.ok(svgDark.includes("rf-group-frame") && svgDark.includes("rf-edge") && svgDark.includes("msv-arrow-kv"));
  const svgLight = renderLayoutGraphToSvg(richGraph, {
    theme: "light",
    language: "zh",
    selectedPath: "f1",
    activeLenses: new Set(["vram"]),
    nodeLens: { n1: { bound: "memory", metrics: { vramBytes: 1024 } } },
  });
  assert.ok(svgLight.includes("<svg") && svgLight.includes("</svg>"));
});

test("focusGraph, layoutProjection, navigation, and elkOnlyLayout edge branches", async () => {
  // focusTopLevelPath fallbacks without graph.nodes
  assert.equal(focusTopLevelPath("", null), null);
  assert.equal(focusTopLevelPath("root", null), null);
  assert.equal(focusTopLevelPath("root.layers.0", null), "root.layers");
  assert.equal(focusTopLevelPath("single", null), null);

  // normalizeFocusedElkGraph pass-through when focusMode false or frame missing
  const nonFocus = { focusMode: false, nodes: [], edges: [], containerFrames: [] };
  assert.equal(normalizeFocusedElkGraph(nonFocus), nonFocus);
  const noFrame = { focusMode: true, focusPath: "missing", nodes: [], edges: [], containerFrames: [] };
  assert.equal(normalizeFocusedElkGraph(noFrame), noFrame);

  // normalizeFocusedElkGraph with incoming & outgoing boundaries and missing endpoint
  const norm = normalizeFocusedElkGraph({
    focusMode: true,
    rootId: "root",
    focusPath: "root.blk",
    containerFrames: [
      { id: "root", x: 0, y: 0, width: 900, height: 600 },
      { id: "root.blk", x: 50, y: 50, width: 300, height: 200 },
    ],
    nodes: [
      { path: "root", x: 0, y: 0, width: 900, height: 600 },
      { path: "root.blk", x: 50, y: 50, width: 300, height: 200 },
      { path: "root.blk.a", x: 80, y: 100, width: 140, height: 50 },
      { path: "root.9000", synthetic: true, boundaryDirection: "in", width: 260, height: 64 },
      { path: "root.9001", synthetic: true, boundaryDirection: "out", width: 220, height: 64 },
    ],
    edges: [
      { id: "e1", source: "root.9000", target: "root.blk" },
      { id: "e2", source: "root.blk.a", target: "root.9001" },
      { id: "e3", source: "root.9000", target: "nonexistent" },
      { id: "e4", source: "root.blk.a", target: "root.blk.a", routePoints: [{ x: 1, y: 2 }], bendPoints: [{ x: 3, y: 4 }] },
    ],
  });
  assert.ok(norm.edges[0].routePoints.length === 2);
  assert.equal(norm.edges[2].routePoints, undefined);
  assert.equal(norm.nodes.some((n) => n.path === "root"), false);

  // buildLayoutProjection with linear & lane modes, depth=0 fallback, numericOrderHint, auxiliary lane
  const projLinear = buildLayoutProjection({
    nodes: [
      { id: "m0", depth: 0, type: "model" },
      { id: "m0.2", parent_id: "m0", type: "mtp" },
      { id: "m0.0", parent_id: "m0", type: "vision" },
      { id: "m0.1", parent_id: "m0", type: "decoder", order: 1 },
      { id: "m0.1.sub", parent_id: "m0.1", type: "attention" },
    ],
  }, { topLevelFlow: "linear" });
  assert.equal(projLinear.graphRootId, "m0");
  assert.equal(projLinear.laneByPath.get("m0.0"), "input");
  assert.equal(projLinear.laneByPath.get("m0.2"), "auxiliary");
  assert.equal(projLinear.laneByPath.get("m0.1.sub"), "main");

  const projLanes = buildLayoutProjection({
    root_id: "root",
    nodes: [
      { path: "root", type: "model" },
      { path: "root.embed", type: "embedding" },
      { path: "root.dec", type: "decoder" },
      { path: "root.dec.attn", type: "attention" },
    ],
  });
  assert.ok(projLanes.layoutChildrenByParent.get("root").includes("__layout_root__.input"));

  // navigation state & reducer edge cases
  assert.equal(modelIdentityForStructure(null), null);
  assert.equal(modelIdentityForStructure({ source: {}, summary: {} }), null);
  assert.equal(modelIdentityForStructure({ source: { kind: "hf", model_id: "m", revision: "r1" } }), "hf::m@r1");
  assert.equal(modelIdentityForStructure({ source: { kind: "local" }, summary: { model_type: "qwen" } }), "local::qwen");

  const navGraph = {
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null },
      { id: "root.a", parent_id: "root" },
      { id: "root.a.x", parent_id: "root.a" },
      { id: "root.b", parent_id: "root" },
    ],
  };
  let st = createNavigationState("id1", "root");
  assert.equal(navigationReducer(st, null), st);
  assert.equal(navigationReducer(st, { type: "UNKNOWN" }), st);
  assert.equal(navigationReducer(st, { type: "SELECT_NODE", graph: navGraph, path: "missing" }), st);
  st = navigationReducer(st, { type: "SELECT_NODE", graph: navGraph, path: "root.a.x" });
  assert.ok(st.expandedGroups.has("root.a"));
  st = navigationReducer(st, { type: "FOCUS_MODULE", path: () => "root.a" });
  assert.equal(st.focusPath, "root.a");
  assert.equal(navigationReducer(st, { type: "FOCUS_MODULE", path: "root.a" }), st);
  // Selecting outside focused subtree clears focusPath
  st = navigationReducer(st, { type: "SELECT_NODE", graph: navGraph, path: "root.b" });
  assert.equal(st.focusPath, null);
  // Back & forward restore history
  st = navigationReducer(st, { type: "RESTORE_HISTORY", graph: navGraph, step: -1 });
  assert.equal(st.selectedPath, "root.a.x");
  assert.equal(navigationReducer(st, { type: "RESTORE_HISTORY", graph: navGraph, step: -5 }), st);
  // Toggle group on & off, empty path no-op
  assert.equal(navigationReducer(st, { type: "TOGGLE_GROUP", path: "" }), st);
  st = navigationReducer(st, { type: "TOGGLE_GROUP", path: "root.a" });
  assert.equal(st.expandedGroups.has("root.a"), false);
  st = navigationReducer(st, { type: "EXPAND_ALL", graph: navGraph });
  assert.ok(st.expandedGroups.has("root.a"));
  st = navigationReducer(st, { type: "SELECT_NODE", graph: navGraph, path: null });
  assert.equal(st.selectedPath, null);
  // Same-model graph refresh filters removed nodes from history
  const smallerGraph = {
    root_id: "root",
    nodes: [{ id: "root", parent_id: null }, { id: "root.a", parent_id: "root" }],
  };
  st = navigationReducer(st, { type: "SYNC_STRUCTURE", structure: { source: { kind: "hf", model_id: "m" }, graph: smallerGraph }, modelIdentity: "id1" });
  st = navigationReducer(st, { type: "COLLAPSE_ALL", graph: smallerGraph });
  assert.equal(st.selectedPath, null);
  assert.equal(focusForSelection(navGraph, "root.a", "root.a.x"), "root.a");
  assert.equal(navigate({ paths: ["a"], index: 0 }, { path: "a" }).index, 0);

  // layoutGraphWithElkOnly with minimal synthetic graph including auxiliary mtp node & module-order edge
  const elkOut = await layoutGraphWithElkOnly({
    root_id: "root",
    nodes: [
      { path: "root", width: 220, height: 64, depth: 0, isCollapsible: true, isExpanded: true, node: { type: "model" } },
      { path: "root.dec", parentId: "root", width: 220, height: 64, depth: 1, node: { type: "decoder" } },
      { path: "root.mtp", parentId: "root", width: 220, height: 64, depth: 1, node: { type: "mtp" } },
    ],
    edges: [
      { id: "e1", kind: "dataflow", source: "root.dec", target: "root.mtp" },
      { id: "e2", kind: "module-order", source: "root.dec", target: "root.mtp" },
    ],
    containerFrames: [{ id: "root", depth: 0 }],
  });
  assert.ok(elkOut.nodes.length >= 2);

  // buildFocusedLayoutGraph fallback when focusPath is null
  const tinyStructure = {
    graph: {
      root_id: "root",
      nodes: [
        { id: "root", canonical_id: "root", name: "Model", type: "model", parent_id: null },
        { id: "root.dec", canonical_id: "root.dec", name: "Decoder", type: "decoder", parent_id: "root" },
      ],
      edges: [],
    },
  };
  const fallbackFocus = buildFocusedLayoutGraph(tinyStructure, new Set(["root"]), null);
  assert.equal(fallbackFocus.focusMode, undefined);
});
