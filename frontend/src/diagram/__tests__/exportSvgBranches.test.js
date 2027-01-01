import assert from "node:assert/strict";
import test from "node:test";

import { escapeXml, renderLayoutGraphToSvg, roundedOrthoPath } from "../exportSvg.js";
import {
  buildFocusedLayoutGraph,
  focusTopLevelPath,
  normalizeFocusedElkGraph,
} from "../focusGraph.js";
import {
  formatBytes,
  formatCount,
  formatMacs,
  formatMetric,
  formatQuantity,
  formatRate,
  formatSeconds,
  formatSourceLabel,
} from "../../formatters.js";
import {
  graphAncestors,
  graphCollapsiblePaths,
  graphIncidentEdges,
  graphIsDescendant,
  graphNodeAt,
  graphShallowNode,
  graphTopLevelAncestor,
  graphViewNode,
} from "../../structure/graph/selectors.js";

test("formatters cover all magnitude tiers, invalid inputs, circular objects, and bilingual fallbacks", () => {
  assert.equal(formatCount(null), null);
  assert.equal(formatCount(NaN), null);
  assert.equal(formatCount(500), "500");
  assert.equal(formatCount(2500), "2.5K");
  assert.equal(formatCount(3_500_000, { largeDigits: 2 }), "3.50M");
  assert.equal(formatCount(4_500_000_000), "4.5B");

  assert.equal(formatBytes(NaN), "-");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2048 B");
  assert.equal(formatBytes(2048, { includeKib: true }), "2.0 KiB");
  assert.equal(formatBytes(5 * 1024 ** 2), "5.0 MiB");
  assert.equal(formatBytes(3 * 1024 ** 3), "3.00 GiB");

  assert.equal(formatMetric(Infinity), null);
  assert.equal(formatMetric(42), "42");
  assert.equal(formatMetric(2e6), "2.0M");
  assert.equal(formatMetric(3e9), "3.00G");
  assert.equal(formatMetric(4e12), "4.00T");

  assert.equal(formatQuantity(undefined), "-");
  assert.equal(formatQuantity(99), "99");
  assert.equal(formatQuantity(5e6), "5.0 M");
  assert.equal(formatQuantity(6e9), "6.00 G");
  assert.equal(formatQuantity(7e12), "7.00 T");

  assert.equal(formatMacs(null), "-");
  assert.equal(formatMacs(5e5), "0.5 M");
  assert.equal(formatMacs(5e9), "5.00 G");
  assert.equal(formatMacs(5e12), "5.00 T");

  assert.equal(formatSeconds(NaN), "-");
  assert.equal(formatSeconds(0.0123), "12.30 ms");
  assert.equal(formatSeconds(2.5), "2.50 s");

  assert.equal(formatRate(NaN), "-");
  assert.equal(formatRate(500e6), "500.0 MB/s");
  assert.equal(formatRate(200e9), "200.0 GB/s");
  assert.equal(formatRate(3.35e12), "3.35 TB/s");

  assert.equal(formatSourceLabel(null, "zh"), "未知");
  assert.equal(formatSourceLabel("", "en"), "unknown");
  assert.equal(formatSourceLabel("hf", "en"), "hf");
  assert.equal(formatSourceLabel(123, "en"), "123");
  assert.equal(formatSourceLabel({ kind: "local" }), "local");
  assert.equal(formatSourceLabel({ label: "Custom" }), "Custom");
  assert.equal(formatSourceLabel({ name: "Named" }), "Named");
  const circular = { a: 1 };
  circular.self = circular;
  assert.match(formatSourceLabel(circular), /\[Circular\]/);
  const unserializable = { bad: 1n };
  assert.equal(formatSourceLabel(unserializable, "en"), "unknown");
});

test("exportSvg covers dark/light themes, edge styles, lens overlays, comparison highlights, search dimming, and edge-case geometry", () => {
  assert.equal(escapeXml(`<a & "b" 'c'>`), "&lt;a &amp; &quot;b&quot; &apos;c&apos;&gt;");
  assert.equal(roundedOrthoPath(null), "");
  assert.equal(roundedOrthoPath([{ x: 0, y: 0 }]), "");
  assert.equal(roundedOrthoPath([{ x: 0, y: 0 }, { x: 10, y: 20 }]), "M 0 0 L 10 20");
  assert.ok(roundedOrthoPath([{ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 20 }]).includes("Q 20 0"));

  assert.equal(renderLayoutGraphToSvg(null), null);
  assert.equal(renderLayoutGraphToSvg({ nodes: [], containerFrames: [] }), null);
  assert.equal(renderLayoutGraphToSvg({ nodes: [{ id: "n", x: NaN, y: NaN }] }), null);
  // Fallback graph width/height when node coords are NaN
  const fallbackSvg = renderLayoutGraphToSvg({
    width: 300,
    height: 200,
    nodes: [{ id: "n", x: NaN, y: NaN, width: 100, height: 60 }],
  });
  assert.ok(fallbackSvg.includes("<svg"));

  const layoutGraph = {
    containerFrames: [
      { id: "root", x: 0, y: 0, width: 900, height: 400, depth: 0, label: "Model", classLabel: "DemoLM" },
      { id: "root.1", x: 300, y: 40, width: 420, height: 300, depth: 2, label: "Decoder" },
    ],
    nodes: [
      { id: "root", path: "root", x: 0, y: 0, width: 900, height: 400, depth: 0, isCollapsible: true, isExpanded: true },
      {
        id: "root.0", path: "root.0", x: 30, y: 80, width: 200, height: 90, depth: 1, typeClass: "embedding",
        displayName: "Embedding Layer With A Very Long Display Title For Truncation",
        fullName: "Embedding Full",
        metaLines: ["line 1", "line 2", "line 3", "line 4", "line 5"],
        node: { type: "embedding", repeat: 2, attributes: { range: "0..1", operator_id: "linear" } },
        childCount: 3,
      },
      {
        id: "root.1.0", path: "root.1.0", x: 340, y: 90, width: 200, height: 80, depth: 2, typeClass: "attention",
        displayName: "Attention",
        edgeAnchorOffset: 24,
        metaLines: ["heads=16"],
        node: { type: "attention", attributes: { operator_id: "sdpa_attention" } },
      },
      {
        id: "root.1.1", path: "root.1.1", x: 340, y: 200, width: 200, height: 80, depth: 2, typeClass: "mlp",
        displayName: "MLP",
        node: { type: "mlp", attributes: { operator_id: "swiglu" } },
      },
      {
        id: "root.2", path: "root.2", x: 740, y: 80, width: 120, height: 36, depth: 1, typeClass: "unknown_type",
        displayName: "Head",
        isCollapsible: true,
        isExpanded: true,
        node: { type: "output", attributes: {} },
      },
    ],
    edges: [
      { id: "e-skip", kind: "hierarchy", source: "root", target: "root.0" },
      { id: "e-route", kind: "dataflow", source: "root.0", target: "root.1.0", evidence: "declared", routePoints: [{ x: 230, y: 125 }, { x: 280, y: 125 }, { x: 340, y: 125 }] },
      { id: "e-bend", kind: "dataflow", source: "root.1.0", target: "root.1.1", relation: "kv-projection", bendPoints: [{ x: 440, y: 185 }] },
      { id: "e-vert", kind: "dataflow", source: "root.1.0", target: "root.1.1", relation: "index-reuse" },
      { id: "e-horiz", kind: "dataflow", source: "root.0", target: "root.2", evidence: "module-order" },
      { id: "e-shape", kind: "dataflow", source: "root.0", target: "root.2", evidence: "shape-match" },
      { id: "e-missing", kind: "dataflow", source: "missing", target: "root.2" },
    ],
  };

  const nodeLens = {
    "root.0": { bound: "compute", metrics: { macsPerToken: 2e9, memoryBytes: 4096, vramBytes: 8192 } },
    "root.1.0": { bound: "unknown", metrics: { macsPerToken: null, memoryBytes: null, vramBytes: null } },
    "root.1.1": { bound: "memory", metrics: { macsPerToken: 5e6, memoryBytes: 1024, vramBytes: 2048 } },
  };

  const darkSvg = renderLayoutGraphToSvg(layoutGraph, {
    theme: "dark",
    language: "en",
    padding: 20,
    scenarioLabel: "H100 · TP4",
    selectedPath: "root.1",
    nodeLens,
    activeLenses: ["compute", "memory", "vram"],
    comparisonPaths: ["root.0"],
    matchedPaths: ["root.0", "root.1.0"],
    searchActive: true,
  });
  assert.ok(darkSvg.includes("svg-scenario-header"));
  assert.ok(darkSvg.includes("comparison-change"));
  assert.ok(darkSvg.includes("comparison-stable"));
  assert.ok(darkSvg.includes("diagram-lens-values"));
  assert.ok(darkSvg.includes("kv-projection"));
  assert.ok(darkSvg.includes("index-reuse"));

  const lightSvg = renderLayoutGraphToSvg(layoutGraph, {
    theme: "light",
    language: "zh",
    selectedPath: "root.0",
    nodeLens,
  });
  assert.ok(lightSvg.includes("#f8fbfd"));
  assert.ok(lightSvg.includes("selected"));
});

test("focusGraph and selectors cover string fallbacks, boundary deduplication, cycle guards, and edge adjacency", () => {
  assert.equal(focusTopLevelPath(null), null);
  assert.equal(focusTopLevelPath("root"), null);
  assert.equal(focusTopLevelPath("root.1.2.3"), "root.1");

  const graph = {
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null, order: 0, name: "Model", type: "model" },
      { id: "root.0", parent_id: "root", order: 0, name: "Embed", type: "embedding" },
      { id: "root.1", parent_id: "root", order: 1, name: "Decoder", type: "decoder" },
      { id: "root.1.0", parent_id: "root.1", order: 0, name: "Layer", type: "layer" },
      { id: "root.2", parent_id: "root", order: 2, name: "Head", type: "output" },
    ],
    edges: [
      { id: "e1", source: "root.0", target: "root.1.0", kind: "dataflow", evidence: "declared" },
      { id: "e1b", source: "root.0", target: "root.1.0", kind: "dataflow", evidence: "declared" },
      { id: "e2", source: "root.1.0", target: "root.2", kind: "dataflow", evidence: "declared" },
      { id: "e3", source: "root.1.0", target: "root.1.0", kind: "hierarchy", evidence: "declared" },
    ],
  };

  assert.equal(graphNodeAt(graph, null), null);
  assert.deepEqual(graphAncestors(null, "root.1"), []);
  assert.equal(graphTopLevelAncestor(null, "root.1"), null);
  assert.equal(graphTopLevelAncestor(graph, "root"), null);
  assert.equal(graphTopLevelAncestor(graph, "root.1.0"), "root.1");
  assert.equal(graphIsDescendant(graph, "root.1", "root.1"), true);
  assert.equal(graphIsDescendant(graph, null, "root.1"), false);
  assert.equal(graphIsDescendant(null, "root.1.0", "root.1"), false);
  assert.equal(graphIsDescendant(graph, "root.0", "root.1"), false);
  assert.equal(graphIncidentEdges(graph, null).length, 0);
  assert.equal(graphIncidentEdges(graph, "root.1.0").length, 4);
  assert.equal(graphIncidentEdges(graph, "root.1.0", { kind: "dataflow" }).length, 3);
  assert.ok(graphCollapsiblePaths(graph).has("root"));
  assert.equal(graphShallowNode(graph, "missing"), null);
  assert.equal(graphViewNode(graph, "missing"), null);
  assert.equal(graphViewNode(graph, graph.nodes[0]).children.length, 3);

  const structure = { graph };
  const unfocused = buildFocusedLayoutGraph(structure, new Set(["root"]), null);
  assert.equal(unfocused.focusMode, undefined);

  const focused = buildFocusedLayoutGraph(structure, new Set(["root"]), "root.1.0");
  assert.equal(focused.focusMode, true);
  assert.equal(focused.focusPath, "root.1");
  assert.ok(focused.nodes.some((n) => n.synthetic && n.boundaryDirection === "in"));
  assert.ok(focused.nodes.some((n) => n.synthetic && n.boundaryDirection === "out"));

  // normalizeFocusedElkGraph: non-focus, missing frame, and full normalization with shifted edges
  assert.equal(normalizeFocusedElkGraph({ focusMode: false }).focusMode, false);
  const missingFrame = { focusMode: true, focusPath: "nope", containerFrames: [], nodes: [], edges: [] };
  assert.equal(normalizeFocusedElkGraph(missingFrame), missingFrame);
  const normalized = normalizeFocusedElkGraph({
    ...focused,
    containerFrames: focused.containerFrames.map((f) => ({ ...f, x: 10, y: 20, width: 300, height: 200 })),
    edges: focused.edges.map((e) => ({ ...e, bendPoints: [{ x: 15, y: 25 }], routePoints: [{ x: 10, y: 20 }] })),
  });
  assert.ok(normalized.containerFrames.some((f) => f.id === "root.1" && f.x === 420 && f.y === 120));
});
