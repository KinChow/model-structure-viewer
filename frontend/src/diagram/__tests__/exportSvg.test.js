import assert from "node:assert/strict";
import test from "node:test";
import { escapeXml, renderLayoutGraphToSvg } from "../exportSvg.js";

/**
 * Lightweight strict XML well-formedness check for Node tests (no DOMParser).
 * Verifies balanced open/close tags, properly quoted attributes, and no raw
 * unescaped `<` or `&` outside valid XML entities.
 */
function assertValidXml(xml) {
  assert.equal(typeof xml, "string");
  assert.ok(xml.startsWith("<svg "), "SVG must start with <svg");
  assert.ok(xml.includes('xmlns="http://www.w3.org/2000/svg"'), "SVG must declare SVG namespace");

  const stack = [];
  const tagRegex = /<(\/?)([a-zA-Z_][\w:-]*)((?:\s+[a-zA-Z_][\w:-]*="[^"]*")*)\s*(\/?)>/g;
  let lastIndex = 0;
  let match;
  while ((match = tagRegex.exec(xml)) !== null) {
    const textChunk = xml.slice(lastIndex, match.index);
    assert.ok(!textChunk.includes("<"), `Unescaped < in text: ${textChunk}`);
    assert.ok(!textChunk.includes(">"), `Unescaped > in text: ${textChunk}`);
    const badAmp = textChunk.replace(/&(amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);/g, "");
    assert.ok(!badAmp.includes("&"), `Unescaped & in text: ${textChunk}`);

    const [, closing, tagName, attrs, selfClosing] = match;
    if (attrs) {
      const attrBadAmp = attrs.replace(/&(amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);/g, "");
      assert.ok(!attrBadAmp.includes("&"), `Unescaped & in attributes of <${tagName}>: ${attrs}`);
    }
    if (closing) {
      const expected = stack.pop();
      assert.equal(tagName, expected, `Mismatched closing tag </${tagName}>, expected </${expected}>`);
    } else if (!selfClosing) {
      stack.push(tagName);
    }
    lastIndex = tagRegex.lastIndex;
  }
  const trailing = xml.slice(lastIndex);
  assert.equal(trailing.trim(), "", `Unexpected trailing content: ${trailing}`);
  assert.deepEqual(stack, [], `Unclosed XML tags remaining: ${stack.join(", ")}`);
}

function parseViewBox(svg) {
  const m = svg.match(/viewBox="([^"]+)"/);
  assert.ok(m, "SVG must contain a viewBox attribute");
  const parts = m[1].split(/\s+/).map(Number);
  assert.equal(parts.length, 4);
  for (const v of parts) assert.ok(Number.isFinite(v), `Non-finite viewBox coordinate: ${m[1]}`);
  return { x: parts[0], y: parts[1], width: parts[2], height: parts[3] };
}

test("renderLayoutGraphToSvg returns null cleanly for empty or null graphs", () => {
  assert.equal(renderLayoutGraphToSvg(null), null);
  assert.equal(renderLayoutGraphToSvg(undefined), null);
  assert.equal(renderLayoutGraphToSvg({ nodes: [], edges: [], containerFrames: [] }), null);
});

test("renderLayoutGraphToSvg XML-escapes special characters in titles, nodes, badges, and edges", () => {
  const graph = {
    nodes: [
      {
        path: "root.0",
        x: 20,
        y: 30,
        width: 240,
        height: 84,
        depth: 1,
        typeClass: "attention",
        displayName: `Q<K&V> "proj" 'A'`,
        fullName: `Attention <Q&K> "Main" 'Layer'`,
        metaLines: [`[B, S, 128] & <mask>`],
        childCount: 0,
        node: {
          type: "attention",
          repeat: 2,
          attributes: { operator_id: "sdpa_<v2>", range: "L0&L1" },
        },
      },
      {
        path: "root.1",
        x: 340,
        y: 30,
        width: 240,
        height: 84,
        depth: 1,
        typeClass: "mlp",
        displayName: "MLP & Gate",
        fullName: "MLP & Gate",
        metaLines: ["[B, S, 256]"],
        childCount: 0,
        node: { type: "mlp" },
      },
    ],
    containerFrames: [],
    edges: [
      {
        id: "root.0=>root.1&next",
        source: "root.0",
        target: "root.1",
        kind: "dataflow",
        evidence: "declared",
        label: `<tensor & "flow">`,
        routePoints: [{ x: 260, y: 72 }, { x: 300, y: 72 }, { x: 340, y: 72 }],
      },
    ],
  };

  const svg = renderLayoutGraphToSvg(graph, {
    title: `Model <Test> & "Demo"`,
    scenarioLabel: `Base · H100 & "TP 2"`,
  });
  assertValidXml(svg);
  assert.ok(svg.includes(escapeXml(`Q<K&V> "proj" 'A'`)));
  assert.ok(svg.includes(escapeXml(`Model <Test> & "Demo"`)));
  assert.ok(svg.includes(escapeXml(`Base · H100 & "TP 2"`)));
  assert.ok(svg.includes('data-edge-id="root.0=&gt;root.1&amp;next"'));
  assert.ok(svg.includes("rf-node-title"));
});

test("renderLayoutGraphToSvg exports all nodes, frames, and routed edges in >650-node graphs without culling", () => {
  const numLayers = 10;
  const opsPerLayer = 70; // 700 leaf nodes + 10 layer frames + root frame = 711 nodes (> 600 culling threshold)
  const nodes = [
    { path: "root", x: 0, y: 0, width: 3400, height: 1800, depth: 0, typeClass: "model", displayName: "KimiK3", isCollapsible: true, isExpanded: true },
  ];
  const containerFrames = [
    { id: "root", x: 0, y: 0, width: 3400, height: 1800, depth: 0, label: "model", classLabel: "KimiK3ForCausalLM" },
  ];
  const edges = [];

  for (let l = 0; l < numLayers; l += 1) {
    const layerPath = `root.${l}`;
    const layerX = 40 + l * 330;
    const layerY = 60;
    const layerH = opsPerLayer * 80 + 80;
    nodes.push({
      path: layerPath,
      x: layerX,
      y: layerY,
      width: 280,
      height: layerH,
      depth: 1,
      typeClass: "layer",
      displayName: `Layer ${l}`,
      isCollapsible: true,
      isExpanded: true,
    });
    containerFrames.push({
      id: layerPath,
      x: layerX,
      y: layerY,
      width: 280,
      height: layerH,
      depth: 1,
      label: `Layer ${l} · layer`,
    });

    for (let k = 0; k < opsPerLayer; k += 1) {
      const opPath = `${layerPath}.${k}`;
      const opX = layerX + 20;
      const opY = layerY + 50 + k * 80;
      nodes.push({
        path: opPath,
        x: opX,
        y: opY,
        width: 240,
        height: 64,
        depth: 2,
        typeClass: k % 2 === 0 ? "attention" : "mlp",
        displayName: `op_${l}_${k}`,
        fullName: `layer.${l}.op.${k}`,
        metaLines: [`hidden ${2048 + k}`],
        childCount: 0,
      });
      if (k > 0) {
        const prevPath = `${layerPath}.${k - 1}`;
        edges.push({
          id: `${prevPath}=>${opPath}`,
          source: prevPath,
          target: opPath,
          kind: "dataflow",
          evidence: "declared",
          routePoints: [
            { x: opX + 120, y: opY - 16 },
            { x: opX + 120, y: opY },
          ],
        });
      }
    }
    if (l > 0) {
      edges.push({
        id: `root.${l - 1}=>${layerPath}`,
        source: `root.${l - 1}`,
        target: layerPath,
        kind: "dataflow",
        evidence: "declared",
        routePoints: [
          { x: layerX - 50, y: 130 },
          { x: layerX - 25, y: 130 },
          { x: layerX - 25, y: 10 },
          { x: layerX, y: 130 },
        ],
      });
    }
  }

  const svg = renderLayoutGraphToSvg({ nodes, containerFrames, edges }, { title: "LargeGraph" });
  assertValidXml(svg);

  // Every leaf node (first, middle, last) and every container frame must be present
  assert.ok(svg.includes('data-id="root"'));
  assert.ok(svg.includes('data-id="root.0"'));
  assert.ok(svg.includes('data-id="root.0.0"'));
  assert.ok(svg.includes('data-id="root.5.35"'));
  assert.ok(svg.includes('data-id="root.9.69"'));
  assert.ok(svg.includes('data-edge-id="root.0.0=&gt;root.0.1"'));
  assert.ok(svg.includes('data-edge-id="root.9.68=&gt;root.9.69"'));
  assert.ok(svg.includes('data-edge-id="root.8=&gt;root.9"'));

  const nodeCount = (svg.match(/class="rf-model-node /g) || []).length;
  assert.equal(nodeCount, numLayers * opsPerLayer);

  // ViewBox must cover extreme edges (y=10 waypoint) and last node bottom (60 + 50 + 69*80 + 64 = 5694)
  const vb = parseViewBox(svg);
  assert.ok(vb.y < 10, `viewBox.y (${vb.y}) must include top edge waypoint y=10 with padding`);
  assert.ok(vb.y + vb.height > 5694, `viewBox bottom (${vb.y + vb.height}) must include last node bottom 5694`);
  assert.ok(vb.x + vb.width > 3400, `viewBox right (${vb.x + vb.width}) must include root frame right 3400`);
});

test("renderLayoutGraphToSvg differentiates primary vs compare nodeLens, bounds, and theme", () => {
  const graph = {
    nodes: [
      { path: "root.0", x: 40, y: 40, width: 240, height: 96, depth: 1, typeClass: "attention", displayName: "Attention", metaLines: ["heads 32"] },
      { path: "root.1", x: 340, y: 40, width: 240, height: 96, depth: 1, typeClass: "mlp", displayName: "MLP", metaLines: ["hidden 4096"] },
    ],
    containerFrames: [],
    edges: [
      { id: "root.0=>root.1", source: "root.0", target: "root.1", kind: "dataflow", evidence: "declared" },
    ],
  };

  const activeLenses = new Set(["compute", "memory", "vram"]);
  const primarySvg = renderLayoutGraphToSvg(graph, {
    theme: "light",
    language: "en",
    scenarioLabel: "Base · H100 · TP 4",
    activeLenses,
    nodeLens: {
      "root.0": { bound: "compute", metrics: { macsPerToken: 1e9, memoryBytes: 2e6, vramBytes: 4e8 } },
      "root.1": { bound: "memory", metrics: { macsPerToken: 5e8, memoryBytes: 8e6, vramBytes: 9e8 } },
    },
    comparisonPaths: new Set(["root.0"]),
  });
  const compareSvg = renderLayoutGraphToSvg(graph, {
    theme: "dark",
    language: "en",
    scenarioLabel: "Compare · B200 · TP 8",
    activeLenses,
    nodeLens: {
      "root.0": { bound: "memory", metrics: { macsPerToken: 1e9, memoryBytes: 2e6, vramBytes: 2e8 } },
      "root.1": { bound: "memory", metrics: { macsPerToken: 5e8, memoryBytes: 8e6, vramBytes: 4.5e8 } },
    },
    comparisonPaths: new Set(["root.0"]),
  });

  assertValidXml(primarySvg);
  assertValidXml(compareSvg);
  assert.notEqual(primarySvg, compareSvg);
  assert.ok(primarySvg.includes("Base · H100 · TP 4"));
  assert.ok(compareSvg.includes("Compare · B200 · TP 8"));
  assert.ok(primarySvg.includes('data-bound="compute"'));
  assert.ok(compareSvg.includes('data-bound="memory"'));
  assert.ok(primarySvg.includes("comparison-change"));
  assert.ok(primarySvg.includes("comparison-stable"));
  assert.ok(primarySvg.includes("#f8fbfd"));
  assert.ok(compareSvg.includes("#0f151e"));
});
