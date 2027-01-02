import assert from "node:assert/strict";
import test from "node:test";

import { MODULES } from "../structure/operators/formulas/modules.js";
import { loadModelArtifacts, resolveDeferredCheckpointTruth } from "../model/loadModelArtifacts.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { buildElkHierarchyEdges } from "../diagram/elkHierarchyEdges.js";
import { layoutWithSubgraphReuse } from "../diagram/elkSubgraphReuse.js";
import {
  collectCompressedTensorGroups,
  isExcludedByQuant,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  resolveCompressedTensorGroup,
} from "../shared/quantization.js";
import { assessCheckpointCompleteness } from "../structure/truth/assessCheckpointCompleteness.js";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../cost/nodeLens.js";
import { analyzeModel } from "../cost/analyzeModel.js";
import { kvBytesPerCard, nodeCostPerCard, projectPlan } from "../cost/planProjection.js";
import { buildFocusedLayoutGraph, normalizeFocusedElkGraph } from "../diagram/focusGraph.js";
import { renderLayoutGraphToSvg } from "../diagram/exportSvg.js";
import { buildLayoutProjection } from "../diagram/layoutProjection.js";
import { FORMULAS } from "../structure/operators/formulas/index.js";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { fetchCheckpointTruth } from "../model/checkpointTruth.js";

const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

test("modules, normalize, elkHierarchyEdges, and elkSubgraphReuse remaining branches", async () => {
  // modules.js: gateProjection=true, normTopkProb=false, qsa inDim=0, dsa zero/minSeq
  const gateMod = MODULES.gate;
  assert.ok(gateMod.decompose({ tokens: 8, width: 32, gateProjection: true, gateProjectionInput: 64, b: 2 }).length > 0);
  assert.ok(gateMod.compulsoryBytes({ tokens: 8, width: 32, gateProjection: true, gateProjectionInput: 64, b: 2 }) > 0);
  const topkMod = MODULES.topk_router;
  assert.deepEqual(topkMod.residentIntermediates({ tokens: 8, experts: 4, topk: 2, normTopkProb: false, b: 2 }), []);
  assert.ok(MODULES.qsa_indexer.compulsoryBytes({ queryTokens: 4, inDim: 0, heads: 2, dim: 16, b: 2 }) > 0);
  const dsaMod = MODULES.dsa_indexer;
  assert.equal(dsaMod.fused({ heads: 2, dim: 0, queryTokens: 0, keyTokens: 0, budget: 4, b: 0, phase: "prefill" }).matrix, 0);
  assert.equal(dsaMod.fused({ heads: 2, dim: 16, queryTokens: 4, keyTokens: 8, budget: 4, activationMinSequence: 64, b: 2, phase: "prefill" }).matrix, 0);

  // normalize.js: quantization format fallback & empty quantization_config
  assert.equal(normalizeConfig({ quantization_config: { format: "fp8" } }).quantizationMethod, "fp8");
  assert.equal(normalizeConfig({ quantization_config: {} }).quantizationMethod, "configured");

  // elkHierarchyEdges.js: self-edge & missing common ancestor
  const h = buildElkHierarchyEdges({
    root_id: "root",
    nodes: [
      { path: "root" },
      { path: "root.a", parentId: "root" },
      { path: "orphan", parentId: null },
    ],
    edges: [
      { id: "self", kind: "dataflow", source: "root.a", target: "root.a" },
      { id: "disc", kind: "dataflow", source: "root.a", target: "orphan" },
    ],
  });
  assert.ok(h);

  // elkSubgraphReuse.js: fallback on string error & null error
  await assert.rejects(() => layoutWithSubgraphReuse(
    { id: "g1", children: [] },
    async () => { throw "string-failure"; },
  ));
  await assert.rejects(() => layoutWithSubgraphReuse(
    null,
    async () => { throw null; },
  ));
});

test("loadModelArtifacts, quantization, and assessCheckpointCompleteness remaining branches", async () => {
  // resolveDeferredCheckpointTruth: no deferredTruth & missing modelId
  const plain = { config: {}, modelId: "m" };
  assert.equal(await resolveDeferredCheckpointTruth(plain), plain);
  const noModelId = await resolveDeferredCheckpointTruth({ config: {}, deferredTruth: { endpoint: "huggingface" } });
  assert.equal(noModelId.checkpointTruthStatus, "unverified");

  // loadModelArtifacts: source="" throws; local dir with valid safetensors + onProgress
  await assert.rejects(() => loadModelArtifacts({ source: "" }));
  const headerObj = { "w.weight": { dtype: "BF16", shape: [2, 2], data_offsets: [0, 8] } };
  const raw = Buffer.from(JSON.stringify(headerObj));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(raw.length));
  const stages = [];
  const validLocal = await loadModelArtifacts({
    source: "config",
    files: [
      { name: "config.json", webkitRelativePath: "d/config.json", text: async () => JSON.stringify({ model_type: "qwen3", hidden_size: 2 }) },
      { name: "model.safetensors", webkitRelativePath: "d/model.safetensors", size: 8 + raw.length + 8, slice: (a, b) => new Blob([len, raw]).slice(a, b) },
    ],
  }, { onProgress: (s) => stages.push(s) });
  assert.ok(validLocal.checkpointTruth);
  assert.ok(stages.includes("metadata"));

  // quantization.js edge cases
  assert.equal(isExcludedByQuant("a", { quant_method: "compressed-tensors", ignore: ["re:.*"] }), true);
  assert.equal(isExcludedByQuant("a", null), false);
  assert.deepEqual(collectCompressedTensorGroups({ config_groups: { bad: null, arr: [] } }), []);
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", {
    quant_method: "compressed-tensors",
    ignore: ["re:.*gate_proj", "re:.*up_proj"],
    config_groups: { g: { targets: [123, "Linear"], weights: { num_bits: 4, type: "int" } } },
  }).status, "ignored");
  assert.equal(logicalElementsFromHeader({ parameterCount: { BF16: NaN, I32: 0 } }, { quant_method: "gptq", bits: 4 }), null);
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 10 } }, { quant_method: "gptq", bits: -4 }), null);
  assert.equal(logicalParameterSummaryFromTensors([{ name: "", shape: [0] }, { shape: "bad" }], { quant_method: "gptq" }), null);

  // assessCheckpointCompleteness remaining guard branches
  const edgeTrust = assessCheckpointCompleteness({
    graph: {
      nodes: [
        { id: "r", parent_id: null, type: "model" },
        { id: "r.d", parent_id: "r", attributes: { execution_role: "diagnostic" } },
        { id: "r.g", parent_id: "r", type: "layer-group", attributes: { range: "bad" } },
        { id: "r.e", parent_id: "r", type: "embedding", value_source: "checkpoint", params: 10, attributes: { weightMatrices: [{ shape: [-1, 4] }] } },
      ],
    },
    normalized: { vocabSize: 0, hiddenSize: 0, layers: 0 },
    truth: {
      storageBytes: 100,
      parameterTotal: 50,
      tensors: [{ name: "x.weight" }, { name: "y.weight", shape: [-1] }],
    },
  });
  assert.ok(edgeTrust);
});

test("nodeLens, analyzeModel, planProjection, focusGraph, exportSvg, layoutProjection, and formulas remaining branches", () => {
  // nodeLens without root_id, undefined weightBytes, PP>1 multiple children in same stage
  const gNoRoot = {
    nodes: [
      { id: "r", parent_id: null, type: "model" },
      { id: "r.l0", parent_id: "r", type: "layer-group", attributes: { range: "0..1" } },
      { id: "r.l0.a", parent_id: "r.l0", type: "linear", attributes: { operator_id: "linear", weightMatrices: [{ in: 16, out: 16 }] }, input_shape: [-1, -1, 16], output_shape: [-1, -1, 16] },
      { id: "r.l0.b", parent_id: "r.l0", type: "linear", attributes: { operator_id: "linear", weightMatrices: [{ in: 16, out: 16 }] }, input_shape: [-1, -1, 16], output_shape: [-1, -1, 16] },
      { id: "r.head", parent_id: "r", type: "linear", attributes: { operator_id: "linear", weightMatrices: [{ in: 16, out: 16 }] }, input_shape: [-1, -1, 16], output_shape: [-1, -1, 16] },
    ],
    edges: [],
  };
  const prep = prepareNodeLensRows(
    { graph: gNoRoot, extra_config: { hidden_size: 16, num_hidden_layers: 2, num_attention_heads: 2, num_key_value_heads: 2, vocab_size: 32, intermediate_size: 32 } },
    { plan: { tp: 1, pp: 2 } },
  );
  assert.equal(prep.ok, true);
  // classifyNodeLensForChip with minimal prepared object (missing requiredGpus/planValid/plan.pp)
  const cls = classifyNodeLensForChip({ ok: true, plan: {}, forwardTokens: 1, rows: prep.rows }, A100);
  assert.equal(cls.ok, true);

  // analyzeModel with null structure & invalid numbers
  const emptyAnalysis = analyzeModel({
    structure: null,
    machine: null,
    nodes: { centralized: NaN, prefill: NaN, decode: NaN },
    gpusPerNode: NaN,
    plans: { prefill: {}, decode: {} },
  });
  assert.equal(emptyAnalysis.forwardSupported, false);

  // planProjection edge cases: uppercase TP, missing weightMatrix dims, empty graph state
  assert.equal(kvBytesPerCard(100, { attentionHeads: 4, kvHeads: 2 }, { TP: 2 }).shardFactor, 2);
  const ncUpper = nodeCostPerCard(
    { macs: 100, weightBytes: 100, actInBytes: 10, actOutBytes: 10 },
    { attributes: { weightMatrices: [{ split: "output" }] } },
    { TP: 2 },
  );
  assert.ok(ncUpper);
  const projNoRoot = projectPlan({ graph: gNoRoot, weightBytes: 1000, kvBytes: 100, stateBytes: 100, config: { layers: 2, hiddenSize: 16, attentionHeads: 2, kvHeads: 2 }, plan: { tp: 1, pp: 2 } });
  assert.equal(projNoRoot.ok, true);

  // focusGraph: duplicate boundary edges, non-Set expandedGroups, no incoming boundaries
  const fStruct = {
    graph: {
      nodes: [
        { id: "root", canonical_id: "root", name: "M", type: "model", parent_id: null },
        { id: "root.a", canonical_id: "root.a", name: "A", type: "embedding", parent_id: "root" },
        { id: "root.b", canonical_id: "root.b", name: "B", type: "decoder", parent_id: "root" },
        { id: "root.b.x", canonical_id: "root.b.x", name: "X", type: "linear", parent_id: "root.b" },
        { id: "root.c", canonical_id: "root.c", name: "C", type: "head", parent_id: "root" },
      ],
      edges: [
        { id: "e1", kind: "dataflow", source: "root.b.x", target: "root.c", evidence: "declared" },
        { id: "e2", kind: "dataflow", source: "root.b", target: "root.c", evidence: "declared" },
      ],
    },
  };
  const fg = buildFocusedLayoutGraph(fStruct, null, "root.b");
  assert.equal(fg.focusMode, true);
  const normFg = normalizeFocusedElkGraph({
    ...fg,
    containerFrames: [{ id: "root.b", x: 10, y: 10, width: 200, height: 100 }],
    nodes: fg.nodes.map((n) => ({ ...n, x: undefined, y: undefined, width: undefined, height: undefined })),
  });
  assert.ok(normFg.focusMode);

  // exportSvg: null nodes array, empty pill text, unknown bound, missing edge kind
  assert.equal(renderLayoutGraphToSvg({ nodes: null, edges: [], containerFrames: [] }), null);
  const svg = renderLayoutGraphToSvg({
    containerFrames: [{ id: "f", x: 0, y: 0, width: 100, height: 50 }],
    nodes: [{ path: "n", x: 10, y: 10, width: 100, height: 50, node: { id: "n", type: "linear" } }],
    edges: [{ id: "e", kind: "dataflow", source: "n", target: "f", evidence: "custom_ev" }],
  }, { nodeLens: { n: { bound: "not-a-bound" } }, activeLenses: ["vram"] });
  assert.ok(svg.includes("<svg"));

  // layoutProjection: empty graph, root fallback via "root", equal order ties, orphan node
  assert.equal(buildLayoutProjection({}).graphRootId, "root");
  const lpTie = buildLayoutProjection({
    nodes: [
      { path: "root" },
      { path: "root.a", order: 1 },
      { path: "root.b", order: 1 },
      { path: "orphan_top" },
    ],
  });
  assert.equal(lpTie.graphRootId, "root");

  // formulas extractors & attention domain fallbacks (missing options, vision heads=0, mergeSize=0)
  FORMULAS.scaled_dot_product?.fromNode({ node: { id: "visual.attn", attributes: { modality: "vision" } }, config: { visionAttentionHeads: 0 }, options: {}, path: "visual.attn" });
  FORMULAS.vision_merge?.fromNode({ node: { id: "visual.merger", attributes: {} }, config: { visionMergeSize: 0 }, options: {}, path: "visual.merger" });
  FORMULAS.gated_delta_attention?.fromNode({ node: { id: "layers.0.linear_attn", attributes: {} }, config: {}, options: {}, path: "layers.0.linear_attn" });
  FORMULAS.dsv4_sparse_mla?.fromNode({ node: { id: "layers.0.self_attn", attributes: {} }, config: {}, options: {}, path: "layers.0.self_attn" });
  FORMULAS.dsa_sparse_mla?.fromNode({ node: { id: "layers.0.self_attn", attributes: {} }, config: {}, options: {}, path: "layers.0.self_attn" });
});

test("checkpointTruth: unsharded Hub response with content-range payload observation", async () => {
  const headerObj = { "w.weight": { dtype: "BF16", shape: [2, 2], data_offsets: [0, 8] } };
  const raw = Buffer.from(JSON.stringify(headerObj));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(raw.length));
  const fullBuf = Buffer.concat([len, raw, Buffer.alloc(8)]);
  const totalLen = fullBuf.length;

  const mockFetch = async (url, opts = {}) => {
    const u = String(url);
    if (u.endsWith(".index.json")) {
      return { ok: false, status: 404, headers: new Headers(), text: async () => "Not Found", json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(0), clone() { return this; } };
    }
    const range = opts.headers?.Range || opts.headers?.range || `bytes=0-${totalLen - 1}`;
    const m = /bytes=(\d+)-(\d+)/.exec(range);
    const start = m ? Number(m[1]) : 0;
    const end = m ? Math.min(Number(m[2]), totalLen - 1) : totalLen - 1;
    const slice = fullBuf.subarray(start, end + 1);
    const ab = slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
    const headers = new Headers({
      "content-range": `bytes ${start}-${end}/${totalLen}`,
      "content-length": String(slice.length),
      etag: '"abc"',
    });
    const makeResp = () => ({
      ok: true,
      status: 206,
      headers,
      arrayBuffer: async () => ab,
      text: async () => Buffer.from(ab).toString("utf8"),
      json: async () => JSON.parse(Buffer.from(ab).toString("utf8")),
      clone: () => makeResp(),
    });
    return makeResp();
  };

  const ac = new AbortController();
  const res = await fetchCheckpointTruth({
    modelId: "org/tiny",
    hubUrl: "https://huggingface.co",
    fetchImpl: mockFetch,
    signal: ac.signal,
  });
  assert.equal(res.status, "available");
  assert.equal(res.storageBytes, 8);
});

test("checkpointTruth sharded index errors, navigation SYNC_STRUCTURE, and attention domain defaults", async () => {
  const { navigationReducer, createNavigationState } = await import("../diagram/state/navigation.js");
  const { scoredPairs, visibleKeysAtPosition, causalDensity, completeBlockPrefix } = await import("../structure/operators/formulas/domains/attention.js");

  // attention domain defaults: zero/negative batch & blockSize
  assert.equal(visibleKeysAtPosition(8, { blockSize: 0 }), visibleKeysAtPosition(8, { blockSize: 1 }));
  assert.equal(scoredPairs({ phase: "prefill", queryTokens: 8, keyTokens: 8, batch: 0, blockSize: 0 }), scoredPairs({ phase: "prefill", queryTokens: 8, keyTokens: 8, batch: 1, blockSize: 1 }));
  assert.equal(causalDensity({ phase: "prefill", queryTokens: 0, keyTokens: 0, batch: 0 }), 0);
  assert.equal(completeBlockPrefix(10, 1), 55);
  assert.equal(completeBlockPrefix(0, 4), 0);

  // navigation SYNC_STRUCTURE preserving valid paths and collapsing adjacent duplicates
  const g1 = {
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null },
      { id: "root.a", parent_id: "root" },
      { id: "root.b", parent_id: "root" },
    ],
  };
  let st = createNavigationState("hf::demo", "root");
  st = navigationReducer(st, { type: "SELECT_NODE", graph: g1, path: "root.a" });
  st = navigationReducer(st, { type: "SELECT_NODE", graph: g1, path: "root.b" });
  st = navigationReducer(st, { type: "SELECT_NODE", graph: g1, path: "root.a" });
  // Removing root.b leaves [root.a, root.a] which collapses into [root.a]
  const g2 = {
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null },
      { id: "root.a", parent_id: "root" },
    ],
  };
  const synced = navigationReducer(st, {
    type: "REPLACE_GRAPH",
    graph: g2,
    modelIdentity: "hf::demo",
  });
  assert.deepEqual(synced.history.paths, ["root.a"]);
  // Switching to a different modelIdentity resets state
  const switched = navigationReducer(synced, {
    type: "REPLACE_GRAPH",
    graph: g2,
    modelIdentity: "hf::other",
  });
  assert.equal(switched.selectedPath, null);
  assert.deepEqual(switched.history.paths, []);

  // REPLACE_GRAPH with null graph preserves history safely
  const nullSynced = navigationReducer(st, {
    type: "REPLACE_GRAPH",
    graph: null,
    modelIdentity: "hf::demo",
  });
  assert.equal(nullSynced.history.paths.length, 3);

  // Sharded index with modelscope prefix & malformed JSON index response
  const badIndexFetch = async (url) => {
    const u = String(url);
    if (u.endsWith(".index.json")) {
      return {
        ok: true,
        status: 200,
        headers: new Headers({ "content-type": "application/json" }),
        text: async () => "{not-json",
        json: async () => { throw new SyntaxError("Unexpected token"); },
        arrayBuffer: async () => new ArrayBuffer(0),
        clone() { return this; },
      };
    }
    return { ok: false, status: 404, headers: new Headers(), text: async () => "", json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(0), clone() { return this; } };
  };
  const badRes = await fetchCheckpointTruth({
    modelId: "org/sharded",
    hubUrl: "https://modelscope.cn",
    resolvePrefix: "/models",
    fetchImpl: badIndexFetch,
  });
  assert.equal(badRes.status, "unavailable");
});
