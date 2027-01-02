import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromArtifacts, buildStructureFromConfig } from "../structure/buildStructure.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { validateLoopConfigGeometry, validateNormalizedConfig } from "../structure/config/validateConfig.js";
import { resolveArchitecture } from "../structure/registry/resolveArchitecture.js";
import { MODELS } from "../structure/models/index.js";
import { deriveStructureCapabilities, resolveStructureCapabilities } from "../structure/capabilities.js";
import { graphCollapsiblePaths, isIncompleteConfigGraph } from "../structure/graph/selectors.js";
import { createModelArtifacts } from "../model/modelArtifacts.js";
import { fetchCheckpointTruth } from "../model/checkpointTruth.js";
import { readLocalSafetensorsHeaders, readSafetensorsHeaders } from "../model/safetensorsReader.js";
import { analyzeModel } from "../cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { buildNodeLens } from "../cost/nodeLens.js";
import { pdKvTransferBytes } from "../cost/comm.js";
import {
  peakCardVramForStages,
  planFitsCard,
  projectPlan,
  stagePeakVramBytes,
} from "../cost/parallel.js";
import {
  buildCompareNodeLensOptions,
  buildNodeLensOptions,
  buildWorkspaceFitView,
} from "../components/workspaceViewModel.js";
import { edgePresentation } from "../diagram/edgeStyle.js";
import { layoutGraph } from "../diagram/layout.js";
import { layoutGraphWithElkOnly } from "../diagram/elkOnlyLayout.js";
import { buildFocusedLayoutGraph, normalizeFocusedElkGraph } from "../diagram/focusGraph.js";
import { createSharedLayoutController, isLayoutGraphReady } from "../diagram/useSharedDiagramLayout.js";
import { createNavigationState, navigationReducer } from "../diagram/state/navigation.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm") || PUBLIC_CHIPS[0];

function readModelJson(modelId, file) {
  const full = path.join(REPO_ROOT, "models", modelId, `${file}.json`);
  return fs.existsSync(full) ? JSON.parse(fs.readFileSync(full, "utf8")) : null;
}

function buildBuiltinStructure(modelId) {
  return buildStructureFromArtifacts(createModelArtifacts({
    config: readModelJson(modelId, "config"),
    modelId,
    checkpointTruth: readModelJson(modelId, "skeleton-truth") ?? readModelJson(modelId, "header-truth"),
    sourceRef: readModelJson(modelId, "source-ref"),
  }));
}

// ---------- Stage 1: Config validation & unified capability contract ----------

test("Stage 1: all 23 registered architectures reject architecture-only configs from forward fit without crashing", () => {
  for (const arch of Object.keys(MODELS)) {
    const structure = buildStructureFromConfig({ architectures: [arch] });
    assert.equal(structure.capabilities.forward, false, `${arch} must not support forward`);
    assert.equal(structure.capabilities.reason, "incomplete-config", `${arch} reason`);
    assert.equal(isIncompleteConfigGraph(structure.graph), true, `${arch} incomplete graph flag`);
    const analysis = analyzeModel({ structure, machine: A100 });
    assert.equal(analysis.forwardSupported, false);
    assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
    assert.equal(analysis.peakCardVram, null);
    assert.equal(analysis.maxContext, null);
    const view = buildWorkspaceFitView({ ...analysis, activeChip: A100 });
    assert.equal(view.fitLabel, null);
  }
});

test("Stage 1: per-field deletion, zero/negative/non-integer dims, and Kimi-K3.1-Pro without layers never crash or fabricate fit", () => {
  for (const modelId of ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-122B-A10B", "moonshotai/Kimi-K3.1-Pro"]) {
    for (const dropFields of [
      ["num_hidden_layers"],
      ["hidden_size"],
      ["num_attention_heads", "num_key_value_heads"],
      ["vocab_size"],
    ]) {
      const raw = readModelJson(modelId, "config");
      const target = raw.text_config ?? raw;
      for (const field of dropFields) delete target[field];
      const structure = buildStructureFromConfig(raw);
      assert.equal(structure.capabilities.forward, false, `${modelId} missing ${dropFields}`);
      assert.equal(structure.capabilities.reason, "incomplete-config");
      const analysis = analyzeModel({ structure, machine: A100 });
      assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
      assert.equal(analysis.peakCardVram, null);
      assert.equal(analysis.maxContext, null);
    }
  }

  // Zero, negative, non-integer, and contradictory MoE/vision/head_dim checks
  const badConfigs = [
    { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 0, hidden_size: 128, num_attention_heads: 4, vocab_size: 100, intermediate_size: 256 },
    { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 2, hidden_size: -128, num_attention_heads: 4, vocab_size: 100, intermediate_size: 256 },
    { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 4, head_dim: -8, vocab_size: 100, intermediate_size: 256 },
    { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 4, num_key_value_heads: 0, vocab_size: 100, intermediate_size: 256 },
    { architectures: ["Qwen3MoeForCausalLM"], num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 4, vocab_size: 100, moe_intermediate_size: 64, num_experts_per_tok: 2 },
    { architectures: ["Qwen3MoeForCausalLM"], num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 4, vocab_size: 100, moe_intermediate_size: 64, num_experts: 2, num_experts_per_tok: 4 },
    { architectures: ["Qwen3_5ForConditionalGeneration"], num_hidden_layers: 2, hidden_size: 128, num_attention_heads: 4, vocab_size: 100, intermediate_size: 256, vision_config: { depth: 0, hidden_size: -1 } },
  ];
  for (const cfg of badConfigs) {
    const n = normalizeConfig(cfg);
    const r = resolveArchitecture(n);
    const v = validateNormalizedConfig(n, r);
    assert.equal(v.valid, false, `Expected invalid for ${JSON.stringify(cfg)}`);
    assert.equal(v.reason, "incomplete-config");
  }

  // Loop geometry validation helper branches
  assert.equal(validateLoopConfigGeometry({ layers: 0 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopPreludeLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopCodaLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopCycles: 0 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopPreludeLayers: 2, loopLayers: 2, loopCodaLayers: 1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 100, loopPreludeLayers: 0, loopLayers: 100, loopCodaLayers: 0, loopCycles: 50 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopPreludeLayers: 1, loopLayers: 2, loopCodaLayers: 1, loopCycles: 2 }).valid, true);

  // Incomplete config with authoritative checkpoint truth keeps physicalStorage while blocking forward fit
  const partialWithTruth = buildStructureFromConfig(
    { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 2 },
    {
      truth: { status: "available", storageBytes: 4096, parameterTotal: 2048, parameterCount: { BF16: 2048 }, tensors: [] },
      checkpointTruthStatus: "available",
    },
  );
  assert.equal(partialWithTruth.capabilities.forward, false);
  assert.equal(partialWithTruth.capabilities.physicalStorage, true);
  assert.equal(deriveStructureCapabilities({ graph: { root_id: "r", nodes: [{ id: "r", parent_id: null }] } }).reason, "unsupported-architecture");
  assert.equal(resolveStructureCapabilities({ graph: partialWithTruth.graph }).reason, "incomplete-config");
});

// ---------- Stage 2: Worst-rank peak VRAM, candidate topology, null propagation, PD link ----------

test("Stage 2: peak card VRAM equals worst-rank total and agrees with Fit on uneven 3-card EP3 MoE sharding", () => {
  for (const modelId of ["Qwen/Qwen3.5-35B-A3B", "MiniMaxAI/MiniMax-M2.7", "Qwen/Qwen3.5-122B-A10B"]) {
    const structure = buildBuiltinStructure(modelId);
    const plan = { tp: 1, dp: 3, ep: 3, pp: 1, attnMode: "dp" };
    const baseline = analyzeModel({ structure, machine: A100, plans: { prefill: plan }, gpusPerNode: 3 });
    const stage = baseline.projected.stages[0];
    assert.ok(stage.worstTotalBytes > stage.averageTotalBytes, `${modelId} must have uneven expert worst > avg`);
    const betweenCap = Math.floor((stage.averageTotalBytes + stage.worstTotalBytes) / 2);
    const syntheticChip = { ...A100, memory_bytes: betweenCap };
    const verdict = analyzeModel({ structure, machine: syntheticChip, plans: { prefill: plan }, gpusPerNode: 3 });
    const view = buildWorkspaceFitView({ ...verdict, activeChip: syntheticChip });
    assert.equal(verdict.planFitsMemory, false, `${modelId} must fail memory fit`);
    assert.equal(verdict.peakCardVram, stage.worstTotalBytes);
    assert.ok(view.costFitStatus.peakCardVram > betweenCap, `${modelId} displayed peak must exceed capacity`);
  }

  // Direct stagePeakVramBytes / peakCardVramForStages edge coverage
  assert.equal(stagePeakVramBytes(null), null);
  assert.equal(stagePeakVramBytes({ worstTotalBytes: 120 }), 120);
  assert.equal(stagePeakVramBytes({ worstTotalBytes: null }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightWorstBytes: null }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightWorstBytes: NaN }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightBytes: 40, weightWorstBytes: 55 }), 115);
  assert.equal(peakCardVramForStages([]), null);
  assert.equal(peakCardVramForStages([{ totalBytes: 50 }, { totalBytes: null }]), null);
  assert.equal(peakCardVramForStages([{ totalBytes: 50 }, { totalBytes: 80 }]), 80);
});

test("Stage 2: comparison scenario propagates availableGpus and marks TP8 on 1 GPU non-executable", () => {
  const structure = buildBuiltinStructure("Qwen/Qwen3.5-0.8B");
  const base = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
  const baseOpts = buildNodeLensOptions({ ...base, availableGpus: 1 });
  const cmpOpts = buildCompareNodeLensOptions(baseOpts, { plan: { tp: 8, ep: 1, attnMode: "tp" } }, { basePlan: base.plan });
  assert.equal(cmpOpts.availableGpus, 1);
  const cmpLens = buildNodeLens(structure, A100, cmpOpts);
  assert.equal(cmpLens.ok, true);
  assert.equal(cmpLens.planValid, true);
  assert.equal(cmpLens.topologyFit, false);
  assert.equal(cmpLens.planExecutable, false);
  assert.equal(cmpLens.requiredGpus, 8);
  assert.equal(cmpLens.availableGpus, 1);
  assert.equal(Object.values(cmpLens.nodes).every((n) => n.planExecutable === false), true);

  // On 8 GPUs, TP8 is executable
  const eightOpts = buildNodeLensOptions({ ...base, availableGpus: 8 });
  const cmp8 = buildNodeLens(structure, A100, buildCompareNodeLensOptions(eightOpts, { plan: { tp: 8, ep: 1, attnMode: "tp" } }));
  assert.equal(cmp8.planExecutable, true);
  assert.equal(cmp8.topologyFit, true);
});

test("Stage 2: accounting pool null kvBytes/stateBytes/buffer propagates to null instead of zeroing", () => {
  const structure = buildBuiltinStructure("Qwen/Qwen3.5-0.8B");
  const base = analyzeModel({ structure, machine: A100 });
  const ledger = structuredClone(base.cost.memory.accounting);
  ledger.pools[0].kvBytes = null;
  const proj = projectPlan({ graph: structure.graph, accounting: ledger, config: base.config, plan: base.plan });
  assert.equal(proj.stages[0].kvBytes, null);
  assert.equal(proj.stages[0].totalBytes, null);
  assert.equal(proj.stages[0].worstTotalBytes, null);
  assert.equal(planFitsCard(proj, A100.memory_bytes), null);

  // Disjoint stage unknown pool does not poison non-overlapping stage
  const ledgerPp2 = structuredClone(base.cost.memory.accounting);
  ledgerPp2.pools = [
    { scope: { start: 0, end: 0 }, kvBytes: 100, boundedKvBytes: 0, stateBytes: 0, speculativeStateBytes: 0 },
    { scope: { start: base.config.layers - 1, end: base.config.layers - 1 }, kvBytes: null, boundedKvBytes: 0, stateBytes: 0, speculativeStateBytes: 0 },
  ];
  const projPp2 = projectPlan({ graph: structure.graph, accounting: ledgerPp2, config: base.config, plan: { tp: 1, pp: 2 } });
  assert.equal(Number.isFinite(projPp2.stages[0].totalBytes), true);
  assert.equal(projPp2.stages[1].totalBytes, null);
});

test("Stage 2: PD transfer link respects interNode, manual bandwidth override, intra-node, and missing inter_node", () => {
  const structure = buildBuiltinStructure("Qwen/Qwen3.5-0.8B");
  const crossMissing = analyzeModel({
    structure, machine: A100, mode: "pd", interNode: true, interNodeBandwidth: 0,
    plans: { prefill: { tp: 2 }, decode: { tp: 2 } },
  });
  assert.equal(crossMissing.pd.linkBandwidth, null);
  assert.equal(crossMissing.pd.transferSeconds, null);
  assert.equal(crossMissing.pd.linkSourceCode, "comm.missingInterNode");

  const cross10 = analyzeModel({
    structure, machine: A100, mode: "pd", interNode: true, interNodeBandwidth: 10,
    plans: { prefill: { tp: 2 }, decode: { tp: 2 } },
  });
  assert.equal(cross10.pd.linkBandwidth, 10e9);
  assert.equal(cross10.pd.linkSourceCode, "comm.interNodeOverride");
  assert.ok(Math.abs(cross10.pd.transferSeconds - cross10.pd.peakDecodeRankTotalBytes / 10e9) < 1e-12);

  const sameNode = analyzeModel({
    structure, machine: A100, mode: "pd", interNode: false,
    plans: { prefill: { tp: 2 }, decode: { tp: 2 } },
  });
  assert.equal(sameNode.pd.linkBandwidth, A100.interconnect.intra_node.bandwidth);
  assert.equal(sameNode.pd.linkSourceCode, "comm.intraNode");

  // Heterogeneous cross-node chips pick the minimum inter_node link
  const hetero = pdKvTransferBytes({
    totalKvBytes: 1000,
    config: { kvHeads: 1 },
    pdPlan: { prefill_plan: { tp: 1 }, decode_plan: { tp: 1 } },
    prefillChip: { interconnect: { inter_node: { bandwidth: 50e9 }, intra_node: { bandwidth: 600e9 } } },
    decodeChip: { interconnect: { inter_node: { bandwidth: 25e9 }, intra_node: { bandwidth: 900e9 } } },
    interNode: true,
  });
  assert.equal(hetero.linkBandwidth, 25e9);
  assert.equal(hetero.linkSourceCode, "comm.bothInterNode");
});

// ---------- Stage 3: Missing edge evidence never promoted to declared ----------

test("Stage 3: unannotated dataflow edges normalize to unknown rather than declared", () => {
  const pres = edgePresentation({ source: "a", target: "b", kind: "dataflow" }, {});
  assert.equal(pres.evidence, "unknown");
  assert.equal(pres.width, 1.5);
  assert.equal(pres.className, " unknown");
});

// ---------- Stage 4: Graph identity invariance & SVG export readiness race ----------

test("Stage 4: React Flow + ELK layout and focus mode preserve all frames and routes when node IDs contain no dots", async () => {
  const orig = buildStructureFromConfig(readModelJson("MiniMaxAI/MiniMax-M3", "config"));
  const origElk = await layoutGraphWithElkOnly(layoutGraph(orig, graphCollapsiblePaths(orig.graph)));

  const idMap = new Map(orig.graph.nodes.map((n, i) => [n.id, `node_${i}`]));
  const renamedGraph = {
    ...orig.graph,
    root_id: idMap.get(orig.graph.root_id),
    nodes: orig.graph.nodes.map((n) => ({
      ...n,
      id: idMap.get(n.id),
      parent_id: n.parent_id == null ? null : idMap.get(n.parent_id),
    })),
    edges: orig.graph.edges.map((e) => ({
      ...e,
      source: idMap.get(e.source) || e.source,
      target: idMap.get(e.target) || e.target,
    })),
  };
  const renamed = { ...orig, graph: renamedGraph };
  const renElk = await layoutGraphWithElkOnly(layoutGraph(renamed, graphCollapsiblePaths(renamedGraph)));

  assert.equal(renElk.containerFrames.length, origElk.containerFrames.length);
  assert.equal(
    renElk.edges.filter((e) => e.routePoints?.length).length,
    origElk.edges.filter((e) => e.routePoints?.length).length,
  );
  assert.ok(renElk.containerFrames.length > 0);

  const firstTop = renamedGraph.nodes.find((n) => n.parent_id === renamedGraph.root_id && renamedGraph.nodes.some((c) => c.parent_id === n.id));
  const focused = normalizeFocusedElkGraph(await layoutGraphWithElkOnly(buildFocusedLayoutGraph(renamed, new Set(), firstTop.id)));
  assert.equal(focused.focusMode, true);
  assert.equal(focused.nodes.some((n) => n.path === renamedGraph.root_id), false);
  assert.ok(focused.containerFrames.length >= 1);
});

test("Stage 4: isLayoutGraphReady blocks stale SVG exports while a newer ELK layout is in flight or failed", async () => {
  const resolvers = [];
  const controller = createSharedLayoutController({
    layoutFn: (base) => new Promise((resolve, reject) => {
      resolvers.push({ base, resolve, reject });
    }),
    normalizeFn: (g) => g,
  });
  const base1 = { nodes: [{ path: "root" }], edges: [], containerFrames: [], layoutReady: false };
  const base2 = { nodes: [{ path: "root" }, { path: "root.0" }], edges: [], containerFrames: [], layoutReady: false };

  const p1 = controller.requestLayout(base1);
  assert.equal(isLayoutGraphReady(controller.getState()), false);
  resolvers[0].resolve({ ...base1, layoutReady: true });
  await p1;
  assert.equal(isLayoutGraphReady(controller.getState()), true);

  // Trigger expansion (base2): previous graph stays on screen, but readiness MUST drop to false!
  const p2 = controller.requestLayout(base2);
  assert.equal(controller.getState().graph.nodes.length, 1);
  assert.equal(isLayoutGraphReady(controller.getState()), false, "Stale graph must not be export-ready");

  resolvers[1].resolve({ ...base2, layoutReady: true });
  await p2;
  assert.equal(isLayoutGraphReady(controller.getState()), true);
  assert.equal(controller.getState().graph.nodes.length, 2);

  // Layout error also disables readiness
  const base3 = { nodes: [{ path: "root" }], edges: [], containerFrames: [], layoutReady: false };
  const p3 = controller.requestLayout(base3);
  resolvers[2].reject(new Error("elk failed"));
  await p3;
  assert.equal(isLayoutGraphReady(controller.getState()), false);
});

// ---------- Stage 5: Safetensors 4-path differential & metadata checks ----------

test("Stage 5: Safetensors validates sub-byte alignment, __metadata__, FNUZ dtypes, and auxiliary tensors across all 4 paths", async () => {
  const qwenConfig = readModelJson("Qwen/Qwen3.5-0.8B", "config");
  const SINGLE = "model.safetensors";
  const info = (n, offset = 0) => ({ dtype: "F16", shape: [n], data_offsets: [offset, offset + n * 2] });
  const pack = (header) => {
    const raw = JSON.stringify(header);
    const json = Buffer.from(raw.padEnd(Math.ceil(raw.length / 8) * 8));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(json.length));
    const maxEnd = Math.max(0, ...Object.values(header).map((x) => x?.data_offsets?.[1] ?? 0));
    return Buffer.concat([len, json, Buffer.alloc(maxEnd)]);
  };
  const mockFetch = (files, exposeRange) => async (url, opts = {}) => {
    const key = new URL(url).pathname.split("/").pop();
    const data = files[key];
    if (!data) return new Response(null, { status: 404, headers: { "X-Error-Code": "EntryNotFound" } });
    const range = new Headers(opts.headers).get("range");
    if (range) {
      let [start, end] = range.slice(6).split("-");
      start = Number(start);
      end = end === "" ? data.length - 1 : Math.min(Number(end), data.length - 1);
      return new Response(data.slice(start, end + 1), {
        status: 206,
        headers: exposeRange ? { "Content-Range": `bytes ${start}-${end}/${data.length}`, ETag: `"t-${key}"` } : {},
      });
    }
    return new Response(opts.method === "HEAD" ? null : data, { status: 200 });
  };
  const runAll = async (payload) => {
    const files = { [SINGLE]: payload, "config.json": Buffer.from(JSON.stringify(qwenConfig)) };
    return {
      hub: await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: mockFetch(files, true) }),
      manualNoRange: await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: mockFetch(files, false) }),
      rangeWithLen: await readSafetensorsHeaders({ modelId: "demo/model", fetchImpl: mockFetch(files, true) }),
      local: await readLocalSafetensorsHeaders(Object.entries(files).map(([name, data]) => new File([data], name))),
    };
  };

  for (const [label, payload, expectedStatus] of [
    ["f4odd", pack({ "a.weight": { dtype: "F4", shape: [1], data_offsets: [0, 1] } }), "unavailable"],
    ["f4even", pack({ "a.weight": { dtype: "F4", shape: [2], data_offsets: [0, 1] } }), "available"],
    ["f6odd", pack({ "a.weight": { dtype: "F6_E3M2", shape: [1], data_offsets: [0, 1] } }), "unavailable"],
    ["f6aligned", pack({ "a.weight": { dtype: "F6_E3M2", shape: [4], data_offsets: [0, 3] } }), "available"],
    ["fnuzOK", pack({ "a.weight": { dtype: "F8_E4M3FNUZ", shape: [2], data_offsets: [0, 2] } }), "available"],
    ["fnuzBad", pack({ "a.weight": { dtype: "F8_E5M2FNUZ", shape: [2], data_offsets: [0, 1] } }), "unavailable"],
    ["badMetaNum", pack({ __metadata__: { format: 123 }, "a.weight": info(2) }), "unavailable"],
    ["badMetaArr", pack({ __metadata__: ["x"], "a.weight": info(2) }), "unavailable"],
    ["goodMeta", pack({ __metadata__: { format: "pt" }, "a.weight": info(2) }), "available"],
    ["auxPrefix", pack({ "a.weight": info(2), "__aux": info(1, 4) }), "available"],
    ["auxBnb", pack({ "a.weight": info(2), "bitsandbytes__aux": info(1, 4) }), "available"],
  ]) {
    const res = await runAll(payload);
    for (const [source, outcome] of Object.entries(res)) {
      assert.equal(outcome.status, expectedStatus, `${label}/${source}: ${outcome.error}`);
      if (label === "auxPrefix" || label === "auxBnb") {
        assert.equal(outcome.storageBytes, 6);
        assert.equal(outcome.parameterTotal, 2);
        assert.equal(outcome.diagnostic.auxiliaryTensorCount, 1);
      }
      if (label === "fnuzOK") {
        assert.equal(outcome.diagnostic.dtypeVerified, true);
        assert.equal(outcome.diagnostic.capacityUsable, true);
      }
    }
  }
});

// ---------- Stage 6: Unified navigationReducer expansion + selection ----------

test("Stage 6: navigationReducer unifies expandedGroups, EXPAND_ALL, COLLAPSE_ALL, and ancestor auto-expansion", () => {
  const graph = {
    root_id: "r0",
    nodes: [
      { id: "r0", parent_id: null, type: "model" },
      { id: "m1", parent_id: "r0", type: "decoder" },
      { id: "l0", parent_id: "m1", type: "layer" },
    ],
  };
  let state = createNavigationState("builtin::demo@main", "r0");
  assert.deepEqual([...state.expandedGroups], ["r0"]);

  state = navigationReducer(state, { type: "SELECT_NODE", graph, path: "l0" });
  assert.equal(state.selectedPath, "l0");
  assert.equal(state.expandedGroups.has("m1"), true);

  state = navigationReducer(state, { type: "TOGGLE_GROUP", path: "m1" });
  assert.equal(state.expandedGroups.has("m1"), false);

  state = navigationReducer(state, { type: "EXPAND_ALL", graph });
  assert.equal(state.expandedGroups.has("m1"), true);

  state = navigationReducer(state, { type: "COLLAPSE_ALL", graph });
  assert.equal(state.selectedPath, null);
  assert.equal(state.focusPath, null);
  assert.deepEqual([...state.expandedGroups], ["r0"]);
});

// ---------- Stage 7: Sparse PP projection weight conservation ----------

test("Stage 7: sparse PP stage projection conserves weights across non-divisible layers, empty stages, and PP=128", () => {
  const structure = buildBuiltinStructure("Qwen/Qwen3.5-0.8B");
  const config = normalizeConfig(structure.extra_config);
  const pp1 = projectPlan({ graph: structure.graph, weightBytes: 10000, config, plan: { tp: 1, pp: 1 } });
  const totalWeight = pp1.stages[0].weightBytes;
  for (const pp of [2, 3, 7, 32, 128]) {
    const proj = projectPlan({ graph: structure.graph, weightBytes: 10000, config, plan: { tp: 1, pp } });
    assert.equal(proj.ok, true);
    assert.equal(proj.stages.length, pp);
    const sum = proj.stages.reduce((acc, s) => acc + s.weightBytes, 0);
    assert.ok(Math.abs(sum - totalWeight) < 1e-6, `Weight conservation failed at PP=${pp}: ${sum} vs ${totalWeight}`);
  }
});
