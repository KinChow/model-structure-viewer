import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { canAnalyzeForward, resolveStructureCapabilities } from "../../structure/capabilities.js";
import { structureCapabilities, structureStatus } from "../../diagnostics.js";
import {
  analyzeModel,
  assembleWorkspaceCostAnalysis,
  buildWorkspaceMemoryContext,
} from "../analyzeModel.js";
import { aggregateCost } from "../aggregate.js";
import { actionsByFormulaGroup } from "../groupActions.js";
import { unknownActions } from "../nullable.js";
import {
  kvBytesPerCard,
  maxContextForStages,
  planFitsCard,
  projectPlan,
  stateBytesPerCard,
} from "../parallel.js";
import {
  layerSpanForNode,
  stageFractionForScope,
  stageIndexForNonLayerPath,
  stageLayerBounds,
  stageOverlapsForSpan,
} from "../stagePlacement.js";
import { pdKvTransferBytes } from "../comm.js";
import {
  classifyNodeLensForChip,
  expandStageWeightBytes,
  prepareNodeLensRows,
} from "../nodeLens.js";
import { recommendSingleNodePlan } from "../parallelDefaults.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { buildWorkspaceFitView } from "../../components/workspaceViewModel.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const loadModelConfig = (id) => JSON.parse(fs.readFileSync(path.join(repoRoot, "models", id, "config.json"), "utf8"));
const A100 = PUBLIC_CHIPS[0];

test("P0 unsupported architecture never reports deploymentFit=true or matrix bound across config-only, header-truth, and skeleton inputs", () => {
  const unsupportedConfig = {
    architectures: ["ReviewFixtureForCausalLM"],
    model_type: "fixture",
    hidden_size: 2048,
    num_hidden_layers: 40,
    num_attention_heads: 16,
    vocab_size: 32000,
  };

  // 1) Config-only unsupported architecture
  const sConfig = buildStructureFromConfig(unsupportedConfig);
  assert.deepEqual(resolveStructureCapabilities(sConfig), {
    forward: false,
    structure: false,
    physicalStorage: false,
    reason: "unsupported-architecture",
  });
  assert.equal(canAnalyzeForward(sConfig), false);
  assert.equal(structureCapabilities(sConfig).forward, false);
  assert.equal(structureStatus(sConfig, "zh").tone, "warn");
  assert.equal(structureStatus(sConfig, "en").label, "Unsupported architecture");
  const aConfig = analyzeModel({ structure: sConfig, machine: A100 });
  assert.equal(aConfig.forwardSupported, false);
  assert.equal(aConfig.cost.totalMacs, null);
  assert.equal(aConfig.cost.computeComplete, false);
  assert.equal(aConfig.deploymentFit.active.deploymentFit, null);
  assert.equal(aConfig.deploymentFit.overall.deploymentFit, null);
  assert.equal(aConfig.roofline.bound, "unknown");
  assert.equal(aConfig.maxContext, null);
  assert.equal(prepareNodeLensRows(sConfig, { plan: { tp: 1 } }).ok, false);
  assert.equal(recommendSingleNodePlan({ graph: sConfig.graph, chip: A100 }).fit, null);
  assert.equal(buildWorkspaceFitView({
    cost: aConfig.cost,
    activeChip: A100,
    deploymentFit: aConfig.deploymentFit,
    roofline: aConfig.roofline,
    requiredGpus: aConfig.requiredGpus,
    totalGpus: aConfig.totalGpus,
    activeMode: "centralized",
  }).costFitStatus, null);

  // 2) Unsupported architecture + header physical totals: preserves storage, keeps compute & deployment unknown
  const sHeader = buildStructureFromConfig(unsupportedConfig, {
    truth: { status: "available", storageBytes: 4000, parameterTotal: 2000, parameterCount: { BF16: 2000 } },
  });
  assert.deepEqual(resolveStructureCapabilities(sHeader), {
    forward: false,
    structure: false,
    physicalStorage: true,
    reason: "unsupported-architecture",
  });
  const aHeader = analyzeModel({ structure: sHeader, machine: A100 });
  assert.equal(aHeader.cost.memory?.weightBytes, 4000);
  assert.equal(aHeader.cost.weightSource, "checkpoint");
  assert.equal(aHeader.cost.totalMacs, null);
  assert.equal(aHeader.deploymentFit.active.deploymentFit, null);
  assert.equal(aHeader.roofline.bound, "unknown");

  // 3) Unsupported architecture + checkpoint tensors -> checkpoint skeleton
  const sSkeleton = buildStructureFromConfig(unsupportedConfig, {
    truth: {
      status: "available",
      tensors: [{ name: "w.weight", shape: [10, 200], dtype: "BF16" }],
      storageBytes: 4000,
      parameterTotal: 2000,
      parameterCount: { BF16: 2000 },
    },
  });
  assert.deepEqual(resolveStructureCapabilities(sSkeleton), {
    forward: false,
    structure: true,
    physicalStorage: true,
    reason: "checkpoint-skeleton",
  });
  const aSkeleton = analyzeModel({ structure: sSkeleton, machine: A100, mode: "pd" });
  assert.equal(aSkeleton.forwardSupported, false);
  assert.equal(aSkeleton.cost.totalMacs, null);
  assert.equal(aSkeleton.deploymentFit.active.deploymentFit, null);
  assert.equal(aSkeleton.deploymentFit.overall.deploymentFit, null);
  assert.equal(aSkeleton.roofline.bound, "unknown");

  // 4) Registered control model still supports full forward analysis
  const sQwen = buildStructureFromConfig(loadModelConfig("Qwen/Qwen3.5-0.8B"));
  assert.equal(resolveStructureCapabilities(sQwen).forward, true);
  const aQwen = analyzeModel({ structure: sQwen, machine: A100 });
  assert.equal(aQwen.forwardSupported, true);
  assert.ok(aQwen.cost.totalMacs > 0);
  assert.equal(aQwen.deploymentFit.active.deploymentFit, true);
});

test("P1 hardware executability separates planValid, topologyFit, and memoryFit in assembleWorkspaceCostAnalysis", () => {
  const structure = buildStructureFromConfig(loadModelConfig("Qwen/Qwen3.5-122B-A10B"));
  const smallStructure = buildStructureFromConfig(loadModelConfig("Qwen/Qwen3.5-0.8B"));

  // TP8 on 1 GPU: planValid=true, topologyFit=false -> planExecutable=false, maxContext=null, hypotheticalMaxContext>0
  const tp8OneGpu = analyzeModel({
    structure,
    machine: A100,
    gpusPerNode: 1,
    plans: { prefill: { tp: 8, pp: 1, ep: 1, dp: 1 } },
  });
  assert.equal(tp8OneGpu.deploymentFit.active.planValid, true);
  assert.equal(tp8OneGpu.planFitsTopology, false);
  assert.equal(tp8OneGpu.planExecutable, false);
  assert.equal(tp8OneGpu.deploymentFit.active.deploymentFit, false);
  assert.equal(tp8OneGpu.maxContext, null);
  assert.ok(tp8OneGpu.hypotheticalMaxContext > 0);

  // Node lens also reflects topology infeasibility when availableGpus is supplied
  const lensOneGpu = prepareNodeLensRows(structure, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    plan: { tp: 8 },
    availableGpus: 1,
    config: tp8OneGpu.config,
    nodeCosts: tp8OneGpu.nodeCosts,
  });
  assert.equal(lensOneGpu.planValid, true);
  assert.equal(lensOneGpu.topologyFit, false);
  assert.equal(lensOneGpu.planExecutable, false);

  // TP8 on 8 GPUs: executable and fits
  const tp8EightGpus = analyzeModel({
    structure,
    machine: A100,
    gpusPerNode: 8,
    plans: { prefill: { tp: 8, pp: 1, ep: 1, dp: 1 } },
  });
  assert.equal(tp8EightGpus.planExecutable, true);
  assert.equal(tp8EightGpus.deploymentFit.active.deploymentFit, true);
  assert.equal(tp8EightGpus.maxContext, tp8EightGpus.hypotheticalMaxContext);
  assert.ok(tp8EightGpus.peakCardVram < A100.memory_bytes);

  // Valid executable plan whose current sequence exceeds VRAM still returns a shorter feasible maxContext (>0)
  const smallChip = { ...A100, memory_bytes: 8 * 1024 ** 3 };
  const overLongSeq = analyzeModel({
    structure: smallStructure,
    machine: smallChip,
    gpusPerNode: 1,
    plans: { prefill: { tp: 1 } },
    loads: { prefill: { batch: 1, sequence: 1_000_000 }, decode: { batch: 1, sequence: 1_000_000 } },
  });
  assert.equal(overLongSeq.planExecutable, true);
  assert.equal(overLongSeq.planFitsMemory, false);
  assert.ok(overLongSeq.maxContext > 0 && overLongSeq.maxContext < 1_000_000);

  // Valid executable plan where fixed resident weights alone exceed card VRAM -> maxContext === 0
  const tooHeavy = analyzeModel({
    structure,
    machine: A100,
    gpusPerNode: 1,
    plans: { prefill: { tp: 1 } },
  });
  assert.equal(tooHeavy.planExecutable, true);
  assert.equal(tooHeavy.planFitsMemory, false);
  assert.equal(tooHeavy.maxContext, 0);

  // Direct call to assembleWorkspaceCostAnalysis with PD dual pools + buildWorkspaceMemoryContext
  const memCtx = buildWorkspaceMemoryContext(smallStructure, { config: overLongSeq.config, mode: "pd" });
  assert.equal(memCtx.graph, smallStructure.graph);
  const directPd = assembleWorkspaceCostAnalysis({
    structure: smallStructure,
    machine: A100,
    mode: "pd",
    phase: "decode",
    plans: { prefill: { tp: 1, pp: 2 }, decode: { tp: 1, pp: 2 } },
    loads: { prefill: { batch: 1, sequence: 4096 }, decode: { batch: 1, sequence: 2048 } },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 2,
    config: overLongSeq.config,
    plan: { tp: 1, pp: 2, ep: 1, dp: 1, attnMode: "tp" },
    load: { batch: 1, sequence: 2048 },
    nodeCosts: overLongSeq.nodeCosts,
    cost: overLongSeq.cost,
    projected: overLongSeq.projected,
    otherMemory: overLongSeq.cost.memory,
  });
  assert.equal(directPd.deploymentFit.mode, "pd");
  assert.equal(directPd.pd.decodeRanks, 2);
});

test("P1 PD transfer maps Prefill pools to Decode PP stages with exact conservation, peak rank, and speculative exclusion", () => {
  const structure = buildStructureFromConfig(loadModelConfig("Qwen/Qwen3.5-0.8B"));
  for (const pp of [1, 2, 4]) {
    const a = analyzeModel({
      structure,
      machine: A100,
      mode: "pd",
      phase: "decode",
      plans: { prefill: { tp: 1, pp }, decode: { tp: 1, pp } },
      loads: { prefill: { batch: 1, sequence: 2048 }, decode: { batch: 1, sequence: 2048 } },
    });
    const expectedStages = a.projected.stages.map((s) => s.kvBytes + s.stateBytes);
    const expectedPeak = Math.max(...expectedStages);
    const expectedTotal = expectedStages.reduce((x, y) => x + y, 0);
    assert.equal(a.pd.decodeRanks, pp);
    assert.equal(a.pd.stages.length, pp);
    assert.ok(Math.abs((a.pd.perDecodeRankBytes + a.pd.perDecodeRankStateBytes) - expectedPeak) < 1e-6);
    assert.ok(Math.abs(a.pd.aggregateBytes - expectedTotal) < 1e-6);
    assert.ok(Math.abs(a.pd.transferSeconds - (expectedPeak / a.pd.linkBandwidth)) < 1e-12);
  }

  // Different Prefill vs Decode sequence lengths and PP: uses Prefill's produced KV, placed on Decode's PP stages
  const diffSide = analyzeModel({
    structure,
    machine: A100,
    mode: "pd",
    phase: "decode",
    plans: { prefill: { tp: 1, pp: 1 }, decode: { tp: 1, pp: 3 } },
    loads: { prefill: { batch: 1, sequence: 1024 }, decode: { batch: 1, sequence: 4096 } },
  });
  const prefillOnly = analyzeModel({
    structure,
    machine: A100,
    mode: "centralized",
    phase: "prefill",
    plans: { prefill: { tp: 1, pp: 1 } },
    loads: { prefill: { batch: 1, sequence: 1024 } },
  });
  assert.equal(diffSide.pd.decodeRanks, 3);
  assert.equal(diffSide.pd.layoutRepackRequired, true);
  assert.ok(diffSide.pd.repackReasons.includes("pp-mismatch"));
  assert.ok(Math.abs(diffSide.pd.aggregateBytes - (prefillOnly.cost.memory.kvBytes + prefillOnly.cost.memory.stateBytes)) < 1e-6);

  // No-ledger PP fallback with remainder layers and null propagation
  const prop = pdKvTransferBytes({
    totalKvBytes: 1000,
    totalStateBytes: 500,
    config: { layers: 5, kvHeads: 4 },
    pdPlan: { prefill_plan: { tp: 1, pp: 1 }, decode_plan: { tp: 2, pp: 2 } },
  });
  assert.equal(prop.scope, "layer-proportional");
  assert.equal(prop.decodeRanks, 4);
  assert.equal(prop.bottleneckStage, 1); // 3 layers vs 2 layers
  assert.ok(Math.abs(prop.aggregateBytes - 1500) < 1e-6);

  const uniform = pdKvTransferBytes({
    totalKvBytes: 200,
    totalStateBytes: 100,
    config: { kvHeads: 1 },
    pdPlan: { prefill_plan: { tp: 1, pp: 1 }, decode_plan: { tp: 1, pp: 2 } },
  });
  assert.equal(uniform.scope, "uniform-no-ledger");
  assert.equal(uniform.perDecodeRankBytes, 100);
  assert.equal(uniform.perDecodeRankStateBytes, 50);

  const nullTransfer = pdKvTransferBytes({
    totalKvBytes: null,
    totalStateBytes: null,
    config: { kvHeads: 1 },
    pdPlan: { prefill_plan: { tp: 1 }, decode_plan: { tp: 1, pp: 2 } },
  });
  assert.equal(nullTransfer.perDecodeRankBytes, null);
  assert.equal(nullTransfer.aggregateBytes, null);
  assert.equal(nullTransfer.transferSeconds, null);
});

test("P1 strict null propagation across unknown leaf, global/group actions, no-graph projection, and node comm scope", () => {
  const structure = buildStructureFromConfig(loadModelConfig("Qwen/Qwen3.5-0.8B"));
  const leaf = structure.graph.nodes.find((n) => n.attributes?.operator_id === "linear");
  const partial = {
    ...structure,
    graph: {
      ...structure.graph,
      nodes: structure.graph.nodes.map((n) => (n === leaf
        ? { ...n, attributes: { ...n.attributes, operator_id: "missing_formula" } }
        : n)),
    },
  };
  const a = analyzeModel({ structure: partial, machine: A100 });
  const prepared = prepareNodeLensRows(partial, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    config: a.config,
    plan: a.plan,
    nodeCosts: a.nodeCosts,
  });
  const lens = classifyNodeLensForChip(prepared, A100);
  const rootPath = partial.graph.root_id;
  assert.equal(a.cost.totalMacs, null);
  assert.equal(a.roofline.bound, "unknown");
  assert.equal(lens.nodes[rootPath].metrics.macs, null);
  assert.equal(lens.nodes[rootPath].metrics.computeSeconds, null);
  assert.equal(lens.nodes[rootPath].bound, "unknown");
  assert.ok(lens.nodes[rootPath].unknownComputePaths.includes(leaf.id));

  // Explicit null vector/sfu/kvRead/indexRead stay null in both global aggregate and formula-group aggregate
  const missing = { matrix: 100, vector: null, sfu: null, bytes: { weights: 10, actIn: 5, actOut: 2, kvRead: null, indexRead: null } };
  const cost = aggregateCost({ graph: structure.graph, config: {}, nodeCosts: [{ path: "test", compute_macs: 100, actions: missing }] });
  assert.equal(cost.actions.vector, null);
  assert.equal(cost.actions.sfu, null);
  assert.equal(cost.actions.kvRead, null);
  assert.equal(cost.actions.indexRead, null);
  const grouped = actionsByFormulaGroup(cost)[0].actions;
  assert.equal(grouped.vector, null);
  assert.equal(grouped.sfu, null);
  assert.equal(grouped.bytes.kvRead, null);
  assert.equal(grouped.bytes.indexRead, null);
  assert.equal(unknownActions().matrix, null);

  // Null KV/state never coerce to 0 in kvBytesPerCard, stateBytesPerCard, projectPlan, or planFitsCard
  assert.equal(kvBytesPerCard(null, {}, {}).bytes, null);
  assert.equal(stateBytesPerCard(null, {}, {}).bytes, null);
  const nullProj = projectPlan({ weightBytes: 90, kvBytes: null, stateBytes: null });
  assert.equal(nullProj.stages[0].kvBytes, null);
  assert.equal(nullProj.stages[0].stateBytes, null);
  assert.equal(nullProj.stages[0].totalBytes, null);
  assert.equal(planFitsCard(nullProj, 100), null);
  assert.equal(maxContextForStages(nullProj.stages, { capacityBytes: 100, sequence: 10, topologyFit: false }), null);

  // Node communication scope: subtree collectives match global nodeBytes, root adds PP without double-counting
  const commAnalysis = analyzeModel({
    structure,
    machine: A100,
    gpusPerNode: 8,
    plans: { prefill: { tp: 2, pp: 2 } },
  });
  const commPrep = prepareNodeLensRows(structure, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    config: commAnalysis.config,
    plan: commAnalysis.plan,
    nodeCosts: commAnalysis.nodeCosts,
  });
  const rootRow = commPrep.rows[0];
  const ownSum = commPrep.rows.reduce((sum, row) => sum + row.ownCommBytes, 0);
  assert.equal(ownSum, commAnalysis.communication.nodeBytes);
  assert.equal(rootRow.subtreeCommBytes, commAnalysis.communication.nodeBytes);
  assert.equal(rootRow.ppCommBytes, commAnalysis.communication.ppBytes);
  assert.equal(rootRow.commBytes, commAnalysis.communication.totalBytes);
  assert.equal(rootRow.commScope, "subtree-plus-pp");
});

test("stagePlacement helpers preserve exact partition conservation for remainder layers, empty stages, and sparse expansion", () => {
  // Remainder layers: 5 layers across PP=3 -> [0..0], [1..2], [3..4]
  const bounds = [0, 1, 2].map((s) => stageLayerBounds(s, 5, 3));
  assert.deepEqual(bounds, [{ start: 0, end: 0 }, { start: 1, end: 2 }, { start: 3, end: 4 }]);

  // Empty stage when PP > layers: 2 layers across PP=4 -> 2 stages empty (end < start)
  const emptyBounds = [0, 1, 2, 3].map((s) => stageLayerBounds(s, 2, 4));
  const covered = emptyBounds.reduce((n, b) => n + Math.max(0, b.end - b.start + 1), 0);
  assert.equal(covered, 2);

  // Conservation: stageFractionForScope sums to exactly 1 for any valid scope
  for (const scope of [{ start: 0, end: 4 }, { start: 1, end: 3 }, { placement: "first" }, { placement: "last" }]) {
    const total = [0, 1, 2].reduce((sum, stage) => sum + stageFractionForScope(scope, stage, 5, 3), 0);
    assert.ok(Math.abs(total - 1) < 1e-12);
  }
  assert.equal(stageFractionForScope({ start: 0, end: 0 }, 0, 1, 1), 1);
  assert.equal(stageFractionForScope({ start: 0, end: 0 }, 1, 1, 1), 0);

  // stageIndexForNonLayerPath
  assert.equal(stageIndexForNonLayerPath("embed_tokens", 4), 0);
  assert.equal(stageIndexForNonLayerPath("lm_head", 4), 3);
  assert.equal(stageIndexForNonLayerPath("model.norm", 4), 3);
  assert.equal(stageIndexForNonLayerPath("mtp.0.proj", 4), 3);
  assert.equal(stageIndexForNonLayerPath("lm_head", 1), 0);

  // layerSpanForNode: range attr, repeated layer, wrapper with single layer child, experts/mtp ignored
  assert.deepEqual(layerSpanForNode({ id: "layers.0", attributes: { range: "2..7" } }), { start: 2, end: 7 });
  assert.deepEqual(layerSpanForNode({ id: "model.layers.4", repeat: 3 }), { start: 4, end: 6 });
  assert.deepEqual(layerSpanForNode({ id: "decoder", repeat: 4, children: [{ id: "layers.0" }] }), { start: 0, end: 3 });
  assert.equal(layerSpanForNode({ id: "mtp.0.layers.0", repeat: 2 }), null);
  assert.equal(layerSpanForNode({ id: "layers.0.mlp.experts.0", repeat: 8 }), null);

  // stageOverlapsForSpan + expandStageWeightBytes
  const overlaps = stageOverlapsForSpan({ start: 0, end: 4 }, 5, 3);
  assert.deepEqual(overlaps, [{ stage: 0, overlap: 1 }, { stage: 1, overlap: 2 }, { stage: 2, overlap: 2 }]);
  assert.deepEqual(stageOverlapsForSpan(null, 5, 3), []);
  assert.deepEqual(expandStageWeightBytes(new Map([[1, 40], [3, 60]]), 4), [0, 40, 0, 60]);
  assert.equal(expandStageWeightBytes(null, 4), null);
});
