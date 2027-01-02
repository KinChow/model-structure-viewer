import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { analyzeModel, computeOtherPhaseMemory } from "../analyzeModel.js";
import {
  buildNodeLens,
  classifyNodeLensForChip,
  expandStageWeightBytes,
  prepareNodeLensRows,
} from "../nodeLens.js";
import {
  kvBytesPerCard,
  nodeCostPerCard,
  projectPlan,
  stateBytesPerCard,
  weightBytesPerCard,
} from "../planProjection.js";
import {
  childRepeatMultiplier,
  childResidentRepeat,
  isDiagnosticNode,
  isExecutionDisabled,
  residentRepeat,
  walkStructure,
} from "../traverse.js";
import {
  checkpointTruthModel,
  costSummaryModel,
  diagnosticsModel,
  etaDisclosureModel,
  macsSourceLabel,
  macsSourcesModel,
  missingLabelsModel,
  valueSourceCountsModel,
} from "../ui.js";
import {
  expertAllToAllBytes,
  pipelineP2PBytes,
  pipelineStageHops,
  ringAllReduceBytes,
} from "../comm.js";
import { evaluateDeploymentFit } from "../deploymentFit.js";
import { classifyRoofline } from "../roofline.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readModelConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

test("nodeLens: PP>1 sparse stage weights, missing inputs, forward-unsupported, invalid plans, and unknown weights", () => {
  assert.equal(expandStageWeightBytes(null, 2), null);
  assert.equal(expandStageWeightBytes(new Map([[0, 100]]), 1), null);
  assert.deepEqual(expandStageWeightBytes(new Map([[0, 10], [2, 30], [5, 99], [-1, 5]]), 4), [10, 0, 30, 0]);

  // Missing inputs
  assert.equal(prepareNodeLensRows(null).ok, false);
  assert.equal(prepareNodeLensRows({ graph: {} }).ok, false);
  assert.equal(classifyNodeLensForChip(null, A100).ok, false);
  assert.equal(classifyNodeLensForChip({ ok: false, errors: [{ code: "err" }] }, A100).ok, false);
  assert.equal(buildNodeLens(null, A100).ok, false);

  // Forward-unsupported structure
  const badCfg = { ...readModelConfig("Qwen/Qwen3.5-0.8B"), text_config: { ...readModelConfig("Qwen/Qwen3.5-0.8B").text_config, hidden_size: 0 } };
  const badStruct = buildStructureFromArtifacts(createModelArtifacts({ config: badCfg }));
  assert.equal(prepareNodeLensRows(badStruct).ok, false);
  assert.equal(buildNodeLens(badStruct, A100).ok, false);

  // Valid PP=4 + vision model (Qwen3.5-0.8B) with chunked prefill & decode + untrusted checkpoint + insufficient GPUs
  const vlCfg = readModelConfig("Qwen/Qwen3.5-0.8B");
  const vlStruct = buildStructureFromArtifacts(createModelArtifacts({ config: vlCfg, modelId: "Qwen/Qwen3.5-0.8B" }));
  // Invalid plan rejected
  assert.equal(prepareNodeLensRows(vlStruct, { plan: { tp: 0, pp: 1 } }).ok, false);
  const ppPrepared = prepareNodeLensRows(vlStruct, {
    phase: "prefill",
    sequence: 2048,
    chunked: true,
    chunkSize: 512,
    plan: { tp: 1, pp: 4 },
    availableGpus: 2,
  });
  assert.equal(ppPrepared.ok, true);
  assert.equal(ppPrepared.topologyFit, false);
  assert.equal(ppPrepared.planExecutable, false);
  const rootRow = ppPrepared.rows.find((r) => r.path === vlStruct.graph.root_id);
  assert.ok(rootRow.spansMultipleStages);
  assert.equal(rootRow.commScope, "subtree-plus-pp");
  const denseArr = expandStageWeightBytes(rootRow.stageWeightMap, 4);
  assert.equal(denseArr.length, 4);

  const lensRes = classifyNodeLensForChip(ppPrepared, A100, { interNode: true });
  assert.equal(lensRes.ok, true);
  assert.equal(lensRes.nodes[vlStruct.graph.root_id].metrics.weightScope, "peak-stage");

  // Untrusted checkpoint zeroes/nulls weights and propagates null heaviestStageWeightBytes across PP>1
  const untrusted = {
    ...vlStruct,
    source: { ...vlStruct.source, checkpoint_trust: { capacityUsable: false } },
  };
  const untrustedPrep = prepareNodeLensRows(untrusted, { phase: "decode", plan: { tp: 1, pp: 2 } });
  assert.equal(untrustedPrep.ok, true);
  const untrustedRoot = untrustedPrep.rows.find((r) => r.path === untrusted.graph.root_id);
  assert.equal(untrustedRoot.heaviestStageWeightBytes, null);

  // buildNodeLens reuses pre-built preparedRows
  const reused = buildNodeLens(vlStruct, A100, { preparedRows: ppPrepared });
  assert.equal(reused.ok, true);
});

test("analyzeModel, deploymentFit, and planProjection: unsupported PD/centralized, invalid plans, edge sharding", () => {
  // computeOtherPhaseMemory edge guards
  assert.equal(computeOtherPhaseMemory({ mode: "centralized" }), null);
  assert.equal(computeOtherPhaseMemory({ mode: "pd", graph: null, config: null }), null);

  // Unsupported model in both centralized and PD mode
  const badCfg = { ...readModelConfig("Qwen/Qwen3.5-0.8B"), text_config: { ...readModelConfig("Qwen/Qwen3.5-0.8B").text_config, hidden_size: 0 } };
  const badStruct = buildStructureFromArtifacts(createModelArtifacts({ config: badCfg }));
  const unsupCent = analyzeModel({ structure: badStruct, machine: A100, mode: "centralized", gpusPerNode: 8 });
  assert.equal(unsupCent.forwardSupported, false);
  assert.equal(unsupCent.deploymentFit.overall.deploymentFit, null);

  const unsupPdPrefill = analyzeModel({ structure: badStruct, machine: A100, mode: "pd", phase: "prefill", gpusPerNode: 8 });
  assert.equal(unsupPdPrefill.deploymentFit.mode, "pd");
  const unsupPdDecode = analyzeModel({ structure: badStruct, machine: A100, mode: "pd", phase: "decode", gpusPerNode: 8 });
  assert.equal(unsupPdDecode.deploymentFit.active, unsupPdDecode.deploymentFit.decode);

  // Valid model in PD mode for both prefill and decode + insufficient topology
  const qCfg = readModelConfig("Qwen/Qwen3.5-0.8B");
  const qStruct = buildStructureFromArtifacts(createModelArtifacts({ config: qCfg, modelId: "Qwen/Qwen3.5-0.8B" }));
  const pdDecode = analyzeModel({
    structure: qStruct,
    machine: A100,
    mode: "pd",
    phase: "decode",
    gpusPerNode: 4,
    nodes: { prefill: 1, decode: 1 },
    plans: { prefill: { tp: 4, pp: 1 }, decode: { tp: 4, pp: 2 } },
  });
  assert.equal(pdDecode.forwardSupported, true);
  assert.equal(pdDecode.planFitsTopology, false);
  assert.equal(pdDecode.maxContext, null);

  // planProjection edge cases
  assert.equal(kvBytesPerCard(1000, {}, { tp: 0 }).bytes, null);
  assert.equal(kvBytesPerCard(null, { attentionHeads: 8, kvHeads: 2 }, { tp: 2 }).bytes, null);
  assert.equal(stateBytesPerCard(1000, {}, { tp: 0 }).bytes, null);
  assert.equal(stateBytesPerCard(null, {}, { tp: 2 }).bytes, null);
  assert.equal(stateBytesPerCard(1000, {}, { tp: 2, attnMode: "dp" }).shardFactor, 1);
  assert.equal(weightBytesPerCard(100, { attributes: {} }, { tp: 2 }).axis, "unknown");
  assert.equal(weightBytesPerCard(0, { attributes: {} }, { tp: 2 }).axis, "replicated");
  assert.equal(projectPlan({ graph: badStruct.graph }).ok, false);
  assert.equal(projectPlan({ weightBytes: 100, config: { layers: 4 }, plan: { tp: 0 } }).ok, false);

  // nodeCostPerCard with unknown/missing shapes & actions
  const nc = nodeCostPerCard({ macs: null, weightBytes: 100, actInBytes: 10, actOutBytes: 20 }, { attributes: {} }, { tp: 2 });
  assert.equal(nc.macs, null);

  // evaluateDeploymentFit edge branches (null machine/capacity, invalid plan, PD with missing projections)
  const fitBad = evaluateDeploymentFit({
    mode: "centralized",
    plan: { tp: 0, pp: 1 },
    config: {},
    nodes: { centralized: 1 },
    gpusPerNode: 8,
    capacityBytes: 80e9,
  });
  assert.equal(fitBad.active.planValid, false);
});

test("traverse, comm, roofline, and ui view-model edge branches", () => {
  // traverse helpers
  assert.equal(isDiagnosticNode({ type: "checkpoint-gaps" }), true);
  assert.equal(isDiagnosticNode({ attributes: { execution_role: "diagnostic" } }), true);
  assert.equal(isExecutionDisabled({ attributes: { compute_multiplier: 0 } }), true);
  assert.equal(isExecutionDisabled({ repeat: 0 }), true);
  assert.equal(childRepeatMultiplier({ repeat: 4 }, 0), 0);
  assert.equal(childRepeatMultiplier({ repeat: 4 }, 2, { repeatHandled: true }), 2);
  assert.equal(residentRepeat({ repeat: 0, children: [{ id: "a.0" }, { id: "a.1" }] }), 1);
  assert.equal(residentRepeat({ repeat: 0, children: [], attributes: { modules: 3 } }), 3);
  assert.equal(residentRepeat({ repeat: 0, children: [] }), 1);
  assert.equal(residentRepeat({ repeat: 0, children: [{ repeat: 2 }] }), 1);
  assert.equal(childResidentRepeat({ repeat: 2 }, 3, { repeatHandled: true }), 3);
  // walkStructure empty graph and diagnostic/weight_resident=false nodes
  walkStructure(null, () => { throw new Error("should not visit"); });
  const visited = [];
  walkStructure({
    nodes: [
      { id: "r", parent_id: null, type: "model" },
      { id: "r.diag", parent_id: "r", type: "checkpoint-gaps" },
      { id: "r.norez", parent_id: "r", type: "op", attributes: { weight_resident: false, compute_multiplier: 0 } },
    ],
  }, (ctx) => visited.push(ctx));
  assert.equal(visited.length, 3);
  assert.equal(visited[1].diagnostic, true);
  assert.equal(visited[2].weightResident, 0);

  // comm helpers invalid inputs & Loop physical_range hops
  assert.equal(ringAllReduceBytes({ tp: 0, hidden: 100 }), 0);
  assert.equal(ringAllReduceBytes({ tp: 2, hidden: -1 }), 0);
  assert.equal(expertAllToAllBytes({ hidden: -1, expertsPerToken: 2 }), 0);
  assert.equal(expertAllToAllBytes({ hidden: 128, expertsPerToken: -1 }), 0);
  assert.equal(pipelineP2PBytes({ pp: 0, hidden: 128 }), 0);
  assert.equal(pipelineStageHops({ pp: 1 }), 0);
  assert.equal(pipelineStageHops({ pp: 4, graph: null, config: {} }), 3);
  const loopHops = pipelineStageHops({
    pp: 2,
    config: { layers: 4 },
    graph: {
      root_id: "root",
      nodes: [
        { id: "root", parent_id: null, type: "model" },
        { id: "root.g0", parent_id: "root", type: "layer-group", attributes: { physical_range: "0..3" } },
        { id: "root.g1", parent_id: "root", type: "layer-group", attributes: { physical_range: "1..2" } },
        { id: "root.bad", parent_id: "root", type: "layer-group", attributes: { physical_range: "bad" } },
      ],
    },
  });
  assert.ok(loopHops >= 2);

  // roofline with missing chip/rates & unknown actions
  const rlEmpty = classifyRoofline({}, A100);
  assert.equal(rlEmpty.bound, "unknown");
  const rlNoChip = classifyRoofline({ actions: { matrix: 100, bytes: { weights: 10 } } }, {});
  assert.equal(rlNoChip.bound, "unknown");

  // ui.js view models
  assert.equal(macsSourceLabel(null), null);
  assert.equal(macsSourceLabel("custom-src"), "custom-src");
  assert.deepEqual(macsSourcesModel({ formula: 0, unknown: 2 }, { english: true }).map((x) => x.source), ["unknown"]);
  assert.equal(valueSourceCountsModel(null), null);
  assert.equal(valueSourceCountsModel({ nodes: [{ node: { params: null } }] }), null);
  assert.equal(valueSourceCountsModel({
    nodes: [{ node: { params: 10, value_source: "checkpoint" } }, { node: { params: 20, value_source: "config" } }],
  }, { english: true }).checkpoint, 1);
  assert.ok(etaDisclosureModel({ english: true }).short.length > 0);
  assert.equal(missingLabelsModel(["peak_flops.fp8", "mystery_key"], { english: true }).length, 2);

  // checkpointTruthModel variants: hidden, unverified, fallback, empty, unavailable, with revisions
  assert.equal(checkpointTruthModel({ checkpoint_truth: "available" }).show, false);
  assert.equal(checkpointTruthModel({ checkpoint_truth: "unverified", config_endpoint: "hf", config_commit: "abc" }, { english: true }).tone, "warn");
  assert.equal(checkpointTruthModel({ checkpoint_truth: "available", config_endpoint: "a", checkpoint_truth_endpoint: "b", checkpoint_truth_revision: "main" }).tone, "warn");
  assert.equal(checkpointTruthModel({ checkpoint_truth: "empty" }).tone, "error");
  assert.equal(checkpointTruthModel({ checkpoint_truth: "unavailable", checkpoint_truth_error: "404" }).tone, "error");

  // costSummaryModel & diagnosticsModel variants
  const cs = costSummaryModel({ weightSource: "custom_src" }, { bound: "custom_bound", times: { custom: null, matrix: 1 } }, { english: true });
  assert.equal(cs.weightSourceLabel, "custom_src");
  assert.equal(diagnosticsModel({ strategy: "no-truth" }, { english: true }).banner.skeleton, false);
  assert.equal(diagnosticsModel({ strategy: "other-strategy" }).banner.text, null);
});
