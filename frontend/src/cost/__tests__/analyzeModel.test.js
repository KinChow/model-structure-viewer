import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { analyzeModel } from "../analyzeModel.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { maxContextForStages, ranksAvailable, stageIndexForNonLayerPath } from "../parallel.js";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../nodeLens.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { formatIssues } from "../../i18n/format.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function loadModel(id) {
  const config = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", id, "config.json"), "utf8"));
  const truthPath = path.join(REPO_ROOT, "models", id, "header-truth.json");
  const truth = fs.existsSync(truthPath) ? JSON.parse(fs.readFileSync(truthPath, "utf8")) : null;
  return buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth }));
}

test("analyzeModel enforces deployment decision table including single-card EP8 infeasibility", () => {
  const structure = loadModel("Qwen/Qwen3.5-122B-A10B");
  const a100 = PUBLIC_CHIPS[0];

  // Case 1: EP8 with TP=1, DP=1 -> plan invalid, errors non-empty, hardware maxContext is null
  const ep8 = analyzeModel({
    structure,
    machine: a100,
    phase: "prefill",
    plans: { prefill: { tp: 1, pp: 1, dp: 1, ep: 8 } },
    loads: { prefill: { batch: 1, sequence: 2048 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(ep8.deploymentFit.active.planValid, false);
  assert.equal(ep8.deploymentFit.active.deploymentFit, false);
  assert.equal(ep8.planExecutable, false);
  assert.ok(ep8.deploymentFit.active.errors.some((e) => e.code === "plan.epRanksUnavailable"));
  assert.match(formatIssues("en", ep8.deploymentFit.active.errors), /EP=8/);
  assert.match(formatIssues("zh", ep8.deploymentFit.active.errors), /EP=8/);
  assert.equal(ep8.maxContext, null);
  assert.ok(ep8.hypotheticalMaxContext > 0);
  assert.equal(
    maxContextForStages(ep8.projected.stages, { capacityBytes: a100.memory_bytes, sequence: 2048, plan: ep8.plan }),
    null,
  );
  assert.equal(ranksAvailable(ep8.plan), false);

  // Case 2: EP1 on 1× A100 -> valid plan, OOM -> maxContext = 0
  const ep1 = analyzeModel({
    structure,
    machine: a100,
    phase: "prefill",
    plans: { prefill: { tp: 1, pp: 1, dp: 1, ep: 1 } },
    loads: { prefill: { batch: 1, sequence: 2048 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(ep1.deploymentFit.active.planValid, true);
  assert.equal(ep1.deploymentFit.active.memoryFit, false);
  assert.equal(ep1.maxContext, 0);

  // Case 3: Missing chip capacity -> deploymentFit unknown, maxContext null
  const noCap = analyzeModel({
    structure,
    machine: { ...a100, memory_bytes: 0 },
    phase: "prefill",
    plans: { prefill: { tp: 1, pp: 1, dp: 1, ep: 1 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(noCap.deploymentFit.active.deploymentFit, null);
  assert.equal(noCap.maxContext, null);

  // Case 4: Valid executable plan that fits -> deploymentFit true, maxContext > 0
  const fit = analyzeModel({
    structure,
    machine: a100,
    phase: "prefill",
    plans: { prefill: { tp: 8, pp: 1, dp: 1, ep: 8 } },
    loads: { prefill: { batch: 1, sequence: 2048 } },
    nodes: { centralized: 1 },
    gpusPerNode: 8,
  });
  assert.equal(fit.deploymentFit.active.planValid, true);
  assert.equal(fit.deploymentFit.active.deploymentFit, true);
  assert.ok(fit.maxContext > 0);
});

test("PP>1 nodeLens uses peak stage weights for per-card VRAM and separates cross-stage totals", () => {
  const structure = loadModel("Qwen/Qwen3.5-122B-A10B");
  const a100 = PUBLIC_CHIPS[0];
  const analysis = analyzeModel({
    structure,
    machine: a100,
    phase: "prefill",
    plans: { prefill: { tp: 1, pp: 2, dp: 1, ep: 1 } },
    loads: { prefill: { batch: 1, sequence: 2048 } },
    nodes: { centralized: 1 },
    gpusPerNode: 2,
  });
  const prepared = prepareNodeLensRows(structure, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    config: analysis.config,
    plan: analysis.plan,
    nodeCosts: analysis.nodeCosts,
  });
  assert.equal(prepared.ok, true);
  const lens = classifyNodeLensForChip(prepared, a100);
  assert.equal(lens.ok, true);

  const stageWeights = analysis.projected.stages.map((s) => s.weightBytes);
  const heaviestStage = Math.max(...stageWeights);
  const totalStageWeight = stageWeights.reduce((a, b) => a + b, 0);

  const rootRow = prepared.rows[0];
  assert.equal(rootRow.spansMultipleStages, true);
  assert.ok(
    Math.abs(rootRow.heaviestStageWeightBytes - heaviestStage) / heaviestStage < 1e-5,
    `root peak stage ${rootRow.heaviestStageWeightBytes} should match projected heaviest stage ${heaviestStage}`,
  );
  assert.ok(
    Math.abs(rootRow.crossStageWeightBytes - totalStageWeight) / totalStageWeight < 1e-5,
    `root cross-stage ${rootRow.crossStageWeightBytes} should match sum of stages ${totalStageWeight}`,
  );

  const decoderRow = prepared.rows.find((r) => r.node.type === "decoder" || r.node.name === "Decoder Layers");
  assert.ok(decoderRow, "should find Decoder Layers container");
  assert.equal(decoderRow.spansMultipleStages, true);
  const decoderLens = lens.nodes[decoderRow.path];
  assert.equal(decoderLens.metrics.weightScope, "peak-stage");
  assert.ok(decoderLens.metrics.heaviestStageWeightBytes <= heaviestStage + 1);
  assert.ok(decoderLens.metrics.heaviestStageWeightBytes < decoderLens.metrics.crossStageWeightBytes);

  assert.equal(stageIndexForNonLayerPath("lm_head", 2), 1);
  assert.equal(stageIndexForNonLayerPath("final_norm", 2), 1);
  assert.equal(stageIndexForNonLayerPath("embed_tokens", 2), 0);
  assert.equal(stageIndexForNonLayerPath("lm_head", 1), 0);
});

test("arbitrary runtime node ID renumbering preserves weights, MACs, stages, and root nodeLens", () => {
  const structure = loadModel("Qwen/Qwen3.5-122B-A10B");
  const a100 = PUBLIC_CHIPS[0];
  const g = structure.graph;
  const rename = new Map(g.nodes.map((n, i) => [n.id, `N${i}`]));
  const remappedGraph = {
    ...g,
    root_id: rename.get(g.root_id),
    nodes: g.nodes.map((n) => ({
      ...n,
      id: rename.get(n.id),
      parent_id: n.parent_id ? rename.get(n.parent_id) : null,
    })),
    edges: g.edges.map((e) => ({
      ...e,
      source: rename.get(e.source),
      target: rename.get(e.target),
    })),
  };

  const before = analyzeModel({ structure, machine: a100, phase: "decode" });
  const after = analyzeModel({ structure: { ...structure, graph: remappedGraph }, machine: a100, phase: "decode" });
  assert.equal(after.cost.memory.weightBytes, before.cost.memory.weightBytes);
  assert.equal(after.cost.totalMacs, before.cost.totalMacs);
  assert.equal(after.projected.stages[0].weightBytes, before.projected.stages[0].weightBytes);

  const lensBefore = prepareNodeLensRows(structure, {
    phase: "decode",
    batch: 1,
    sequence: 2048,
    config: before.config,
    plan: before.plan,
    nodeCosts: before.nodeCosts,
  });
  const lensAfter = prepareNodeLensRows({ ...structure, graph: remappedGraph }, {
    phase: "decode",
    batch: 1,
    sequence: 2048,
    config: after.config,
    plan: after.plan,
    nodeCosts: after.nodeCosts,
  });
  assert.equal(lensAfter.rows[0].aggregate_weightBytes, lensBefore.rows[0].aggregate_weightBytes);
  assert.equal(lensAfter.rows[0].aggregate_macs, lensBefore.rows[0].aggregate_macs);
  assert.ok(lensAfter.rows[0].aggregate_weightBytes > 0);
  assert.ok(lensAfter.rows[0].aggregate_macs > 0);
});
