import assert from "node:assert/strict";
import test from "node:test";
import {
  combineThreeValuedFit,
  evaluateDeploymentFit,
  maxContextForStages,
  peakCardVramForStages,
  planFitsCard,
  projectPlan,
  ranksAvailable,
  validatePdPlan,
} from "../parallel.js";
import { pdKvTransferBytes } from "../comm.js";
import { stageSharesForScope } from "../stagePlacement.js";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

test("Stage 3: planFitsCard is strictly invariant to stage ordering when over-capacity meets unknown", () => {
  const overSecond = { ok: true, stages: [{ worstTotalBytes: null }, { worstTotalBytes: 101 }] };
  const overFirst = { ok: true, stages: [{ worstTotalBytes: 101 }, { worstTotalBytes: null }] };
  assert.equal(planFitsCard(overSecond, 100), false);
  assert.equal(planFitsCard(overFirst, 100), false);

  const fitAndUnknown = { ok: true, stages: [{ worstTotalBytes: 50 }, { worstTotalBytes: null }] };
  assert.equal(planFitsCard(fitAndUnknown, 100), null);

  const allFit = { ok: true, stages: [{ worstTotalBytes: 50 }, { worstTotalBytes: 100 }] };
  assert.equal(planFitsCard(allFit, 100), true);
});

test("Stage 3: maxContextForStages propagates null on every memory component while preserving known zeroes", () => {
  const validStage = {
    weightBytes: 1000,
    weightWorstBytes: 1000,
    kvBytes: 512,
    boundedKvBytes: 0,
    stateBytes: 0,
    speculativeStateBytes: 0,
    bufferBytes: 0,
  };
  const finiteMax = maxContextForStages([validStage], { capacityBytes: 10000, sequence: 128 });
  assert.ok(Number.isInteger(finiteMax) && finiteMax > 0);

  for (const field of ["weightBytes", "weightWorstBytes", "kvBytes", "boundedKvBytes", "stateBytes", "speculativeStateBytes", "bufferBytes"]) {
    const mutated = { ...validStage, [field]: null };
    assert.equal(
      maxContextForStages([mutated], { capacityBytes: 10000, sequence: 128 }),
      null,
      `maxContextForStages must return null when ${field} is null`,
    );
  }
});

test("Stage 3 & 6: stageSharesForScope aligns projectPlan and pdKvTransferBytes on disjoint null pools", () => {
  assert.deepEqual(stageSharesForScope({ placement: "first" }, 4, 2), [{ stage: 0, share: 1 }]);
  assert.deepEqual(stageSharesForScope({ placement: "last" }, 4, 2), [{ stage: 1, share: 1 }]);
  assert.deepEqual(stageSharesForScope({ start: 0, end: 0 }, 2, 1), [{ stage: 0, share: 1 }]);
  assert.deepEqual(stageSharesForScope({ start: 1, end: 0 }, 2, 2), []);

  const plan = { tp: 1, pp: 2 };
  const config = { layers: 2, attentionHeads: 4, kvHeads: 4 };
  const pools = [
    { scope: { start: 0, end: 0 }, kvBytes: 100, stateBytes: 0, speculativeStateBytes: 0, boundedKvBytes: 0 },
    { scope: { start: 1, end: 1 }, kvBytes: null, stateBytes: 0, speculativeStateBytes: 0, boundedKvBytes: 0 },
  ];
  const ledger = { pools, buffers: [], total: { weightBytes: 10 } };
  const projected = projectPlan({ accounting: ledger, plan, config });
  const pd = pdKvTransferBytes({ config, prefillAccounting: ledger, pdPlan: { decode_plan: plan } });
  assert.deepEqual(projected.stages.map((s) => s.kvBytes), [100, null]);
  assert.deepEqual(pd.stages.map((s) => s.kvBytesPerRank), [100, null]);
  assert.equal(peakCardVramForStages(projected.stages), null);
});

test("Stage 4: TP/PP/EP/DP combination invariants and split capacityFit/deploymentFit contracts", () => {
  assert.equal(combineThreeValuedFit(true, true), true);
  assert.equal(combineThreeValuedFit(true, null), null);
  assert.equal(combineThreeValuedFit(null, false), false);
  assert.equal(combineThreeValuedFit(false, true), false);

  assert.equal(ranksAvailable({ tp: 4, dp: 2, ep: 8 }), true);
  assert.equal(ranksAvailable({ tp: 4, dp: 1, ep: 8 }), false);

  const pdCheck = validatePdPlan({
    prefill_plan: { tp: 2, pp: 1, dp: 1 },
    decode_plan: { tp: 4, pp: 2, dp: 1 },
  }, { layers: 8, attentionHeads: 8, kvHeads: 4 });
  assert.equal(pdCheck.ok, true);

  const cfg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/Qwen/Qwen3.5-35B-A3B/config.json"), "utf8"));
  const structure = buildStructureFromConfig(cfg);
  const baseConfig = { layers: 40, attentionHeads: 16, kvHeads: 2, experts: 256 };
  const plans = [
    { tp: 1, pp: 1, dp: 1, ep: 1 },
    { tp: 2, pp: 2, dp: 1, ep: 2 },
    { tp: 2, pp: 2, dp: 2, ep: 4 },
  ];
  const peaks = plans.map((plan) => {
    const p = projectPlan({ graph: structure.graph, weightBytes: 70e9, kvBytes: 8e9, config: baseConfig, plan });
    assert.equal(p.ok, true);
    const totalWeightAcrossCards = p.stages.reduce((acc, s) => acc + s.weightBytes * plan.tp * plan.dp, 0);
    assert.ok(totalWeightAcrossCards >= 70e9 * 0.99, "sharded + replicated weight sum never drops below model weight");
    return peakCardVramForStages(p.stages);
  });
  assert.ok(peaks[1] < peaks[0], "increasing TP*PP reduces peak per-card VRAM");
  assert.ok(peaks[2] <= peaks[1], "increasing EP/DP further reduces MoE peak per-card VRAM");

  const fitRes = evaluateDeploymentFit({
    mode: "pd",
    phase: "prefill",
    config: baseConfig,
    plans: { prefill: { tp: 2, pp: 1, dp: 1 }, decode: { tp: 4, pp: 1, dp: 1 } },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 4,
    graph: structure.graph,
    weightBytes: 70e9,
    kvBytes: 4e9,
    capacityBytes: 80e9,
  });
  assert.equal(fitRes.mode, "pd");
  assert.equal(fitRes.overall.requiredGpus, 6);
  assert.equal(fitRes.overall.availableGpus, 8);
  assert.equal(fitRes.overall.topologyFit, true);
  assert.equal(fitRes.overall.deploymentFit, true);
});
