import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { normalizeConfig } from "../../structure/config/normalize.js";
import { computeNodeCosts } from "../compute.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { DEFAULT_EFFICIENCY } from "../efficiency.js";
import { DEFAULT_PLAN } from "../defaults.js";
import { buildAnalysisScenario, deriveComparisonScenario, normalizeCommAssumptions } from "../scenario.js";
import { buildNodeLens, classifyNodeLensForChip, prepareNodeLensRows } from "../nodeLens.js";
import { buildCompareNodeLensOptions, buildNodeLensOptions } from "../../components/workspaceViewModel.js";
import { boundFlips } from "../../diagram/compare.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const rawQwen08B = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));
const qwenStructure = buildStructureFromConfig(rawQwen08B);
const qwenConfig = normalizeConfig(rawQwen08B);
const a100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm") || PUBLIC_CHIPS[0];
const h100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-h100-80gb-sxm") || PUBLIC_CHIPS[1];

test("normalizeCommAssumptions converts GB/s and microseconds only when enabled/positive", () => {
  assert.deepEqual(normalizeCommAssumptions(), {
    interNode: false,
    interNodeBandwidth: undefined,
    commLatencySeconds: undefined,
  });
  assert.deepEqual(
    normalizeCommAssumptions({ interNode: true, interNodeBandwidth: 25, commLatencyUs: 10 }),
    {
      interNode: true,
      interNodeBandwidth: 25e9,
      commLatencySeconds: 10e-6,
    },
  );
  assert.deepEqual(
    normalizeCommAssumptions({ interNode: false, interNodeBandwidth: 25, commLatencyUs: 0 }),
    {
      interNode: false,
      interNodeBandwidth: undefined,
      commLatencySeconds: undefined,
    },
  );
});

test("P1 dual-canvas parity: primary and compare panes produce 0 diff and 0 bound flips under identical inputs", () => {
  const load = { batch: 1, sequence: 2048, chunked: true, chunkSize: 512 };
  const plan = { ...DEFAULT_PLAN, tp: 2 };
  const nodeCosts = computeNodeCosts(qwenStructure.graph, qwenConfig, {
    ...load,
    phase: "prefill",
    visionTokens: 1024,
  });

  const baseOptions = buildNodeLensOptions({
    load,
    plan,
    efficiency: DEFAULT_EFFICIENCY,
    frameworkProfile: "neutral",
    assumptions: { interNode: false, interNodeBandwidth: 0, commLatencyUs: 10 },
    config: qwenConfig,
    nodeCosts,
    phase: "prefill",
  });
  const primary = buildNodeLens(qwenStructure, a100, baseOptions);
  const compareOptions = buildCompareNodeLensOptions(baseOptions, { chip: a100, plan }, {
    basePlan: plan,
    baseLensResult: primary,
  });
  const secondary = buildNodeLens(qwenStructure, a100, compareOptions);

  assert.equal(primary.ok, true);
  assert.equal(secondary.ok, true);
  assert.equal(primary.numChunks, 4);
  assert.equal(secondary.numChunks, 4);
  assert.equal(compareOptions.preparedRows, primary.prepared);

  const commDiffPaths = Object.keys(primary.nodes).filter(
    (k) => primary.nodes[k].times.comm !== secondary.nodes[k].times.comm,
  );
  assert.deepEqual(commDiffPaths, []);
  assert.deepEqual(boundFlips(primary.nodes, secondary.nodes), []);
});

test("dual-canvas inter-node bandwidth update refreshes both primary and compare panes identically", () => {
  const load = { batch: 1, sequence: 2048, chunked: true, chunkSize: 512 };
  const plan = { ...DEFAULT_PLAN, tp: 2 };
  const nodeCosts = computeNodeCosts(qwenStructure.graph, qwenConfig, { ...load, phase: "prefill" });

  const slowBase = buildAnalysisScenario({
    load,
    plan,
    efficiency: DEFAULT_EFFICIENCY,
    assumptions: { interNode: true, interNodeBandwidth: 10, commLatencyUs: 5 },
    config: qwenConfig,
    nodeCosts,
    phase: "prefill",
  });
  const fastBase = buildAnalysisScenario({
    load,
    plan,
    efficiency: DEFAULT_EFFICIENCY,
    assumptions: { interNode: true, interNodeBandwidth: 100, commLatencyUs: 5 },
    config: qwenConfig,
    nodeCosts,
    phase: "prefill",
  });

  const slowPrimary = buildNodeLens(qwenStructure, a100, slowBase);
  const slowCompare = buildNodeLens(qwenStructure, h100, deriveComparisonScenario(slowBase, {
    plan,
    basePlan: plan,
    baseLensResult: slowPrimary,
  }));
  const fastPrimary = buildNodeLens(qwenStructure, a100, fastBase);
  const fastCompare = buildNodeLens(qwenStructure, h100, deriveComparisonScenario(fastBase, {
    plan,
    basePlan: plan,
    baseLensResult: fastPrimary,
  }));

  const commNode = Object.keys(slowPrimary.nodes).find((k) => slowPrimary.nodes[k].times.comm > 0);
  assert.ok(commNode);
  assert.ok(fastPrimary.nodes[commNode].times.comm < slowPrimary.nodes[commNode].times.comm);
  assert.ok(fastCompare.nodes[commNode].times.comm < slowCompare.nodes[commNode].times.comm);
  assert.equal(fastPrimary.nodes[commNode].times.comm, fastCompare.nodes[commNode].times.comm);
});

test("deriveComparisonScenario reuses prepared rows for chip comparison and clears them when plan changes", () => {
  const basePlan = { ...DEFAULT_PLAN, tp: 2 };
  const comparePlan = { ...DEFAULT_PLAN, tp: 4 };
  const baseOpts = buildAnalysisScenario({
    load: { batch: 1, sequence: 512, chunked: false },
    plan: basePlan,
    efficiency: DEFAULT_EFFICIENCY,
    config: qwenConfig,
    phase: "prefill",
  });
  const baseLens = buildNodeLens(qwenStructure, a100, baseOpts);

  const chipCompareOpts = deriveComparisonScenario(baseOpts, {
    plan: { ...DEFAULT_PLAN, tp: 2 },
    basePlan,
    baseLensResult: baseLens,
  });
  assert.equal(chipCompareOpts.preparedRows, baseLens.prepared);

  const planCompareOpts = deriveComparisonScenario(baseOpts, {
    plan: comparePlan,
    basePlan,
    baseLensResult: baseLens,
  });
  assert.equal(planCompareOpts.preparedRows, undefined);
  assert.deepEqual(planCompareOpts.plan, comparePlan);

  const planCompareLens = buildNodeLens(qwenStructure, a100, planCompareOpts);
  assert.equal(planCompareLens.ok, true);
  assert.equal(planCompareLens.plan.tp, 4);
});

test("prepareNodeLensRows and classifyNodeLensForChip handle invalid/missing inputs cleanly", () => {
  assert.equal(prepareNodeLensRows(null).ok, false);
  assert.equal(prepareNodeLensRows(qwenStructure, { plan: { tp: 0 } }).ok, false);
  assert.equal(classifyNodeLensForChip(null, a100).ok, false);
  assert.equal(classifyNodeLensForChip({ ok: false, errors: [{ code: "plan.invalid" }] }, a100).errors[0].code, "plan.invalid");
  assert.equal(classifyNodeLensForChip({ ok: true, rows: [] }, null).ok, false);
});
