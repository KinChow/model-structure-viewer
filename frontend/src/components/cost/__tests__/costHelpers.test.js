import assert from "node:assert/strict";
import test from "node:test";
import {
  buildCostText,
  deploymentClass,
  deploymentFitLabel,
  pdPhaseVerdict,
  resolveActiveFit,
  statusForPhaseFit,
} from "../costHelpers.js";

test("buildCostText returns localized labels and parameterized formatters in zh and en", () => {
  const en = buildCostText("en");
  const zh = buildCostText("zh");
  assert.equal(en.etaFlops, "ηF");
  assert.equal(en.etaHbm, "ηHBM");
  assert.equal(en.etaComm, "ηComm");
  assert.match(en.needsGpus(1), /1 GPU/);
  assert.match(en.needsGpus(4), /4 GPUs/);
  assert.match(zh.needsGpus(4), /4/);
  assert.match(en.chunkedSummary(2048, 512, 4, "1 MB"), /2048/);
  assert.match(zh.chunkedSummary(2048, 512, 4, "1 MB"), /2048/);
});

test("resolveActiveFit uses deploymentFit.active when present and synthesizes fallback otherwise", () => {
  const active = { planValid: true, deploymentFit: true, requiredGpus: 2, availableGpus: 8 };
  assert.equal(resolveActiveFit({ deploymentFit: { active } }), active);

  const validFallback = resolveActiveFit({
    deploymentFit: null,
    planInvalid: false,
    requiredGpus: 4,
    totalGpus: 8,
    planFitsMemory: true,
    planFitsTopology: true,
  });
  assert.deepEqual(validFallback, {
    planValid: true,
    requiredGpus: 4,
    availableGpus: 8,
    memoryFit: true,
    topologyFit: true,
    deploymentFit: true,
    reasons: [],
  });

  const invalidFallback = resolveActiveFit({
    deploymentFit: null,
    planInvalid: true,
    requiredGpus: 16,
    totalGpus: 8,
    planFitsMemory: undefined,
    planFitsTopology: false,
  });
  assert.equal(invalidFallback.deploymentFit, false);
  assert.equal(invalidFallback.memoryFit, null);
});

test("statusForPhaseFit, deploymentFitLabel, deploymentClass, and pdPhaseVerdict cover all verdicts", () => {
  const en = buildCostText("en");
  const zh = buildCostText("zh");

  assert.equal(statusForPhaseFit(null, en, "en"), "unknown");
  assert.equal(statusForPhaseFit({ planValid: false }, en, "en"), en.planInvalid);
  assert.equal(statusForPhaseFit({ planValid: true, topologyFit: false, requiredGpus: 4 }, en, "en"), en.needsGpus(4));
  assert.equal(statusForPhaseFit({ planValid: true, topologyFit: true, memoryFit: false }, en, "en"), en.memoryNoFit);
  assert.equal(statusForPhaseFit({ planValid: true, topologyFit: true, memoryFit: null }, en, "en"), "unknown");
  assert.equal(statusForPhaseFit({ planValid: true, topologyFit: true, memoryFit: true }, en, "en"), en.planValid);

  assert.equal(deploymentFitLabel(null, "en"), "unknown");
  assert.equal(deploymentFitLabel(true, "en"), "fit");
  assert.equal(deploymentFitLabel(false, "zh"), "不适配");

  assert.equal(deploymentClass(true), "fit");
  assert.equal(deploymentClass(false), "no-fit");
  assert.equal(deploymentClass(null), "unknown");

  assert.equal(pdPhaseVerdict(null, en, "en"), "unknown");
  assert.equal(pdPhaseVerdict({ deploymentFit: true }, en, "en"), "fit");
  assert.equal(
    pdPhaseVerdict({ deploymentFit: false, planValid: true, topologyFit: false, requiredGpus: 2 }, en, "en"),
    "not fit (needs 2 GPUs)",
  );
  assert.match(
    pdPhaseVerdict({ deploymentFit: false, planValid: true, topologyFit: true, memoryFit: false }, zh, "zh"),
    /不适配.*显存不足/,
  );
});
