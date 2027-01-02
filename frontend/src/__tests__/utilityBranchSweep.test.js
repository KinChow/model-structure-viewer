import assert from "node:assert/strict";
import test from "node:test";

import { exportStructure } from "../exporters.js";
import { getFrameworkRuntimeProfile } from "../frameworkProfiles.js";
import { structureStatus } from "../diagnostics.js";
import { formatIssue, formatIssues, issueKey } from "../i18n/format.js";
import { getChipCoverage } from "../cost/chips/coverage.js";
import { loadLocalChipOverrides, mergeChipCatalog } from "../cost/chips/loadLocal.js";
import { createManualChip } from "../cost/chips/manual.js";
import { buildAnalysisScenario, deriveComparisonScenario } from "../cost/scenario.js";
import { peakCardVramForStages, ranksAvailable, stagePeakVramBytes, validatePdPlan } from "../cost/capacityFit.js";
import { addActions, mergeComputeDtypes } from "../cost/nullable.js";
import { resolveEfficiency } from "../cost/efficiency.js";
import { boundFlips } from "../diagram/compare.js";
import { layoutGraph } from "../diagram/layout.js";
import { modelSidecarDir, normalizeCatalog, staticAssetPath } from "../structure/catalog/manifest.js";
import { formatReleaseTime, modelDisplayName } from "../structure/catalog/modelOrdering.js";
import { collectDiagnostics } from "../structure/diagnostics/collectDiagnostics.js";
import { buildSkeleton } from "../structure/truth/skeleton.js";
import { isQuantizedPath, quantLinearWeightBytes } from "../cost/quantBytes.js";
import { linearAtomSteps, rmsnormAtomSteps } from "../structure/operators/formulas/countsAtomSteps.js";
import { qsaIndexerCounts, qsaSparseAttentionCounts } from "../structure/operators/formulas/qsa.js";
import { linearStateResidentDecl } from "../structure/operators/ops/resident.js";

test("exporters, frameworkProfiles, diagnostics, and i18n/format edge branches", () => {
  const struct = {
    title: "Demo",
    graph: {
      root_id: "root",
      nodes: [
        { id: "123", name: "NumStart", parent_id: null, type: "model" },
        { id: "!!!", name: "Punct", parent_id: "123", type: "layer" },
        { id: "a_b", name: "Dup1", parent_id: "123", type: "layer" },
        { id: "a-b", name: "Dup2", parent_id: "123", type: "layer" },
      ],
      edges: [{ id: "e1", source: "a_b", target: "a-b", kind: "dataflow" }],
    },
  };
  assert.ok(exportStructure(struct, "mermaid").includes("n_123"));
  assert.ok(exportStructure(struct, "dot").includes("digraph"));
  assert.ok(exportStructure({ graph: {} }, "mermaid").includes("flowchart"));
  assert.throws(() => exportStructure(struct, "unknown"), /Unsupported export format/);

  const sglang = getFrameworkRuntimeProfile("sglang");
  assert.ok(sglang.resolveCommunication({ TP: 2, DP: 2 }, false));
  const vllm = getFrameworkRuntimeProfile("vllm");
  assert.ok(vllm.resolvePlan({ TP: 2, DP: 1 }, { experts: 8 }));

  assert.equal(structureStatus(null, "en").tone, "neutral");
  assert.equal(structureStatus({ summary: { strategy: "template+truth-file" } }, "en").tone, "truth");
  assert.equal(structureStatus({ source: { strategy: "mystery-strategy", checkpoint_truth: "empty" } }, "en").tone, "neutral");

  const nested = { code: "model.localReadFailed", params: { detail: "x" }, inner: { code: "chip.missingSource" } };
  assert.ok(formatIssue("en", nested).length > 0);
  assert.equal(formatIssue("en", { message: "raw text" }), "raw text");
  assert.equal(formatIssues("en", null), "");
  assert.ok(issueKey({ code: "a" }, 0).startsWith("a:"));
});

test("cost/chips, scenario, capacityFit, nullable, efficiency, and quantBytes edge branches", async () => {
  const cov = getChipCoverage({ id: "", source: "", confidence: "made-up", peak_flops: { bf16: 1e14 } });
  assert.ok(cov.warnings.length >= 2);
  assert.equal(cov.chipId, null);
  assert.equal(cov.source, null);
  assert.equal(cov.confidence, "made-up");
  assert.equal(getChipCoverage({ id: "x", source: "s" }).confidence, null);

  const merged = mergeChipCatalog([{ id: "pub1" }], [{ id: "pub1", name: "over" }, { id: "loc1" }, null]);
  assert.equal(merged.find((c) => c.id === "loc1").confidence, "local");
  assert.equal(mergeChipCatalog([], null).length, 0);

  await assert.rejects(() => loadLocalChipOverrides({
    fetchImpl: async () => ({
      ok: true,
      json: async () => ({ chips: [{ id: "x", name: "X", vendor: "V", memory_bytes: 1e9, memory_bandwidth: 1e9, peak_flops: { bf16: 1e12 }, confidence: "bogus" }] }),
    }),
  }));
  const okArr = await loadLocalChipOverrides({
    fetchImpl: async () => ({
      ok: true,
      json: async () => ([{ id: "x", name: "X", vendor: "V", source: "internal", memory_bytes: 1e9, memory_bandwidth: 1e9, peak_flops: { bf16: 1e12 } }]),
    }),
  });
  assert.equal(okArr.length, 1);

  const mc = createManualChip({ id: "!!!", name: "", memoryGb: 80, memoryBandwidthTb: 2, bf16Tflops: 300 });
  assert.equal(mc.id, "manual-chip");
  assert.equal(mc.name, "Manual chip");

  // scenario.js
  const sc = buildAnalysisScenario({ dtype: "fp8", bytesPerElement: 1, plan: { tp: 2, pp: 1 }, availableGpus: 8 });
  assert.equal(sc.dtype, "fp8");
  assert.equal(sc.bytesPerElement, 1);
  const derived = deriveComparisonScenario(sc, { availableGpus: 4, baseLensResult: { prepared: { ok: true } } });
  assert.equal(derived.availableGpus, 4);
  const derivedNoPlan = deriveComparisonScenario({ availableGpus: 4 }, { baseLensResult: { prepared: { ok: true } } });
  assert.equal(derivedNoPlan.preparedRows, undefined);

  // capacityFit.js
  assert.equal(ranksAvailable({}), true);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightBytes: undefined, weightWorstBytes: 100 }), 200);
  assert.equal(peakCardVramForStages([{ worstTotalBytes: Infinity }]), null);
  assert.equal(validatePdPlan({ prefillPlan: { tp: 1 }, decodePlan: { tp: 1 } }, {}).ok, true);

  // nullable.js & efficiency.js
  assert.deepEqual(mergeComputeDtypes(null, null), {});
  const summed = addActions(
    { matrix: 1, vector: 0, sfu: 0, bytes: null },
    { matrix: 2, vector: 0, sfu: 0, bytes: { weights: 1, actIn: 1, actOut: 1, kvRead: 5 } },
  );
  assert.equal(summed.matrix, 3);
  const eff = resolveEfficiency({ hbm: -1, comm: 0, intra_node_comm: NaN });
  assert.ok(eff.hbm > 0 && eff.comm > 0 && eff.intra_node_comm > 0);

  // quantBytes.js edge branches
  assert.equal(isQuantizedPath("", null), false);
  assert.equal(isQuantizedPath("", { quant_method: "gptq" }), true);
  assert.equal(isQuantizedPath("model.layers.0.mlp.down_proj", { quant_method: "gptq", dynamic: { "-:[bad(": {} } }), true);
  assert.equal(quantLinearWeightBytes({
    out: 64, inn: 64, path: "m.l",
    quant: { quant_method: "compressed-tensors", config_groups: { g: { targets: ["Linear"], weights: { type: "int", num_bits: 4, group_size: 0 } } } },
  }), null);
  assert.equal(quantLinearWeightBytes({
    out: 64, inn: 64, path: "m.l",
    quant: { quant_method: "compressed-tensors", config_groups: { g: { targets: ["Linear"], weights: { type: "int", strategy: "group", symmetric: false, num_bits: 4 } } } },
  }), null);
  assert.ok(quantLinearWeightBytes({
    out: 64, inn: 64, path: "m.l",
    quant: { quant_method: "compressed-tensors", config_groups: { g: { targets: ["Linear"], weights: { type: "int", strategy: "group", symmetric: true, num_bits: 4 } } } },
  }) > 0);
});

test("diagram compare/layout, catalog, diagnostics, skeleton, and formula helpers edge branches", () => {
  const diffs = boundFlips({ a: {}, b: { bound: "compute" } }, { a: { bound: "memory" }, b: {} });
  assert.equal(diffs.length, 2);

  assert.throws(() => layoutGraph({}), /requires structure.graph/);
  const lo = layoutGraph({
    graph: {
      nodes: [{ id: "r", name: "R", parent_id: null, type: "model" }],
    },
  }, null);
  assert.equal(lo.rootId, "r");

  assert.deepEqual(normalizeCatalog(null).models, []);
  assert.equal(staticAssetPath("a/b", "/msv"), "/msv/a/b");
  assert.equal(staticAssetPath("a/b", "/msv/"), "/msv/a/b");
  assert.equal(modelSidecarDir(null), "");
  assert.equal(modelDisplayName({ modelId: "org/my-model" }), "my-model");
  assert.equal(modelDisplayName({ modelId: "" }), "");
  assert.equal(formatReleaseTime(null), "");

  const diag = collectDiagnostics({
    resolved: { architecture: "TestArch" },
    normalized: { modelType: "test" },
    network: null,
    layerConservation: { conserved: false, physicalLayers: 4, executedLayers: 2 },
  });
  assert.ok(diag.layer_conservation);

  const sk = buildSkeleton([
    { name: "model.layers.0.b.weight", dtype: "BF16", shape: [4, 4] },
    { name: "model.layers.0.a.weight", dtype: "BF16", shape: [4, 4] },
    { name: "model.layers.1.a.weight", dtype: "BF16", shape: [4, 4] },
    { name: "model.layers.2.a.weight", dtype: "BF16", shape: [4, 4] },
    { name: "model.layers.2.a.bias", dtype: "BF16", shape: [4] },
  ], { preserveExpandedTruth: true });
  assert.ok(sk.children.length > 0);

  for (const bias of [false, true]) {
    const step = linearAtomSteps({ tokens: 16, inDim: 64, out: 64, b: 2, bias });
    assert.ok(step.decompose.length >= 1);
    assert.equal(step.resident.length, bias ? 1 : 0);
    assert.ok(step.compulsory > 0);
  }
  for (const gated of [false, true]) {
    const step = rmsnormAtomSteps({ tokens: 16, hidden: 64, b: 2, gated, weightOne: false });
    assert.ok(step.decompose.length >= 1);
    assert.ok(step.resident.length >= 1);
    assert.ok(step.compulsory > 0);
  }

  assert.ok(qsaIndexerCounts({ queryTokens: 8, keyTokens: 32, heads: 2, dim: 0, pool: 0, b: 0, inDim: 32, budget: 8, phase: "prefill" }).bytes.indexRead >= 0);
  assert.ok(qsaSparseAttentionCounts({ queryTokens: 8, keyTokens: 32, headDim: 32, valueDim: 32, budget: 8, blockSize: 4, phase: "prefill" }).matrix >= 0);
  assert.equal(linearStateResidentDecl({}).state_elements, 0);
});
