import assert from "node:assert/strict";
import test from "node:test";

import {
  evaluateDeploymentFit,
  expertWeightRange,
  kvBytesPerCard,
  maxContextForStages,
  nodeCostPerCard,
  planFitsCard,
  projectNodePlan,
  projectPdFit,
  projectPlan,
  stateBytesPerCard,
  weightBytesPerCard,
} from "../parallel.js";
import {
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  resolveCompressedTensorGroup,
} from "../../shared/quantization.js";

test("parallel.js covers invalid plans, undeclared weights, DP attention, uncertainty bounds, and PD evaluation branches", () => {
  assert.equal(kvBytesPerCard(100, {}, { tp: 0 }).bytes, null);
  assert.equal(stateBytesPerCard(100, {}, { tp: 0 }).bytes, null);
  assert.equal(kvBytesPerCard(100, { kvHeads: 4 }, { tp: 4, attnMode: "dp" }).shardFactor, 1);
  assert.equal(stateBytesPerCard(100, {}, { tp: 4, attnMode: "dp" }).shardFactor, 1);

  assert.deepEqual(expertWeightRange(-1, 8, 2), { averageBytes: null, worstBytes: null, expertsPerRank: null });
  assert.deepEqual(expertWeightRange(100, 0, 2), { averageBytes: null, worstBytes: null, expertsPerRank: null });

  assert.deepEqual(weightBytesPerCard(100, { id: "x", attributes: {} }, { tp: 2 }), { bytes: 100, divisor: 1, axis: "unknown" });
  assert.deepEqual(weightBytesPerCard(0, { id: "x", attributes: {} }, { tp: 2 }), { bytes: 0, divisor: 1, axis: "replicated" });

  // nodeCostPerCard with null weightBytes, matrixTf32, kvRead, indexRead, and RowParallel split="input"
  const rowNode = { id: "o_proj", attributes: { weightMatrices: [{ class: "tp", out: 4, in: 4, split: "input" }] } };
  const projectedNode = nodeCostPerCard({
    macs: 40,
    weightBytes: null,
    actInBytes: 16,
    actOutBytes: 16,
    actions: {
      matrix: 40,
      matrixTf32: 10,
      computeDtype: "tf32",
      vector: 8,
      sfu: 4,
      bytes: { weights: null, actIn: 16, actOut: 16, kvRead: 8, indexRead: 4 },
      commBytes: 2,
    },
  }, rowNode, { tp: 2 });
  assert.equal(projectedNode.weightBytes, null);
  assert.equal(projectedNode.actions.matrixTf32, 5);
  assert.equal(projectedNode.actions.bytes.kvRead, 4);
  assert.equal(projectedNode.actions.bytes.indexRead, 2);
  assert.equal(projectedNode.actions.bytes.actIn, 8);
  assert.equal(projectedNode.actions.bytes.actOut, 16);

  assert.equal(projectPlan({ plan: { tp: 0 } }).ok, false);
  assert.equal(projectNodePlan({ plan: { tp: 0 } }).ok, false);
  assert.equal(projectPdFit({ pdPlan: { prefill_plan: { tp: 0 }, decode_plan: { tp: 1 } } }).ok, false);

  // planFitsCard branches: undefined, invalid plan, bad capacity, placementUncertainty boundary
  assert.equal(planFitsCard(null, 100), undefined);
  assert.equal(planFitsCard({ ok: false, stages: [] }, 100), null);
  assert.equal(planFitsCard({ ok: true, stages: [{ totalBytes: 50 }] }, 0), null);
  assert.equal(planFitsCard({ ok: true, stages: [{ totalBytes: 95, weightBytes: 95, placementUncertainty: 10 }] }, 100), null);
  assert.equal(planFitsCard({ ok: true, stages: [{ totalBytes: 120, weightBytes: 120, placementUncertainty: 10 }] }, 100), false);

  // maxContextForStages edge branches
  assert.equal(maxContextForStages([], { capacityBytes: 100, sequence: 10 }), null);
  assert.equal(maxContextForStages([{ weightBytes: 50, kvBytes: 10, placementUncertainty: 5 }], { capacityBytes: 100, sequence: 10 }), null);
  assert.equal(maxContextForStages([{ weightBytes: 50, kvBytes: 0 }], { capacityBytes: 100, sequence: 10 }), null);
  assert.equal(maxContextForStages([{ weightBytes: 150, kvBytes: 10 }], { capacityBytes: 100, sequence: 10 }), 0);

  // evaluateDeploymentFit: PD mode with scalar nodes, weightBytes-only fallback, unknown capacity
  const pdFitUnknown = evaluateDeploymentFit({
    mode: "pd",
    phase: "prefill",
    nodes: 2,
    gpusPerNode: 4,
    weightBytes: 1000,
    kvBytes: 200,
    plans: { prefill: { tp: 2 }, decode: { tp: 2 } },
    capacityBytes: 0,
  });
  assert.equal(pdFitUnknown.overall.deploymentFit, null);
  assert.ok(pdFitUnknown.overall.reasons.includes("unknown-capacity"));

  const centralAutoProj = evaluateDeploymentFit({
    mode: "centralized",
    nodes: 1,
    gpusPerNode: 2,
    weightBytes: 100,
    kvBytes: 20,
    plan: { tp: 2 },
    capacityBytes: 1000,
  });
  assert.equal(centralAutoProj.active.deploymentFit, true);
});

test("quantization.js covers fused gate_up_proj conflicts, compressed-tensors suffixes, and header unpacking edge paths", () => {
  const ctQuant = {
    quant_method: "compressed-tensors",
    ignore: ["lm_head", "model.layers.0.mlp.experts.0.gate_proj"],
    config_groups: {
      g1: {
        targets: ["Linear"],
        format: "pack-quantized",
        weights: { num_bits: 4, group_size: 128 },
      },
    },
  };
  // Single-side exclusion in fused gate_up_proj -> conflict
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", ctQuant).status, "conflict");

  // Both ignored -> ignored
  const bothIgnored = { ...ctQuant, ignore: ["model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.experts.0.up_proj"] };
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", bothIgnored).status, "ignored");

  // Both unmatched -> unmatched
  const unmatched = { quant_method: "compressed-tensors", config_groups: { g1: { targets: ["re:^never_matches$"], weights: { num_bits: 4 } } } };
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", unmatched).status, "unmatched");

  // Conflicting weight specs on gate vs up -> conflict
  const specConflict = {
    quant_method: "compressed-tensors",
    config_groups: {
      g1: { targets: ["re:.*gate_proj$"], weights: { num_bits: 4, group_size: 128 } },
      g2: { targets: ["re:.*up_proj$"], weights: { num_bits: 8, group_size: 64 } },
    },
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", specConflict).status, "conflict");

  // logicalElementsFromHeader edge paths: mixed-precision returns null, unsupported quant returns null, I8/U8/GPTQ
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 100 } }, { quant_method: "unsupported_algo" }), null);
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 100 } }, {
    quant_method: "compressed-tensors",
    format: "mixed-precision",
    config_groups: {},
  }), null);
  assert.ok(logicalElementsFromHeader({ parameterCount: { I8: 16, U8: 8, F8_E8M0: 4, BF16: 10 } }, {
    quant_method: "fp8",
  }) > 0);
  assert.ok(logicalElementsFromHeader({ parameterCount: { I32: 32, F16: 4 } }, {
    quant_method: "gptq",
    bits: 4,
  }) > 0);

  // logicalParameterSummaryFromTensors: _scale/_shape/_zero_point paired with _packed, mixed NVFP4, I8 packed FP4
  const ctTensors = [
    { name: "layer.0.w_packed", dtype: "I32", shape: [4, 4] },
    { name: "layer.0.w_scale", dtype: "F16", shape: [4] },
    { name: "layer.0.w_shape", dtype: "I32", shape: [2] },
    { name: "layer.0.w_zero_point", dtype: "I32", shape: [4] },
    { name: "layer.0.norm.weight", dtype: "BF16", shape: [16] },
  ];
  const ctSummary = logicalParameterSummaryFromTensors(ctTensors, ctQuant);
  assert.ok(ctSummary && ctSummary.total === 16 * 8 + 16);

  const nvfp4Tensors = [
    { name: "layer.0.experts.weight_packed", dtype: "U8", shape: [4, 4] },
    { name: "layer.0.experts.weight_scale", dtype: "U8", shape: [4] },
    { name: "layer.0.experts.weight_global_scale", dtype: "F32", shape: [1] },
    { name: "layer.0.experts.input_global_scale", dtype: "F32", shape: [1] },
  ];
  const nvSummary = logicalParameterSummaryFromTensors(nvfp4Tensors, { quant_method: "mxfp8", moe_quant_algo: "NVFP4" });
  assert.equal(nvSummary.total, 32);

  const fp8I8Summary = logicalParameterSummaryFromTensors([
    { name: "layer.0.experts.weight", dtype: "I8", shape: [4, 4] },
    { name: "layer.0.experts.weight_scale_inv", dtype: "F32", shape: [1] },
  ], { quant_method: "fp8" });
  assert.equal(fp8I8Summary.total, 32);

  // Header with scale-only F8_E8M0 and no quant config
  const noQuantScale = logicalParameterTotalFromHeader({ parameterCount: { BF16: 100, F8_E8M0: 10 }, parameterTotal: 110 }, null);
  assert.equal(noQuantScale, 100);
});
