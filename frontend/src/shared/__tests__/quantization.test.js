import assert from "node:assert/strict";
import test from "node:test";
import {
  collectCompressedTensorGroups,
  isExcludedByQuant,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  quantizationConfigOf,
  resolveCompressedTensorGroup,
} from "../quantization.js";

test("quantizationConfigOf resolves top-level, raw, and nested text_config quantization_config", () => {
  const q = { quant_method: "fp8" };
  assert.equal(quantizationConfigOf({ quantization_config: q }), q);
  assert.equal(quantizationConfigOf({ raw: { quantization_config: q } }), q);
  assert.equal(quantizationConfigOf({ text_config: { quantization_config: q } }), q);
  assert.equal(quantizationConfigOf({ raw: { text_config: { quantization_config: q } } }), q);
  assert.equal(quantizationConfigOf({}), null);
});

test("isExcludedByQuant compiles regexes cleanly, skips invalid regexes, and supports fused expansion toggle", () => {
  const quant = {
    ignore: ["re:[invalid", "lm_head", "re:.*\\.experts\\.0\\.up_proj$", ""],
  };
  assert.equal(isExcludedByQuant("lm_head", quant), true);
  assert.equal(isExcludedByQuant("model.layers.1.mlp.experts.0.up_proj", quant), true);
  assert.equal(isExcludedByQuant("model.layers.1.mlp.experts.0.gate_proj", quant), false);
  // Direct check without fused expansion does not expand gate_up_proj into .0.up_proj.
  assert.equal(isExcludedByQuant("model.layers.1.mlp.experts.gate_up_proj", quant, { expandFused: false }), false);
  assert.equal(isExcludedByQuant("model.layers.1.mlp.experts.gate_up_proj", quant, { expandFused: true }), true);
  assert.equal(isExcludedByQuant("", quant), false);
  assert.equal(isExcludedByQuant("lm_head", null), false);
});

test("collectCompressedTensorGroups flattens nested groups and ignores invalid non-object values", () => {
  assert.deepEqual(collectCompressedTensorGroups(null), []);
  const quant = {
    quant_method: "compressed-tensors",
    format: "mixed-precision",
    config_groups: {
      top_fp8: {
        format: "float-quantized",
        targets: ["re:.*o_proj$"],
        weights: { num_bits: 8, type: "float", strategy: "block", block_structure: [128, 128] },
        nested_int4: {
          format: "pack-quantized",
          targets: ["re:.*experts\\.\\d+\\.(?:gate_proj|up_proj|down_proj)$"],
          weights: { num_bits: 4, type: "int", strategy: "group", group_size: 128, symmetric: true },
        },
        ignored_array: [1, 2, 3],
      },
    },
  };
  const groups = collectCompressedTensorGroups(quant);
  assert.equal(groups.length, 2);
  assert.deepEqual(groups.map((g) => g.key), ["top_fp8", "nested_int4"]);
});

test("resolveCompressedTensorGroup handles specific vs generic precedence, conflicts, and fused gate_up_proj", () => {
  const int4 = { num_bits: 4, type: "int", strategy: "group", group_size: 128, symmetric: true };
  const fp8 = { num_bits: 8, type: "float", strategy: "block", block_structure: [128, 128] };
  const quant = {
    quant_method: "compressed-tensors",
    config_groups: {
      fallback: { targets: ["Linear"], weights: fp8 },
      experts: { targets: ["re:.*\\.experts\\.\\d+\\.(?:gate_proj|up_proj|down_proj)$"], weights: int4 },
    },
    ignore: ["re:.*\\.layers\\.0\\.self_attn\\.o_proj$"],
  };

  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.0.gate_proj", quant).group.key, "experts");
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.gate_up_proj", quant).group.key, "experts");
  assert.equal(resolveCompressedTensorGroup("model.layers.1.self_attn.o_proj", quant).group.key, "fallback");
  assert.equal(resolveCompressedTensorGroup("model.layers.0.self_attn.o_proj", quant).status, "ignored");
  assert.equal(resolveCompressedTensorGroup(null, quant).status, "conflict");

  // Single-side ignored fused gate_up_proj must surface conflict, not ignored.
  const partialIgnore = {
    ...quant,
    ignore: [...quant.ignore, "re:.*\\.experts\\.0\\.up_proj$"],
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.0.gate_proj", partialIgnore).status, "matched");
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.0.up_proj", partialIgnore).status, "ignored");
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.gate_up_proj", partialIgnore).status, "conflict");

  // Both sides ignored -> ignored.
  const bothIgnored = {
    ...quant,
    ignore: ["re:.*\\.experts\\.0\\.(?:gate_proj|up_proj)$"],
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.gate_up_proj", bothIgnored).status, "ignored");

  // Differing specs on gate_proj vs up_proj -> conflict.
  const splitSpec = {
    quant_method: "compressed-tensors",
    config_groups: {
      gate: { targets: ["re:.*\\.experts\\.\\d+\\.gate_proj$"], weights: int4 },
      up: { targets: ["re:.*\\.experts\\.\\d+\\.up_proj$"], weights: fp8 },
    },
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.gate_up_proj", splitSpec).status, "conflict");

  // Unmatched fused gate_up_proj when no generic target exists.
  const narrow = {
    quant_method: "compressed-tensors",
    config_groups: { only_o: { targets: ["re:.*\\.o_proj$"], weights: fp8 } },
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.experts.gate_up_proj", narrow).status, "unmatched");
  assert.equal(resolveCompressedTensorGroup("model.layers.1.mlp.down_proj", narrow).status, "unmatched");

  // Empty config_groups with ignore list.
  assert.equal(resolveCompressedTensorGroup("lm_head", { quant_method: "compressed-tensors", ignore: ["lm_head"] }).status, "ignored");
  assert.equal(resolveCompressedTensorGroup("layers.0.q_proj", { quant_method: "compressed-tensors" }).status, "unmatched");
});

test("logicalElementsFromHeader and logicalParameterSummaryFromTensors handle packed, mixed, learnable scales, and NVFP4", () => {
  const mixedQuant = {
    quant_method: "compressed-tensors",
    format: "mixed-precision",
    config_groups: {
      fp8: { targets: ["re:.*o_proj$"], weights: { num_bits: 8, type: "float", strategy: "block", block_structure: [128, 128] } },
      int4: { format: "pack-quantized", targets: ["re:.*experts\\.\\d+\\.(?:gate_proj|up_proj|down_proj)$"], weights: { num_bits: 4, type: "int", strategy: "group", group_size: 128, symmetric: true } },
    },
  };
  // Mixed-precision without per-tensor metadata refuses dtype-bucket guessing.
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 100, BF16: 50 } }, mixedQuant), null);
  assert.equal(logicalParameterTotalFromHeader({ parameterCount: { I32: 100, BF16: 50 }, parameterTotal: 150 }, mixedQuant), null);

  // Per-tensor decoding unpacks custom *_packed, drops paired *_scale/*_shape/*_zero_point, keeps learnable hc_scale/slot_scale.
  const tensors = [
    { name: "model.layers.1.mlp.experts.gate_up_proj_packed", shape: [16], dtype: "I32" },
    { name: "model.layers.1.mlp.experts.gate_up_proj_scale", shape: [4], dtype: "BF16" },
    { name: "model.layers.1.mlp.experts.gate_up_proj_shape", shape: [2], dtype: "I32" },
    { name: "model.layers.1.mlp.experts.gate_up_proj_zero_point", shape: [4], dtype: "I32" },
    { name: "model.layers.1.hc_scale", shape: [3], dtype: "F32" },
    { name: "model.layers.1.self_attn.o_proj.weight", shape: [8, 8], dtype: "F8_E4M3" },
    { name: "model.layers.1.self_attn.o_proj.weight_scale_inv", shape: [1, 1], dtype: "F32" },
  ];
  const summary = logicalParameterSummaryFromTensors(tensors, mixedQuant);
  assert.equal(summary.total, 16 * 8 + 3 + 64);
  assert.equal(summary.logicalParameterCount.PACKED, 128);
  assert.equal(summary.logicalParameterCount.F32, 3);
  assert.equal(summary.logicalParameterCount.F8_E4M3, 64);
  // Precomputed roleSummary pass-through avoids rescanning tensors.
  assert.equal(logicalParameterTotalFromHeader({ tensors }, mixedQuant, { roleSummary: summary }), summary.total);

  // Unsupported quant method returns null.
  assert.equal(logicalParameterSummaryFromTensors(tensors, { quant_method: "awq" }), null);
  assert.equal(logicalParameterTotalFromHeader({ parameterTotal: 100 }, { quant_method: "awq" }), null);

  // NVFP4 mixed mxfp8 decoding.
  const nvfp4 = { quant_method: "mxfp8", moe_quant_algo: "NVFP4" };
  const nvSum = logicalParameterSummaryFromTensors([
    { name: "layers.0.mlp.experts.0.w1.weight_packed", shape: [10], dtype: "U8" },
    { name: "layers.0.mlp.experts.0.w1.weight_scale", shape: [2], dtype: "U8" },
    { name: "layers.0.mlp.experts.0.w1.weight_global_scale", shape: [1], dtype: "F32" },
    { name: "layers.0.norm.weight", shape: [4], dtype: "BF16" },
  ], nvfp4);
  assert.equal(nvSum.total, 24);
  assert.equal(nvSum.logicalParameterCount.PACKED_FP4, 20);

  // Unquantized with F8_E8M0 scale-only tensor excludes scale dtype.
  const unquantSummary = logicalParameterSummaryFromTensors([
    { name: "w", shape: [10], dtype: "BF16" },
    { name: "s", shape: [2], dtype: "F8_E8M0" },
  ], null);
  assert.equal(unquantSummary.total, 10);
  assert.equal(logicalParameterTotalFromHeader({ parameterCount: { BF16: 10, F8_E8M0: 2 }, parameterTotal: 12 }, null), 10);
});
