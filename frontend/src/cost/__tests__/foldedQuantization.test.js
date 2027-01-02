import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { analyzeModel } from "../analyzeModel.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { cacheAccountingFromGraph, buildCostAccounting } from "../memory.js";
import { kvBytesPerCard, stateBytesPerCard, projectPlan } from "../planProjection.js";
import { maxContextForStages, planFitsCard, stagePeakVramBytes } from "../capacityFit.js";
import { parseQuantizationSpec } from "../../shared/quantization.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

test("P0-1: GPTQ bits and num_bits aliases produce identical budgets; strings, conflicts, and unsupported methods never fall back to BF16", () => {
  const base = readConfig("Qwen/Qwen3.5-122B-A10B");
  const run = (qcfg) => {
    const cfg = structuredClone(base);
    cfg.quantization_config = { quant_method: "gptq", group_size: 128, ...qcfg };
    const structure = buildStructureFromConfig(cfg, { modelId: "Qwen/Qwen3.5-122B-A10B" });
    return {
      structure,
      analysis: analyzeModel({ structure, machine: A100, gpusPerNode: 1, plans: { prefill: { tp: 1 } } }),
    };
  };

  const bits8 = run({ bits: 8 });
  const numBits8 = run({ num_bits: 8 });
  assert.equal(bits8.structure.capabilities.forward, true);
  assert.equal(numBits8.structure.capabilities.forward, true);
  assert.equal(numBits8.analysis.cost.memory.weightBytes, bits8.analysis.cost.memory.weightBytes);
  assert.equal(numBits8.analysis.peakCardVram, bits8.analysis.peakCardVram);
  assert.equal(numBits8.analysis.deploymentFit.overall.deploymentFit, false);
  assert.equal(numBits8.analysis.deploymentFit.overall.deploymentFit, bits8.analysis.deploymentFit.overall.deploymentFit);

  for (const invalid of [{ bits: "4" }, { group_size: "128" }, { bits: 8, num_bits: 4 }, { bits: 0 }, { bits: -4 }]) {
    const res = run(invalid);
    assert.equal(res.structure.capabilities.forward, false, `must reject ${JSON.stringify(invalid)}`);
    assert.equal(res.analysis.peakCardVram, null);
    assert.equal(res.analysis.deploymentFit.overall.deploymentFit, null);
  }

  // Unsupported quant_method (e.g. awq) or un-estimable asymmetric compressed-tensors must return unknown weight, never BF16
  for (const unsupported of [
    { quant_method: "awq", bits: 4, group_size: 128 },
    {
      quant_method: "compressed-tensors",
      config_groups: { g0: { targets: ["Linear"], weights: { num_bits: 4, type: "int", strategy: "group", group_size: 128, symmetric: false } } },
    },
  ]) {
    const cfg = structuredClone(base);
    cfg.quantization_config = unsupported;
    const structure = buildStructureFromConfig(cfg);
    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.cost.weightSource, "unknown", `unsupported ${unsupported.quant_method} must not fall back to BF16`);
    assert.equal(analysis.cost.memory.weightBytes, null);
    assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
  }

  // Direct parseQuantizationSpec edge checks
  assert.equal(parseQuantizationSpec(null).present, false);
  assert.equal(parseQuantizationSpec({ quant_method: "gptq", bits: 8, num_bits: 8 }).bits, 8);
  assert.equal(parseQuantizationSpec({ quant_method: "fp8", weight_block_size: ["128", 128] }).valid, false);
});

test("P0-2: folded layers preserve exact per-physical-layer quantization deltas and PP stage ownership", () => {
  for (const [layers, h] of [[32, 4096], [180, 8192]]) {
    const base = {
      architectures: ["Qwen3ForCausalLM"],
      hidden_size: h,
      intermediate_size: 3 * h,
      num_hidden_layers: layers,
      num_attention_heads: h / 128,
      num_key_value_heads: h / 512,
      head_dim: 128,
      vocab_size: 32000,
      tie_word_embeddings: false,
    };
    const bf16 = h * 3 * h * 2;
    const int4 = h * 3 * h * 0.5 + h * (3 * h / 128) * (2 + 0.5);
    const delta = bf16 - int4;

    const evalExclude = (indices, pp = 1) => {
      const exclude = indices.map((i) => `model.layers.${i}.mlp.down_proj`);
      const s = buildStructureFromConfig({
        ...base,
        quantization_config: { quant_method: "gptq", bits: 4, group_size: 128, modules_to_not_convert: exclude },
      });
      return analyzeModel({ structure: s, machine: A100, gpusPerNode: pp, plans: { prefill: { tp: 1, pp } } });
    };

    const ref = evalExclude([]);
    for (const indices of [[0], [1], [layers - 1], [0, 5, 17, layers - 1], Array.from({ length: 16 }, (_, i) => i + 1), Array.from({ length: layers }, (_, i) => i)]) {
      const res = evalExclude(indices);
      assert.equal(res.cost.memory.weightBytes - ref.cost.memory.weightBytes, indices.length * delta);
      assert.equal(res.peakCardVram, ref.peakCardVram + indices.length * delta);
      assert.equal(res.deploymentFit.overall.deploymentFit, res.peakCardVram <= A100.memory_bytes);
    }

    // Under PP=4, moving a single excluded layer shifts the exact delta across pipeline stages
    const refPp4 = evalExclude([], 4);
    const exFirstPp4 = evalExclude([0], 4);
    const exLastPp4 = evalExclude([layers - 1], 4);
    assert.equal(exFirstPp4.projected.stages[0].weightBytes - refPp4.projected.stages[0].weightBytes, delta);
    assert.equal(exFirstPp4.projected.stages[3].weightBytes - refPp4.projected.stages[3].weightBytes, 0);
    assert.equal(exLastPp4.projected.stages[0].weightBytes - refPp4.projected.stages[0].weightBytes, 0);
    assert.equal(exLastPp4.projected.stages[3].weightBytes - refPp4.projected.stages[3].weightBytes, delta);
  }
});

test("P0-2: folded MoE layers support per-layer multi-group compressed-tensors and fused expert exclusions", () => {
  const cfg = {
    architectures: ["Qwen3MoeForCausalLM"],
    num_hidden_layers: 8,
    hidden_size: 1024,
    intermediate_size: 2048,
    moe_intermediate_size: 512,
    num_experts: 8,
    num_experts_per_tok: 2,
    num_attention_heads: 8,
    num_key_value_heads: 2,
    head_dim: 128,
    vocab_size: 4096,
    tie_word_embeddings: true,
    quantization_config: {
      quant_method: "compressed-tensors",
      format: "mixed-precision",
      config_groups: {
        fp8_early: {
          format: "float-quantized",
          targets: ["re:.*model\\.layers\\.[0-3]\\.mlp\\.experts\\.\\d+\\.down_proj$"],
          weights: { num_bits: 8, type: "float", strategy: "block", block_structure: [128, 128], symmetric: true },
        },
        int4_late: {
          format: "pack-quantized",
          targets: ["re:.*model\\.layers\\.[4-7]\\.mlp\\.experts\\.\\d+\\.down_proj$"],
          weights: { num_bits: 4, type: "int", strategy: "group", group_size: 128, symmetric: true },
        },
      },
    },
  };
  const s = buildStructureFromConfig(cfg);
  const a = analyzeModel({ structure: s, machine: A100, gpusPerNode: 2, plans: { prefill: { tp: 1, pp: 2 } } });
  assert.equal(a.forwardSupported, true);
  // Early layers (0..3) are FP8 (~1 B/param) while late layers (4..7) are INT4 (~0.5 B/param),
  // so Stage 0 must hold strictly more expert weights than Stage 1.
  assert.ok(a.projected.stages[0].weightBytes > a.projected.stages[1].weightBytes);
});

test("P0-3: negative attention/indexer/shared-expert dimensions block forward and downstream memory guards reject negative components", () => {
  const ds = readConfig("deepseek-ai/DeepSeek-V3.2");
  for (const field of [
    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim", "index_head_dim", "index_topk", "n_shared_experts",
  ]) {
    const mutated = { ...ds, [field]: -1024 };
    const s = buildStructureFromConfig(mutated);
    const a = analyzeModel({
      structure: s,
      machine: A100,
      gpusPerNode: 8,
      plans: { prefill: { tp: 8 } },
      loads: { prefill: { batch: 1, sequence: 131072 } },
    });
    assert.equal(s.capabilities.forward, false, `DeepSeek ${field}=-1024 must block forward`);
    assert.equal(a.deploymentFit.overall.deploymentFit, null);
    assert.equal(a.maxContext, null);
    assert.equal(a.peakCardVram, null);
  }

  // Kimi nested linear_attn_config.short_conv_kernel_size = -5 must be rejected
  const kimi = readConfig("moonshotai/Kimi-K3.1-Pro");
  kimi.text_config.linear_attn_config.short_conv_kernel_size = -5;
  const sKimi = buildStructureFromConfig(kimi);
  assert.equal(sKimi.capabilities.forward, false);

  // Monotonicity check on valid DeepSeek-V3.2: longer sequence never decreases peak VRAM
  const sValid = buildStructureFromConfig(ds);
  const shortA = analyzeModel({ structure: sValid, machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } }, loads: { prefill: { batch: 1, sequence: 2048 } } });
  const longA = analyzeModel({ structure: sValid, machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } }, loads: { prefill: { batch: 1, sequence: 131072 } } });
  assert.ok(longA.peakCardVram > shortA.peakCardVram);

  // Direct defense-in-depth on cost memory & capacityFit with synthetic negative values
  const badGraph = {
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null, type: "model", attributes: {} },
      { id: "root.attn", parent_id: "root", type: "operator", attributes: { cache_kv_elements: -512, buffer_elements: -16 } },
    ],
    edges: [],
  };
  const cacheAcc = cacheAccountingFromGraph(badGraph, { batch: 1, tokens: 1024 });
  assert.equal(cacheAcc.totalKvBytes, null);
  const fullAcc = buildCostAccounting({ weightBytes: 1e9, graph: badGraph, batch: 1, tokens: 1024 });
  assert.equal(fullAcc.total.vramBytes, null);

  assert.equal(kvBytesPerCard(-100, { attentionHeads: 8, kvHeads: 2 }, { tp: 1 }).bytes, null);
  assert.equal(stateBytesPerCard(-100, { attentionHeads: 8, kvHeads: 2 }, { tp: 1 }).bytes, null);

  const negativeStage = { weightBytes: 10e9, kvBytes: -2e9, stateBytes: 0, bufferBytes: 0, totalBytes: 8e9, worstTotalBytes: 8e9 };
  assert.equal(stagePeakVramBytes(negativeStage), null);
  assert.equal(planFitsCard({ ok: true, plan: { tp: 1, pp: 1, dp: 1, ep: 1 }, stages: [negativeStage] }, A100.memory_bytes), null);
  assert.equal(maxContextForStages([negativeStage], { capacityBytes: A100.memory_bytes, sequence: 2048 }), null);

  // Negative pool inside projectPlan propagates null instead of allowing fit=true
  const projNeg = projectPlan({
    graph: badGraph,
    accounting: fullAcc,
    config: { layers: 1, attentionHeads: 8, kvHeads: 2 },
    plan: { tp: 1, pp: 1 },
  });
  assert.equal(projNeg.stages[0].kvBytes, null);
  assert.equal(projNeg.stages[0].totalBytes, null);
});
