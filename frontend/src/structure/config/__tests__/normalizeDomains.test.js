import assert from "node:assert/strict";
import test from "node:test";

import { derivedHeadDim, firstNumber, HIDDEN_KEYS, LAYER_KEYS } from "../primitives.js";
import { normalizeAttentionFields } from "../normalizeAttention.js";
import { normalizeMoeAndSpecialFields } from "../normalizeMoe.js";
import { normalizeVisionFields } from "../normalizeVision.js";
import { normalizeConfig } from "../normalize.js";
import { canAnalyzeForward, resolveStructureCapabilities } from "../../capabilities.js";

test("config primitives parse finite numbers, numeric strings, reject NaN/Infinity/empty, and derive headDim", () => {
  assert.equal(firstNumber({ a: "42", b: 10 }, ["a", "b"]), 42);
  assert.equal(firstNumber({ a: "   ", b: NaN, c: Infinity, d: "7.5" }, ["a", "b", "c", "d"]), 7.5);
  assert.equal(firstNumber({ a: "abc", b: null }, ["a", "b"]), undefined);
  assert.equal(derivedHeadDim(4096, 32), 128);
  assert.equal(derivedHeadDim(0, 32), undefined);
  assert.equal(derivedHeadDim(4096, 0), undefined);
});

test("normalizeAttentionFields resolves alias precedence, missing head_dim, interleaved schedules, and sparse/linear params", () => {
  const config = {
    text_config: {
      kv_lora_rank: 512,
      q_lora_rank: 1536,
      qk_nope_head_dim: 128,
      qk_rope_head_dim: 64,
      v_head_dim: 128,
      index_n_heads: 32,
      index_head_dim: 128,
      index_topk: 2048,
      linear_num_key_heads: 8,
      linear_num_value_heads: 16,
      linear_key_head_dim: 64,
      linear_value_head_dim: 128,
      linear_conv_kernel_dim: 4,
      sliding_window: 4096,
      partial_rotary_factor: 0.5,
      rotary_dim: 96,
      layer_types: ["linear_attention", "full_attention"],
    },
    // Top-level alias should not override text_config when text_config specifies the field
    kv_lora_rank: 256,
    sparse_attention_config: {
      sparse_num_index_heads: 4,
      sparse_index_dim: 64,
      sparse_topk_blocks: 16,
      sparse_block_size: 64,
      sparse_init_block: 1,
      sparse_local_block: 2,
      sparse_score_type: "max",
    },
  };
  const pick = (keys, middle) =>
    firstNumber(config.text_config, keys)
      ?? (middle ? firstNumber(middle.source, middle.keys) : undefined)
      ?? firstNumber(config, keys);
  const pickSparse = (keys) => firstNumber(config.sparse_attention_config, keys);
  const result = normalizeAttentionFields(config, config.text_config, {
    pick,
    pickSparse,
    firstNumber,
    headDim: 192,
  });

  assert.equal(result.kvLoraRank, 512);
  assert.equal(result.qLoraRank, 1536);
  assert.equal(result.dsaIndexHeads, 32);
  assert.equal(result.dsaIndexTopk, 2048);
  assert.equal(result.linearKeyHeads, 8);
  assert.equal(result.linearValueHeads, 16);
  assert.equal(result.sparseTopkBlocks, 16);
  assert.equal(result.slidingWindow, 4096);
  assert.equal(result.partialRotaryFactor, 0.5);
  assert.equal(result.rotaryDim, 96);
});

test("normalizeMoeAndSpecialFields resolves routed/shared experts, dense/MoE cadence, MTP, and loop/mHC fields", () => {
  const config = {
    n_routed_experts: 64,
    num_experts_per_tok: 6,
    n_shared_experts: 2,
    moe_intermediate_size: 1408,
    first_k_dense_replace: 3,
    num_nextn_predict_layers: 1,
    mhc_num_residual_streams: 4,
    mhc_sinkhorn_iterations: 20,
    num_loops: 2,
  };
  const pick = (keys) => firstNumber(config, keys);
  const result = normalizeMoeAndSpecialFields(config, config, { pick, firstNumber, hasVision: false });
  assert.equal(result.experts, 64);
  assert.equal(result.expertsPerToken, 6);
  assert.equal(result.sharedExperts, 2);
  assert.equal(result.moeIntermediateSize, 1408);
  assert.equal(result.mtpModules, 1);
  assert.equal(result.mhcNumResidualStreams, 4);
  assert.equal(result.mhcSinkhornIterations, 20);
});

test("normalizeVisionFields handles nested config, flat config, language_model_only toggle, and token derivation", () => {
  const nested = normalizeVisionFields({
    vision_config: {
      depth: 24,
      hidden_size: 1152,
      out_hidden_size: 3584,
      num_heads: 16,
      image_size: 448,
      patch_size: 14,
      spatial_merge_size: 2,
    },
  }, { hiddenSize: 3584, layerKeys: LAYER_KEYS, hiddenKeys: HIDDEN_KEYS });
  assert.equal(nested.hasVision, true);
  assert.equal(nested.visionLayers, 24);
  assert.equal(nested.visionHeadDim, 72);
  assert.equal(nested.visionPatchTokens, 1024);
  assert.equal(nested.visionTokens, 256);

  const flat = normalizeVisionFields({
    vision_n_layers: 12,
    vision_dim: 768,
    vision_n_heads: 12,
    vision_patch_size: 16,
    vision_downsample_ratio: 2,
    vision_max_n_token: 512,
  }, { hiddenSize: 2048, layerKeys: LAYER_KEYS, hiddenKeys: HIDDEN_KEYS });
  assert.equal(flat.hasVision, true);
  assert.equal(flat.hasVisionProjector, true);
  assert.equal(flat.visionLayers, 12);
  assert.equal(flat.visionTokens, 512);

  const textOnly = normalizeVisionFields({
    language_model_only: true,
    vision_config: { depth: 24, hidden_size: 1152 },
  }, { hiddenSize: 2048, layerKeys: LAYER_KEYS, hiddenKeys: HIDDEN_KEYS });
  assert.equal(textOnly.hasVision, false);
  assert.equal(textOnly.visionFusionInputSize, undefined);

  const fullNorm = normalizeConfig({ hidden_size: "1024", num_attention_heads: "8", num_hidden_layers: "4" });
  assert.equal(fullNorm.headDim, 128);
});

test("resolveStructureCapabilities handles empty graph, precomputed capabilities, and unsupported diagnostics fallback", () => {
  assert.deepEqual(resolveStructureCapabilities(null), {
    forward: false,
    structure: false,
    physicalStorage: false,
    reason: "empty-graph",
  });
  assert.equal(canAnalyzeForward(null), false);

  const precomputed = { capabilities: { forward: true, structure: true, physicalStorage: false, reason: null } };
  assert.equal(resolveStructureCapabilities(precomputed), precomputed.capabilities);

  const diagUnsupported = {
    graph: { root_id: "root", nodes: [{ id: "root", parent_id: null, type: "model", attributes: {} }] },
    source: { diagnostics: { unsupported: [{ code: "unsupported-architecture" }] } },
    summary: { parameters_storage_bytes: 128 },
  };
  assert.deepEqual(resolveStructureCapabilities(diagUnsupported), {
    forward: false,
    structure: false,
    physicalStorage: true,
    reason: "unsupported-architecture",
  });
});
