import assert from "node:assert/strict";
import test from "node:test";

import { FORMULAS } from "../index.js";
import { countsForNode, isVisionPath, layerIndexOf, tokensFor } from "../extractor.js";
import { moduleParamsFor, OPERATOR_TO_MODULE } from "../moduleProbeParams.js";

const RICH_CONFIG = {
  hiddenSize: 1024,
  intermediateSize: 2048,
  moeIntermediateSize: 512,
  attentionHeads: 16,
  kvHeads: 4,
  headDim: 64,
  valueHeadDim: 64,
  layers: 8,
  experts: 8,
  expertsPerToken: 2,
  sharedExperts: 1,
  kvLoraRank: 256,
  qLoraRank: 512,
  qkRopeHeadDim: 32,
  qkNopeHeadDim: 64,
  dsaIndexHeads: 8,
  dsaIndexHeadDim: 32,
  dsaIndexTopk: 128,
  dsaIndexKpool: 4,
  dsaIndexCompressRatio: 4,
  qsaIndexerHeads: 8,
  qsaIndexerKVHeads: 1,
  qsaIndexerHeadDim: 32,
  qsaIndexerBudget: 128,
  qsaIndexerCompressRatio: 4,
  rotaryDim: 32,
  partialRotaryFactor: 0.5,
  sparseIndexHeads: 4,
  sparseIndexDim: 32,
  sparseTopkBlocks: 8,
  sparseBlockSize: 32,
  slidingWindow: 256,
  compressRatios: [0, 4, 2, 128],
  linearKeyHeads: 8,
  linearValueHeads: 16,
  linearKeyDim: 64,
  linearValueDim: 64,
  linearConvKernelSize: 4,
  hasVision: true,
  visionAttentionHeads: 8,
  visionHeadDim: 64,
  visionHiddenSize: 512,
  visionIntermediateSize: 1024,
  visionTokens: 64,
  visionPatchTokens: 256,
  visionMergeSize: 2,
  multiHyperConnection: true,
  mhcNumResidualStreams: 4,
  mhcSinkhornIterations: 10,
  hyperConnectionCount: 4,
  hyperConnectionLowrank: 32,
  pleEmbedDim: 64,
  pleConvKernelSize: 3,
  attnResBlockSize: 2,
  numHashLayers: 2,
  hiddenAct: "situ",
  situLinearBeta: 0.5,
  normTopkProb: false,
};

test("countsForNode covers diagnostic, vision decode, activation_min_sequence, attention container, embedding, and unlabelled linear", () => {
  assert.equal(isVisionPath("visual.blocks.0"), true);
  assert.equal(isVisionPath("layers.0"), false);
  assert.equal(layerIndexOf("layers.5.attn"), 5);
  assert.equal(layerIndexOf("embed_tokens"), null);
  assert.equal(tokensFor(), 1);
  assert.equal(tokensFor({ batch: 2, sequence: 10, phase: "decode" }), 2);
  assert.equal(tokensFor({ batch: 2, sequence: 10, vision: true, visionTokens: 16 }), 32);

  // Diagnostic returns zero
  assert.equal(countsForNode({ type: "checkpoint-gaps" }).matrix, 0);
  assert.equal(countsForNode({ attributes: { execution_role: "diagnostic" } }).matrix, 0);

  // Vision in decode phase returns zero
  assert.equal(countsForNode({ attributes: { modality: "vision", operator_id: "linear" } }, { options: { phase: "decode" } }).matrix, 0);

  // activation_min_sequence gating with and without prefix
  const gatedNode = {
    type: "operator",
    attributes: { operator_id: "linear", activation_min_sequence: 100 },
    input_shape: [-1, -1, 16],
    output_shape: [-1, -1, 16],
  };
  assert.equal(countsForNode(gatedNode, { options: { sequence: 50, phase: "prefill" } }).matrix, 0);
  assert.ok(countsForNode(gatedNode, { options: { sequence: 120, phase: "prefill" } }).matrix > 0);
  assert.equal(countsForNode(gatedNode, { options: { prefix: 50, sequence: 10, phase: "decode" } }).matrix, 0);
  assert.ok(countsForNode(gatedNode, { options: { prefix: 150, sequence: 10, phase: "decode" } }).matrix > 0);

  // type=attention returns null
  assert.equal(countsForNode({ type: "attention" }), null);

  // type=embedding gather
  const embedRes = countsForNode({ type: "embedding", output_shape: [-1, -1, 64] }, { options: { sequence: 4 } });
  assert.ok(embedRes.bytes.weights + embedRes.bytes.actIn + embedRes.bytes.actOut > 0);
  assert.equal(countsForNode({ type: "embedding" }, { config: {}, options: { sequence: 4 } }).bytes.weights, 0);

  // Unlabelled linear vs unknown operator_id vs empty operator_id
  assert.equal(countsForNode({ id: "layers.0.unknown", attributes: { operator_id: "no_such_op" } }), null);
  assert.equal(countsForNode({ id: "layers.0.noop", attributes: {} }).matrix, 0);
  assert.ok(countsForNode({ id: "layers.0.w", weight_shapes: { weight: [8, 4] } }, { options: { sequence: 2 } }).matrix > 0);

  // Linear qweight without logical shape -> null; embed_tokens -> gather; missing shapes -> null
  assert.equal(countsForNode({ id: "layers.0.q", attributes: { operator_id: "linear" }, weight_shapes: { qweight: [4, 4] } }), null);
  assert.equal(countsForNode({ id: "embed_tokens", attributes: { operator_id: "linear" }, output_shape: [-1, -1, 32] }).matrix, 0);
  assert.equal(countsForNode({ id: "layers.0.bare", attributes: { operator_id: "linear" } }), null);
});

test("all 62 FORMULAS fromNode extractors handle both rich multi-phase/vision/prefix contexts and empty minimal configs", () => {
  const formulaIds = Object.keys(FORMULAS);
  const scenarios = [
    {
      label: "rich-prefill",
      config: RICH_CONFIG,
      options: { batch: 2, sequence: 64, phase: "prefill", prefix: 32, stateBytesPerSequence: 4096 },
      nodeBase: {
        id: "layers.1.experts.0.op",
        input_shape: [-1, -1, 16, 64],
        output_shape: [-1, -1, 16, 64],
        attributes: {
          attention_kind: "mla",
          sliding_window: 128,
          attention_mask_kind: "bidirectional",
          gate_granularity: "head_wise",
          compression_output_ratio: 4,
          affine_bias: true,
          bias: true,
          model_kind: "kimi_k3",
          vision_token_source: "patch_tokens",
          position_weight_elements: 1024,
          split_sizes: [64, 64],
          linear_application_groups: 2,
        },
      },
      vision: false,
      phase: "prefill",
    },
    {
      label: "rich-decode-vision",
      config: RICH_CONFIG,
      options: { batch: 1, sequence: 64, phase: "decode", prefixTokens: 16 },
      nodeBase: {
        id: "visual.layers.0.op",
        input_shape: [-1, -1, 512],
        output_shape: [-1, -1, 512],
        attributes: {
          modality: "vision",
          attention_kind: "dsv4_sparse_mla",
          num_attention_heads: 8,
          head_dim: 64,
          value_head_dim: 64,
          kv_lora_rank: 256,
          qk_rope_head_dim: 32,
          selected_tokens: 64,
          block_size: 4,
          partial_rotary_factor: 0.5,
          candidates: 4,
          model_kind: "qwen3_5",
        },
      },
      vision: true,
      phase: "decode",
    },
    {
      label: "empty-minimal",
      config: {},
      options: {},
      nodeBase: { id: "plain", attributes: {} },
      vision: false,
      phase: "prefill",
    },
  ];

  for (const id of formulaIds) {
    const entry = FORMULAS[id];
    for (const sc of scenarios) {
      const node = {
        ...sc.nodeBase,
        attributes: { ...sc.nodeBase.attributes, operator_id: id },
      };
      const ctx = entry.fromNode({
        node,
        config: sc.config,
        options: sc.options,
        path: node.id,
        bytesPerElement: 2,
        operatorId: id,
        kind: String(node.attributes.attention_kind || ""),
        vision: sc.vision,
        phase: sc.phase,
        tokens: sc.phase === "decode" ? 1 : 64,
      });
      if (ctx != null) {
        const res = entry.counts(ctx);
        assert.ok(res === null || typeof res === "object", `${id} (${sc.label}) returned valid counts`);
      }
    }
  }
});

test("moduleProbeParams covers all registered modules on rich config, minimal empty config, and unknown module", () => {
  const allModules = [
    ...new Set([
      ...Object.values(OPERATOR_TO_MODULE),
      "gate",
      "dsv4_hash_route",
      "vision_position",
      "vision_activation",
      "vision_merge",
      "mhc_pre",
      "mhc_fused_post_pre",
      "mhc_post",
      "mhc_contract",
      "ple",
      "hyper_connection",
      "attention_residual",
      "sdpa_attention",
      "unknown_module_id",
    ]),
  ];
  const phases = [
    { name: "prefill", tokens: 64, sequence: 64 },
    { name: "decode", tokens: 1, sequence: 64 },
  ];
  for (const modId of allModules) {
    for (const ph of phases) {
      moduleParamsFor(modId, RICH_CONFIG, ph);
      moduleParamsFor(modId, { ...RICH_CONFIG, dsaIndexKpool: 1 }, ph);
      moduleParamsFor(modId, {}, ph);
    }
  }
  assert.equal(moduleParamsFor("unknown_module_id", RICH_CONFIG, phases[0]), null);
  assert.equal(moduleParamsFor("situ_glu", { hiddenAct: "silu" }, phases[0]), null);
});
