import assert from "node:assert/strict";
import test from "node:test";

import { moduleParamsFor } from "../operators/formulas/moduleProbeParams.js";
import {
  minimaxDenseAttentionOperatorSpecs,
  minimaxM2AttentionOperatorSpecs,
  minimaxSparseAttentionOperatorSpecs,
} from "../operators/ops/minimaxAttention.js";
import { assembleDeepseekV41 } from "../models/deepseek_v41.js";
import {
  canAnalyzeForward,
  deriveStructureCapabilities,
  resolveStructureCapabilities,
} from "../capabilities.js";
import { engramModule, multiHyperConnectionModule } from "../layers/hybrid.js";

test("moduleProbeParams: all module ids with both populated and missing/zero config fields", () => {
  const ph = { name: "prefill", tokens: 128, sequence: 1024 };
  const emptyCfg = {};
  const fullCfg = {
    hiddenSize: 2048,
    attentionHeads: 16,
    kvHeads: 4,
    headDim: 128,
    valueHeadDim: 128,
    qkRopeHeadDim: 64,
    intermediateSize: 8192,
    hiddenAct: "situ",
    situLinearBeta: 0.5,
    experts: 64,
    expertsPerToken: 8,
    normTopkProb: false,
    qLoraRank: 512,
    kvLoraRank: 256,
    numHashLayers: 4,
    hasVision: true,
    visionTokens: 256,
    visionHiddenSize: 1024,
    visionIntermediateSize: 4096,
    visionMergeSize: 2,
    architecture: "Qwen3_5ForConditionalGeneration",
    multiHyperConnection: true,
    mhcNumResidualStreams: 4,
    mhcSinkhornIterations: 4,
    pleEmbedDim: 256,
    hyperConnectionCount: 4,
    hyperConnectionLowrank: 64,
    pleConvKernelSize: 3,
    attnResBlockSize: 8,
    layers: 32,
    dsaIndexTopk: 128,
    dsaIndexKpool: 4,
    dsaIndexHeads: 8,
    dsaIndexHeadDim: 64,
    qsaIndexerKVHeads: 2,
    qsaIndexerHeads: 8,
    qsaIndexerHeadDim: 64,
    rotaryDim: 64,
    qsaIndexerBudget: 256,
    qsaIndexerCompressRatio: 2,
    sparseBlockSize: 64,
    sparseIndexHeads: 4,
    sparseIndexDim: 128,
    sparseTopkBlocks: 16,
    linearKeyHeads: 16,
    linearValueHeads: 32,
    linearKeyDim: 128,
    linearValueDim: 128,
  };
  const ids = [
    "linear", "rmsnorm", "rope", "swiglu", "situ_glu", "gate", "softmax",
    "topk_router", "mla_query_compress", "mla_kv_compress", "dsv4_hash_route",
    "vision_position", "vision_activation", "mhc_pre", "mhc_fused_post_pre",
    "mhc_post", "mhc_contract", "ple", "hyper_connection", "attention_residual",
    "vision_merge", "sdpa_attention", "dsa_indexer", "dsa_kpool_indexer",
    "qsa_indexer", "minimax_block_indexer", "linear_attention_state", "unknown_id",
  ];
  for (const id of ids) {
    moduleParamsFor(id, emptyCfg, ph);
    moduleParamsFor(id, fullCfg, ph);
  }
  // Also test minimal truthy configs with missing optional subfields (exercises `|| 0` fallbacks)
  moduleParamsFor("topk_router", { experts: 8 }, ph);
  moduleParamsFor("dsv4_hash_route", { numHashLayers: 1 }, ph);
  moduleParamsFor("vision_position", { hasVision: true }, ph);
  moduleParamsFor("mhc_pre", { multiHyperConnection: true }, ph);
  moduleParamsFor("mhc_post", { multiHyperConnection: true }, ph);
  moduleParamsFor("ple", { pleEmbedDim: 64 }, ph);
  moduleParamsFor("hyper_connection", { hyperConnectionCount: 2 }, ph);
  moduleParamsFor("sdpa_attention", { attentionHeads: 8 }, ph);
  moduleParamsFor("dsa_indexer", { dsaIndexTopk: 32, kvLoraRank: 64 }, ph);
  moduleParamsFor("dsa_kpool_indexer", { dsaIndexKpool: 2 }, ph);
  moduleParamsFor("qsa_indexer", { qsaIndexerKVHeads: 2 }, ph);
  moduleParamsFor("minimax_block_indexer", { sparseBlockSize: 64 }, ph);
  moduleParamsFor("linear_attention_state", { linearKeyHeads: 8 }, ph);
  assert.equal(moduleParamsFor("unknown_id", fullCfg, ph), null);
});

test("minimaxAttention: dense, sparse (index_v enabled/disabled), and M2 fused/unfused + bias", () => {
  const base = {
    hiddenSize: 1024,
    attentionHeads: 8,
    kvHeads: 2,
    headDim: 128,
    sparseTopkBlocks: 8,
    sparseBlockSize: 64,
    sparseInitBlock: 1,
    sparseLocalBlock: 2,
    partialRotaryFactor: 0.5,
    rotaryDim: 64,
    sparseDisableIndexValue: [false, true],
  };
  const sparseWithV = minimaxSparseAttentionOperatorSpecs("l0.self_attn", base, 0);
  assert.ok(sparseWithV.some((s) => s.attributes?.index_value_path === "enabled"));
  const sparseNoV = minimaxSparseAttentionOperatorSpecs("l1.self_attn", { ...base, kvHeads: 0, headDim: 0, attentionHeads: 0 }, 1);
  assert.ok(sparseNoV.length > 0);
  const dense = minimaxDenseAttentionOperatorSpecs("l2.self_attn", base);
  assert.ok(dense.length > 0);

  const m2UnfusedBias = minimaxM2AttentionOperatorSpecs("l0.self_attn", { ...base, attentionBias: true }, { fused: false });
  assert.ok(m2UnfusedBias.some((s) => s.id === "l0.self_attn.q_proj"));
  const m2UnfusedNoBias = minimaxM2AttentionOperatorSpecs("l0.self_attn", { ...base, attentionBias: false, kvHeads: 0, headDim: 0, attentionHeads: 0 }, { fused: false });
  assert.ok(m2UnfusedNoBias.length > 0);
  const m2Fused = minimaxM2AttentionOperatorSpecs("l0.self_attn", { ...base, attentionBias: false }, { fused: true });
  assert.ok(m2Fused.some((s) => s.id === "l0.self_attn.qkv_proj"));
});

test("deepseek_v41, hybrid layers, and capabilities edge branches", () => {
  const baseNorm = {
    layers: 4,
    hiddenSize: 256,
    attentionHeads: 4,
    kvHeads: 4,
    headDim: 64,
    intermediateSize: 512,
    vocabSize: 1000,
    kvLoraRank: 64,
    qkNopeHeadDim: 32,
    qkRopeHeadDim: 32,
    vHeadDim: 64,
    modelType: "deepseek_v41",
    architecture: "DeepseekV41ForCausalLM",
  };
  // Without CED boundary: text-only & multimodal
  const plainText = assembleDeepseekV41({ architecture: "DeepseekV41ForCausalLM" }, baseNorm);
  assert.ok(plainText.children.length > 0);
  const plainVl = assembleDeepseekV41({ architecture: "DeepseekV41ForCausalLM" }, {
    ...baseNorm, hasVision: true, visionLayers: 2, visionHiddenSize: 128, visionHeads: 4, visionIntermediateSize: 256,
  });
  assert.ok(plainVl.children.length > 0);
  // With CED boundary + draft + hyperConnectionCount + attnResBlockSize + vision
  const cedNorm = {
    ...baseNorm,
    candidateSourceLayerId: 2,
    kvSourceLayerIds: [0, 0, 2, 2],
    mtpModules: 1,
    dsparkTargetLayerIds: [1, 2],
    hyperConnectionCount: 4,
    attnResBlockSize: 2,
    hasVision: true,
    visionLayers: 2,
    visionHiddenSize: 128,
    visionHeads: 4,
    visionIntermediateSize: 256,
  };
  const cedModel = assembleDeepseekV41({}, cedNorm);
  assert.ok(cedModel.children.some((c) => c.id.endsWith(".encoder")));
  assert.ok(cedModel.children.some((c) => c.id.endsWith(".decoder")));

  // engramModule & multiHyperConnectionModule fallbacks
  const engEmpty = engramModule("eng", { hiddenSize: 0 }, { layerIndex: 5 });
  assert.equal(engEmpty.type, "engram");
  const mhcDefault = multiHyperConnectionModule("mhc.x", { hiddenSize: 64, mhcNumResidualStreams: 2 }, "unknown_phase");
  assert.equal(mhcDefault.type, "multi-hyper-connection");
  const mhcContract = multiHyperConnectionModule("mhc.c", { hiddenSize: 64, mhcNumResidualStreams: 2 }, "contract");
  assert.equal(mhcContract.attributes.class, "HCContract");
  const mhcPost = multiHyperConnectionModule("mhc.p", { hiddenSize: 64, mhcNumResidualStreams: 2 }, "post");
  assert.equal(mhcPost.attributes.class, "MHCPostOp");

  // capabilities.js edge branches
  assert.equal(deriveStructureCapabilities({}).reason, "empty-graph");
  assert.equal(deriveStructureCapabilities({
    graph: { root_id: "r", nodes: [{ id: "r", attributes: { structure_scope: "checkpoint-skeleton" } }] },
  }).reason, "checkpoint-skeleton");
  assert.equal(deriveStructureCapabilities({
    graph: { root_id: "r", nodes: [{ id: "r" }] },
    hasBuilder: true,
  }).reason, "unsupported-architecture");
  assert.equal(deriveStructureCapabilities({
    graph: { root_id: "r", nodes: [{ id: "r" }, { id: "r.a", parent_id: "r" }] },
    diagnostics: { layer_conservation: { conserved: false } },
  }).reason, "layer-conservation-mismatch");
  assert.equal(deriveStructureCapabilities({
    graph: { root_id: "r", nodes: [{ id: "r" }, { id: "r.a", parent_id: "r" }] },
    diagnostics: { config_validation: { valid: false } },
  }).reason, "incomplete-config");

  assert.equal(canAnalyzeForward({ capabilities: { forward: true } }), true);
  assert.equal(resolveStructureCapabilities({
    source: { checkpoint_truth: "unavailable" },
    summary: { parameters_storage_bytes: 100 },
    graph: { root_id: "r", nodes: [{ id: "r" }, { id: "r.a", parent_id: "r" }] },
  }).physicalStorage, false);
  assert.equal(resolveStructureCapabilities({
    summary: { parameters_storage_total: 100 },
    graph: { root_id: "r", nodes: [{ id: "r" }, { id: "r.a", parent_id: "r" }] },
  }).physicalStorage, true);
  assert.equal(resolveStructureCapabilities({
    summary: { parameters_by_dtype: { BF16: 100 } },
    graph: { root_id: "r", nodes: [{ id: "r" }, { id: "r.a", parent_id: "r" }] },
  }).physicalStorage, true);
});
