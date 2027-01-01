import assert from "node:assert/strict";
import test from "node:test";

import {
  attentionKindOf,
  attentionScheduleOf,
  csa2ModeForLayer,
  indexerScheduleOf,
  indexShareSourceLayerOf,
  isIndexShareConfig,
  layerScheduleOf,
} from "../schedule.js";
import { projectorModule } from "../../layers/projector.js";
import {
  gatedResidualExpand,
  gatedResidualWrite,
  hyperConnectionModule,
  pleModule,
} from "../../layers/hybrid.js";

test("schedule.js covers explicit arrays, sparse attention padding, DSA patterns, conflicts, and CSA2 modes", () => {
  // layerScheduleOf: explicit layerSchedule, mlp_layer_types, moe_layer_freq, first_k_dense_replace, none
  assert.deepEqual(layerScheduleOf({ layerSchedule: ["dense", "moe"] }), ["dense", "moe"]);
  assert.deepEqual(layerScheduleOf({ mlp_layer_types: ["dense_mlp", "moe_mlp"] }), ["dense", "moe"]);
  assert.deepEqual(layerScheduleOf({ moe_layer_freq: [0, 1] }), ["dense", "moe"]);
  assert.deepEqual(layerScheduleOf({ num_hidden_layers: 3, first_k_dense_replace: 1 }), ["dense", "moe", "moe"]);
  assert.equal(layerScheduleOf({}), undefined);

  // attentionKindOf
  assert.equal(attentionKindOf({ sparseTopkBlocks: 4 }), "sparse");
  assert.equal(attentionKindOf({ kvLoraRank: 512 }), "mla");
  assert.equal(attentionKindOf({}), "gqa");

  // attentionScheduleOf: sparse padding, compress_ratios (<0 -> qsa, >=0 -> dsv4), layer_group_size, layer_types, linear_attn_config
  assert.deepEqual(attentionScheduleOf({ num_hidden_layers: 3, sparse_attention_config: { sparse_attention_freq: [1] } }), ["sparse", "gqa", "gqa"]);
  assert.deepEqual(attentionScheduleOf({ compress_ratios: [-1, 0, 4] }), ["qsa", "dsv4", "dsv4"]);
  assert.deepEqual(attentionScheduleOf({ layer_group_size: [1, 0], kv_lora_rank: 256, index_topk: 128 }), ["linear", "qsa"]);
  assert.deepEqual(attentionScheduleOf({ layer_group_size: [1, 0] }), ["linear", "mla"]);
  assert.deepEqual(attentionScheduleOf({ num_hidden_layers: 2, index_topk: 64, kv_lora_rank: 256 }), ["qsa", "qsa"]);
  assert.deepEqual(attentionScheduleOf({
    attn_output_gate: true,
    layer_types: ["linear_attention", "sliding_attention", "full_attention", "sparse_attention"],
  }), ["linear", "gqa", "qwen35_full", "mla"]);
  assert.deepEqual(attentionScheduleOf({
    kv_lora_rank: 128,
    indexer_n_heads: 4,
    layer_types: ["sliding_attention", "full_attention", "indexed_attention"],
  }), ["mla", "qsa", "qsa"]);
  assert.deepEqual(attentionScheduleOf({
    num_hidden_layers: 4,
    linear_attn_config: { kda_layers: [1], full_attn_layers: [3] },
    dsa_config: { dsa_layers: [2] },
  }), ["linear", "qsa", "mla", "gqa"]);

  // Conflicting kda_layers and dsa_layers throws
  assert.throws(() => attentionScheduleOf({
    num_hidden_layers: 2,
    linear_attn_config: { kda_layers: [1] },
    dsa_config: { dsa_layers: [1] },
  }), /Invalid hybrid attention schedule/);

  // indexerScheduleOf & indexShareSourceLayerOf
  assert.deepEqual(indexerScheduleOf({ indexerSchedule: ["compute", "reuse"] }), ["compute", "reuse"]);
  assert.equal(indexerScheduleOf({ index_topk: 64, index_kpool: 4 }), undefined);
  assert.equal(indexerScheduleOf({ index_topk: 64, compress_ratios: [0, 4] }), undefined);
  assert.deepEqual(indexerScheduleOf({ index_topk: 64, compress_ratios: [-1, 0] }), ["compute", null]);
  assert.deepEqual(indexerScheduleOf({ index_topk: 64, layer_group_size: [1, 0] }), [null, "compute"]);
  assert.deepEqual(indexerScheduleOf({ index_topk: 64, layer_types: ["sliding_attention", "full_attention"] }), [null, "compute"]);
  assert.deepEqual(indexerScheduleOf({ index_topk: 64, index_topk_pattern: ["F", "S"] }), ["compute", "reuse"]);
  assert.deepEqual(indexerScheduleOf({ num_hidden_layers: 3, dsa_config: { index_topk: 64, dsa_layers: [1, 3], index_topk_freq: 2, index_skip_topk_offset: 1 } }), ["compute", null, "reuse"]);

  assert.equal(isIndexShareConfig({ indexer_types: ["full", "shared"] }), true);
  assert.equal(indexShareSourceLayerOf({ index_topk: 64, indexer_types: ["full", "shared"] }, 1), 0);
  assert.equal(indexShareSourceLayerOf({ index_topk: 64, indexer_types: ["full", "shared"] }, 0), null);
  assert.throws(() => indexShareSourceLayerOf({ index_topk: 64, indexer_types: ["shared"] }, 0), /Invalid IndexShare schedule/);

  // csa2ModeForLayer
  assert.equal(csa2ModeForLayer({}, 0), null);
  const csaCfg = { kvSourceLayerIds: [1], indexSourceLayerIds: [2], compressRatios: [0, 2, 2, 2] };
  assert.equal(csa2ModeForLayer(csaCfg, 0), "swa");
  assert.equal(csa2ModeForLayer(csaCfg, 1), "full");
  assert.equal(csa2ModeForLayer(csaCfg, 2), "reindex");
  assert.equal(csa2ModeForLayer(csaCfg, 3), "reuse");
});

test("projectorModule and hybrid layer factories cover fallback widths and final/branch phases", () => {
  // Default / null normalized linear projector and patchmerger projector
  const bare = projectorModule(null);
  assert.equal(bare.type, "projector");
  const patchMerger = projectorModule({
    visionProjectorType: "patchmerger",
    visionHiddenSize: 128,
    visionMergeSize: 2,
    hiddenSize: 256,
  });
  assert.equal(patchMerger.type, "projector");
  assert.ok(patchMerger.children.length >= 2);

  // hyperConnectionModule branch vs final, gatedResidualWrite, gatedResidualExpand, pleModule
  const hcBranch = hyperConnectionModule("hc", { hiddenSize: 64, hyperConnectionCount: 2, hyperConnectionLowrank: 16 }, "branch");
  const hcFinal = hyperConnectionModule("hc_final", { hiddenSize: 64, hyperConnectionCount: 2, hyperConnectionLowrank: 16 }, "final");
  assert.ok(hcBranch.children.length > hcFinal.children.length);
  assert.equal(gatedResidualWrite("hc_w", { hiddenSize: 64, hyperConnectionCount: 2 }).operatorId, "hyper_connection");
  assert.equal(gatedResidualExpand("hc_e", { hiddenSize: 64, hyperConnectionCount: 2 }).operatorId, "identity");
  const ple = pleModule("layers.0.ple", { hiddenSize: 64, pleEmbedDim: 32, pleLayerIds: [1], pleNgramSize: 2, pleHeadsPerNgram: 2, pleConvKernelSize: 3 }, { layerIndex: 0 });
  assert.equal(ple.type, "ple");
  const pleFallback = pleModule("layers.5.ple", { hiddenSize: 64 }, { layerIndex: 5 });
  assert.equal(pleFallback.type, "ple");
});
