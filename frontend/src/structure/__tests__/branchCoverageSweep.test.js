import assert from "node:assert/strict";
import test from "node:test";

import { materializeDeclaredEdges } from "../graph/declaredEdges.js";
import { validateActionCounts, validateFormulaRegistry } from "../operators/formulas/contract.js";
import {
  galleryAttentionLabel,
  checkpointPathAliases,
  hfAttentionAttr,
  hfFfnAttr,
  hfNamedClass,
  recipeAttentionOutputGate,
  recipeLinearAttentionMode,
  recipeNormMode,
  recipeSharedExpertsAreFused,
  recipeValue,
  recipeVisionFusion,
  recipeVisionInternalMerger,
} from "../archs/index.js";
import {
  attentionKindOf,
  attentionScheduleOf,
  csa2ModeForLayer,
  indexShareSourceLayerOf,
  indexerScheduleOf,
} from "../config/schedule.js";
import { mlaAttentionOperatorSpecs } from "../operators/ops/attention.js";
import { qsaAttentionOperatorSpecs } from "../operators/ops/sparseAttention.js";
import { attentionModule } from "../layers/attention.js";
import { v4Draft } from "../models/deepseek_v4.js";
import { bindTruthToGraph, skeletonTruthGraph, enrichGraphWithTruth } from "../truth/graphTruth.js";
import { validateNormalizedConfig } from "../config/validateConfig.js";
import { resolveLocalConfigContext, readLocalSafetensorsHeaders } from "../../model/safetensorsReader.js";
import { validateUnindexedShardHeaders } from "../../model/safetensorsIntegrity.js";

test("declaredEdges: all validation error branches and relation annotations", () => {
  assert.equal(materializeDeclaredEdges({ node: { attributes: {} } }), null);
  const childA = { path: "r.0", node: { id: "m.a" } };
  const childB = { path: "r.1", node: { id: "m.b" } };
  const dupChild1 = { path: "r.2", node: { id: "x.dup" } };
  const dupChild2 = { path: "r.3", node: { id: "y.dup" } };
  const emptyChild = { path: "r.4", node: { id: "" } };
  const makeItem = (edges, rels) => ({
    path: "r",
    node: { id: "m", attributes: { dataflow_edges: edges, ...(rels !== undefined ? { dataflow_edge_relations: rels } : {}) } },
    childItems: [childA, childB, dupChild1, dupChild2, emptyChild],
  });
  const canonical = new Map([
    ["m.ambig", [childA, childB]],
    ["global_ambig", [childA, childB]],
    ["global_one", [childB]],
  ]);

  assert.throws(() => materializeDeclaredEdges(makeItem("not-array")), /expected an array/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["a"]])), /expected \[from, to\]/);
  assert.throws(() => materializeDeclaredEdges(makeItem([[123, "b"]])), /endpoint must be a string/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["ambig", "b"]]), canonical), /ambiguous scoped/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["global_ambig", "b"]]), canonical), /ambiguous canonical/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["dup", "b"]]), canonical), /ambiguous endpoint/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["missing", "b"]]), canonical), /unresolved endpoint/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["a", "a"]]), canonical), /self edge/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["a", "b"]], "bad-rel"), canonical), /expected relation array/);
  assert.throws(() => materializeDeclaredEdges(makeItem([["a", "b"]], [{ from: "b", to: "a" }]), canonical), /relation without declared edge/);

  const ok = materializeDeclaredEdges(
    makeItem([["a", "global_one"]], [{ from: "a", to: "global_one", relation: "kv-projection", label: "kv", evidence: "declared" }]),
    canonical,
  );
  assert.equal(ok.length, 1);
  assert.equal(ok[0].relation, "kv-projection");
  assert.equal(ok[0].label, "kv");
});

test("contract.js: validateActionCounts error branches & validateFormulaRegistry", () => {
  assert.equal(validateActionCounts(null).ok, true);
  assert.equal(validateActionCounts("bad").ok, false);
  assert.equal(validateActionCounts({ matrix: -1, vector: NaN, sfu: "x" }).ok, false);
  assert.equal(validateActionCounts({ matrix: 1, vector: 0, sfu: null, bytes: { weights: -1, actIn: 0, actOut: 0, kvRead: -5, indexRead: Infinity } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 1, vector: 0, sfu: 0, bytes: { weights: 1, actIn: 1, actOut: 1, kvRead: 0, indexRead: null } }).ok, true);
  assert.equal(validateFormulaRegistry().ok, true);
});

test("archs/index.js: all recipe lookup helpers and fallback branches", () => {
  assert.equal(galleryAttentionLabel("KimiK31ForConditionalGeneration", "dsa_sparse_mla"), "Gated DSA");
  assert.equal(galleryAttentionLabel("BailingMoeV3VLForConditionalGeneration", "dsa_sparse_mla"), "CSA");
  assert.equal(galleryAttentionLabel("Qwen3_5ForConditionalGeneration", "qwen35_full"), "Gated Attention");
  assert.equal(galleryAttentionLabel("Unknown", "custom_kind"), "custom_kind");
  assert.equal(galleryAttentionLabel("Unknown", ""), "Attention");

  assert.ok(checkpointPathAliases({ architecture: "DeepseekV3ForCausalLM", layers: 61, mtpModules: 1 }).length > 0);
  assert.equal(hfNamedClass({}, "missingKey", "Stem"), "Stem");
  assert.equal(hfNamedClass({}, "missingKey", null, null), null);
  assert.equal(hfAttentionAttr({}, "missing"), "self_attn");
  assert.equal(hfFfnAttr({}, "missing"), "mlp");

  assert.equal(recipeLinearAttentionMode({ raw: { linearAttentionMode: "kda" } }), "kda");
  assert.equal(recipeLinearAttentionMode({ linearAttentionMode: "gdn" }), "gdn");
  assert.equal(recipeNormMode({ raw: { normMode: "rmsnorm" } }), "rmsnorm");
  assert.equal(recipeNormMode({ normMode: "gemma_rmsnorm" }), "gemma_rmsnorm");
  assert.equal(recipeNormMode({ text_config: { use_gemma_norm: true } }), "gemma_rmsnorm");
  assert.equal(recipeSharedExpertsAreFused({ raw: { sharedExpertsAreFused: true } }), true);
  assert.equal(recipeSharedExpertsAreFused({ sharedExpertsAreFused: false }), false);
  assert.equal(recipeVisionInternalMerger({ raw: { visionInternalMerger: true } }), true);
  assert.equal(recipeVisionInternalMerger({ visionInternalMerger: false }), false);
  assert.equal(recipeVisionInternalMerger({ raw: { vision_n_layers: 12 }, architecture: "Qwen3_5ForConditionalGeneration" }), true);
  assert.equal(recipeVisionFusion({}), "unknown");
  assert.equal(recipeAttentionOutputGate({ raw: { attentionOutputGate: true } }), true);
  assert.equal(recipeAttentionOutputGate({ attentionOutputGate: false }), false);
  assert.equal(recipeAttentionOutputGate({ text_config: { attn_output_gate: true } }), true);
  assert.equal(recipeValue({}, "nonexistent"), undefined);
});

test("schedule.js: indexer schedules, attention schedules, IndexShare error, and CSA2 layer modes", () => {
  assert.equal(attentionKindOf({ sparseTopkBlocks: 4 }), "sparse");
  assert.equal(attentionKindOf({ kvLoraRank: 512 }), "mla");
  assert.equal(attentionKindOf({}), "gqa");

  assert.deepEqual(attentionScheduleOf({ attentionSchedule: ["gqa"] }), ["gqa"]);
  assert.deepEqual(indexerScheduleOf({ indexerSchedule: ["compute"] }), ["compute"]);
  assert.equal(indexerScheduleOf({ index_topk: 128, index_kpool: 4 }), undefined);
  assert.equal(indexerScheduleOf({ index_topk: 128, compress_ratios: [0, 4] }), undefined);
  assert.deepEqual(indexerScheduleOf({ index_topk: 128, compress_ratios: [-1, 0] }), ["compute", null]);
  assert.deepEqual(indexerScheduleOf({ index_topk: 128, layer_group_size: [0, 1] }), ["compute", null]);
  assert.deepEqual(indexerScheduleOf({ index_topk: 128, layer_types: ["sliding_attention", "full_attention"] }), [null, "compute"]);
  assert.deepEqual(indexerScheduleOf({ num_hidden_layers: 3, index_topk: 128, index_topk_pattern: ["F", "S", "bad"] }), ["compute", "reuse", "compute"]);
  assert.deepEqual(indexerScheduleOf({ num_hidden_layers: 3, dsa_config: { index_topk: 128, dsa_layers: [1, 3], index_topk_freq: 2, index_skip_topk_offset: 1 } }), ["compute", null, "reuse"]);
  assert.deepEqual(indexerScheduleOf({ num_hidden_layers: 2, index_topk: 128, indexer_types: ["full", "shared"] }), ["compute", "reuse"]);

  assert.equal(indexShareSourceLayerOf({ indexer_types: ["full", "full"] }, 1), null);
  assert.equal(indexShareSourceLayerOf({ indexer_types: ["full", "shared"] }, 0), null);
  assert.throws(() => indexShareSourceLayerOf({ indexer_types: ["shared"] }, 0, ["reuse"]), /Invalid IndexShare schedule/);

  assert.equal(csa2ModeForLayer({}, 0), null);
  const csaCfg = { kvSourceLayerIds: [1], indexSourceLayerIds: [2], compressRatios: [0, 4, 4, 4] };
  assert.equal(csa2ModeForLayer(csaCfg, 0), "swa");
  assert.equal(csa2ModeForLayer(csaCfg, 1), "full");
  assert.equal(csa2ModeForLayer(csaCfg, 2), "reindex");
  assert.equal(csa2ModeForLayer(csaCfg, 3), "reuse");
});

test("ops/attention, ops/sparseAttention, layers/attention, deepseek_v4, and validateConfig fallbacks", () => {
  // Sparse/empty normalized fields exercise ?? / || fallback branches in MLA & sparseAttention
  const emptyMla = mlaAttentionOperatorSpecs("a", { hiddenSize: 64, attentionHeads: 2 });
  assert.ok(emptyMla.length > 0);
  const emptyQsa = qsaAttentionOperatorSpecs("a", { hiddenSize: 64, attentionHeads: 2 }, 0);
  assert.ok(emptyQsa.length > 0);
  const emptyDsa = attentionModule("a", { hiddenSize: 64, attentionHeads: 2 }, "dsa_sparse_mla", 0);
  assert.ok(emptyDsa.children.length > 0);
  const emptyDsv4 = attentionModule("a", { hiddenSize: 64, attentionHeads: 2, compressRatios: [4] }, "dsv4", 0);
  assert.ok(emptyDsv4.children.length > 0);

  // attentionModule with hybridMla overrides
  const hybAttn = attentionModule("a", {
    hiddenSize: 128, attentionHeads: 4, kvHeads: 2, headDim: 32,
    hybridMlaHeads: 4, hybridMlaKvHeads: 4, hybridMlaQLoraRank: 32, hybridMlaKvLoraRank: 32,
    hybridMlaQkNopeHeadDim: 16, hybridMlaQkRopeHeadDim: 16, hybridMlaVHeadDim: 32,
  }, "mla", 0);
  assert.ok(hybAttn.children.length > 0);

  // v4Draft with zero hiddenSize & empty dsparkTargetLayerIds
  assert.equal(v4Draft({ mtpModules: 0 }), null);
  const dsparkDraft = v4Draft({ dsparkTargetLayerIds: [1], layers: 2 });
  assert.ok(dsparkDraft);
  const mtpDraft = v4Draft({ mtpModules: 1, layers: 2 });
  assert.ok(mtpDraft);

  // validateNormalizedConfig edge branches (null/non-finite/non-object raw)
  const vNull = validateNormalizedConfig({ raw: null }, { architecture: "Qwen3ForCausalLM" });
  assert.equal(vNull.valid, false);
  const vNaN = validateNormalizedConfig({ hiddenSize: Infinity, layers: 1, raw: { hidden_size: Infinity } }, { architecture: "Qwen3ForCausalLM" });
  assert.equal(vNaN.valid, false);
});

test("graphTruth, safetensorsReader, and safetensorsIntegrity edge branches", async () => {
  // buildTruthGraph with sparse skeleton & bindTruthToGraph with ambiguous candidates + gap nodes
  const skel = {
    id: "model",
    name: "M",
    children: [
      { id: "model.a", name: "a", params: 100, weight_shapes: { w: [10, 10] }, tensor_names: ["model.a.w"] },
      { id: "model.unmatched_dir", name: "u", children: [{ id: "model.unmatched_dir.leaf", name: "leaf", params: 50 }] },
    ],
  };
  const tg = skeletonTruthGraph(skel);
  // Duplicate truth node on same path triggers ambiguous match
  tg.nodes.push({ ...tg.nodes[1], id: "root.dup", canonical_id: "model.a" });
  const tplGraph = {
    version: 2,
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "model", parent_id: null, type: "model" },
      { id: "root.0", canonical_id: "model.a", parent_id: "root", type: "linear" },
    ],
    edges: [],
  };
  const bound = bindTruthToGraph(tplGraph, tg);
  assert.equal(bound.diagnostics.graph_ambiguous_truth_matches.length, 1);

  const enriched = enrichGraphWithTruth(tplGraph, { skeleton: skel }, { hasBuilder: true, modelName: "Demo" });
  assert.ok(enriched.graph.nodes.length > 0);

  // resolveLocalConfigContext with empty/unnamed files & subdirectory baseDir
  const ctx = resolveLocalConfigContext([
    { name: "" },
    { name: "config.json", webkitRelativePath: "sub/dir/config.json" },
  ]);
  assert.equal(ctx.configDir, "sub/dir/");

  // readLocalSafetensorsHeaders with aborted signal
  const ac = new AbortController();
  ac.abort(new Error("stop"));
  await assert.rejects(() => readLocalSafetensorsHeaders([], { signal: ac.signal }));

  // validateUnindexedShardHeaders without offsets -> offsetsVerified=false, storageBytes=null
  const resNoOff = validateUnindexedShardHeaders([
    {
      shardPath: "model.safetensors",
      header: {
        __metadata__: { format: "pt" },
        "w.weight": { dtype: "WEIRD_DTYPE", shape: [2, 2] },
        "w.weight_scale_inv": { dtype: "F32", shape: [1] },
      },
    },
  ], { requireOffsets: false });
  assert.equal(resNoOff.storageBytes, null);

  // validateUnindexedShardHeaders with unknown dtype + valid offsets -> dtypeVerified=false
  const resWeird = validateUnindexedShardHeaders([
    {
      shardPath: "model.safetensors",
      header: {
        "w.weight": { dtype: "WEIRD_DTYPE", shape: [2, 2], data_offsets: [0, 12] },
      },
    },
  ], { requireOffsets: true });
  assert.equal(resWeird.diagnostic.dtypeVerified, false);
});
