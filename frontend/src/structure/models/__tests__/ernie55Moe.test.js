import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromArtifacts, buildStructureFromConfig } from "../../buildStructure.js";
import { createModelArtifacts } from "../../../model/loadModelArtifacts.js";
import { normalizeConfig } from "../../config/normalize.js";
import { attentionScheduleOf, indexerScheduleOf, layerScheduleOf } from "../../layers/schedule.js";
import { aggregateCost } from "../../../cost/aggregate.js";
import { declaredElementsForHeader } from "../../../cost/memory.js";
import { projectPlan } from "../../../cost/parallel.js";
import { planCommunicationBytes } from "../../../cost/comm.js";
import { countsForNode } from "../../operators/formulas/extractor.js";
import { logicalParameterTotalFromHeader, quantizationConfigOf } from "../../../cost/quantBytes.js";
import { qsaAttentionOperatorSpecs } from "../../operators/ops/sparseAttention.js";
import { assembleErnie55Moe } from "../ernie5_5_moe.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../..");

function loadModel(modelId) {
  const dir = path.join(repoRoot, "models", modelId);
  const config = JSON.parse(fs.readFileSync(path.join(dir, "config.json"), "utf8"));
  const header = JSON.parse(fs.readFileSync(path.join(dir, "header-truth.json"), "utf8"));
  return { config, header };
}

test("ERNIE-5.5-Flash-Preview: 37 HCA + 6 MLA-DSA at [7,14,21,28,35,42], mHC, SiTU Latent MoE, and DSpark draft", () => {
  const { config } = loadModel("baidu/ERNIE-5.5-Flash-Preview-BF16");
  const normalized = normalizeConfig(config);
  const attnSchedule = attentionScheduleOf(normalized);
  const idxSchedule = indexerScheduleOf(normalized);
  const layerSchedule = layerScheduleOf(normalized);

  assert.equal(attnSchedule.length, 43);
  const dsaIndices = attnSchedule
    .map((kind, index) => (kind === "qsa" ? index : -1))
    .filter((index) => index >= 0);
  assert.deepEqual(dsaIndices, [7, 14, 21, 28, 35, 42]);
  assert.equal(attnSchedule.filter((kind) => kind === "dsv4").length, 37);
  assert.deepEqual(
    idxSchedule.map((mode, index) => (mode === "compute" ? index : -1)).filter((index) => index >= 0),
    [7, 14, 21, 28, 35, 42],
  );
  assert.equal(layerSchedule[0], "dense");
  assert.equal(layerSchedule.slice(1).every((kind) => kind === "moe"), true);

  const structure = buildStructureFromConfig(config, {
    modelId: "baidu/ERNIE-5.5-Flash-Preview-BF16",
    source: "ernie55-test",
  });
  const nodes = structure.graph.nodes;

  // Layer 0: HCA + dense SiTU + mHC + q_lora output gate
  const layer0HcaGate = nodes.find((n) => n.canonical_id === "layers.0.self_attn.gate_proj");
  assert.ok(layer0HcaGate, "HCA layer should expose q-lora gate_proj");
  assert.deepEqual(layer0HcaGate.input_shape, [-1, -1, 1024]);
  assert.deepEqual(layer0HcaGate.output_shape, [-1, -1, 8, 1024]);
  assert.ok(nodes.some((n) => n.canonical_id === "layers.0.mlp.situ_glu"), "Layer 0 dense MLP should use SiTU-GLU");
  assert.ok(nodes.some((n) => n.canonical_id === "layers.0.mhc_attn_pre"), "Layer 0 should have mHC");

  // Layer 1: Latent MoE with split-feature routing ([2*512, 4096]) and latent_norm
  const layer1Router = nodes.find((n) => n.canonical_id === "layers.1.block_sparse_moe.router");
  assert.ok(layer1Router, "Layer 1 should have MoE router");
  assert.deepEqual(layer1Router.attributes.weightMatrices[0].shape, [1024, 4096]);
  assert.ok(nodes.some((n) => n.canonical_id === "layers.1.block_sparse_moe.routed_expert_norm"));
  const layer1Expert = nodes.find((n) => n.canonical_id === "layers.1.block_sparse_moe.expert_mlp");
  assert.equal(layer1Expert.attributes.activation, "situ");

  // Layer 7: MLA-DSA parent and leaf metadata agree on hybrid_mla_* dims (64 heads, qk=192+64=256, v=256).
  const layer7Attn = nodes.find((n) => n.canonical_id === "layers.7.self_attn");
  const layer7Qb = nodes.find((n) => n.canonical_id === "layers.7.self_attn.q_b_proj");
  const layer7Kvb = nodes.find((n) => n.canonical_id === "layers.7.self_attn.kv_b_proj");
  const layer7Gate = nodes.find((n) => n.canonical_id === "layers.7.self_attn.gate_proj");
  const layer7Sparse = nodes.find((n) => n.canonical_id === "layers.7.self_attn.sparse_attention");
  assert.equal(layer7Attn.attributes.head_dim, 256);
  assert.equal(layer7Attn.attributes.value_head_dim, 256);
  assert.equal(layer7Attn.attributes.num_attention_heads, 64);
  assert.deepEqual(layer7Qb.output_shape, [-1, -1, 64, 256]);
  assert.deepEqual(layer7Kvb.output_shape, [-1, -1, 64, 448]);
  assert.deepEqual(layer7Gate.input_shape, [-1, -1, 1024]);
  assert.deepEqual(layer7Gate.output_shape, [-1, -1, 64, 256]);
  assert.equal(layer7Sparse.attributes.head_dim, 256);
  assert.equal(layer7Sparse.attributes.value_head_dim, 256);
  assert.equal(layer7Sparse.attributes.selected_tokens, 2048);

  // DSpark / ECHO draft under mtp.* despite num_nextn_predict_layers === 0
  const mtpNode = nodes.find((n) => n.canonical_id === "mtp");
  assert.ok(mtpNode, "DSpark draft should be instantiated from dspark_target_layer_ids");
  assert.equal(mtpNode.attributes.stages, 3);
  assert.ok(nodes.some((n) => n.canonical_id === "mtp.markov_head"));
  assert.ok(nodes.some((n) => n.canonical_id === "mtp.confidence_head"));
  assert.ok(nodes.some((n) => n.canonical_id === "mtp.2.block_sparse_moe.expert_mlp"));
});

test("ERNIE-5.5-Flash-Preview: MLA-DSA layer 7 respects 2047 / 2048 / 2049 top-k boundary", () => {
  const { config } = loadModel("baidu/ERNIE-5.5-Flash-Preview-BF16");
  const normalized = normalizeConfig(config);
  const structure = buildStructureFromConfig(config, {
    modelId: "baidu/ERNIE-5.5-Flash-Preview-BF16",
    source: "ernie55-boundary",
  });
  const sparseNode = structure.graph.nodes.find((n) => n.canonical_id === "layers.7.self_attn.sparse_attention");
  assert.ok(sparseNode);

  const countDecode = (sequence) => countsForNode(sparseNode, {
    config: normalized,
    options: { batch: 1, sequence, phase: "decode" },
    path: sparseNode.canonical_id,
    bytesPerElement: 2,
  });

  const c2047 = countDecode(2047);
  const c2048 = countDecode(2048);
  const c2049 = countDecode(2049);
  assert.ok(c2048.matrix > c2047.matrix, "2048 should exceed 2047 before budget clamp");
  assert.equal(c2049.matrix, c2048.matrix, "2049 should clamp to index_topk=2048");
  assert.equal(c2049.bytes.kvRead, c2048.bytes.kvRead, "selected KV read should clamp at 2048");
});

test("ERNIE-5.5-Flash-Preview: all 3 variants reconcile logical params and storage bytes cleanly", () => {
  const variants = [
    "baidu/ERNIE-5.5-Flash-Preview",
    "baidu/ERNIE-5.5-Flash-Preview-FP8",
    "baidu/ERNIE-5.5-Flash-Preview-BF16",
  ];
  const results = {};

  for (const modelId of variants) {
    const { config, header } = loadModel(modelId);
    const normalized = normalizeConfig(config);
    const artifacts = createModelArtifacts({
      modelId,
      source: "builtin",
      config,
      checkpointTruth: { status: "available", ...header },
    });
    const structure = buildStructureFromArtifacts(artifacts);
    const quant = quantizationConfigOf(config);
    const expectedLogical = quant
      ? logicalParameterTotalFromHeader(header, quant)
      : header.parameterTotal;
    const { declared, includeMtp } = declaredElementsForHeader(structure.graph, header);
    assert.equal(includeMtp, true, `${modelId}: checkpoint has mtp tensors so draft must be included`);
    assert.ok(Math.abs(declared / expectedLogical - 1) < 0.002, `${modelId}: declared=${declared} vs logical=${expectedLogical}`);
    assert.equal(structure.summary.parameters_total, expectedLogical);

    const prefill = aggregateCost({
      graph: structure.graph,
      config: normalized,
      parameterCount: header.parameterCount,
      logicalParameterTotal: header.logicalParameterTotal,
      storageBytes: header.storageBytes,
      phase: "prefill",
      batch: 1,
      sequence: 4096,
    });
    const decode = aggregateCost({
      graph: structure.graph,
      config: normalized,
      parameterCount: header.parameterCount,
      logicalParameterTotal: header.logicalParameterTotal,
      storageBytes: header.storageBytes,
      phase: "decode",
      batch: 4,
      sequence: 4096,
    });
    assert.equal(prefill.computeComplete, true, `${modelId}: prefill incomplete`);
    assert.equal(decode.computeComplete, true, `${modelId}: decode incomplete`);
    assert.equal(prefill.memory.weightBytes, header.storageBytes);

    // Config-only estimate (no checkpoint) also produces finite weights and MXFP4 < FP8 < BF16
    const configOnly = aggregateCost({
      graph: structure.graph,
      config: normalized,
      phase: "decode",
      batch: 1,
      sequence: 1024,
    });
    assert.equal(configOnly.computeComplete, true);

    // Parallel TP=4, EP=8 projection + collective communication
    const plan = { tp: 4, ep: 8, dp: 2, pp: 1 };
    const projected = projectPlan({
      graph: structure.graph,
      accounting: decode.memory.accounting,
      config: normalized,
      plan,
    });
    assert.equal(projected.ok, true, `${modelId}: TP/EP projection failed`);
    const comm = planCommunicationBytes({
      graph: structure.graph,
      config: normalized,
      plan,
      batch: 4,
      sequence: 4096,
      phase: "decode",
    });
    assert.ok(Number.isFinite(comm.totalBytes) && comm.totalBytes > 0);

    results[modelId] = {
      storageBytes: header.storageBytes,
      logical: expectedLogical,
      configOnlyWeightBytes: configOnly.memory.weightBytes,
    };
  }

  assert.ok(
    results["baidu/ERNIE-5.5-Flash-Preview"].storageBytes
      < results["baidu/ERNIE-5.5-Flash-Preview-FP8"].storageBytes,
    "MXFP4+FP8 default storage must be smaller than pure FP8",
  );
  assert.ok(
    results["baidu/ERNIE-5.5-Flash-Preview-FP8"].storageBytes
      < results["baidu/ERNIE-5.5-Flash-Preview-BF16"].storageBytes,
    "FP8 storage must be smaller than BF16",
  );
  assert.ok(
    results["baidu/ERNIE-5.5-Flash-Preview"].configOnlyWeightBytes
      < results["baidu/ERNIE-5.5-Flash-Preview-FP8"].configOnlyWeightBytes,
    "Config-only MXFP4+FP8 weight estimate must be smaller than FP8",
  );
});

test("DeepSeek-V4 non-negative compress_ratios schedule regression guard", () => {
  const v4Config = JSON.parse(
    fs.readFileSync(path.join(repoRoot, "models/deepseek-ai/DeepSeek-V4-Flash/config.json"), "utf8"),
  );
  const attn = attentionScheduleOf(v4Config);
  assert.ok(attn.every((kind) => kind === "dsv4"), "V4 non-negative compress_ratios must remain dsv4");
  assert.equal(indexerScheduleOf(v4Config), undefined, "V4 non-negative compress_ratios must not trigger hybrid DSA indexerSchedule");
});

test("non-MLA QSA with mlaUseOutputGate enabled does not throw ReferenceError or emit duplicate output_gate", () => {
  const qwenRaw = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen4-35B-A3B/config.json"), "utf8"));
  const qNorm = normalizeConfig(qwenRaw);
  const specs = qsaAttentionOperatorSpecs("attn", { ...qNorm, kvLoraRank: undefined, mlaUseOutputGate: true });
  assert.equal(specs.filter((s) => s.id === "attn.output_gate").length, 1);
  // Direct call to assembleErnie55Moe exercises the assembler entry directly.
  const { config } = loadModel("baidu/ERNIE-5.5-Flash-Preview-BF16");
  const ernieNorm = normalizeConfig(config);
  const net = assembleErnie55Moe(resolveArchitecture(ernieNorm), ernieNorm);
  assert.equal(net.kind, "network");
});
