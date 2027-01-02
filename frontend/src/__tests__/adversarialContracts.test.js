import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { createModelArtifacts } from "../model/modelArtifacts.js";
import { readLocalSafetensorsHeaders } from "../model/safetensorsReader.js";
import { buildStructureFromArtifacts } from "../structure/buildStructure.js";
import { strictBoolean } from "../structure/config/primitives.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { validateNormalizedConfig } from "../structure/config/validateConfig.js";
import { graphSupportsForwardAnalysis } from "../structure/graph/selectors.js";
import { analyzeModel } from "../cost/analyzeModel.js";
import { quantLinearWeightBytes } from "../cost/quantBytes.js";
import { stagePeakVramBytes } from "../cost/capacityFit.js";
import { projectPlan } from "../cost/planProjection.js";
import { buildNodeLens, classifyNodeLensForChip, prepareNodeLensRows } from "../cost/nodeLens.js";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { isExcludedByQuant, resolveCompressedTensorGroup } from "../shared/quantization.js";

import { resolveArchitecture } from "../structure/registry/resolveArchitecture.js";
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const MODELS_DIR = path.join(REPO_ROOT, "models");
const CATALOG = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "catalog.json"), "utf8"));
const DENSE_MODEL_ID = CATALOG.models.find((m) => m.architectures?.includes("Qwen3ForCausalLM"))?.model_id
  || CATALOG.models[0].model_id;
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");
const H200 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-h200-141gb-sxm") || PUBLIC_CHIPS[0];

function readModelJson(modelId, name) {
  return JSON.parse(fs.readFileSync(path.join(MODELS_DIR, modelId, `${name}.json`), "utf8"));
}

function buildSafetensorsFile(tensors) {
  const header = {};
  let offset = 0;
  for (const { name, dtype = "BF16", shape, bytesPerElem = 2 } of tensors) {
    const start = offset;
    offset += shape.reduce((a, b) => a * b, bytesPerElem);
    header[name] = { dtype, shape, data_offsets: [start, offset] };
  }
  const raw = Buffer.from(JSON.stringify(header));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(raw.length));
  return {
    name: "model.safetensors",
    size: 8 + raw.length + offset,
    slice: (a, b) => new Blob([len, raw]).slice(a, b),
  };
}

function checkConfig(raw) {
  const normalized = normalizeConfig(raw);
  return validateNormalizedConfig(normalized, resolveArchitecture(normalized));
}

test("Step 1: negative/zero quantization bits, invalid group_size/block_size are rejected everywhere", () => {
  const base = readModelJson(DENSE_MODEL_ID, "config");
  const badQuantConfigs = [
    { quant_method: "gptq", bits: -4, group_size: 128 },
    { quant_method: "gptq", bits: 0, group_size: 128 },
    { quant_method: "gptq", bits: 64, group_size: 128 },
    { quant_method: "gptq", bits: 4, group_size: 0 },
    { quant_method: "gptq", bits: 4, group_size: -5 },
    { quant_method: "fp8", weight_block_size: [0, 128] },
    { quant_method: "fp8", weight_block_size: [-128, 128] },
    {
      quant_method: "compressed-tensors",
      config_groups: { group_0: { weights: { num_bits: -8, group_size: 128 } } },
    },
    {
      quant_method: "compressed-tensors",
      config_groups: { group_0: { weights: { num_bits: 4, block_structure: [0, 128] } } },
    },
  ];
  for (const quantization_config of badQuantConfigs) {
    const mutated = { ...base, quantization_config };
    const report = checkConfig(mutated);
    assert.equal(report.valid, false, `Expected invalid config for ${JSON.stringify(quantization_config)}`);
    const structure = buildStructureFromArtifacts(createModelArtifacts({ config: mutated }));
    assert.equal(graphSupportsForwardAnalysis(structure.graph), false);
    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.cost?.memory?.weightBytes ?? null, null);
    assert.equal(analysis.peakCardVram, null);
    assert.equal(analysis.deploymentFit?.overall?.deploymentFit ?? null, null);
  }

  // Direct defense-in-depth in quantLinearWeightBytes
  assert.equal(quantLinearWeightBytes({ out: 4096, inn: 4096, quant: { quant_method: "gptq", bits: -4, group_size: 128 } }), null);
  assert.equal(quantLinearWeightBytes({ out: 4096, inn: 4096, quant: { quant_method: "gptq", bits: 0, group_size: 128 } }), null);
  assert.equal(quantLinearWeightBytes({ out: 4096, inn: 4096, quant: { quant_method: "gptq", bits: 33, group_size: 128 } }), null);
  assert.equal(quantLinearWeightBytes({ out: 4096, inn: 4096, quant: { quant_method: "gptq", bits: 4, group_size: 0 } }), null);
  assert.equal(quantLinearWeightBytes({
    out: 4096,
    inn: 4096,
    path: "model.layers.0.mlp.down_proj",
    quant: {
      quant_method: "compressed-tensors",
      config_groups: { g0: { targets: ["Linear"], weights: { type: "float", num_bits: 8, strategy: "block", block_structure: [0, 128] } } },
    },
  }), null);
  // GPTQ group_size = -1 (per-channel) remains valid
  assert.ok(quantLinearWeightBytes({ out: 4096, inn: 4096, quant: { quant_method: "gptq", bits: 4, group_size: -1 } }) > 0);
});

test("Step 1: secondary negative/zero dims, string 'false' boolean, and negative stagePeakVramBytes guards", () => {
  assert.equal(strictBoolean(true, false), true);
  assert.equal(strictBoolean(false, true), false);
  assert.equal(strictBoolean(null, false), false);
  assert.equal(strictBoolean(undefined, true), true);
  assert.equal(strictBoolean("false", true), false);
  assert.equal(strictBoolean("true", false), true);
  assert.equal(strictBoolean("not-a-bool", false), false);
  assert.equal(strictBoolean(0, true), true);

  const base = readModelJson(DENSE_MODEL_ID, "config");
  for (const patch of [
    { sliding_window: -5 },
    { sliding_window: 0 },
    { linear_conv_kernel_dim: 0 },
    { linear_conv_kernel_dim: -2 },
    { max_position_embeddings: 0 },
    { max_position_embeddings: -1024 },
    { shared_expert_intermediate_size: -100 },
    { tie_word_embeddings: "false" },
  ]) {
    const report = checkConfig({ ...base, ...patch });
    assert.equal(report.valid, false, `Expected invalid config for ${JSON.stringify(patch)}`);
  }

  // shared_intermediate_size === 0 (e.g. MiniMax-M2.7) must remain valid
  assert.equal(checkConfig({ ...base, shared_intermediate_size: 0 }).valid, true);
  // normalizeConfig parses string "false" as false rather than truthy true
  assert.equal(normalizeConfig({ ...base, tie_word_embeddings: "false" }).tieWordEmbeddings, false);

  // stagePeakVramBytes rejects any negative byte values
  assert.equal(stagePeakVramBytes({ worstTotalBytes: -1 }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: -100 }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightBytes: 50, weightWorstBytes: -10 }), null);
  assert.equal(stagePeakVramBytes({ totalBytes: 100, weightBytes: 200, weightWorstBytes: 50 }), null);
});

test("Step 1: scalar moe_layer_freq > 1 alternates MoE and dense layers consistently", () => {
  const base = readModelJson("Qwen/Qwen3.5-122B-A10B", "config");
  const mutated = structuredClone(base);
  mutated.text_config.moe_layer_freq = 2;

  const baseStruct = buildStructureFromArtifacts(createModelArtifacts({ config: base }));
  const mutStruct = buildStructureFromArtifacts(createModelArtifacts({ config: mutated }));
  assert.equal(graphSupportsForwardAnalysis(mutStruct.graph), true);

  const baseAnalysis = analyzeModel({ structure: baseStruct, machine: A100, gpusPerNode: 1 });
  const mutAnalysis = analyzeModel({ structure: mutStruct, machine: A100, gpusPerNode: 1 });
  // Half the layers become dense instead of MoE, significantly reducing total weights
  assert.ok(mutAnalysis.cost.memory.weightBytes < baseAnalysis.cost.memory.weightBytes * 0.65);
  assert.ok(mutAnalysis.cost.memory.weightBytes > baseAnalysis.cost.memory.weightBytes * 0.45);
});

test("Step 2: 80-layer non-bit-packed FP8 checkpoint with only q_proj + gate_proj (~35%) is rejected as partial", async () => {
  const layers = 80;
  const hidden = 4096;
  const inter = 12288;
  const vocab = 32000;
  const config = {
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: layers,
    hidden_size: hidden,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    head_dim: 128,
    vocab_size: vocab,
    intermediate_size: inter,
    tie_word_embeddings: false,
    quantization_config: { quant_method: "fp8", activation_scheme: "dynamic" },
  };
  const tensors = [
    { name: "model.embed_tokens.weight", dtype: "BF16", shape: [vocab, hidden], bytesPerElem: 2 },
    { name: "lm_head.weight", dtype: "BF16", shape: [vocab, hidden], bytesPerElem: 2 },
  ];
  for (let i = 0; i < layers; i += 1) {
    tensors.push({ name: `model.layers.${i}.self_attn.q_proj.weight`, dtype: "F8_E4M3", shape: [hidden, hidden], bytesPerElem: 1 });
    tensors.push({ name: `model.layers.${i}.mlp.gate_proj.weight`, dtype: "F8_E4M3", shape: [inter, hidden], bytesPerElem: 1 });
  }
  const truth = await readLocalSafetensorsHeaders([buildSafetensorsFile(tensors)]);
  const structure = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth }));
  const trust = structure.source.checkpoint_trust;

  assert.equal(trust.structuralMatch, "partial");
  assert.equal(trust.reason, "incomplete-layers");
  assert.equal(trust.incompleteLayerIndicesCount, layers);
  assert.equal(trust.capacityUsable, false);

  const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
  assert.equal(analysis.cost.memory.weightBytes, null);
  assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
});

test("Step 2: all 75 builtin models with sidecar truth pass completeness and capacityUsable", () => {
  for (const entry of CATALOG.models) {
    const modelId = entry.model_id;
    const config = readModelJson(modelId, "config");
    const headerPath = path.join(MODELS_DIR, modelId, "header-truth.json");
    const skelPath = path.join(MODELS_DIR, modelId, "skeleton-truth.json");
    const checkpointTruth = fs.existsSync(headerPath)
      ? JSON.parse(fs.readFileSync(headerPath, "utf8"))
      : (fs.existsSync(skelPath) ? JSON.parse(fs.readFileSync(skelPath, "utf8")) : null);
    const structure = buildStructureFromArtifacts(createModelArtifacts({
      config,
      modelId,
      source: "builtin",
      checkpointTruth,
    }));
    assert.equal(graphSupportsForwardAnalysis(structure.graph), true, `${modelId} forward_analysis invalid`);
    assert.equal(
      structure.source.checkpoint_trust.capacityUsable,
      true,
      `${modelId} unexpectedly unusable: ${JSON.stringify(structure.source.checkpoint_trust)}`,
    );
  }
});

test("Step 4: chip-comparison reuse of primaryPreparedRows matches full buildNodeLens identically", () => {
  const config = readModelJson(DENSE_MODEL_ID, "config");
  const structure = buildStructureFromArtifacts(createModelArtifacts({ config, modelId: DENSE_MODEL_ID }));
  const opts = { phase: "decode", sequence: 4096, batch: 4, plan: { tp: 2, pp: 1 } };
  const prepared = prepareNodeLensRows(structure, opts);
  const reused = classifyNodeLensForChip(prepared, H200, opts);
  const fresh = buildNodeLens(structure, H200, opts);

  assert.equal(reused.ok, true);
  assert.deepEqual(reused.nodes, fresh.nodes);
  assert.deepEqual(reused.plan, fresh.plan);
});

test("Step 5: PP=128 projectPlan scope reads scale O(pools + buffers), not O(PP * pools)", () => {
  const config = readModelJson(DENSE_MODEL_ID, "config");
  const structure = buildStructureFromArtifacts(createModelArtifacts({ config, modelId: DENSE_MODEL_ID }));
  const baseAnalysis = analyzeModel({ structure, machine: A100, gpusPerNode: 8, parallel: { tp: 1, pp: 1 } });

  let scopeReads = 0;
  const instrumentScope = (entry) => new Proxy(entry, {
    get(target, prop, receiver) {
      if (prop === "scope") scopeReads += 1;
      return Reflect.get(target, prop, receiver);
    },
  });
  const accounting = {
    ...baseAnalysis.cost.memory.accounting,
    pools: (baseAnalysis.cost.memory.accounting.pools || []).map(instrumentScope),
    buffers: (baseAnalysis.cost.memory.accounting.buffers || []).map(instrumentScope),
  };
  const expectedReads = accounting.pools.length + accounting.buffers.length;
  assert.ok(expectedReads > 0);
  const norm = { ...normalizeConfig(structure.extra_config), layers: 128 };
  const projected = projectPlan({ graph: structure.graph, accounting, config: norm, plan: { tp: 1, pp: 128 } });
  assert.equal(projected.ok, true);
  assert.equal(projected.stages.length, 128);
  assert.equal(scopeReads, expectedReads);
});

test("Step 5: quantization literal Set & simplified wildcard matcher preserves exact semantics", () => {
  const qcfg = {
    quant_method: "compressed-tensors",
    ignore: [
      "lm_head",
      "model.layers.0.mlp.gate",
      "re:.*self_attn\\.q_proj.*",
      "re:model\\.layers\\.(0|1)\\.mlp\\.down_proj",
      "re:[invalid(",
    ],
    config_groups: {
      group_0: {
        targets: ["Linear"],
        weights: { num_bits: 4, type: "int", group_size: 128 },
      },
    },
  };
  assert.equal(isExcludedByQuant("lm_head", qcfg), true);
  assert.equal(isExcludedByQuant("model.layers.0.mlp.gate", qcfg), true);
  assert.equal(isExcludedByQuant("model.layers.7.self_attn.q_proj", qcfg), true);
  assert.equal(isExcludedByQuant("model.layers.1.mlp.down_proj", qcfg), true);
  assert.equal(isExcludedByQuant("model.layers.2.mlp.down_proj", qcfg), false);
  const matched = resolveCompressedTensorGroup("model.layers.2.mlp.down_proj", qcfg);
  assert.equal(matched.status, "matched");
  assert.equal(matched.group.weights.num_bits, 4);
  // Cached second lookup returns identical result
  assert.deepEqual(resolveCompressedTensorGroup("model.layers.2.mlp.down_proj", qcfg), matched);
  assert.equal(resolveCompressedTensorGroup("lm_head", qcfg).status, "ignored");
});
