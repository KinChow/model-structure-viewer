import assert from "node:assert/strict";
import test from "node:test";

import { CHECKPOINT_TRUTH_STATUS, loadModelArtifacts } from "../loadModelArtifacts.js";
import { buildStructureFromArtifacts, buildStructureFromConfig } from "../../structure/buildStructure.js";
import { aggregateModelMemory } from "../../cost/aggregate.js";

function shardFile(name, tensors, webkitRelativePath = "") {
  const json = JSON.stringify(tensors);
  const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8));
  const size = Buffer.alloc(8);
  size.writeBigUInt64LE(BigInt(header.length));
  const file = new File([size, header, Buffer.alloc(Math.max(0, ...Object.values(tensors).map(t => t.data_offsets?.[1] ?? 0)))], name);
  if (webkitRelativePath) {
    Object.defineProperty(file, "webkitRelativePath", { value: webkitRelativePath });
  }
  return file;
}

function jsonFile(name, value, webkitRelativePath = "") {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  const file = new File([text], name);
  if (webkitRelativePath) {
    Object.defineProperty(file, "webkitRelativePath", { value: webkitRelativePath });
  }
  return file;
}

const mtpConfig = {
  model_type: "deepseek_v3",
  architectures: ["DeepseekV3ForCausalLM"],
  num_hidden_layers: 2,
  hidden_size: 128,
  num_attention_heads: 4,
  num_key_value_heads: 4,
  intermediate_size: 256,
  vocab_size: 256,
  n_routed_experts: 4,
  num_experts_per_tok: 2,
  first_k_dense_replace: 1,
  num_nextn_predict_layers: 1,
};

function hasMtpNode(structure) {
  return structure.graph.nodes.some((node) => {
    const id = String(node.canonical_id || node.id || "").toLowerCase();
    const name = String(node.name || "").toLowerCase();
    return id.includes("mtp") || name.includes("mtp");
  });
}

test("loadModelArtifacts local directory: 2-shard repro [a, b] available vs [a]/[b]/[a, a, b] rejected", async () => {
  const a = shardFile("model-a.safetensors", { a: { dtype: "F16", shape: [10], data_offsets: [0, 20] } });
  const b = shardFile("model-b.safetensors", { b: { dtype: "F16", shape: [90], data_offsets: [0, 180] } });
  const config = jsonFile("config.json", { model_type: "qwen3" });
  const index = jsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  });

  const ok = await loadModelArtifacts({ source: "config", files: [config, index, a, b] });
  assert.equal(ok.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.AVAILABLE);
  assert.equal(ok.checkpointTruth?.parameterTotal, 100);
  assert.equal(ok.checkpointTruthError, null);

  for (const partialParts of [[a], [b]]) {
    const res = await loadModelArtifacts({ source: "config", files: [config, index, ...partialParts] });
    assert.equal(res.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.PARTIAL);
    assert.equal(res.checkpointTruth, null);
    assert.match(res.checkpointTruthError, /Missing safetensors shard/);
  }

  const dup = await loadModelArtifacts({ source: "config", files: [config, index, a, a, b] });
  assert.equal(dup.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(dup.checkpointTruth, null);
  assert.match(dup.checkpointTruthError, /Duplicate safetensors shard/);
});

test("incomplete local checkpoint does not suppress MTP, populate parameters_by_dtype, or override derived weights", async () => {
  const a = shardFile("model-a.safetensors", {
    "model.embed_tokens.weight": { dtype: "F16", shape: [10], data_offsets: [0, 20] },
  });
  const config = jsonFile("config.json", mtpConfig);
  const index = jsonFile("model.safetensors.index.json", {
    weight_map: {
      "model.embed_tokens.weight": "model-a.safetensors",
      "mtp.0.eh_proj.weight": "model-b.safetensors",
    },
  });

  const artifacts = await loadModelArtifacts({ source: "config", files: [config, index, a] });
  assert.equal(artifacts.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.PARTIAL);

  const structure = buildStructureFromArtifacts(artifacts);
  assert.equal(structure.source.checkpoint_truth, CHECKPOINT_TRUTH_STATUS.PARTIAL);
  assert.match(structure.source.checkpoint_truth_error, /model-b\.safetensors/);
  assert.equal(structure.source.diagnostics.strategy, "no-truth");
  assert.equal(structure.summary.parameters_total, null);
  assert.equal(structure.summary.parameters_by_dtype, null);
  assert.equal(hasMtpNode(structure), true);

  const mem = aggregateModelMemory({
    graph: structure.graph,
    config: structure.extra_config,
    parameterCount: structure.summary.parameters_by_dtype,
    logicalParameterTotal: structure.summary.parameters_total,
    checkpointTruthStatus: structure.source.checkpoint_truth,
  });
  assert.notEqual(mem.weightSource, "checkpoint");
  assert.ok(mem.memory.weightBytes > 0);
});

test("non-available status blocks truth billing and MTP suppression even if partial truth object is passed directly", () => {
  const partialTruth = {
    tensors: [{ name: "model.embed_tokens.weight", dtype: "BF16", shape: [256, 128] }],
    parameterCount: { BF16: 256 * 128 },
    parameterTotal: 256 * 128,
  };

  for (const status of [
    CHECKPOINT_TRUTH_STATUS.PARTIAL,
    CHECKPOINT_TRUTH_STATUS.UNAVAILABLE,
    CHECKPOINT_TRUTH_STATUS.UNVERIFIED,
  ]) {
    const structure = buildStructureFromConfig(mtpConfig, {
      truth: partialTruth,
      checkpointTruthStatus: status,
      checkpointTruthError: "incomplete checkpoint",
    });
    assert.equal(structure.summary.parameters_total, null);
    assert.equal(structure.summary.parameters_by_dtype, null);
    assert.equal(structure.source.checkpoint_truth, status);
    assert.equal(structure.source.checkpoint_truth_error, "incomplete checkpoint");
    assert.equal(structure.source.diagnostics.strategy, "no-truth");
    assert.equal(hasMtpNode(structure), true);

    const mem = aggregateModelMemory({
      graph: structure.graph,
      config: structure.extra_config,
      parameterCount: partialTruth.parameterCount,
      logicalParameterTotal: partialTruth.parameterTotal,
      checkpointTruthStatus: status,
    });
    assert.notEqual(mem.weightSource, "checkpoint");
  }
});

test("loadModelArtifacts local directory: malformed index marks unavailable with error reason", async () => {
  const a = shardFile("model-a.safetensors", { a: { dtype: "F16", shape: [10] } });
  const config = jsonFile("config.json", { model_type: "qwen3" });
  const badIndex = jsonFile("model.safetensors.index.json", "{broken");

  const res = await loadModelArtifacts({ source: "config", files: [config, badIndex, a] });
  assert.equal(res.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(res.checkpointTruth, null);
  assert.match(res.checkpointTruthError, /Malformed model\.safetensors\.index\.json/);
});

test("loadModelArtifacts local directory: nested directory with same-named files ignores subdirectories", async () => {
  const rootConfig = jsonFile("config.json", { model_type: "qwen3" }, "model-root/config.json");
  const subConfig = jsonFile("config.json", { model_type: "llama" }, "model-root/sub/config.json");
  const rootModel = shardFile("model.safetensors", { w: { dtype: "BF16", shape: [4, 5], data_offsets: [0, 40] } }, "model-root/model.safetensors");
  const subModel = shardFile("model.safetensors", { w: { dtype: "BF16", shape: [100, 100], data_offsets: [0, 20000] } }, "model-root/sub/model.safetensors");

  const res = await loadModelArtifacts({
    source: "config",
    files: [subConfig, rootConfig, subModel, rootModel],
  });
  assert.equal(res.config.model_type, "qwen3");
  assert.equal(res.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.AVAILABLE);
  assert.equal(res.checkpointTruth.parameterTotal, 20);
});

test("loadModelArtifacts local directory: AbortSignal mid-read rejects with AbortError", async () => {
  const controller = new AbortController();
  const config = jsonFile("config.json", { model_type: "qwen3" });
  const slowShard = {
    name: "model.safetensors",
    webkitRelativePath: "",
    text: async () => "",
    slice: () => ({ arrayBuffer: () => new Promise(() => {}) }),
  };
  const promise = loadModelArtifacts(
    { source: "config", files: [config, slowShard] },
    { signal: controller.signal },
  );
  setTimeout(() => controller.abort(), 5);
  await assert.rejects(promise, { name: "AbortError" });
});
