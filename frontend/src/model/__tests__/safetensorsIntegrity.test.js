import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { fetchCheckpointTruth } from "../checkpointTruth.js";
import { readSafetensorsHeaders } from "../safetensorsReader.js";
import {
  isValidShardRelativePath,
  isValidTensorInfo,
  SAFETENSORS_DTYPE_BITS,
  validateIndexedShardHeaders,
  validateShardHeader,
  validateUnindexedShardHeaders,
  validateWeightMapIndex,
} from "../safetensorsIntegrity.js";
import { CHECKPOINT_TRUTH_STATUS, createModelArtifacts, loadModelArtifacts } from "../loadModelArtifacts.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { aggregateModelMemory } from "../../cost/aggregate.js";
import { normalizeConfig } from "../../structure/config/normalize.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const qwenConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));

function encodeSafetensors(headerObj, extraPayload = 64) {
  const bytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const len = new Uint8Array(8);
  new DataView(len.buffer).setBigUint64(0, BigInt(bytes.length), true);
  const out = new Uint8Array(8 + bytes.length + extraPayload);
  out.set(len, 0);
  out.set(bytes, 8);
  return out;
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

test("P1 remote integrity repro: duplicate tensor across shards in manual fallback is rejected, refuses weight billing and MTP suppression", async () => {
  const fetchImpl = async (url, opts) => {
    if (String(url).endsWith("index.json")) {
      return Response.json({ weight_map: { "a.weight": "1.safetensors", "b.weight": "2.safetensors" } });
    }
    if (!opts?.headers?.Range) throw new Error("no range");
    const h = Buffer.from(JSON.stringify({ "a.weight": { dtype: "F16", shape: [10], data_offsets: [0, 20] } }));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(h.length));
    return new Response(opts.headers.Range === "bytes=0-7" ? len : h, { status: 206 });
  };

  const truth = await fetchCheckpointTruth({ modelId: "demo/test", fetchImpl });
  assert.equal(truth.method, "manual");
  assert.equal(truth.status, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(truth.parameterTotal, null);
  assert.equal(truth.parameterCount, null);
  assert.deepEqual(truth.tensors, []);
  assert.equal(truth.diagnostic.reason, "duplicate-tensor");
  assert.match(truth.error, /Duplicate tensor "a\.weight"/);

  const artifacts = createModelArtifacts({ config: qwenConfig, checkpointTruth: truth });
  assert.equal(artifacts.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(artifacts.checkpointTruth, null);
  assert.equal(artifacts.checkpointTruthDiagnostic?.reason, "duplicate-tensor");

  const structure = buildStructureFromArtifacts(artifacts);
  assert.equal(structure.summary.parameters_total, null);
  assert.equal(structure.summary.parameters_by_dtype, null);
  assert.equal(structure.source.checkpoint_truth, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(structure.source.checkpoint_truth_diagnostic?.reason, "duplicate-tensor");

  const mem = aggregateModelMemory({
    graph: structure.graph,
    config: normalizeConfig(qwenConfig),
    parameterCount: structure.summary.parameters_by_dtype,
    checkpointTruthStatus: structure.source.checkpoint_truth,
  });
  assert.notEqual(mem.weightSource, "checkpoint");
  assert.ok(mem.memory.weightBytes > 40);

  // MTP suppression must NOT trigger when remote checkpoint integrity fails
  const mtpStructure = buildStructureFromArtifacts(createModelArtifacts({ config: mtpConfig, checkpointTruth: truth }));
  assert.equal(hasMtpNode(mtpStructure), true);
});

test("remote readSafetensorsHeaders marks missing shard as partial and preserves diagnostics through loadModelArtifacts", async () => {
  const shard1 = encodeSafetensors({ "a.weight": { dtype: "BF16", shape: [4, 4] } }, 0);
  const fetchImpl = async (url, opts = {}) => {
    const pathname = new URL(url).pathname;
    if (pathname.endsWith("model.safetensors.index.json")) {
      return Response.json({
        weight_map: {
          "a.weight": "model-00001-of-00002.safetensors",
          "b.weight": "model-00002-of-00002.safetensors",
        },
      });
    }
    if (!opts.headers?.Range) throw new Error("no range");
    if (pathname.endsWith("model-00001-of-00002.safetensors")) {
      const [, spec] = opts.headers.Range.split("=");
      const [start, end] = spec.split("-").map(Number);
      return new Response(shard1.slice(start, end + 1), { status: 206 });
    }
    return new Response("missing", { status: 404 });
  };

  const result = await readSafetensorsHeaders({ modelId: "org/partial", fetchImpl });
  assert.equal(result.status, CHECKPOINT_TRUTH_STATUS.PARTIAL);
  assert.equal(result.parameterTotal, null);
  assert.deepEqual(result.diagnostic.missingShards, ["model-00002-of-00002.safetensors"]);

  const artifacts = await loadModelArtifacts(
    { source: "hf", model_id: "org/partial", endpoint: "modelscope" },
    {
      fetchHfConfig: async () => mtpConfig,
      fetchTruth: (req) => fetchCheckpointTruth({ ...req, fetchImpl }),
    },
  );
  assert.equal(artifacts.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.PARTIAL);
  assert.equal(artifacts.checkpointTruth, null);
  assert.equal(artifacts.checkpointTruthDiagnostic?.reason, "missing-shards");
});

test("remote readSafetensorsHeaders rejects malformed 200 index JSON and invalid weight_map without falling back", async () => {
  const badJsonFetch = async (url) => {
    if (String(url).endsWith("model.safetensors.index.json")) {
      return new Response("{broken-json", { status: 200 });
    }
    throw new Error("should not fetch model.safetensors");
  };
  const badJson = await readSafetensorsHeaders({ modelId: "org/bad", fetchImpl: badJsonFetch });
  assert.equal(badJson.status, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(badJson.diagnostic.reason, "malformed-index");

  const traversalFetch = async (url) => {
    if (String(url).endsWith("model.safetensors.index.json")) {
      return Response.json({ weight_map: { a: "../secret.safetensors" } });
    }
    throw new Error("should not fetch shard");
  };
  const traversal = await readSafetensorsHeaders({ modelId: "org/bad", fetchImpl: traversalFetch });
  assert.equal(traversal.status, CHECKPOINT_TRUTH_STATUS.UNAVAILABLE);
  assert.equal(traversal.diagnostic.reason, "malformed-index");
});

test("remote readSafetensorsHeaders enforces bounded concurrency across many shards", async () => {
  const shardCount = 10;
  const maxConcurrency = 3;
  const weightMap = {};
  const shardMap = new Map();
  for (let i = 0; i < shardCount; i++) {
    const name = `shard-${i}.safetensors`;
    weightMap[`w.${i}`] = name;
    shardMap.set(name, encodeSafetensors({ [`w.${i}`]: { dtype: "BF16", shape: [2, 2], data_offsets: [0, 8] } }, 8));
  }

  let inFlight = 0;
  let peakInFlight = 0;
  const fetchImpl = async (url, opts = {}) => {
    const pathname = new URL(url).pathname;
    if (pathname.endsWith("model.safetensors.index.json")) {
      return Response.json({ weight_map: weightMap });
    }
    inFlight += 1;
    peakInFlight = Math.max(peakInFlight, inFlight);
    try {
      await new Promise((resolve) => setTimeout(resolve, 4));
      const shardName = pathname.split("/").pop();
      const bytes = shardMap.get(shardName);
      const [, spec] = opts.headers.Range.split("=");
      const [start, end] = spec.split("-").map(Number);
      return new Response(bytes.slice(start, end + 1), { status: 206 });
    } finally {
      inFlight -= 1;
    }
  };

  const result = await readSafetensorsHeaders({
    modelId: "org/many-shards",
    fetchImpl,
    maxConcurrency,
  });
  assert.equal(result.status, CHECKPOINT_TRUTH_STATUS.AVAILABLE);
  assert.equal(result.tensors.length, shardCount);
  assert.equal(result.parameterTotal, shardCount * 4);
  assert.ok(peakInFlight <= maxConcurrency, `peak concurrency ${peakInFlight} exceeded ${maxConcurrency}`);
  assert.ok(peakInFlight >= 2, `expected concurrent shard reads, saw peak=${peakInFlight}`);
});

test("safetensorsIntegrity pure validators reject bad paths, malformed headers, wrong shard owners, missing tensors, and empty headers", () => {
  assert.equal(isValidShardRelativePath("model-00001.safetensors"), true);
  assert.equal(isValidShardRelativePath("sub/model.safetensors"), true);
  assert.equal(isValidShardRelativePath(""), false);
  assert.equal(isValidShardRelativePath("/abs.safetensors"), false);
  assert.equal(isValidShardRelativePath("../escape.safetensors"), false);
  assert.equal(isValidShardRelativePath("C:drive.safetensors"), false);

  assert.equal(isValidTensorInfo({ dtype: "BF16", shape: [2, 3] }), true);
  assert.equal(isValidTensorInfo({ dtype: "", shape: [2] }), false);
  assert.equal(isValidTensorInfo({ dtype: "BF16", shape: [-1] }), false);
  assert.equal(isValidTensorInfo(null), false);
  assert.equal(SAFETENSORS_DTYPE_BITS.BF16, 16);
  assert.equal(SAFETENSORS_DTYPE_BITS.F8_E4M3, 8);
  assert.equal(SAFETENSORS_DTYPE_BITS.F16_CUSTOM, undefined);

  assert.ok(validateWeightMapIndex(null).failure);
  assert.ok(validateWeightMapIndex({ weight_map: {} }).failure);
  assert.ok(validateShardHeader(null, "a.safetensors").failure);
  assert.ok(validateShardHeader({ w: { dtype: "BF16", shape: [-5] } }, "a.safetensors").failure);

  const emptyIndexed = validateIndexedShardHeaders({
    shardEntries: [{ shardPath: "a.safetensors", header: { __metadata__: {} } }],
    expectedTensorsByShard: new Map([["a.safetensors", new Set()]]),
    expectedOwnerByTensor: new Map(),
  });
  assert.equal(emptyIndexed.status, "empty");

  const dupUnindexed = validateUnindexedShardHeaders([
    { shardPath: "1.safetensors", header: { w: { dtype: "F16", shape: [4] } } },
    { shardPath: "2.safetensors", header: { w: { dtype: "F16", shape: [4] } } },
  ]);
  assert.equal(dupUnindexed.status, "unavailable");
  assert.equal(dupUnindexed.diagnostic.reason, "duplicate-tensor");

  const emptyUnindexed = validateUnindexedShardHeaders([
    { shardPath: "1.safetensors", header: { __metadata__: { format: "pt" } } },
  ]);
  assert.equal(emptyUnindexed.status, "empty");
});
