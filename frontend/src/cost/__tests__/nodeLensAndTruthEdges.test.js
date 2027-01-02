import assert from "node:assert/strict";
import test from "node:test";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { expandStageWeightBytes, prepareNodeLensRows } from "../nodeLens.js";
import { validateActionCounts } from "../../structure/operators/formulas/contract.js";
import { fetchCheckpointTruth } from "../../model/checkpointTruth.js";

test("nodeLens: PP>1 unknown checkpoint weight propagation and expandStageWeightBytes", () => {
  const cfg = {
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 4,
    hidden_size: 256,
    intermediate_size: 512,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    head_dim: 64,
    vocab_size: 1024,
    tie_word_embeddings: false,
  };
  const s = buildStructureFromConfig(cfg);
  // Mark checkpoint unusable so weights become null across PP stages
  const untrusted = {
    ...s,
    summary: { ...s.summary, parameters_storage_bytes: 128, parameters_by_dtype: { BF16: 64 } },
    source: {
      ...s.source,
      checkpoint_truth: "available",
      checkpoint_trust: { ...s.source.checkpoint_trust, capacityUsable: false },
    },
  };
  const prepared = prepareNodeLensRows(untrusted, { phase: "prefill", plan: { tp: 1, pp: 4 } });
  assert.equal(prepared.ok, true);
  const rootRow = prepared.rows.find((r) => r.path === untrusted.graph.root_id);
  assert.equal(rootRow.heaviestStageWeightBytes, null);
  assert.equal(rootRow.spansMultipleStages, true);

  const expanded = expandStageWeightBytes(rootRow.stageWeightMap, 4);
  assert.equal(expanded.length, 4);
  assert.equal(expandStageWeightBytes(null, 4), null);
  assert.equal(expandStageWeightBytes(new Map([[0, 10]]), 1), null);
  assert.deepEqual(expandStageWeightBytes(new Map([[0, 100], [5, 200]]), 2), [100, 0]);
});

test("validateActionCounts rejects invalid fields and accepts null or valid counts", () => {
  assert.equal(validateActionCounts(null).ok, true);
  assert.equal(validateActionCounts("bad").ok, false);
  assert.equal(validateActionCounts({ matrix: -1, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0 }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: -1, actIn: 0, actOut: 0 } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: -5, indexRead: NaN } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 10, vector: 5, sfu: 1, bytes: { weights: 0, actIn: 8, actOut: 8, kvRead: 4, indexRead: 2 } }).ok, true);
});

test("fetchCheckpointTruth handles single-shard and sharded Hub verification, content-range, and index failures", async () => {
  const headerObj = { "model.embed_tokens.weight": { dtype: "BF16", shape: [4, 4], data_offsets: [0, 32] } };
  const rawHeader = Buffer.from(JSON.stringify(headerObj));
  const lenPrefix = Buffer.alloc(8);
  lenPrefix.writeBigUInt64LE(BigInt(rawHeader.length));
  const fullFile = Buffer.concat([lenPrefix, rawHeader, Buffer.alloc(32)]);

  const makeRangeFetch = (routes) => async (url, opts = {}) => {
    const u = String(url);
    for (const [pattern, handler] of routes) {
      if (u.includes(pattern)) return handler(u, opts);
    }
    return new Response("Not Found", { status: 404 });
  };

  // Single-shard valid safetensors via Hub path (with content-range header for payload length verification)
  const singleFetch = makeRangeFetch([
    ["model.safetensors.index.json", () => new Response("Not Found", { status: 404 })],
    ["model.safetensors", (_u, opts) => {
      const range = opts.headers?.Range || opts.headers?.range || "";
      const m = /^bytes=(\d+)-(\d+)$/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = Math.min(fullFile.length - 1, Number(m[2]));
        const slice = fullFile.subarray(start, end + 1);
        return new Response(slice, {
          status: 206,
          headers: { "content-range": `bytes ${start}-${end}/${fullFile.length}`, etag: '"e1"' },
        });
      }
      return new Response(fullFile, { status: 200, headers: { "content-length": String(fullFile.length), etag: '"e1"' } });
    }],
  ]);
  const singleRes = await fetchCheckpointTruth({
    modelId: "org/single",
    hubUrl: "https://example.test",
    fetchImpl: singleFetch,
  });
  assert.equal(singleRes.status, "available");
  assert.equal(singleRes.storageBytes, 32);

  // Sharded safetensors via Hub path
  const indexObj = {
    metadata: { total_size: 32 },
    weight_map: { "model.embed_tokens.weight": "model-00001-of-00001.safetensors" },
  };
  const shardedFetch = makeRangeFetch([
    ["model.safetensors.index.json", () => new Response(JSON.stringify(indexObj), {
      status: 200,
      headers: { "content-type": "application/json", etag: '"idx1"' },
    })],
    ["model-00001-of-00001.safetensors", (_u, opts) => {
      const range = opts.headers?.Range || opts.headers?.range || "";
      const m = /^bytes=(\d+)-(\d+)$/.exec(range);
      const start = m ? Number(m[1]) : 0;
      const end = m ? Math.min(fullFile.length - 1, Number(m[2])) : fullFile.length - 1;
      return new Response(fullFile.subarray(start, end + 1), {
        status: m ? 206 : 200,
        headers: { "content-range": `bytes ${start}-${end}/${fullFile.length}`, etag: '"s1"' },
      });
    }],
  ]);
  const shardedRes = await fetchCheckpointTruth({
    modelId: "org/sharded",
    hubUrl: "https://example.test",
    fetchImpl: shardedFetch,
  });
  assert.equal(shardedRes.status, "available");
  assert.equal(shardedRes.storageBytes, 32);
});
