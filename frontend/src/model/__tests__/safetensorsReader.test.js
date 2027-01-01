import assert from "node:assert/strict";
import test from "node:test";

import { readLocalSafetensorsHeaders, readSafetensorsHeaders } from "../safetensorsReader.js";

/** 构造一个假 safetensors 文件字节：8 字节小端 u64 长度 + JSON（未显式给 data_offsets 时按 dtype 自动补全）。 */
function fakeSafetensorsBytes(headerObj) {
  const normalized = {};
  let cursor = 0;
  let explicitPayload = 0;
  for (const [key, val] of Object.entries(headerObj)) {
    if (key === "__metadata__" || !val || typeof val !== "object") {
      normalized[key] = val;
      continue;
    }
    if (Array.isArray(val.data_offsets)) {
      normalized[key] = val;
      explicitPayload = Math.max(explicitPayload, val.data_offsets[1] || 0);
    } else {
      const bits = /^(?:U|I|F|BF)(64|32|16|8|4)(?:_|$)/.exec(String(val.dtype || ""))?.[1] ?? 16;
      const elems = Array.isArray(val.shape) ? val.shape.reduce((a, b) => a * b, 1) : 0;
      const span = Math.ceil((elems * Number(bits)) / 8);
      normalized[key] = { ...val, data_offsets: [cursor, cursor + span] };
      cursor += span;
    }
  }
  const json = JSON.stringify(normalized);
  const bytes = new TextEncoder().encode(json);
  const len = new Uint8Array(8);
  let n = BigInt(bytes.length);
  for (let i = 0; i < 8; i++) {
    len[i] = Number(n & 0xffn);
    n >>= 8n;
  }
  const payloadLen = explicitPayload > 0 ? 0 : cursor;
  // Cap huge synthetic tensors (e.g. 32000x1024) in mock range tests that don't expose Content-Range;
  // small local Files get full payload bytes so file.size matches data_offsets.
  const allocPayload = payloadLen <= 1_000_000 ? payloadLen : 0;
  const out = new Uint8Array(8 + bytes.length + allocPayload);
  out.set(len, 0);
  out.set(bytes, 8);
  return out;
}

/** 构造 mock fetch：按 URL 路由返回假文件/JSON。 */
function mockFetch({ files = {}, index = null, base }) {
  return async (url, opts = {}) => {
    const u = new URL(url);
    const path = u.pathname;
    const range = opts.headers?.Range;
    if (path.endsWith("model.safetensors.index.json")) {
      if (index === null) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0), json: async () => null };
      return { ok: true, status: 200, json: async () => index };
    }
    const name = path.split("/").pop();
    const file = files[name];
    if (!file) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
    if (range) {
      const [, spec] = range.split("=");
      const [start, end] = spec.split("-").map(Number);
      return {
        ok: true,
        status: 206,
        arrayBuffer: async () => file.slice(start, end + 1).buffer,
      };
    }
    return { ok: true, status: 200, arrayBuffer: async () => file.buffer };
  };
}

test("单文件：读 header 结构、逐 dtype 参数量、总参数量", async () => {
  const header = {
    "model.embed_tokens.weight": { dtype: "BF16", shape: [32000, 1024] },
    "model.layers.0.mlp.gate_proj.weight": { dtype: "BF16", shape: [4096, 1024] },
    "model.layers.0.mlp.gate_proj.qweight": { dtype: "I32", shape: [1024, 1024] },
    "__metadata__": { total_parameters: "1" },
  };
  const file = fakeSafetensorsBytes(header);
  const fetchImpl = mockFetch({ files: { "model.safetensors": file }, base: "" });

  const result = await readSafetensorsHeaders({
    modelId: "Qwen/Qwen2.5-0.5B",
    revision: "master",
    hubUrl: "https://www.modelscope.cn",
    resolvePrefix: "/models",
    fetchImpl,
  });

  // __metadata__ 被排除
  assert.equal(result.tensors.length, 3);
  assert.equal(result.parameterCount.BF16, 32000 * 1024 + 4096 * 1024);
  assert.equal(result.parameterCount.I32, 1024 * 1024);
  assert.equal(result.parameterTotal, 32000 * 1024 + 4096 * 1024 + 1024 * 1024);
  const gate = result.tensors.find((t) => t.name.endsWith("gate_proj.qweight"));
  assert.deepEqual(gate.shape, [1024, 1024]);
});

test("分片：按 index 读多个 shard 并合并", async () => {
  const shard0 = fakeSafetensorsBytes({
    "model.embed_tokens.weight": { dtype: "BF16", shape: [32000, 1024] },
  });
  const shard1 = fakeSafetensorsBytes({
    "model.layers.0.mlp.gate_proj.weight": { dtype: "BF16", shape: [4096, 1024] },
  });
  const index = {
    weight_map: {
      "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
      "model.layers.0.mlp.gate_proj.weight": "model-00002-of-00002.safetensors",
    },
  };
  const fetchImpl = mockFetch({
    files: {
      "model-00001-of-00002.safetensors": shard0,
      "model-00002-of-00002.safetensors": shard1,
    },
    index,
  });

  const result = await readSafetensorsHeaders({
    modelId: "x/y",
    revision: "main",
    hubUrl: "https://huggingface.co",
    resolvePrefix: "",
    fetchImpl,
  });
  assert.equal(result.tensors.length, 2);
  assert.equal(result.parameterTotal, 32000 * 1024 + 4096 * 1024);
});

test("header 长度字段不足 8 字节时报错", async () => {
  const fetchImpl = async (_url, opts = {}) => {
    if (!opts.headers?.Range) return { ok: false, status: 404 };
    return {
      ok: true,
      status: 206,
      arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
    };
  };
  await assert.rejects(
    () =>
      readSafetensorsHeaders({
        modelId: "x/y",
        revision: "main",
        hubUrl: "https://huggingface.co",
        resolvePrefix: "",
        fetchImpl,
      }),
    /range response is truncated/,
  );
});

test("Range 不被支持时拒绝读取完整权重响应", async () => {
  let arrayBufferCalled = false;
  let bodyCancelled = false;
  const fetchImpl = async (url, opts = {}) => {
    const range = opts.headers?.Range;
    if (range) return {
      ok: true,
      status: 200,
      body: { cancel: async () => { bodyCancelled = true; } },
      arrayBuffer: async () => { arrayBufferCalled = true; return new ArrayBuffer(0); },
    };
    return { ok: false, status: 404 };
  };
  await assert.rejects(
    () => readSafetensorsHeaders({ modelId: "x/y", fetchImpl }),
    /does not support byte ranges/,
  );
  assert.equal(arrayBufferCalled, false);
  assert.equal(bodyCancelled, true);
});

test("拒绝超过成熟库上限的 safetensors header", async () => {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setBigUint64(0, 25_000_001n, true);
  const fetchImpl = async (url, opts = {}) => {
    if (!opts.headers?.Range) return { ok: false, status: 404 };
    return { ok: true, status: 206, arrayBuffer: async () => bytes.buffer };
  };
  await assert.rejects(
    () => readSafetensorsHeaders({ modelId: "x/y", fetchImpl }),
    /exceeds 25000000 bytes/,
  );
});

test("浏览器本地目录：按 safetensors index 读取分片 header", async () => {
  const shard0 = fakeSafetensorsBytes({ "model.embed.weight": { dtype: "BF16", shape: [4, 8] } });
  const shard1 = fakeSafetensorsBytes({ "model.lm_head.weight": { dtype: "F32", shape: [8, 2] } });
  const makeFile = (name, bytes) => ({ name, text: async () => "", slice: (start, end) => ({ arrayBuffer: async () => bytes.slice(start, end).buffer }) });
  const index = { weight_map: { "model.embed.weight": "model-00001-of-00002.safetensors", "model.lm_head.weight": "model-00002-of-00002.safetensors" } };
  const indexFile = { name: "model.safetensors.index.json", text: async () => JSON.stringify(index) };
  const result = await readLocalSafetensorsHeaders([
    indexFile,
    makeFile("model-00001-of-00002.safetensors", shard0),
    makeFile("model-00002-of-00002.safetensors", shard1),
  ]);
  assert.equal(result.tensors.length, 2);
  assert.equal(result.parameterCount.BF16, 32);
  assert.equal(result.parameterCount.F32, 16);
  assert.equal(result.parameterTotal, 48);
});


test("range reader discards any payload beyond the requested header bytes", async () => {
  const file = fakeSafetensorsBytes({ weight: { dtype: "BF16", shape: [2, 4] } });
  let cancelled = 0;
  const fetchImpl = async (_url, options) => {
    if (!options.headers?.Range) return new Response(null, { status: 404 });
    const start = Number(options.headers.Range.match(/bytes=(\d+)/)[1]);
    return new Response(new ReadableStream({
      start(controller) { controller.enqueue(file.slice(start)); },
      cancel() { cancelled += 1; },
    }), { status: 206 });
  };
  const result = await readSafetensorsHeaders({ modelId: "org/model", fetchImpl });
  assert.equal(result.parameterTotal, 8);
  assert.equal(cancelled, 2);
});

function makeLocalFile(name, bytes, webkitRelativePath = "") {
  return {
    name,
    webkitRelativePath,
    text: async () => new TextDecoder().decode(bytes),
    slice: (start, end) => ({
      arrayBuffer: async () => bytes.slice(start, end).buffer,
    }),
  };
}

function makeLocalJsonFile(name, objOrText, webkitRelativePath = "") {
  const text = typeof objOrText === "string" ? objOrText : JSON.stringify(objOrText);
  return {
    name,
    webkitRelativePath,
    text: async () => text,
    slice: () => ({ arrayBuffer: async () => new ArrayBuffer(0) }),
  };
}

test("local directory: complete 2-shard indexed checkpoint returns available and exact parameterTotal", async () => {
  const shardA = fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } });
  const shardB = fakeSafetensorsBytes({ b: { dtype: "F16", shape: [90] } });
  const index = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  });
  const result = await readLocalSafetensorsHeaders([
    index,
    makeLocalFile("model-a.safetensors", shardA),
    makeLocalFile("model-b.safetensors", shardB),
  ]);
  assert.equal(result.status, "available");
  assert.equal(result.parameterTotal, 100);
  assert.deepEqual(result.parameterCount, { F16: 100 });
});

test("local directory: missing shard returns partial (not available) with explicit reason", async () => {
  const shardA = fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } });
  const shardB = fakeSafetensorsBytes({ b: { dtype: "F16", shape: [90] } });
  const index = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  });
  const missingB = await readLocalSafetensorsHeaders([index, makeLocalFile("model-a.safetensors", shardA)]);
  assert.notEqual(missingB.status, "available");
  assert.equal(missingB.status, "partial");
  assert.equal(missingB.parameterTotal, null);
  assert.match(missingB.error, /model-b\.safetensors/);
  assert.deepEqual(missingB.diagnostic.missingShards, ["model-b.safetensors"]);

  const missingA = await readLocalSafetensorsHeaders([index, makeLocalFile("model-b.safetensors", shardB)]);
  assert.notEqual(missingA.status, "available");
  assert.equal(missingA.status, "partial");
  assert.equal(missingA.parameterTotal, null);
  assert.match(missingA.error, /model-a\.safetensors/);
  assert.deepEqual(missingA.diagnostic.missingShards, ["model-a.safetensors"]);
});

test("local directory: duplicate shard [a, a, b] is rejected with duplicate reason", async () => {
  const shardA = fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } });
  const shardB = fakeSafetensorsBytes({ b: { dtype: "F16", shape: [90] } });
  const index = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  });
  const result = await readLocalSafetensorsHeaders([
    index,
    makeLocalFile("model-a.safetensors", shardA),
    makeLocalFile("model-a.safetensors", shardA),
    makeLocalFile("model-b.safetensors", shardB),
  ]);
  assert.notEqual(result.status, "available");
  assert.equal(result.parameterTotal, null);
  assert.match(result.error, /Duplicate.*model-a\.safetensors/i);
  assert.deepEqual(result.diagnostic.duplicateShards, ["model-a.safetensors"]);
});

test("local directory: malformed or empty model.safetensors.index.json does not fall back to available", async () => {
  const shardA = fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } });
  for (const badIndex of [
    "{not-valid-json",
    {},
    { weight_map: {} },
    { weight_map: [] },
    { weight_map: { a: "../outside.safetensors" } },
  ]) {
    const result = await readLocalSafetensorsHeaders([
      makeLocalJsonFile("model.safetensors.index.json", badIndex),
      makeLocalFile("model-a.safetensors", shardA),
    ]);
    assert.notEqual(result.status, "available");
    assert.equal(result.parameterTotal, null);
    assert.ok(result.error);
  }
});

test("local directory: tensor missing from shard header or wrong shard ownership is rejected", async () => {
  const shardA = fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } });
  const shardBWrong = fakeSafetensorsBytes({ other: { dtype: "F16", shape: [90] } });
  const index = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  });
  const missingTensor = await readLocalSafetensorsHeaders([
    index,
    makeLocalFile("model-a.safetensors", shardA),
    makeLocalFile("model-b.safetensors", shardBWrong),
  ]);
  assert.notEqual(missingTensor.status, "available");
  assert.equal(missingTensor.parameterTotal, null);
  assert.match(missingTensor.error, /Tensor "b".*missing from shard header/);

  // Tensor present in shard A when index assigns it to shard B
  const shardAMisassigned = fakeSafetensorsBytes({
    a: { dtype: "F16", shape: [10] },
    b: { dtype: "F16", shape: [90] },
  });
  const shardB = fakeSafetensorsBytes({ b: { dtype: "F16", shape: [90] } });
  const wrongOwner = await readLocalSafetensorsHeaders([
    index,
    makeLocalFile("model-a.safetensors", shardAMisassigned),
    makeLocalFile("model-b.safetensors", shardB),
  ]);
  assert.notEqual(wrongOwner.status, "available");
  assert.equal(wrongOwner.parameterTotal, null);
  assert.match(wrongOwner.error, /assigns it to "model-b\.safetensors"/);
});

test("local directory: duplicate tensor names across shards are rejected", async () => {
  const shardA = fakeSafetensorsBytes({
    a: { dtype: "F16", shape: [10] },
    shared: { dtype: "F16", shape: [5] },
  });
  const shardB = fakeSafetensorsBytes({
    b: { dtype: "F16", shape: [90] },
    shared: { dtype: "F16", shape: [5] },
  });
  const index = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: {
      a: "model-a.safetensors",
      b: "model-b.safetensors",
      shared: "model-a.safetensors",
    },
  });
  const result = await readLocalSafetensorsHeaders([
    index,
    makeLocalFile("model-a.safetensors", shardA),
    makeLocalFile("model-b.safetensors", shardB),
  ]);
  assert.notEqual(result.status, "available");
  assert.equal(result.parameterTotal, null);
  assert.match(result.error, /Duplicate tensor "shared"/);
});

test("local directory: valid single-file checkpoint without index succeeds, ambiguous/duplicate rejected", async () => {
  const single = fakeSafetensorsBytes({ "model.weight": { dtype: "BF16", shape: [4, 5] } });
  const okModel = await readLocalSafetensorsHeaders([makeLocalFile("model.safetensors", single)]);
  assert.equal(okModel.status, "available");
  assert.equal(okModel.parameterTotal, 20);

  const okPytorch = await readLocalSafetensorsHeaders([makeLocalFile("pytorch_model.safetensors", single)]);
  assert.equal(okPytorch.status, "available");
  assert.equal(okPytorch.parameterTotal, 20);

  const dupSingle = await readLocalSafetensorsHeaders([
    makeLocalFile("model.safetensors", single),
    makeLocalFile("model.safetensors", single),
  ]);
  assert.notEqual(dupSingle.status, "available");
  assert.match(dupSingle.error, /Duplicate/i);

  const ambiguousMulti = await readLocalSafetensorsHeaders([
    makeLocalFile("model-00001-of-00002.safetensors", single),
    makeLocalFile("model-00002-of-00002.safetensors", single),
  ]);
  assert.notEqual(ambiguousMulti.status, "available");
  assert.match(ambiguousMulti.error, /Multiple safetensors files without model\.safetensors\.index\.json/);

  const orphanShard = await readLocalSafetensorsHeaders([
    makeLocalFile("model-00001-of-00002.safetensors", single),
  ]);
  assert.notEqual(orphanShard.status, "available");
  assert.match(orphanShard.error, /Missing model\.safetensors\.index\.json/);
});

test("local directory: nested directories only match shards in config directory", async () => {
  const rootConfig = makeLocalJsonFile("config.json", { model_type: "qwen3" }, "my-model/config.json");
  const subConfig = makeLocalJsonFile("config.json", { model_type: "qwen3" }, "my-model/sub/config.json");
  const rootIndex = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { a: "model-a.safetensors", b: "model-b.safetensors" },
  }, "my-model/model.safetensors.index.json");
  const subIndex = makeLocalJsonFile("model.safetensors.index.json", {
    weight_map: { x: "model-a.safetensors" },
  }, "my-model/sub/model.safetensors.index.json");
  const shardA = makeLocalFile("model-a.safetensors", fakeSafetensorsBytes({ a: { dtype: "F16", shape: [10] } }), "my-model/model-a.safetensors");
  const shardB = makeLocalFile("model-b.safetensors", fakeSafetensorsBytes({ b: { dtype: "F16", shape: [90] } }), "my-model/model-b.safetensors");
  const subShardA = makeLocalFile("model-a.safetensors", fakeSafetensorsBytes({ x: { dtype: "F16", shape: [999] } }), "my-model/sub/model-a.safetensors");
  const subShardB = makeLocalFile("model-b.safetensors", fakeSafetensorsBytes({ b: { dtype: "F16", shape: [999] } }), "my-model/sub/model-b.safetensors");

  // Complete root shards ignore same-named subdirectory files
  const complete = await readLocalSafetensorsHeaders([
    rootConfig, subConfig, rootIndex, subIndex, shardA, shardB, subShardA, subShardB,
  ]);
  assert.equal(complete.status, "available");
  assert.equal(complete.parameterTotal, 100);

  // Missing root shard B must NOT be satisfied by sub/model-b.safetensors
  const missingRootB = await readLocalSafetensorsHeaders([
    rootConfig, subConfig, rootIndex, subIndex, shardA, subShardA, subShardB,
  ]);
  assert.equal(missingRootB.status, "partial");
  assert.equal(missingRootB.parameterTotal, null);
  assert.deepEqual(missingRootB.diagnostic.missingShards, ["model-b.safetensors"]);
});

test("local directory: AbortSignal cancellation before and mid-read rejects with AbortError", async () => {
  const preAborted = new AbortController();
  preAborted.abort();
  await assert.rejects(
    () => readLocalSafetensorsHeaders([makeLocalFile("model.safetensors", new Uint8Array(8))], { signal: preAborted.signal }),
    { name: "AbortError" },
  );

  const midController = new AbortController();
  const slowFile = {
    name: "model.safetensors",
    webkitRelativePath: "",
    text: async () => "",
    slice: () => ({
      arrayBuffer: () => new Promise(() => {}),
    }),
  };
  const promise = readLocalSafetensorsHeaders([slowFile], { signal: midController.signal });
  midController.abort();
  await assert.rejects(promise, { name: "AbortError" });
});

test("reject truncated, overlapping, unsafe and shape-inconsistent payloads", async () => {
  const tensor = { dtype: "BF16", shape: [4, 4], data_offsets: [0, 32] };
  const load = (header, size = 32) => readLocalSafetensorsHeaders([
    new File([fakeSafetensorsBytes(header), new Uint8Array(size)], "model.safetensors"),
  ]);
  assert.equal((await load({ x: tensor })).status, "available");
  assert.equal((await load({ x: tensor }, 31)).status, "unavailable");
  assert.equal((await load({ x: tensor, y: tensor })).status, "unavailable");
  for (const end of [1, 2 ** 53]) {
    assert.equal((await load({ x: { ...tensor, data_offsets: [0, end] } })).status, "unavailable");
  }
});

test("indexed headers with comparable physical lengths must agree with total_size", async () => {
  const data = new File([fakeSafetensorsBytes({ w: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }),
    new Uint8Array(4)], "a.safetensors");
  const index = new File([JSON.stringify({ metadata: { total_size: 8 }, weight_map: { w: "a.safetensors" } })],
    "model.safetensors.index.json");
  const result = await readLocalSafetensorsHeaders([data, index]);
  assert.equal(result.diagnostic.reason, "size-mismatch");
});
