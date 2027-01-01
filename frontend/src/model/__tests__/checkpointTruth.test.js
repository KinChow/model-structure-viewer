import assert from "node:assert/strict";
import test from "node:test";

import { fetchCheckpointTruth } from "../checkpointTruth.js";

function encodeSafetensors(headerObj, payloadBytes = 64) {
  const json = JSON.stringify(headerObj);
  const headerBytes = new TextEncoder().encode(json);
  const len = new Uint8Array(8);
  new DataView(len.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  const out = new Uint8Array(8 + headerBytes.length + payloadBytes);
  out.set(len, 0);
  out.set(headerBytes, 8);
  return out;
}

function parseRange(rangeHeader, totalLength) {
  const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader || "");
  if (!match) return null;
  const start = Number(match[1]);
  const end = Math.min(Number(match[2]), totalLength - 1);
  return { start, end };
}

function createHubMockFetch({ files, exposeHeaders = true }) {
  return async (url, opts = {}) => {
    opts.signal?.throwIfAborted?.();
    const pathname = new URL(url).pathname;
    const method = (opts.method || "GET").toUpperCase();
    const range = opts.headers?.Range || opts.headers?.range;
    const filename = pathname.split("/").pop();
    const bytes = files[filename];
    if (!bytes) {
      return new Response(null, {
        status: 404,
        headers: pathname.includes("/resolve/") ? { "X-Error-Code": "EntryNotFound" } : {},
      });
    }
    if (method === "HEAD") {
      return new Response(null, { status: 200 });
    }
    if (range) {
      const { start, end } = parseRange(range, bytes.length);
      const slice = bytes.slice(start, end + 1);
      const headers = new Headers();
      if (exposeHeaders) {
        headers.set("Content-Range", `bytes ${start}-${end}/${bytes.length}`);
        headers.set("ETag", `"etag-${filename}"`);
      }
      return new Response(slice, { status: 206, headers });
    }
    return new Response(bytes, { status: 200 });
  };
}

test("fetchCheckpointTruth: Hub parseSafetensorsMetadata success path returns method hub", async () => {
  const modelBytes = encodeSafetensors({
    "model.embed_tokens.weight": { dtype: "BF16", shape: [16, 8], data_offsets: [0, 256] },
    "lm_head.weight": { dtype: "F16", shape: [8, 4], data_offsets: [256, 320] },
    "__metadata__": { format: "pt" },
  }, 320);
  const configBytes = new TextEncoder().encode(JSON.stringify({ model_type: "qwen3" }));
  const fetchImpl = createHubMockFetch({
    files: { "config.json": configBytes, "model.safetensors": modelBytes },
    exposeHeaders: true,
  });

  const truth = await fetchCheckpointTruth({
    modelId: "org/test-model",
    revision: "main",
    hubUrl: "https://huggingface.co",
    fetchImpl,
  });
  assert.equal(truth.method, "hub");
  assert.equal(truth.tensors.length, 2);
  assert.deepEqual(truth.parameterCount, { BF16: 128, F16: 32 });
  assert.equal(truth.parameterTotal, 160);
});

test("fetchCheckpointTruth: falls back to manual readSafetensorsHeaders when Hub path throws (e.g. missing CORS expose headers)", async () => {
  const modelBytes = encodeSafetensors({
    "model.embed_tokens.weight": { dtype: "BF16", shape: [32, 8], data_offsets: [0, 512] },
  }, 512);
  const fetchImpl = createHubMockFetch({
    files: { "model.safetensors": modelBytes },
    exposeHeaders: false,
  });

  const truth = await fetchCheckpointTruth({
    modelId: "org/test-model",
    revision: "master",
    hubUrl: "https://www.modelscope.cn",
    resolvePrefix: "/models",
    fetchImpl,
  });
  assert.equal(truth.method, "manual");
  assert.equal(truth.tensors.length, 1);
  assert.deepEqual(truth.parameterCount, { BF16: 256 });
  assert.equal(truth.parameterTotal, 256);
});

test("fetchCheckpointTruth: AbortSignal before and during fetch rejects with AbortError without manual fallback", async () => {
  const preAborted = new AbortController();
  preAborted.abort();
  let fetchCalled = false;
  await assert.rejects(
    () => fetchCheckpointTruth({
      modelId: "org/test-model",
      fetchImpl: async () => {
        fetchCalled = true;
        return new Response(null, { status: 404 });
      },
      signal: preAborted.signal,
    }),
    { name: "AbortError" },
  );
  assert.equal(fetchCalled, false);

  const midController = new AbortController();
  const urls = [];
  const fetchImpl = (url, opts = {}) => {
    urls.push(url);
    return new Promise((_, reject) => {
      if (opts.signal?.aborted) {
        reject(opts.signal.reason ?? new DOMException("Aborted", "AbortError"));
        return;
      }
      opts.signal?.addEventListener("abort", () => {
        reject(opts.signal.reason ?? new DOMException("Aborted", "AbortError"));
      }, { once: true });
    });
  };
  const promise = fetchCheckpointTruth({
    modelId: "org/test-model",
    hubUrl: "https://huggingface.co",
    fetchImpl,
    signal: midController.signal,
  });
  setTimeout(() => midController.abort(), 5);
  await assert.rejects(promise, { name: "AbortError" });
  // Must not fall back to manual readSafetensorsHeaders after abort
  assert.equal(urls.some((u) => u.includes("model.safetensors.index.json")), false);
});

test("fetchCheckpointTruth: propagates error when both Hub and manual paths fail", async () => {
  const fetchImpl = async (url, opts = {}) => {
    if (opts.headers?.Range) {
      return new Response(null, { status: 500 });
    }
    return new Response(null, { status: 404 });
  };

  await assert.rejects(
    () => fetchCheckpointTruth({
      modelId: "org/missing",
      hubUrl: "https://huggingface.co",
      fetchImpl,
    }),
    /safetensors range HTTP 500/,
  );
});
