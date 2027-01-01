#!/usr/bin/env node
// fetch-header-truth.mjs —— 一次性把 safetensors header 的 parameterTotal 存成 sidecar。
//
// 对照：@huggingface/hub parseSafetensorsMetadata（principles §4.1，禁止手写换算）。
// 只 range-read header（名 / dtype / shape），不下载权重数据区。
// 产物只存总量、dtype 分桶、mtp_tensor_count（扫 name：mtp.{i} / 越界 layers.{n}，
// 对标 vLLM load_weights），不落逐张量表（K3 量级 59.7MB）。
//
// 用法：
//   node scripts/fetch-header-truth.mjs --model=Qwen/Qwen3.5-0.8B
//   node scripts/fetch-header-truth.mjs              # catalog 全量，跳过 Kimi-K3
//   node scripts/fetch-header-truth.mjs --overwrite
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { fetchCheckpointTruth } from "../frontend/src/model/checkpointTruth.js";
import { mtpTensorCount } from "../frontend/src/model/checkpointTensors.js";
import { readSafetensorsHeaders } from "../frontend/src/model/safetensorsReader.js";
import { buildSkeleton } from "../frontend/src/structure/truth/skeleton.js";
import {
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  quantizationConfigOf,
} from "../frontend/src/cost/quantBytes.js";
import { firstNumber, LAYER_KEYS } from "../frontend/src/structure/config/normalize.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SKIP = new Set(["moonshotai/Kimi-K3"]);
const overwrite = process.argv.includes("--overwrite");
const only = process.argv.find((arg) => arg.startsWith("--model="))?.slice("--model=".length);
const concurrency = Math.max(1, Number(process.env.HEADER_TRUTH_CONCURRENCY || 3));
const endpointTimeoutMs = Math.max(5000, Number(process.env.HEADER_TRUTH_TIMEOUT_MS || 25000));

const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models", "catalog.json"), "utf8"));
const entries = (catalog.models || []).filter((entry) => !only || entry.model_id === only);

// 本机 HF 直连不通（实测 fetch failed），优先 ModelScope / hf-mirror。
const ENDPOINTS = [
  { name: "modelscope", hubUrl: "https://www.modelscope.cn", revision: "master", resolvePrefix: "/models" },
  { name: "hf-mirror", hubUrl: "https://hf-mirror.com", revision: "main", resolvePrefix: "" },
  { name: "huggingface", hubUrl: "https://huggingface.co", revision: "main", resolvePrefix: "" },
];

function fetchWithTimeout(url, opts = {}) {
  return fetch(url, { ...opts, signal: AbortSignal.timeout(endpointTimeoutMs) });
}

async function fetchHeader(modelId) {
  let lastError = null;
  for (const endpoint of ENDPOINTS) {
    try {
      const truth = await fetchCheckpointTruth({
        modelId,
        revision: endpoint.revision,
        hubUrl: endpoint.hubUrl,
        resolvePrefix: endpoint.resolvePrefix,
        fetchImpl: fetchWithTimeout,
      });
      if (Number.isFinite(truth?.parameterTotal) && truth.parameterTotal > 0) {
        return { ...truth, endpoint: endpoint.name };
      }
      lastError = new Error(`${endpoint.name}: parameterTotal missing`);
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error("all header endpoints failed");
}

async function fetchPinnedHeader({ model_id: modelId, revision }) {
  const indexUrl = `https://huggingface.co/${modelId}/resolve/${revision}/model.safetensors.index.json`;
  const response = await fetchWithTimeout(indexUrl);
  if (!response.ok) throw new Error(`checkpoint index HTTP ${response.status}`);
  const indexText = await response.text();
  const weightMap = JSON.parse(indexText).weight_map ?? {};
  const expectedNames = new Set(Object.keys(weightMap));
  if (expectedNames.size === 0) throw new Error("checkpoint index contains no tensors");
  const truth = await readSafetensorsHeaders({
    modelId,
    revision,
    fetchImpl: async (url, options) => {
      if (url === indexUrl) return new Response(indexText);
      const res = await fetchWithTimeout(url, options);
      const requested = options.headers.Range.slice("bytes=".length);
      const returned = res.headers.get("content-range");
      if (res.status !== 206 || !returned?.startsWith(`bytes ${requested}/`)) {
        await res.body?.cancel();
        throw new Error(`unexpected checkpoint range response: ${res.status} ${returned}`);
      }
      return res;
    },
  });
  for (const { name } of truth.tensors) {
    if (!expectedNames.delete(name)) throw new Error(`unexpected checkpoint tensor: ${name}`);
  }
  if (expectedNames.size) throw new Error(`${expectedNames.size} indexed checkpoint tensors are missing`);
  return {
    ...truth,
    source: indexUrl,
    revision,
    method: "range-verified",
    shard_count: new Set(Object.values(weightMap)).size,
  };
}

if (only && entries.length === 0) {
  entries.push({ model_id: only, config_path: `${only}/config.json` });
}

const writeSkeleton = process.argv.includes("--skeleton");

async function sidecarPath(entry) {
  const dir = path.join(repoRoot, "models", path.dirname(entry.config_path));
  const skeletonFile = path.join(dir, "skeleton-truth.json");
  if (entry.structure_mode === "checkpoint-skeleton" || writeSkeleton || await exists(skeletonFile)) {
    return skeletonFile;
  }
  return path.join(dir, "header-truth.json");
}

async function exists(filePath) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

const report = { wrote: [], skipped: [], failed: [] };

async function processEntry(entry) {
  const modelId = entry.model_id;
  if (SKIP.has(modelId)) {
    report.skipped.push({ model_id: modelId, reason: "kimi-k3-no-dump" });
    console.log(`· ${modelId} skipped (kimi-k3-no-dump)`);
    return;
  }
  const dest = await sidecarPath(entry);
  const keepSkeleton = dest.endsWith("skeleton-truth.json");
  if (!overwrite && await exists(dest)) {
    report.skipped.push({ model_id: modelId, reason: "exists" });
    console.log(`· ${modelId} skipped (exists)`);
    return;
  }
  try {
    const truth = entry.revision ? await fetchPinnedHeader(entry) : await fetchHeader(modelId);
    const checkpointOnly = entry.structure_mode === "checkpoint-skeleton";
    let hiddenLayers;
    let config;
    try {
      config = JSON.parse(await fs.readFile(path.join(repoRoot, "models", entry.config_path), "utf8"));
      hiddenLayers = firstNumber(config, LAYER_KEYS) ?? firstNumber(config.text_config, LAYER_KEYS);
    } catch {
      hiddenLayers = undefined;
    }
    const quant = quantizationConfigOf(config);
    const logicalRoleSummary = logicalParameterSummaryFromTensors(truth.tensors, quant);
    const logicalParameterTotal = logicalParameterTotalFromHeader(truth, quant, { roleSummary: logicalRoleSummary });
    const payload = {
      generated: entry.revision
        ? "Pinned safetensors headers verified against the published shard index"
        : "safetensors header (fetch-header-truth)",
      source: truth.source ?? `https://huggingface.co/${modelId}/`,
      revision: truth.revision,
      endpoint: truth.endpoint,
      method: truth.method || "hub",
      tensor_count: Array.isArray(truth.tensors) ? truth.tensors.length : null,
      shard_count: truth.shard_count,
      mtp_tensor_count: mtpTensorCount(truth.tensors, { hiddenLayers }),
      parameterTotal: truth.parameterTotal,
      parameterCount: truth.parameterCount || null,
      ...(Number.isFinite(truth.storageBytes) ? { storageBytes: truth.storageBytes } : {}),
      logicalParameterTotal,
      logicalParameterCount: logicalRoleSummary?.logicalParameterCount || null,
      ...(entry.revision
        ? { parameterTotalKind: logicalParameterTotal !== truth.parameterTotal ? "storage-elements" : "logical-elements" }
        : { logicalParameterSource: logicalRoleSummary
          ? "tensor-role"
          : (quant ? "dtype-fallback" : "storage-equals-logical") }),
      ...(keepSkeleton ? { skeleton: buildSkeleton(truth.tensors) } : {}),
    };
    await fs.mkdir(path.dirname(dest), { recursive: true });
    await fs.writeFile(dest, `${JSON.stringify(payload, null, keepSkeleton ? undefined : 2)}\n`);
    report.wrote.push({
      model_id: modelId,
      parameterTotal: payload.parameterTotal,
      tensor_count: payload.tensor_count,
      mtp_tensor_count: payload.mtp_tensor_count,
      method: payload.method,
    });
    console.log(`✓ ${modelId}  parameterTotal=${payload.parameterTotal.toLocaleString("en-US")}  tensors=${payload.tensor_count}  mtp=${payload.mtp_tensor_count}  method=${payload.method}  via=${payload.endpoint ?? "huggingface"}`);
  } catch (error) {
    report.failed.push({ model_id: modelId, error: error.message });
    console.log(`✗ ${modelId}: ${error.message}`);
  }
}

async function runPool(items, limit, worker) {
  let cursor = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (cursor < items.length) {
      const index = cursor;
      cursor += 1;
      await worker(items[index]);
    }
  });
  await Promise.all(workers);
}

await runPool(entries, concurrency, processEntry);

console.log(JSON.stringify({
  wrote: report.wrote.length,
  skipped: report.skipped.length,
  failed: report.failed.length,
  failed_ids: report.failed.map((row) => row.model_id),
}, null, 2));
if (report.failed.length && !report.wrote.length) process.exit(1);
