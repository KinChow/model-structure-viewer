// safetensorsReader.js —— 浏览器跨域安全的最小 safetensors header 读取器。
//
// 为什么需要（2026-09-04 实测）：@huggingface/hub 的 parseSafetensorsMetadata 会从响应头读取
// content-range / etag / x-linked-etag（见其 fileDownloadInfo），而 ModelScope CDN 的 206 响应
// 没有 Access-Control-Expose-Headers → 浏览器跨域时这些头读不到 → 库硬抛错。
// 本读取器只读响应体（header 的纯 JSON），跨域仅需 Access-Control-Allow-Origin，不需要 expose-headers。
//
// 边界：这里只解析 header 结构（dtype/shape，格式即"8 字节小端 u64 长度 + 纯 JSON"，§11.5），
// 不做子字节量化的打包换算——parameterCount 按 Σnumel 计（未量化模型即精确值）。
// 模型级精确参数量优先走 parseSafetensorsMetadata（checkpointTruth.js 库优先）；本路径为浏览器降级。
// 完整性校验（重复张量、缺片、分片归属不一致、畸形 index）与本地目录路径共享 safetensorsIntegrity.js。

import { normalizeModelId } from "../api/hf.js";
import {
  createShardHeaderAccumulator,
  integrityFailure,
  normalizeRelativePath,
  validateUnindexedShardHeaders,
  validateWeightMapIndex,
} from "./safetensorsIntegrity.js";

// 与 @huggingface/hub parseSafetensorsMetadata 保持相同上限，避免畸形文件
// 诱导浏览器申请无界内存。
const MAX_HEADER_LENGTH = 25_000_000;
const DEFAULT_REMOTE_CONCURRENCY = 6;
const SINGLE_FILE_NAMES = new Set(["model.safetensors", "pytorch_model.safetensors"]);

async function mapWithConcurrency(items, concurrency, fn, signal) {
  const limit = Math.max(1, Math.min(concurrency || DEFAULT_REMOTE_CONCURRENCY, items.length || 1));
  const results = new Array(items.length);
  let nextIndex = 0;

  async function worker() {
    while (true) {
      signal?.throwIfAborted();
      const index = nextIndex++;
      if (index >= items.length) return;
      results[index] = await fn(items[index], index);
    }
  }

  await Promise.all(Array.from({ length: limit }, () => worker()));
  return results;
}

/**
 * 读取模型 repo 的全部 safetensors header，经共享完整性校验后归一化为
 * {status, tensors, parameterCount, parameterTotal, error, diagnostic}。
 * @param {{modelId: string, revision?: string, hubUrl?: string, resolvePrefix?: string, fetchImpl?: typeof fetch, maxConcurrency?: number, signal?: AbortSignal}} params
 */
export async function readSafetensorsHeaders({
  modelId,
  revision = "main",
  hubUrl = "https://huggingface.co",
  resolvePrefix = "",
  fetchImpl = fetch,
  maxConcurrency = DEFAULT_REMOTE_CONCURRENCY,
  signal,
}) {
  signal?.throwIfAborted();
  const normalizedModelId = normalizeModelId(modelId, resolvePrefix === "/models" ? "modelscope" : "huggingface");
  const base = `${hubUrl}${resolvePrefix}/${normalizedModelId}/resolve/${encodeURIComponent(revision)}`;

  // 分片 index 存在 → 按 index 的 shard 读并做完整分片校验；
  // 仅当远端明确确认无 index（HTTP 404/410）时才降级到单文件 model.safetensors；
  // 503/500/网络异常/取消不得静默降级，必须保留上游错误。
  const indexUrl = `${base}/model.safetensors.index.json`;
  let indexPlan = null;
  const indexRes = await fetchImpl(indexUrl, { signal });
  signal?.throwIfAborted();

  if (indexRes?.ok && indexRes.status === 200 && typeof indexRes.json === "function") {
    let index;
    try {
      index = await indexRes.json();
    } catch (error) {
      signal?.throwIfAborted();
      return integrityFailure(
        "unavailable",
        `Malformed model.safetensors.index.json: ${error.message}`,
        { reason: "malformed-index", detail: error.message },
      );
    }
    const validatedIndex = validateWeightMapIndex(index);
    if (validatedIndex.failure) return validatedIndex.failure;
    indexPlan = validatedIndex;
  } else if (indexRes?.status !== 404 && indexRes?.status !== 410) {
    throw new Error(`safetensors index HTTP ${indexRes?.status ?? "unknown"}`);
  }

  if (indexPlan) {
    // 逐片校验并在归并后立即释放原始 header JSON，避免并发分片在内存末尾叠加原始头副本。
    const accumulator = createShardHeaderAccumulator({
      expectedTensorsByShard: indexPlan.expectedTensorsByShard,
      expectedOwnerByTensor: indexPlan.expectedOwnerByTensor,
      expectedBytes: indexPlan.expectedBytes,
      requireOffsets: true,
    });
    let firstIntegrityFailure = null;
    const outcomes = await mapWithConcurrency(
      indexPlan.shardPaths,
      maxConcurrency,
      async (shardPath) => {
        try {
          const { header, payloadLength } = await readShardHeader(`${base}/${shardPath}`, fetchImpl, signal);
          if (!firstIntegrityFailure) {
            const step = accumulator.addShard(shardPath, header, { payloadLength });
            if (step.failure) firstIntegrityFailure = step.failure;
          }
          return { shardPath, error: null };
        } catch (error) {
          signal?.throwIfAborted();
          return { shardPath, error };
        }
      },
      signal,
    );
    signal?.throwIfAborted();

    const present = outcomes.filter((item) => item.error === null);
    const failed = outcomes.filter((item) => item.error !== null);
    if (failed.length > 0) {
      if (present.length === 0) {
        throw failed[0].error;
      }
      const missingShards = failed.map((item) => item.shardPath);
      return integrityFailure(
        "partial",
        `Failed to read remote safetensors shard(s): ${missingShards.join(", ")}`,
        {
          reason: "missing-shards",
          missingShards,
          presentShards: present.map((item) => item.shardPath),
          expectedShards: indexPlan.shardPaths,
          details: failed.map((item) => ({ shard: item.shardPath, error: item.error?.message || String(item.error) })),
        },
      );
    }

    if (firstIntegrityFailure) return firstIntegrityFailure;
    return accumulator.finish();
  }

  const singleShard = "model.safetensors";
  const { header, payloadLength } = await readShardHeader(`${base}/${singleShard}`, fetchImpl, signal);
  signal?.throwIfAborted();
  return validateUnindexedShardHeaders([{ shardPath: singleShard, header, payloadLength }], { requireOffsets: true });
}

/** Resolve config.json location and relative directory entries for local folder uploads. */
export function resolveLocalConfigContext(files = []) {
  const entries = [...(files || [])].map((file) => {
    const rawPath = file?.webkitRelativePath || file?.name || "";
    const relPath = normalizeRelativePath(rawPath);
    const parts = relPath ? relPath.split("/") : [];
    return {
      file,
      relPath,
      basename: parts.length > 0 ? parts[parts.length - 1] : "",
      depth: parts.length,
      hasWebkitRelativePath: Boolean(file?.webkitRelativePath),
    };
  });
  const configMatches = entries.filter((entry) => entry.basename === "config.json");
  if (configMatches.length > 0) {
    const minDepth = Math.min(...configMatches.map((entry) => entry.depth));
    const topConfigs = configMatches.filter((entry) => entry.depth === minDepth);
    if (topConfigs.length > 1) {
      return {
        configFile: null,
        configDir: null,
        error: "Multiple config.json files found in the selected model directory.",
        entries,
      };
    }
    const configEntry = topConfigs[0];
    const slash = configEntry.relPath.lastIndexOf("/");
    const configDir = slash >= 0 ? configEntry.relPath.slice(0, slash + 1) : "";
    return { configFile: configEntry.file, configDir, error: null, entries };
  }
  const indexMatches = entries.filter((entry) => entry.basename === "model.safetensors.index.json");
  if (indexMatches.length > 0) {
    const minDepth = Math.min(...indexMatches.map((entry) => entry.depth));
    const topIndexes = indexMatches.filter((entry) => entry.depth === minDepth);
    const first = topIndexes[0];
    const slash = first.relPath.lastIndexOf("/");
    const configDir = slash >= 0 ? first.relPath.slice(0, slash + 1) : "";
    return { configFile: null, configDir, error: null, entries };
  }
  if (entries.length > 0 && entries.every((entry) => entry.hasWebkitRelativePath && entry.depth >= 2)) {
    const firstSegs = new Set(entries.map((entry) => entry.relPath.split("/")[0]));
    if (firstSegs.size === 1) {
      return { configFile: null, configDir: `${[...firstSegs][0]}/`, error: null, entries };
    }
  }
  return { configFile: null, configDir: "", error: null, entries };
}

function normalizeBaseDir(baseDir) {
  if (!baseDir) return "";
  const clean = normalizeRelativePath(baseDir);
  return clean ? `${clean}/` : "";
}

/** Read local directory safetensors headers with strict shard & index integrity validation. */
export async function readLocalSafetensorsHeaders(files = [], { signal, baseDir } = {}) {
  signal?.throwIfAborted();
  const context = resolveLocalConfigContext(files);
  if (context.entries.length === 0) return null;

  const resolvedBaseDir = typeof baseDir === "string"
    ? normalizeBaseDir(baseDir)
    : context.configDir ?? "";

  const filesByLocalPath = new Map();
  for (const entry of context.entries) {
    if (!entry.relPath) continue;
    if (resolvedBaseDir && !entry.relPath.startsWith(resolvedBaseDir)) continue;
    const localPath = resolvedBaseDir ? entry.relPath.slice(resolvedBaseDir.length) : entry.relPath;
    if (!localPath) continue;
    const bucket = filesByLocalPath.get(localPath) || [];
    bucket.push(entry.file);
    filesByLocalPath.set(localPath, bucket);
  }

  const indexFiles = filesByLocalPath.get("model.safetensors.index.json") || [];
  if (indexFiles.length > 0) {
    if (indexFiles.length > 1) {
      return integrityFailure(
        "unavailable",
        "Duplicate model.safetensors.index.json files found in config directory",
        { reason: "duplicate-index", duplicateFiles: ["model.safetensors.index.json"] },
      );
    }

    let index;
    try {
      const indexText = await awaitWithAbort(indexFiles[0].text(), signal);
      signal?.throwIfAborted();
      index = JSON.parse(indexText);
    } catch (error) {
      signal?.throwIfAborted();
      return integrityFailure(
        "unavailable",
        `Malformed model.safetensors.index.json: ${error.message}`,
        { reason: "malformed-index", detail: error.message },
      );
    }

    const validatedIndex = validateWeightMapIndex(index);
    if (validatedIndex.failure) return validatedIndex.failure;

    const missingShards = [];
    const duplicateShards = [];
    const presentShards = [];
    for (const shardPath of validatedIndex.shardPaths) {
      const matches = filesByLocalPath.get(shardPath) || [];
      if (matches.length === 0) {
        missingShards.push(shardPath);
      } else if (matches.length > 1) {
        duplicateShards.push(shardPath);
      } else {
        presentShards.push({ shardPath, file: matches[0] });
      }
    }

    // Also detect duplicate .safetensors relative paths in config directory even if unreferenced.
    for (const [localPath, matches] of filesByLocalPath.entries()) {
      if (!localPath.includes("/") && /\.safetensors$/i.test(localPath) && matches.length > 1 && !duplicateShards.includes(localPath)) {
        duplicateShards.push(localPath);
      }
    }

    if (missingShards.length > 0 || duplicateShards.length > 0) {
      const reasons = [];
      if (duplicateShards.length > 0) reasons.push(`Duplicate safetensors shard(s): ${duplicateShards.join(", ")}`);
      if (missingShards.length > 0) reasons.push(`Missing safetensors shard(s): ${missingShards.join(", ")}`);
      const status = missingShards.length > 0 && duplicateShards.length === 0 && presentShards.length > 0
        ? "partial"
        : "unavailable";
      return integrityFailure(status, reasons.join("; "), {
        reason: duplicateShards.length > 0 ? "duplicate-shards" : "missing-shards",
        missingShards,
        duplicateShards,
        presentShards: presentShards.map((s) => s.shardPath),
        expectedShards: validatedIndex.shardPaths,
      });
    }

    // 逐片读取、校验并释放原始 header 对象，控制本地大模型的峰值内存。
    const accumulator = createShardHeaderAccumulator({
      expectedTensorsByShard: validatedIndex.expectedTensorsByShard,
      expectedOwnerByTensor: validatedIndex.expectedOwnerByTensor,
      expectedBytes: validatedIndex.expectedBytes,
      requireOffsets: true,
    });
    for (const { shardPath, file } of presentShards) {
      signal?.throwIfAborted();
      const loaded = await loadLocalShardHeader(file, shardPath, signal);
      if (loaded.failure) return loaded.failure;
      const step = accumulator.addShard(shardPath, loaded.header, { payloadLength: loaded.payloadLength });
      if (step.failure) return step.failure;
    }
    signal?.throwIfAborted();
    return accumulator.finish();
  }

  // No index file in config directory: only accept a single canonical weights file in config directory.
  const directSafetensors = [];
  for (const [localPath, matches] of filesByLocalPath.entries()) {
    if (!localPath.includes("/") && /\.safetensors$/i.test(localPath)) {
      for (const file of matches) {
        directSafetensors.push({ localPath, file });
      }
    }
  }
  if (directSafetensors.length === 0) return null;

  if (directSafetensors.length > 1) {
    const uniqueNames = [...new Set(directSafetensors.map((d) => d.localPath))];
    const isDuplicate = uniqueNames.length < directSafetensors.length;
    return integrityFailure(
      "unavailable",
      isDuplicate
        ? `Duplicate safetensors file(s) in config directory: ${uniqueNames.join(", ")}`
        : `Multiple safetensors files without model.safetensors.index.json: ${uniqueNames.join(", ")}`,
      {
        reason: isDuplicate ? "duplicate-shards" : "ambiguous-shards",
        files: directSafetensors.map((d) => d.localPath),
      },
    );
  }

  const [{ localPath, file }] = directSafetensors;
  if (!SINGLE_FILE_NAMES.has(localPath)) {
    return integrityFailure(
      "unavailable",
      `Missing model.safetensors.index.json for sharded or non-standard safetensors file: ${localPath}`,
      { reason: "ambiguous-shards", files: [localPath] },
    );
  }

  signal?.throwIfAborted();
  const loaded = await loadLocalShardHeader(file, localPath, signal);
  if (loaded.failure) return loaded.failure;
  return validateUnindexedShardHeaders(
    [{ shardPath: localPath, header: loaded.header, payloadLength: loaded.payloadLength }],
    { requireOffsets: true },
  );
}

async function loadLocalShardHeader(file, shardPath, signal) {
  try {
    const { header, payloadLength } = await readLocalShardHeader(file, signal);
    signal?.throwIfAborted();
    return { header, payloadLength };
  } catch (error) {
    signal?.throwIfAborted();
    return {
      failure: integrityFailure(
        "unavailable",
        `Failed to read safetensors shard "${shardPath}": ${error.message}`,
        { reason: "corrupt-shard-header", shard: shardPath, detail: error.message },
      ),
    };
  }
}

async function awaitWithAbort(promise, signal) {
  signal?.throwIfAborted();
  if (!signal) return promise;
  let onAbort;
  const abortPromise = new Promise((_, reject) => {
    onAbort = () => reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
  });
  try {
    return await Promise.race([promise, abortPromise]);
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
}

/** 读取单个分片：先取 8 字节 header 长度，再取该长度 JSON。 */
async function readShardHeader(shardUrl, fetchImpl, signal) {
  const lenBuf = await rangeBytes(fetchImpl, shardUrl, 0, 7, signal);
  const headerLen = readU64LE(lenBuf);
  const jsonBytes = await rangeBytes(fetchImpl, shardUrl, 8, 8 + headerLen - 1, signal);
  const header = JSON.parse(new TextDecoder().decode(jsonBytes));
  const payloadLength = Number.isFinite(lenBuf.fileLength) ? lenBuf.fileLength - 8 - headerLen : undefined;
  return { header, payloadLength };
}

async function readLocalShardHeader(file, signal) {
  signal?.throwIfAborted();
  const lenBuf = new Uint8Array(await awaitWithAbort(file.slice(0, 8).arrayBuffer(), signal));
  const headerLen = readU64LE(lenBuf);
  signal?.throwIfAborted();
  const jsonBytes = new Uint8Array(await awaitWithAbort(file.slice(8, 8 + headerLen).arrayBuffer(), signal));
  if (jsonBytes.length < headerLen) throw new Error("safetensors header is truncated");
  const header = JSON.parse(new TextDecoder().decode(jsonBytes));
  const payloadLength = Number.isFinite(file.size) ? file.size - 8 - headerLen : undefined;
  return { header, payloadLength };
}

async function rangeBytes(fetchImpl, url, start, end, signal) {
  signal?.throwIfAborted();
  const res = await fetchImpl(url, { headers: { Range: `bytes=${start}-${end}` }, signal });
  if (!res.ok) throw new Error(`safetensors range HTTP ${res.status}`);
  if (res.status !== 206) {
    await res.body?.cancel?.();
    throw new Error("safetensors server does not support byte ranges");
  }
  const length = end - start + 1;
  const fileLength = Number(res.headers?.get?.("content-range")?.split("/")[1]);
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    if (buf.length < length) throw new Error("safetensors range response is truncated");
    return Object.assign(buf.subarray(0, length), { fileLength });
  }
  const reader = res.body.getReader();
  const bytes = new Uint8Array(length);
  let offset = 0;
  try {
    while (offset < length) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      if (done) throw new Error("safetensors range response is truncated");
      const chunk = value.subarray(0, length - offset);
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    return Object.assign(bytes, { fileLength });
  } finally {
    void reader.cancel().catch(() => {});
  }
}

function readU64LE(buf) {
  if (buf.length < 8) throw new Error("safetensors header length too short");
  let n = 0n;
  for (let i = 7; i >= 0; i--) n = (n << 8n) | BigInt(buf[i]);
  if (n > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("safetensors header length is unsafe");
  const value = Number(n);
  validateHeaderLength(value);
  return value;
}

function validateHeaderLength(value) {
  if (!Number.isSafeInteger(value) || value <= 0) throw new Error("safetensors header length is invalid");
  if (value > MAX_HEADER_LENGTH) {
    throw new Error(`safetensors header exceeds ${MAX_HEADER_LENGTH} bytes`);
  }
}
