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

import { isTensorKey } from "./checkpointTensors.js";
import { normalizeModelId } from "../api/hf.js";

// 与 @huggingface/hub parseSafetensorsMetadata 保持相同上限，避免畸形文件
// 诱导浏览器申请无界内存。
const MAX_HEADER_LENGTH = 25_000_000;

/**
 * 读取模型 repo 的全部 safetensors header，归一化为 {tensors, parameterCount, parameterTotal}。
 * @param {{modelId: string, revision?: string, hubUrl?: string, resolvePrefix?: string, fetchImpl?: typeof fetch}} params
 */
export async function readSafetensorsHeaders({
  modelId,
  revision = "main",
  hubUrl = "https://huggingface.co",
  resolvePrefix = "",
  fetchImpl = fetch,
  signal,
}) {
  signal?.throwIfAborted();
  const normalizedModelId = normalizeModelId(modelId, resolvePrefix === "/models" ? "modelscope" : "huggingface");
  const base = `${hubUrl}${resolvePrefix}/${normalizedModelId}/resolve/${encodeURIComponent(revision)}`;

  // 分片 index 存在 → 按 index 的 shard 读；否则单文件
  const indexUrl = `${base}/model.safetensors.index.json`;
  let shardFiles = null;
  try {
    const res = await fetchImpl(indexUrl, { signal });
    if (res.ok) {
      const index = await res.json();
      shardFiles = [...new Set(Object.values(index.weight_map || {}))];
    }
  } catch {
    signal?.throwIfAborted();
    // 404/网络异常 → 按单文件处理
  }
  if (!shardFiles || shardFiles.length === 0) shardFiles = ["model.safetensors"];

  const tensors = [];
  for (const shard of shardFiles) {
    signal?.throwIfAborted();
    appendHeaderTensors(tensors, await readShardHeader(`${base}/${shard}`, fetchImpl, signal));
  }
  signal?.throwIfAborted();
  return summarizeTensors(tensors);
}

/** Read local directory safetensors headers with strict shard & index integrity validation. */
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

function normalizeRelativePath(raw) {
  const value = String(raw || "").replace(/\\/g, "/").replace(/^\/+/, "");
  const parts = [];
  for (const segment of value.split("/")) {
    if (!segment || segment === ".") continue;
    parts.push(segment);
  }
  return parts.join("/");
}

function normalizeBaseDir(baseDir) {
  if (!baseDir) return "";
  const clean = normalizeRelativePath(baseDir);
  return clean ? `${clean}/` : "";
}

function isValidShardRelativePath(rawPath) {
  if (typeof rawPath !== "string" || !rawPath.trim()) return false;
  if (rawPath.startsWith("/") || rawPath.startsWith("\\")) return false;
  const normalized = normalizeRelativePath(rawPath);
  if (!normalized) return false;
  const segments = normalized.split("/");
  if (segments.some((seg) => seg === "..")) return false;
  if (segments[0].includes(":")) return false;
  return true;
}

function localFailure(status, error, diagnostic = {}) {
  return {
    status,
    tensors: [],
    parameterCount: null,
    parameterTotal: null,
    error,
    diagnostic,
  };
}

const SINGLE_FILE_NAMES = new Set(["model.safetensors", "pytorch_model.safetensors"]);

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
      return localFailure(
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
      return localFailure(
        "unavailable",
        `Malformed model.safetensors.index.json: ${error.message}`,
        { reason: "malformed-index", detail: error.message },
      );
    }

    if (!index || typeof index !== "object" || Array.isArray(index)
      || !index.weight_map || typeof index.weight_map !== "object" || Array.isArray(index.weight_map)) {
      return localFailure(
        "unavailable",
        "Malformed model.safetensors.index.json: weight_map must be a non-empty object",
        { reason: "malformed-index" },
      );
    }

    const weightMapEntries = Object.entries(index.weight_map);
    if (weightMapEntries.length === 0) {
      return localFailure(
        "unavailable",
        "Empty weight_map in model.safetensors.index.json",
        { reason: "malformed-index" },
      );
    }

    const expectedTensorsByShard = new Map();
    const expectedOwnerByTensor = new Map();
    for (const [tensorName, shardRaw] of weightMapEntries) {
      if (!tensorName || !isValidShardRelativePath(shardRaw)) {
        return localFailure(
          "unavailable",
          `Invalid weight_map entry in model.safetensors.index.json for tensor "${tensorName}"`,
          { reason: "malformed-index", tensor: tensorName, shard: shardRaw },
        );
      }
      const shardPath = normalizeRelativePath(shardRaw);
      expectedOwnerByTensor.set(tensorName, shardPath);
      const set = expectedTensorsByShard.get(shardPath) || new Set();
      set.add(tensorName);
      expectedTensorsByShard.set(shardPath, set);
    }

    const missingShards = [];
    const duplicateShards = [];
    const presentShards = [];
    for (const shardPath of expectedTensorsByShard.keys()) {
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
      return localFailure(status, reasons.join("; "), {
        reason: duplicateShards.length > 0 ? "duplicate-shards" : "missing-shards",
        missingShards,
        duplicateShards,
        presentShards: presentShards.map((s) => s.shardPath),
        expectedShards: [...expectedTensorsByShard.keys()],
      });
    }

    const tensors = [];
    const seenTensorOwners = new Map();
    for (const { shardPath, file } of presentShards) {
      signal?.throwIfAborted();
      const parsed = await parseValidatedLocalShard(file, shardPath, signal);
      if (parsed.failure) return parsed.failure;
      const headerTensors = new Set();
      for (const tensor of parsed.tensors) {
        if (seenTensorOwners.has(tensor.name)) {
          return localFailure(
            "unavailable",
            `Duplicate tensor "${tensor.name}" across shards "${seenTensorOwners.get(tensor.name)}" and "${shardPath}"`,
            {
              reason: "duplicate-tensor",
              tensor: tensor.name,
              shards: [seenTensorOwners.get(tensor.name), shardPath],
            },
          );
        }
        const expectedOwner = expectedOwnerByTensor.get(tensor.name);
        if (expectedOwner && expectedOwner !== shardPath) {
          return localFailure(
            "unavailable",
            `Tensor "${tensor.name}" found in "${shardPath}" but index assigns it to "${expectedOwner}"`,
            {
              reason: "tensor-mismatch",
              tensor: tensor.name,
              shard: shardPath,
              expectedShard: expectedOwner,
            },
          );
        }
        seenTensorOwners.set(tensor.name, shardPath);
        headerTensors.add(tensor.name);
        tensors.push(tensor);
      }
      for (const expectedTensor of expectedTensorsByShard.get(shardPath)) {
        if (!headerTensors.has(expectedTensor)) {
          return localFailure(
            "unavailable",
            `Tensor "${expectedTensor}" listed in index for "${shardPath}" is missing from shard header`,
            {
              reason: "tensor-mismatch",
              tensor: expectedTensor,
              shard: shardPath,
            },
          );
        }
      }
    }
    signal?.throwIfAborted();
    if (tensors.length === 0) {
      return localFailure("empty", "Safetensors headers contain no tensors", {
        reason: "empty-header",
        shards: presentShards.map((s) => s.shardPath),
      });
    }
    return {
      status: "available",
      ...summarizeTensors(tensors),
      error: null,
      diagnostic: { reason: "ok", shards: presentShards.map((s) => s.shardPath) },
    };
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
    return localFailure(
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
    return localFailure(
      "unavailable",
      `Missing model.safetensors.index.json for sharded or non-standard safetensors file: ${localPath}`,
      { reason: "ambiguous-shards", files: [localPath] },
    );
  }

  signal?.throwIfAborted();
  const parsed = await parseValidatedLocalShard(file, localPath, signal);
  if (parsed.failure) return parsed.failure;
  if (parsed.tensors.length === 0) {
    return localFailure("empty", "Safetensors header contains no tensors", {
      reason: "empty-header",
      shards: [localPath],
    });
  }
  return {
    status: "available",
    ...summarizeTensors(parsed.tensors),
    error: null,
    diagnostic: { reason: "ok", shards: [localPath] },
  };
}

async function parseValidatedLocalShard(file, shardPath, signal) {
  let header;
  try {
    header = await readLocalShardHeader(file, signal);
  } catch (error) {
    signal?.throwIfAborted();
    return {
      failure: localFailure(
        "unavailable",
        `Failed to read safetensors shard "${shardPath}": ${error.message}`,
        { reason: "corrupt-shard-header", shard: shardPath, detail: error.message },
      ),
    };
  }
  signal?.throwIfAborted();
  if (!header || typeof header !== "object" || Array.isArray(header)) {
    return {
      failure: localFailure(
        "unavailable",
        `Invalid safetensors header in shard "${shardPath}"`,
        { reason: "corrupt-shard-header", shard: shardPath },
      ),
    };
  }
  const tensors = [];
  for (const [name, info] of Object.entries(header)) {
    if (!isTensorKey(name)) continue;
    if (!isValidTensorInfo(info)) {
      return {
        failure: localFailure(
          "unavailable",
          `Malformed tensor "${name}" metadata in shard "${shardPath}"`,
          { reason: "corrupt-shard-header", shard: shardPath, tensor: name },
        ),
      };
    }
    tensors.push({ name, dtype: info.dtype, shape: info.shape });
  }
  return { tensors };
}

function isValidTensorInfo(info) {
  return Boolean(
    info &&
      typeof info === "object" &&
      typeof info.dtype === "string" &&
      info.dtype.length > 0 &&
      Array.isArray(info.shape) &&
      info.shape.every((d) => Number.isInteger(d) && d >= 0),
  );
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

function appendHeaderTensors(tensors, header) {
  for (const [name, info] of Object.entries(header)) {
    if (!isTensorKey(name)) continue;
    tensors.push({ name, dtype: info.dtype, shape: info.shape });
  }
}

function summarizeTensors(tensors) {
  tensors.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  const parameterCount = {};
  for (const t of tensors) {
    const numel = t.shape.reduce((a, b) => a * b, 1);
    parameterCount[t.dtype] = (parameterCount[t.dtype] || 0) + numel;
  }
  return { tensors, parameterCount, parameterTotal: Object.values(parameterCount).reduce((a, b) => a + b, 0) };
}

/** 读取单个分片：先取 8 字节 header 长度，再取该长度 JSON。 */
async function readShardHeader(shardUrl, fetchImpl, signal) {
  const lenBuf = await rangeBytes(fetchImpl, shardUrl, 0, 7, signal);
  const headerLen = readU64LE(lenBuf);
  const jsonBytes = await rangeBytes(fetchImpl, shardUrl, 8, 8 + headerLen - 1, signal);
  return JSON.parse(new TextDecoder().decode(jsonBytes));
}

async function readLocalShardHeader(file, signal) {
  signal?.throwIfAborted();
  const lenBuf = new Uint8Array(await awaitWithAbort(file.slice(0, 8).arrayBuffer(), signal));
  const headerLen = readU64LE(lenBuf);
  signal?.throwIfAborted();
  const jsonBytes = new Uint8Array(await awaitWithAbort(file.slice(8, 8 + headerLen).arrayBuffer(), signal));
  if (jsonBytes.length < headerLen) throw new Error("safetensors header is truncated");
  return JSON.parse(new TextDecoder().decode(jsonBytes));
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
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    if (buf.length < length) throw new Error("safetensors range response is truncated");
    return buf.subarray(0, length);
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
    return bytes;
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
