// checkpointTruth.js —— 从 safetensors header 读 checkpoint 真值（零权重下载，KB 级 range read）。
//
// 读取层只输出物理存储口径（tensors、按 dtype 物理元素 parameterCount、物理总元素 parameterTotal、
// 物理存储字节 storageBytes），绝不把库算出的逻辑解包参数写进物理字段；逻辑参数换算统一由
// shared/quantization.js 在物化阶段按同一规则执行，保证 Hub / 手动 Range / 本地目录 / sidecar
// 四条路径在同字节输入下结果一致。
// 浏览器 + 非 HF 源（如 ModelScope CDN 不暴露 content-range/etag）时库会硬抛错，
// 此时回退到自研 readSafetensorsHeaders（只读响应体，浏览器跨域安全）。
// 所有分片来源统一经 safetensorsIntegrity.js 按索引双向校验（缺片、重复、错配、索引外额外张量均拒绝）。

import { parseSafetensorsMetadata } from "@huggingface/hub";
import { normalizeModelId } from "../api/hf.js";
import { readSafetensorsHeaders } from "./safetensorsReader.js";
import {
  integrityFailure,
  normalizeRelativePath,
  validateIndexedShardHeaders,
  validateUnindexedShardHeaders,
  validateWeightMapIndex,
} from "./safetensorsIntegrity.js";

async function resolveHubShardedIndex({
  parsed,
  modelId,
  revision,
  hubUrl,
  resolvePrefix,
  fetchWithSignal,
  signal,
}) {
  if (parsed.index?.weight_map && typeof parsed.index.weight_map === "object"
    && !Array.isArray(parsed.index.weight_map) && Object.keys(parsed.index.weight_map).length > 0) {
    return validateWeightMapIndex(parsed.index);
  }
  const indexRelPath = normalizeRelativePath(parsed.filepaths?.[0] || "model.safetensors.index.json");
  const endpointKind = resolvePrefix === "/models" ? "modelscope" : "huggingface";
  const normalizedModelId = normalizeModelId(modelId, endpointKind);
  const base = `${hubUrl || "https://huggingface.co"}${resolvePrefix}/${normalizedModelId}/resolve/${encodeURIComponent(revision)}`;
  const indexUrl = `${base}/${indexRelPath}`;
  let response;
  try {
    response = await fetchWithSignal(indexUrl, { signal });
  } catch (error) {
    signal?.throwIfAborted();
    return {
      failure: integrityFailure(
        "unavailable",
        `Failed to fetch safetensors index "${indexRelPath}" for Hub verification: ${error?.message || String(error)}`,
        { reason: "index-unverified", indexPath: indexRelPath },
      ),
    };
  }
  if (!response?.ok) {
    return {
      failure: integrityFailure(
        "unavailable",
        `Failed to verify safetensors index "${indexRelPath}" (HTTP ${response?.status ?? "unknown"})`,
        { reason: "index-unverified", indexPath: indexRelPath, status: response?.status ?? null },
      ),
    };
  }
  let indexJson;
  try {
    indexJson = await response.json();
  } catch (error) {
    signal?.throwIfAborted();
    return {
      failure: integrityFailure(
        "unavailable",
        `Malformed ${indexRelPath}: ${error.message}`,
        { reason: "malformed-index", indexPath: indexRelPath, detail: error.message },
      ),
    };
  }
  return validateWeightMapIndex(indexJson);
}

/**
 * 读取模型源的 safetensors 元数据，归一化为统一物理存储契约：
 * - status: "available" | "partial" | "empty" | "unavailable"
 * - tensors: [{name, dtype, shape}]（跨分片合并）
 * - parameterCount: 逐 dtype 物理存储元素数（含 scales/qzeros/g_idx/E8M0）
 * - parameterTotal: 物理存储总元素数
 * - storageBytes: 物理存储总字节数（优先来自 safetensors data_offsets）
 * - error / diagnostic: 完整性校验失败时保留诊断信息
 * - method: "hub" | "manual"（便于诊断/UI 标注）
 *
 * 网络/无 safetensors/gated 失败时抛错，由调用方降级为模板路径。
 */
function shardPathFromResolveUrl(url) {
  try {
    const pathname = new URL(String(url), "https://huggingface.co").pathname;
    const marker = "/resolve/";
    const idx = pathname.indexOf(marker);
    if (idx >= 0) {
      const afterRev = pathname.slice(idx + marker.length);
      const slash = afterRev.indexOf("/");
      if (slash >= 0) return normalizeRelativePath(afterRev.slice(slash + 1));
    }
    return normalizeRelativePath(pathname.split("/").pop() || "");
  } catch {
    return "";
  }
}

function wrapFetchToObservePayloadLengths(fetchImpl, shardPayloads) {
  return async (url, options) => {
    const response = await fetchImpl(url, options);
    try {
      const contentRange = response?.headers?.get?.("content-range");
      const match = contentRange && /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(contentRange.trim());
      if (match && Number(match[1]) === 0 && Number(match[2]) >= 7 && typeof response.clone === "function") {
        const fileLength = Number(match[3]);
        const buf = new Uint8Array(await response.clone().arrayBuffer());
        if (buf.length >= 8) {
          let headerLen = 0n;
          for (let i = 7; i >= 0; i -= 1) headerLen = (headerLen << 8n) | BigInt(buf[i]);
          if (headerLen <= BigInt(Number.MAX_SAFE_INTEGER)) {
            const relPath = shardPathFromResolveUrl(url);
            if (relPath) shardPayloads.set(relPath, fileLength - 8 - Number(headerLen));
          }
        }
      }
    } catch {
      // Non-fatal: missing payload length marks tailVerified=false without downloading body.
    }
    return response;
  };
}

export async function fetchCheckpointTruth({
  modelId,
  revision = "main",
  hubUrl,
  resolvePrefix = "",
  fetchImpl = fetch,
  signal,
}) {
  signal?.throwIfAborted();
  try {
    const fetchWithSignal = signal
      ? (url, options) => fetchImpl(url, {
          ...options,
          signal: options?.signal && typeof AbortSignal.any === "function"
            ? AbortSignal.any([options.signal, signal])
            : signal,
        })
      : fetchImpl;
    const shardPayloads = new Map();
    const observingFetch = wrapFetchToObservePayloadLengths(fetchWithSignal, shardPayloads);
    const parsed = await parseSafetensorsMetadata({
      repo: { type: "model", name: modelId },
      revision,
      hubUrl,
      computeParametersCount: false,
      fetch: observingFetch,
    });
    signal?.throwIfAborted();

    let validated;
    if (parsed.sharded) {
      const validatedIndex = await resolveHubShardedIndex({
        parsed,
        modelId,
        revision,
        hubUrl,
        resolvePrefix,
        fetchWithSignal,
        signal,
      });
      if (validatedIndex.failure) {
        return { ...validatedIndex.failure, method: "hub" };
      }
      const shardEntries = Object.entries(parsed.headers || {}).map(([shardPath, header]) => {
        const normalized = normalizeRelativePath(shardPath);
        return {
          shardPath: normalized,
          header,
          payloadLength: shardPayloads.get(normalized),
        };
      });
      validated = validateIndexedShardHeaders({
        shardEntries,
        expectedTensorsByShard: validatedIndex.expectedTensorsByShard,
        expectedOwnerByTensor: validatedIndex.expectedOwnerByTensor,
        expectedBytes: validatedIndex.expectedBytes,
        requireOffsets: true,
      });
    } else {
      const singlePath = normalizeRelativePath(parsed.filepaths?.[0] || "model.safetensors");
      validated = validateUnindexedShardHeaders(
        [{ shardPath: singlePath, header: parsed.header, payloadLength: shardPayloads.get(singlePath) }],
        { requireOffsets: true },
      );
    }

    if (validated.status !== "available") {
      return { ...validated, method: "hub" };
    }
    return {
      status: "available",
      tensors: validated.tensors,
      parameterCount: validated.parameterCount,
      parameterTotal: validated.parameterTotal,
      storageBytes: validated.storageBytes,
      error: null,
      diagnostic: validated.diagnostic,
      method: "hub",
    };
  } catch {
    signal?.throwIfAborted();
    // 浏览器 + 非 HF 源（缺 expose-headers 读不到 content-range/etag）→ 手动读 header 结构
    const manual = await readSafetensorsHeaders({ modelId, revision, hubUrl, resolvePrefix, fetchImpl, signal });
    return { ...manual, method: "manual" };
  }
}
