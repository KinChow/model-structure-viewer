// Shared safetensors index and shard-header integrity validation used by both
// local directory loading and remote Hub/manual range-read paths.

import { isTensorKey } from "./checkpointTensors.js";

export function normalizeRelativePath(raw) {
  const value = String(raw || "").replace(/\\/g, "/").replace(/^\/+/, "");
  const parts = [];
  for (const segment of value.split("/")) {
    if (!segment || segment === ".") continue;
    parts.push(segment);
  }
  return parts.join("/");
}

export function isValidShardRelativePath(rawPath) {
  if (typeof rawPath !== "string" || !rawPath.trim()) return false;
  if (rawPath.startsWith("/") || rawPath.startsWith("\\")) return false;
  const normalized = normalizeRelativePath(rawPath);
  if (!normalized) return false;
  const segments = normalized.split("/");
  if (segments.some((seg) => seg === "..")) return false;
  if (segments[0].includes(":")) return false;
  return true;
}

export function integrityFailure(status, error, diagnostic = {}) {
  return {
    status,
    tensors: [],
    parameterCount: null,
    parameterTotal: null,
    storageBytes: null,
    error,
    diagnostic,
  };
}

export function isValidDataOffsets(offsets) {
  return Boolean(
    Array.isArray(offsets)
    && offsets.length === 2
    && Number.isSafeInteger(offsets[0])
    && Number.isSafeInteger(offsets[1])
    && offsets[0] >= 0
    && offsets[1] >= offsets[0],
  );
}

export function isValidTensorInfo(info) {
  return Boolean(
    info
    && typeof info === "object"
    && typeof info.dtype === "string"
    && info.dtype.length > 0
    && Array.isArray(info.shape)
    && info.shape.every((d) => Number.isSafeInteger(d) && d >= 0)
    && (info.data_offsets === undefined || isValidDataOffsets(info.data_offsets)),
  );
}

export function summarizeTensors(tensors, { storageBytes = null } = {}) {
  const sorted = [...tensors].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  const parameterCount = {};
  for (const t of sorted) {
    const numel = t.shape.reduce((a, b) => a * b, 1);
    parameterCount[t.dtype] = (parameterCount[t.dtype] || 0) + numel;
  }
  return {
    tensors: sorted,
    parameterCount,
    parameterTotal: Object.values(parameterCount).reduce((a, b) => a + b, 0),
    storageBytes: Number.isFinite(storageBytes) && storageBytes >= 0 ? storageBytes : null,
  };
}

/** Validate a parsed model.safetensors.index.json object. */
export function validateWeightMapIndex(index) {
  if (!index || typeof index !== "object" || Array.isArray(index)
    || !index.weight_map || typeof index.weight_map !== "object" || Array.isArray(index.weight_map)) {
    return {
      failure: integrityFailure(
        "unavailable",
        "Malformed model.safetensors.index.json: weight_map must be a non-empty object",
        { reason: "malformed-index" },
      ),
    };
  }

  const weightMapEntries = Object.entries(index.weight_map);
  if (weightMapEntries.length === 0) {
    return {
      failure: integrityFailure(
        "unavailable",
        "Empty weight_map in model.safetensors.index.json",
        { reason: "malformed-index" },
      ),
    };
  }

  const expectedTensorsByShard = new Map();
  const expectedOwnerByTensor = new Map();
  for (const [tensorName, shardRaw] of weightMapEntries) {
    if (!tensorName || !isValidShardRelativePath(shardRaw)) {
      return {
        failure: integrityFailure(
          "unavailable",
          `Invalid weight_map entry in model.safetensors.index.json for tensor "${tensorName}"`,
          { reason: "malformed-index", tensor: tensorName, shard: shardRaw },
        ),
      };
    }
    const shardPath = normalizeRelativePath(shardRaw);
    expectedOwnerByTensor.set(tensorName, shardPath);
    const set = expectedTensorsByShard.get(shardPath) || new Set();
    set.add(tensorName);
    expectedTensorsByShard.set(shardPath, set);
  }

  return {
    expectedTensorsByShard,
    expectedOwnerByTensor,
    shardPaths: [...expectedTensorsByShard.keys()],
    expectedBytes: index.metadata?.total_size,
  };
}

/** Validate a single parsed safetensors header object into normalized tensors and optional byte size. */
export function validateShardHeader(header, shardPath) {
  if (!header || typeof header !== "object" || Array.isArray(header)) {
    return {
      failure: integrityFailure(
        "unavailable",
        `Invalid safetensors header in shard "${shardPath}"`,
        { reason: "corrupt-shard-header", shard: shardPath },
      ),
    };
  }
  const tensors = [];
  let storageBytes = 0;
  let allHaveOffsets = true;
  const intervals = [];
  const corrupt = () => ({ failure: integrityFailure("unavailable",
    `Invalid tensor byte ranges in shard "${shardPath}"`,
    { reason: "corrupt-shard-header", shard: shardPath }) });
  for (const [name, info] of Object.entries(header)) {
    if (!isTensorKey(name)) continue;
    if (!isValidTensorInfo(info)) {
      return {
        failure: integrityFailure(
          "unavailable",
          `Malformed tensor "${name}" metadata in shard "${shardPath}"`,
          { reason: "corrupt-shard-header", shard: shardPath, tensor: name },
        ),
      };
    }
    if (isValidDataOffsets(info.data_offsets)) {
      const [start, end] = info.data_offsets;
      const bits = /^(?:U|I|F|BF)(64|32|16|8|4)(?:_|$)/.exec(info.dtype)?.[1]
        ?? (info.dtype === "BOOL" ? 8 : null);
      const elements = info.shape.reduce((a, b) => a * b, 1);
      if (!Number.isSafeInteger(elements) || (bits && Math.ceil(elements * bits / 8) !== end - start)) return corrupt();
      if (!bits) allHaveOffsets = false;
      if (end > start) intervals.push(info.data_offsets);
      storageBytes += end - start;
    } else {
      allHaveOffsets = false;
    }
    tensors.push({ name, dtype: info.dtype, shape: info.shape });
  }
  intervals.sort((a, b) => a[0] - b[0]);
  if (intervals.some(([start], i) => i && start < intervals[i - 1][1])) return corrupt();
  return { tensors, storageBytes: allHaveOffsets ? storageBytes : null };
}

/**
 * Incremental shard-header validator and accumulator.
 * Each shard's raw JSON header is validated and reduced to minimal tensor records
 * immediately on ingestion so callers can release raw header objects before the
 * next shard arrives.
 */
export function createShardHeaderAccumulator({
  expectedTensorsByShard = null,
  expectedOwnerByTensor = null,
  expectedBytes = null,
} = {}) {
  const indexed = Boolean(expectedTensorsByShard && expectedOwnerByTensor);
  const tensors = [];
  const seenTensorOwners = new Map();
  const seenShards = new Set();
  const shardPaths = [];
  let totalStorageBytes = 0;
  let allShardsHaveOffsets = true;

  function addShard(rawShardPath, header) {
    const shardPath = normalizeRelativePath(rawShardPath);
    if (seenShards.has(shardPath)) {
      return {
        failure: integrityFailure(
          "unavailable",
          `Duplicate safetensors shard "${shardPath}"`,
          { reason: "duplicate-shards", duplicateShards: [shardPath] },
        ),
      };
    }
    if (indexed && !expectedTensorsByShard.has(shardPath)) {
      return {
        failure: integrityFailure(
          "unavailable",
          `Unexpected safetensors shard "${shardPath}" is not listed in index weight_map`,
          { reason: "unexpected-shard", shard: shardPath },
        ),
      };
    }
    seenShards.add(shardPath);
    shardPaths.push(shardPath);

    const parsed = validateShardHeader(header, shardPath);
    if (parsed.failure) return parsed;
    if (parsed.storageBytes == null) {
      allShardsHaveOffsets = false;
    } else {
      totalStorageBytes += parsed.storageBytes;
    }

    const headerTensors = new Set();
    let firstUnlisted = null;
    for (const tensor of parsed.tensors) {
      if (seenTensorOwners.has(tensor.name)) {
        return {
          failure: integrityFailure(
            "unavailable",
            `Duplicate tensor "${tensor.name}" across shards "${seenTensorOwners.get(tensor.name)}" and "${shardPath}"`,
            {
              reason: "duplicate-tensor",
              tensor: tensor.name,
              shards: [seenTensorOwners.get(tensor.name), shardPath],
            },
          ),
        };
      }
      if (indexed) {
        if (!expectedOwnerByTensor.has(tensor.name)) {
          if (!firstUnlisted) firstUnlisted = tensor.name;
        } else {
          const expectedOwner = expectedOwnerByTensor.get(tensor.name);
          if (expectedOwner !== shardPath) {
            return {
              failure: integrityFailure(
                "unavailable",
                `Tensor "${tensor.name}" found in "${shardPath}" but index assigns it to "${expectedOwner}"`,
                {
                  reason: "tensor-mismatch",
                  tensor: tensor.name,
                  shard: shardPath,
                  expectedShard: expectedOwner,
                },
              ),
            };
          }
        }
      }
      seenTensorOwners.set(tensor.name, shardPath);
      headerTensors.add(tensor.name);
      tensors.push(tensor);
    }

    if (indexed) {
      const expectedForShard = expectedTensorsByShard.get(shardPath);
      if (expectedForShard) {
        for (const expectedTensor of expectedForShard) {
          if (!headerTensors.has(expectedTensor)) {
            return {
              failure: integrityFailure(
                "unavailable",
                `Tensor "${expectedTensor}" listed in index for "${shardPath}" is missing from shard header`,
                {
                  reason: "tensor-mismatch",
                  tensor: expectedTensor,
                  shard: shardPath,
                },
              ),
            };
          }
        }
      }
      if (firstUnlisted) {
        return {
          failure: integrityFailure(
            "unavailable",
            `Tensor "${firstUnlisted}" found in "${shardPath}" is not listed in index weight_map`,
            {
              reason: "unlisted-tensor",
              tensor: firstUnlisted,
              shard: shardPath,
            },
          ),
        };
      }
    }

    return { ok: true };
  }

  function finish() {
    if (indexed) {
      const missingShards = [...expectedTensorsByShard.keys()].filter((s) => !seenShards.has(s));
      if (missingShards.length > 0) {
        const status = seenShards.size > 0 ? "partial" : "unavailable";
        return integrityFailure(
          status,
          `Missing safetensors shard(s): ${missingShards.join(", ")}`,
          {
            reason: "missing-shards",
            missingShards,
            presentShards: [...shardPaths],
            expectedShards: [...expectedTensorsByShard.keys()],
          },
        );
      }
    }
    if (tensors.length === 0) {
      return integrityFailure("empty", "Safetensors headers contain no tensors", {
        reason: "empty-header",
        shards: shardPaths,
      });
    }
    if (allShardsHaveOffsets && Number.isSafeInteger(expectedBytes) && expectedBytes !== totalStorageBytes) {
      return integrityFailure("unavailable", "Index size does not match tensor data",
        { reason: "size-mismatch", expectedBytes, totalStorageBytes });
    }
    return {
      status: "available",
      ...summarizeTensors(tensors, {
        storageBytes: allShardsHaveOffsets ? totalStorageBytes : null,
      }),
      error: null,
      diagnostic: { reason: "ok", shards: shardPaths },
    };
  }

  return { addShard, finish };
}

/**
 * Validate a set of parsed shard headers against an index weight_map:
 * - rejects duplicate tensor names across shards
 * - rejects tensors found in a shard other than their index-assigned shard
 * - rejects unlisted tensors not present in index weight_map
 * - rejects shards missing any tensor listed for them in the index
 * - rejects missing or unexpected shards
 * - rejects empty checkpoints
 */
export function validateIndexedShardHeaders({
  shardEntries,
  expectedTensorsByShard,
  expectedOwnerByTensor,
}) {
  const accumulator = createShardHeaderAccumulator({
    expectedTensorsByShard,
    expectedOwnerByTensor,
  });
  for (const { shardPath, header } of shardEntries) {
    const step = accumulator.addShard(shardPath, header);
    if (step.failure) return step.failure;
  }
  return accumulator.finish();
}

/**
 * Validate shard headers when no explicit weight_map index is supplied (single
 * file): still rejects malformed metadata, duplicate tensor names across shards,
 * and empty checkpoints.
 */
export function validateUnindexedShardHeaders(shardEntries) {
  const accumulator = createShardHeaderAccumulator();
  for (const { shardPath, header } of shardEntries) {
    const step = accumulator.addShard(shardPath, header);
    if (step.failure) return step.failure;
  }
  return accumulator.finish();
}
