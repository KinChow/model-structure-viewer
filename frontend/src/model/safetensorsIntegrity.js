// Shared safetensors index and shard-header integrity validation used by both
// local directory loading and remote Hub/manual range-read paths.

import { isTensorKey } from "../shared/checkpointTensors.js";

/** Exact safetensors v0.4–0.8 dtype identifiers and bit widths. */
export const SAFETENSORS_DTYPE_BITS = Object.freeze({
  BOOL: 8,
  U8: 8,
  I8: 8,
  F8_E5M2: 8,
  F8_E4M3: 8,
  F8_E8M0: 8,
  F8_E4M3FNUZ: 8,
  F8_E5M2FNUZ: 8,
  F6_E3M2: 6,
  F6_E2M3: 6,
  F4: 4,
  I16: 16,
  U16: 16,
  F16: 16,
  BF16: 16,
  I32: 32,
  U32: 32,
  F32: 32,
  I64: 64,
  U64: 64,
  F64: 64,
  C64: 64,
});

function safeShapeElements(shape) {
  let elements = 1;
  for (const dim of shape) {
    if (!Number.isSafeInteger(dim) || dim < 0) return null;
    if (dim === 0) return 0;
    if (elements > Math.floor(Number.MAX_SAFE_INTEGER / dim)) return null;
    elements *= dim;
  }
  return elements;
}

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

function isValidHeaderMetadata(meta) {
  if (meta === null) return true;
  if (!meta || typeof meta !== "object" || Array.isArray(meta)) return false;
  for (const value of Object.values(meta)) {
    if (typeof value !== "string") return false;
  }
  return true;
}

/** Validate a single parsed safetensors header object into normalized tensors and optional byte size. */
export function validateShardHeader(header, shardPath, { payloadLength, requireOffsets = false } = {}) {
  if (!header || typeof header !== "object" || Array.isArray(header)) {
    return {
      failure: integrityFailure(
        "unavailable",
        `Invalid safetensors header in shard "${shardPath}"`,
        { reason: "corrupt-shard-header", shard: shardPath },
      ),
    };
  }
  const corrupt = (detail = "invalid-byte-ranges", message = `Invalid tensor byte ranges in shard "${shardPath}"`) => ({
    failure: integrityFailure("unavailable", message, { reason: "corrupt-shard-header", detail, shard: shardPath }),
  });
  if (Object.hasOwn(header, "__metadata__") && !isValidHeaderMetadata(header.__metadata__)) {
    return corrupt("invalid-metadata", `Safetensors __metadata__ must map strings to strings in shard "${shardPath}"`);
  }
  const tensors = [];
  const auxiliaryTensors = [];
  let storageBytes = 0;
  let allHaveOffsets = true;
  const unknownDtypes = new Set();
  const intervals = [];
  const hasKnownPayloadLength = Number.isFinite(payloadLength);
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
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
      if (hasKnownPayloadLength && end > payloadLength) {
        return corrupt("truncated-payload", `Safetensors data is truncated in shard "${shardPath}"`);
      }
      const bits = Object.hasOwn(SAFETENSORS_DTYPE_BITS, info.dtype)
        ? SAFETENSORS_DTYPE_BITS[info.dtype]
        : null;
      const elements = safeShapeElements(info.shape);
      if (elements == null) return corrupt();
      if (bits != null) {
        if (elements > Math.floor(Number.MAX_SAFE_INTEGER / bits)) return corrupt();
        const totalBits = elements * bits;
        if (totalBits % 8 !== 0) {
          return corrupt("unaligned-bit-length", `Tensor "${name}" bit length (${totalBits}) is not byte-aligned in shard "${shardPath}"`);
        }
        const expectedBytes = totalBits / 8;
        if (!Number.isSafeInteger(expectedBytes) || expectedBytes !== end - start) {
          return corrupt("byte-length-mismatch", `Tensor "${name}" byte length does not match dtype/shape in shard "${shardPath}"`);
        }
      } else {
        unknownDtypes.add(info.dtype);
      }
      intervals.push(info.data_offsets);
      storageBytes += end - start;
    } else if (requireOffsets) {
      return corrupt("missing-data-offsets", `Tensor "${name}" in shard "${shardPath}" is missing data_offsets`);
    } else {
      allHaveOffsets = false;
    }
    const record = { name, dtype: info.dtype, shape: info.shape };
    if (isTensorKey(name)) tensors.push(record);
    else auxiliaryTensors.push(record);
  }
  const physicalCount = tensors.length + auxiliaryTensors.length;
  if (allHaveOffsets && intervals.length > 0) {
    intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let cursor = 0;
    for (const [start, end] of intervals) {
      if (start < cursor) {
        return corrupt("overlapping-byte-ranges", `Overlapping tensor byte ranges in shard "${shardPath}"`);
      }
      if (start > cursor) {
        const detail = cursor === 0 ? "leading-gap" : "discontiguous-byte-ranges";
        return corrupt(detail, `Discontiguous tensor byte ranges in shard "${shardPath}"`);
      }
      cursor = end;
    }
    if (hasKnownPayloadLength && cursor < payloadLength) {
      return corrupt("trailing-bytes", `Safetensors file has unreferenced trailing bytes in shard "${shardPath}"`);
    }
  } else if (hasKnownPayloadLength && physicalCount === 0 && payloadLength > 0) {
    return corrupt("trailing-bytes", `Safetensors file has unreferenced trailing bytes in shard "${shardPath}"`);
  }
  return {
    tensors,
    auxiliaryTensors,
    storageBytes: allHaveOffsets ? storageBytes : null,
    offsetsVerified: allHaveOffsets,
    unknownDtypes: [...unknownDtypes],
    tailVerified: hasKnownPayloadLength,
  };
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
  requireOffsets = false,
} = {}) {
  const indexed = Boolean(expectedTensorsByShard && expectedOwnerByTensor);
  const tensors = [];
  let auxiliaryTensorCount = 0;
  const seenTensorOwners = new Map();
  const seenShards = new Set();
  const shardPaths = [];
  const unknownDtypes = new Set();
  const unverifiedTailShards = [];
  let totalStorageBytes = 0;
  let allShardsHaveOffsets = true;
  let tailVerifiedCount = 0;

  function addShard(rawShardPath, header, { payloadLength } = {}) {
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

    const parsed = validateShardHeader(header, shardPath, { payloadLength, requireOffsets });
    if (parsed.failure) return parsed;
    if (parsed.storageBytes == null) {
      allShardsHaveOffsets = false;
    } else {
      totalStorageBytes += parsed.storageBytes;
    }
    for (const dtype of parsed.unknownDtypes || []) unknownDtypes.add(dtype);
    if (parsed.tailVerified) tailVerifiedCount += 1;
    else unverifiedTailShards.push(shardPath);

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

    for (const aux of parsed.auxiliaryTensors || []) {
      if (seenTensorOwners.has(aux.name)) {
        return {
          failure: integrityFailure(
            "unavailable",
            `Duplicate tensor "${aux.name}" across shards "${seenTensorOwners.get(aux.name)}" and "${shardPath}"`,
            {
              reason: "duplicate-tensor",
              tensor: aux.name,
              shards: [seenTensorOwners.get(aux.name), shardPath],
            },
          ),
        };
      }
      if (indexed && expectedOwnerByTensor.has(aux.name)) {
        const expectedOwner = expectedOwnerByTensor.get(aux.name);
        if (expectedOwner !== shardPath) {
          return {
            failure: integrityFailure(
              "unavailable",
              `Tensor "${aux.name}" found in "${shardPath}" but index assigns it to "${expectedOwner}"`,
              {
                reason: "tensor-mismatch",
                tensor: aux.name,
                shard: shardPath,
                expectedShard: expectedOwner,
              },
            ),
          };
        }
      }
      seenTensorOwners.set(aux.name, shardPath);
      headerTensors.add(aux.name);
      auxiliaryTensorCount += 1;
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
    const tailVerified = shardPaths.length > 0 && tailVerifiedCount === shardPaths.length;
    const unknownDtypeList = [...unknownDtypes];
    const dtypeVerified = unknownDtypeList.length === 0;
    return {
      status: "available",
      ...summarizeTensors(tensors, {
        storageBytes: allShardsHaveOffsets ? totalStorageBytes : null,
      }),
      error: null,
      diagnostic: {
        reason: "ok",
        shards: shardPaths,
        offsetsVerified: allShardsHaveOffsets,
        dtypeVerified,
        capacityUsable: allShardsHaveOffsets && dtypeVerified,
        unknownDtypes: unknownDtypeList,
        auxiliaryTensorCount,
        tailVerified,
        unverifiedTailShards,
        verificationScope: tailVerified ? "header-and-tail" : "header-only",
      },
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
  expectedBytes = null,
  requireOffsets = false,
}) {
  const accumulator = createShardHeaderAccumulator({
    expectedTensorsByShard,
    expectedOwnerByTensor,
    expectedBytes,
    requireOffsets,
  });
  for (const { shardPath, header, payloadLength } of shardEntries) {
    const step = accumulator.addShard(shardPath, header, { payloadLength });
    if (step.failure) return step.failure;
  }
  return accumulator.finish();
}

/**
 * Validate shard headers when no explicit weight_map index is supplied (single
 * file): still rejects malformed metadata, duplicate tensor names across shards,
 * and empty checkpoints.
 */
export function validateUnindexedShardHeaders(shardEntries, { requireOffsets = false } = {}) {
  const accumulator = createShardHeaderAccumulator({ requireOffsets });
  for (const { shardPath, header, payloadLength } of shardEntries) {
    const step = accumulator.addShard(shardPath, header, { payloadLength });
    if (step.failure) return step.failure;
  }
  return accumulator.finish();
}
