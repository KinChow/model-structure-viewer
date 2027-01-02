// Separate physical checkpoint observation, structural/per-layer element completeness,
// evidence provenance & version binding, and whole-model capacity trustworthiness
// so partial, unverified, or unknown-dtype files cannot impersonate a full model
// deployment budget.
import { canonicalModulePath } from "../../shared/modulePath.js";
import { collectCompressedTensorGroups, quantizationConfigOf } from "../../shared/quantization.js";

const OPTIONAL_DRAFT_RE = /(?:^|\.)(?:mtp|dspark|draft)(?:\.|$)/i;
const LAYER_INDEX_RE = /(?:^|\.)layers\.(\d+)(?:\.|$)/;
const LAYER_RANGE_RE = /^(\d+)\.\.(\d+)$/;
const ATTN_SEGMENT_RE = /(?:^|\.)(?:self_attn|linear_attn|attention|attn|mamba|mixer|temporal_block|q_proj|k_proj|v_proj|o_proj|qkv_proj|q_a_proj|kv_a_proj|in_proj|out_proj)(?:\.|$)/;
const FFN_SEGMENT_RE = /(?:^|\.)(?:mlp|block_sparse_moe|experts|moe|feed_forward|ffn|switch_mlp|shared_experts|gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|fc1|fc2)(?:\.|$)/;
const VISION_ROOT_RE = /^(?:visual|vision_tower|vision|vit)(?:\.|$)/;
const COMMIT_HASH_RE = /^[\da-f]{40}$/i;
// Only dtypes that pack multiple sub-byte parameters into a single storage element
// (e.g. int4 packed in I32/U8) allow storage element counts below 1:1 logical ratio.
// 1:1 scalar quant formats like F8_E4M3/F8_E5M2/BF16/F16 have 1 element per parameter.
const BIT_PACKED_DTYPES = new Set([
  "I32", "INT32", "U32", "UINT32", "I16", "INT16", "U16", "UINT16",
  "I8", "INT8", "U8", "UINT8", "F4", "F6_E3M2", "F6_E2M3",
]);
const VERIFIED_SUMMARY_METHODS = new Set([
  "manual",
  "range-verified",
  "safetensors-headers",
  "header-truth",
  "skeleton-truth",
]);

function isDiagnosticOrOptionalNode(node) {
  if (!node) return true;
  if (node.type === "checkpoint-gaps") return true;
  if (node.attributes?.execution_role === "diagnostic") return true;
  if (node.attributes?.weight_resident === false) return true;
  if (node.attributes?.checkpoint_module === false) return true;
  const cid = canonicalModulePath(node.canonical_id || node.module_id || "");
  if (OPTIONAL_DRAFT_RE.test(cid)) return true;
  return false;
}

function isEmbeddingNode(node, cid) {
  return node.type === "embedding" || /(?:^|\.)embed_tokens$/.test(cid);
}

function isLmHeadNode(cid) {
  return /(?:^|\.)lm_head$/.test(cid);
}

function isDecoderLayerPath(cid) {
  return LAYER_INDEX_RE.test(cid);
}

function declaredElementsOf(node) {
  const decls = node?.attributes?.weightMatrices;
  if (!Array.isArray(decls) || decls.length === 0) return 0;
  let total = 0;
  for (const decl of decls) {
    const count = Number.isFinite(decl?.count) && decl.count > 0 ? decl.count : 1;
    const matrices = Number.isFinite(decl?.matrices) && decl.matrices > 0 ? decl.matrices : 1;
    let elems = 0;
    if (Array.isArray(decl?.shape) && decl.shape.length > 0) {
      elems = decl.shape.reduce((acc, dim) => acc * (Number.isFinite(dim) && dim > 0 ? dim : 0), 1);
    } else if (Number.isFinite(decl?.in) && Number.isFinite(decl?.out) && decl.in > 0 && decl.out > 0) {
      elems = decl.in * decl.out;
    }
    total += count * matrices * elems;
  }
  return total;
}

function parseLayerRange(node) {
  const raw = node?.attributes?.physical_range || node?.attributes?.range;
  const match = LAYER_RANGE_RE.exec(String(raw || ""));
  if (!match) return null;
  const start = Number(match[1]);
  const end = Number(match[2]);
  return Number.isSafeInteger(start) && Number.isSafeInteger(end) && end >= start ? { start, end } : null;
}

/**
 * Compute expected global/per-layer weight groups, per-physical-layer expected elements,
 * and total resident declared element baseline directly from the materialized graph.
 */
function buildRequiredWeightInventory(graph, normalized) {
  const groups = {
    embedding: { expected: false, bound: [] },
    decoder_attention: { expected: false, bound: [] },
    decoder_ffn: { expected: false, bound: [] },
    output_head: { expected: false, bound: [] },
    vision: { expected: false, bound: [] },
  };
  const expectedLayerElements = new Map();
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const childrenByParent = new Map();
  const nodeById = new Map();
  for (const node of nodes) {
    nodeById.set(node.id, node);
    const parentId = node.parent_id ?? null;
    if (!childrenByParent.has(parentId)) childrenByParent.set(parentId, []);
    childrenByParent.get(parentId).push(node);
  }

  let expectedModelElements = 0;
  function walk(nodeId, inheritedRepeat = 1, activeLayerRange = null) {
    const node = nodeById.get(nodeId);
    if (!node || isDiagnosticOrOptionalNode(node)) return;
    const cid = canonicalModulePath(node.canonical_id || node.module_id || "");
    const isBound = node.value_source === "checkpoint";
    const ownDeclared = declaredElementsOf(node);
    const hasWeights = ownDeclared > 0;
    const children = childrenByParent.get(nodeId) || [];
    const childHasExplicitRepeat = children.some((child) => Number.isFinite(child.repeat));
    const ownRepeat = Number.isFinite(node.repeat) && node.repeat > 0 ? node.repeat : 1;
    const effectiveMultiplier = inheritedRepeat * ownRepeat;
    expectedModelElements += ownDeclared * inheritedRepeat;

    let layerRange = activeLayerRange;
    if (!layerRange && node.type === "layer-group" && !VISION_ROOT_RE.test(cid)) {
      layerRange = parseLayerRange(node);
    }
    if (ownDeclared > 0 && layerRange) {
      for (let idx = layerRange.start; idx <= layerRange.end; idx += 1) {
        expectedLayerElements.set(idx, (expectedLayerElements.get(idx) || 0) + ownDeclared);
      }
    }

    if (cid) {
      if (isEmbeddingNode(node, cid)) {
        groups.embedding.expected = true;
        if (isBound) groups.embedding.bound.push(node);
      } else if (isLmHeadNode(cid)) {
        if (!normalized?.tieWordEmbeddings) {
          groups.output_head.expected = true;
          if (isBound) groups.output_head.bound.push(node);
        }
      } else if (VISION_ROOT_RE.test(cid)) {
        if (normalized?.hasVision && (hasWeights || isBound)) {
          groups.vision.expected = true;
          if (isBound) groups.vision.bound.push(node);
        }
      } else if (isDecoderLayerPath(cid)) {
        if (ATTN_SEGMENT_RE.test(cid) && (hasWeights || isBound)) {
          groups.decoder_attention.expected = true;
          if (isBound) groups.decoder_attention.bound.push(node);
        } else if (FFN_SEGMENT_RE.test(cid) && (hasWeights || isBound)) {
          groups.decoder_ffn.expected = true;
          if (isBound) groups.decoder_ffn.bound.push(node);
        }
      }
    }

    const nextRepeat = childHasExplicitRepeat ? inheritedRepeat : effectiveMultiplier;
    for (const child of children) {
      walk(child.id, nextRepeat, layerRange);
    }
  }

  const rootId = graph?.root_id || nodes.find((n) => n.parent_id == null)?.id || "root";
  if (nodeById.has(rootId)) walk(rootId, 1, null);

  return {
    groups,
    expectedModelElements,
    expectedLayerElements,
    requiresLayerAttention: groups.decoder_attention.expected,
    requiresLayerFfn: groups.decoder_ffn.expected,
  };
}

function checkVocabMatrixConflict(node, normalized, groupName) {
  const vocab = normalized?.vocabSize;
  const hidden = normalized?.hiddenSize;
  if (!Number.isSafeInteger(vocab) || vocab <= 0 || !Number.isSafeInteger(hidden) || hidden <= 0) {
    return null;
  }
  const expectedElements = vocab * hidden;
  const observed = Number(node.params);
  if (!Number.isFinite(observed) || observed <= 0) {
    return { nodeId: node.canonical_id || node.id, group: groupName, expectedElements, observedElements: observed, reason: "empty-weight" };
  }
  if (observed < expectedElements / 32 || observed > expectedElements * 8) {
    return {
      nodeId: node.canonical_id || node.id,
      group: groupName,
      expectedElements,
      observedElements: observed,
      reason: "element-count-mismatch",
    };
  }
  return null;
}

function applyAliases(path, aliases) {
  for (const { from, to } of aliases) {
    if (path === from) return to;
    if (path.startsWith(`${from}.`)) return `${to}${path.slice(from.length)}`;
  }
  return path;
}

function isBitPackedCheckpoint(truth, normalized) {
  const quant = quantizationConfigOf(normalized);
  if (quant && typeof quant === "object") {
    const method = String(quant.quant_method || "").toLowerCase();
    if (method === "gptq" || method === "awq") return true;
    if (String(quant.expert_dtype || "").toLowerCase().includes("fp4")) return true;
    if (Number.isSafeInteger(quant.bits) && quant.bits > 0 && quant.bits < 8) return true;
    for (const group of collectCompressedTensorGroups(quant)) {
      const bits = group?.weights?.num_bits;
      if (Number.isSafeInteger(bits) && bits > 0 && bits < 8) return true;
    }
  }
  const counts = truth?.parameterCount;
  if (counts && typeof counts === "object") {
    for (const dtype of Object.keys(counts)) {
      if (BIT_PACKED_DTYPES.has(String(dtype).toUpperCase())) return true;
    }
  }
  return false;
}

function tensorElements(tensor) {
  if (!tensor || typeof tensor !== "object" || !Array.isArray(tensor.shape)) return 0;
  let elems = 1;
  for (const dim of tensor.shape) {
    if (!Number.isSafeInteger(dim) || dim < 0) return 0;
    elems *= dim;
  }
  return elems;
}

function inspectPerLayerTensors(truth, normalized, truthPathAliases = [], {
  requiresLayerAttention = false,
  requiresLayerFfn = false,
  expectedLayerElements = new Map(),
  bitPacked = false,
} = {}) {
  const expectedLayers = normalized?.layers;
  if (!Number.isSafeInteger(expectedLayers) || expectedLayers <= 0 || !Array.isArray(truth?.tensors) || truth.tensors.length === 0) {
    return {
      missingLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      incompleteLayerIndicesCount: 0,
    };
  }
  const preparedAliases = [...(truthPathAliases || [])]
    .sort((a, b) => String(b.from || "").length - String(a.from || "").length)
    .map((alias) => ({
      from: canonicalModulePath(alias?.from),
      to: canonicalModulePath(alias?.to),
    }))
    .filter(({ from, to }) => Boolean(from && to));

  const seenLayers = new Set();
  const seenAttentionLayers = new Set();
  const seenFfnLayers = new Set();
  const observedLayerElements = new Map();
  let hasTensorShapes = false;

  for (const tensor of truth.tensors) {
    const rawName = typeof tensor === "string" ? tensor : tensor?.name;
    if (!rawName) continue;
    const normalizedPath = applyAliases(canonicalModulePath(rawName), preparedAliases);
    if (OPTIONAL_DRAFT_RE.test(normalizedPath)) continue;
    const match = LAYER_INDEX_RE.exec(normalizedPath);
    if (!match) continue;
    const idx = Number(match[1]);
    if (!Number.isSafeInteger(idx) || idx < 0 || idx >= expectedLayers) continue;
    seenLayers.add(idx);
    if (ATTN_SEGMENT_RE.test(normalizedPath)) seenAttentionLayers.add(idx);
    if (FFN_SEGMENT_RE.test(normalizedPath)) seenFfnLayers.add(idx);
    const elems = tensorElements(tensor);
    if (elems > 0) {
      hasTensorShapes = true;
      observedLayerElements.set(idx, (observedLayerElements.get(idx) || 0) + elems);
    }
  }

  let incompleteLayerIndicesCount = 0;
  for (let idx = 0; idx < expectedLayers; idx += 1) {
    if (!seenLayers.has(idx)) continue;
    const missingGroup = (requiresLayerAttention && !seenAttentionLayers.has(idx))
      || (requiresLayerFfn && !seenFfnLayers.has(idx));
    const expectedElems = expectedLayerElements.get(idx) || 0;
    const observedElems = observedLayerElements.get(idx) || 0;
    // Per-layer element coverage: 1:1 scalar checkpoints (BF16/FP16/FP8) must cover
    // at least 65% of declared layer weights; bit-packed (int4-in-int32) allows 1/16.
    const minLayerRatio = bitPacked ? (1 / 16) : 0.65;
    const underSized = hasTensorShapes && expectedElems > 0 && observedElems < expectedElems * minLayerRatio;
    if (missingGroup || underSized) {
      incompleteLayerIndicesCount += 1;
    }
  }

  return {
    missingLayerIndicesCount: expectedLayers - seenLayers.size,
    missingLayerAttentionCount: requiresLayerAttention ? (expectedLayers - seenAttentionLayers.size) : 0,
    missingLayerFfnCount: requiresLayerFfn ? (expectedLayers - seenFfnLayers.size) : 0,
    incompleteLayerIndicesCount,
  };
}

function resolveEvidenceProvenance({ evidenceKind, truthEndpoint, sourceKind, truthMethod }) {
  if (evidenceKind === "none") return "none";
  if (truthEndpoint === "built-in") return "builtin-manifest";
  if (truthEndpoint === "huggingface" || truthEndpoint === "modelscope") return "remote-safetensors";
  if (sourceKind === "local directory" || truthMethod === "local-safetensors") return "local-safetensors";
  if (evidenceKind === "tensors") return "inline-tensors";
  if (evidenceKind === "skeleton") return "inline-skeleton";
  return "inline-summary";
}

function checkVersionBinding({ configCommit, configRevision, truthCommit, truthRevision }) {
  const normCommit = (value) => (typeof value === "string" && COMMIT_HASH_RE.test(value) ? value.toLowerCase() : null);
  const cfgHash = normCommit(configCommit) || normCommit(configRevision);
  const trHash = normCommit(truthCommit) || normCommit(truthRevision);
  if (cfgHash && trHash) return cfgHash === trHash;
  if (configCommit && truthCommit) return configCommit === truthCommit;
  return null;
}

function checkWholeModelMagnitude({ truth, normalized, expectedModelElements, physicalStorageBytes, bitPacked }) {
  if (!Number.isFinite(expectedModelElements) || expectedModelElements <= 0) return null;
  const observedStorage = Number.isFinite(truth?.parameterTotal) && truth.parameterTotal > 0
    ? truth.parameterTotal
    : null;
  const observedLogical = Number.isFinite(truth?.logicalParameterTotal) && truth.logicalParameterTotal > 0
    ? truth.logicalParameterTotal
    : observedStorage;

  if (physicalStorageBytes != null && physicalStorageBytes < expectedModelElements / 16) {
    return {
      expectedElements: expectedModelElements,
      observedStorageBytes: physicalStorageBytes,
      reason: "storage-bytes-too-small",
    };
  }
  if (observedStorage != null && observedStorage < expectedModelElements / 32) {
    return {
      expectedElements: expectedModelElements,
      observedElements: observedStorage,
      reason: "parameter-total-too-small",
    };
  }
  if (observedLogical != null) {
    // 1:1 scalar checkpoints (BF16/FP16/FP8/MXFP8) cover ~1.0x declared elements;
    // bit-packed formats without decoded logicalParameterTotal can store 4-8 params/I32.
    const hasExplicitLogical = Number.isFinite(truth?.logicalParameterTotal) && truth.logicalParameterTotal > 0;
    const minRatio = (!bitPacked || hasExplicitLogical) ? 0.70 : 0.12;
    if (observedLogical < expectedModelElements * minRatio) {
      return {
        expectedElements: expectedModelElements,
        observedElements: observedLogical,
        reason: "logical-parameters-incomplete",
      };
    }
  }
  return null;
}

/**
 * Assess checkpoint trustworthiness across independent axes:
 * 1) physical integrity (storageBytes, dtypeVerified, offsetsVerified),
 * 2) provenance & config/checkpoint revision binding,
 * 3) structural & per-layer element completeness against the declared architecture,
 * 4) whether the observed checkpoint is safe for whole-model deployment capacity.
 */
export function assessCheckpointCompleteness({
  graph,
  truth,
  normalized,
  hasBuilder = true,
  configValidation = null,
  truthStatus = null,
  truthDiagnostic = null,
  truthDiagnostics = null,
  truthPathAliases = [],
  sourceKind = null,
  truthEndpoint = null,
  configCommit = null,
  configRevision = null,
  truthCommit = null,
  truthRevision = null,
} = {}) {
  const physicalStatus = truthStatus || (truth ? "available" : "not-requested");
  const physicalStorageBytes = truth && Number.isFinite(truth.storageBytes) && truth.storageBytes > 0
    ? truth.storageBytes
    : null;
  const effectiveDiag = truthDiagnostic || truth?.diagnostic || null;
  const dtypeVerified = effectiveDiag && typeof effectiveDiag.dtypeVerified === "boolean"
    ? effectiveDiag.dtypeVerified
    : null;
  const offsetsVerified = effectiveDiag && typeof effectiveDiag.offsetsVerified === "boolean"
    ? effectiveDiag.offsetsVerified
    : null;

  if (!truth) {
    return {
      physicalStatus,
      physicalStorageBytes: null,
      dtypeVerified,
      offsetsVerified,
      evidenceKind: "none",
      provenance: "none",
      versionBound: null,
      structuralMatch: "not-applicable",
      missingGroups: [],
      shapeConflicts: [],
      missingLayerIndicesCount: 0,
      incompleteLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      capacityUsable: true,
      reason: null,
    };
  }

  const hasTensors = Array.isArray(truth.tensors) && truth.tensors.length > 0;
  const hasSkeleton = Boolean(truth.skeleton);
  const evidenceKind = hasTensors ? "tensors" : hasSkeleton ? "skeleton" : "summary-only";
  const provenance = resolveEvidenceProvenance({
    evidenceKind,
    truthEndpoint,
    sourceKind,
    truthMethod: truth.method || null,
  });
  const versionBound = checkVersionBinding({
    configCommit,
    configRevision,
    truthCommit,
    truthRevision: truthRevision ?? truth.revision ?? null,
  });

  let physicalReason = null;
  if (dtypeVerified === false || effectiveDiag?.capacityUsable === false) {
    physicalReason = dtypeVerified === false ? "unknown-dtype" : "unverified-offsets";
  } else if (offsetsVerified === false) {
    physicalReason = "unverified-offsets";
  } else if (versionBound === false) {
    physicalReason = "revision-mismatch";
  }

  const canCheckStructure = Boolean(hasBuilder && (!configValidation || configValidation.valid) && Array.isArray(graph?.nodes));
  const inventory = canCheckStructure ? buildRequiredWeightInventory(graph, normalized) : null;
  const bitPacked = isBitPackedCheckpoint(truth, normalized);

  if (evidenceKind === "summary-only") {
    const hasDtypeBreakdown = Boolean(
      truth.parameterCount
      && typeof truth.parameterCount === "object"
      && Object.values(truth.parameterCount).some((n) => Number.isFinite(n) && n > 0),
    );
    const hasTrustedProvenance = provenance === "builtin-manifest"
      || VERIFIED_SUMMARY_METHODS.has(String(truth.method || "").toLowerCase())
      || (hasDtypeBreakdown && Boolean(truth.generated || truth.source));
    const magnitudeConflict = inventory
      ? checkWholeModelMagnitude({
        truth,
        normalized,
        expectedModelElements: inventory.expectedModelElements,
        physicalStorageBytes,
        bitPacked,
      })
      : null;

    let structuralMatch = "summary-trusted";
    let summaryReason = null;
    if (magnitudeConflict) {
      structuralMatch = "conflict";
      summaryReason = "summary-size-mismatch";
    } else if (!hasTrustedProvenance) {
      structuralMatch = "unverified-summary";
      summaryReason = "unverified-summary";
    }
    const reason = physicalReason || summaryReason;
    return {
      physicalStatus,
      physicalStorageBytes,
      dtypeVerified,
      offsetsVerified,
      evidenceKind,
      provenance,
      versionBound,
      structuralMatch,
      missingGroups: [],
      shapeConflicts: magnitudeConflict ? [magnitudeConflict] : [],
      missingLayerIndicesCount: 0,
      incompleteLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      capacityUsable: reason == null,
      reason,
      ...(truthDiagnostics?.strategy ? { strategy: truthDiagnostics.strategy } : {}),
    };
  }

  if (!canCheckStructure) {
    return {
      physicalStatus,
      physicalStorageBytes,
      dtypeVerified,
      offsetsVerified,
      evidenceKind,
      provenance,
      versionBound,
      structuralMatch: "not-applicable",
      missingGroups: [],
      shapeConflicts: [],
      missingLayerIndicesCount: 0,
      incompleteLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      capacityUsable: physicalReason == null,
      reason: physicalReason,
    };
  }

  const { groups, expectedModelElements, expectedLayerElements, requiresLayerAttention, requiresLayerFfn } = inventory;
  const missingGroups = [];
  for (const [name, state] of Object.entries(groups)) {
    if (state.expected && state.bound.length === 0) {
      missingGroups.push(name);
    }
  }

  const shapeConflicts = [];
  for (const node of groups.embedding.bound) {
    const conflict = checkVocabMatrixConflict(node, normalized, "embedding");
    if (conflict) shapeConflicts.push(conflict);
  }
  for (const node of groups.output_head.bound) {
    const conflict = checkVocabMatrixConflict(node, normalized, "output_head");
    if (conflict) shapeConflicts.push(conflict);
  }

  const layerInspection = hasTensors
    ? inspectPerLayerTensors(truth, normalized, truthPathAliases, {
      requiresLayerAttention,
      requiresLayerFfn,
      expectedLayerElements,
      bitPacked,
    })
    : {
      missingLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      incompleteLayerIndicesCount: 0,
    };

  const magnitudeConflict = checkWholeModelMagnitude({
    truth,
    normalized,
    expectedModelElements,
    physicalStorageBytes,
    bitPacked,
  });

  let structuralMatch = "complete";
  let structuralReason = null;
  if (shapeConflicts.length > 0) {
    structuralMatch = "conflict";
    structuralReason = "shape-conflict";
  } else if (missingGroups.length > 0) {
    structuralMatch = "partial";
    structuralReason = "incomplete-checkpoint";
  } else if (layerInspection.missingLayerIndicesCount > 0) {
    structuralMatch = "partial";
    structuralReason = "missing-layers";
  } else if (layerInspection.incompleteLayerIndicesCount > 0) {
    structuralMatch = "partial";
    structuralReason = "incomplete-layers";
  } else if (magnitudeConflict) {
    structuralMatch = "partial";
    structuralReason = "incomplete-checkpoint";
  }

  const reason = physicalReason || structuralReason;
  const capacityUsable = reason == null;
  return {
    physicalStatus,
    physicalStorageBytes,
    dtypeVerified,
    offsetsVerified,
    evidenceKind,
    provenance,
    versionBound,
    structuralMatch,
    missingGroups,
    shapeConflicts,
    missingLayerIndicesCount: layerInspection.missingLayerIndicesCount,
    incompleteLayerIndicesCount: layerInspection.incompleteLayerIndicesCount,
    missingLayerAttentionCount: layerInspection.missingLayerAttentionCount,
    missingLayerFfnCount: layerInspection.missingLayerFfnCount,
    capacityUsable,
    reason,
    ...(truthDiagnostics?.strategy ? { strategy: truthDiagnostics.strategy } : {}),
  };
}
