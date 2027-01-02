// Checkpoint trustworthiness policy layer: combines physical integrity, provenance
// & revision binding, structural/per-layer/projection completeness (from
// checkpointInventory.js), and summary consistency into a single auditable decision.
import {
  buildRequiredWeightInventory,
  checkSummaryStorageConsistency,
  inspectPerLayerSkeleton,
  inspectPerLayerTensors,
  isBitPackedCheckpoint,
} from "./checkpointInventory.js";

const COMMIT_HASH_RE = /^[\da-f]{40}$/i;
const VERIFIED_SUMMARY_METHODS = new Set([
  "range-verified",
  "safetensors-headers",
  "header-truth",
  "skeleton-truth",
]);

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

function checkWholeModelMagnitude({ truth, expectedModelElements, physicalStorageBytes, bitPacked }) {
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
    const hasExplicitLogical = Number.isFinite(truth?.logicalParameterTotal) && truth.logicalParameterTotal > 0;
    const minRatio = (!bitPacked || hasExplicitLogical) ? 0.80 : 0.12;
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

function evaluateSummaryOnlyEvidence({
  truth,
  inventory,
  provenance,
  physicalStatus,
  physicalStorageBytes,
  dtypeVerified,
  offsetsVerified,
  versionBound,
  physicalReason,
  bitPacked,
  truthDiagnostics,
}) {
  const hasDtypeBreakdown = Boolean(
    truth.parameterCount
    && typeof truth.parameterCount === "object"
    && Object.values(truth.parameterCount).some((n) => Number.isFinite(n) && n > 0),
  );
  const method = String(truth.method || "").toLowerCase();
  const hasTrustedProvenance = provenance === "builtin-manifest"
    || VERIFIED_SUMMARY_METHODS.has(method)
    || (hasDtypeBreakdown && Boolean(truth.generated && truth.source));
  const summaryConsistencyConflict = checkSummaryStorageConsistency(truth, physicalStorageBytes);
  const magnitudeConflict = inventory
    ? checkWholeModelMagnitude({
      truth,
      expectedModelElements: inventory.expectedModelElements,
      physicalStorageBytes,
      bitPacked,
    })
    : null;

  const conflicts = [summaryConsistencyConflict, magnitudeConflict].filter(Boolean);
  let structuralMatch = "summary-trusted";
  let summaryReason = null;
  if (conflicts.length > 0) {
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
    evidenceKind: "summary-only",
    provenance,
    versionBound,
    structuralMatch,
    missingGroups: [],
    shapeConflicts: conflicts,
    missingLayerIndicesCount: 0,
    incompleteLayerIndicesCount: 0,
    missingLayerAttentionCount: 0,
    missingLayerFfnCount: 0,
    capacityUsable: reason == null,
    reason,
    ...(truthDiagnostics?.strategy ? { strategy: truthDiagnostics.strategy } : {}),
  };
}

/**
 * Assess checkpoint trustworthiness across independent axes:
 * 1) physical integrity (storageBytes, dtypeVerified, offsetsVerified),
 * 2) provenance & config/checkpoint revision binding,
 * 3) structural, per-layer, projection-level & 2D shape completeness,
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
    return evaluateSummaryOnlyEvidence({
      truth,
      inventory,
      provenance,
      physicalStatus,
      physicalStorageBytes,
      dtypeVerified,
      offsetsVerified,
      versionBound,
      physicalReason,
      bitPacked,
      truthDiagnostics,
    });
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

  const {
    groups,
    expectedModelElements,
    expectedLayerElements,
    expectedLayerProjections,
    requiresLayerAttention,
    requiresLayerFfn,
  } = inventory;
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
  const summaryConsistencyConflict = checkSummaryStorageConsistency(truth, physicalStorageBytes);
  if (summaryConsistencyConflict) shapeConflicts.push(summaryConsistencyConflict);

  const layerInspection = hasTensors
    ? inspectPerLayerTensors(truth, normalized, truthPathAliases, {
      requiresLayerAttention,
      requiresLayerFfn,
      expectedLayerElements,
      expectedLayerProjections,
      bitPacked,
    })
    : inspectPerLayerSkeleton(truth.skeleton, normalized, truthPathAliases, {
      requiresLayerAttention,
      requiresLayerFfn,
    });

  if (Array.isArray(layerInspection.shapeConflicts) && layerInspection.shapeConflicts.length > 0) {
    shapeConflicts.push(...layerInspection.shapeConflicts);
  }

  const magnitudeConflict = checkWholeModelMagnitude({
    truth,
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
