// Pure structure analysis capabilities contract shared by structure, cost, and UI.
// Single authoritative source for deciding whether a structure supports forward cost,
// structural exploration, and physical checkpoint storage reporting.
import {
  isCheckpointSkeletonGraph,
  isIncompleteConfigGraph,
  isUnsupportedArchitectureGraph,
} from "./graph/selectors.js";

function hasForwardChildren(graph) {
  if (!Array.isArray(graph?.nodes) || graph.nodes.length === 0) return false;
  const rootId = graph.root_id || graph.nodes.find((node) => node.parent_id == null)?.id || "root";
  return graph.nodes.some(
    (node) => node.id !== rootId
      && node.type !== "checkpoint-gaps"
      && node.attributes?.execution_role !== "diagnostic",
  );
}

function hasPhysicalStorageEvidence(structure) {
  const summary = structure?.summary || {};
  const truthStatus = structure?.source?.checkpoint_truth;
  const authoritative = truthStatus == null || truthStatus === "available";
  if (!authoritative) return false;
  if (Number.isFinite(summary.parameters_storage_bytes) && summary.parameters_storage_bytes > 0) {
    return true;
  }
  if (Number.isFinite(summary.parameters_storage_total) && summary.parameters_storage_total > 0) {
    return true;
  }
  if (summary.parameters_by_dtype && Object.values(summary.parameters_by_dtype).some((n) => Number.isFinite(n) && n > 0)) {
    return true;
  }
  return false;
}

/**
 * Derive capabilities directly from materialized graph, builder availability,
 * config validation contract, and checkpoint physical storage evidence.
 */
export function deriveStructureCapabilities({
  graph,
  hasBuilder = true,
  configValidation = null,
  physicalStorage = false,
  diagnostics = null,
} = {}) {
  if (!graph?.nodes?.length) {
    return {
      forward: false,
      structure: false,
      physicalStorage: Boolean(physicalStorage),
      reason: "empty-graph",
    };
  }
  if (isCheckpointSkeletonGraph(graph)) {
    return {
      forward: false,
      structure: true,
      physicalStorage: Boolean(physicalStorage),
      reason: "checkpoint-skeleton",
    };
  }
  const hasChildren = hasForwardChildren(graph);
  const unsupported = !hasBuilder
    || isUnsupportedArchitectureGraph(graph)
    || (Array.isArray(diagnostics?.unsupported) && diagnostics.unsupported.length > 0 && !hasChildren);
  if (unsupported) {
    return {
      forward: false,
      structure: false,
      physicalStorage: Boolean(physicalStorage),
      reason: "unsupported-architecture",
    };
  }
  const incompleteConfig = isIncompleteConfigGraph(graph)
    || (configValidation != null && configValidation.valid === false)
    || (diagnostics?.config_validation != null && diagnostics.config_validation.valid === false);
  if (incompleteConfig) {
    return {
      forward: false,
      structure: hasChildren,
      physicalStorage: Boolean(physicalStorage),
      reason: "incomplete-config",
    };
  }
  if (diagnostics?.layer_conservation?.conserved === false) {
    return {
      forward: false,
      structure: hasChildren,
      physicalStorage: Boolean(physicalStorage),
      reason: "layer-conservation-mismatch",
    };
  }
  if (!hasChildren) {
    return {
      forward: false,
      structure: false,
      physicalStorage: Boolean(physicalStorage),
      reason: "unsupported-architecture",
    };
  }
  return {
    forward: true,
    structure: true,
    physicalStorage: Boolean(physicalStorage),
    reason: null,
  };
}

/**
 * Determine what analysis capabilities a materialized model structure supports:
 * - forward: verified forward computation graph (compute, roofline, deployment fit, max context)
 * - structure: meaningful module hierarchy (forward model, partial config model, or checkpoint skeleton)
 * - physicalStorage: authoritative checkpoint physical storage / parameter evidence
 * - reason: null when forward is supported, or a machine-readable capability limit code
 */
export function resolveStructureCapabilities(structure) {
  if (structure?.capabilities && typeof structure.capabilities === "object") {
    return structure.capabilities;
  }
  return deriveStructureCapabilities({
    graph: structure?.graph,
    hasBuilder: true,
    configValidation: structure?.source?.diagnostics?.config_validation ?? null,
    physicalStorage: hasPhysicalStorageEvidence(structure),
    diagnostics: structure?.source?.diagnostics || {},
  });
}

/** Convenience predicate: true iff forward cost, roofline, and deployment fit are valid. */
export function canAnalyzeForward(structure) {
  return resolveStructureCapabilities(structure).forward;
}
