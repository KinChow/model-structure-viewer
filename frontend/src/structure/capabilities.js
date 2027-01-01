// Pure structure analysis capabilities contract shared by structure, cost, and UI.
import {
  isCheckpointSkeletonGraph,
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
 * Determine what analysis capabilities a materialized model structure supports:
 * - forward: verified forward computation graph (compute, roofline, deployment fit, max context)
 * - structure: meaningful module hierarchy (forward model or checkpoint skeleton)
 * - physicalStorage: authoritative checkpoint physical storage / parameter evidence
 * - reason: null when forward is supported, or a machine-readable capability limit code
 */
export function resolveStructureCapabilities(structure) {
  if (structure?.capabilities && typeof structure.capabilities === "object") {
    return structure.capabilities;
  }
  const graph = structure?.graph;
  const physicalStorage = hasPhysicalStorageEvidence(structure);
  if (!graph?.nodes?.length) {
    return {
      forward: false,
      structure: false,
      physicalStorage,
      reason: "empty-graph",
    };
  }
  if (isCheckpointSkeletonGraph(graph)) {
    return {
      forward: false,
      structure: true,
      physicalStorage,
      reason: "checkpoint-skeleton",
    };
  }
  const diagnostics = structure?.source?.diagnostics || {};
  const unsupported = isUnsupportedArchitectureGraph(graph)
    || (Array.isArray(diagnostics.unsupported) && diagnostics.unsupported.length > 0 && !hasForwardChildren(graph));
  if (unsupported) {
    return {
      forward: false,
      structure: false,
      physicalStorage,
      reason: "unsupported-architecture",
    };
  }
  return {
    forward: true,
    structure: true,
    physicalStorage,
    reason: null,
  };
}

/** Convenience predicate: true iff forward cost, roofline, and deployment fit are valid. */
export function canAnalyzeForward(structure) {
  return resolveStructureCapabilities(structure).forward;
}
