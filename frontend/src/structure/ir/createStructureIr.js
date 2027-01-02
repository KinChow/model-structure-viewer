import { collectDiagnostics } from "../diagnostics/collectDiagnostics.js";

const RANGE_RE = /^(\d+)\.\.(\d+)$/;
const NON_TEXT_DECODER_RE = /(?:^|\.)(?:visual|vision_tower|vision|vit|mtp|dspark|draft)(?:\.|$)/i;

/**
 * Inspect built IR decoder layer-groups to distinguish:
 * - declaredPhysicalLayers: config num_hidden_layers
 * - physicalLayers: unique resident physical layer indices materialized in decoder stacks
 * - executedLayers: total executed decoder layers across repeats/loop cycles
 * - foldedGroups: number of folded layer-group nodes in the graph
 * - conserved: whether every declared physical layer [0..L-1] is materialized
 */
export function summarizeLayerConservation(network, normalized, resolved) {
  const declared = Number.isSafeInteger(normalized?.layers) && normalized.layers > 0
    ? normalized.layers
    : null;
  const physicalIds = new Set();
  let executedLayers = 0;
  let foldedGroups = 0;
  let outOfBounds = false;

  function walk(spec, inExcludedSubtree = false) {
    if (!spec) return;
    const id = String(spec.id || "");
    const excluded = inExcludedSubtree
      || spec.type === "vision"
      || NON_TEXT_DECODER_RE.test(id);
    if (!excluded && spec.type === "layer-group") {
      foldedGroups += 1;
      const rangeStr = spec.attributes?.physical_range || spec.attributes?.range;
      const match = RANGE_RE.exec(String(rangeStr || ""));
      if (match) {
        const start = Number(match[1]);
        const end = Number(match[2]);
        const span = end >= start ? (end - start + 1) : 0;
        executedLayers += Number.isSafeInteger(spec.repeat) && spec.repeat > 0 ? spec.repeat : span;
        if (spec.attributes?.weight_resident !== false) {
          for (let idx = start; idx <= end; idx += 1) {
            if (declared != null && (idx < 0 || idx >= declared)) outOfBounds = true;
            physicalIds.add(idx);
          }
        }
      }
      return;
    }
    for (const child of spec.children || []) {
      walk(child, excluded);
    }
  }

  walk(network, false);
  const physicalLayers = physicalIds.size;
  const applicable = resolved?.resolution === "architecture-alias" && declared != null;
  let conserved = true;
  if (applicable) {
    if (outOfBounds || physicalLayers !== declared) {
      conserved = false;
    } else {
      for (let idx = 0; idx < declared; idx += 1) {
        if (!physicalIds.has(idx)) {
          conserved = false;
          break;
        }
      }
    }
  }

  return {
    declaredPhysicalLayers: declared,
    physicalLayers,
    executedLayers,
    foldedGroups,
    conserved,
  };
}

export function createStructureIr({ network, normalized, resolved, configValidation, options = {} }) {
  const layerConservation = summarizeLayerConservation(network, normalized, resolved);
  return {
    version: 3,
    strategy: resolved?.resolution === "unsupported"
      ? "unsupported-architecture"
      : "frontend-architecture-template",
    network,
    normalized,
    resolved,
    configValidation,
    layerConservation,
    options,
    diagnostics: collectDiagnostics({ network, normalized, resolved, configValidation, layerConservation }),
  };
}
