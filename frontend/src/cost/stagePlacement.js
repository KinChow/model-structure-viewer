// Shared pipeline-stage placement helpers used consistently by parallel projection,
// PD transfer mapping, and per-node lens weight attribution.
import { LAYER_INDEX_RE } from "../shared/modulePath.js";

/** Layer index range [start, end] (inclusive) owned by pipeline stage `stage`. */
export function stageLayerBounds(stage, layers, pp) {
  return {
    start: Math.floor((stage * layers) / pp),
    end: Math.floor(((stage + 1) * layers) / pp) - 1,
  };
}

/** Pipeline stage index for non-layer modules (embeddings -> stage 0, head/MTP -> last stage). */
export function stageIndexForNonLayerPath(rawPath, pp = 1) {
  if (pp <= 1) return 0;
  const path = String(rawPath || "").toLowerCase();
  if (/(lm_head|output_head|language_model_head|(?:^|\.)(?:mtp|dfly_layers)(?:\.|$))/.test(path)) return pp - 1;
  if (/(final_norm|norm$)/.test(path)) return pp - 1;
  return 0;
}

/** Extract inclusive layer span `{ start, end }` for a layer / repeated layer-group node, or null. */
export function layerSpanForNode(node) {
  const range = node?.attributes?.range;
  if (typeof range === "string" && /^\d+\.\.\d+$/.test(range)) {
    const [start, end] = range.split("..").map(Number);
    return { start, end };
  }
  const path = String(node?.id || "");
  if (/(^|\.)(?:mtp|dfly_layers)(\.|$)/.test(path)) return null;
  const match = path.match(LAYER_INDEX_RE);
  if (match && !/(^|\.)experts(\.|$)/.test(path) && Number.isFinite(node?.repeat) && node.repeat > 1) {
    const start = Number(match[1]);
    return { start, end: start + node.repeat - 1 };
  }
  if (!/(^|\.)experts(\.|$)/.test(path) && Number.isFinite(node?.repeat) && node.repeat > 1 && node?.children?.length === 1) {
    const childMatch = String(node.children[0]?.id || "").match(LAYER_INDEX_RE);
    if (childMatch) {
      const start = Number(childMatch[1]);
      return { start, end: start + node.repeat - 1 };
    }
  }
  return null;
}

/**
 * Fraction [0, 1] of an accounting pool/buffer `scope` residing on pipeline `stage`.
 * Guarantees exact partition conservation across stages 0..pp-1.
 */
export function stageFractionForScope(scope, stage, layers, pp = 1) {
  if (pp <= 1) return stage === 0 ? 1 : 0;
  if (scope?.placement === "last") return stage === pp - 1 ? 1 : 0;
  if (!scope || scope.placement === "first") return stage === 0 ? 1 : 0;
  const totalLayers = Number.isFinite(layers) && layers > 0 ? layers : (scope.end + 1);
  if (!Number.isFinite(totalLayers) || totalLayers <= 0) return stage === 0 ? 1 : 0;
  const spanLen = scope.end - scope.start + 1;
  if (!Number.isFinite(spanLen) || spanLen <= 0) return 0;
  const bounds = stageLayerBounds(stage, totalLayers, pp);
  const overlap = Math.max(0, Math.min(scope.end, bounds.end) - Math.max(scope.start, bounds.start) + 1);
  return overlap / spanLen;
}

/**
 * Compute only the non-empty stage overlaps `[{ stage, overlap }]` for `layerSpan`.
 * Runs in O(touched stages) instead of scanning all PP stages when PP is large.
 */
export function stageOverlapsForSpan(layerSpan, layerCount, pp = 1) {
  if (!layerSpan) return [];
  if (!Number.isFinite(layerCount) || layerCount <= 0) {
    return [{ stage: 0, overlap: Math.max(1, layerSpan.end - layerSpan.start + 1) }];
  }
  if (pp <= 1) {
    const overlap = Math.max(0, Math.min(layerSpan.end, layerCount - 1) - Math.max(layerSpan.start, 0) + 1);
    return overlap > 0 ? [{ stage: 0, overlap }] : [];
  }
  const firstStage = Math.max(0, Math.min(pp - 1, Math.floor((layerSpan.start * pp) / layerCount)));
  const lastStage = Math.max(firstStage, Math.min(pp - 1, Math.floor(((layerSpan.end + 1) * pp) / layerCount)));
  const overlaps = [];
  for (let stage = firstStage; stage <= lastStage; stage += 1) {
    const bounds = stageLayerBounds(stage, layerCount, pp);
    const overlap = Math.max(0, Math.min(layerSpan.end, bounds.end) - Math.max(layerSpan.start, bounds.start) + 1);
    if (overlap > 0) overlaps.push({ stage, overlap });
  }
  return overlaps;
}

/**
 * Sparse stage shares `[{ stage, share }]` for an accounting pool or buffer `scope`.
 * Shared by parallel stage projection and PD KV/state transfer so both skip disjoint
 * stages identically and avoid O(PP) scans per pool when PP is large.
 */
export function stageSharesForScope(scope, layers, pp = 1) {
  if (pp <= 1) return [{ stage: 0, share: 1 }];
  if (scope?.placement === "last") return [{ stage: pp - 1, share: 1 }];
  if (!scope || scope.placement === "first") return [{ stage: 0, share: 1 }];
  const totalLayers = Number.isFinite(layers) && layers > 0 ? layers : (scope.end + 1);
  if (!Number.isFinite(totalLayers) || totalLayers <= 0) return [{ stage: 0, share: 1 }];
  const spanLen = scope.end - scope.start + 1;
  if (!Number.isFinite(spanLen) || spanLen <= 0) return [];
  return stageOverlapsForSpan({ start: scope.start, end: scope.end }, totalLayers, pp)
    .map(({ stage, overlap }) => ({ stage, share: overlap / spanLen }));
}
