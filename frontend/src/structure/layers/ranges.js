import { indexShareSourceLayerOf, layerScheduleOf } from "./schedule.js";

export function compactRanges(kinds) {
  if (!Array.isArray(kinds) || kinds.length === 0) return [];
  const ranges = [];
  let start = 0;
  for (let index = 1; index <= kinds.length; index += 1) {
    if (index === kinds.length || kinds[index] !== kinds[start]) {
      ranges.push({ start, end: index - 1, kind: kinds[start] });
      start = index;
    }
  }
  return ranges;
}

export function layerKinds(normalized, defaultKind) {
  const schedule = layerScheduleOf(normalized);
  if (schedule?.length) return schedule;
  if (!normalized.layers) return [];
  return Array.from({ length: normalized.layers }, () => defaultKind);
}

/** Folding signature suffix for QSA/DSA indexer mode and IndexShare source boundaries. */
export function indexShareFoldSuffix(attentionKind, index, indexerSchedule, indexShare) {
  if (attentionKind !== "qsa") return "";
  const indexerVariant = indexerSchedule?.length
    ? `:i${indexerSchedule[index] || "compute"}`
    : "";
  const indexShareSourceBoundary = indexShare
    && indexerSchedule?.[index] === "compute"
    && indexerSchedule?.[index + 1] === "reuse"
    ? ":idxsource"
    : "";
  return `${indexerVariant}${indexShareSourceBoundary}`;
}

/** Resolve the physical source layer for a layer reusing top-k indices (cycle 1 or cross-cycle). */
export function resolveLayerIndexSource(normalized, layerIndex, { indexerSchedule, indexShare, loopCycle = 0 } = {}) {
  if (loopCycle > 0) {
    const baseMode = indexerSchedule?.[layerIndex] || "compute";
    return baseMode === "compute" ? layerIndex : indexShareSourceLayerOf(normalized, layerIndex, indexerSchedule);
  }
  return indexShare ? indexShareSourceLayerOf(normalized, layerIndex, indexerSchedule) : null;
}
