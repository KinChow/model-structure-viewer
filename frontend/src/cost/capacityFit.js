// Pure stage VRAM capacity, deployment fit, rank availability, and max-context calculations.
import { expertShardDivisor } from "./sharding.js";
import { normalizeParallelPlan } from "./parallelPlan.js";

function positiveNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function isValidOptionalNonNegative(value) {
  return value === undefined || (typeof value === "number" && Number.isFinite(value) && value >= 0);
}

const STAGE_MEMORY_COMPONENTS = [
  "weightBytes",
  "weightWorstBytes",
  "kvBytes",
  "boundedKvBytes",
  "stateBytes",
  "speculativeStateBytes",
  "bufferBytes",
];

function hasInvalidStageMemoryComponent(stage) {
  for (const key of STAGE_MEMORY_COMPONENTS) {
    const value = stage[key];
    if (value === undefined) continue;
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return true;
  }
  return false;
}

/** Combine two three-valued fit outcomes (confirmed false beats unknown). */
export function combineThreeValuedFit(left, right) {
  if (left === false || right === false) return false;
  if (left === true && right === true) return true;
  return null;
}

/** Expert groups share TP/DP ranks. Pipeline stages cannot lend ranks to each other. */
export function ranksAvailable(plan) {
  const ranks = (plan.tp ?? 1) * (plan.dp ?? 1);
  return ranks % expertShardDivisor(plan).divisor === 0;
}

/** Worst-rank per-card VRAM for a single projected stage (consistent with Fit & Max Context). */
export function stagePeakVramBytes(stage) {
  if (!stage || hasInvalidStageMemoryComponent(stage)) return null;
  if (stage.worstTotalBytes !== undefined) {
    return Number.isFinite(stage.worstTotalBytes) && stage.worstTotalBytes >= 0 ? stage.worstTotalBytes : null;
  }
  if (!Number.isFinite(stage.totalBytes) || stage.totalBytes < 0) return null;
  if (stage.weightWorstBytes === null) return null;
  if (stage.weightWorstBytes === undefined) return stage.totalBytes;
  if (!Number.isFinite(stage.weightWorstBytes) || stage.weightWorstBytes < 0) return null;
  const avgWeight = Number.isFinite(stage.weightBytes) ? stage.weightBytes : 0;
  const peak = stage.totalBytes + (stage.weightWorstBytes - avgWeight);
  return Number.isFinite(peak) && peak >= 0 ? peak : null;
}

/** Worst-rank peak per-card VRAM across all projected stages; null if any stage is unknown. */
export function peakCardVramForStages(stages) {
  if (!Array.isArray(stages) || stages.length === 0) return null;
  let peak = -Infinity;
  for (const stage of stages) {
    const worst = stagePeakVramBytes(stage);
    if (worst == null) return null;
    if (worst > peak) peak = worst;
  }
  return Number.isFinite(peak) ? peak : null;
}

/** Centralized per-card Fit check: compares worst-rank residency against chip capacity (stage-order invariant). */
export function planFitsCard(projection, capacityBytes) {
  if (projection == null) return undefined;
  if (!projection.ok || (projection.plan && !ranksAvailable(projection.plan))) return null;
  if (!positiveNumber(capacityBytes) || !projection.stages?.length) return null;
  let fit = true;
  for (const stage of projection.stages) {
    const worst = stagePeakVramBytes(stage);
    if (worst == null) {
      fit = null;
      continue;
    }
    const margin = stage.placementUncertainty || 0;
    if (worst - margin > capacityBytes) return false;
    if (worst + margin > capacityBytes) fit = null;
  }
  return fit;
}

/** Given stage projections, the most constrained stage determines max context length. */
export function maxContextForStages(stages = [], { capacityBytes, sequence = 1, plan, topologyFit = true } = {}) {
  if (topologyFit === false || (plan && !ranksAvailable(plan))) return null;
  if (!positiveNumber(capacityBytes) || !positiveNumber(sequence) || stages.length === 0) return null;
  // Strictly distinguish "not applicable" (undefined) / known zero (0) from
  // explicitly unknown (null) on any memory component that contributes to headroom.
  const hasUnknownComponent = stages.some((stage) => (
    !stage
    || stage.weightBytes == null
    || stage.kvBytes == null
    || !isValidOptionalNonNegative(stage.weightBytes)
    || !isValidOptionalNonNegative(stage.weightWorstBytes)
    || !isValidOptionalNonNegative(stage.kvBytes)
    || !isValidOptionalNonNegative(stage.boundedKvBytes)
    || !isValidOptionalNonNegative(stage.stateBytes)
    || !isValidOptionalNonNegative(stage.speculativeStateBytes)
    || !isValidOptionalNonNegative(stage.bufferBytes)
    || stage.placementUncertainty > 0
  ));
  if (hasUnknownComponent) return null;
  const limits = stages.map((stage) => {
    const fixedBytes = (stage.weightWorstBytes ?? stage.weightBytes) + (stage.stateBytes || 0)
      + (stage.speculativeStateBytes || 0) + (stage.bufferBytes || 0)
      + (stage.boundedKvBytes || 0);
    if (fixedBytes > capacityBytes) return 0;
    const kvPerContextToken = (stage.kvBytes - (stage.boundedKvBytes || 0)) / sequence;
    if (!positiveNumber(kvPerContextToken)) return null;
    return Math.max(0, Math.floor((capacityBytes - fixedBytes) / kvPerContextToken));
  }).filter((value) => value != null);
  return limits.length ? Math.min(...limits) : null;
}

/** Validate disaggregated PD prefill/decode parallel plans; each side may use distinct TP/PP/DP. */
export function validatePdPlan(pdPlan = {}, config = {}) {
  const prefill = normalizeParallelPlan(pdPlan.prefill_plan || pdPlan.prefillPlan || {}, config);
  const decode = normalizeParallelPlan(pdPlan.decode_plan || pdPlan.decodePlan || {}, config);
  return {
    ok: prefill.ok && decode.ok,
    errors: [
      ...prefill.errors.map((error) => ({ code: "plan.pdWrap", params: { phase: "prefill" }, inner: error })),
      ...decode.errors.map((error) => ({ code: "plan.pdWrap", params: { phase: "decode" }, inner: error })),
    ],
    prefillPlan: prefill.plan,
    decodePlan: decode.plan,
  };
}
