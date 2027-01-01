// Offline graph builders use the same artifact contract as the browser.
// Keep this module independent of source adapters, network clients and UI packages.
import { issueError } from "../shared/issueError.js";

export const CHECKPOINT_TRUTH_STATUS = {
  AVAILABLE: "available",
  PARTIAL: "partial",
  EMPTY: "empty",
  UNAVAILABLE: "unavailable",
  UNVERIFIED: "unverified",
  NOT_REQUESTED: "not-requested",
};

export function statusForTruth(truth) {
  if (truth?.status && truth.status !== CHECKPOINT_TRUTH_STATUS.AVAILABLE) {
    return truth.status;
  }
  // truth.skeleton = 离线证据文件形态（fetch-evidence --headers 产物，
  // 已折叠的 SkeletonNode），与 tensors 形态等价（N2-2）
  if (truth?.tensors?.length > 0) return CHECKPOINT_TRUTH_STATUS.AVAILABLE;
  if (truth?.skeleton) return CHECKPOINT_TRUTH_STATUS.AVAILABLE;
  // header-truth.json：只存 parameterTotal，不落逐张量表（轻量 sidecar）。
  if (Number.isFinite(truth?.parameterTotal) && truth.parameterTotal > 0) return CHECKPOINT_TRUTH_STATUS.AVAILABLE;
  if (truth) return CHECKPOINT_TRUTH_STATUS.EMPTY;
  return CHECKPOINT_TRUTH_STATUS.UNAVAILABLE;
}

export function createModelArtifacts({
  config,
  modelId = null,
  revision = null,
  source = "config",
  checkpointTruth = null,
  checkpointTruthStatus = checkpointTruth == null
    ? CHECKPOINT_TRUTH_STATUS.NOT_REQUESTED
    : statusForTruth(checkpointTruth),
  checkpointTruthError = checkpointTruth?.error ?? null,
  checkpointTruthDiagnostic = checkpointTruth?.diagnostic ?? null,
  configEndpoint = null,
  configRevision = revision,
  configCommit = null,
  checkpointTruthEndpoint = null,
  checkpointTruthRevision = null,
  checkpointTruthCommit = null,
  sourceRef = null,
}) {
  if (!config || typeof config !== "object" || Array.isArray(config)) throw issueError("model.invalidConfig");
  const effectiveTruth = checkpointTruthStatus === CHECKPOINT_TRUTH_STATUS.AVAILABLE
    ? checkpointTruth
    : null;
  return {
    config,
    modelId,
    revision,
    source: typeof source === "string" ? { kind: source } : source,
    checkpointTruth: effectiveTruth,
    checkpointTruthStatus,
    checkpointTruthError,
    checkpointTruthDiagnostic,
    configEndpoint,
    configRevision,
    configCommit,
    checkpointTruthEndpoint,
    checkpointTruthRevision,
    checkpointTruthCommit,
    sourceRef,
  };
}
