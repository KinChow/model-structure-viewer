import {
  fetchBuiltinConfigApi,
  fetchBuiltinSkeletonTruthApi,
  fetchBuiltinSourceRefApi,
} from "../api/client.js";
import { fetchHfConfigDirect, resolveEndpoint, revisionForEndpoint } from "../api/hf.js";
import { fetchCheckpointTruth } from "./checkpointTruth.js";
import { readLocalSafetensorsHeaders, resolveLocalConfigContext } from "./safetensorsReader.js";
import { issueError } from "../i18n/format.js";

export const CHECKPOINT_TRUTH_STATUS = {
  AVAILABLE: "available",
  PARTIAL: "partial",
  EMPTY: "empty",
  UNAVAILABLE: "unavailable",
  UNVERIFIED: "unverified",
  NOT_REQUESTED: "not-requested",
};

const REMOTE_REQUEST_TIMEOUT_MS = 10000;

function remoteEndpoints(endpoint) {
  const primary = endpoint || "huggingface";
  return primary === "huggingface" ? ["huggingface", "modelscope"] : [primary];
}

function commitId(value) {
  return /^[\da-f]{40}$/i.test(value || "") ? value.toLowerCase() : null;
}

function statusForTruth(truth) {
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

function statusForProvidedTruth(truth) {
  if (truth == null) return CHECKPOINT_TRUTH_STATUS.NOT_REQUESTED;
  return statusForTruth(truth);
}

async function withTimeout(request, signal, label) {
  signal?.throwIfAborted();
  const controller = new AbortController();
  const cancel = () => controller.abort(signal.reason);
  signal?.addEventListener("abort", cancel, { once: true });
  const timer = setTimeout(
    () => controller.abort(new Error(`${label} request timed out`)),
    REMOTE_REQUEST_TIMEOUT_MS,
  );
  try {
    const aborted = new Promise((_, reject) => {
      controller.signal.addEventListener("abort", () => reject(controller.signal.reason), { once: true });
    });
    return await Promise.race([request(controller.signal), aborted]);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", cancel);
  }
}

export function createModelArtifacts({
  config,
  modelId = null,
  revision = null,
  source = "config",
  checkpointTruth = null,
  checkpointTruthStatus = statusForProvidedTruth(checkpointTruth),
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

/** Resolve a deferred checkpoint lookup without rebuilding the config path. */
export async function resolveDeferredCheckpointTruth(artifacts, { fetchTruth = fetchCheckpointTruth, signal } = {}) {
  if (!artifacts?.deferredTruth) return artifacts;
  const { endpoint } = artifacts.deferredTruth;
  return withRemoteTruth(artifacts, { endpoint, fetchTruth, signal });
}

async function loadRemoteTruth({ modelId, endpoint, revision, fetchTruth, signal }) {
  if (!modelId) {
    return { truth: null, status: CHECKPOINT_TRUTH_STATUS.NOT_REQUESTED, error: null, diagnostic: null };
  }
  const { hubUrl, resolvePrefix } = resolveEndpoint(endpoint);
  try {
    const truth = await withTimeout(
      (requestSignal) => fetchTruth({ modelId, revision, hubUrl, resolvePrefix, signal: requestSignal }),
      signal,
      "Checkpoint metadata",
    );
    const status = statusForTruth(truth);
    return {
      truth: status === CHECKPOINT_TRUTH_STATUS.AVAILABLE ? truth : null,
      status,
      error: truth?.error || null,
      diagnostic: truth?.diagnostic || null,
    };
  } catch (error) {
    signal?.throwIfAborted();
    return {
      truth: null,
      status: CHECKPOINT_TRUTH_STATUS.UNAVAILABLE,
      error: error?.message || String(error),
      diagnostic: null,
    };
  }
}

async function withRemoteTruth(artifacts, { endpoint, fetchTruth, signal }) {
  const { modelId, revision, configCommit } = artifacts;
  let checkpoint = null;
  let checkpointTruthEndpoint = null;
  let checkpointTruthRevision = null;
  let lastError = null;
  let lastDiagnostic = null;
  for (const candidate of remoteEndpoints(endpoint)) {
    const candidateRevision = configCommit || revisionForEndpoint(candidate, revision);
    if (candidate !== endpoint && !configCommit) {
      // A branch name on a mirror does not identify the config's snapshot.
      // Never overwrite the last actually attempted endpoint/revision, and
      // preserve an authoritative partial diagnosis (e.g. missing shards).
      const skippedDiagnostic = {
        ...(lastDiagnostic || checkpoint?.diagnostic || {}),
        skippedEndpoint: candidate,
        ...((lastDiagnostic || checkpoint?.diagnostic) ? {} : { reason: "mirror-skipped-unverified-commit" }),
      };
      if (!checkpoint) {
        checkpoint = {
          truth: null,
          status: CHECKPOINT_TRUTH_STATUS.UNVERIFIED,
          error: null,
          diagnostic: skippedDiagnostic,
        };
      } else if (checkpoint.status === CHECKPOINT_TRUTH_STATUS.PARTIAL) {
        checkpoint = { ...checkpoint, diagnostic: skippedDiagnostic };
      } else {
        checkpoint = {
          ...checkpoint,
          truth: null,
          status: CHECKPOINT_TRUTH_STATUS.UNVERIFIED,
          diagnostic: skippedDiagnostic,
        };
      }
      lastDiagnostic = skippedDiagnostic;
      break;
    }
    checkpointTruthEndpoint = candidate;
    checkpointTruthRevision = candidateRevision;
    checkpoint = await loadRemoteTruth({ modelId, endpoint: candidate, revision: candidateRevision, fetchTruth, signal });
    if (checkpoint.status === CHECKPOINT_TRUTH_STATUS.AVAILABLE) break;
    lastError = checkpoint.error || lastError;
    lastDiagnostic = checkpoint.diagnostic || lastDiagnostic;
  }
  if (lastError && checkpoint?.status === CHECKPOINT_TRUTH_STATUS.EMPTY) {
    checkpoint = { ...checkpoint, status: CHECKPOINT_TRUTH_STATUS.UNAVAILABLE };
  }
  return createModelArtifacts({
    ...artifacts,
    checkpointTruth: checkpoint?.truth || null,
    checkpointTruthStatus: checkpoint?.status || CHECKPOINT_TRUTH_STATUS.UNAVAILABLE,
    checkpointTruthError: checkpoint?.status === CHECKPOINT_TRUTH_STATUS.AVAILABLE ? null : lastError,
    checkpointTruthDiagnostic: checkpoint?.diagnostic || lastDiagnostic || null,
    checkpointTruthEndpoint,
    checkpointTruthRevision,
    checkpointTruthCommit: checkpoint?.status === CHECKPOINT_TRUTH_STATUS.AVAILABLE
      ? configCommit : null,
  });
}

async function loadRemoteConfig({ modelId, endpoint, revision, fetchHfConfig, signal }) {
  const failures = [];
  for (const candidate of remoteEndpoints(endpoint)) {
    const candidateRevision = revisionForEndpoint(candidate, revision);
    try {
      let configCommit = commitId(candidateRevision);
      const config = await withTimeout(
        (requestSignal) => fetchHfConfig({
          modelId,
          revision: candidateRevision,
          endpoint: candidate,
          signal: requestSignal,
          onCommit: (value) => { configCommit = commitId(value) || configCommit; },
        }),
        signal,
        "Model config",
      );
      return { config, endpoint: candidate, revision: candidateRevision, configCommit };
    } catch (error) {
      signal?.throwIfAborted();
      failures.push(`${candidate}: ${error.message}`);
    }
  }
  throw issueError("model.remoteConfigFailed", { modelId, detail: failures.join("; ") });
}

/**
 * Resolve every supported model entry into one artifact bundle.
 * Source-specific fallback policy stays here; structure construction does not
 * need to know whether the bundle came from HF, a built-in catalog, or local.
 */
export async function loadModelArtifacts(
  payload,
  {
    fetchBuiltinConfig = fetchBuiltinConfigApi,
    fetchBuiltinSkeletonTruth = fetchBuiltinSkeletonTruthApi,
    fetchBuiltinSourceRef = fetchBuiltinSourceRefApi,
    fetchHfConfig = fetchHfConfigDirect,
    fetchTruth = fetchCheckpointTruth,
    deferCheckpointTruth = false,
    onProgress,
    signal,
  } = {},
) {
  signal?.throwIfAborted();
  onProgress?.("reading");
  if (payload.source === "local") throw issueError("model.localDirectoryRequired");
  if (payload.source === "config") {
    if (payload.files) return loadLocalDirectory(payload.files, { signal, onProgress });
    return createModelArtifacts({
      config: payload.config_json,
      modelId: payload.model_id,
      revision: payload.revision,
      source: payload.source_label || "pasted",
      checkpointTruth: payload.checkpoint_truth || null,
    });
  }

  if ((payload.source === "builtin" || payload.source === "auto") && (payload.builtin_entry || payload.model_id)) {
    try {
      onProgress?.("reading");
      const data = await fetchBuiltinConfig({ entry: payload.builtin_entry, modelId: payload.model_id, signal });
      signal?.throwIfAborted();
      const modelId = data.model_id || payload.model_id;
      // catalog 的 source 是对象（`{kind, ...}`），展示层只消费 kind 字符串。
      const sourceKind = data.source?.kind || 'built-in config';
      const endpoint = payload.endpoint || "huggingface";
      const revision = data.revision || revisionForEndpoint(endpoint, payload.revision);
      const configCommit = commitId(data.revision);
      const request = { entry: data.entry || payload.builtin_entry, modelId, signal };
      const [sourceRef, skeletonTruth] = await Promise.all([
        loadOptionalArtifact(fetchBuiltinSourceRef, request),
        loadOptionalArtifact(fetchBuiltinSkeletonTruth, request),
      ]);
      signal?.throwIfAborted();
      const sidecarCommit = commitId(skeletonTruth?.revision);
      const sidecarMatches = !configCommit || configCommit === sidecarCommit;
      if (sidecarMatches && statusForTruth(skeletonTruth) === CHECKPOINT_TRUTH_STATUS.AVAILABLE) {
        const kind = skeletonTruth.skeleton ? "skeleton-truth" : "header-truth";
        return createModelArtifacts({
          config: data.config,
          modelId,
          revision,
          source: `${sourceKind} + ${kind}`,
          configEndpoint: "built-in",
          configRevision: data.revision ?? null,
          configCommit,
          checkpointTruthEndpoint: "built-in",
          checkpointTruthRevision: skeletonTruth.revision ?? null,
          checkpointTruthCommit: sidecarCommit,
          checkpointTruth: skeletonTruth,
          sourceRef,
        });
      }
      const artifacts = createModelArtifacts({
        config: data.config,
        modelId,
        revision,
        source: sourceKind,
        configEndpoint: "built-in",
        configRevision: data.revision ?? null,
        configCommit,
        sourceRef,
      });
      if (deferCheckpointTruth) {
        return { ...artifacts, deferredTruth: { endpoint } };
      }
      onProgress?.("metadata");
      return withRemoteTruth(artifacts, { endpoint, fetchTruth, signal });
    } catch (error) {
      signal?.throwIfAborted();
      if (payload.source !== "auto") throw error;
    }
  }

  if ((payload.source === "hf" || payload.source === "auto") && payload.model_id) {
    onProgress?.("reading");
    const remoteConfig = await loadRemoteConfig({
      modelId: payload.model_id,
      endpoint: payload.endpoint,
      revision: payload.revision,
      fetchHfConfig,
      signal,
    });
    onProgress?.("metadata");
    return withRemoteTruth(createModelArtifacts({
      config: remoteConfig.config,
      modelId: payload.model_id,
      revision: remoteConfig.revision,
      source: `hf config (${remoteConfig.endpoint})`,
      configEndpoint: remoteConfig.endpoint,
      configCommit: remoteConfig.configCommit,
    }), { endpoint: remoteConfig.endpoint, fetchTruth, signal });
  }

  throw issueError("model.invalidSource", { source: String(payload.source || "") });
}

async function loadOptionalArtifact(fetchArtifact, request) {
  try {
    return await fetchArtifact?.(request) || null;
  } catch {
    request.signal?.throwIfAborted();
    return null;
  }
}

async function loadLocalDirectory(files, { signal, onProgress }) {
  const fileList = [...(files || [])];
  const { configFile, configDir, error: configError } = resolveLocalConfigContext(fileList);
  if (configError) throw issueError("model.localReadFailed", { detail: configError });
  if (!configFile) throw issueError("model.missingLocalConfig");
  let config;
  try {
    config = JSON.parse(await configFile.text());
  } catch (error) {
    signal?.throwIfAborted();
    throw issueError("model.localReadFailed", { detail: error.message });
  }
  signal?.throwIfAborted();
  const artifacts = createModelArtifacts({ config, source: "local directory" });
  onProgress?.("metadata");
  try {
    const result = await readLocalSafetensorsHeaders(fileList, { signal, baseDir: configDir });
    if (!result) {
      return {
        ...artifacts,
        checkpointTruth: null,
        checkpointTruthStatus: CHECKPOINT_TRUTH_STATUS.NOT_REQUESTED,
        checkpointTruthError: null,
        checkpointTruthDiagnostic: null,
      };
    }
    if (result.status && result.status !== CHECKPOINT_TRUTH_STATUS.AVAILABLE) {
      return {
        ...artifacts,
        checkpointTruth: null,
        checkpointTruthStatus: result.status,
        checkpointTruthError: result.error || null,
        checkpointTruthDiagnostic: result.diagnostic || null,
      };
    }
    return {
      ...artifacts,
      checkpointTruth: result,
      checkpointTruthStatus: statusForProvidedTruth(result),
      checkpointTruthError: result.error || null,
      checkpointTruthDiagnostic: result.diagnostic || null,
    };
  } catch (error) {
    signal?.throwIfAborted();
    return {
      ...artifacts,
      checkpointTruth: null,
      checkpointTruthStatus: CHECKPOINT_TRUTH_STATUS.UNAVAILABLE,
      checkpointTruthError: error?.message || String(error),
      checkpointTruthDiagnostic: null,
    };
  }
}
