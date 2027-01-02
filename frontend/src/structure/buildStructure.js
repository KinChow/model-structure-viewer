import { normalizeConfig } from "./config/normalize.js";
import { validateNormalizedConfig } from "./config/validateConfig.js";
import { resolveArchitecture } from "./registry/resolveArchitecture.js";
import { buildNetwork } from "./models/index.js";
import { createStructureIr } from "./ir/createStructureIr.js";
import { isAuthoritativeCheckpointTruth, materializeModelStructure } from "./materializers/modelStructure.js";
import { mtpTensorCount } from "../shared/checkpointTensors.js";
import { FRAMEWORK_PROFILES, ssmDtypeForFramework } from "../shared/frameworkConstants.js";
import { recipeStateKind } from "./archs/index.js";
export { FRAMEWORK_PROFILES };

// config 只声明「意图」，checkpoint 才是「实装真相」：num_nextn_predict_layers 等
// MTP 声明字段可能领先于权重（MiniMax-M3 / M2.7 config 声明 MTP，但发布权重里没有
// 任何 MTP 张量，vLLM/SGLang 亦未实装）。取 safetensors header 真值，供组网按实装
// 抑制幻影 MTP —— 对标 vLLM load_weights「扫 checkpoint key，不看 config.use_mtp」。
// 无真值（离线 golden / 取证失败）时返回 undefined，组网回退 config 行为（向后兼容）。
function checkpointMtpTensorCountFromTruth(truth, hiddenLayers) {
  if (!truth) return undefined;
  if (Number.isFinite(truth.mtp_tensor_count)) return truth.mtp_tensor_count;
  if (Array.isArray(truth.tensors)) return mtpTensorCount(truth.tensors, { hiddenLayers });
  return undefined;
}

/**
 * Return a normalized config with framework profile defaults applied without
 * mutating the caller's object (explicit config declarations always win).
 */
export function withFrameworkProfile(normalized, frameworkProfile) {
  if (!frameworkProfile || frameworkProfile === "neutral") return normalized;
  const kind = recipeStateKind(normalized);
  const modelDtype = normalized.textConfig?.dtype
    || normalized.textConfig?.torch_dtype
    || normalized.raw?.dtype
    || normalized.raw?.torch_dtype
    || "bfloat16";
  const ssm = ssmDtypeForFramework(frameworkProfile, { kind, modelDtype });
  if (ssm && normalized.mambaSsmDtype == null) {
    return { ...normalized, mambaSsmDtype: ssm };
  }
  return normalized;
}

// 兼容旧调用方（就地修改 normalized 并返回）：新代码优先使用纯函数 withFrameworkProfile。
export function applyFrameworkProfile(normalized, frameworkProfile) {
  const next = withFrameworkProfile(normalized, frameworkProfile);
  if (next !== normalized) normalized.mambaSsmDtype = next.mambaSsmDtype;
  return normalized;
}

export function buildStructureFromConfig(config, options = {}) {
  const normalizedBase = withFrameworkProfile(normalizeConfig(config), options.frameworkProfile);
  const authoritativeTruth = isAuthoritativeCheckpointTruth(options.truth, options.checkpointTruthStatus)
    ? options.truth
    : null;
  const checkpointMtpTensorCount = checkpointMtpTensorCountFromTruth(authoritativeTruth, normalizedBase.layers);
  const normalized = checkpointMtpTensorCount !== undefined
    ? { ...normalizedBase, checkpointMtpTensorCount }
    : normalizedBase;
  const resolved = resolveArchitecture(normalized, options);
  const configValidation = validateNormalizedConfig(normalized, resolved);
  const network = buildNetwork(resolved, normalized);
  const ir = createStructureIr({ network, normalized, resolved, configValidation, options });
  return materializeModelStructure(ir);
}

export function buildStructureFromArtifacts(artifacts, options = {}) {
  return buildStructureFromConfig(artifacts.config, {
    modelId: artifacts.modelId,
    revision: artifacts.revision,
    source: artifacts.source?.kind || "model config",
    truth: artifacts.checkpointTruth,
    checkpointTruthStatus: artifacts.checkpointTruthStatus,
    checkpointTruthMethod: artifacts.checkpointTruth?.method || null,
    checkpointTruthError: artifacts.checkpointTruthError,
    checkpointTruthDiagnostic: artifacts.checkpointTruthDiagnostic || null,
    configEndpoint: artifacts.configEndpoint,
    configRevision: artifacts.configRevision,
    configCommit: artifacts.configCommit,
    checkpointTruthEndpoint: artifacts.checkpointTruthEndpoint,
    checkpointTruthRevision: artifacts.checkpointTruthRevision,
    checkpointTruthCommit: artifacts.checkpointTruthCommit,
    sourceRef: artifacts.sourceRef || null,
    frameworkProfile: options.frameworkProfile,
  });
}
