// Shared node-to-counts extraction helpers (paths, shapes, attention KV context, GDN/KDA state).
import { tensorDims } from "../../../config/dims.js";
import { visionDimensions } from "../../../config/visionDims.js";
import { LAYER_INDEX_RE } from "../../../../shared/modulePath.js";

export { LAYER_INDEX_RE };
export const ROUTED_EXPERT_RE = /(?:^|\.)(?<!shared_)(?:experts|expert_mlp)(?:\.|$)/;
export const VISION_PATH_RE = /(?:^|\.)(?:visual|vision_tower|vision|vit)(?:\.|$)/;

export function isVisionPath(path) {
  return VISION_PATH_RE.test(String(path || ""));
}

export function tokensFor({ batch = 1, sequence = 1, phase = "prefill", vision = false, visionTokens = 1 } = {}) {
  return batch * (vision ? visionTokens : phase === "decode" ? 1 : sequence);
}

export function visionTokensForNode(node, config) {
  return node?.attributes?.vision_token_source === "patch_tokens"
    ? config?.visionPatchTokens || config?.visionTokens || 1
    : config?.visionTokens || 1;
}

export function layerIndexOf(path) {
  const match = String(path || "").match(LAYER_INDEX_RE);
  return match ? Number(match[1]) : null;
}

export function expertFractionFor(path, config) {
  const routed = ROUTED_EXPERT_RE.test(String(path || ""));
  return routed && config?.experts && config?.expertsPerToken
    ? config.expertsPerToken / config.experts
    : 1;
}

export function staticWidth(shape) {
  if (!Array.isArray(shape) || shape.length < 1) return null;
  const dimensions = shape.filter((value) => Number.isFinite(value) && value > 0);
  if (dimensions.length === 0) return null;
  return dimensions.reduce((total, value) => total * value, 1);
}

export function normWeightWidth(shape) {
  if (!Array.isArray(shape) || shape.length < 1) return null;
  for (let i = shape.length - 1; i >= 0; i -= 1) {
    if (Number.isFinite(shape[i]) && shape[i] > 0) return shape[i];
  }
  return null;
}

function declaredLinearShape(node) {
  const group = node?.attributes?.weightMatrices?.find((entry) => Array.isArray(entry?.shape) && entry.shape.length >= 2);
  if (group) return [group.out ?? group.shape[0], group.in ?? group.shape.slice(1).reduce((total, value) => total * value, 1)];
  return null;
}

export function linearLogicalShape(node) {
  if (node?.weight_shapes?.qweight && !node?.attributes?.logical_weight_shape) return null;
  const logical = declaredLinearShape(node)
    || node?.attributes?.logical_weight_shape
    || Object.values(node?.weight_shapes || {}).find((shape) => Array.isArray(shape) && shape.length >= 2);
  return logical || null;
}

export function derivedLinearShape(node) {
  const inputWidth = staticWidth(node?.input_shape);
  const outputWidth = staticWidth(node?.output_shape);
  if (inputWidth == null || outputWidth == null) return null;
  return [outputWidth, inputWidth];
}

export function shapeMatchesPattern(shape, pattern) {
  if (!Array.isArray(shape) || !Array.isArray(pattern) || shape.length !== pattern.length) return false;
  return shape.every((value, index) => pattern[index] === -1 || pattern[index] === value);
}

export function attentionShapePatterns(config) {
  const dims = tensorDims(config);
  const v = visionDimensions(config);
  return {
    scores: [dims.attentionScores, v.scores],
    context: [dims.attentionContext, v.context],
  };
}

export function linearAttentionDimensions(config = {}) {
  const keyHeads = config?.linearKeyHeads || config?.attentionHeads || 0;
  const valueHeads = config?.linearValueHeads || config?.attentionHeads || keyHeads;
  const keyDim = config?.linearKeyDim || config?.headDim || 0;
  const valueDim = config?.linearValueDim || config?.valueHeadDim || keyDim;
  return { keyHeads, valueHeads, keyDim, valueDim, keyProjection: keyHeads * keyDim, valueProjection: valueHeads * valueDim };
}

export function mhcMixRows(config) {
  const m = config?.mhcNumResidualStreams || 0;
  return (2 + m) * m;
}

export function mhcDim(config, hidden) {
  return (config?.mhcNumResidualStreams || 0) * hidden;
}

export function gatedDeltaStateCtx(config, options, bytesPerElement, modelKind = "", generic = false) {
  const { keyHeads, valueHeads, keyDim, valueDim } = linearAttentionDimensions(config);
  const heads = valueHeads || keyHeads || 1;
  const kdaLayout = modelKind === "glm5_next" || modelKind === "kimi_k3" || modelKind === "bailing_kda";
  return {
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    phase: options.phase ?? "prefill",
    stateBytesPerSequence: options.stateBytesPerSequence,
    bytesPerElement,
    keyHeads,
    valueHeads,
    keyDim,
    valueDim,
    convKernelSize: config?.linearConvKernelSize || 0,
    generic,
    gdnScalars: kdaLayout ? heads + heads * (valueDim || 0) : 2 * heads,
  };
}

export function attentionKvCtx({ node, config, vision, kind, tokens, options, bytesPerElement, phase }) {
  const heads = vision
    ? config?.visionAttentionHeads || 0
    : (node?.attributes?.num_attention_heads ?? config?.attentionHeads ?? 0);
  const headDim = vision
    ? config?.visionHeadDim || 0
    : (node?.attributes?.head_dim ?? config?.headDim ?? 0);
  const valueDim = vision
    ? headDim
    : (node?.attributes?.value_head_dim ?? config?.valueHeadDim ?? headDim);
  const queryTokens = tokens;
  const batch = options.batch ?? 1;
  const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
  const rawKeyTokens = vision
    ? visionTokensForNode(node, config)
    : (prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : (options.sequence || 1)) : (options.sequence || 1));
  const windowSize = Number(node?.attributes?.sliding_window);
  const window = !vision && Number.isFinite(windowSize) && windowSize > 0 ? windowSize : null;
  const kvLoraRank = node?.attributes?.kv_lora_rank ?? config?.kvLoraRank ?? 0;
  const qkRopeHeadDim = node?.attributes?.qk_rope_head_dim ?? config?.qkRopeHeadDim ?? 0;
  const latentShared = !vision && kind.includes("mla") && kvLoraRank > 0;
  const kvHeads = vision ? heads : (latentShared ? 1 : (node?.attributes?.num_key_value_heads ?? config?.kvHeads ?? heads));
  const kReadWidth = latentShared ? kvLoraRank + qkRopeHeadDim : headDim;
  const vReadWidth = latentShared ? kvLoraRank : valueDim;
  return {
    heads, headDim, valueDim, queryTokens, keyTokens: rawKeyTokens, batch, window, prefixTokens,
    latentShared, kvHeads, kReadWidth, vReadWidth, bytesPerElement,
    causal: node?.attributes?.attention_mask_kind !== "bidirectional",
  };
}

export function indexSequence(options, phase) {
  const prefix = options.prefix ?? options.prefixTokens;
  return prefix == null ? options.sequence ?? 1
    : prefix + (phase === "decode" ? 1 : options.sequence ?? 1);
}
