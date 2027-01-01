// normalize.js —— config 字段归一层（§4.7：只供数，方案决定权归组网）。
// 按关注点拆分为纯领域归一层：vision / attention / moe&special，本文件做核心维度编排。
import { normalizeAttentionFields } from "./normalizeAttention.js";
import { normalizeMoeAndSpecialFields } from "./normalizeMoe.js";
import { normalizeVisionFields } from "./normalizeVision.js";
import { HIDDEN_KEYS, LAYER_KEYS, derivedHeadDim, firstNumber } from "./primitives.js";

export { LAYER_KEYS, firstNumber };
const HEAD_KEYS = ["num_attention_heads", "n_heads", "attention_heads"];
const KV_HEAD_KEYS = ["num_key_value_heads", "n_kv_heads", "kv_heads"];
const HEAD_DIM_KEYS = ["head_dim", "attention_head_dim"];
const INTERMEDIATE_KEYS = ["intermediate_size", "ffn_hidden_size"];
const VOCAB_KEYS = ["vocab_size"];
const CONTEXT_KEYS = ["max_position_embeddings", "seq_length", "max_sequence_length"];

function quantizationEstimate(config, textConfig) {
  const quantization = config?.quantization_config || textConfig?.quantization_config;
  if (!quantization || typeof quantization !== "object") return {};
  const method = String(quantization.quant_method || quantization.format || "").toLowerCase();
  const group = Object.values(quantization.config_groups || {})[0];
  const weights = group?.weights || {};
  const bits = firstNumber(quantization, ["bits", "num_bits"])
    ?? firstNumber(weights, ["num_bits"])
    ?? (method.includes("fp8") || method === "fp8" ? 8 : undefined);
  if (!bits || bits <= 0) return { quantizationMethod: method || "configured", quantizationBytesPerParameter: undefined };
  return {
    quantizationMethod: method || "configured",
    quantizationBits: bits,
    quantizationBytesPerParameter: bits / 8,
  };
}

function attentionHeadDim(config) {
  const explicit = firstNumber(config, HEAD_DIM_KEYS);
  if (explicit !== undefined && explicit > 0) return explicit;
  const qkNope = firstNumber(config, ["qk_nope_head_dim"]);
  const qkRope = firstNumber(config, ["qk_rope_head_dim"]);
  if (qkNope !== undefined && qkRope !== undefined && qkNope + qkRope > 0) return qkNope + qkRope;
  return undefined;
}

export function normalizeConfig(config) {
  const textConfig = typeof config?.text_config === "object" && config.text_config ? config.text_config : config;
  const pick = (keys, middle) =>
    firstNumber(textConfig, keys)
      ?? (middle ? firstNumber(middle.source, middle.keys) : undefined)
      ?? firstNumber(config, keys);
  const pickSparse = (keys) =>
    firstNumber(textConfig?.sparse_attention_config, keys)
      ?? firstNumber(config?.sparse_attention_config, keys);

  const layers = pick(LAYER_KEYS);
  const hiddenSize = pick(HIDDEN_KEYS);
  const attentionHeads = pick(HEAD_KEYS);
  const headDim = attentionHeadDim(textConfig) ?? attentionHeadDim(config) ?? derivedHeadDim(hiddenSize, attentionHeads);
  const quantization = quantizationEstimate(config, textConfig);
  const vision = normalizeVisionFields(config, {
    hiddenSize,
    layerKeys: LAYER_KEYS,
    hiddenKeys: HIDDEN_KEYS,
  });
  const attention = normalizeAttentionFields(config, textConfig, {
    pick,
    pickSparse,
    firstNumber,
    headDim,
  });
  const moeAndSpecial = normalizeMoeAndSpecialFields(config, textConfig, {
    pick,
    firstNumber,
    hasVision: vision.hasVision,
  });

  return {
    raw: config,
    architecture: Array.isArray(config?.architectures) ? config.architectures[0] : undefined,
    modelType: config?.model_type,
    textConfig,
    layers,
    hiddenSize,
    attentionHeads,
    kvHeads: pick(KV_HEAD_KEYS),
    headDim,
    intermediateSize: pick(INTERMEDIATE_KEYS),
    denseIntermediateSize: pick(["dense_intermediate_size"]),
    vocabSize: pick(VOCAB_KEYS),
    contextLength: pick(CONTEXT_KEYS),
    tieWordEmbeddings: textConfig?.tie_word_embeddings ?? config?.tie_word_embeddings ?? false,
    ...quantization,
    ...vision,
    ...attention,
    ...moeAndSpecial,
  };
}
