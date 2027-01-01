// schedule.js —— 组网按层读 HF 字段（对标 vLLM DecoderLayer.__init__(layer_idx)）。
//
// 组网私有 helper，不是产品类型。cost/ 不得 import。
//   layerScheduleOf / attentionScheduleOf / indexerScheduleOf
// 配方旗标走 archs/recipe*。
import { LAYER_KEYS, firstNumber } from "../config/normalize.js";

function textConfigOf(config) {
  const source = config?.raw ?? config;
  if (typeof source !== "object" || !source) return {};
  return typeof source.text_config === "object" && source.text_config ? source.text_config : source;
}

function layerCountOf(config) {
  const source = config?.raw ?? config;
  const text = textConfigOf(config);
  return firstNumber(text, LAYER_KEYS) ?? firstNumber(source, LAYER_KEYS);
}

function rawSource(config) {
  const source = config?.raw ?? config;
  return typeof source === "object" && source ? source : {};
}

function explicitLayerSchedule(config, layers) {
  const mlpLayerTypes = config?.mlp_layer_types;
  if (Array.isArray(mlpLayerTypes) && mlpLayerTypes.length > 0) {
    return mlpLayerTypes.map((kind) => (String(kind).toLowerCase().includes("dense") ? "dense" : "moe"));
  }
  const moeFreq = config?.moe_layer_freq;
  if (Array.isArray(moeFreq) && moeFreq.length > 0) {
    return moeFreq.map((value) => (value ? "moe" : "dense"));
  }
  const densePrefix = firstNumber(config, ["first_k_dense_replace"]);
  if (densePrefix !== undefined && layers) {
    return Array.from({ length: layers }, (_, index) => (index < densePrefix ? "dense" : "moe"));
  }
  return undefined;
}

function sparseAttentionSchedule(config, layers) {
  const sparseFreq = config?.sparse_attention_config?.sparse_attention_freq;
  if (!Array.isArray(sparseFreq) || sparseFreq.length === 0) return undefined;
  const schedule = sparseFreq.map((value) => (value ? "sparse" : "gqa"));
  if (!layers || schedule.length >= layers) return schedule;
  return schedule.concat(Array.from({ length: layers - schedule.length }, () => "gqa"));
}

function dsaIndexerSchedule(config, layers) {
  const explicitTypes = config?.indexer_types;
  if (Array.isArray(explicitTypes) && explicitTypes.length > 0) {
    return Array.from({ length: layers || explicitTypes.length }, (_, index) =>
      String(explicitTypes[index] || "full").toLowerCase() === "shared" ? "reuse" : "compute");
  }
  const pattern = config?.index_topk_pattern;
  if (Array.isArray(pattern) && pattern.length > 0) {
    return Array.from({ length: layers || pattern.length }, (_, index) =>
      String(pattern[index] || "").toUpperCase() === "S" ? "reuse" : "compute");
  }
  const dsaConfig = typeof config?.dsa_config === "object" && config.dsa_config ? config.dsa_config : null;
  const dsaLayers = Array.isArray(dsaConfig?.dsa_layers) ? new Set(dsaConfig.dsa_layers) : null;
  const frequency = firstNumber(config, ["index_topk_freq"]) ?? firstNumber(dsaConfig, ["index_topk_freq"]) ?? 1;
  const offset = firstNumber(config, ["index_skip_topk_offset"]) ?? firstNumber(dsaConfig, ["index_skip_topk_offset"]) ?? 2;
  if (dsaLayers && dsaLayers.size > 0 && layers) {
    let rank = 0;
    return Array.from({ length: layers }, (_, index) => {
      if (!dsaLayers.has(index + 1)) return null;
      const mode = Math.max(rank - offset + 1, 0) % frequency === 0 ? "compute" : "reuse";
      rank += 1;
      return mode;
    });
  }
  return Array.from({ length: layers || 0 }, (_, index) =>
    Math.max(index - offset + 1, 0) % frequency === 0 ? "compute" : "reuse");
}

function attentionKindForLayerType(layerType, useQsa = false, hasKvLora = false) {
  const kind = String(layerType || "").toLowerCase();
  if (kind.includes("linear") || kind.includes("kda") || kind.includes("delta")) return "linear";
  if (kind.includes("sliding")) return hasKvLora ? "mla" : "gqa";
  if (kind.includes("indexed") || kind.includes("deepseek") || kind.includes("mla") || kind.includes("sparse")) return useQsa ? "qsa" : "mla";
  return kind.includes("full") && useQsa ? "qsa" : "gqa";
}

function explicitAttentionSchedule(config, layers) {
  // 字段判据，不含家族名：
  //   compress_ratios 数组存在        -> V4 压缩/滑窗混合（dsv4）
  //   index_topk + kv_lora_rank 存在  -> DSA over MLA
  //   attn_output_gate 为真           -> 带输出门的 full attention（qwen35_full）
  if (Array.isArray(config?.compress_ratios) && config.compress_ratios.length > 0) {
    const ratios = config.compress_ratios;
    return Array.from({ length: layers || ratios.length }, (_, index) =>
      Number(ratios[index] ?? 0) < 0 ? "qsa" : "dsv4");
  }
  const hasLayerGroupSize = Array.isArray(config?.layer_group_size) && config.layer_group_size.length > 0;
  if (hasLayerGroupSize) {
    const useSparse = firstNumber(config, ["index_topk"]) != null && firstNumber(config, ["kv_lora_rank"]) != null;
    return config.layer_group_size.map((flag) => (flag === 1 ? "linear" : (useSparse ? "qsa" : "mla")));
  }
  if (firstNumber(config, ["index_topk"]) != null
    && firstNumber(config, ["kv_lora_rank"]) != null
    && !Array.isArray(config?.layer_types)) {
    return Array.from({ length: layers || 0 }, () => "qsa");
  }
  const hasOutputGate = Boolean(config?.attn_output_gate);
  const layerTypes = config?.layer_types;
  const useQsa = firstNumber(config, ["index_n_heads", "indexer_n_heads"]) != null
    || firstNumber(config, ["index_topk", "indexer_budget"]) != null;
  const hasKvLora = (firstNumber(config, ["kv_lora_rank"]) || 0) > 0;
  if (Array.isArray(layerTypes) && layerTypes.length > 0) {
    return layerTypes.map((layerType) => {
      const kind = attentionKindForLayerType(layerType, useQsa, hasKvLora);
      return hasOutputGate && kind === "gqa" && String(layerType).toLowerCase().includes("full")
        ? "qwen35_full"
        : kind;
    });
  }
  const linearConfig = config?.linear_attn_config;
  if (linearConfig && layers) {
    const full = new Set(Array.isArray(linearConfig.full_attn_layers) ? linearConfig.full_attn_layers : []);
    const linear = new Set(Array.isArray(linearConfig.kda_layers) ? linearConfig.kda_layers : []);
    const dsa = new Set(Array.isArray(config?.dsa_config?.dsa_layers) ? config.dsa_config.dsa_layers : []);
    for (const layerNumber of dsa) {
      if (linear.has(layerNumber)) {
        throw new Error(`Invalid hybrid attention schedule: layer ${layerNumber} appears in both kda_layers and dsa_layers`);
      }
    }
    return Array.from({ length: layers }, (_, index) => {
      const layerNumber = index + 1;
      if (linear.has(layerNumber)) return "linear";
      if (dsa.has(layerNumber)) return "qsa";
      if (full.has(layerNumber)) return "mla";
      return "gqa";
    });
  }
  return undefined;
}

/** dense/moe 逐层表。读 mlp_layer_types / moe_layer_freq / first_k_dense_replace。 */
export function layerScheduleOf(config) {
  const source = rawSource(config);
  const text = textConfigOf(config);
  const layers = layerCountOf(config);
  if (Array.isArray(source.layerSchedule)) return source.layerSchedule;
  return explicitLayerSchedule(text, layers) ?? explicitLayerSchedule(source, layers);
}

// family 级默认注意力种类（decoderStack 兜底用；逐层 attentionScheduleOf 优先覆盖）。
// 与 MTP 路径 deepseek_mtp.ehProjKind 同一 config 判据，把此前散在 builder 的硬编码
// attentionKind:"mla"/"sparse" 收敛成单一 config 推导：块稀疏(minimax_m3)→sparse、MLA 家族→mla、其余→gqa。
export function attentionKindOf(normalized) {
  if ((normalized.sparseTopkBlocks || 0) > 0) return "sparse";
  if (normalized.kvLoraRank) return "mla";
  return "gqa";
}

/** 注意力 kind 逐层表。读 layer_types / compress_ratios / index_topk / linear_attn_config。 */
export function attentionScheduleOf(config) {
  const source = rawSource(config);
  const text = textConfigOf(config);
  const layers = layerCountOf(config);
  if (Array.isArray(source.attentionSchedule)) return source.attentionSchedule;
  return explicitAttentionSchedule(text, layers)
    ?? explicitAttentionSchedule(source, layers)
    ?? sparseAttentionSchedule(text, layers);
}

/** DSA indexer compute/reuse 逐层表。有 compress_ratios 的压缩层不走这套。 */
export function indexerScheduleOf(config) {
  const source = rawSource(config);
  const text = textConfigOf(config);
  const layers = layerCountOf(config);
  if (Array.isArray(source.indexerSchedule)) return source.indexerSchedule;
  const dsaConfig = text?.dsa_config ?? source?.dsa_config;
  const hasTopk = (firstNumber(text, ["index_topk"]) ?? firstNumber(dsaConfig, ["index_topk"]) ?? firstNumber(source, ["index_topk"])) != null;
  const kpool = firstNumber(text, ["index_kpool"]) ?? firstNumber(dsaConfig, ["index_kpool"]) ?? firstNumber(source, ["index_kpool"]) ?? 1;
  const compressRatios = Array.isArray(text?.compress_ratios)
    ? text.compress_ratios
    : (Array.isArray(source?.compress_ratios) ? source.compress_ratios : []);
  if (!hasTopk || kpool > 1) return undefined;
  if (compressRatios.length > 0) {
    if (!compressRatios.some((value) => Number(value) < 0)) return undefined;
    return compressRatios.map((value) => (Number(value) < 0 ? "compute" : null));
  }
  if (Array.isArray(text?.layer_group_size) && text.layer_group_size.length > 0) {
    return text.layer_group_size.map((flag) => (flag === 0 ? "compute" : null));
  }
  if (Array.isArray(text?.layer_types) && text.layer_types.some((t) => String(t).toLowerCase().includes("sliding"))) {
    return text.layer_types.map((t) => (String(t).toLowerCase().includes("sliding") ? null : "compute"));
  }
  return dsaIndexerSchedule(text, layers) ?? dsaIndexerSchedule(source, layers);
}

/** GLM-5.2/5.3 的 IndexShare 显式 schedule。Flash 的 indexer_types 全为 full，
 * 因而不会进入这条跨层共享语义；DeepSeek V3.2 的频率回退也不属于本判据。 */
export function isIndexShareConfig(config) {
  const source = rawSource(config);
  const text = textConfigOf(config);
  const explicitTypes = Array.isArray(text?.indexer_types)
    ? text.indexer_types
    : source?.indexer_types;
  return Array.isArray(explicitTypes)
    && explicitTypes.some((kind) => String(kind).toLowerCase() === "shared");
}

/** shared 层复用紧邻其前的最后一个 full 层生成的 top-k index。 */
export function indexShareSourceLayerOf(config, index, precomputedSchedule = null) {
  if (!isIndexShareConfig(config)) return null;
  const schedule = Array.isArray(precomputedSchedule) ? precomputedSchedule : indexerScheduleOf(config);
  if (!Array.isArray(schedule) || schedule[index] !== "reuse") return null;
  for (let source = index - 1; source >= 0; source -= 1) {
    if (schedule[source] === "compute") return source;
  }
  throw new Error(`Invalid IndexShare schedule for ${rawSource(config).model_type || "model"}: shared layer ${index} has no preceding full indexer`);
}

// V4.1 CSA2 逐层模式（对标 model.py Indexer.owns_k / index_source / 其余）：
//   Full    = kv_source 层：生成 global KV 并做索引；
//   Reindex = index_source 且非 kv_source：复用 global KV、用自己的 indexer Q 重选 Top-K；
//   Reuse   = 两者皆非：复用 global KV 与 Top-K，直接稀疏注意力；
//   SWA     = compress_ratio===0：纯滑窗，无压缩 global KV。
// 仅在 config 显式给出 kv_source_layer_ids（deepseek_v41）时判定；缺省（V4-Flash/Pro）
// 返回 null，保持既有折叠组命名不变。
export function csa2ModeForLayer(normalized, index) {
  const kvSource = normalized?.kvSourceLayerIds;
  if (!Array.isArray(kvSource)) return null;
  const ratio = normalized?.compressRatios?.[index] ?? 0;
  if (ratio === 0) return "swa";
  if (kvSource.includes(index)) return "full";
  if (Array.isArray(normalized?.indexSourceLayerIds) && normalized.indexSourceLayerIds.includes(index)) return "reindex";
  return "reuse";
}
