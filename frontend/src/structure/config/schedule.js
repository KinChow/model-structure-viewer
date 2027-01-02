// schedule.js —— 组网按层读 HF 字段（对标 vLLM DecoderLayer.__init__(layer_idx)）。
//
// 纯 config 调度解析器（置于 structure/config/，供 layers/ 与 operators/ 单向消费）。
// cost/ 不得 import。
import { LAYER_KEYS, firstNumber } from "./primitives.js";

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

const MLP_DENSE_TYPES = new Set(["dense", "dense_mlp"]);
const MLP_MOE_TYPES = new Set(["sparse", "sparse_mlp", "moe", "moe_mlp"]);

const LINEAR_LAYER_TYPES = new Set([
  "linear", "linear_attention", "kda", "kda_attention", "delta", "delta_attention", "gated_delta_net",
]);
const SLIDING_LAYER_TYPES = new Set(["sliding", "sliding_attention", "sliding_window", "swa"]);
const SPARSE_MLA_LAYER_TYPES = new Set([
  "indexed_attention", "deepseek_sparse_attention", "sparse_attention", "mla", "mla_attention", "qsa",
]);
const FULL_LAYER_TYPES = new Set(["full", "full_attention", "attention", "gqa"]);

function parseMlpLayerType(kind) {
  if (typeof kind !== "string") return null;
  const normalized = kind.trim().toLowerCase();
  if (MLP_DENSE_TYPES.has(normalized)) return "dense";
  if (MLP_MOE_TYPES.has(normalized)) return "moe";
  return null;
}

function parseAttentionLayerType(layerType, { useQsa = false, hasKvLora = false, hasOutputGate = false } = {}) {
  if (typeof layerType !== "string") return null;
  const normalized = layerType.trim().toLowerCase();
  if (LINEAR_LAYER_TYPES.has(normalized)) return "linear";
  if (SLIDING_LAYER_TYPES.has(normalized)) return hasKvLora ? "mla" : "gqa";
  if (SPARSE_MLA_LAYER_TYPES.has(normalized)) return useQsa ? "qsa" : "mla";
  if (FULL_LAYER_TYPES.has(normalized)) {
    if (useQsa) return "qsa";
    return hasOutputGate && normalized.includes("full") ? "qwen35_full" : "gqa";
  }
  return null;
}

function parseIndexerType(kind) {
  if (typeof kind !== "string") return null;
  const normalized = kind.trim().toLowerCase();
  if (normalized === "full") return "compute";
  if (normalized === "shared") return "reuse";
  return null;
}

function parseIndexTopkPatternToken(token) {
  if (typeof token !== "string") return null;
  const normalized = token.trim().toUpperCase();
  if (normalized === "F" || normalized === "FULL") return "compute";
  if (normalized === "S" || normalized === "SHARED") return "reuse";
  return null;
}

function parseBinaryFlag(value) {
  if (value === 1 || value === true) return 1;
  if (value === 0 || value === false) return 0;
  return null;
}

function isBinaryFlag(value) {
  return parseBinaryFlag(value) !== null;
}

function resolveLinearAttnLayerBase(kda, full, dsa, layers) {
  const all = [...kda, ...full, ...dsa];
  if (all.length === 0) return { ok: true, indexBase: 1, minIdx: 1, maxIdx: layers };
  const hasZero = all.includes(0);
  const hasLayers = all.includes(layers);
  if (hasZero && hasLayers) {
    return {
      ok: false,
      indexBase: null,
      badValue: 0,
      message: `Ambiguous attention layer indices: both 0 and ${layers} are present`,
    };
  }
  const indexBase = hasZero ? 0 : 1;
  const minIdx = indexBase;
  const maxIdx = indexBase === 0 ? layers - 1 : layers;
  const badLayer = all.find((n) => !Number.isSafeInteger(n) || n < minIdx || n > maxIdx);
  if (badLayer !== undefined) {
    return {
      ok: false,
      indexBase: null,
      badValue: badLayer,
      message: `Attention layer index ${badLayer} out of range [${minIdx}, ${maxIdx}]`,
    };
  }
  return { ok: true, indexBase, minIdx, maxIdx };
}

function explicitLayerSchedule(config, layers) {
  const mlpLayerTypes = config?.mlp_layer_types;
  if (Array.isArray(mlpLayerTypes) && mlpLayerTypes.length > 0) {
    return mlpLayerTypes.map((kind) => parseMlpLayerType(kind) ?? "moe");
  }
  const moeFreq = config?.moe_layer_freq;
  if (Array.isArray(moeFreq) && moeFreq.length > 0) {
    return moeFreq.map((value) => (value ? "moe" : "dense"));
  }
  const densePrefix = firstNumber(config, ["first_k_dense_replace"]) ?? 0;
  if (typeof moeFreq === "number" && Number.isSafeInteger(moeFreq) && moeFreq > 1 && layers) {
    return Array.from({ length: layers }, (_, index) =>
      index < densePrefix ? "dense" : (index % moeFreq === 0 ? "moe" : "dense"));
  }
  if (firstNumber(config, ["first_k_dense_replace"]) !== undefined && layers) {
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
      parseIndexerType(explicitTypes[index] ?? "full") ?? "compute");
  }
  const pattern = config?.index_topk_pattern;
  if (Array.isArray(pattern) && pattern.length > 0) {
    return Array.from({ length: layers || pattern.length }, (_, index) =>
      parseIndexTopkPatternToken(pattern[index] ?? "F") ?? "compute");
  }
  const dsaConfig = typeof config?.dsa_config === "object" && config.dsa_config ? config.dsa_config : null;
  const dsaLayersList = Array.isArray(dsaConfig?.dsa_layers) ? dsaConfig.dsa_layers : [];
  const dsaLayers = dsaLayersList.length > 0 ? new Set(dsaLayersList) : null;
  const linearCfg = typeof config?.linear_attn_config === "object" && config.linear_attn_config ? config.linear_attn_config : null;
  const kdaList = Array.isArray(linearCfg?.kda_layers) ? linearCfg.kda_layers : [];
  const fullList = Array.isArray(linearCfg?.full_attn_layers) ? linearCfg.full_attn_layers : [];
  const baseInfo = layers ? resolveLinearAttnLayerBase(kdaList, fullList, dsaLayersList, layers) : { ok: true, indexBase: 1 };
  const indexBase = baseInfo.ok ? baseInfo.indexBase : 1;
  const frequency = firstNumber(config, ["index_topk_freq"]) ?? firstNumber(dsaConfig, ["index_topk_freq"]) ?? 1;
  const offset = firstNumber(config, ["index_skip_topk_offset"]) ?? firstNumber(dsaConfig, ["index_skip_topk_offset"]) ?? 2;
  if (dsaLayers && dsaLayers.size > 0 && layers) {
    let rank = 0;
    return Array.from({ length: layers }, (_, index) => {
      if (!dsaLayers.has(index + indexBase)) return null;
      const mode = Math.max(rank - offset + 1, 0) % frequency === 0 ? "compute" : "reuse";
      rank += 1;
      return mode;
    });
  }
  return Array.from({ length: layers || 0 }, (_, index) =>
    Math.max(index - offset + 1, 0) % frequency === 0 ? "compute" : "reuse");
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
    return config.layer_group_size.map((flag) => (parseBinaryFlag(flag) === 1 ? "linear" : (useSparse ? "qsa" : "mla")));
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
    return layerTypes.map((layerType) =>
      parseAttentionLayerType(layerType, { useQsa, hasKvLora, hasOutputGate }) ?? "gqa");
  }
  const linearConfig = config?.linear_attn_config;
  if (linearConfig && layers) {
    const fullList = Array.isArray(linearConfig.full_attn_layers) ? linearConfig.full_attn_layers : [];
    const linearList = Array.isArray(linearConfig.kda_layers) ? linearConfig.kda_layers : [];
    const dsaList = Array.isArray(config?.dsa_config?.dsa_layers) ? config.dsa_config.dsa_layers : [];
    const full = new Set(fullList);
    const linear = new Set(linearList);
    const dsa = new Set(dsaList);
    const baseInfo = resolveLinearAttnLayerBase(linearList, fullList, dsaList, layers);
    const indexBase = baseInfo.ok ? baseInfo.indexBase : 1;
    for (const layerNumber of dsa) {
      if (linear.has(layerNumber)) {
        throw new Error(`Invalid hybrid attention schedule: layer ${layerNumber} appears in both kda_layers and dsa_layers`);
      }
    }
    return Array.from({ length: layers }, (_, index) => {
      const layerNumber = index + indexBase;
      if (linear.has(layerNumber)) return "linear";
      if (dsa.has(layerNumber)) return "qsa";
      if (full.has(layerNumber)) return "mla";
      return "gqa";
    });
  }
  return undefined;
}

function pickScheduleField(sources, key) {
  for (const source of sources) {
    if (source && typeof source === "object" && Object.hasOwn(source, key) && source[key] !== undefined && source[key] !== null) {
      return { present: true, value: source[key] };
    }
  }
  return { present: false, value: undefined };
}

/**
 * Validate explicit FFN, attention, and indexer per-layer schedules against the
 * declared physical layer count and allowed type enums (single source of truth
 * shared with layer schedule expansion).
 */
export function validateLayerSchedules(normalized) {
  const issues = [];
  const invalidFields = [];
  const layers = normalized?.layers;
  if (!Number.isSafeInteger(layers) || layers <= 0) {
    return { valid: true, issues, invalidFields };
  }
  const text = textConfigOf(normalized);
  const raw = rawSource(normalized);
  const sources = text === raw ? [raw] : [text, raw];
  const pushIssue = (field, value, message) => {
    invalidFields.push(field);
    issues.push({
      code: "invalid-config-dimension",
      field,
      params: { field, value: String(value) },
      message,
    });
  };

  // 1. FFN schedules: mlp_layer_types, moe_layer_freq, first_k_dense_replace
  const mlpTypes = pickScheduleField(sources, "mlp_layer_types");
  if (mlpTypes.present) {
    if (!Array.isArray(mlpTypes.value) || mlpTypes.value.length !== layers) {
      pushIssue(
        "mlp_layer_types",
        Array.isArray(mlpTypes.value) ? `length=${mlpTypes.value.length}` : typeof mlpTypes.value,
        `mlp_layer_types length must equal num_hidden_layers (${layers})`,
      );
    } else {
      const bad = mlpTypes.value.find((entry) => parseMlpLayerType(entry) === null);
      if (bad !== undefined) {
        pushIssue("mlp_layer_types", bad, `Unknown mlp_layer_types entry "${bad}"`);
      }
    }
  }

  const moeFreq = pickScheduleField(sources, "moe_layer_freq");
  if (moeFreq.present) {
    if (Array.isArray(moeFreq.value)) {
      if (moeFreq.value.length !== layers) {
        pushIssue(
          "moe_layer_freq",
          `length=${moeFreq.value.length}`,
          `moe_layer_freq array length (${moeFreq.value.length}) must equal num_hidden_layers (${layers})`,
        );
      } else {
        const bad = moeFreq.value.find((entry) => !isBinaryFlag(entry));
        if (bad !== undefined) {
          pushIssue("moe_layer_freq", bad, `moe_layer_freq array entries must be 0/1 or boolean, got ${bad}`);
        }
      }
    } else if (!Number.isSafeInteger(moeFreq.value) || moeFreq.value <= 0) {
      pushIssue("moe_layer_freq", moeFreq.value, `moe_layer_freq must be a positive integer or per-layer array, got ${moeFreq.value}`);
    }
  }

  const densePrefix = pickScheduleField(sources, "first_k_dense_replace");
  if (densePrefix.present) {
    const num = typeof densePrefix.value === "number" ? densePrefix.value : Number(densePrefix.value);
    if (!Number.isSafeInteger(num) || num < 0 || num > layers) {
      pushIssue(
        "first_k_dense_replace",
        densePrefix.value,
        `first_k_dense_replace (${densePrefix.value}) must be an integer in [0, ${layers}]`,
      );
    }
  }

  // 2. Attention schedules: layer_types, compress_ratios, layer_group_size, sparse_attention_freq, linear_attn_config
  const layerTypes = pickScheduleField(sources, "layer_types");
  if (layerTypes.present) {
    if (!Array.isArray(layerTypes.value) || layerTypes.value.length !== layers) {
      pushIssue(
        "layer_types",
        Array.isArray(layerTypes.value) ? `length=${layerTypes.value.length}` : typeof layerTypes.value,
        `layer_types length must equal num_hidden_layers (${layers})`,
      );
    } else {
      const bad = layerTypes.value.find((entry) => parseAttentionLayerType(entry) === null);
      if (bad !== undefined) {
        pushIssue("layer_types", bad, `Unknown layer_types entry "${bad}"`);
      }
    }
  }

  const compressRatios = pickScheduleField(sources, "compress_ratios");
  if (compressRatios.present) {
    if (!Array.isArray(compressRatios.value) || compressRatios.value.length < layers) {
      pushIssue(
        "compress_ratios",
        Array.isArray(compressRatios.value) ? `length=${compressRatios.value.length}` : typeof compressRatios.value,
        `compress_ratios length must be at least num_hidden_layers (${layers})`,
      );
    } else {
      const bad = compressRatios.value.find((entry) => typeof entry !== "number" || !Number.isFinite(entry));
      if (bad !== undefined) {
        pushIssue("compress_ratios", bad, `compress_ratios entries must be finite numbers, got ${bad}`);
      }
    }
  }

  const groupSize = pickScheduleField(sources, "layer_group_size");
  if (groupSize.present) {
    if (!Array.isArray(groupSize.value) || groupSize.value.length !== layers) {
      pushIssue(
        "layer_group_size",
        Array.isArray(groupSize.value) ? `length=${groupSize.value.length}` : typeof groupSize.value,
        `layer_group_size length must equal num_hidden_layers (${layers})`,
      );
    } else {
      const bad = groupSize.value.find((entry) => !isBinaryFlag(entry));
      if (bad !== undefined) {
        pushIssue("layer_group_size", bad, `layer_group_size entries must be 0 or 1, got ${bad}`);
      }
    }
  }

  const sparseCfg = pickScheduleField(sources, "sparse_attention_config");
  const sparseFreq = sparseCfg.present && typeof sparseCfg.value === "object"
    ? sparseCfg.value?.sparse_attention_freq
    : undefined;
  if (sparseFreq !== undefined && sparseFreq !== null) {
    if (!Array.isArray(sparseFreq) || sparseFreq.length !== layers) {
      pushIssue(
        "sparse_attention_freq",
        Array.isArray(sparseFreq) ? `length=${sparseFreq.length}` : typeof sparseFreq,
        `sparse_attention_freq length must equal num_hidden_layers (${layers})`,
      );
    } else {
      const bad = sparseFreq.find((entry) => !isBinaryFlag(entry));
      if (bad !== undefined) {
        pushIssue("sparse_attention_freq", bad, `sparse_attention_freq entries must be 0/1 or boolean, got ${bad}`);
      }
    }
  }

  const linearCfg = pickScheduleField(sources, "linear_attn_config");
  const dsaCfg = pickScheduleField(sources, "dsa_config");
  if (linearCfg.present && typeof linearCfg.value === "object") {
    const kda = Array.isArray(linearCfg.value.kda_layers) ? linearCfg.value.kda_layers : [];
    const full = Array.isArray(linearCfg.value.full_attn_layers) ? linearCfg.value.full_attn_layers : [];
    const dsa = Array.isArray(dsaCfg.value?.dsa_layers) ? dsaCfg.value.dsa_layers : [];
    const baseInfo = resolveLinearAttnLayerBase(kda, full, dsa, layers);
    if (!baseInfo.ok) {
      pushIssue("linear_attn_config", baseInfo.badValue, baseInfo.message);
    } else if (!layerTypes.present && (kda.length + full.length + dsa.length) > 0) {
      const covered = new Set([...kda, ...full, ...dsa]);
      const hasZero = covered.has(0);
      const hasLayers = covered.has(layers);
      if (!hasZero && !hasLayers && covered.size < layers) {
        pushIssue(
          "linear_attn_config",
          `covered=${covered.size}/${layers}`,
          `Attention layer indices have ambiguous index base and cover only ${covered.size} of ${layers} layers`,
        );
      }
    }
    const kdaSet = new Set(kda);
    const overlap = dsa.find((n) => kdaSet.has(n));
    if (overlap !== undefined) {
      pushIssue("linear_attn_config", overlap, `Layer ${overlap} appears in both kda_layers and dsa_layers`);
    }
  }

  // 3. Indexer schedules: indexer_types, index_topk_pattern
  const indexerTypes = pickScheduleField(sources, "indexer_types");
  if (indexerTypes.present) {
    if (!Array.isArray(indexerTypes.value) || indexerTypes.value.length !== layers) {
      pushIssue(
        "indexer_types",
        Array.isArray(indexerTypes.value) ? `length=${indexerTypes.value.length}` : typeof indexerTypes.value,
        `indexer_types length must equal num_hidden_layers (${layers})`,
      );
    } else {
      let seenFull = false;
      for (const entry of indexerTypes.value) {
        const parsed = parseIndexerType(entry);
        if (parsed === null) {
          pushIssue("indexer_types", entry, `Unknown indexer_types entry "${entry}"`);
          break;
        }
        if (parsed === "compute") seenFull = true;
        else if (!seenFull) {
          pushIssue("indexer_types", entry, `Shared indexer layer appears before any full indexer layer`);
          break;
        }
      }
    }
  }

  const topkPattern = pickScheduleField(sources, "index_topk_pattern");
  if (topkPattern.present) {
    if (!Array.isArray(topkPattern.value) || topkPattern.value.length !== layers) {
      pushIssue(
        "index_topk_pattern",
        Array.isArray(topkPattern.value) ? `length=${topkPattern.value.length}` : typeof topkPattern.value,
        `index_topk_pattern length must equal num_hidden_layers (${layers})`,
      );
    } else {
      const bad = topkPattern.value.find((entry) => parseIndexTopkPatternToken(entry) === null);
      if (bad !== undefined) {
        pushIssue("index_topk_pattern", bad, `Unknown index_topk_pattern entry "${bad}"`);
      }
    }
  }

  return { valid: issues.length === 0, issues, invalidFields };
}

/** Expand a per-layer schedule to the exact declared layer count when layers > 0. */
export function expandScheduleToLayers(schedule, layers, fallbackKind) {
  if (!Number.isSafeInteger(layers) || layers <= 0) {
    return Array.isArray(schedule) ? [...schedule] : [];
  }
  if (!Array.isArray(schedule) || schedule.length === 0) {
    return Array.from({ length: layers }, () => fallbackKind);
  }
  if (schedule.length === layers) return schedule;
  return Array.from({ length: layers }, (_, index) => schedule[index] ?? fallbackKind);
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
    return text.layer_group_size.map((flag) => (parseBinaryFlag(flag) === 0 ? "compute" : null));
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
