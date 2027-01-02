// Pure configuration completeness and validity contract executed after
// normalizeConfig() + resolveArchitecture() and before forward analysis.
import { archRecipe } from "../archs/index.js";
import { attentionKindOf, attentionScheduleOf, validateLayerSchedules } from "./schedule.js";
import { collectCompressedTensorGroups, quantizationConfigOf } from "../../shared/quantization.js";
import {
  EXPERTS_PER_TOKEN_KEYS,
  EXPERT_KEYS,
  HEAD_DIM_KEYS,
  HEAD_KEYS,
  HIDDEN_KEYS,
  INTERMEDIATE_KEYS,
  KV_HEAD_KEYS,
  LAYER_KEYS,
  LINEAR_KEY_DIM_KEYS,
  LINEAR_KEY_HEADS_KEYS,
  LINEAR_VALUE_DIM_KEYS,
  LINEAR_VALUE_HEADS_KEYS,
  MOE_INTERMEDIATE_KEYS,
  VISION_HEAD_KEYS,
  VISION_HIDDEN_KEYS,
  VISION_INTERMEDIATE_KEYS,
  VISION_LAYER_KEYS,
} from "./primitives.js";

const MAX_LOOP_CYCLES = 64;
const MAX_LOOP_EXECUTED_LAYERS = 4096;

function isPositiveInt(value) {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}

function isNonNegativeInt(value) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function parseRawNumber(value) {
  if (typeof value === "number") return Number.isFinite(value) ? value : NaN;
  if (typeof value === "string" && value.trim()) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : NaN;
  }
  return NaN;
}

/**
 * Inspect raw config sources before numeric coercion so missing fields,
 * explicitly invalid values (e.g. "bad" or 0), and derivable fields are
 * distinguished cleanly.
 */
function findRawField(sources, keys) {
  for (const source of sources) {
    if (!source || typeof source !== "object") continue;
    for (const key of keys) {
      if (Object.hasOwn(source, key) && source[key] !== undefined && source[key] !== null) {
        return { present: true, key, raw: source[key], numeric: parseRawNumber(source[key]) };
      }
    }
  }
  return { present: false, key: null, raw: undefined, numeric: undefined };
}

function missingIssue(field, message) {
  return {
    code: "missing-required-config",
    field,
    params: { field },
    message: message || `Required config field "${field}" is missing`,
  };
}

function invalidIssue(field, value, message) {
  return {
    code: "invalid-config-dimension",
    field,
    params: { field, value: String(value) },
    message: message || `Config field "${field}" has invalid value (${value})`,
  };
}

function checkPositiveIntField(issues, missingFields, invalidFields, field, value, { required = false, rawLookup = null } = {}) {
  if (rawLookup?.present) {
    if (!isPositiveInt(rawLookup.numeric)) {
      invalidFields.push(field);
      issues.push(invalidIssue(field, rawLookup.raw, `Config field "${field}" must be a positive integer, got ${rawLookup.raw}`));
      return false;
    }
    return true;
  }
  if (value === undefined || value === null) {
    if (required) {
      missingFields.push(field);
      issues.push(missingIssue(field));
      return false;
    }
    return true;
  }
  if (!isPositiveInt(value)) {
    invalidFields.push(field);
    issues.push(invalidIssue(field, value, `Config field "${field}" must be a positive integer, got ${value}`));
    return false;
  }
  return true;
}

/**
 * Validate whether a Loop Transformer normalized config has safe geometry for
 * finite unrolling. Shared by validateNormalizedConfig and loopDecoderNetwork.
 */
export function validateLoopConfigGeometry(normalized) {
  const layers = normalized?.layers;
  if (!isPositiveInt(layers)) {
    return {
      valid: false,
      field: "num_hidden_layers",
      value: layers,
      message: `layers must be a positive safe integer, got ${layers}`,
    };
  }
  const preludeCount = normalized.loopPreludeLayers ?? 0;
  const loopCount = normalized.loopLayers ?? 0;
  const codaCount = normalized.loopCodaLayers ?? (layers - preludeCount - loopCount);
  const cycles = normalized.loopCycles ?? 1;
  if (!isNonNegativeInt(preludeCount)) {
    return {
      valid: false,
      field: "loop_prelude_layers",
      value: preludeCount,
      message: `loopPreludeLayers must be a non-negative safe integer, got ${preludeCount}`,
    };
  }
  if (!isNonNegativeInt(loopCount)) {
    return {
      valid: false,
      field: "loop_layers",
      value: loopCount,
      message: `loopLayers must be a non-negative safe integer, got ${loopCount}`,
    };
  }
  if (!isNonNegativeInt(codaCount)) {
    return {
      valid: false,
      field: "loop_coda_layers",
      value: codaCount,
      message: `loopCodaLayers must be a non-negative safe integer, got ${codaCount}`,
    };
  }
  if (!isPositiveInt(cycles) || cycles > MAX_LOOP_CYCLES) {
    return {
      valid: false,
      field: "loop_cycles",
      value: cycles,
      message: `loopCycles must be an integer in [1, ${MAX_LOOP_CYCLES}], got ${cycles}`,
    };
  }
  if (preludeCount + loopCount + codaCount !== layers) {
    return {
      valid: false,
      field: "loop_geometry",
      value: `${preludeCount}+${loopCount}+${codaCount}!=${layers}`,
      message: `prelude(${preludeCount}) + loop(${loopCount}) + coda(${codaCount}) !== layers(${layers})`,
    };
  }
  const plannedExecutions = preludeCount + loopCount * cycles + codaCount;
  if (plannedExecutions > MAX_LOOP_EXECUTED_LAYERS) {
    return {
      valid: false,
      field: "loop_executed_layers",
      value: plannedExecutions,
      message: `unrolled execution count ${plannedExecutions} exceeds limit ${MAX_LOOP_EXECUTED_LAYERS}`,
    };
  }
  return { valid: true, layers, preludeCount, loopCount, codaCount, cycles };
}

function hasValidMlaHeadDimComponents(normalized, sources) {
  const rawNope = findRawField(sources, ["qk_nope_head_dim"]);
  const rawRope = findRawField(sources, ["qk_rope_head_dim", "rope_head_dim"]);
  if (!rawNope.present || !rawRope.present) return false;
  return isNonNegativeInt(rawNope.numeric)
    && isNonNegativeInt(rawRope.numeric)
    && isPositiveInt(rawNope.numeric + rawRope.numeric)
    && isPositiveInt(normalized?.headDim);
}

function validateAttentionGeometry(normalized, sources, { hasHidden, hasHeads }, issues, missingFields, invalidFields) {
  const rawHeadDim = findRawField(sources, HEAD_DIM_KEYS);
  if (rawHeadDim.present) {
    const validMlaZero = rawHeadDim.numeric === 0 && hasValidMlaHeadDimComponents(normalized, sources);
    if (!validMlaZero && !isPositiveInt(rawHeadDim.numeric)) {
      invalidFields.push("head_dim");
      issues.push(invalidIssue("head_dim", rawHeadDim.raw, `Config field "head_dim" must be a positive integer, got ${rawHeadDim.raw}`));
    }
  } else if (!hasValidMlaHeadDimComponents(normalized, sources)) {
    if (hasHidden && hasHeads) {
      if (normalized.hiddenSize % normalized.attentionHeads !== 0 || !isPositiveInt(normalized.headDim)) {
        invalidFields.push("head_dim");
        issues.push(invalidIssue(
          "head_dim",
          normalized?.headDim,
          `Derived head_dim (${normalized.hiddenSize}/${normalized.attentionHeads}=${normalized?.headDim}) is not a positive integer`,
        ));
      }
    } else {
      missingFields.push("head_dim");
    }
  }

  const rawKvHeads = findRawField(sources, KV_HEAD_KEYS);
  const needsKvHeads = !normalized?.kvLoraRank;
  const kvOk = checkPositiveIntField(issues, missingFields, invalidFields, "num_key_value_heads", normalized?.kvHeads, {
    required: needsKvHeads,
    rawLookup: rawKvHeads,
  });
  if (kvOk && hasHeads && isPositiveInt(normalized?.kvHeads)) {
    if (normalized.kvHeads > normalized.attentionHeads || normalized.attentionHeads % normalized.kvHeads !== 0) {
      invalidFields.push("num_key_value_heads");
      issues.push(invalidIssue(
        "num_key_value_heads",
        normalized.kvHeads,
        `num_key_value_heads (${normalized.kvHeads}) must divide num_attention_heads (${normalized.attentionHeads})`,
      ));
    }
  }
}

function validateLinearAttention(normalized, recipe, sources, issues, missingFields, invalidFields) {
  let hasLinear = false;
  try {
    const schedule = attentionScheduleOf(normalized);
    hasLinear = attentionKindOf(normalized) === "linear" || (Array.isArray(schedule) && schedule.includes("linear"));
  } catch {
    hasLinear = false;
  }
  const linearCfg = normalized?.textConfig?.linear_attn_config || normalized?.raw?.linear_attn_config || null;
  const linSources = [...sources, linearCfg].filter(Boolean);
  const required = hasLinear && Boolean(recipe.requiresLinearAttentionDims);
  const checks = [
    ["linear_num_key_heads", normalized?.linearKeyHeads, LINEAR_KEY_HEADS_KEYS, ["num_heads"]],
    ["linear_num_value_heads", normalized?.linearValueHeads, LINEAR_VALUE_HEADS_KEYS, ["num_heads"]],
    ["linear_key_head_dim", normalized?.linearKeyDim, LINEAR_KEY_DIM_KEYS, ["head_dim"]],
    ["linear_value_head_dim", normalized?.linearValueDim, LINEAR_VALUE_DIM_KEYS, ["head_dim"]],
  ];
  for (const [field, value, topKeys, nestedKeys] of checks) {
    const rawTop = findRawField(sources, topKeys);
    const rawLookup = rawTop.present ? rawTop : (linearCfg ? findRawField([linearCfg], nestedKeys) : rawTop);
    if (required || rawLookup.present || value !== undefined) {
      checkPositiveIntField(issues, missingFields, invalidFields, field, value, {
        required,
        rawLookup: rawLookup.present ? rawLookup : null,
      });
    }
  }
  if (isPositiveInt(normalized?.linearKeyHeads) && isPositiveInt(normalized?.linearValueHeads)) {
    if (normalized.linearValueHeads < normalized.linearKeyHeads
      || normalized.linearValueHeads % normalized.linearKeyHeads !== 0) {
      invalidFields.push("linear_num_value_heads");
      issues.push(invalidIssue(
        "linear_num_value_heads",
        normalized.linearValueHeads,
        `linear_num_value_heads (${normalized.linearValueHeads}) must be a positive multiple of linear_num_key_heads (${normalized.linearKeyHeads})`,
      ));
    }
  }
}

function validateQuantizationConfig(normalized, issues, invalidFields) {
  const quant = quantizationConfigOf(normalized);
  if (!quant || typeof quant !== "object") return;
  const checkBits = (field, raw) => {
    if (raw === undefined || raw === null) return;
    const num = parseRawNumber(raw);
    if (!isPositiveInt(num) || num > 32) {
      invalidFields.push(field);
      issues.push(invalidIssue(field, raw, `Quantization ${field} must be an integer in [1, 32], got ${raw}`));
    }
  };
  const checkGroupSize = (field, raw, { allowPerChannel = false } = {}) => {
    if (raw === undefined || raw === null) return;
    const num = parseRawNumber(raw);
    if (!(isPositiveInt(num) || (allowPerChannel && num === -1))) {
      invalidFields.push(field);
      issues.push(invalidIssue(field, raw, `Quantization ${field} must be a positive integer, got ${raw}`));
    }
  };
  const checkBlockSize = (field, raw) => {
    if (raw === undefined || raw === null) return;
    if (!Array.isArray(raw) || raw.length !== 2 || !raw.every((d) => isPositiveInt(parseRawNumber(d)))) {
      invalidFields.push(field);
      issues.push(invalidIssue(field, JSON.stringify(raw), `Quantization ${field} must be [positiveInt, positiveInt]`));
    }
  };
  const isGptq = String(quant.quant_method || "").toLowerCase() === "gptq";
  checkBits("quantization_config.bits", quant.bits);
  checkBits("quantization_config.num_bits", quant.num_bits);
  checkGroupSize("quantization_config.group_size", quant.group_size, { allowPerChannel: isGptq });
  checkBlockSize("quantization_config.weight_block_size", quant.weight_block_size);
  for (const group of collectCompressedTensorGroups(quant)) {
    const weights = group.weights || {};
    checkBits(`quantization_config.${group.key}.num_bits`, weights.num_bits);
    checkGroupSize(`quantization_config.${group.key}.group_size`, weights.group_size);
    checkBlockSize(`quantization_config.${group.key}.block_structure`, weights.block_structure);
  }
}

function validateSecondaryFields(sources, issues, invalidFields) {
  const positiveOptionalFields = [
    ["sliding_window", ["sliding_window", "window_size"]],
    ["linear_conv_kernel_dim", ["linear_conv_kernel_dim", "linear_conv_kernel_size", "short_conv_kernel_size"]],
    ["max_position_embeddings", ["max_position_embeddings", "seq_length", "max_sequence_length"]],
  ];
  for (const [field, keys] of positiveOptionalFields) {
    const lookup = findRawField(sources, keys);
    if (lookup.present && !isPositiveInt(lookup.numeric)) {
      invalidFields.push(field);
      issues.push(invalidIssue(field, lookup.raw, `Config field "${field}" must be a positive integer, got ${lookup.raw}`));
    }
  }
  const sharedLookup = findRawField(sources, [
    "shared_expert_intermediate_size",
    "shared_expert_hidden_size",
    "shared_intermediate_size",
    "moe_shared_expert_intermediate_size",
  ]);
  if (sharedLookup.present && !isNonNegativeInt(sharedLookup.numeric)) {
    invalidFields.push("shared_expert_intermediate_size");
    issues.push(invalidIssue(
      "shared_expert_intermediate_size",
      sharedLookup.raw,
      `Config field "shared_expert_intermediate_size" must be a non-negative integer, got ${sharedLookup.raw}`,
    ));
  }
  const tieLookup = findRawField(sources, ["tie_word_embeddings"]);
  if (tieLookup.present && typeof tieLookup.raw !== "boolean") {
    invalidFields.push("tie_word_embeddings");
    issues.push(invalidIssue("tie_word_embeddings", tieLookup.raw, `Config field "tie_word_embeddings" must be a boolean, got ${typeof tieLookup.raw}`));
  }
}

function validateVisionDimensions(normalized, issues, missingFields, invalidFields) {
  if (!normalized?.hasVision) return;
  const visionConfig = normalized.visionConfig;
  const visionSources = visionConfig ? [visionConfig] : [];
  checkPositiveIntField(issues, missingFields, invalidFields, "vision_layers", normalized.visionLayers, {
    required: true,
    rawLookup: findRawField(visionSources, VISION_LAYER_KEYS),
  });
  checkPositiveIntField(issues, missingFields, invalidFields, "vision_hidden_size", normalized.visionHiddenSize, {
    required: true,
    rawLookup: findRawField(visionSources, VISION_HIDDEN_KEYS),
  });
  checkPositiveIntField(issues, missingFields, invalidFields, "vision_num_heads", normalized.visionAttentionHeads, {
    required: true,
    rawLookup: findRawField(visionSources, VISION_HEAD_KEYS),
  });
  checkPositiveIntField(issues, missingFields, invalidFields, "vision_intermediate_size", normalized.visionIntermediateSize, {
    required: true,
    rawLookup: findRawField(visionSources, VISION_INTERMEDIATE_KEYS),
  });
  if (isPositiveInt(normalized.visionHiddenSize) && isPositiveInt(normalized.visionAttentionHeads)) {
    const qkvWidth = isPositiveInt(normalized.visionQkvHiddenSize) ? normalized.visionQkvHiddenSize : normalized.visionHiddenSize;
    const rawVisionHeadDim = findRawField(visionSources, HEAD_DIM_KEYS);
    if (rawVisionHeadDim.present) {
      checkPositiveIntField(issues, missingFields, invalidFields, "vision_head_dim", normalized.visionHeadDim, {
        required: true,
        rawLookup: rawVisionHeadDim,
      });
    } else if (qkvWidth % normalized.visionAttentionHeads !== 0) {
      invalidFields.push("vision_head_dim");
      issues.push(invalidIssue(
        "vision_head_dim",
        qkvWidth / normalized.visionAttentionHeads,
        `Vision head_dim (${qkvWidth}/${normalized.visionAttentionHeads}) is not a positive integer`,
      ));
    }
  }
}

/**
 * Validate normalized model configuration for forward computation and deployment
 * conclusions. Incomplete or invalid configs still allow partial structure display
 * and authoritative physical checkpoint storage, while blocking deterministic
 * deployment fit, GPU tier recommendation, and max-context verdicts.
 */
export function validateNormalizedConfig(normalized, resolved) {
  if (resolved?.resolution !== "architecture-alias") {
    return {
      valid: false,
      reason: "unsupported-architecture",
      issues: [],
      missingFields: [],
      invalidFields: [],
    };
  }

  const issues = [];
  const missingFields = [];
  const invalidFields = [];
  const textConfig = normalized?.textConfig || normalized?.raw || {};
  const raw = normalized?.raw || {};
  const sources = textConfig === raw ? [raw] : [textConfig, raw];
  const recipe = archRecipe(resolved.architecture);

  // Core transformer dimensions required across all 23 registered architectures.
  const hasLayers = checkPositiveIntField(issues, missingFields, invalidFields, "num_hidden_layers", normalized?.layers, {
    required: true,
    rawLookup: findRawField(sources, LAYER_KEYS),
  });
  const hasHidden = checkPositiveIntField(issues, missingFields, invalidFields, "hidden_size", normalized?.hiddenSize, {
    required: true,
    rawLookup: findRawField(sources, HIDDEN_KEYS),
  });
  const hasHeads = checkPositiveIntField(issues, missingFields, invalidFields, "num_attention_heads", normalized?.attentionHeads, {
    required: true,
    rawLookup: findRawField(sources, HEAD_KEYS),
  });
  checkPositiveIntField(issues, missingFields, invalidFields, "vocab_size", normalized?.vocabSize, {
    required: true,
    rawLookup: findRawField(sources, ["vocab_size"]),
  });

  // Attention head_dim (including MLA zero-placeholder exception) and KV head divisibility.
  validateAttentionGeometry(normalized, sources, { hasHidden, hasHeads }, issues, missingFields, invalidFields);

  // FFN width: at least one of intermediate_size / moe_intermediate_size / dense_intermediate_size
  // must be a positive integer, and any explicitly specified width must be valid.
  const rawDenseFfn = findRawField(sources, INTERMEDIATE_KEYS);
  const rawMoeFfn = findRawField(sources, MOE_INTERMEDIATE_KEYS);
  const rawExplicitDenseFfn = findRawField(sources, ["dense_intermediate_size"]);
  if (rawDenseFfn.present || normalized?.intermediateSize !== undefined) {
    checkPositiveIntField(issues, missingFields, invalidFields, "intermediate_size", normalized?.intermediateSize, { rawLookup: rawDenseFfn });
  }
  if (rawMoeFfn.present || normalized?.moeIntermediateSize !== undefined) {
    checkPositiveIntField(issues, missingFields, invalidFields, "moe_intermediate_size", normalized?.moeIntermediateSize, { rawLookup: rawMoeFfn });
  }
  if (rawExplicitDenseFfn.present || normalized?.denseIntermediateSize !== undefined) {
    checkPositiveIntField(issues, missingFields, invalidFields, "dense_intermediate_size", normalized?.denseIntermediateSize, { rawLookup: rawExplicitDenseFfn });
  }
  if (!isPositiveInt(normalized?.intermediateSize)
    && !isPositiveInt(normalized?.moeIntermediateSize)
    && !isPositiveInt(normalized?.denseIntermediateSize)) {
    if (!rawDenseFfn.present && !rawMoeFfn.present && !rawExplicitDenseFfn.present) {
      missingFields.push("intermediate_size");
      issues.push(missingIssue("intermediate_size", "No positive FFN intermediate_size or moe_intermediate_size was found in config"));
    }
  }

  // MoE routing dimensions: required for known MoE architecture classes or whenever MoE fields are configured.
  const rawExperts = findRawField(sources, EXPERT_KEYS);
  const rawTopK = findRawField(sources, EXPERTS_PER_TOKEN_KEYS);
  const expectsMoe = Boolean(recipe.requiresMoe)
    || rawExperts.present
    || rawTopK.present
    || normalized?.experts !== undefined
    || normalized?.expertsPerToken !== undefined;
  const expertsValid = checkPositiveIntField(issues, missingFields, invalidFields, "num_experts", normalized?.experts, {
    required: expectsMoe,
    rawLookup: rawExperts,
  });
  const topKValid = checkPositiveIntField(issues, missingFields, invalidFields, "num_experts_per_tok", normalized?.expertsPerToken, {
    required: expectsMoe,
    rawLookup: rawTopK,
  });
  if (expectsMoe && expertsValid && topKValid && isPositiveInt(normalized?.experts) && isPositiveInt(normalized?.expertsPerToken)
    && normalized.expertsPerToken > normalized.experts) {
    invalidFields.push("num_experts_per_tok");
    issues.push(invalidIssue(
      "num_experts_per_tok",
      normalized.expertsPerToken,
      `num_experts_per_tok (${normalized.expertsPerToken}) exceeds num_experts (${normalized.experts})`,
    ));
  }

  // Per-layer FFN, attention, and indexer schedule consistency with num_hidden_layers.
  if (hasLayers) {
    const scheduleCheck = validateLayerSchedules(normalized);
    if (!scheduleCheck.valid) {
      invalidFields.push(...scheduleCheck.invalidFields);
      issues.push(...scheduleCheck.issues);
    }
  }

  // Linear attention dimensions when hybrid/linear layers are active.
  validateLinearAttention(normalized, recipe, sources, issues, missingFields, invalidFields);

  // Vision encoder dimensions when vision_config is declared.
  validateVisionDimensions(normalized, issues, missingFields, invalidFields);

  // Quantization parameters and optional secondary dimensions / strict booleans.
  validateQuantizationConfig(normalized, issues, invalidFields);
  validateSecondaryFields(sources, issues, invalidFields);

  // Loop Transformer geometry checks (only when layers is present to avoid duplicate errors).
  if (resolved.architecture === "GlmLoopForConditionalGeneration" && hasLayers) {
    const loopCheck = validateLoopConfigGeometry(normalized);
    if (!loopCheck.valid) {
      invalidFields.push(loopCheck.field);
      issues.push(invalidIssue(loopCheck.field, loopCheck.value, `Invalid loop decoder geometry for ${loopCheck.field}: ${loopCheck.value}`));
    }
  }

  return {
    valid: issues.length === 0,
    reason: issues.length === 0 ? null : "incomplete-config",
    issues,
    missingFields,
    invalidFields,
  };
}
