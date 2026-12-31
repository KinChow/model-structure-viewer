// Pure quantization config lookup and checkpoint logical-parameter decoding.
// Shared between structure/ (materialization) and cost/ (memory & byte formulas)
// so structure/ never depends on cost/.

const SUPPORTED_QUANT_METHODS = new Set(["gptq", "compressed-tensors", "fp8", "mxfp8"]);
// Exponent-only block scale dtypes are never logical model parameters, even if
// config.json omits quantization_config.
const SCALE_ONLY_DTYPES = new Set(["F8_E8M0"]);

/** Parse quantization_config from top-level or nested text_config / raw config. */
export function quantizationConfigOf(config) {
  return config?.quantization_config
    ?? config?.raw?.quantization_config
    ?? config?.text_config?.quantization_config
    ?? config?.raw?.text_config?.quantization_config
    ?? null;
}

function packedWeightBits(quant) {
  if (!quant) return 4;
  if (quant.quant_method === "gptq") return quant.bits || 4;
  if (quant.quant_method === "compressed-tensors") {
    const weights = Object.values(quant.config_groups || {})[0]?.weights;
    return weights?.num_bits || 4;
  }
  return 4;
}

function compressedGroupSize(quant) {
  const weights = Object.values(quant?.config_groups || {})[0]?.weights;
  return weights?.group_size || 0;
}

/**
 * Unpack safetensors header storage counts into logical elements (out x in).
 * Returns null for unknown/unsupported schemes or missing parameterCount.
 */
export function logicalElementsFromHeader(header, quant) {
  const fromTensors = logicalParameterSummaryFromTensors(header?.tensors, quant);
  if (fromTensors) return fromTensors.total;
  const counts = header?.parameterCount;
  if (!counts || typeof counts !== "object") return null;
  const method = quant?.quant_method;
  if (quant && !SUPPORTED_QUANT_METHODS.has(method)) return null;
  const bits = packedWeightBits(quant);
  const i32Factor = 32 / bits;
  let packedLogical = 0;
  let passthrough = 0;
  for (const [dtype, n] of Object.entries(counts)) {
    if (!Number.isFinite(n) || n <= 0) continue;
    const key = String(dtype).toUpperCase();
    if (SCALE_ONLY_DTYPES.has(key)) continue;
    if (quant && key === "U8") continue;
    if (key === "F16" && method === "gptq") continue;
    if (quant && key === "I32") {
      packedLogical += n * i32Factor;
      continue;
    }
    if (quant && key === "I8") {
      packedLogical += n * 2;
      continue;
    }
    passthrough += n;
  }
  let logical = packedLogical + passthrough;
  if (method === "gptq") {
    // I32 * (32 / bits) unpacks qzeros too; F16 scales match qzeros numel.
    logical -= counts.F16 || 0;
  } else if (method === "compressed-tensors") {
    const groupSize = compressedGroupSize(quant);
    if (groupSize > 0 && packedLogical > 0) logical -= packedLogical / groupSize;
  }
  return logical > 0 ? logical : null;
}

/**
 * Decode logical parameters from tensor roles when the safetensors header is
 * available. Dtype buckets alone cannot distinguish GPTQ `qweight` from
 * auxiliary `qzeros`/`g_idx`, compressed-tensors `weight_packed` from
 * `weight_shape`, or FP8-family weights from their scale tensors. Those
 * metadata tensors must not inflate model parameters.
 */
export function logicalParameterSummaryFromTensors(tensors, quant) {
  if (!Array.isArray(tensors) || tensors.length === 0) return null;
  if (!quant) {
    let hasScaleOnly = false;
    let total = 0;
    const logicalParameterCount = {};
    for (const tensor of tensors) {
      const shape = Array.isArray(tensor?.shape) ? tensor.shape : null;
      if (!shape || shape.some((dim) => !Number.isFinite(dim) || dim < 0)) continue;
      const elements = shape.reduce((product, dim) => product * dim, 1);
      if (!(elements > 0)) continue;
      const dtype = String(tensor?.dtype || "UNKNOWN").toUpperCase();
      if (SCALE_ONLY_DTYPES.has(dtype)) {
        hasScaleOnly = true;
        continue;
      }
      total += elements;
      logicalParameterCount[dtype] = (logicalParameterCount[dtype] || 0) + elements;
    }
    return hasScaleOnly && total > 0 ? { total, logicalParameterCount } : null;
  }
  const method = quant.quant_method;
  if (!SUPPORTED_QUANT_METHODS.has(method)) return null;
  const mixedNvfp4 = method === "mxfp8" && quant.moe_quant_algo === "NVFP4";
  const bits = packedWeightBits(quant);
  const factor = 32 / bits;
  let total = 0;
  const logicalParameterCount = {};
  const add = (dtype, value) => {
    if (!(value > 0)) return;
    total += value;
    const key = String(dtype || "UNKNOWN").toUpperCase();
    logicalParameterCount[key] = (logicalParameterCount[key] || 0) + value;
  };
  for (const tensor of tensors) {
    const name = String(tensor?.name || "");
    const suffix = name.split(".").at(-1);
    const shape = Array.isArray(tensor?.shape) ? tensor.shape : null;
    if (!shape || shape.some((dim) => !Number.isFinite(dim) || dim < 0)) continue;
    const elements = shape.reduce((product, dim) => product * dim, 1);
    if (!(elements > 0)) continue;
    if (method === "gptq") {
      if (suffix === "qweight") add("GPTQ", elements * factor);
      else if (suffix === "qzeros" || suffix === "g_idx" || suffix === "scales") continue;
      else add(tensor.dtype, elements);
    } else if (method === "compressed-tensors") {
      if (suffix === "weight_packed") {
        // compressed-tensors int4 uses I32 containers (8 values/unit), while
        // native MXFP4 uses U8 containers (2 values/unit). The config's
        // num_bits alone cannot distinguish these storage units.
        const dtype = String(tensor.dtype || "").toUpperCase();
        const packedFactor = dtype === "U8" ? 2 : factor;
        const logicalDtype = dtype === "U8" ? "MXFP4" : "PACKED";
        add(logicalDtype, elements * packedFactor);
      } else if (suffix === "weight_scale" || suffix === "weight_shape") continue;
      else add(tensor.dtype, elements);
    } else {
      const dtype = String(tensor.dtype || "").toUpperCase();
      if (mixedNvfp4) {
        if (dtype === "U8" && suffix === "weight_packed") {
          add("PACKED_FP4", elements * 2);
          continue;
        }
        if (["weight_scale", "weight_global_scale", "input_global_scale"].includes(suffix)) continue;
      }
      // FP8-family checkpoints store block scales either as E8M0/U8 tensors
      // or as `weight_scale_inv` tensors in BF16/F32. DeepSeek V4 FP8-family
      // checkpoints additionally use I8 `weight` tensors for packed FP4 experts.
      if (SCALE_ONLY_DTYPES.has(dtype) || (method === "mxfp8" && dtype === "U8")) continue;
      if (/(?:^|\.)weight_scale_inv$/.test(name)) continue;
      if (dtype === "I8" && suffix === "weight") add("PACKED_FP4", elements * 2);
      else add(tensor.dtype, elements);
    }
  }
  return total > 0 ? { total, logicalParameterCount } : null;
}

/**
 * Return logical parameter count for UI/what-if consumers.
 * Prefers explicit sidecar logicalParameterTotal, then tensor-role decoding,
 * then header dtype-bucket unpacking. Unsupported quantization schemes return
 * null so unconfirmed packed storage is never misreported as logical params.
 */
export function logicalParameterTotalFromHeader(header, quant) {
  if (Number.isFinite(header?.logicalParameterTotal) && header.logicalParameterTotal > 0) {
    return header.logicalParameterTotal;
  }
  const fromTensors = logicalParameterSummaryFromTensors(header?.tensors, quant);
  if (fromTensors) return fromTensors.total;
  if (quant) {
    if (!SUPPORTED_QUANT_METHODS.has(quant.quant_method)) return null;
    return logicalElementsFromHeader(header, quant);
  }
  if (header?.parameterCount && typeof header.parameterCount === "object") {
    const hasScaleOnly = Object.keys(header.parameterCount).some(
      (dtype) => SCALE_ONLY_DTYPES.has(String(dtype).toUpperCase()) && header.parameterCount[dtype] > 0,
    );
    if (hasScaleOnly) return logicalElementsFromHeader(header, null);
  }
  if (!Number.isFinite(header?.parameterTotal) || header.parameterTotal <= 0) return null;
  return header.parameterTotal;
}
