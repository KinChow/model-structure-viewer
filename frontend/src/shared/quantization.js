// Pure quantization config lookup and checkpoint logical-parameter decoding.
// Shared between structure/ (materialization) and cost/ (memory & byte formulas)
// so structure/ never depends on cost/.
import { canonicalModulePath } from "./modulePath.js";

const SUPPORTED_QUANT_METHODS = new Set(["gptq", "compressed-tensors", "fp8", "mxfp8"]);
// Exponent-only block scale dtypes are never logical model parameters, even if
// config.json omits quantization_config.
const SCALE_ONLY_DTYPES = new Set(["F8_E8M0"]);
const LITERAL_PATH = /^[A-Za-z0-9_.\-]+$/;
const GROUP_META_KEYS = new Set([
  "weights",
  "input_activations",
  "output_activations",
  "targets",
  "format",
  "observer_kwargs",
]);
const CONTAINER_BITS = {
  I32: 32, INT32: 32, U32: 32, UINT32: 32,
  I16: 16, INT16: 16, U16: 16, UINT16: 16,
  I8: 8, INT8: 8, U8: 8, UINT8: 8,
};

/** Parse quantization_config from top-level or nested text_config / raw config. */
export function quantizationConfigOf(config) {
  return config?.quantization_config
    ?? config?.raw?.quantization_config
    ?? config?.text_config?.quantization_config
    ?? config?.raw?.text_config?.quantization_config
    ?? null;
}

function isStrictInt(value) {
  return typeof value === "number" && Number.isSafeInteger(value);
}

function quantIssue(field, value, message) {
  return {
    code: "invalid-config-dimension",
    field,
    params: { field, value: String(value) },
    message,
  };
}

const parsedQuantCache = new WeakMap();

/**
 * Single-source parser and validator for quantization_config shared by config
 * normalization, config validation, header unpacking, and per-matrix byte billing.
 * Rejects non-integer strings, out-of-range bit widths/group sizes, and
 * conflicting aliases (e.g. bits vs num_bits) so validation and billing never diverge.
 */
export function parseQuantizationSpec(quant) {
  if (!quant || typeof quant !== "object") {
    return {
      present: false,
      valid: true,
      supported: false,
      method: "",
      bits: null,
      groupSize: null,
      weightBlockSize: null,
      scaleFmt: null,
      expertDtype: null,
      issues: [],
      invalidFields: [],
    };
  }
  const cached = parsedQuantCache.get(quant);
  if (cached) return cached;

  const issues = [];
  const invalidFields = [];
  const addIssue = (field, raw, message) => {
    invalidFields.push(field);
    issues.push(quantIssue(field, raw, message));
  };

  const method = String(quant.quant_method || quant.format || "").trim().toLowerCase();
  const explicitMethod = String(quant.quant_method || "").trim().toLowerCase();
  const effectiveMethod = explicitMethod || method;
  const supported = SUPPORTED_QUANT_METHODS.has(effectiveMethod);

  const checkBits = (field, raw) => {
    if (raw === undefined || raw === null) return null;
    if (!isStrictInt(raw) || raw < 1 || raw > 32) {
      addIssue(field, raw, `Quantization ${field} must be an integer in [1, 32], got ${raw}`);
      return null;
    }
    return raw;
  };
  const checkGroupSize = (field, raw, { allowPerChannel = false } = {}) => {
    if (raw === undefined || raw === null) return null;
    if (!(isStrictInt(raw) && (raw > 0 || (allowPerChannel && raw === -1)))) {
      addIssue(field, raw, `Quantization ${field} must be a positive integer, got ${raw}`);
      return null;
    }
    return raw;
  };
  const checkBlockSize = (field, raw) => {
    if (raw === undefined || raw === null) return null;
    if (!Array.isArray(raw) || raw.length !== 2 || !raw.every((d) => isStrictInt(d) && d > 0)) {
      addIssue(field, JSON.stringify(raw), `Quantization ${field} must be [positiveInt, positiveInt]`);
      return null;
    }
    return [raw[0], raw[1]];
  };

  const isGptq = effectiveMethod === "gptq";
  const rawBits = checkBits("quantization_config.bits", quant.bits);
  const rawNumBits = checkBits("quantization_config.num_bits", quant.num_bits);
  if (rawBits != null && rawNumBits != null && rawBits !== rawNumBits) {
    addIssue(
      "quantization_config.bits",
      `bits=${rawBits},num_bits=${rawNumBits}`,
      `Conflicting quantization bit widths: bits=${rawBits} vs num_bits=${rawNumBits}`,
    );
  }
  const groupSize = checkGroupSize("quantization_config.group_size", quant.group_size, { allowPerChannel: isGptq });
  const weightBlockSize = checkBlockSize("quantization_config.weight_block_size", quant.weight_block_size);

  const groups = collectCompressedTensorGroups(quant);
  let firstGroupBits = null;
  for (const group of groups) {
    const weights = group.weights || {};
    const groupBits = checkBits(`quantization_config.${group.key}.num_bits`, weights.num_bits);
    if (firstGroupBits == null && groupBits != null) firstGroupBits = groupBits;
    checkGroupSize(`quantization_config.${group.key}.group_size`, weights.group_size);
    checkBlockSize(`quantization_config.${group.key}.block_structure`, weights.block_structure);
  }

  let bits = rawBits ?? rawNumBits ?? firstGroupBits;
  if (bits == null && issues.length === 0) {
    if (isGptq) bits = 4;
    else if (effectiveMethod.includes("fp8")) bits = 8;
  }

  const spec = {
    present: true,
    valid: issues.length === 0,
    supported,
    method: effectiveMethod,
    bits: issues.length === 0 ? bits : null,
    groupSize: issues.length === 0 ? (groupSize ?? (isGptq ? 128 : null)) : null,
    weightBlockSize: issues.length === 0 ? weightBlockSize : null,
    scaleFmt: typeof quant.scale_fmt === "string" ? quant.scale_fmt.toLowerCase() : null,
    expertDtype: typeof quant.expert_dtype === "string" ? quant.expert_dtype.toLowerCase() : null,
    issues,
    invalidFields,
  };
  parsedQuantCache.set(quant, spec);
  return spec;
}

function simplifyRedundantWildcards(source) {
  // Strip redundant unanchored leading/trailing `.*` on single-line module paths
  // (only when there is no top-level alternation `|` that would change precedence).
  let depth = 0;
  let inClass = false;
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i];
    if (ch === "\\") { i += 1; continue; }
    if (inClass) { if (ch === "]") inClass = false; continue; }
    if (ch === "[") inClass = true;
    else if (ch === "(") depth += 1;
    else if (ch === ")" && depth > 0) depth -= 1;
    else if (ch === "|" && depth === 0) return source;
  }
  let out = source;
  if (out.startsWith(".*") && !out.startsWith(".*?")) out = out.slice(2);
  if (out.endsWith(".*") && !out.endsWith("\\.*")) out = out.slice(0, -2);
  return out || source;
}

function compilePathMatcher(entries) {
  const literals = new Set();
  const regexes = [];
  let maxLiteralSegments = 0;
  for (const entry of Array.isArray(entries) ? entries : []) {
    if (typeof entry !== "string" || !entry) continue;
    const isRegex = entry.startsWith("re:");
    const source = isRegex ? entry.slice(3) : entry;
    if (!isRegex && LITERAL_PATH.test(source)) {
      const normalized = canonicalModulePath(source);
      if (normalized) {
        literals.add(normalized);
        const segCount = normalized.split(".").length;
        if (segCount > maxLiteralSegments) maxLiteralSegments = segCount;
      }
      continue;
    }
    try {
      regexes.push(new RegExp(simplifyRedundantWildcards(source)));
    } catch {
      /* ignore invalid regex entries */
    }
  }
  return { literals, maxLiteralSegments, regexes, empty: literals.size === 0 && regexes.length === 0 };
}

function matchesLiteralSet(candidate, literals, maxLiteralSegments) {
  if (literals.has(candidate)) return true;
  if (candidate.indexOf(".") === -1) return false;
  const segments = candidate.split(".");
  const len = segments.length;
  for (let start = 0; start < len; start += 1) {
    let slice = segments[start];
    if (literals.has(slice)) return true;
    const endLimit = Math.min(len, start + maxLiteralSegments);
    for (let end = start + 1; end < endLimit; end += 1) {
      slice += `.${segments[end]}`;
      if (literals.has(slice)) return true;
    }
  }
  return false;
}

function matchesPathMatcher(candidates, matcher) {
  if (!matcher || matcher.empty) return false;
  if (matcher.literals.size > 0) {
    for (const candidate of candidates) {
      if (matchesLiteralSet(candidate, matcher.literals, matcher.maxLiteralSegments)) return true;
    }
  }
  for (const re of matcher.regexes) {
    if (candidates.some((candidate) => re.test(candidate))) return true;
  }
  return false;
}

function directMatchPaths(rawPath) {
  const path = String(rawPath || "");
  if (!path) return [];
  const candidates = new Set([path]);
  const canonical = canonicalModulePath(path);
  if (canonical) {
    candidates.add(canonical);
    if (!canonical.startsWith("model.")) candidates.add(`model.${canonical}`);
  }
  if (!path.startsWith("model.")) candidates.add(`model.${path}`);
  return [...candidates];
}

function candidateMatchPaths(rawPath) {
  const candidates = new Set(directMatchPaths(rawPath));
  if (candidates.size === 0) return [];
  // Fused expert tensors like `model.layers.1.mlp.experts.gate_up_proj` or
  // `layers.1.mlp.experts.down_proj` correspond to per-expert target patterns
  // like `experts.\d+.(?:down_proj|gate_proj|up_proj)`.
  const expanded = [];
  for (const candidate of candidates) {
    const fused = candidate.match(/^(.*(?:\.|^)experts)\.(gate_up_proj|down_proj|gate_proj|up_proj|w13|w1|w2|w3)$/);
    if (!fused) continue;
    const [, prefix, proj] = fused;
    if (proj === "gate_up_proj") {
      expanded.push(`${prefix}.0.gate_proj`, `${prefix}.0.up_proj`);
    } else {
      expanded.push(`${prefix}.0.${proj}`);
    }
  }
  for (const item of expanded) candidates.add(item);
  return [...candidates];
}

const compiledQuantCache = new WeakMap();
const LAYER_PATTERN_RE = /(?:\d|\\d|layers|decoder)/i;

function patternListMayVaryByLayer(entries) {
  for (const entry of Array.isArray(entries) ? entries : []) {
    if (typeof entry === "string" && LAYER_PATTERN_RE.test(entry)) return true;
  }
  return false;
}

function compiledQuantInfo(quant) {
  if (!quant || typeof quant !== "object") {
    return {
      excludeMatcher: null,
      groups: [],
      packedFallback: { status: "unmatched", group: null },
      mayVaryByLayer: false,
    };
  }
  const cached = compiledQuantCache.get(quant);
  if (cached) return cached;
  const excluded = quant.modules_to_not_convert ?? quant.ignore;
  const excludeMatcher = compilePathMatcher(excluded);
  const rawGroups = collectCompressedTensorGroups(quant);
  let mayVaryByLayer = patternListMayVaryByLayer(excluded);
  if (!mayVaryByLayer && quant.dynamic && typeof quant.dynamic === "object") {
    mayVaryByLayer = patternListMayVaryByLayer(Object.keys(quant.dynamic));
  }
  const groups = rawGroups.map((group) => {
    const targets = group.targets || [];
    if (!mayVaryByLayer && patternListMayVaryByLayer(targets)) mayVaryByLayer = true;
    const specificTargets = [];
    let hasGeneric = targets.length === 0;
    for (const target of targets) {
      if (isGenericTarget(target)) {
        hasGeneric = true;
        continue;
      }
      specificTargets.push(target);
    }
    return {
      group,
      signature: weightSpecSignature(group),
      targetMatcher: compilePathMatcher(specificTargets),
      hasGeneric,
      isPacked: isPackQuantizedGroup(group),
    };
  });
  const packedEntries = groups.filter((entry) => entry.isPacked).map((entry) => entry.group);
  const packedFallback = resolveUniqueGroup(packedEntries);
  const info = { excludeMatcher, groups, packedFallback, mayVaryByLayer, resolvedByPath: new Map() };
  compiledQuantCache.set(quant, info);
  return info;
}

/** Whether quantization exclusion/targeting rules can vary across physical layer indices. */
export function quantMayVaryByLayer(quant) {
  return Boolean(compiledQuantInfo(quant).mayVaryByLayer);
}

/** Whether `modulePath` is excluded by `modules_to_not_convert` or `ignore`. */
export function isExcludedByQuant(modulePath, quant, { expandFused = true } = {}) {
  if (!modulePath || !quant) return false;
  const { excludeMatcher } = compiledQuantInfo(quant);
  if (!excludeMatcher || excludeMatcher.empty) return false;
  const candidates = expandFused ? candidateMatchPaths(modulePath) : directMatchPaths(modulePath);
  return matchesPathMatcher(candidates, excludeMatcher);
}

/**
 * Flatten all config_groups entries (including nested sub-groups such as
 * Hy4.1-flash-INT4's draft sub-groups) into an order-independent array.
 */
export function collectCompressedTensorGroups(quant) {
  const root = quant?.config_groups;
  if (!root || typeof root !== "object") return [];
  const groups = [];
  const visit = (node, key, inheritedFormat) => {
    if (!node || typeof node !== "object" || Array.isArray(node)) return;
    if (node.weights && typeof node.weights === "object") {
      groups.push({
        key,
        format: node.format ?? inheritedFormat ?? quant.format ?? null,
        targets: Array.isArray(node.targets) ? node.targets : [],
        weights: node.weights,
      });
    }
    for (const [childKey, child] of Object.entries(node)) {
      if (GROUP_META_KEYS.has(childKey)) continue;
      if (child && typeof child === "object" && !Array.isArray(child)) {
        visit(child, childKey, node.format ?? inheritedFormat);
      }
    }
  };
  for (const [key, entry] of Object.entries(root)) {
    visit(entry, key, quant.format ?? null);
  }
  return groups;
}

function weightSpecSignature(group) {
  const w = group?.weights || {};
  return JSON.stringify([
    w.num_bits ?? null,
    w.type ?? null,
    w.strategy ?? null,
    w.group_size ?? null,
    w.block_structure ?? null,
    w.symmetric ?? null,
    w.scale_dtype ?? null,
  ]);
}

function isGenericTarget(target) {
  if (typeof target !== "string") return false;
  return !target.startsWith("re:") && !target.includes(".") && !target.includes("*");
}

function resolveUniqueGroup(matches) {
  if (matches.length === 0) return { status: "unmatched", group: null };
  const firstSig = weightSpecSignature(matches[0]);
  for (let index = 1; index < matches.length; index += 1) {
    if (weightSpecSignature(matches[index]) !== firstSig) {
      return { status: "conflict", group: null };
    }
  }
  return { status: "matched", group: matches[0] };
}

/**
 * Resolve the compressed-tensors config group for a module/tensor path.
 * Order-independent across config_groups keys; specific regex targets beat
 * generic class targets ("Linear"); conflicting matches return status="conflict".
 */
export function resolveCompressedTensorGroup(modulePath, quant) {
  const info = compiledQuantInfo(quant);
  if (modulePath && info.resolvedByPath?.has(modulePath)) {
    return info.resolvedByPath.get(modulePath);
  }
  const cacheResult = (res) => {
    if (modulePath && info.resolvedByPath) info.resolvedByPath.set(modulePath, res);
    return res;
  };
  if (info.groups.length === 0) {
    if (modulePath && isExcludedByQuant(modulePath, quant)) return cacheResult({ status: "ignored", group: null });
    return cacheResult({ status: "unmatched", group: null });
  }
  if (!modulePath) {
    return resolveUniqueGroup(info.groups.map((entry) => entry.group));
  }
  // Direct exclusion on the literal/canonical fused path ignores the whole tensor.
  if (isExcludedByQuant(modulePath, quant, { expandFused: false })) {
    return cacheResult({ status: "ignored", group: null });
  }
  // Fused gate_up_proj represents both gate_proj and up_proj; resolve each
  // half independently so single-side exclusion or differing weight specs
  // surface as an honest conflict instead of silently picking one half.
  const fusedGateUp = String(modulePath).match(/^(.*(?:\.|^)experts)\.gate_up_proj$/);
  if (fusedGateUp) {
    const [, prefix] = fusedGateUp;
    const gateRes = resolveCompressedTensorGroup(`${prefix}.0.gate_proj`, quant);
    const upRes = resolveCompressedTensorGroup(`${prefix}.0.up_proj`, quant);
    if (gateRes.status === "ignored" && upRes.status === "ignored") {
      return cacheResult({ status: "ignored", group: null });
    }
    if (gateRes.status === "unmatched" && upRes.status === "unmatched") {
      return cacheResult({ status: "unmatched", group: null });
    }
    if (gateRes.status === "matched" && upRes.status === "matched") {
      if (weightSpecSignature(gateRes.group) !== weightSpecSignature(upRes.group)) {
        return cacheResult({ status: "conflict", group: null });
      }
      return cacheResult(gateRes);
    }
    return cacheResult({ status: "conflict", group: null });
  }
  if (isExcludedByQuant(modulePath, quant, { expandFused: true })) {
    return cacheResult({ status: "ignored", group: null });
  }
  const candidates = candidateMatchPaths(modulePath);
  const specificMatches = [];
  const genericMatches = [];
  for (const entry of info.groups) {
    if (matchesPathMatcher(candidates, entry.targetMatcher)) {
      specificMatches.push(entry.group);
    } else if (entry.hasGeneric) {
      genericMatches.push(entry.group);
    }
  }
  if (specificMatches.length > 0) return cacheResult(resolveUniqueGroup(specificMatches));
  if (genericMatches.length > 0) return cacheResult(resolveUniqueGroup(genericMatches));
  return cacheResult({ status: "unmatched", group: null });
}

function isPackQuantizedGroup(group) {
  const bits = Number(group?.weights?.num_bits);
  const format = String(group?.format || "").toLowerCase();
  return (Number.isFinite(bits) && bits > 0 && bits < 8) || format.includes("pack");
}

function packedWeightBits(quant) {
  if (!quant) return 4;
  const spec = parseQuantizationSpec(quant);
  if (!spec.valid) return null;
  if (spec.method === "gptq") return spec.bits;
  if (spec.method === "compressed-tensors") {
    const groups = collectCompressedTensorGroups(quant);
    const packedGroups = groups.filter(isPackQuantizedGroup);
    const resolved = resolveUniqueGroup(packedGroups.length > 0 ? packedGroups : groups);
    return resolved.status === "matched" ? (resolved.group?.weights?.num_bits || 4) : null;
  }
  return 4;
}

function compressedGroupSize(quant) {
  const groups = collectCompressedTensorGroups(quant);
  const packedGroups = groups.filter(isPackQuantizedGroup);
  const resolved = resolveUniqueGroup(packedGroups.length > 0 ? packedGroups : groups);
  return resolved.status === "matched" ? (resolved.group?.weights?.group_size || 0) : 0;
}

/**
 * Unpack safetensors header storage counts into logical elements (out x in).
 * Returns null for unknown/unsupported schemes, mixed-precision without
 * per-tensor metadata, or missing parameterCount.
 */
export function logicalElementsFromHeader(header, quant) {
  const fromTensors = logicalParameterSummaryFromTensors(header?.tensors, quant);
  if (fromTensors) return fromTensors.total;
  const counts = header?.parameterCount;
  if (!counts || typeof counts !== "object") return null;
  const method = quant?.quant_method;
  if (quant && !SUPPORTED_QUANT_METHODS.has(method)) return null;
  if (method === "compressed-tensors") {
    const groups = collectCompressedTensorGroups(quant);
    const distinctSpecs = new Set(groups.map(weightSpecSignature));
    if (String(quant.format || "").toLowerCase() === "mixed-precision" || distinctSpecs.size > 1) {
      return null;
    }
  }
  const bits = packedWeightBits(quant);
  if (!bits || bits <= 0) return null;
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
 * auxiliary `qzeros`/`g_idx`, compressed-tensors `weight_packed`/`*_packed`
 * from `weight_scale`/`*_scale`/`weight_shape`, or FP8-family weights from
 * their scale tensors. Learnable tensors with `scale` in their name (such as
 * `hc_scale` or `slot_scale`) remain counted unless paired with a packed
 * weight tensor.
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
  const spec = parseQuantizationSpec(quant);
  const method = spec.method;
  if (!spec.valid || !SUPPORTED_QUANT_METHODS.has(method)) return null;
  const mixedNvfp4 = method === "mxfp8" && quant.moe_quant_algo === "NVFP4";
  const gptqBits = method === "gptq" ? spec.bits : 4;
  if (method === "gptq" && (!isStrictInt(gptqBits) || gptqBits <= 0)) return null;
  const gptqFactor = 32 / gptqBits;
  const uniquePackedFallback = method === "compressed-tensors"
    ? compiledQuantInfo(quant).packedFallback
    : { status: "unmatched", group: null };
  const tensorNames = method === "compressed-tensors"
    ? new Set(tensors.map((tensor) => String(tensor?.name || "")))
    : null;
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
    const suffix = name.split(".").at(-1) || "";
    const shape = Array.isArray(tensor?.shape) ? tensor.shape : null;
    if (!shape || shape.some((dim) => !Number.isFinite(dim) || dim < 0)) continue;
    const elements = shape.reduce((product, dim) => product * dim, 1);
    if (!(elements > 0)) continue;
    const dtype = String(tensor.dtype || "").toUpperCase();
    if (method === "gptq") {
      if (suffix === "qweight") add("GPTQ", elements * gptqFactor);
      else if (suffix === "qzeros" || suffix === "g_idx" || suffix === "scales") continue;
      else add(dtype, elements);
    } else if (method === "compressed-tensors") {
      if (SCALE_ONLY_DTYPES.has(dtype)) continue;
      if (suffix === "weight_scale" || suffix === "weight_shape" || suffix === "weight_scale_inv" || suffix === "weight_zero_point") {
        continue;
      }
      if (suffix.endsWith("_scale")) {
        const stem = name.slice(0, -"_scale".length);
        if (tensorNames.has(`${stem}_packed`) || tensorNames.has(`${stem}.weight_packed`)) continue;
      }
      if (suffix.endsWith("_shape")) {
        const stem = name.slice(0, -"_shape".length);
        if (tensorNames.has(`${stem}_packed`)) continue;
      }
      if (suffix.endsWith("_zero_point")) {
        const stem = name.slice(0, -"_zero_point".length);
        if (tensorNames.has(`${stem}_packed`)) continue;
      }
      const isWeightPacked = suffix === "weight_packed";
      const isCustomPacked = !isWeightPacked && suffix.endsWith("_packed");
      if (isWeightPacked || isCustomPacked) {
        const modulePath = isWeightPacked
          ? name.slice(0, -".weight_packed".length)
          : name.slice(0, -"_packed".length);
        const resolved = resolveCompressedTensorGroup(modulePath, quant);
        if (resolved.status === "conflict") return null;
        let group = resolved.status === "matched" ? resolved.group : null;
        if (!group && resolved.status !== "ignored" && uniquePackedFallback.status === "matched") {
          group = uniquePackedFallback.group;
        }
        if (!group || !isPackQuantizedGroup(group)) return null;
        const containerBits = CONTAINER_BITS[dtype];
        const numBits = Number(group.weights?.num_bits);
        if (!containerBits || !Number.isFinite(numBits) || numBits <= 0 || numBits >= containerBits || containerBits % numBits !== 0) {
          return null;
        }
        const packedFactor = containerBits / numBits;
        const logicalDtype = dtype === "U8" ? "MXFP4" : "PACKED";
        add(logicalDtype, elements * packedFactor);
      } else {
        add(dtype, elements);
      }
    } else {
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
      else add(dtype, elements);
    }
  }
  return total > 0 ? { total, logicalParameterCount } : null;
}

/**
 * Return logical parameter count for UI/what-if consumers.
 * Prefers explicit sidecar logicalParameterTotal, then tensor-role decoding,
 * then header dtype-bucket unpacking. Unsupported quantization schemes or
 * ambiguous/conflicting mixed-precision headers return null so unconfirmed
 * packed storage is never misreported as logical params.
 */
export function logicalParameterTotalFromHeader(header, quant, { roleSummary } = {}) {
  if (header?.diagnostic?.unknownDtypes?.length > 0) return null;
  if (Number.isFinite(header?.logicalParameterTotal) && header.logicalParameterTotal > 0) {
    return header.logicalParameterTotal;
  }
  const hasTensors = Array.isArray(header?.tensors) && header.tensors.length > 0;
  if (hasTensors) {
    const fromTensors = roleSummary !== undefined
      ? roleSummary
      : logicalParameterSummaryFromTensors(header.tensors, quant);
    if (quant) return fromTensors ? fromTensors.total : null;
    if (fromTensors) return fromTensors.total;
  }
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
