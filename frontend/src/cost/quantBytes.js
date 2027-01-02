// 量化容量的 per-matrix 精确计算。
//
// 为什么存在：无 checkpoint 证据时，量化容量此前是标量
// `quantizationBytesPerParameter`（所有参数一个字节宽），scale 张量整片缺失。
// 量化容量其实是**逐矩阵**可精确计算的 —— 每个线性层的 [out, in] 在结构树上
// 就有（derivedLinearShape），块的 scale 形状 = ceil(out/b0)·ceil(in/b1)。
//
// 覆盖四种量化方案（2026-09-09 全量落地）：
// - fp8（weight_block_size [b0,b1]）：权重 1B/元素 + scale（scale_fmt "ue8m0"
//   为 1B/块，否则 fp32 4B/块）
// - mxfp8（weight_block_size [1,32]）：权重 1B/元素 + e8m0 scale 1B/块
//   （MXFP8 的 scale 是 32 元素一组的 e8m0）
// - gptq（bits 4, group_size gs）：int4 打包 bits/8 B/元素 + scales fp16
//   2B/(out·in/gs) + qzeros int4 (bits/8)B/(out·in/gs)
// - compressed-tensors（Kimi K2 系/K3）：w4a16 int4（0.5B/元素 + fp16 scale
//   每组，symmetric）与 mxfp4（0.5B/元素 + e8m0 1B/32 组）；"ignore" 数组 =
//   modules_to_not_convert 同义，条目支持 "re:" 前缀正则
//
// 哪些矩阵被量化由 config 的 dynamic / modules_to_not_convert（或
// compressed-tensors 的 ignore）声明（"-:" / "re:" 前缀 = 排除路径正则，
// 如 GPTQ 的 "-:.*attn.*"），isQuantizedPath 判定。

import { canonicalModulePath } from "../shared/modulePath.js";
import {
  collectCompressedTensorGroups,
  isExcludedByQuant,
  parseQuantizationSpec,
  quantizationConfigOf,
  quantMayVaryByLayer,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  resolveCompressedTensorGroup,
} from "../shared/quantization.js";

export {
  collectCompressedTensorGroups,
  isExcludedByQuant,
  parseQuantizationSpec,
  quantizationConfigOf,
  quantMayVaryByLayer,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  resolveCompressedTensorGroup,
};

const I4 = 0.5;
const FP8 = 1;
const FP16 = 2;
const FP32 = 4;

function ceilDiv(a, b) {
  return Math.ceil(a / Math.max(b, 1));
}

/** 一个 [out, in] 权重矩阵在给定量化方案下的精确字节（权重 + scale + zeros）。 */
export function quantLinearWeightBytes({ out, inn, quant, path } = {}) {
  if (!quant || !Number.isFinite(out) || !Number.isFinite(inn) || out <= 0 || inn <= 0) return null;
  const spec = parseQuantizationSpec(quant);
  if (!spec.valid || !spec.supported) return null;
  const method = spec.method;
  if (method === "fp8" || method === "mxfp8") {
    if (spec.expertDtype === "mxfp4"
      && /(?:^|\.)(?:experts|expert_mlp)(?:\.|$)/.test(String(path || ""))
      && !/(?:^|\.)shared_experts(?:\.|$)/.test(String(path || ""))) {
      return out * inn * 0.5 + out * ceilDiv(inn, 32) * 1;
    }
    const [b0, b1] = spec.weightBlockSize || [];
    if (!b0 || !b1) return null;
    const scaleBytes = method === "mxfp8" || spec.scaleFmt === "ue8m0" ? 1 : FP32;
    return out * inn * FP8 + ceilDiv(out, b0) * ceilDiv(inn, b1) * scaleBytes;
  }
  if (method === "gptq") {
    const bits = spec.bits;
    if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 32) return null;
    const groupSize = spec.groupSize === -1 ? inn : spec.groupSize;
    if (!Number.isSafeInteger(groupSize) || groupSize <= 0) return null;
    const groups = ceilDiv(inn, groupSize);
    return out * inn * (bits / 8) + out * groups * (FP16 + (bits / 8));
  }
  if (method === "compressed-tensors") {
    // vLLM compressed-tensors：按 path 匹配 config_groups（支持多组混合精度与嵌套草稿组）；
    // 未传 path 且全组一致时走唯一组，冲突或无法判定返回 null（诚实缺项）。
    const resolved = resolveCompressedTensorGroup(path, quant);
    if (resolved.status !== "matched" || !resolved.group?.weights) return null;
    const weights = resolved.group.weights;
    if (weights.type === "float" && weights.num_bits === 8 && weights.strategy === "block") {
      const [b0, b1] = weights.block_structure || [];
      if (!(b0 > 0) || !(b1 > 0)) return null;
      const scaleBytes = String(weights.scale_dtype || "").toLowerCase().includes("uint8") ? 1 : FP32;
      return out * inn * FP8 + ceilDiv(out, b0) * ceilDiv(inn, b1) * scaleBytes;
    }
    const rawGroup = weights.group_size;
    const groupSize = rawGroup === undefined ? 128 : rawGroup;
    if (!Number.isSafeInteger(groupSize) || groupSize <= 0) return null;
    if (weights.type === "int" && weights.strategy === "group") {
      if (!weights.symmetric) return null;
      const bits = weights.num_bits === undefined ? 4 : weights.num_bits;
      if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 32) return null;
      return out * inn * (bits / 8) + out * ceilDiv(inn, groupSize) * FP16;
    }
    if (weights.type === "float" && weights.num_bits === 4) {
      return out * inn * 0.5 + out * ceilDiv(inn, groupSize) * 1;
    }
    return null;
  }
  return null;
}

/**
 * 路径是否被量化。dynamic / modules_to_not_convert 的语义照抄 vLLM：
 * dynamic 的 key 不带 "-:" 前缀 = 显式量化的模块，"-:" 前缀 = 排除的正则，
 * 后出现的声明覆盖先出现的。
 *
 * 字面路径 pattern 剥 HF 根包装 model. / language_model. 后再匹配树 id。
 * 图 id 已是 HF `_modules` 名（visual / vision_tower），不再做中段别名桥接。
 */
const LITERAL_PATH = /^[A-Za-z0-9_.\-]+$/;

function pathCandidates(path) {
  const value = String(path || "");
  if (!value) return [];
  const candidates = [value];
  if (!value.startsWith("model.")) candidates.push(`model.${value}`);
  return candidates;
}

const dynamicRulesCache = new WeakMap();

function compiledDynamicRules(quant) {
  const dynamic = quant?.dynamic;
  if (!dynamic || typeof dynamic !== "object") return null;
  const cached = dynamicRulesCache.get(quant);
  if (cached) return cached;
  const rules = [];
  for (const [pattern, value] of Object.entries(dynamic)) {
    const isExclude = pattern.startsWith("-:");
    const source = isExclude ? pattern.slice(2) : pattern;
    try {
      // 字面路径走真值绑定的规范化；正则片段原样通过（见上注）
      const re = new RegExp(LITERAL_PATH.test(source) ? canonicalModulePath(source) : source);
      rules.push({ re, value: isExclude ? false : value });
    } catch {
      continue;
    }
  }
  dynamicRulesCache.set(quant, rules);
  return rules;
}

export function isQuantizedPath(path, quant) {
  if (!quant) return false;
  // modules_to_not_convert / ignore 规则复用 shared/quantization.js 单源（含编译缓存）。
  if (isExcludedByQuant(path, quant)) return false;
  if (quant.quant_method === "compressed-tensors" && collectCompressedTensorGroups(quant).length > 0) {
    return resolveCompressedTensorGroup(path, quant).status === "matched";
  }
  const rules = compiledDynamicRules(quant);
  if (!rules) return true;
  const candidates = pathCandidates(path);
  let matched = null;
  for (const rule of rules) {
    if (candidates.some((candidate) => rule.re.test(candidate))) matched = rule.value;
  }
  return matched !== false;
}
