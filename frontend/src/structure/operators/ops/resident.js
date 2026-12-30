/** 每 token 驻留 cache 元素（容量，不是这次 forward 的 kvRead）。
 *  ref: vLLM AttentionSpec / MLAAttentionSpec / CompressorStateCache。
 *  - kvElements/indexElements = **全驻留**（含有界滑窗），W5 capacity↔kvRead 对账用，语义不变。
 *  - 带 kvDtype 时额外声明 dsv4 的**边际 + 逐 dtype**口径：growthKvElements/growthIndexElements =
 *    随 token 线性增长的压缩 KV/index（排除有界滑窗），配 cache_kv_dtype/cache_index_dtype（F4/F8）。
 *    仅 residentMemoryFromGraph 的每 token 报告消费；无 kvDtype 的叶（非 dsv4/合成图）行为不变。 */
export function cacheResidentDecl({
  kvElements = 0, indexElements = 0, growthKvElements, growthIndexElements, kvDtype, indexDtype,
} = {}) {
  const out = { cache_kv_elements: kvElements, cache_index_elements: indexElements };
  if (kvDtype) {
    out.cache_kv_dtype = kvDtype;
    out.cache_kv_growth_elements = growthKvElements ?? 0;
    out.cache_index_growth_elements = growthIndexElements ?? 0;
    out.cache_index_dtype = indexDtype ?? kvDtype;
  }
  return out;
}

/** SGLang temporal(ssm) state dtype：默认 fp32；config.mamba_ssm_dtype 可覆盖为 bf16/fp16。 */
function normalizeSsmStateDtype(dtype) {
  const s = String(dtype || "").toLowerCase().replace(/^torch\./, "");
  if (s === "bfloat16" || s === "bf16") return "BF16";
  if (s === "float16" || s === "fp16" || s === "f16") return "F16";
  return "F32"; // 缺省 fp32（vLLM/SGLang 默认；SGLang mamba2_state_dtype temporal 默认 fp32）
}

/** KDA/GDN request state 元素。ref: vLLM MambaStateShapeCalculator.kda_state_shape。
 *  SGLang `mamba2_state_dtype`：conv 恒 bf16(2B)、temporal(recurrent/ssm) 默认 fp32(4B)。
 *  memory lens 按 conv/recurrent 分量逐 dtype 计（Bug2 修复：此前统一 bf16 低估线性 state ~48%）；
 *  state_elements 保留总量给 parallel.js / W5 / 向后兼容。config 覆盖经 normalized.mambaSsmDtype。 */
export function linearStateResidentDecl(normalized) {
  const keyHeads = normalized.linearKeyHeads || normalized.attentionHeads || 0;
  const valueHeads = normalized.linearValueHeads || normalized.attentionHeads || 0;
  const keyDim = normalized.linearKeyDim || normalized.headDim || 0;
  const valueDim = normalized.linearValueDim || normalized.valueHeadDim || keyDim;
  const kernel = Math.max(0, (normalized.linearConvKernelSize || 1) - 1);
  const convElements = keyHeads * keyDim * 2 + valueHeads * valueDim;
  const recurrentElements = valueHeads * valueDim * keyDim;
  const convStateElements = convElements * kernel;
  return {
    state_elements: convStateElements + recurrentElements,
    state_conv_elements: convStateElements,
    state_recurrent_elements: recurrentElements,
    state_recurrent_dtype: normalizeSsmStateDtype(normalized.mambaSsmDtype),
  };
}
