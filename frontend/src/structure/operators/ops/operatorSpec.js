import { formulaForOperator } from "../formulas/index.js";
import { shapeFlow, shapesAndDims } from "../shapes.js";

export function cleanAttributes(attributes) {
  return Object.fromEntries(
    Object.entries(attributes).filter(([, value]) => value !== undefined && value !== null),
  );
}

export function operatorSpec(id, name, operatorId, attributes = {}, numericShapes = {}) {
  const formula = formulaForOperator(operatorId);
  return {
    kind: "operator",
    id,
    name,
    operatorId,
    input_shape: numericShapes.input,
    output_shape: numericShapes.output,
    attributes: cleanAttributes({
      formula: formula?.formula,
      explanation: formula?.explanation,
      inputs: formula?.inputs,
      outputs: formula?.outputs,
      ...attributes,
      // P4：归一化族与线性族的权重声明由本工厂按形状自动产出（约 60 处调用点不
      // 逐一手写，出处 = sharding_matrix.md「统一助手按现有形状自动产出」）。
      // 显式传 weightMatrices 的调用点覆盖自动值。
      ...normWeightMatrices(operatorId, numericShapes.input, attributes),
      ...linearWeightMatrices(operatorId, id, numericShapes, attributes),
    }),
  };
}

// ---------------------------------------------------------------------------
// N2-4 W-A（docs/details/sharding_matrix.md 层 1）：weightMatrices 权重声明。
//
// 根因是「每个权重矩阵的 [out, in, 数量, 精度, 分片亲和]」没有单一住址——散在
// counts 闭式公式、nodeWeightBytes 的 weight_shapes、quantBytes 路径匹配、
// parallel.js 路径正则四处互不一致的载体里。层 1 把它种进叶子 attributes：
//
//   weightMatrices: [{ class, out, in, count, matrices }, ...]
//
//   - 每组 = 共享同一量化处理与分片亲和的矩阵集合；class ∈ tp | ep | vocab |
//     replicated（与 parallel.js 的分片轴对应；dtype 不进声明——未量化参数走
//     paramDtypes，量化字节由层 2 消费者按 quant 方案计算）；
//   - count × matrices × out × in = 该组全部元素，与叶 counts.bytes.weights
//     逐位可对账（锚 1，modelIdentities.test.js；权重字节恒等式已锚定叶
//     counts，因此声明写错立即红）；
//   - out/in 从与 numericShapes 同源的 dims 取正维宽度，声明与形状不会漂移；
//   - 无声明的叶子走 parallel.js 规则表回退（行为逐位不变），声明逐步覆盖。
// ---------------------------------------------------------------------------

/** dims 数组的正维宽度（-1/null = 自由/未知维，不参与乘积；与 extractor 的 staticWidth 同口径）。 */
export function dimWidth(d) {
  return Array.isArray(d)
    ? d.filter((value) => Number.isFinite(value) && value > 0).reduce((total, value) => total * value, 1)
    : 0;
}

/**
 * 一组权重声明（schema v2，2026-09-10 用户裁决：切分维度建模是真需求 + 可读性
 * 优先 + 量化建模对齐成熟方案，不自己造轮子）：
 *
 *   { class, shape, count, matrices, split, quantizable, param_dtype }
 *
 * - **shape**：张量形状数组（safetensors/state_dict 的成熟表示——向量 [heads]、
 *   卷积核 [width, kernel]、矩阵 [out, in]）。out = shape[0]、in = 其余维乘积
 *  （||1）为派生字段，供现有消费者（sharding/aggregate/锚 1）零改动使用；
 * - **split**：切分维度，成熟命名取自 vLLM 的并行类一一对应——
 *   `MergedColumnParallelLinear`（gate_up/qkv，沿 output 切）→ "output"，
 *   `RowParallelLinear`（down/o_proj，沿 input 切）→ "input"，
 *   replicated（router/norm/向量参数）→ null。出处：vLLM `linear.py`
 *   `create_weights` 的 `ModelWeightParameter(input_dim=1, output_dim=0)` ——
 *   切分轴是权重参数的一级属性；当前消费者只算 ÷tp 总量比例，split 是为
 *   维度级建模（w1/w3 列切、w2 行切）预留的一级字段，不改变现有行为；
 * - **quantizable**：量化方案只作用于 Linear 权重矩阵（HF quantization_config
 *   规范 targets: ["Linear"]，vLLM/SGLang 同）。norm scale/bias/衰减参数等
 *   非 Linear 参数显式标 false；
 * - **param_dtype**：引用 `formulas/paramDtypes.js` 的 FP32_PARAMS 键（不携带
 *   字节数——dtype 知识仍单源在登记表），供锚 1 的 dtype-aware 判据使用。
 */
export function weightMatrixDecl(klass, {
  shape, out, in: inDim, count = 1, matrices = 1, split = null, quantizable = true, param_dtype = undefined, shared = false, physical_target = undefined,
}) {
  let resolvedOut = out;
  let resolvedIn = inDim;
  if (Array.isArray(shape)) {
    resolvedOut = shape[0];
    resolvedIn = shape.slice(1).reduce((total, value) => total * value, 1) || 1;
  }
  const group = { class: klass, out: resolvedOut, in: resolvedIn, count, matrices };
  if (Array.isArray(shape)) group.shape = shape;
  if (split) group.split = split;
  if (!quantizable) group.quantizable = false;
  if (param_dtype) group.param_dtype = param_dtype;
  if (shared) group.shared = true;
  if (physical_target) group.physical_target = physical_target;
  return group;
}

// 归一化族：权重是**最后一维**那么长、跨其余维度共享（RMSNorm 沿最后一维归一）。
// 逐头 norm（q_norm/k_norm = RMSNorm(head_dim)、GDN 输出门 = RMSNormGated(head_v_dim)）
// 因此不能用正维乘积，否则放大 heads 倍 —— 与 formulas/extractor.js 的
// normWeightWidth 同判据（该函数是 counts 侧的同一知识，此处不能各写一遍公式，
// 但两侧都从同一个 input_shape 取最后一维，声明与 counts 逐位可对账，锚 1 执法）。
const NORM_OPS = new Set(["rmsnorm", "gemma_rmsnorm", "gated_rmsnorm"]);

/** 归一化族叶的自动声明（replicated：norm 权重每卡各持一份，不切）。 */
function normWeightMatrices(operatorId, inputShape, attributes) {
  if (!NORM_OPS.has(operatorId) || attributes?.weightMatrices) return null;
  const width = Array.isArray(inputShape)
    ? [...inputShape].reverse().find((value) => Number.isFinite(value) && value > 0)
    : undefined;
  if (!width) return null;
  // LayerNorm（affine_bias）有 bias，权重 2×宽度 —— 与 rmsnormCounts 同口径。
  const matrices = attributes?.affine_bias === true ? 2 : 1;
  // norm 的 scale/bias 不是 Linear 权重，量化方案不作用于它（HF quantization_config
  // targets: ["Linear"]，vLLM/SGLang 同）。
  return { weightMatrices: [weightMatrixDecl("replicated", { shape: [width], matrices, quantizable: false })] };
}

// 线性族：ColumnParallel/RowParallel 都按 tp 切，唯一例外是 lm_head/embed（vocab
// 轴，受 vocabParallel 开关支配）与 MoE router（每卡各算一份完整门控，vLLM/SGLang
// 的 gate 不切 —— replicated）。判据用**结构化 id 末段**，不用 display name（§3.2）。
// split 轴与 vLLM 的并行类一一对应（qwen3_moe.py:97,104,289）：gate_up/qkv =
// MergedColumnParallelLinear → "output"；down/o_proj = RowParallelLinear → "input"。
const VOCAB_LINEAR = /(^|\.)(lm_head|output)(\.linear)?$/;
const REPLICATED_LINEAR = /(^|\.)(router|hash_router|main_proj|confidence_head|markov_w2|eh_proj|e_proj|h_proj)$/;
const OUTPUT_SPLIT_LINEAR = /(^|\.)(gate_proj|up_proj|gate_up|q_proj|k_proj|v_proj|qkv_proj|qkvz_proj|in_proj_qkvb|w13|fc_embedding|fc_hidden|fc)$/;
const INPUT_SPLIT_LINEAR = /(^|\.)(down_proj|o_proj|out_proj|w2)$/;

/** 线性叶的自动声明：out/in 取正维乘积（与 extractor 的 derivedLinearShape 同口径）。 */
function linearWeightMatrices(operatorId, id, numericShapes, attributes) {
  if (operatorId !== "linear" || attributes?.weightMatrices) return null;
  // 文本 token 嵌入走 embedding 类型节点，不经本工厂；此处只处理 linear 叶。
  const out = dimWidth(numericShapes?.output);
  const inDim = dimWidth(numericShapes?.input);
  if (!(out > 0) || !(inDim > 0)) return null;
  const path = String(id || "");
  const klass = VOCAB_LINEAR.test(path) ? "vocab" : REPLICATED_LINEAR.test(path) ? "replicated" : "tp";
  const split = klass !== "tp" ? null
    : OUTPUT_SPLIT_LINEAR.test(path) ? "output"
    : INPUT_SPLIT_LINEAR.test(path) ? "input"
    : null;
  // bias 也是权重（out 个），与 linearCounts 同口径 —— 用第二组 [out] 表达；
  // bias 不参与量化（quant config targets: ["Linear"] 只覆盖权重矩阵）。
  const groups = [weightMatrixDecl(klass, { shape: [out, inDim], split })];
  if (attributes?.bias === true) groups.push(weightMatrixDecl(klass, { shape: [out], quantizable: false }));
  return { weightMatrices: groups };
}

/**
 * MoE 路由专家叶的声明：gate/up/down 三矩阵全在叶内（对标 vLLM FusedMoE 打包
 * w13/w2——模块自描述权重），ep 亲和（÷moe_ep，不均衡区间见 expertWeightRange）。
 * EH 的取值链与 extractor 的 fused_moe_mlp case 同源（latent_size →
 * routedExpertHiddenSize → hiddenSize；K3 潜空间为 latent）。
 */
export function routedExpertWeightMatrices(normalized, prefix = "") {
  const expertHidden = normalized.routedExpertHiddenSize || normalized.hiddenSize;
  const expertIntermediate = normalized.moeIntermediateSize || normalized.intermediateSize;
  const targetOf = (proj) => (prefix ? `${prefix}.experts.0.${proj}` : undefined);
  return [
    weightMatrixDecl("ep", { shape: [expertIntermediate, expertHidden], count: normalized.experts, matrices: 1, split: "output", physical_target: targetOf("gate_proj") }),
    weightMatrixDecl("ep", { shape: [expertIntermediate, expertHidden], count: normalized.experts, matrices: 1, split: "output", physical_target: targetOf("up_proj") }),
    weightMatrixDecl("ep", { shape: [expertHidden, expertIntermediate], count: normalized.experts, matrices: 1, split: "input", physical_target: targetOf("down_proj") }),
  ];
}

// W4：残差加。此前每层两处 `h = x + sublayer(x)` 完全没有算子位——文档
// B-layer-res 已自登记「2TH·b x2/层未计」。上游对应 SGLang
// `srt/layers/attn_residual.py` 与各 model 文件里的 `hidden_states + residual`
// 融合入口（vLLM 走 RMSNorm 的 residual 形参做 add+norm 融合）。
export function residualAddSpec(id, normalized, label) {
  const { shapes, dims } = shapesAndDims(normalized);
  return operatorSpec(id, `${label} residual add`, "residual_add", {
    ...shapeFlow(`${shapes.hidden}, ${shapes.hidden}`, shapes.hidden),
    residual_of: label,
    implementation: ["vLLM.RMSNorm(residual=...) 融合 add", "SGLang.attn_residual"],
  }, { input: dims.hidden, output: dims.hidden });
}

export function layerInSpec(id, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  return operatorSpec(id, "layer input", "identity", {
    ...shapeFlow(shapes.hidden, shapes.hidden),
  }, { input: dims.hidden, output: dims.hidden });
}
