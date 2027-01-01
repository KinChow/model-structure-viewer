import { shapeFlow, shapesAndDims } from "../shapes.js";
import { recipeFlag, recipeValue } from "../../archs/index.js";
import { operatorSpec, dimWidth, weightMatrixDecl, routedExpertWeightMatrices } from "./operatorSpec.js";

export function mlpActivationId(normalized) {
  return normalized.hiddenAct === "situ" ? "situ_glu" : "swiglu";
}

function situAttributes(normalized, { fused = false } = {}) {
  if (normalized.hiddenAct !== "situ") return {};
  return {
    activation: "situ",
    situ_beta: normalized.situBeta || 1,
    situ_linear_beta: normalized.situLinearBeta,
    activation_compute_dtype: "float32",
    ...(fused ? {
      formula: "g=x W_gate^T; u=x W_up^T; y=(beta*tanh(g/beta)*sigmoid(g)*u_cap) W_down^T; u_cap=linear_beta*tanh(u/linear_beta) if set, otherwise u",
      explanation: "融合路由专家 MLP：三段投影与 SiTU-GLU 激活统一计费；latent 压缩、归一化和升维在外部独立节点。beta 与可选 linear_beta 不是可训练参数。",
    } : { checkpoint_module: false }),
  };
}

export function mlpOperatorSpecs(prefix, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const activationId = mlpActivationId(normalized);
  // N2-4 层 1：dense MLP 三投影的权重声明（tp 亲和）。shared expert 复用本函数。
  return [
    operatorSpec(`${prefix}.gate_proj`, "gate projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.intermediate),
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.intermediate), dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: dims.intermediate }),
    operatorSpec(`${prefix}.up_proj`, "up projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.intermediate),
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.intermediate), dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: dims.intermediate }),
    operatorSpec(`${prefix}.${activationId}`, activationId === "situ_glu" ? "SiTU-GLU activation" : "SwiGLU activation", activationId, {
      ...shapeFlow(`${shapes.intermediate}, ${shapes.intermediate}`, shapes.intermediate),
      gate_shape: shapes.intermediate,
      up_shape: shapes.intermediate,
      activation: recipeValue(normalized, "swigluVariant"),
      swiglu_alpha: normalized.swigluAlpha,
      swiglu_beta: normalized.swigluBeta,
      swiglu_limit: normalized.swigluLimit,
      ...situAttributes(normalized),
    }, { input: dims.intermediate, output: dims.intermediate }),
    operatorSpec(`${prefix}.down_proj`, "down projection", "linear", {
      ...shapeFlow(shapes.intermediate, shapes.hidden),
      communication_role: "tp_mlp_output",
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.hidden), dimWidth(dims.intermediate)], split: "input" })],
    }, { input: dims.intermediate, output: dims.hidden }),
  ];
}

// MoE 分组受限 top-k（vLLM/SGLang grouped_topk）：n_group>1 时组内选 topk_group 组再选专家。
// n_group 缺省或=1 → 普通 top-k（不加标注，结构哈希不变）。
function groupedTopkAttrs(normalized) {
  const nGroup = normalized.numExpertGroup;
  if (!(nGroup > 1)) return {};
  return {
    topk_method: "group_limited_topk",
    num_expert_group: nGroup,
    topk_group: normalized.topkGroup,
    implementation: ["vLLM.grouped_topk", "SGLang.biased_grouped_topk"],
  };
}

// 路由（gate）叶权重：router linear 的 gate 权重 [experts, hidden]（replicated，与
// linearWeightMatrices 对 router 的自动声明逐位一致——dims.routerLogits=[..,experts]、
// dims.hidden=[..,hidden]）＋ noaux_tc 负载均衡的 e_score_correction_bias（[experts] fp32，
// SGLang models/deepseek_v2.py:492；checkpoint gate.bias → gate.e_score_correction_bias，
// 用于 (biased_)grouped_topk 分数修正）＋ 视觉路由 bias bias_vl（checkpoint
// layers.N.ffn.gate.bias_vl，仅路由修正 bias × 视觉塔 × 存在 compress_ratios 时出现；SGLang 源码无此符号 = 文本推理路径不消费）。
// 非 noaux 模型返回 undefined → 交回 linearWeightMatrices 自动声明（行为不变）。
// noaux 模型显式声明时必须重放 gate 权重，否则会顶掉自动声明、漏计 gate 矩阵。
// bias 均为非量化 replicated 一维参数，进参数量与 checkpoint 张量对账，不进量化字节 / KV。
function routerWeightMatrices(normalized) {
  if (!normalized.routerCorrectionBias && !normalized.moeSplitFeatureRouting) return undefined;
  const experts = normalized.experts || 0;
  const hidden = normalized.hiddenSize || 0;
  const routerRows = normalized.moeSplitFeatureRouting ? 2 * experts : experts;
  const groups = [
    weightMatrixDecl("replicated", { shape: [routerRows, hidden] }),
  ];
  if (normalized.routerCorrectionBias) {
    groups.push(weightMatrixDecl("replicated", { shape: [experts], quantizable: false, param_dtype: "router_correction_bias" }));
  }
  if (normalized.routerBiasVl) {
    groups.push(weightMatrixDecl("replicated", { shape: [experts], quantizable: false, param_dtype: "router_bias_vl" }));
  }
  return groups;
}

export function moeOperatorSpecs(prefix, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const isSigmoidRouter = String(normalized.scoringFunc || "").toLowerCase() === "sigmoid"
    || recipeFlag(normalized, "sigmoidRouter");
  return [
    operatorSpec(`${prefix}.router`, "router logits", "linear", {
      ...shapeFlow(shapes.hidden, shapes.routerLogits),
      scoring_func: isSigmoidRouter ? "sigmoid" : undefined,
      routing_bias: isSigmoidRouter ? true : undefined,
      implementation: isSigmoidRouter ? ["vLLM.GateLinear fp32 router", "SGLang.GateLinear fp32 router"] : undefined,
      weightMatrices: routerWeightMatrices(normalized),
    }, { input: dims.hidden, output: dims.routerLogits }),
    operatorSpec(`${prefix}.topk`, "top-k expert routing", "topk", {
      ...shapeFlow(shapes.routerLogits, `${shapes.topExperts}, ${shapes.topExperts}`),
      expert_ids_shape: shapes.topExperts,
      expert_weights_shape: shapes.topExperts,
      scoring_func: isSigmoidRouter ? "sigmoid" : undefined,
      ...groupedTopkAttrs(normalized),
    }, { input: dims.routerLogits, output: dims.topExperts }),
    operatorSpec(`${prefix}.dispatch`, "expert dispatch", "moe_dispatch", {
      ...shapeFlow(`${shapes.hidden}, ${shapes.topExperts}`, shapes.expertInput),
      token_shape: shapes.hidden,
      expert_ids_shape: shapes.topExperts,
      communication_role: "ep_dispatch",
    }, { input: dims.hidden, output: dims.expertInput }),
    operatorSpec(`${prefix}.expert_mlp`, "expert MLP", "fused_moe_mlp", {
      ...shapeFlow(shapes.expertInput, shapes.expertInput),
      intermediate_shape: shapes.moeIntermediate,
      activation: recipeValue(normalized, "swigluVariant") ? `${recipeValue(normalized, "swigluVariant")}_uninterleave` : undefined,
      swiglu_alpha: normalized.swigluAlpha,
      swiglu_beta: normalized.swigluBeta,
      swiglu_limit: normalized.swigluLimit,
      ...situAttributes(normalized, { fused: true }),
      // N2-4 W-A：专家 gate/up/down 三矩阵在叶内声明（ep 组）。此前该叶与纯激活
      // 共用 swiglu id、权重对量化/投影/容量不可见——正是 N2-4 的枚举缺口。
      weightMatrices: routedExpertWeightMatrices(normalized, prefix),
    }, { input: dims.expertInput, output: dims.expertInput }),
    operatorSpec(`${prefix}.combine`, "expert combine", "moe_combine", {
      ...shapeFlow(`${shapes.expertInput}, ${shapes.topExperts}`, shapes.hidden),
      expert_output_shape: shapes.expertInput,
      expert_weights_shape: shapes.topExperts,
      communication_role: "ep_combine",
    }, { input: dims.expertInput, output: dims.hidden }),
  ];
}

// DeepSeek V4 的 hash 层和普通 MoE 共用同一 routed/shared expert 语义；差异只在路由节点。
export function deepseekV4MoeOperatorSpecs(prefix, normalized, isHashMoe = false) {
  const { shapes, dims } = shapesAndDims(normalized);
  const specs = isHashMoe
    ? [operatorSpec(`${prefix}.hash_router`, "input-id hash expert routing", "dsv4_hash_route", {
      ...shapeFlow("[batch, sequence] input_ids", shapes.topExperts),
      num_hash_layers: normalized.numHashLayers,
      hash_table_shape: `[vocab size=${normalized.vocabSize}, experts per token=${normalized.expertsPerToken}]`,
      // tid2eid 是 buffer 不是参数（Megatron-Bridge）。每层一张 vocab×k 表。
      buffer_elements: (normalized.vocabSize || 0) * (normalized.expertsPerToken || 0),
      implementation: ["vLLM.gate.tid2eid + fused_topk_bias", "SGLang DeepSeek V4 hash routing"],
    }, { input: [-1, -1], output: dims.topExperts })]
    : [
      operatorSpec(`${prefix}.router`, "router logits", "linear", {
        ...shapeFlow(shapes.hidden, shapes.routerLogits),
        scoring_func: "sqrtsoftplus",
        routed_scaling_factor: normalized.routedScalingFactor,
        implementation: ["vLLM.GateLinear + fused_topk_bias", "SGLang fused_moe"],
        weightMatrices: routerWeightMatrices(normalized),
      }, { input: dims.hidden, output: dims.routerLogits }),
      operatorSpec(`${prefix}.topk`, "top-k expert routing", "topk", {
        ...shapeFlow(shapes.routerLogits, `${shapes.topExperts}, ${shapes.topExperts}`),
        expert_ids_shape: shapes.topExperts,
        expert_weights_shape: shapes.topExperts,
        scoring_func: "sqrtsoftplus",
        renormalize: normalized.normTopkProb,
        ...groupedTopkAttrs(normalized),
      }, { input: dims.routerLogits, output: dims.topExperts }),
    ];
  specs.push(
    operatorSpec(`${prefix}.dispatch`, "expert dispatch", "moe_dispatch", {
      ...shapeFlow(`${shapes.hidden}, ${shapes.topExperts}`, shapes.expertInput),
      token_shape: shapes.hidden,
      expert_ids_shape: shapes.topExperts,
      implementation: ["vLLM.FusedMoE", "SGLang fused_moe"],
      communication_role: "ep_dispatch",
    }, { input: dims.hidden, output: dims.expertInput }),
    operatorSpec(`${prefix}.expert_mlp`, "expert SwiGLU", "fused_moe_mlp", {
      ...shapeFlow(shapes.expertInput, shapes.expertInput),
      intermediate_shape: shapes.moeIntermediate,
      swiglu_limit: normalized.swigluLimit,
      implementation: ["vLLM.DeepseekV4MegaMoEExperts", "SGLang fused_moe"],
      weightMatrices: routedExpertWeightMatrices(normalized, prefix),
    }, { input: dims.expertInput, output: dims.expertInput }),
    operatorSpec(`${prefix}.combine`, "expert combine", "moe_combine", {
      ...shapeFlow(`${shapes.expertInput}, ${shapes.topExperts}`, shapes.hidden),
      expert_output_shape: shapes.expertInput,
      expert_weights_shape: shapes.topExperts,
      routed_scaling_factor: normalized.routedScalingFactor,
      communication_role: "ep_combine",
    }, { input: dims.expertInput, output: dims.hidden }),
  );
  return specs;
}

export function kimiK3MoeOperatorSpecs(prefix, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const latent = normalized.routedExpertHiddenSize;
  const latentShape = `[tokens_per_expert, routed expert hidden size=${latent}]`;
  const latentDims = [-1, latent];
  return [
    operatorSpec(`${prefix}.router`, "router logits", "linear", { ...shapeFlow(shapes.hidden, shapes.routerLogits), weightMatrices: routerWeightMatrices(normalized) }, { input: dims.hidden, output: dims.routerLogits }),
    operatorSpec(`${prefix}.topk`, "top-k expert routing", "topk", {
      ...shapeFlow(shapes.routerLogits, `${shapes.topExperts}, ${shapes.topExperts}`),
      expert_ids_shape: shapes.topExperts,
      expert_weights_shape: shapes.topExperts,
      ...groupedTopkAttrs(normalized),
    }, { input: dims.routerLogits, output: dims.topExperts }),
    operatorSpec(`${prefix}.routed_expert_down_proj`, "routed expert latent down projection", "linear", {
      ...shapeFlow(shapes.hidden, latentShape),
      latent_size: latent,
      semantic_role: "latent_moe_compress",
    }, { input: dims.hidden, output: [-1, latent] }),
    operatorSpec(`${prefix}.dispatch`, "expert dispatch", "moe_dispatch", {
      ...shapeFlow(`${latentShape}, ${shapes.topExperts}`, latentShape),
      token_shape: latentShape,
      expert_ids_shape: shapes.topExperts,
      communication_role: "ep_dispatch",
    }, { input: latentDims, output: latentDims }),
    operatorSpec(`${prefix}.expert_mlp`, "latent expert MLP", "fused_moe_mlp", {
      ...shapeFlow(latentShape, latentShape),
      ...situAttributes(normalized, { fused: true }),
      intermediate_shape: shapes.moeIntermediate,
      latent_size: latent,
      weightMatrices: routedExpertWeightMatrices(normalized, prefix),
    }, { input: latentDims, output: latentDims }),
    operatorSpec(`${prefix}.combine`, "expert combine", "moe_combine", {
      ...shapeFlow(`${latentShape}, ${shapes.topExperts}`, latentShape),
      expert_output_shape: latentShape,
      expert_weights_shape: shapes.topExperts,
      communication_role: "ep_combine",
    }, { input: latentDims, output: latentDims }),
    ...(normalized.latentMoeUseNorm !== false ? [operatorSpec(`${prefix}.routed_expert_norm`, "routed expert latent RMSNorm", "rmsnorm", {
      ...shapeFlow(latentShape, latentShape),
      semantic_role: "latent_moe_reduce_norm",
    }, { input: latentDims, output: latentDims })] : []),
    operatorSpec(`${prefix}.routed_expert_up_proj`, "routed expert latent up projection", "linear", {
      ...shapeFlow(latentShape, shapes.hidden),
      latent_size: latent,
      semantic_role: "latent_moe_expand",
    }, { input: latentDims, output: dims.hidden }),
    operatorSpec(`${prefix}.shared_expert_add`, "shared expert branch add", "moe_add", {
      ...shapeFlow(`${shapes.hidden}, ${shapes.hidden}`, shapes.hidden),
      shared_experts: normalized.sharedExperts,
    }, { input: dims.hidden, output: dims.hidden }),
  ];
}
