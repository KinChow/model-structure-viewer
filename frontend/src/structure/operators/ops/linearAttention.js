import { shapeFlow, shapesAndDims } from "../shapes.js";
import { recipeLinearAttentionMode } from "../../archs/index.js";
import { operatorSpec, weightMatrixDecl } from "./operatorSpec.js";
import { linearStateResidentDecl } from "./resident.js";

// KDA 各模型变体的 linearAttentionMode 值即 canonicalKdaOperatorSpecs 的 modelKind
const KDA_LINEAR_MODES = new Set(["kimi_k3", "kimi", "glm5_next", "qwen4_exp", "qwen3_5", "bailing_kda"]);

export function linearAttentionOperatorSpecs(prefix, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const linearMode = recipeLinearAttentionMode(normalized);
  if (KDA_LINEAR_MODES.has(linearMode)) {
    return canonicalKdaOperatorSpecs(prefix, normalized, linearMode);
  }
  return [
    operatorSpec(`${prefix}.in_proj_qkv`, "linear attention qkv projection", "linear", shapeFlow(shapes.hidden, shapes.hidden), { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.in_proj_z`, "linear attention gate projection", "linear", shapeFlow(shapes.hidden, shapes.hidden), { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.in_proj_b`, "linear attention decay projection", "linear", shapeFlow(shapes.hidden, shapes.hidden), { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.short_conv`, "short convolution", "linear_attention", shapeFlow(shapes.hidden, shapes.hidden), { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.state_update`, "linear attention state update", "linear_attention", {
      ...shapeFlow(`${shapes.hidden}, state`, shapes.hidden),
      attention_kind: "linear",
      ...linearStateResidentDecl(normalized),
    }, { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.output_gate`, "linear attention output gate", "linear_attention_gate", shapeFlow(shapes.hidden, shapes.hidden), { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${prefix}.out_proj`, "output projection", "linear", { ...shapeFlow(shapes.hidden, shapes.hidden), communication_role: "tp_attention_output" }, { input: dims.hidden, output: dims.hidden }),
  ];
}

// KDA is one semantic structure. Framework-specific fused projections remain
// in attributes so vLLM/SGLang implementation details do not duplicate nodes.
function canonicalKdaOperatorSpecs(prefix, normalized, modelKind) {
  const { shapes, dims } = shapesAndDims(normalized);
  const keyHeads = normalized.linearKeyHeads || normalized.attentionHeads || 0;
  const valueHeads = normalized.linearValueHeads || normalized.attentionHeads || keyHeads;
  const keyDim = normalized.linearKeyDim || normalized.headDim || 0;
  const valueDim = normalized.linearValueDim || normalized.valueHeadDim || keyDim;
  const keyProjection = keyHeads * keyDim;
  const valueProjection = valueHeads * valueDim;
  const qwen = modelKind === "qwen4_exp" || modelKind === "qwen3_5";
  const qkvFlat = qwen ? 2 * keyProjection + 2 * valueProjection : 2 * keyProjection + valueProjection;
  const qkvConvFlat = 2 * keyProjection + valueProjection;
  const qkvShape = qwen
    ? `[batch, sequence, Q/K=${keyHeads}x${keyDim}, V=${valueHeads}x${valueDim}]`
    : `[batch, sequence, linear heads=${keyHeads}, head dimension=${keyDim}]`;
  const bailingFullRank = modelKind === "bailing_kda";
  const fusedFlat = bailingFullRank
    ? 5 * keyProjection + keyHeads
    : modelKind === "kimi_k3"
      ? 4 * keyProjection + keyDim + keyHeads
      : modelKind === "glm5_next"
        ? 3 * keyProjection + keyHeads + 2 * keyDim
        : qkvFlat;
  const fusedShape = bailingFullRank
    ? `[batch, sequence, fused qkvfgb=${fusedFlat}]`
    : modelKind === "kimi_k3"
      ? `[batch, sequence, fused qkvgfab=${fusedFlat}]`
      : modelKind === "glm5_next"
        ? `[batch, sequence, fused qkvbfg_a=${fusedFlat}]`
        : qwen
          ? `[batch, sequence, fused qkvz=${qkvFlat}]`
          : qkvShape;
  const convShape = qwen
    ? qkvShape
    : `[batch, sequence, qkv channels=${qkvConvFlat}]`;
  const betaShape = `[batch, sequence, value heads=${valueHeads}]`;
  const gateShape = qwen
    ? `[batch, sequence, value heads=${valueHeads}, value dimension=${valueDim}]`
    : qkvShape;
  const stateShape = `[batch, value heads=${valueHeads}, state value dimension=${valueDim}, state key dimension=${keyDim}]`;
  const qkvDims = qwen ? [-1, -1, qkvFlat] : [-1, -1, fusedFlat];
  const qkvConvDims = qwen ? [-1, -1, qkvConvFlat] : [-1, -1, 3 * keyProjection];
  // W3.5 修正：非 qwen 的 KDA，state_update 的输出宽是 value 投影宽
  // （valueHeads·valueDim），**不是**融合输入宽 fusedFlat。此前 glm5_next 的
  // output_gate_norm / out_proj 都按 fusedFlat=24896 计，out_proj 单层多算
  // 6.84e7 元素 x 34 层 = 2.33e9。kimi_k3 早有特判、glm5_next 漏了，现统一。
  // state 的输出是**逐头**的 [.., valueHeads, valueDim]（qwen 与非 qwen 同形；
  // 摊平写法只是同一张量的另一种视图，但会让下游逐头 norm/投影的形状连续性断裂）。
  const outputDims = [-1, -1, valueHeads, valueDim];
  // gated 输出归一化是**逐头**的：`FusedRMSNormGated(self.head_dim)`
  //（vLLM kimi_gdn_linear_attn.py:304、qwen_gdn_linear_attn.py:487-488），
  // 权重只有 valueDim 那么长。声明成四维，normWeightWidth 才能取到最后一维；
  // 摊平成 [-1,-1,valueProjection] 会把权重放大 valueHeads 倍
  //（K3 每层 12,288 而真值 128，2026-09-09 权重字节逐层归因抓出）。
  const gateNormDims = [-1, -1, valueHeads, valueDim];
  const betaDims = [-1, -1, valueHeads];
  const fullRank = modelKind === "kimi_k3" || bailingFullRank;
  const implementation = bailingFullRank
    ? {
      input_projection: ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj"],
      beta_projection: "b_proj",
      decay_projection: "f_proj",
      short_convolution: ["q_conv1d", "k_conv1d", "v_conv1d"],
      output_gate: "g_proj",
    }
    : fullRank
    ? {
      input_projection: "in_proj_qkvgfab",
      beta_projection: "b_proj",
      decay_projection: ["f_a_proj", "f_b_proj"],
      short_convolution: "conv1d",
      output_gate: "in_proj_qkvgfab.g",
    }
    : qwen
      ? {
        input_projection: "in_proj_qkvz",
        beta_projection: "in_proj_ba.b",
        decay_projection: "in_proj_ba.a",
        short_convolution: "conv1d",
        output_gate: "in_proj_qkvz.z",
      }
      : {
      input_projection: "in_proj_qkvbfg_a",
      beta_projection: "in_proj_qkvbfg_a.beta",
      decay_projection: ["in_proj_qkvbfg_a.f_a", "f_b_proj"],
      short_convolution: ["q_conv1d", "k_conv1d", "v_conv1d"],
      output_gate: ["in_proj_qkvbfg_a.g_a", "g_b_proj"],
    };
  const projectionLayout = bailingFullRank
    ? ["q", "k", "v", "f", "g", "beta"]
    : fullRank ? ["q", "k", "v", "g", "f_a", "beta"] : qwen ? ["q", "k", "v", "z"] : ["q", "k", "v", "beta", "f_a", "g_a"];
  const specs = [
    operatorSpec(`${prefix}.qkv_projection`, "QKV projection", "linear", {
      ...shapeFlow(shapes.hidden, fusedShape),
      semantic_role: "q_k_v_projection",
      implementation,
      projection_size: qwen ? { qk: keyProjection, v: valueProjection, z: valueProjection } : keyProjection,
      fused_projection_width: fusedFlat,
      fused_projection_layout: projectionLayout,
    }, { input: dims.hidden, output: qkvDims }),
    ...(qwen ? [operatorSpec(`${prefix}.qkvz_split`, "qkvz split", "qwen_qkvz_split", {
      ...shapeFlow(`[batch, sequence, fused qkvz=${qkvFlat}]`, `${qkvShape}, ${qkvShape}, ${qkvShape}, ${gateShape}`),
      split_sizes: [keyProjection, keyProjection, valueProjection, valueProjection],
      implementation: ["vLLM.QwenGatedDeltaNetAttention.fix_query_key_value_ordering", "SGLang.Qwen3_5GatedDeltaNet.fix_query_key_value_ordering"],
    }, { input: qkvDims, output: qkvConvDims })] : []),
    // beta（delta rule 的步长）**只有 qwen GDN 才是独立 GEMM**（in_proj_ba.b）。
    // GLM5-Next 与 K3 的 b 已经在融合投影里：
    //   glm5next/nvidia/kda.py:179-196 in_proj_qkvbfg_a = [q,k,v,b,f_a,g_a]
    //   kimi_k3/amd/kda.py:110-127     in_proj_qkvgfab  = [q,k,v,g,f_a,b]
    // 再发一片独立 beta 叶就是双计（GLM 每层 262,144、K3 每层 688,128 —— 2026-09-09
    // 权重字节逐层归因抓出）。
    ...(qwen ? [operatorSpec(`${prefix}.beta_projection`, "beta projection", "linear", {
      ...shapeFlow(shapes.hidden, betaShape),
      semantic_role: "delta_beta",
      implementation: implementation.beta_projection,
      activation: "sigmoid_in_kda_kernel",
    }, { input: dims.hidden, output: betaDims })] : []),
    // M8-V2（源码 modeling_kimi_linear.py）：kimi_k3 的 decay 走低秩
    // f_a（在融合 qkvgfab 内）+ f_b（独立 head_dim→projection_size）——
    // 独立全宽 decay 叶会与融合内 f_a 重复计数（88M vs 真值 2.5M/层）。
    // W3.5 修正：**glm5_next 同为低秩**（modeling_glm5_next.py 取证：融合
    // qkvbfg_a 已含 b/f_a/g_a，独立叶只有 f_b、g_b，各 head_dim→qkv_dim）。
    // 此前只给 kimi_k3 特判，glm5_next 仍发全宽 hidden×qkv_dim decay 叶，
    // 单层多算 3.2e7 元素 x 34 层 = 1.09e9 —— 权重字节恒等式 decode 1.0958
    // 的主要来源之一。判据改为「非 qwen 的 KDA」。
    ...(qwen ? [operatorSpec(`${prefix}.decay_projection`, "forget/decay gate projection", "linear", {
      ...shapeFlow(shapes.hidden, gateShape),
      semantic_role: "forget_gate_logits",
      implementation: implementation.decay_projection,
      gate_lower_bound: normalized.linearLowerBound,
      projection_size: valueHeads,
    }, { input: dims.hidden, output: qwen ? betaDims : [-1, -1, keyHeads, keyDim] })] : []),
    ...(!qwen && !bailingFullRank ? [operatorSpec(`${prefix}.f_b_proj`, "decay low-rank projection", "linear", {
      ...shapeFlow(`[batch, sequence, head dimension=${keyDim}]`, qkvShape),
      semantic_role: "forget_gate_low_rank_restore",
      implementation: "f_b_proj",
    }, { input: [-1, -1, keyDim], output: [-1, -1, keyProjection] })] : []),
    // 输出门：K3 是**全秩**（g 直接占融合投影的第 4 个 projection_size 分片，
    // kimi_k3/amd/kda.py:110 `qkvg_output_sizes = [projection_size] * 4`），
    // GLM5-Next 是**低秩**（融合内只有 g_a=head_dim，另有独立 g_b_proj
    // head_dim→projection_size，glm5next/nvidia/kda.py:248-254）。
    // 此前 g_b 整片缺失，GLM 每层少 head_dim×projection_size。
    ...(!qwen && !fullRank ? [operatorSpec(`${prefix}.g_b_proj`, "output gate low-rank projection", "linear", {
      ...shapeFlow(`[batch, sequence, head dimension=${keyDim}]`, qkvShape),
      semantic_role: "output_gate_low_rank_restore",
      implementation: "g_b_proj",
    }, { input: [-1, -1, keyDim], output: [-1, -1, keyProjection] })] : []),
    operatorSpec(`${prefix}.short_conv`, "qkv causal short convolution", "causal_conv1d", {
      ...shapeFlow(convShape, convShape),
      semantic_role: "q_k_v_short_convolution",
      implementation: implementation.short_convolution,
      branches: ["q", "k", "v"],
      kernel_size: normalized.linearConvKernelSize,
      activation: "silu",
      // Qwen3_5GatedDeltaNet.forward：z 旁路进入输出 norm，不属于 conv1d 的通道。
      channel_layout: qwen ? { q: keyProjection, k: keyProjection, v: valueProjection } : undefined,
      // P4-2：depthwise 卷积核（causal-conv1d 自定义 kernel，无 quant_method → 不量化； [channels, kernel]，channels = 2·keyProj + valueProj
      //（extractor causal_conv1d case 的 width 同式）；沿通道（头维）tp 切）
      weightMatrices: [weightMatrixDecl("tp", { shape: [2 * keyProjection + valueProjection, normalized.linearConvKernelSize || 0], split: "output", quantizable: false })],
    }, { input: qkvConvDims, output: qkvConvDims }),
    operatorSpec(`${prefix}.state_update`, "KDA recurrent state", "gated_delta_attention", {
      ...shapeFlow(`${convShape}, ${betaShape}, ${stateShape}`, qwen ? gateShape : qkvShape),
      semantic_role: "gated_delta_recurrent_state",
      model_kind: modelKind,
      // P4-2：递推核标量参数（extractor stateUpdateCounts 的 gdnScalars 项，
      // fp32 走 paramDtypes 的 gdn_decay）。两族形状不同（kimi_gdn_linear_attn.py
      // :237-241,265-268 沿头维 sharded_weight_loader → tp）：
      //   qwen GDN：dt_bias 与 A_log 都是 valueHeads → 一组 [heads] matrices=2
      //   KDA（glm5_next/kimi_k3）：dt_bias = projection_size（heads·valueDim）、
      //     A_log = heads
      weightMatrices: (modelKind === "glm5_next" || modelKind === "kimi_k3" || bailingFullRank)
        ? [
          weightMatrixDecl("tp", { shape: [valueHeads * valueDim], param_dtype: "gdn_decay", quantizable: false, split: "output" }),
          weightMatrixDecl("tp", { shape: [valueHeads], param_dtype: "gdn_decay", quantizable: false, split: "output" }),
        ]
        : [weightMatrixDecl("tp", { shape: [valueHeads], matrices: 2, param_dtype: "gdn_decay", quantizable: false, split: "output" })],
      attention_kind: "linear",
      mode: "chunk_prefill_or_fused_recurrent",
      qk_l2norm: true,
      beta_activation: "sigmoid",
      safe_gate: !qwen,
      decay_activation: qwen ? "softplus" : "bounded_sigmoid",
      gate_lower_bound: normalized.linearLowerBound,
      decay_parameters: ["A_log", "dt_bias"],
      state_shape: stateShape,
      ...linearStateResidentDecl(normalized),
    }, { input: qkvConvDims, output: outputDims }),
    // M8-V2：kimi_k3 的 gated norm / o_proj 输入 = state 输出宽（projection），
    // 非融合聚合宽（源码：o_norm(128 逐头门控) → o_proj 12288→hidden）
    operatorSpec(`${prefix}.output_gate_norm`, "gated RMSNorm", "gated_rmsnorm", {
      ...shapeFlow(qkvShape, gateShape),
      semantic_role: "gated_output_normalization",
      implementation: implementation.output_gate,
      gate_shape: gateShape,
      activation: normalized.outputGateType || "sigmoid",
    }, { input: gateNormDims, output: gateNormDims }),
    operatorSpec(`${prefix}.out_proj`, "output projection", "linear", {
      ...shapeFlow(gateShape, shapes.hidden),
      semantic_role: "attention_output_projection",
      communication_role: "tp_attention_output",
    }, { input: outputDims, output: dims.hidden }),
  ];
  return specs;
}
