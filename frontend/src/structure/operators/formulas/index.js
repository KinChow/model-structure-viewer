// counts：动作向量注册（docs/details/cost_counts.md F1-F9；principles §3.1/§3.7）。
// 纯 shape 参数，禁止 node/显示名（§3.2）；单位与假设见 cost_counts.md。
//
// 来源标注三级体系（principles §3.5 / MAINTENANCE 3c，M11-P2-4 全量补齐）：
// - 一等：aten/算子库锚点（注明 FLOPs↔MACs 2× 换算）；
// - 二等：modeling 源码对照，引用 models/<org>/<id>/ 入库证据（或其缺失声明）；
// - 三等：分解声明（复合条目，写明由哪几个 F 函数组合）。
// 每条注明单位换算与 A1-A7 全局假设引用（docs/details/cost_counts.md）。
import {
  linearCounts, softmaxCounts, rmsnormCounts, gateCounts, swigluCounts, situGluCounts, attentionResidualCounts,
  attentionResidualSnapshotCounts,
  ropeCounts, causalConvCounts, causalShortConvCounts, linearAttentionStateCounts, topkCounts, moeDispatchCounts,
  moeCombineCounts, addCounts, hashRouteCounts, rearrangeCounts, sinkhornCounts,
  fusedMoeMlpCounts, embedGatherCounts, multimodalFusionCounts, matmulPartCounts, sdpaAttentionCounts,
  sparseLeafAttentionCounts, minimaxSparseAttentionCounts, dsv4SwaAttentionCounts,
  dsv4CompressedAttentionCounts, gatedDeltaStateCounts, engramGateCounts,
  loopRegionGateCounts, lseMergeCounts,
  dsv4WindowReduceCounts, dsv4PositionBiasCounts, dsv4CompressionRopeCounts,
} from "./counts.js";
import { sparseIndexerCounts } from "./modules.js";
import { gatedResidualCounts } from "./gatedResidual.js";
import { qsaIndexerCounts, qsaSparseAttentionCounts } from "./qsa.js";
import { FROM_NODE } from "./fromNode.js";

const sumCounts = (...parts) => parts.reduce((total, part) => ({
  matrix: total.matrix + part.matrix,
  vector: total.vector + part.vector,
  sfu: total.sfu + part.sfu,
  bytes: {
    weights: total.bytes.weights + part.bytes.weights,
    actIn: total.bytes.actIn + part.bytes.actIn,
    actOut: total.bytes.actOut + part.bytes.actOut,
  },
}));

export const FORMULAS = {
  multimodal_fusion: {
    title: "Text / Vision Fusion",
    // ref: 二等 official forward: Qwen3.5/GLM5Next/MiniMaxM3 masked_scatter;
    // Kimi _merge_input_ids_with_image_features; DeepSeek merge_image_embeddings.
    // docs/details/evidence/structure/multimodal_entry_repair.md
    formula: "H = merge(E(input_ids), visual_features, placeholder_positions)",
    explanation: "视觉特征在占位位置替换、扩展或写入文本嵌入，不进入 embedding lookup。语言工作负载已包含融合后的序列；无新增GEMM或参数。prefill 搬运按 visionTokens、文本序列和投影输出宽度估算；实现中的额外物化或 allocator overhead 不计入。",
    inputs: ["text embeddings", "visual features", "placeholder positions"],
    outputs: ["language hidden sequence"],
    counts: multimodalFusionCounts,
  },
  linear: {
    title: "Linear",
    // ref: 一等 aten::mm；torch mm_flop = m·n·2k FLOPs → matrix 存 MACs（2× 已换算）；
    //      bias 逐 flop 计 vector（A5）。A7：融合实现按语义分解计数。
    formula: "Y = XW^T + b",
    explanation: "线性投影，用于生成 q/k/v、MLP 中间状态或输出投影。",
    inputs: ["X", "W", "b"],
    outputs: ["Y"],
    counts: (ctx) => (ctx?.embedGather ? embedGatherCounts(ctx) : linearCounts(ctx)),
  },
  matmul: {
    title: "MatMul",
    // ref: 一等 aten::bmm ×2（scores + context，各含 2× → MACs 已换算）；
    //      A2 softmax 融合单遍（bytes 含 scores/probs 读写各一次）。
    formula: "Y = A B",
    explanation: "矩阵乘法，用于 attention score 或加权 value 聚合。",
    inputs: ["A", "B"],
    outputs: ["Y"],
    counts: matmulPartCounts,
  },
  softmax: {
    title: "Softmax",
    // ref: 一等 aten::_softmax；torch flop_counter 明确不数 softmax——本仓有意超越
    //      计 vector/sfu/bytes（principles §3.1）；A2 融合单遍，logits 读 1 遍。
    formula: "softmax(x_i) = exp(x_i) / sum_j exp(x_j)",
    explanation: "将 attention score 转成概率分布。",
    inputs: ["scores"],
    outputs: ["probabilities"],
    counts: softmaxCounts,
  },
  sdpa_attention: {
    title: "SDPA Attention Kernel",
    // ref: 一等 aten::scaled_dot_product_attention；vLLM Attention / SGLang
    //      FlashAttentionBackend / TRT-LLM GPTAttention。FlashAttention 是实现。
    //      matrix = QKᵀ + PV（F2 attentionCounts）；vector 含 scale + softmax；
    //      scores 不落 HBM（A2 融合单遍）。不含 q/k/v/o 投影、不含 RoPE。
    formula: "O = softmax(Q K^T / sqrt(d)) V",
    explanation: "缩放点积注意力核：QKᵀ、softmax、PV。GQA/MHA/MQA 与 MLA 打分段共用此核，shape 由 heads/T/S/headDim/valueDim/kvHeads 区分。",
    inputs: ["Q", "K", "V"],
    outputs: ["O"],
    counts: sdpaAttentionCounts,
  },
  split: {
    title: "Fused Projection Split",
    // ref: 一等 aten::split（视图语义，flop_counter 无成本条目）；A1 拆分零计算零流量。
    formula: "[y_1, ..., y_n] = split(z; split_sizes)",
    explanation: "按当前模型声明的 split_sizes 将 fused projection 拆成语义分支；不同模型的分支数量和宽度由节点属性给出。",
    inputs: ["z", "split sizes"],
    outputs: ["semantic branches"],
    counts: rearrangeCounts,
  },
  causal_conv1d: {
    title: "Causal Short Convolution",
    // ref: 一等 aten::conv1d（C_out·C_in·k·T FLOPs 含 2× → MACs 已换算）；
    //      SiLU 2 SFU/元素（A5：sigmoid = exp + rcp）。
    formula: "x'_t = SiLU(Conv1D(x_{t-w+1:t}; w))",
    explanation: "对模型声明的 q/k/v 分支执行 causal short convolution，并维护卷积历史状态。",
    inputs: ["x history", "conv weight", "conv state"],
    outputs: ["x'", "conv state"],
    counts: (ctx) => causalShortConvCounts(ctx),
  },
  rope: {
    title: "RoPE",
    // ref: 三等分解声明（每维对 4 乘 2 加 = 3 flop/元素，无单一 aten 对应）；
    //      A3 sin/cos 查表，sfu ≈ 0。
    formula: "q', k' = rotate(q, k, position)",
    explanation: "对 q/k 注入旋转位置编码。",
    inputs: ["q", "k", "position"],
    outputs: ["q'", "k'"],
    counts: ropeCounts,
  },
  vision_position: {
    title: "Vision Position Embedding",
    // ref: 三等分解声明（逐元素加法，vector = T·H_v）；bytes 读 2 写 1 的一阶访存约定。
    formula: "x' = x + position(image_or_video)",
    explanation: "将空间或时空位置编码加入视觉 patch token；具体实现由视觉塔配置决定。",
    inputs: ["patch tokens", "position"],
    outputs: ["position-aware tokens"],
    counts: (ctx) => {
      const base = addCounts(ctx);
      return {
        ...base,
        bytes: { ...base.bytes, weights: (ctx.weightElements || 0) * ctx.bytesPerElement },
      };
    },
  },
  vision_merge: {
    title: "Vision Patch Merge",
    // ref: 三等分解声明（rearrange copy=true）；A1 豁免不适用——patch merge 的
    //      permute 是真拷贝，bytes 按读写各一遍计。
    formula: "y_{i,j} = concat(x_{mi+a,mj+b})_{a,b=0}^{r-1}",
    explanation: "将相邻空间 patch token 按 merge size 重排并拼接，为视觉投影层提供合并后的 token。",
    inputs: ["patch tokens", "merge size"],
    outputs: ["merged visual tokens"],
    counts: (ctx) => rearrangeCounts({ copy: true, ...ctx }),
  },
  vision_downsample: {
    title: "Vision Spatial Downsample",
    // ref: GLM-5.3-Flash vision forward；2x2 空间 patch 先重排到 4H，
    // 再由带 bias 的 Conv2d(stride=merge_size) 产生合并视觉 token。
    formula: "Y = Conv2d(X, W, stride=merge_size)",
    explanation: "按视觉 merge size 做空间下采样；输入的每个 2x2 patch 组在卷积投影中合并为一个视觉 token。",
    inputs: ["patch tokens", "conv weight", "bias"],
    outputs: ["merged visual tokens"],
    counts: (ctx) => linearCounts(ctx),
  },
  vision_activation: {
    title: "Vision Activation",
    // ref: 一等 aten::gelu / aten::silu 家族（φ 由视觉配置 hidden_act 决定；
    //      gelu 含 exp → SFU）；F5 同构，A5 SFU 口径。
    formula: "y = phi(x)",
    explanation: "视觉前馈层的逐元素激活；具体函数由视觉配置中的 hidden_act 决定。",
    inputs: ["x"],
    outputs: ["y"],
    counts: swigluCounts,
  },
  rmsnorm: {
    title: "RMSNorm",
    // ref: 三等分解声明 mul / reduce / rsqrt / mul（无单一 aten 对应）；
    //      A5：rsqrt = 1、div = 1 SFU，vector 逐 flop。
    formula: "y = x / sqrt(mean(x^2) + eps) * weight",
    explanation: "按均方根归一化，不减去均值。",
    inputs: ["x", "weight", "eps"],
    outputs: ["y"],
    counts: rmsnormCounts,
  },
  gemma_rmsnorm: {
    title: "Gemma RMSNorm",
    // ref: 三等分解声明（F3 + (1+w) 逐元素加法；Qwen3.5 Gemma 风格 checkpoint 语义）；A5。
    formula: "y = x / sqrt(mean(x^2) + eps) * (1 + weight)",
    explanation: "Qwen3.5 使用 Gemma 风格 RMSNorm；checkpoint 权重在归一化缩放时先加 1。",
    inputs: ["x", "weight", "eps"],
    outputs: ["y"],
    counts: (ctx) => rmsnormCounts({ ...ctx, weightOne: true }),
  },
  swiglu: {
    title: "SwiGLU",
    // ref: 一等 aten::silu + aten::mul（silu = x·sigmoid(x)：2 SFU + 1 mul，A5）；
    //      A7：fused gate+up 按语义分解计数，融合收益记 implementation。
    formula: "y = SiLU(xW_gate) * (xW_up)",
    explanation: "门控前馈激活，常用于 LLM 的 MLP。",
    inputs: ["x", "W_gate", "W_up"],
    outputs: ["y"],
    counts: swigluCounts,
  },
  situ_glu: {
    title: "SiTU-GLU",
    // ref: Kimi-K3 report §2.3.2 Eq(12); SituAndMul.forward in the pinned release.
    formula: "y = beta*tanh(g/beta)*sigmoid(g)*u_cap; u_cap = linear_beta*tanh(u/linear_beta) if set, otherwise u",
    explanation: "SiTU-GLU 对 gate 与可选 up 分支进行平滑截幅。beta/linear_beta 是激活超参数，不是可训练权重；投影在独立节点计费。参考前向使用 FP32 内部计算后转回输入 dtype。",
    inputs: ["gate projection g", "up projection u", "beta", "optional linear_beta"],
    outputs: ["y"],
    counts: situGluCounts,
  },
  topk: {
    title: "TopK Routing",
    // ref: 一等 aten::topk（flop_counter 不数比较选择——vector 按 T·E 诚实计）；
    //      norm_topk_prob 除法 SFU（A5）。
    formula: "experts = topk(router_logits, k)",
    explanation: "为 token 选择得分最高的专家。",
    inputs: ["router_logits", "k"],
    outputs: ["expert_ids", "expert_weights"],
    counts: topkCounts,
  },
  moe_dispatch: {
    title: "MoE Dispatch",
    // ref: 一等 aten::index_select（gather 纯搬运，零计算）。
    formula: "x_e = dispatch(x, expert_ids)",
    explanation: "按路由结果把 token 分发给专家。",
    inputs: ["x", "expert_ids"],
    outputs: ["expert_inputs"],
    counts: moeDispatchCounts,
  },
  moe_combine: {
    title: "MoE Combine",
    // ref: 三等分解声明（scatter + 加权合并 y = Σ w_e·y_e，vector = 2·TkH 诚实数学；
    //      2026-09-07 规格修正）。
    formula: "y = sum_e weight_e * expert_e(x_e)",
    explanation: "按路由权重合并专家输出。",
    inputs: ["expert_outputs", "expert_weights"],
    outputs: ["y"],
    counts: moeCombineCounts,
  },
  fused_moe_mlp: {
    title: "Fused MoE Expert MLP",
    // ref: 一等 aten::mm ×3（gate/up/down GEMM）+ F5（silu + mul）；A7 融合按
    //      语义分解计数。对标 vLLM FusedMoE（model_executor/layers/fused_moe/
    //      打包 w13/w2，模块自描述权重）与 SGLang fused_moe 专家内核。
    //      N2-4 W-A：此前该语义与纯激活共用 swiglu id（身份过载；QSA/DSA/MSA
    //      同例不共用条目——算子身份按算法出处区分）。
    formula: "y = (SiLU(x W_gate^T) ⊙ (x W_up^T)) W_down^T",
    explanation: "MoE 路由专家的融合前馈：gate/up/down 三段 GEMM 与 SwiGLU 激活在一个叶内计数；被触达专家数 = min(k·T, E)，相位差异由 tokens 自然涌现。",
    inputs: ["x", "W_gate", "W_up", "W_down"],
    outputs: ["y"],
    counts: fusedMoeMlpCounts,
  },
  residual_add: {
    title: "Residual Add",
    // ref: 一等 aten 锚点（aten.add，逐元素）+ 二等实现对照：vLLM 用
    //      RMSNorm(x, residual) 把 add 融进 norm 的 prologue、SGLang 另有
    //      srt/layers/attn_residual.py。W4 补齐：此前每层两处 h = x + sublayer(x)
    //      完全没有算子位（docs/details/operators_reference.md B-layer-res
    //      已自登记「2TH·b x2/层未计」）。
    formula: "h = x + sublayer(x)",
    explanation: "残差加：每个 decoder 层在 attention 与 FFN 子块之后各一次逐元素加。",
    inputs: ["x", "sublayer(x)"],
    outputs: ["h"],
    counts: addCounts,
  },
  identity: {
    title: "Identity",
    // ref: 一等 aten::alias / 视图语义（flop_counter 无成本条目）；A1 零计算零流量。
    //      Decoder Layer 残差 skip 的主干入口（layer_in），不是计算算子。
    formula: "y = x",
    explanation: "残差主干入口：把层输入接到 skip 与 PreNorm，本身不做计算。",
    inputs: ["x"],
    outputs: ["y"],
    counts: rearrangeCounts,
  },
  index_reuse: {
    title: "Shared Top-k Index Reference",
    // ref: transformers.models.glm_moe_dsa.modeling_glm_moe_dsa.GlmMoeDsaAttention.forward
    //      shared branch consumes prev_topk_indices; no projection or copy kernel is launched.
    // GLM-5.2/5.3 shared layers receive the previous full layer's top-k indices;
    // this is a control/reference edge, not a hidden-state transform or GEMM.
    formula: "I_t = I_source",
    explanation: "跨层复用 full indexer 产生的 top-k 下标；不新增投影权重，也不产生计算动作。",
    inputs: ["I_source"],
    outputs: ["I_t"],
    counts: rearrangeCounts,
  },
  moe_add: {
    title: "MoE Branch Add",
    // ref: 一等 aten::add（routed/shared 分支合并，vector = TH）。
    formula: "y = y_routed + y_shared",
    explanation: "将 routed expert 输出与可选的 shared expert 分支合并。",
    inputs: ["y_routed", "y_shared"],
    outputs: ["y"],
    counts: addCounts,
  },
  linear_attention: {
    title: "Gated Linear Attention",
    // ref: 二等 modeling 对照（Gated DeltaNet arXiv 2412.06464 递推语义，generic
    //      plain 变体；目录 0 模型发射此叶——通用槽位保留）；A6 per-token 递推下界。
    formula: "S_t = decay_t * S_{t-1} + k_t^T v_t; y_t = q_t S_t",
    explanation: "按 token 递推更新线性 attention 状态，避免构造完整的 query-key score 矩阵。",
    inputs: ["q", "k", "v", "decay", "state"],
    outputs: ["state", "y"],
    counts: (ctx) => {
      if (ctx?.variant === "conv") return causalShortConvCounts(ctx);
      if (ctx?.variant === "state") return gatedDeltaStateCounts(ctx);
      if (ctx?.variant === "zero") return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
      return linearAttentionStateCounts(ctx);
    },
  },
  linear_attention_gate: {
    title: "Linear Attention Output Gate",
    // ref: 二等 modeling 对照（KDA 输出门 z·y 路：models/moonshotai/Kimi-K3/
    //      modeling_kimi_linear.py FusedRMSNormGated；目录 0 模型发射此叶）；
    //      A5 sigmoid = 2 SFU。
    formula: "y_t = gate(z_t) * y_t",
    explanation: "使用门控向量调制线性 attention 输出。",
    inputs: ["z", "y"],
    outputs: ["y"],
    counts: gateCounts,
  },
  gated_delta_attention: {
    title: "Gated Delta Attention",
    // ref: 二等 modeling 对照 models/moonshotai/Kimi-K3/modeling_kimi_linear.py
    //      KimiDeltaAttention（:477：beta sigmoid、safe decay exp(g)、S_{t-1}k matvec）；
    //      Qwen3.5/GLM-5 系同族（delta=true）；A6。2026-09-07 数学修正：delta matvec
    //      属矩阵 MACs（matrix = 3T·dk·dv）。
    formula: "beta_t=sigmoid(beta_raw_t); v'_t=beta_t(v_t-S_{t-1}k_t); S_t=exp(g_t)S_{t-1}+v'_tk_t^T; o_t=S_tq_t",
    explanation: "KDA 的统一 q/k L2 normalization、beta sigmoid、safe decay 和 gated-delta recurrent state 更新；模型差异记录在投影属性中。",
    inputs: ["q", "k", "v", "beta_raw", "A_log", "dt_bias", "state"],
    outputs: ["state", "o"],
    counts: gatedDeltaStateCounts,
  },
  gated_rmsnorm: {
    title: "Gated RMSNorm",
    // ref: 二等 modeling 对照 models/moonshotai/Kimi-K3/modeling_kimi_linear.py
    //      FusedRMSNormGated（:539，逐头门控）；三等分解 = F3(gated)：多一路
    //      sigmoid 门乘（A5）。
    formula: "y = RMSNorm(o, weight) * phi(g_2)",
    explanation: "KDA recurrent attention 输出使用输入相关 gate 执行 gated RMSNorm；phi 由模型配置决定（例如 sigmoid 或 SiLU）。",
    inputs: ["o", "g_2", "weight"],
    outputs: ["y"],
    counts: (ctx) => rmsnormCounts({ ...ctx, gated: true }),
  },
  mhc_pre: {
    title: "mHC Pre",
    // ref: 三等分解声明 = F4(post mix) + F1(小矩阵) + softmax(comb mix) + add；
    //      vLLM MHCPreOp（layers/hybrid.js implementation 指针）；A7 融合按语义分解。
    formula: "p=sigmoid(M_a s_a+b_a)+eps; C=Sinkhorn(softmax(M_c s_c+b_c)+eps); x=sum_i p_i H_i",
    explanation: "vLLM MHCPreOp：从多 residual streams 计算 post mix、comb mix，并合成为 attention 输入。",
    inputs: ["residual streams", "hc function", "hc scale", "hc base"],
    outputs: ["post mix", "comb mix", "layer input"],
    // mHC 的 pre-GEMM 在 Hopper/Blackwell + DeepGEMM 上跑 **TF32** tensor
    // core（bf16 激活 upcast，2026-09-09 kernel 取证 tilelang_kernels.py:686-711）。
    // computeDtype 声明进动作向量，roofline 把这份 matrix 按 tf32 费率计。
    counts: (ctx) => ({ ...sumCounts(gateCounts(ctx.mix), linearCounts(ctx.matrix), linearCounts(ctx.base), linearCounts(ctx.scale), rmsnormCounts(ctx.norm), sinkhornCounts(ctx.sinkhorn), addCounts(ctx.merge)), computeDtype: "tf32" }),
  },
  mhc_fused_post_pre: {
    title: "mHC Fused Post + Pre",
    // ref: 三等分解声明 = mhc_post + mhc_pre 层间融合（vLLM MHCFusedPostPreOp）；
    //      A7：融合收益记 attributes.implementation，不折算流量。
    formula: "(H',post',C',x') = MHCPre(MHCPost(x,H,post,C); F,scale,base)",
    explanation: "vLLM 在相邻 decoder layer 间融合上一层 post 与当前层 pre，并可同时执行 RMSNorm。",
    inputs: ["block output", "residual streams", "post mix", "comb mix", "hc function"],
    outputs: ["residual streams", "post mix", "comb mix", "layer input"],
    // 同 mhc_pre：fused 的 pre 半在 TF32 tensor core 上运行（Hopper/Blackwell + DeepGEMM）
    counts: (ctx) => ({ ...sumCounts(gateCounts(ctx.post), addCounts(ctx.inject), gateCounts(ctx.pre), linearCounts(ctx.matrix), linearCounts(ctx.base), linearCounts(ctx.scale), rmsnormCounts(ctx.norm), sinkhornCounts(ctx.sinkhorn)), computeDtype: "tf32" }),
  },
  mhc_post: {
    title: "mHC Post",
    // ref: 三等分解声明 = F1(combine 小矩阵) + add(inject)；vLLM MHCPostOp
    //      （H'_j = post_j·x + Σ C_ij H_i）。
    formula: "H'_j = post_j * x + sum_i C_{ij} H_i",
    explanation: "vLLM MHCPostOp：把 attention 或 MLP 输出注入 residual streams。",
    inputs: ["block output", "residual streams", "post mix", "comb mix"],
    outputs: ["residual streams"],
    counts: (ctx) => sumCounts(linearCounts(ctx.combine), addCounts(ctx.inject)),
  },
  mhc_contract: {
    title: "mHC Contract",
    // ref: 三等分解声明（n 流平均收缩，addCounts）；GLM-5.3-Flash 末层 HCContract 语义。
    formula: "h = (1 / n) * sum_i H_i",
    explanation: "GLM-5.3-Flash 最后一层将 n 个 residual streams 平均收缩回普通 hidden state。",
    inputs: ["residual streams"],
    outputs: ["hidden state"],
    counts: (ctx) => addCounts(ctx.contract),
  },
  mla_query_compress: {
    title: "MLA Query Compression",
    // ref: 三等分解声明 = F1(q_a 投影)；对照 models/deepseek-ai/DeepSeek-V3.1/
    //      modeling_deepseek.py q_a_proj（:661）。
    //      **norm 与 q_b 都不在本叶内**：q_a_layernorm 是独立的 `q_a_norm` 叶、
    //      q_b_proj 是独立的 linear 叶；算进来就是双计。
    //      —— q_b 双计 2026-09-07 审计已修（Kimi/GLM 各 +19M/+25M 参数每层）；
    //      norm 双计 2026-09-09 由权重字节逐层归因抓出（Kimi-K2 每层 +1,536，
    //      61 层 = 93,696；DeepSeek 系同源）。
    formula: "c^q_t = W_{qa} x_t; q_t = W_{qb} RMSNorm(c^q_t)",
    explanation: "将 query 压缩到低秩 latent 后恢复多头 query。本叶只计 q_a 投影本身。",
    inputs: ["x", "W_qa"],
    outputs: ["c_q"],
    counts: (ctx) => linearCounts(ctx.qa),
  },
  mla_kv_compress: {
    title: "MLA KV Compression",
    // ref: 三等分解声明 = F1(kv_a 投影) + F9(split view)；对照 models/deepseek-ai/
    //      DeepSeek-V3.1/modeling_deepseek.py kv_a_proj_with_mqa（:669）；
    //      latent cache 写由本叶 actOut 计。
    formula: "[c^{KV}_t, k^R_t] = W_{kv} x_t",
    explanation: "将 KV 压缩为共享 latent 与旋转位置分量，供 MLA attention 使用。",
    inputs: ["x", "W_kv"],
    outputs: ["c_KV", "k_R"],
    counts: (ctx) => sumCounts(linearCounts(ctx.proj), rearrangeCounts()),
  },
  dsv4_window_reduce: {
    title: "DeepSeek V4 Compression Window Reduction",
    // ref: 二等 modeling 对照 models/deepseek-ai/DeepSeek-V4-Flash/
    //      modeling_deepseek_v4.py DeepseekV4CSA/HCACompressor.forward；
    //      softmax(gate + position_bias) 后按完整窗口加权归约。
    formula: "c_i = sum_j softmax(g_j + B_j) * v_j",
    explanation: "V4 fused C4/C128 compression gate and weighted window reduction; no checkpoint weight is owned here.",
    inputs: ["packed KV", "packed gate", "position bias"],
    outputs: ["compressed state"],
    counts: dsv4WindowReduceCounts,
  },
  dsv4_position_bias: {
    title: "DeepSeek V4 Compressor Position Bias",
    // ref: 二等 modeling 对照 models/deepseek-ai/DeepSeek-V4-Flash/
    //      modeling_deepseek_v4.py position_bias 参数与 compressor gate logits。
    formula: "gate_logits = gate_proj(x) + B_window",
    explanation: "C4/C128 learned position bias capacity belongs to this checkpoint node; runtime reads the bias only for a closed window.",
    inputs: ["position bias"],
    outputs: ["bias contribution"],
    counts: dsv4PositionBiasCounts,
  },
  dsv4_compression_rope: {
    title: "DeepSeek V4 Compression RoPE",
    // ref: 二等 modeling 对照 models/deepseek-ai/DeepSeek-V4-Flash/
    //      modeling_deepseek_v4.py DeepseekV4RotaryEmbedding(layer_type="compress")
    //      与 apply_rotary_pos_emb；C4 indexer 同时旋转压缩 key 和 query。
    formula: "x' = \\operatorname{RoPE}_{compress}(x)",
    explanation: "Applies the V4 compression RoPE to emitted compressed keys; the C4 indexer also rotates the current query.",
    inputs: ["compressed state", "position"],
    outputs: ["rotated compressed state"],
    counts: dsv4CompressionRopeCounts,
  },
  mla_kv_split: {
    title: "MLA KV Latent Split",
    // ref: 一等 aten::split（视图语义）；A1：latent/rope 拆分零流量。
    formula: "[c^{KV}, k^R] = split(z; kv\_lora\_rank, rope\_dim)",
    explanation: "DeepSeek MLA 将 KV 投影结果拆成可缓存的 latent 和独立 rotary 分量；两者后续路径不同。",
    inputs: ["z", "split sizes"],
    outputs: ["c_KV", "k_R"],
    counts: rearrangeCounts,
  },
  mla_output_gate: {
    title: "MLA Output Gate",
    // ref: 二等 modeling 对照 models/moonshotai/Kimi-K3/modeling_kimi_linear.py
    //      （:398 mla_use_output_gate、:470 门乘；目录仅 Kimi-K3 发射此叶）；
    //      A5 sigmoid = 2 SFU。
    formula: "O' = sigmoid(G) * O; G = W_g x (separate projection)",
    explanation: "使用独立投影产生的门控向量调制 MLA 输出；本节点只计算 sigmoid 与逐元素乘法，不重复计投影权重。",
    inputs: ["G", "O"],
    outputs: ["O'"],
    counts: gateCounts,
  },
  attn_res_snapshot: {
    title: "Attention Residual Snapshot Write",
    // ref: Kimi-K3 _forward_attn_residual torch.cat vs report §2.2 block storage.
    // The logical bank shape and reference-path torch.cat traffic are known;
    // optimized allocator reuse remains implementation-specific.
    formula: "bank_out = append(bank_in, prefix_in)",
    explanation: "按 Kimi-K3 参考实现将 prefix 追加到 dense token-major 深度 bank；搬运按旧 bank + 新 prefix 读取、扩容 bank 写出计算。不是自回归 KV，也不含权重；优化实现的 allocator 复用和瞬时峰值不计入。",
    inputs: ["bank_in", "prefix_in"],
    outputs: ["bank_out"],
    counts: attentionResidualSnapshotCounts,
  },
  attention_residual: {
    title: "Attention Residual",
    // ref: Kimi-K3 report §2.2 Eq(8-10), pinned _apply_attn_res forward.
    // The composite owns execution; real norm/proj children own residency.
    formula: "V = concat(history, prefix); K = V / sqrt(mean(V^2)+eps); scores = sum(K*(w_norm*w_proj)); y = softmax(scores, depth) @ V",
    explanation: "在深度历史快照和当前 prefix 上归一化打分，softmax 沿候选状态维，再加权汇总原始值。没有额外 output RMSNorm；真实 norm/proj 子模块只拥有权重，执行由此复合父节点计费。",
    inputs: ["historical snapshots", "current prefix", "score norm weight", "score projection weight"],
    outputs: ["weighted hidden state"],
    counts: attentionResidualCounts,
  },
  hyper_connection: {
    title: "Hyper Connection",
    // ref: 二等 modeling 对照 —— vLLM `qwen4_exp/common/hyperconnection.py`
    //      `GatedResidual`（:140）。逐项出处：
    //        hc_norm = GroupedGemmaRMSNorm(hc_count·hidden)          :166-172
    //        input_mix_weight_down = Linear(hyper_hidden → lowrank)  :176-181
    //        input_mix_weight_up   = Linear(lowrank → hyper_hidden)  :182-187
    //        block_inject_weight   = Linear(hyper_hidden → hc_count) :189-193
    //        mix() = norm → down → SiLU(/hc) → up → sigmoid → 门控均值 :205-221
    //        combine() = 2·sigmoid(inject/hc) 注回每条流               :224-240
    //      原实现用 `mixers: [H, H]` 占位（数值上碰巧接近 2·lowrank·hyper_hidden），
    //      权重字节恒等式因此每层差 97,376（Flash-Next 48 层 = 4.67M）。
    formula: "x_n=GroupedRMSNorm(H_{hc}); l=SiLU(W_{down} x_n / hc); g=σ(W_{up} l); block\\_input=mean(g ⊙ x_n); H'=H + 2σ(W_{inj} x_n / hc) ⊙ block\\_output",
    explanation: "Qwen4Exp 的 delayed HyperConnection：hc_count 条残差流先做逐流 GroupedGemmaRMSNorm，再经低秩 down/up 得到门控权重混成单流 block 输入；block 输出按 per-stream injection 权重注回每条流。",
    inputs: ["hidden_streams", "block_output", "W_down", "W_up", "W_inject"],
    outputs: ["hidden_streams", "block_input"],
    counts: gatedResidualCounts,
  },
  ple: {
    title: "Per-Layer Embedding",
    // ref: 二等 modeling 对照 models/Qwen/Qwen3.8-Flash-Next/modeling_qwen4_exp.py
    //      Qwen4ExpTextPLELayer（:1181-1253）。ngram 表是 sibling
    //      `ple.ple_embedding.ngram_embedding` = nn.Embedding（:1111），
    //      type=embedding 子叶走 embedGatherCounts，不进本叶。本叶 =
    //      F1(W_kv) + F3(norm) + F7a(short conv) + add。
    formula: "[k]=W_k e; [v]=W_v e; y=ShortConv(GatedNorm(k,v,RMSNorm×3(H_c)))",
    explanation: "Qwen4Exp 指定层的 PLE 注入：ngram embedding（独立 Embedding 叶）经 key/value projection、三路 grouped RMSNorm（norm_key/norm_query/norm_conv）、gated output 和 depthwise dilated short-conv 后加到多流 hidden state。",
    inputs: ["hidden_state", "e", "W_key", "W_value"],
    outputs: ["hidden_state"],
    counts: (ctx) => sumCounts(
      linearCounts(ctx.key), linearCounts(ctx.value),
      rmsnormCounts(ctx.norm), rmsnormCounts(ctx.norm), rmsnormCounts(ctx.norm),
      causalConvCounts(ctx.conv), addCounts(ctx.add),
    ),
  },
  shared_expert_gate: {
    title: "Shared Expert Gate",
    // ref: 二等 modeling 对照（Qwen3.5/3.6/4Exp MoE shared expert sigmoid gate；
    //      shared_expert_intermediate_size 存在即发射；vLLM qwen3_moe.py /
    //      modeling_qwen4_exp.py）；A5 sigmoid = 2 SFU。
    formula: "y = y_routed + sigmoid(W_g x) * y_shared",
    explanation: "用输入相关 gate 调制 shared expert 输出后与 routed MoE 合并。",
    inputs: ["x", "y_routed", "y_shared", "W_g"],
    outputs: ["y"],
    counts: gateCounts,
  },
  qsa_indexer: {
    title: "QSA Indexer (Qwen Sparse Attention)",
    // ref: 二等 modeling 对照 models/Qwen/Qwen3.8-Flash-Next/modeling_qwen4_exp.py
    //      Qwen4ExpTextQSAIndexer（:683-687 单个 index_qk_proj 出 (H_i+1)·d_i；
    //      :741 key 按 indexer_compress_ratio mean 池化；:753 relu(scores).sum(-1)
    //      /sqrt(d)；:682/:755-761 block_topk = budget/ratio 后展开 + tail）；
    //      上游 vLLM 类名 QSAIndexer（models/qwen4_exp/nvidia/indexer_qsa.py:90）。
    //      W2：**仅 qwen4_exp 使用**；DSA/DSV4 已拆出独立条目。
    formula: "s_t = Σ_h ReLU(q_{t,h}·mean_block(k)) / sqrt(d_i); I = expand(topk_blocks(s_t, floor(budget/block))) ∪ tail",
    explanation: "QSA：query 投影后零中心 RMSNorm；key 投影后先按完整块均值池化，再零中心 RMSNorm 与块首位置 RoPE。ReLU 分数跨 index 头汇总，Top-k 选块后展开并补入可见尾 token。父节点计费，展开步骤不重复计费。",
    inputs: ["x", "index_k_cache", "W_{index_qk}", "block_size", "budget"],
    outputs: ["selected_token_indices"],
    counts: qsaIndexerCounts,
  },
  dsa_indexer: {
    title: "DSA Indexer (DeepSeek Sparse Attention)",
    // ref: 二等 modeling 对照 models/zai-org/GLM-5.3-Flash/modeling_glm5_next.py
    //      的 indexer（:764-767 wq_b/wk/k_norm/weights_proj，wk 输出仅
    //      index_head_dim 即 **index k 单头**；:826-833 scores=matmul(q,k).float()
    //      + F.relu + weights_proj 逐头加权求和；无 value、无 softmax）；
    //      上游 vLLM 类名 SparseAttnIndexer
    //      （model_executor/layers/sparse_attn_indexer.py:729）。
    //      适用 deepseek_v32 / glm_moe_dsa（index_kpool 缺省或 =1）。
    formula: "s_t = Σ_h w_{t,h}·ReLU(q_{t,h}·k_s)/sqrt(d_i); I = topk(s_t, index_topk)",
    explanation: "DeepSeek Sparse Attention 的 lightning indexer：q 取自 q_latent，k 为单头独立小 cache，逐头 ReLU 打分后用 weights_proj 的逐头权重求和，top-k 选 token。",
    inputs: ["q_latent", "index_k_cache", "W_{q_b}", "W_k", "W_{weights}", "index_topk"],
    outputs: ["topk_indices"],
    counts: sparseIndexerCounts,
  },
  dsa_kpool_indexer: {
    title: "DSA Indexer (k-pool variant)",
    // ref: 二等 modeling 对照 modeling_glm5_next.py：:770-774 index_kpool /
    //      index_kpool_compress_ape / index_kpool_compress_gate；:826 get_pooled_states
    //      先把 key 池化成 pool 再打分（"Key difference: Score across pools, not
    //      on a per token basis"）；:850 select_k = index_topk // index_kpool；
    //      :870 index_kpool_always_select_tail 追加尾部可见 token。
    //      上游 vLLM 类名 SparseAttnIndexerKpool
    //      （model_executor/layers/sparse_attn_indexer_kpool.py:880）。
    formula: "s_t = Σ_h w_{t,h}·ReLU(q_{t,h}·pool(k))/sqrt(d_i); I = topk(s_t, index_topk/kpool)·kpool + tail",
    explanation: "GLM-5.3-Flash 的 DSA 变体：key 先按 index_kpool 压缩成 pool 再打分，top-k 在 pool 粒度上做，选中后展开回 token 并追加尾部。",
    inputs: ["q_latent", "index_k_cache", "W_{weights}", "index_kpool", "index_topk"],
    outputs: ["topk_indices"],
    counts: sparseIndexerCounts,
  },
  dsv4_indexer: {
    title: "DeepSeek V4 C4 Sparse Indexer",
    // ref: 二等 modeling 对照（DeepSeek V4 C4 压缩层 indexer；上游 vLLM 类名
    //      DeepseekV4Indexer，models/deepseek_v4/attention.py:866，配套
    //      DeepseekV4IndexerCache:821）。与 DSA 同骨架（ReLU + 逐头加权 + top-k、
    //      无 value 无 softmax），差异在打分对象是压缩后的 latent 历史。
    formula: "s_t = Σ_h w_{t,h}·ReLU(q_{t,h}·k^{c}_s)/sqrt(d_i); I = topk(s_t, index_topk)",
    explanation: "DeepSeek V4 compress_ratio=4 的 C4 层 indexer：在压缩 KV latent 上打分选块，供 C4 sparse MLA 使用。",
    inputs: ["q_latent", "compressed_index_k", "W_{weights}", "index_topk"],
    outputs: ["topk_indices"],
    counts: sparseIndexerCounts,
  },
  qsa_sparse_attention: {
    title: "QSA Sparse Attention (Qwen)",
    // ref: 二等 modeling 对照 modeling_qwen4_exp.py（indexer 产出的 token 掩码
    //      喂给逐头 GQA 主注意力）；上游 vLLM 类名 Qwen4ExpQSAAttention
    //      （models/qwen4_exp/nvidia/qsa.py:164，继承 Qwen3NextAttention）。
    //      逐头 GQA 读宽：K/V 按实际 kv 头数；paged cache 写回在模板内无叶承担
    //      → 计 kvWrite。S = indexer_budget。
    formula: "O = softmax(Q K_I^T / sqrt(d)) V_I",
    explanation: "Qwen QSA 的主注意力：只在 indexer 选出的 token 位置上做逐头 GQA。",
    inputs: ["Q", "K_selected", "V_selected", "selected_token_indices"],
    outputs: ["O"],
    counts: qsaSparseAttentionCounts,
  },
  dsa_sparse_mla: {
    title: "DSA Sparse MLA Attention",
    // ref: 二等 modeling 对照（DSA 主注意力 = MLA 在选中位置上的吸收式核；
    //      上游 vLLM 形态类 SparseMLAAttention，
    //      model_executor/layers/attention/sparse_mla_attention.py:496
    //      SparseMLACommonImpl）。latent 共享（kvHeads=1，K 读宽 kv_lora+rope、
    //      V 读宽 kv_lora）；latent cache 写回由 kv_a_proj 计费，本叶不加 kvWrite
    //      防双计。S = index_topk。
    formula: "O = softmax(Q W_{kv_b} C_I^T / sqrt(d)) C_I W_{v_b}",
    explanation: "DeepSeek V3.2 / GLM-5 系的 DSA 主注意力：在 indexer 选中的位置上执行吸收式 MLA，KV 只读 latent。",
    inputs: ["q", "kv_latent_cache", "topk_indices"],
    outputs: ["O"],
    counts: sparseLeafAttentionCounts,
  },
  dsv4_sparse_mla: {
    title: "DeepSeek V4 C4 Sparse MLA Attention",
    // ref: 二等 modeling 对照（V4 C4 层 = 压缩历史 + 原始滑窗混合读，
    //      fc99269；上游 vLLM DeepseekV4FlashMLAAttention）。config 无
    //      kv_lora_rank → 退 F2 MQA 行（num_key_value_heads=1）；压缩态写回由
    //      compressor（mla_kv_compress）计费，滑窗单列，本叶不加 kvWrite。
    formula: "O = softmax(Q [K^{c}_I ; K_{t-w:t}]^T / sqrt(d)) [V^{c}_I ; V_{t-w:t}]",
    explanation: "DeepSeek V4 compress_ratio=4 层的主注意力：读 indexer 选中的压缩 KV 与滑窗内的原始 KV。",
    inputs: ["Q", "compressed_KV_selected", "sliding_window_KV", "topk_indices"],
    outputs: ["O"],
    counts: sparseLeafAttentionCounts,
  },
  qwen_qkvz_split: {
    title: "Qwen GDN QKVZ Split",
    // ref: 二等 modeling 对照（Qwen3.5 GDN fused qkvz：vLLM.Qwen3NextAttention.qkv_proj
    //      / SGLang.Qwen3_5Attention.qkv_proj，ops/index.js:275）；A1 view 零流量。
    formula: "[q,k,v,z] = split(W_{qkvz}x; q,k,v,z)",
    explanation: "Qwen3.5/Qwen4Exp 将 q、k、v 和 gated RMSNorm 输入 z 打包投影；只有 q/k/v 进入 short convolution，z 旁路到输出归一化。",
    inputs: ["x", "W_{qkvz}"],
    outputs: ["q", "k", "v", "z"],
    counts: rearrangeCounts,
  },
  attention_qkv_split: {
    title: "Attention QKV Split",
    // ref: 二等 modeling 对照 models/MiniMaxAI/MiniMax-M3/modeling_minimax_m3_vl.py
    //      （fused QKV 拆 q/k/v 语义分支）；A1 view 零流量。
    formula: "[q,k,v] = split(W_{qkv}x; q,k,v)",
    explanation: "MiniMax-M2/3 的 fused QKV 投影在进入归一化与 RoPE 前拆成 q、k、v 语义分支。",
    inputs: ["x", "W_{qkv}"],
    outputs: ["q", "k", "v"],
    counts: rearrangeCounts,
  },
  attention_output_gate: {
    title: "Attention Output Gate",
    // ref: 二等 modeling 对照（Qwen3.5 full attention 输出门：vLLM/SGLang
    //      fused_sigmoid_mul，ops/index.js:290；目录 29 模型发射此叶）；
    //      A5 sigmoid = 2 SFU。
    formula: "O' = sigmoid(G) * O",
    explanation: "Qwen3.5 full attention 在 attention 聚合后，用 qkv projection 中的 gate 经 sigmoid 调制输出。",
    inputs: ["O", "G"],
    outputs: ["O'"],
    counts: gateCounts,
  },
  minimax_sparse_indexer: {
    title: "MSA Block Indexer (MiniMax Sparse Attention)",
    // ref: 二等 modeling 对照 models/MiniMaxAI/MiniMax-M3/modeling_minimax_m3_vl.py
    //      MiniMaxM3VLIndexer（:548 k_proj 输出仅 index_head_dim → **index k 单头**；
    //      :574 scores=matmul(idx_q.float(), idx_k.float().T) 逐 token 打分；
    //      :580-582 view+amax 把逐 token 分数 **max 池化**成 block_size=128 的块，
    //      再 topk 选块；:519-521 docstring 明示 "purely a selection branch: it has
    //      no value projection"）；上游 vLLM 类名 MiniMaxM3Indexer
    //      （models/minimax_m3/common/indexer.py:546）。
    //      W2 改判：与 DSA/QSA 共用一份参数化实现（poolStage="score"），但
    //      operator_id 独立——原理不同不共用条目。
    formula: "I_i(r) = TopK_b(max_{j∈block_b,j≤i}(Q^idx_{i,r}·K^idx_j/√d), k); local block boosted within k",
    explanation: "MiniMax M3 MSA：每个 KV/GQA 组用自己的 index query 与共享单头 index key 对可见 token 打分；每组独立按块 max 池化并选 16 个块，local 块在 Top-k 之前提权，因此占用既有名额，不额外增加预算。组内多个 query heads 复用索引；没有 ReLU、跨组求和或 index value 路径。",
    inputs: ["index_Q", "index_K", "block_size", "topk_blocks"],
    outputs: ["selected block ids"],
    counts: sparseIndexerCounts,
  },
  minimax_sparse_attention: {
    title: "MiniMax M3 Block-Sparse GQA",
    // ref: 二等 modeling 对照 models/MiniMaxAI/MiniMax-M3/modeling_minimax_m3_vl.py
    //      MiniMaxM3VLAttention（:408）+ eager_attention_forward（:340）：主 GQA 只读
    //      选中 KV blocks；paged cache 写回计 kvWrite（模板内无叶承担，与
    //      /tmp/m11-formulas/qsa.md §4.3 同规则）；A2 的 4·scores 记本节点。
    formula: "O_h(i) = softmax(Q_h(i) K_{r,I_i(r)}^T/√d) V_{r,I_i(r)}, h∈GQA_r",
    explanation: "主 GQA 每个 query head 使用所属 KV/GQA 组的独立块索引，组内共享选块。Top-k 已包含 local 块；关闭 index value 时索引分支不产生主输出。",
    inputs: ["Q", "K_selected blocks", "V_selected blocks", "block ids"],
    outputs: ["O"],
    counts: minimaxSparseAttentionCounts,
  },
  dsv4_hash_route: {
    title: "DeepSeek V4 Hash MoE Routing",
    // ref: 二等 modeling 对照（DeepSeek V4 hash MoE：input_ids 查表固定专家集合，
    //      vLLM tid2eid；actIn/actOut 已核实生效、weights 表条目接线待办——
    //      /tmp/m11-formulas/dsv4.md §(d)）。
    formula: "expert_ids = hash_table[input_ids]",
    explanation: "DeepSeek V4 前 num_hash_layers 层按 input_ids 查表得到固定的专家集合，不执行普通 router logits + top-k。",
    inputs: ["input_ids", "hash_table"],
    outputs: ["expert_ids", "expert_weights"],
    counts: hashRouteCounts,
  },
  dsv4_swa_attention: {
    title: "DeepSeek V4 Sliding-Window MQA",
    // ref: 二等 modeling 对照（DeepSeek V4 sliding-window MQA：vLLM.DeepseekV4SWACache
    //      / MQALayer，ops/index.js:419-427；swa 缓存每 token 一份 headDim 宽 KV
    //      latent，K/V 共享——权重 index 无 V 扩展投影实证）；
    //      /tmp/m11-formulas/dsv4.md §(b)5。
    formula: "O = softmax(Q K_{t-w:t}^T / sqrt(d)) V_{t-w:t}",
    explanation: "compress_ratio=0 层不建立压缩 KV 状态，只在 sliding_window 范围内使用单 KV 头执行 MQA。",
    inputs: ["Q", "K_window", "V_window"],
    outputs: ["O"],
    counts: dsv4SwaAttentionCounts,
  },
  dsv4_compressed_attention: {
    title: "DeepSeek V4 Compressed MLA",
    // ref: 二等 modeling 对照（DeepSeek V4 compressed MLA：compress_ratio=128，
    //      每压缩位 K/V 态各 headDim（2·headDim）——compressor 输出宽实证；
    //      压缩态写归 compressor 叶计费，本叶无 kvWrite 防双计）；
    //      /tmp/m11-formulas/dsv4.md §(b)6。
    formula: "O = softmax(Q C_{KV}^T / sqrt(d)) C_{KV}",
    explanation: "compress_ratio=128 层把历史 KV 压缩到更短的 cache 序列后执行 MLA；compressor 与 attention 是同一语义链上的两个步骤。",
    inputs: ["Q", "compressed_KV"],
    outputs: ["O"],
    counts: dsv4CompressedAttentionCounts,
  },
  engram_gate: {
    title: "Engram Match-Gated Write",
    // ref: 二等 modeling 对照 models/deepseek-ai/DeepSeek-V4.1-Flash/model.py
    //      Engram.forward（:350-366）：wkv 出 hc_mult 个 key + 1 个共享 value；逐
    //      (token, hc copy) 在 dim 上做归一化点积 rstd=rsqrt(mean h²)·rsqrt(mean key²)，
    //      dot=(h·weight·key).sum(-1)·rstd·dim^-0.5，门=sigmoid(copysign(√|dot|,dot))，
    //      写回 h + gate·value。无 GEMM（matrix=0）；A5：rsqrt/sqrt/sigmoid 记 SFU。
    formula: "g = σ(sign(d)·√|d|), d = (Σ_c h_c·w_c·k_c)·rstd·dim^{-1/2}; h' = h + g·v",
    explanation: "DeepSeek V4.1 Engram 的匹配门控写回：n-gram 查表经 wkv 得每条残差流一个 key 与一个共享 value，按残差流与 key 的归一化点积算门（signed-sqrt 后 sigmoid），门控地把 value 加回该 token 的每条残差流。",
    inputs: ["hidden streams", "key", "value"],
    outputs: ["hidden streams"],
    counts: engramGateCounts,
  },
  loop_region_gate: {
    title: "Loop Region Gate",
    // ref: 三等分解声明 = F1([1,H] 投影 + bias) + sigmoid(2 SFU, A5) + 逐元素线性插值
    //      x + g·(z - x)；对照 GLM-5.4 loop_region_gate_1_{0,1} 权重形状 [1, hidden] + [1]。
    formula: "x_{k+1} = x_k + sigmoid(W x_k + b) * (z_k - x_k)",
    explanation: "Loop Transformer 跨轮状态过渡门控：标量线性投影与 sigmoid 后对前后状态做残差插值，输出保持全 hidden 宽度。",
    inputs: ["x_k", "z_k", "W", "b"],
    outputs: ["x_{k+1}"],
    counts: loopRegionGateCounts,
  },
  lse_merge: {
    title: "Two-Bank LSE Merge",
    // ref: 三等分解声明（在线 log-sum-exp 双池合并：max + 2·exp + rcp + 加权求和，A5）；
    //      对照 GLM-5.4 循环第 2 轮 global sparse + local SWA 双池注意力合并。
    formula: "O = merge_lse(O_1, lse_1, O_2, lse_2)",
    explanation: "使用各池的 log-sum-exp 统计量在线合并双分支注意力输出；按每头 3 次 SFU（两次 exp + 一次倒数）与逐元素加权合并计数。",
    inputs: ["O_1", "lse_1", "O_2", "lse_2"],
    outputs: ["O"],
    counts: lseMergeCounts,
  },
};

export function formulaForOperator(operatorId) {
  return FORMULAS[operatorId] || null;
}

// SGLang kernels/ops 功能域（RFC #29630）。group 是元数据，不改 operator_id。
// 只抄有对位的组；ple 暂不归组（SGLang qwen4_ple.py 也未进 _GROUPS）。
export const FORMULA_GROUPS = {
  gemm: ["linear", "matmul", "vision_downsample", "mla_query_compress", "mla_kv_compress"],
  attention: [
    "softmax", "sdpa_attention", "rope", "linear_attention_gate",
    "qsa_indexer", "dsa_indexer", "dsa_kpool_indexer", "dsv4_indexer",
    "qsa_sparse_attention", "dsa_sparse_mla", "dsv4_sparse_mla",
    "minimax_sparse_indexer", "minimax_sparse_attention",
    "dsv4_swa_attention", "dsv4_compressed_attention",
    "attention_output_gate", "mla_output_gate", "lse_merge",
    "dsv4_window_reduce", "dsv4_position_bias", "dsv4_compression_rope",
  ],
  moe: ["topk", "moe_dispatch", "moe_combine", "fused_moe_mlp", "moe_add", "shared_expert_gate", "dsv4_hash_route"],
  layernorm: ["rmsnorm", "gemma_rmsnorm", "gated_rmsnorm"],
  activation: ["swiglu", "situ_glu", "vision_activation"],
  embeddings: ["vision_position"],
  elementwise: [
    "residual_add", "identity", "index_reuse",
    "mhc_pre", "mhc_fused_post_pre", "mhc_post", "mhc_contract",
    "hyper_connection", "attention_residual", "engram_gate", "loop_region_gate",
  ],
  memory: ["split", "mla_kv_split", "qwen_qkvz_split", "attention_qkv_split", "vision_merge", "multimodal_fusion", "attn_res_snapshot"],
  mamba: ["linear_attention", "gated_delta_attention", "causal_conv1d"],
};

export const UNGROUPED_FORMULAS = new Set(["ple"]);

for (const [group, ids] of Object.entries(FORMULA_GROUPS)) {
  for (const id of ids) {
    if (!FORMULAS[id]) throw new Error(`FORMULA_GROUPS.${group} 引用了未注册算子 ${id}`);
    FORMULAS[id].group = group;
  }
}

// Eagerly wire every formula's fromNode extractor at registry creation time so
// importing FORMULAS never depends on side-effect module load order.
for (const [id, entry] of Object.entries(FORMULAS)) {
  if (typeof FROM_NODE[id] !== "function") {
    throw new Error(`FORMULAS.${id} is missing a callable fromNode extractor in fromNode.js`);
  }
  entry.fromNode = FROM_NODE[id];
}
