// modules.js —— 模块层（本体 L1/L2）。
//
// 定位与对标：本层对应 vLLM 的 nn.Module 类，命名直接借上游。
// - 共享模块 = `vllm/vllm/model_executor/layers/`（linear / layernorm / activation /
//   conv / rotary_embedding / fused_moe / vocab_parallel_embedding / mla /
//   lightning_attn / mhc / sparse_attn_indexer / sparse_attn_indexer_kpool）
// - 注意力形态 = `model_executor/layers/attention/`（Attention / MLAAttention /
//   SparseMLAAttention / ChunkedLocalAttention / RSWAAttention / StaticSinkAttention）
// - 每模型私有模块 = `vllm/vllm/models/<model_type>/`
// **内核不建模**（vLLM `v1/attention/backends/*`、`*Impl`/`*Backend`；SGLang
// `srt/layers/attention/*_backend.py`），只在 `source` 字段记出处。
//
// 每条目形态：
//   { id, title, source, fused(p), decompose(p), residentIntermediates(p), notes }
// - fused：闭式融合公式。**镜像当前实现口径**（委托 counts.js，不复制逻辑），
//   这样恒等式报表里的差额就等于「现状 − 第一性原理」，即待修清单。
// - decompose：原子序列（只允许 atoms.js 的 18 个 id），第一性原理口径。
// - residentIntermediates：融合收益的显式清单——分解下会落 HBM、融合下留在
//   寄存器/SRAM 的中间量，逐项给元素数。护栏据此核对 bytes 差额是否可解释。
//
// 护栏判据（__tests__/identities.test.js，W1 warn 模式 / W4 转 error）：
//   fused.matrix|vector|sfu === Σ decompose（整数相等）
//   Σ decompose.bytes − fused.bytes === Σ 2·residentIntermediates.elements·b

import { evaluateDecomposition } from "./atoms.js";
import { gatedResidualCounts, gatedResidualDecomposition } from "./gatedResidual.js";
import { qsaIndexerCounts, qsaIndexerDecomposition } from "./qsa.js";
/** 与 formulas/index.js 的 sumCounts 同口径：逐分量相加。复合模块用。 */
const sumCounts = (...parts) => parts.reduce((total, part) => ({
  matrix: total.matrix + part.matrix,
  vector: total.vector + part.vector,
  sfu: total.sfu + part.sfu,
  bytes: {
    weights: total.bytes.weights + part.bytes.weights,
    actIn: total.bytes.actIn + part.bytes.actIn,
    actOut: total.bytes.actOut + part.bytes.actOut,
  },
}), { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } });
import {
  addCounts,
  attentionResidualCounts,
  attentionCounts,
  causalConvCounts,
  gateCounts,
  hashRouteCounts,
  rearrangeCounts,
  linearAtomSteps,
  linearCounts,
  linearAttentionStateCounts,
  rmsnormAtomSteps,
  rmsnormCounts,
  ropeCounts,
  sinkhornCounts,
  softmaxCounts,
  swigluCounts,
  situGluCounts,
  topkCounts,
  completeBlockPrefix,
  scoredPairs,
  causalDensity,
} from "./counts.js";

/**
 * 相位相关的打分对数（per head）。**唯一实现在 counts.js `scoredPairs`**，
 * 本处只做签名适配（modules 的 p 是扁平参数），不复制逻辑。
 */
export function scorePairs(phase, queryTokens, keyTokens, batch = 1, prefixTokens = null) {
  return scoredPairs({ phase, queryTokens, keyTokens, batch, prefixTokens });
}

/** 因果/稀疏密度：实际打分对数 / 稠密对数。喂给 atoms.matmul 的 density。 */
export function scoreDensity(phase, queryTokens, keyTokens, batch = 1, prefixTokens = null) {
  return causalDensity({ phase, queryTokens, keyTokens, batch, prefixTokens });
}

// ===========================================================================
// 模块注册表（W1 首批：覆盖 16 结构类的公共叶模块）
// ===========================================================================

// ===========================================================================
// linear / rmsnorm 的原子分解片段已单处化到 counts.js（M11.5 子项 3）：
// linearDecompose / linearResident / linearCompulsory / rmsnormDecompose /
// rmsnormResident / rmsnormCompulsory 六个私有片段与其闭式公式（F1/F3）互为
// 镜像，放两处必然漂移 —— 现统一经 linearAtomSteps / rmsnormAtomSteps 消费。
// 复合模块仍直接拼片段返回的 decompose 序列，不抄第二遍。
// ===========================================================================

const MODULE_LIST = [
  {
    id: "linear",
    title: "Linear Projection",
    source: { framework: "vLLM", symbol: "ColumnParallelLinear / RowParallelLinear / QKVParallelLinear", ref: "model_executor/layers/linear.py" },
    fused: (p) => linearCounts({ logicalShape: [p.out, p.inDim], tokens: p.tokens, bytesPerElement: p.b, bias: p.bias, expertFraction: p.expertFraction ?? 1 }),
    decompose: (p) => linearAtomSteps(p).decompose,
    residentIntermediates: (p) => linearAtomSteps(p).resident,
    compulsoryBytes: (p) => linearAtomSteps(p).compulsory,
  },
  {
    id: "rmsnorm",
    title: "RMSNorm",
    source: { framework: "vLLM", symbol: "RMSNorm / GemmaRMSNorm", ref: "model_executor/layers/layernorm.py" },
    fused: (p) => rmsnormCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b, weightOne: p.weightOne, gated: p.gated }),
    decompose: (p) => rmsnormAtomSteps(p).decompose,
    residentIntermediates: (p) => rmsnormAtomSteps(p).resident,
    notes: ["F3 的 vector = 4·T·H 是取整口径；逐原子分解为 4·T·H − T（reduce 每组少一次加法）"],
    compulsoryBytes: (p) => rmsnormAtomSteps(p).compulsory,
  },
  {
    id: "rope",
    title: "Rotary Position Embedding",
    source: { framework: "vLLM", symbol: "RotaryEmbedding", ref: "model_executor/layers/rotary_embedding/" },
    fused: (p) => ropeCounts({ tokens: p.tokens, ropeDims: p.ropeDims, bytesPerElement: p.b }),
    decompose: (p) => [{ atom: "rope", args: { elements: p.tokens * p.ropeDims, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    notes: ["A3：sin/cos 查表，sfu 精确零", "F6 的 actOut = 2·T·D（q 与 k 各一份），逐原子为 T·D"],
    compulsoryBytes: (p) => 3 * p.tokens * p.ropeDims * p.b,
  },
  {
    id: "swiglu",
    title: "SiluAndMul",
    source: { framework: "vLLM", symbol: "SiluAndMul", ref: "model_executor/layers/activation.py" },
    fused: (p) => swigluCounts({ tokens: p.tokens, intermediate: p.intermediate, bytesPerElement: p.b }),
    decompose: (p) => {
      const e = p.tokens * p.intermediate;
      return [
        { atom: "silu", args: { elements: e, bytesPerElement: p.b } },
        { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
      ];
    },
    residentIntermediates: (p) => [{ name: "silu(gate)", elements: p.tokens * p.intermediate }],
    compulsoryBytes: (p) => 3 * p.tokens * p.intermediate * p.b,
  },
  {
    id: "situ_glu",
    title: "SiTU-GLU",
    source: { framework: "MoonshotAI", symbol: "SituAndMul.forward", ref: "Kimi-K3 technical report §2.3.2 Eq(12)" },
    fused: (p) => situGluCounts({ tokens: p.tokens, intermediate: p.intermediate, bytesPerElement: p.b, linearBeta: p.linearBeta }),
    decompose: (p) => {
      // Semantic operation counts. The release casts intermediate values to
      // FP32; decomposition traffic is illustrative, not a kernel allocation.
      const args = { elements: p.tokens * p.intermediate, bytesPerElement: 4 };
      return [
        { atom: "scale", args }, { atom: "tanh", args }, { atom: "scale", args },
        { atom: "sigmoid", args }, { atom: "mul", args },
        ...(p.linearBeta != null ? [{ atom: "scale", args }, { atom: "tanh", args }, { atom: "scale", args }] : []),
        { atom: "mul", args },
      ];
    },
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 3 * p.tokens * p.intermediate * p.b,
    notes: ["beta/linear_beta are hyperparameters, not weights", "tanh counts one semantic SFU action; not measured latency", "Internal FP32 activation materialization is implementation-dependent"],
  },
  {
    id: "gate",
    title: "Sigmoid Output Gate",
    source: { framework: "vLLM", symbol: "fused sigmoid-mul epilogue", ref: "model_executor/models/qwen3_next.py Qwen3NextAttention" },
    fused: (p) => gateCounts({ tokens: p.tokens, width: p.width, bytesPerElement: p.b, gateProjection: p.gateProjection, gateProjectionInput: p.gateProjectionInput ?? 0 }),
    decompose: (p) => {
      const e = p.tokens * p.width;
      return [
        ...(p.gateProjection ? [{ atom: "matmul", args: { batch: 1, m: p.tokens, k: p.gateProjectionInput, n: p.width, bytesPerElement: p.b, rhs: "weight" } }] : []),
        { atom: "sigmoid", args: { elements: e, bytesPerElement: p.b } },
        { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
      ];
    },
    residentIntermediates: (p) => [{ name: "sigmoid(G)", elements: p.tokens * p.width }],
    compulsoryBytes: (p) => 2 * p.tokens * p.width * p.b + (p.gateProjection ? p.gateProjectionInput * p.width * p.b : 0),
  },
  {
    id: "softmax",
    title: "Softmax",
    source: { framework: "aten", symbol: "aten._softmax", ref: "torch.utils.flop_counter" },
    fused: (p) => softmaxCounts({ elements: p.elements, bytesPerElement: p.b }),
    decompose: (p) => [{ atom: "softmax", args: { elements: p.elements, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 2 * p.elements * p.b,
  },
  {
    id: "topk_router",
    title: "MoE Top-k Routing",
    source: { framework: "vLLM", symbol: "FusedMoE.select_experts", ref: "model_executor/layers/fused_moe/" },
    fused: (p) => topkCounts({ tokens: p.tokens, experts: p.experts, topk: p.topk, bytesPerElement: p.b, normTopkProb: p.normTopkProb }),
    decompose: (p) => [
      { atom: "topk", args: { rows: p.tokens, candidates: p.experts, k: p.topk, bytesPerElement: p.b } },
      ...(p.normTopkProb ? [
        { atom: "reduce_sum", args: { elements: p.tokens * p.topk, groups: p.tokens, bytesPerElement: p.b } },
        { atom: "div", args: { elements: p.tokens * p.topk, bytesPerElement: p.b } },
      ] : []),
    ],
    residentIntermediates: (p) => (p.normTopkProb ? [{ name: "top-k 权重和", elements: p.tokens }] : []),
    notes: ["F8 的 sfu = T·k 即归一化除法；逐原子分解为 reduce_sum + div", "aten.topk 写出 values+indices，values 供 reduce_sum 读"],
    compulsoryBytes: (p) => p.tokens * p.experts * p.b + p.tokens * p.topk * (p.b + 4),
  },
  {
    // 复合模块：运行时 counts 就是 F1(q_a)（formulas/index.js）。
    // **norm 与 q_b 都不在本模块内** —— q_a_layernorm 是独立的 `q_a_norm` 叶、
    // q_b_proj 是独立 linear 叶，算进来就是双计（两处双计分别由
    // 2026-09-07 参数审计与 2026-09-09 权重字节逐层归因抓出）。
    id: "mla_query_compress",
    title: "MLA Query Compression",
    source: { framework: "vLLM", symbol: "MLAModules.q_a_proj", ref: "model_executor/layers/mla.py" },
    fused: (p) => linearCounts({ logicalShape: [p.rank, p.hidden], tokens: p.tokens, bytesPerElement: p.b }),
    decompose: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.rank, b: p.b }).decompose,
    residentIntermediates: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.rank, b: p.b }).resident,
    compulsoryBytes: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.rank, b: p.b }).compulsory,
    notes: ["q_a_layernorm 与 q_b_proj 都是独立叶，不在本模块内，否则双计"],
  },
  {
    // 复合模块：运行时 counts = F1(kv_a 投影) + rearrange（视图语义，全零）
    //（formulas/index.js:300）。latent cache 的写入就是这条 linear 的 actOut。
    id: "mla_kv_compress",
    title: "MLA KV Compression",
    source: { framework: "vLLM", symbol: "MLAModules.kv_a_proj_with_mqa", ref: "model_executor/layers/mla.py" },
    fused: (p) => linearCounts({ logicalShape: [p.out, p.hidden], tokens: p.tokens, bytesPerElement: p.b }),
    decompose: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.out, b: p.b }).decompose,
    residentIntermediates: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.out, b: p.b }).resident,
    compulsoryBytes: (p) => linearAtomSteps({ tokens: p.tokens, inDim: p.hidden, out: p.out, b: p.b }).compulsory,
    notes: ["latent/rope 的拆分是视图（mla_kv_split 零流量），不进分解"],
  },
  {
    // DeepSeek V4 的哈希路由。2026-09-09 分类裁决：tid2eid 是 **buffer 不是
    // 参数**（Megatron-Bridge："Buffers are not parameters"；MaxText 同；
    // 出处 = Hash Layers, Roller et al. 2021）——表的常驻容量（vocab·k·4B
    // int32）由叶 buffer_elements 计入显存，不进权重字节恒等式；本模块只计
    // gather 的真实拷贝。此前「表算权重」的口径与 gather 的物理读数冲突，
    // 是 DECOMPOSE_PENDING 里唯一一条「口径冲突」而非「工作量」的待办。
    id: "dsv4_hash_route",
    title: "DeepSeek V4 Hash MoE Routing",
    source: { framework: "vLLM", symbol: "DeepseekV4MoE hash routing (tid2eid)", ref: "models/deepseek_v4/" },
    fused: (p) => hashRouteCounts({ tokens: p.tokens, topk: p.topk, bytesPerElement: p.b }),
    decompose: (p) => [{ atom: "gather", args: { rows: p.tokens, width: p.topk, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 2 * p.tokens * p.topk * p.b,
    notes: [
      "tid2eid 是 buffer：容量走叶 buffer_elements，不进权重字节恒等式",
      "gather 读 = 写 = tokens·topk（每 token 取 topk 个专家 id）",
    ],
  },
  {
    // 视觉位置编码：加法（learned 2D / rope 变体的实现差异不影响一阶口径——
    // 都是「读位置向量 + 逐元素加」）。与 addCounts 逐位同构。
    id: "vision_position",
    title: "Vision Position Embedding",
    source: { framework: "vLLM", symbol: "Qwen2_5VisionRotaryEmbedding / vision position embedding", ref: "model_executor/models/qwen2_5_vision_navigation.py" },
    fused: (p) => addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
    decompose: (p) => [{ atom: "add", args: { elements: p.tokens * p.hidden, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 3 * p.tokens * p.hidden * p.b,
    notes: ["addCounts 与 add 原子逐位同构（vector 1/元素、actIn 2E·b、actOut E·b）"],
  },
  {
    // 视觉 patch merge：[V, H] → [V/merge², merge²·H] 的物化拷贝（非视图——
    // 分辨率动态、无法 strided 表达）。两端总元素数相等（V·H），
    // 与 permute_copy 原子逐位同构。运行时口径同步补了 G1 的 T_v 缺口
    //（此前 inElements/outElements 是单 token 宽度，漏乘 token 数）。
    id: "vision_merge",
    title: "Vision Patch Merge",
    source: { framework: "vLLM", symbol: "Qwen2_5_VisionPatchMerger / vision patch merge", ref: "model_executor/models/qwen2_5_vision_navigation.py" },
    fused: (p) => rearrangeCounts({
      copy: true,
      inElements: p.tokens * p.inWidth,
      outElements: Math.max(1, Math.floor(p.tokens / (p.mergeSize * p.mergeSize))) * p.inWidth * p.mergeSize * p.mergeSize,
      bytesPerElement: p.b,
    }),
    decompose: (p) => [{ atom: "permute_copy", args: { elements: p.tokens * p.inWidth, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 2 * p.tokens * p.inWidth * p.b,
    notes: ["tokens 必须能被 merge² 整除（内置模型均满足：2304/4、576/4）"],
  },
  {
    // 视觉激活（gelu_pytorch_tanh / gelu）：一阶口径与 silu 同构
    //（1 乘 + 2 SFU，erf/exp 差异登记在 §4 的已知近似，见 operators_reference）。
    // swigluCounts 是「读 x、y 两操作数」的融合口径（actIn 2E·b）；
    // 分解 = silu + mul（silu 读 x、mul 读中间量与 y）= actIn 3E·b，
    // 落在 bytes 夹逼内：compulsory = 2E·b ≤ fused 2E·b ≤ Σ分解 3E·b。
    id: "vision_activation",
    title: "Vision Activation",
    source: { framework: "vLLM", symbol: "Qwen2_5VisionMLP act / vision activation", ref: "model_executor/models/qwen2_5_vision_navigation.py" },
    fused: (p) => swigluCounts({ tokens: p.tokens, intermediate: p.intermediate, bytesPerElement: p.b }),
    decompose: (p) => [
      { atom: "silu", args: { elements: p.tokens * p.intermediate, bytesPerElement: p.b } },
      { atom: "mul", args: { elements: p.tokens * p.intermediate, bytesPerElement: p.b } },
    ],
    residentIntermediates: (p) => [{ name: "silu(x) 中间量", elements: p.tokens * p.intermediate }],
    compulsoryBytes: (p) => 2 * p.tokens * p.intermediate * p.b,
    notes: ["gelu 与 silu 的一阶口径差（erf vs sigmoid）登记为已知近似"],
  },
  {
    id: "attention_residual",
    title: "Attention Residual Aggregate",
    source: { framework: "MoonshotAI", symbol: "_apply_attn_res", ref: "Kimi-K3 report §2.2 Eq(8-10); modeling_kimi_linear.py" },
    fused: (p) => attentionResidualCounts({ tokens: p.tokens, hidden: p.hidden, candidates: p.candidates, bytesPerElement: p.b }),
    decompose: (p) => {
      const groups = p.tokens * p.candidates, elements = groups * p.hidden;
      const args = { elements, bytesPerElement: 4 };
      return [
        { atom: "mul", args }, // V squared
        { atom: "reduce_sum", args: { ...args, groups } },
        { atom: "scale", args: { elements: groups, bytesPerElement: 4 } },
        { atom: "add", args: { elements: groups, bytesPerElement: 4 } },
        { atom: "rsqrt", args: { elements: groups, bytesPerElement: 4 } },
        { atom: "mul", args }, // normalized candidates
        { atom: "mul", args: { elements: p.hidden, bytesPerElement: 4 } }, // norm*proj once
        { atom: "mul", args },
        { atom: "reduce_sum", args: { ...args, groups } },
        { atom: "softmax", args: { elements: groups, bytesPerElement: 4 } },
        { atom: "matmul", args: { batch: p.tokens, m: 1, k: p.candidates, n: p.hidden, bytesPerElement: 4 } },
      ];
    },
    residentIntermediates: () => [],
    compulsoryBytes: (p) => (2 * p.hidden + p.tokens * p.hidden * (p.candidates + 1)) * p.b,
    notes: ["Depth candidates, not sequence KV; internal FP32 materialization is implementation-dependent", "No output normalization inside the aggregation"],
  },
  {
    // Qwen4Exp 的 delayed HyperConnection（GatedResidual，vLLM
    // qwen4_exp/common/hyperconnection.py:140-240）。七个组成部分全部
    // 用既有原子表达：grouped norm → rmsnorm 分解片段（weightOne）、
    // down/up/inject → linear 分解片段、SiLU → silu 原子（与 gateCounts
    // 逐位同构）、sigmoid 门 → sigmoid + mul、combine → add。
    id: "hyper_connection",
    title: "Hyper Connection",
    source: { framework: "vLLM", symbol: "GatedResidual", ref: "models/qwen4_exp/common/hyperconnection.py:140" },
    fused: gatedResidualCounts,
    decompose: gatedResidualDecomposition,
    residentIntermediates: (p) => [
      { name: "group-normalized wide state", elements: p.tokens * p.streams * p.hidden },
      { name: "low-rank read preactivation", elements: p.tokens * p.lowrank },
    ],
    compulsoryBytes: (p) => {
      const c = gatedResidualCounts(p);
      return c.bytes.weights + c.bytes.actIn + c.bytes.actOut;
    },
    notes: ["Read owns gate prediction, write is a separate weightless broadcast update.",
      "Grouped norm includes per-branch mean/epsilon and one affine-offset precompute; no final write."],
  },
  {
    // Qwen4Exp 指定层的 PLE 注入叶。ngram 表是 sibling Embedding
    // （modeling_qwen4_exp.py:1111 nn.Embedding），容量/gather 不在本模块。
    id: "ple",
    title: "Per-Layer Embedding",
    source: { framework: "transformers", symbol: "Qwen4ExpTextPLELayer", ref: "models/Qwen/Qwen3.8-Flash-Next/modeling_qwen4_exp.py:1181-1253" },
    fused: (p) => sumCounts(
      linearCounts({ logicalShape: [p.hcHidden, p.pleEmbed], tokens: p.tokens, bytesPerElement: p.b }),
      linearCounts({ logicalShape: [p.hidden, p.pleEmbed], tokens: p.tokens, bytesPerElement: p.b }),
      rmsnormCounts({ tokens: p.tokens, hidden: p.hcHidden, bytesPerElement: p.b }),
      rmsnormCounts({ tokens: p.tokens, hidden: p.hcHidden, bytesPerElement: p.b }),
      rmsnormCounts({ tokens: p.tokens, hidden: p.hcHidden, bytesPerElement: p.b }),
      causalConvCounts({ tokens: p.tokens, channels: p.hcHidden, kernel: p.kernel, bytesPerElement: p.b }),
      addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
    ),
    decompose: (p) => [
      ...linearAtomSteps({ tokens: p.tokens, inDim: p.pleEmbed, out: p.hcHidden, b: p.b }).decompose,
      ...linearAtomSteps({ tokens: p.tokens, inDim: p.pleEmbed, out: p.hidden, b: p.b }).decompose,
      ...rmsnormAtomSteps({ tokens: p.tokens, hidden: p.hcHidden, b: p.b }).decompose,
      ...rmsnormAtomSteps({ tokens: p.tokens, hidden: p.hcHidden, b: p.b }).decompose,
      ...rmsnormAtomSteps({ tokens: p.tokens, hidden: p.hcHidden, b: p.b }).decompose,
      { atom: "conv1d", args: { tokens: p.tokens, channels: p.hcHidden, kernel: p.kernel, bytesPerElement: p.b } },
      { atom: "silu", args: { elements: p.tokens * p.hcHidden, bytesPerElement: p.b } },
      { atom: "add", args: { elements: p.tokens * p.hidden, bytesPerElement: p.b } },
    ],
    residentIntermediates: (p) => [
      { name: "卷积输出的 silu 中间量", elements: p.tokens * p.hcHidden },
    ],
    compulsoryBytes: (p) => {
      const convWeights = p.hcHidden * p.kernel * p.b;
      const projWeights = (p.hcHidden + p.hidden) * p.pleEmbed * p.b;
      return (p.tokens * p.hidden * 2 + p.tokens * p.hcHidden * 2) * p.b + projWeights + convWeights;
    },
    notes: [
      "ngram 表是 nn.Embedding（ple.ple_embedding.ngram_embedding），容量走 type=embedding 子叶",
      "conv 的 silu 融合段 = conv1d + silu 两原子（bytes 落夹逼）",
    ],
  },
  {
    // mHC 的 contract 段：把 hc_mult 条残差流收成单流 hidden（逐元素平均/加）。
    // 运行时 counts 就是 addCounts（formulas/index.js 的 mhc_contract），
    // 与 add 原子逐位同构。取证据：mhc kernel 的 stream collapse 无权重
    //（HCHeadOp 另计，见 agent 取证 2026-09-09）。
    id: "mhc_contract",
    title: "mHC Stream Contract",
    source: { framework: "vLLM", symbol: "mHC stream collapse", ref: "models/deepseek_v4/amd/model.py:994-1013" },
    fused: (p) => addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
    decompose: (p) => [{ atom: "add", args: { elements: p.tokens * p.hidden, bytesPerElement: p.b } }],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 3 * p.tokens * p.hidden * p.b,
    notes: ["HCHeadOp 的 hc_head_fn/base/scale 是模型级参数，不在本模块"],
  },
  {
    // mHC 的 pre 段（DeepSeek V4）。2026-09-09 kernel 取证（vLLM
    // deepseek_v4 tilelang/torch 实现）后落齐三块此前缺失/待定的词汇：
    // ① hc_*_fn [mix_hc, hc_dim] 是**密读 fp32 GEMM 操作数**（fp32 参数 +
    //    bf16 激活 upcast），matmul 原子以 weightBytesPerElement=4 表达；
    // ② base[mix_hc] + scale[3] 逐 sublayer 全读（fp32 标量）；
    // ③ comb/Sinkhorn 段（scale[2] 分支）：hc_mult×hc_mult tile 逐 token 的
    //    softmax + sinkhorn_iters-1 轮行/列归一化 —— Sinkhorn 是**运行时**
    //    逐 token 计算，不是离线预计算（推翻 W4 待办注释里的猜测），
    //    由 sinkhornCounts（softmax/div/add 原子）承载。
    id: "mhc_pre",
    title: "mHC Pre",
    source: { framework: "vLLM", symbol: "MHCPreOp", ref: "models/deepseek_v4/amd/model.py:754 + tilelang_kernels.py:92-142" },
    fused: (p) => sumCounts(
      gateCounts({ tokens: p.tokens, width: p.hidden, bytesPerElement: p.b }),
      linearCounts({ logicalShape: [p.mixRows, p.hcDim], tokens: p.tokens, bytesPerElement: p.b, weightBytesPerElement: 4 }),
      linearCounts({ logicalShape: [p.mixRows, 1], tokens: 0, bytesPerElement: 4 }),
      linearCounts({ logicalShape: [3, 1], tokens: 0, bytesPerElement: 4 }),
      rmsnormCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
      sinkhornCounts({ tokens: p.tokens, streams: p.streams, iterations: p.iterations, bytesPerElement: p.b }),
      addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
    ),
    decompose: (p) => {
      const mixElements = p.tokens * p.hidden;
      return [
        { atom: "sigmoid", args: { elements: mixElements, bytesPerElement: p.b } },
        { atom: "mul", args: { elements: mixElements, bytesPerElement: p.b } },
        ...linearAtomSteps({ tokens: p.tokens, inDim: p.hcDim, out: p.mixRows, b: p.b, weightBytesPerElement: 4 }).decompose,
        ...linearAtomSteps({ tokens: 0, inDim: 1, out: p.mixRows, b: 4 }).decompose,
        ...linearAtomSteps({ tokens: 0, inDim: 1, out: 3, b: 4 }).decompose,
        ...rmsnormAtomSteps({ tokens: p.tokens, hidden: p.hidden, b: p.b }).decompose,
        { atom: "softmax", args: { elements: p.tokens * p.streams * p.streams, bytesPerElement: p.b } },
        ...Array.from({ length: Math.max(p.iterations - 1, 0) * 2 }, () => [
          { atom: "div", args: { elements: p.tokens * p.streams * p.streams, bytesPerElement: p.b } },
          { atom: "add", args: { elements: p.tokens * p.streams * p.streams, bytesPerElement: p.b } },
        ]).flat(),
        { atom: "add", args: { elements: mixElements, bytesPerElement: p.b } },
      ];
    },
    residentIntermediates: (p) => [
      { name: "hc_norm 中间量组", elements: p.tokens * p.hidden },
      { name: "comb/Sinkhorn 的 fp32 tile 状态", elements: p.tokens * p.streams * p.streams },
    ],
    compulsoryBytes: (p) => {
      const weights = (p.mixRows * p.hcDim + p.mixRows + 3) * 4;
      return (4 * p.tokens * p.hidden) * p.b + weights;
    },
    notes: [
      "fn/base/scale 是 requires_grad=False 的 fp32 buffer，但为密读 GEMM 操作数 → 走权重字节恒等式",
      "pre 的逐 token mix 管线（rsqrt + ~48 FMA）未单列，量级 T×50，登记为已知近似",
    ],
  },
  {
    // mHC 的 post 段：把 block 输出按 per-token 的 post/comb mix 注回每条流。
    // kernel 取证（mhc.py:280-338）：MHCPostOp **没有任何权重** —— 它消费的
    // post_layer_mix / comb_res_mix 是同一 sublayer 的 pre 刚算出的逐 token
    // 激活；msv 的 [mixRows, hcDim] GEMM 框架下这些逐 token 权重即
    // weightsShared（算力照计、权重字节不重复计）。comb tile 的 Sinkhorn
    // 计算发生在 pre（scale[2] 分支），不在 post。
    id: "mhc_post",
    title: "mHC Post",
    source: { framework: "vLLM", symbol: "MHCPostOp", ref: "models/deepseek_v4/amd/model.py:755 + mhc.py:280-338" },
    fused: (p) => sumCounts(
      linearCounts({ logicalShape: [p.mixRows, p.hcDim], tokens: p.tokens, bytesPerElement: p.b, weightsShared: true }),
      addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
    ),
    decompose: (p) => [
      // weightBytesPerElement: 0 = 复用 pre 已计过的逐 token mix（原子侧的
      // weightsShared 落点），actIn 只计 lhs（块输出）
      { atom: "matmul", args: { batch: 1, m: p.tokens, k: p.hcDim, n: p.mixRows, bytesPerElement: p.b, weightBytesPerElement: 0, rhs: "weight", outElements: p.tokens * p.mixRows } },
      { atom: "add", args: { elements: p.tokens * p.hidden, bytesPerElement: p.b } },
    ],
    residentIntermediates: () => [],
    compulsoryBytes: (p) => 3 * p.tokens * p.hidden * p.b,
    notes: ["post 的逐元素 hc_mult+1 FMA 用 GEMM 框架一阶近似（登记的初版精度）"],
  },
  {
    // mHC 的 fused post+pre 段（AITER/TileLang 融合路径）：post 半消费
    // 上一段的逐 token mix（无权重、无 comb），pre 半带 hc_*_fn（fp32）、
    // base/scale（fp32 标量）、ffn_norm 融合权重与 comb/Sinkhorn 段。
    // 每个 fn 矩阵每 sublayer 恰好读一次（agent 取证：amd/model.py:832-870）。
    id: "mhc_fused_post_pre",
    title: "mHC Fused Post + Pre",
    source: { framework: "vLLM", symbol: "MHCFusedPostPreOp", ref: "models/deepseek_v4/amd/model.py:756 + tilelang_kernels.py:494-611" },
    fused: (p) => sumCounts(
      gateCounts({ tokens: p.tokens, width: p.hidden, bytesPerElement: p.b }),
      addCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
      gateCounts({ tokens: p.tokens, width: p.hidden, bytesPerElement: p.b }),
      linearCounts({ logicalShape: [p.mixRows, p.hcDim], tokens: p.tokens, bytesPerElement: p.b, weightBytesPerElement: 4 }),
      linearCounts({ logicalShape: [p.mixRows, 1], tokens: 0, bytesPerElement: 4 }),
      linearCounts({ logicalShape: [3, 1], tokens: 0, bytesPerElement: 4 }),
      rmsnormCounts({ tokens: p.tokens, hidden: p.hidden, bytesPerElement: p.b }),
      sinkhornCounts({ tokens: p.tokens, streams: p.streams, iterations: p.iterations, bytesPerElement: p.b }),
    ),
    decompose: (p) => {
      const mixElements = p.tokens * p.hidden;
      const combElements = p.tokens * p.streams * p.streams;
      return [
        { atom: "sigmoid", args: { elements: mixElements, bytesPerElement: p.b } },
        { atom: "mul", args: { elements: mixElements, bytesPerElement: p.b } },
        { atom: "add", args: { elements: mixElements, bytesPerElement: p.b } },
        { atom: "sigmoid", args: { elements: mixElements, bytesPerElement: p.b } },
        { atom: "mul", args: { elements: mixElements, bytesPerElement: p.b } },
        ...linearAtomSteps({ tokens: p.tokens, inDim: p.hcDim, out: p.mixRows, b: p.b, weightBytesPerElement: 4 }).decompose,
        ...linearAtomSteps({ tokens: 0, inDim: 1, out: p.mixRows, b: 4 }).decompose,
        ...linearAtomSteps({ tokens: 0, inDim: 1, out: 3, b: 4 }).decompose,
        ...rmsnormAtomSteps({ tokens: p.tokens, hidden: p.hidden, b: p.b }).decompose,
        { atom: "softmax", args: { elements: combElements, bytesPerElement: p.b } },
        ...Array.from({ length: Math.max(p.iterations - 1, 0) * 2 }, () => [
          { atom: "div", args: { elements: combElements, bytesPerElement: p.b } },
          { atom: "add", args: { elements: combElements, bytesPerElement: p.b } },
        ]).flat(),
      ];
    },
    residentIntermediates: (p) => [
      { name: "hc_norm 中间量组", elements: p.tokens * p.hidden },
      { name: "comb/Sinkhorn 的 fp32 tile 状态", elements: p.tokens * p.streams * p.streams },
    ],
    compulsoryBytes: (p) => {
      const weights = (p.mixRows * p.hcDim + p.mixRows + 3) * 4;
      return (5 * p.tokens * p.hidden) * p.b + weights;
    },
    notes: ["post 半无权重（同 mhc_post）；pre 半带 fn/base/scale + comb/Sinkhorn"],
  },
];

// ---------------------- 注意力形态与稀疏选择分支 ----------------------
// 共同骨架（四种 indexer 一致，依据仓库内 modeling 取证）：
//   ReLU 打分 -> 逐头加权求和 -> top-k。**无 value 通路、无 softmax、
//   index k 单头、scores 走 fp32**。差异只在 key 池化的位置与粒度、候选粒度。
const ATTENTION_MODULES = [
  {
    id: "sdpa_attention",
    title: "Scaled Dot-Product Attention (GQA/MHA/MQA)",
    source: { framework: "vLLM", symbol: "Attention", ref: "model_executor/layers/attention/attention.py" },
    fused: (p) => attentionCounts({
      heads: p.heads, queryTokens: p.queryTokens, keyTokens: p.keyTokens,
      headDim: p.headDim, valueDim: p.valueDim, bytesPerElement: p.b, kvHeads: p.kvHeads,
    }),
    decompose: (p) => {
      const density = scoreDensity(p.phase, p.queryTokens, p.keyTokens);
      const pairs = p.heads * scorePairs(p.phase, p.queryTokens, p.keyTokens);
      return [
        { atom: "matmul", args: {
          batch: p.heads, m: p.queryTokens, k: p.headDim, n: p.keyTokens, density, bytesPerElement: p.b,
          lhsElements: p.heads * p.queryTokens * p.headDim,
          rhsElements: p.kvHeads * p.keyTokens * p.headDim,
          outElements: pairs,
        } },
        { atom: "scale", args: { elements: pairs, bytesPerElement: p.b } },
        { atom: "softmax", args: { elements: pairs, bytesPerElement: p.b } },
        { atom: "matmul", args: {
          batch: p.heads, m: p.queryTokens, k: p.keyTokens, n: p.valueDim, density, bytesPerElement: p.b,
          lhsElements: pairs,
          rhsElements: p.kvHeads * p.keyTokens * p.valueDim,
          outElements: p.heads * p.queryTokens * p.valueDim,
        } },
        { atom: "scatter", args: { rows: p.kvHeads * p.queryTokens, width: p.headDim + p.valueDim, bytesPerElement: p.b, readIn: false } },
      ];
    },
    residentIntermediates: (p) => [
      { name: "scores（flash tiling 内驻留）", elements: p.heads * scorePairs(p.phase, p.queryTokens, p.keyTokens) },
      { name: "probs（online softmax 不落 HBM）", elements: p.heads * scorePairs(p.phase, p.queryTokens, p.keyTokens) },
    ],
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: ["F2 未含 1/sqrt(d) 的 scale 段；逐原子分解显式计入"],
    compulsoryBytes: (p) => (p.heads * p.queryTokens * p.headDim
      + p.kvHeads * p.keyTokens * (p.headDim + p.valueDim)
      + p.heads * p.queryTokens * p.valueDim
      + p.kvHeads * p.queryTokens * (p.headDim + p.valueDim)) * p.b,
  },
  {
    id: "dsa_indexer",
    title: "DeepSeek Sparse Attention Indexer",
    source: { framework: "vLLM", symbol: "SparseAttnIndexer", ref: "model_executor/layers/sparse_attn_indexer.py:729" },
    // W2：fused 由分解导出（fusedFromDecomposition），与运行时
    // sparseIndexerCounts 同一实现 —— 恒等式因此结构性闭合。
    variant: { poolStage: "none", perHeadWeights: true },
    fused: (p) => sparseIndexerCounts({ ...p, poolStage: "none", perHeadWeights: true }),
    decompose: (p) => indexerDecomposition({ ...p, poolStage: "none", perHeadWeights: true }),
    residentIntermediates: (p) => indexerResident({ ...p, poolStage: "none", perHeadWeights: true }),
    compulsoryBytes: (p) => indexerCompulsory({ ...p, poolStage: "none" }),
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: [
      "无 value 通路、无 softmax（ReLU + 逐头加权求和），index k 单头（wk 输出仅 index_head_dim）",
      "scores 走 fp32（modeling_glm5_next.py:826-833 的 .float()）",
    ],
  },
  {
    id: "dsa_kpool_indexer",
    title: "DeepSeek Sparse Attention Indexer (k-pool)",
    source: { framework: "vLLM", symbol: "SparseAttnIndexerKpool", ref: "model_executor/layers/sparse_attn_indexer_kpool.py:880" },
    // W2：fused 由分解导出（fusedFromDecomposition），与运行时
    // sparseIndexerCounts 同一实现 —— 恒等式因此结构性闭合。
    variant: { poolStage: "key", perHeadWeights: true },
    fused: (p) => sparseIndexerCounts({ ...p, poolStage: "key", perHeadWeights: true }),
    decompose: (p) => indexerDecomposition({ ...p, poolStage: "key", perHeadWeights: true }),
    residentIntermediates: (p) => indexerResident({ ...p, poolStage: "key", perHeadWeights: true }),
    compulsoryBytes: (p) => indexerCompulsory({ ...p, poolStage: "key" }),
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: ["key 先按 index_kpool 池化再打分，select_k = index_topk / index_kpool（modeling_glm5_next.py:850）"],
  },
  {
    id: "qsa_indexer",
    title: "Qwen Sparse Attention Indexer",
    source: { framework: "Transformers", symbol: "Qwen4ExpTextQSAIndexer", ref: "modeling_qwen4_exp.py:671-777; Qwen3.8-Flash-Next technical report §2.1.2" },
    variant: { poolStage: "key", perHeadWeights: false },
    fused: qsaIndexerCounts,
    decompose: qsaIndexerDecomposition,
    // Logical unfused traffic: no unsupported kernel-fusion savings.
    residentIntermediates: () => [],
    compulsoryBytes: (p) => (p.queryTokens * (p.inDim || 1) + (p.inDim || 1) * (p.heads + 1) * p.dim + 2 * p.dim) * p.b,
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: ["key 完整块先 mean 池化再 RMSNorm/RoPE；跨 index 头汇总 ReLU 分数；选块展开并追加 visible tail",
      "父节点包含投影与归一化动作；每次 forward 各完整 K 块池化一次的逻辑流量估算，非实测 fused kernel 流量",
      "发布配置 budget=2048、block=4；非整除预算的论文 ceil 与参考代码 floor 有分歧，当前按参考代码 floor"],
  },
  {
    id: "minimax_block_indexer",
    title: "MiniMax M3 Block Indexer",
    source: { framework: "vLLM", symbol: "MiniMaxM3Indexer", ref: "models/minimax_m3/common/indexer.py:546" },
    // W2：fused 由分解导出（fusedFromDecomposition），与运行时
    // sparseIndexerCounts 同一实现 —— 恒等式因此结构性闭合。
    variant: { poolStage: "score", perHeadWeights: false },
    fused: (p) => sparseIndexerCounts({ ...p, poolStage: "score", perHeadWeights: false }),
    decompose: (p) => indexerDecomposition({ ...p, poolStage: "score", perHeadWeights: false }),
    residentIntermediates: (p) => indexerResident({ ...p, poolStage: "score", perHeadWeights: false }),
    compulsoryBytes: (p) => indexerCompulsory({ ...p, poolStage: "score" }),
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: ["逐 token 打分后 amax 池化成 block（modeling_minimax_m3_vl.py:574-582），选块粒度 = ⌈S/block⌉"],
  },
  {
    id: "linear_attention_state",
    title: "Gated Delta / KDA Recurrent State",
    source: { framework: "vLLM", symbol: "lightning_attn / GDN", ref: "model_executor/layers/lightning_attn.py" },
    fused: (p) => linearAttentionStateCounts({
      tokens: p.tokens, heads: p.heads, keyDim: p.keyDim, valueDim: p.valueDim,
      bytesPerElement: p.b, delta: p.delta,
      // 与 decompose 的 decay_scan steps 同源：decode 每 token 一次，
      // prefill 走 chunked（ceil(T/C)，C 默认 64）。
      stateSteps: p.phase === "decode" ? p.tokens : Math.ceil(p.tokens / (p.chunkSize ?? 64)),
    }),
    decompose: (p) => {
      const state = p.heads * p.keyDim * p.valueDim;
      const steps = p.phase === "decode" ? p.tokens : Math.ceil(p.tokens / (p.chunkSize ?? 64));
      return [
        { atom: "matmul", args: { batch: p.heads, m: p.keyDim, k: p.tokens, n: p.valueDim, bytesPerElement: p.b, outElements: state } },
        ...(p.delta ? [{ atom: "matmul", args: { batch: p.heads, m: p.tokens, k: p.keyDim, n: p.valueDim, bytesPerElement: p.b, outElements: p.tokens * p.heads * p.valueDim } }] : []),
        { atom: "matmul", args: { batch: p.heads, m: p.tokens, k: p.keyDim, n: p.valueDim, bytesPerElement: p.b, outElements: p.tokens * p.heads * p.valueDim } },
        { atom: "decay_scan", args: { steps, state, heads: p.heads, bytesPerElement: p.b, expPerStep: p.delta ? 3 : 1 } },
      ];
    },
    residentIntermediates: () => [],
    boundExpectation: { prefill: "compute", decode: "memory" },
    notes: [
      "A6：per-token 递推下界。prefill 实际为 chunked，全状态读写约 T/C 次（C 默认 64）",
      "现实现两相位都按 per-token 计，prefill 状态流量高估约 C 倍",
    ],
    compulsoryBytes: (p) => 3 * (p.phase === "decode" ? p.tokens : Math.ceil(p.tokens / (p.chunkSize ?? 64))) * p.heads * p.keyDim * p.valueDim * p.b,
  },
];

function sumFused(...list) {
  return list.reduce((acc, cur) => ({
    matrix: acc.matrix + cur.matrix,
    vector: acc.vector + cur.vector,
    sfu: acc.sfu + cur.sfu,
    bytes: {
      weights: acc.bytes.weights + cur.bytes.weights,
      actIn: acc.bytes.actIn + cur.bytes.actIn,
      actOut: acc.bytes.actOut + cur.bytes.actOut,
    },
  }), { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } });
}

/**
 * 稀疏选择分支的统一分解（DSA / DSA-kpool / QSA / MSA 共用）。
 * poolStage："none" 逐 token 打分；"key" 先池化 key 再打分（候选 = ⌈S/pool⌉）；
 * "score" 逐 token 打分后按 block 池化分数（打分仍按 S，候选 = ⌈S/pool⌉）。
 */
function indexerBlockCounts(p) {
  const pool = Math.max(p.pool ?? 1, 1);
  const stage = p.poolStage ?? "none";
  const completeOnly = Boolean(p.completeBlocksOnly);
  const blockCount = completeOnly
    ? Math.floor((p.keyTokens || 0) / pool)
    : Math.ceil((p.keyTokens || 0) / pool);
  const scored = stage === "key" ? blockCount : (p.keyTokens || 0);
  const candidates = stage === "none" ? (p.keyTokens || 0) : blockCount;
  const k = stage === "none"
    ? p.budget
    : (completeOnly ? Math.floor(p.budget / pool) : Math.ceil(p.budget / pool));
  return { pool, stage, scored, candidates, k };
}

function indexPairs(p, scored, batch) {
  if (p.denseScores) return p.queryTokens * scored;
  if (!p.completeBlocksOnly || p.phase === "decode") {
    return scorePairs(p.phase, p.queryTokens, scored, batch);
  }
  const start = Math.max(0, p.keyTokens - p.queryTokens / batch);
  return batch * (completeBlockPrefix(p.keyTokens, p.pool) - completeBlockPrefix(start, p.pool));
}

function indexerDecomposition(p) {
  const { pool, stage, scored, candidates, k } = indexerBlockCounts(p);
  const batch = Math.max(1, p.batch ?? 1);
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return [];
  }
  const density = scored && p.queryTokens ? indexPairs(p, scored, batch) / (p.queryTokens * scored) : 0;
  const pairs = p.heads * indexPairs(p, scored, batch);
  const scoreBytes = p.scoreBytes ?? 4; // fp32
  const msa = stage === "score";
  const pooledElements = batch * scored * pool * p.dim;
  const poolSteps = stage !== "key" ? []
    : p.weightedPooling
      ? [
          { atom: "add", args: { elements: pooledElements, bytesPerElement: p.b } },
          { atom: "softmax", args: { elements: pooledElements, bytesPerElement: scoreBytes } },
          { atom: "mul", args: { elements: pooledElements, bytesPerElement: scoreBytes } },
          { atom: "reduce_sum", args: { elements: pooledElements, groups: batch * scored * p.dim, bytesPerElement: scoreBytes } },
        ]
      : [{ atom: "reduce_sum", args: { elements: batch * p.keyTokens * p.dim, groups: batch * scored * p.dim, bytesPerElement: p.b } }];
  return [
    ...poolSteps,
    // q·k 打分：index k 单头共享
    { atom: "matmul", args: {
      batch: p.heads, m: p.queryTokens, k: p.dim, n: scored, density, bytesPerElement: p.b,
      lhsElements: p.heads * p.queryTokens * p.dim,
      rhsElements: batch * scored * p.dim,
      outElements: pairs,
    } },
    { atom: "scale", args: { elements: pairs, bytesPerElement: scoreBytes } },
    ...(!msa ? [{ atom: "relu", args: { elements: pairs, bytesPerElement: scoreBytes } }] : []),
    // 逐头加权求和（DSA/kpool 有 weights_proj 的权重；QSA 为等权求和）
    ...(p.perHeadWeights ? [{ atom: "mul", args: { elements: pairs, bytesPerElement: scoreBytes } }] : []),
    ...(!msa ? [{ atom: "reduce_sum", args: { elements: pairs, groups: p.queryTokens * scored, bytesPerElement: scoreBytes } }] : []),
    // score 池化（MSA 的 amax over block）
    ...(msa ? [{ atom: "reduce_max", args: { elements: p.heads * p.queryTokens * scored, groups: p.heads * p.queryTokens * candidates, bytesPerElement: scoreBytes } }] : []),
    { atom: "topk", args: { rows: msa ? p.heads * p.queryTokens : p.queryTokens,
      candidates, k, bytesPerElement: scoreBytes } },
    // index k cache 写（新 token 的 index key）
    { atom: "scatter", args: { rows: p.keyWriteTokens ?? p.queryTokens, width: p.dim, bytesPerElement: p.b, readIn: false } },
  ];
}

function indexerResident(p) {
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return [];
  }
  const { pool, stage, scored } = indexerBlockCounts(p);
  const batch = Math.max(1, p.batch ?? 1);
  const pairs = p.heads * indexPairs(p, scored, batch);
  const scoreBytes = p.scoreBytes ?? 4;
  const pooledElements = batch * scored * pool * p.dim;
  return [
    { name: "逐头打分 scores（fp32，不落 HBM）", elements: pairs, bytesPerElement: scoreBytes },
    ...((stage === "score") ? [] : [{ name: "ReLU 后的打分", elements: pairs, bytesPerElement: scoreBytes }]),
    ...(stage === "key" && p.weightedPooling ? [
      { name: "池化门控 softmax 权重", elements: pooledElements, bytesPerElement: scoreBytes },
      { name: "加权后的块内 key", elements: pooledElements, bytesPerElement: scoreBytes },
    ] : []),
    ...(stage === "key" ? [{ name: "池化后的 index key", elements: batch * scored * p.dim }] : []),
  ];
}

/**
 * 融合公式由分解导出：fused = Σ decompose − 声明的驻留中间量（读+写各省一次）。
 * 这样「fused ≡ Σ decompose」在计算三分量上结构性成立，bytes 差额恒等于
 * residentIntermediates —— 人工复核面收敛到「分解对不对」+「融合收益列全没列」，
 * 而不是去核两份独立公式。**不做 clamp**：过度声明会让 bytes 变负，由恒等式抓出。
 */
export function fusedFromDecomposition(entry, p) {
  const dec = evaluateDecomposition(entry.decompose(p));
  let savedIn = 0;
  let savedOut = 0;
  for (const item of entry.residentIntermediates?.(p) || []) {
    const w = item.elements * (item.bytesPerElement ?? p.b);
    savedIn += w;
    savedOut += w;
  }
  return {
    matrix: dec.matrix,
    vector: dec.vector,
    sfu: dec.sfu,
    bytes: {
      weights: dec.bytes.weights,
      actIn: dec.bytes.actIn - savedIn,
      actOut: dec.bytes.actOut - savedOut,
    },
  };
}

/**
 * 稀疏选择分支的计费（DSA / DSA-kpool / MSA 共用参数化实现，
 * **但 operator_id 不共用**——算法出处不同就是不同条目，见 formulas/index.js）。
 * 参数矩阵：
 * - DSA（deepseek_v32 / glm_moe_dsa）：pool=1、poolStage="none"、perHeadWeights=true
 * - DSA-kpool（glm5_next）：pool=index_kpool、poolStage="key"、perHeadWeights=true
 * - QSA 已移至 qsa.js：独立处理因果完整块、norm/RoPE、尾部及复合计费。
 * - MSA（minimax_m3_vl）：pool=sparse_block_size、poolStage="score"、perHeadWeights=false
 * 共同点（三份 modeling 取证）：无 value 通路、无 softmax（ReLU + 逐头求和）、
 * index k 单头、scores 走 fp32。
 */
export function sparseIndexerCounts(params) {
  const p = { scoreBytes: 4, ...params };
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return {
      matrix: 0,
      vector: 0,
      sfu: 0,
      bytes: { weights: 0, actIn: 0, actOut: 0, indexRead: 0 },
    };
  }
  const counts = fusedFromDecomposition(
    { decompose: indexerDecomposition, residentIntermediates: indexerResident },
    p,
  );
  // W6：`indexRead` 单列 —— indexer 从**自己那份 index-k cache** 读的字节
  //（单头、宽 index_head_dim；key 侧池化的变体按池化后的位置数读）。
  // KV 读恒等式要把它与主注意力的 kvRead 分开比：主注意力按稀疏预算读，
  // indexer 必须扫全长才能选出 top-k，两个乘子不同。indexRead ⊆ actIn，不额外累加。
  const { scored } = indexerBlockCounts(p);
  return {
    ...counts,
    bytes: {
      ...counts.bytes,
      indexRead: (p.batch ?? 1) * scored * (p.dim || 0) * (p.b || 0),
    },
  };
}



/**
 * 稀疏 indexer 的 compulsory 下界：q 读 + 单头 index k 读 + 选中索引写
 * （int32）+ index k cache 写。中间打分量按融合不落 HBM。
 */
function indexerCompulsory(p) {
  const pool = Math.max(p.pool ?? 1, 1);
  const stage = p.poolStage ?? "none";
  const scored = stage === "key" ? Math.ceil(p.keyTokens / pool) : p.keyTokens;
  const candidates = stage === "none" ? p.keyTokens : Math.ceil(p.keyTokens / pool);
  const selected = p.queryTokens * (stage === "score" ? p.heads : 1) *
    Math.min(Math.ceil(p.budget / (stage === "none" ? 1 : pool)), candidates);
  const scoreBytes = p.scoreBytes ?? 4;
  return p.queryTokens * p.heads * p.dim * p.b
    + scored * p.dim * p.b
    + p.queryTokens * p.dim * p.b
    + selected * (scoreBytes + 4);
}

/** 模块注册表：id -> 条目。 */
export const MODULES = Object.fromEntries([...MODULE_LIST, ...ATTENTION_MODULES].map((entry) => [entry.id, entry]));

/** 已登记但尚未声明分解的模块（W1 清单；报表逐条打印，W2-W4 消化）。 */
export const DECOMPOSE_PENDING = {
};
