// counts.js —— 算子动作向量共享实现（docs/details/cost_counts.md F1-F9）。
//
// 单位约定（principles §3.1）：matrix 存 MACs（aten flop 公式含 2×，抄时换算）、
// vector 存 flop、sfu 存操作次数、bytes 为每次前向 compulsory traffic
// （权重读一遍 + 输入 + 输出；无 phase 分支，decode 现象由 T=1 自然涌现）。
//
// 纯函数；入参只含结构化 shape 参数，禁止 node / 显示名（principles §3.2）。
// 全局假设 A1-A4 见 cost_counts.md，逐条在注释里引用。

// M11.5 子项 3：与原子逐位同构的 counts 直接委托 atoms.js 实现（单处化，
// 防抄写漂移）。方向向下（counts → atoms），无反向依赖（layering.test.js 护栏）。
import { add, softmax, gather } from "./atoms.js";
import { paramBytes } from "./paramDtypes.js";

// ---------------------------------------------------------------------------
// 相位口径（W3）。原先 bytes/matrix 都「无 phase 分支，decode 由 T=1 自然涌现」，
// 该假设对逐元素类与投影类成立，对下列六类不成立，必须显式分相位：
// 因果可见长度（本节）· MoE 专家权重流量 · MLA absorbed/materialized ·
// 线性注意力 chunked 状态流量 · conv/递推 state cache · KV 读语义。
// ---------------------------------------------------------------------------

export function completeBlockPrefix(n, r) {
  if (!(n > 0)) return 0;
  const m = Math.floor(n / r);
  return (r * m * (m - 1)) / 2 + m * ((n % r) + 1);
}

/** Single-position visible key count under optional sliding window / top-k budget and block pooling. */
export function visibleKeysAtPosition(position, { window = null, blockSize = 1 } = {}) {
  const pos = Math.max(0, position);
  const r = Math.max(1, Number(blockSize) || 1);
  const w = Number.isFinite(window) && window > 0 ? window : null;
  if (w == null) return pos;
  if (r <= 1) return Math.min(pos, w);
  const blockBudget = Math.floor(w / r);
  return Math.min(Math.floor(pos / r), blockBudget) * r + (pos % r);
}

function visibleKeysPrefixSum(n, { window = null, blockSize = 1 } = {}) {
  if (!(n > 0)) return 0;
  const r = Math.max(1, Number(blockSize) || 1);
  const w = Number.isFinite(window) && window > 0 ? window : null;
  if (w == null) return (n * (n + 1)) / 2;
  if (r <= 1) {
    if (n <= w) return (n * (n + 1)) / 2;
    return (w * (w + 1)) / 2 + (n - w) * w;
  }
  const k = Math.floor(w / r);
  const complete = completeBlockPrefix(n, r);
  const capStart = Math.max(0, k * r - 1);
  const selectedBlocks = completeBlockPrefix(Math.min(n, capStart), r) + Math.max(0, n - capStart) * k;
  const tails = (n * (n + 1)) / 2 - r * complete;
  return selectedBlocks * r + tails;
}

/**
 * 打分式注意力实际参与打分的 (query, key) 对数（per head，含 batch）。
 * - prefill：每个独立样本在因果掩码下对查询位置 t = start+1..end 累加可见 key 数，
 *   支持前缀缓存（prefixTokens）、滑窗 / top-k 预算（window）及块池化 + 尾块（blockSize），
 *   再乘 batch 保持跨样本线性可加与分块 prefill 等价性。
 * - decode：每个 query 看位置 keyTokens 的可见 key 数。
 */
export function scoredPairs({
  phase, queryTokens, keyTokens, causal = true, batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const b = Math.max(1, Number(batch) || 1);
  const effectiveWindow = Number.isFinite(window) && window > 0 ? window : null;
  const r = Math.max(1, Number(blockSize) || 1);
  if (!causal) {
    const visible = visibleKeysAtPosition(keyTokens, { window: effectiveWindow, blockSize: r });
    return queryTokens * visible;
  }
  if (phase === "decode") {
    const visible = visibleKeysAtPosition(keyTokens, { window: effectiveWindow, blockSize: r });
    return queryTokens * visible;
  }
  const perSeqQuery = queryTokens / b;
  const end = Number.isFinite(prefixTokens) && prefixTokens >= 0
    ? prefixTokens + perSeqQuery
    : keyTokens;
  if (end < perSeqQuery && effectiveWindow == null) {
    return b * visibleKeysPrefixSum(perSeqQuery, { window: keyTokens, blockSize: r });
  }
  const start = Math.max(0, end - perSeqQuery);
  const hi = visibleKeysPrefixSum(end, { window: effectiveWindow, blockSize: r });
  const lo = visibleKeysPrefixSum(start, { window: effectiveWindow, blockSize: r });
  return b * (hi - lo);
}

/** 因果/稀疏密度 = 实际打分对数 / 稠密对数。喂给 atoms.matmul 的 density。 */
export function causalDensity({
  phase, queryTokens, keyTokens, causal = true, batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const dense = queryTokens * keyTokens;
  return dense > 0
    ? scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens }) / dense
    : 0;
}


/**
 * F1 线性。aten: aten.mm（torch mm_flop = m·n·2k FLOPs → 此处 MACs）。
 * logicalShape = [out, in]（weight 逻辑形状；packed 存储形状由 W5 提取层换算）。
 */
export function linearCounts({ logicalShape, tokens, bytesPerElement, weightBytesPerElement, bias = false, expertFraction = 1, weightsShared = false }) {
  const [out, inDim] = logicalShape;
  return {
    matrix: tokens * out * inDim * expertFraction,
    vector: bias ? tokens * out : 0,
    sfu: 0,
    bytes: {
      // bias 也是要从 HBM 读的权重（out 个）。此前只记权重矩阵，与本模块自己的
      // 原子分解（下方 linearAtomSteps().decompose 的 add 原子带 weightElements: out）
      // 及 compulsoryBytes 口径不一致。
      // weightsShared：这次 GEMM 复用**别处已计过**的同一份权重（如 mHC 的
      // 最终 hc_post 复用最后一层的 hc_ffn_fn），算力照计、权重字节不重复计
      //（权重字节恒等式的口径是「该相位应读一遍」）。
      // weightBytesPerElement：权重的字节宽可以不同于激活（fp32 的 mHC 混合
      // 矩阵等，paramDtypes 登记）；未传则跟随激活字节宽。
      weights: weightsShared ? 0 : (out * inDim + (bias ? out : 0)) * (weightBytesPerElement ?? bytesPerElement),
      actIn: tokens * inDim * bytesPerElement,
      actOut: tokens * out * bytesPerElement,
    },
  };
}

/**
 * F2 选择集注意力。aten: aten.bmm ×2 + aten._softmax。
 * 覆盖全部打分式变体（GQA/MQA/MLA/QSA/块稀疏/SWA），差异全在参数：
 * - **相位（W3）**：打分对数走 scoredPairs —— prefill 因果三角 T(T+1)/2、
 *   decode 全长 S。此前两相位通吃 T·S，prefill 系统性高估约 2 倍。
 * - kvHeads：K/V 头数。MHA=heads；GQA=实际 KV 头数（流量随其缩小）；
 *   MQA/MLA=1（单 KV 头或共享 latent）。matrix 不随 kvHeads 变——
 *   每个 query head 都要做完整点积，只有 K/V 流量随 KV 头数缩小。
 * - MLA：headDim = kv_lora_rank + rope_dim（latent 打分宽度），valueDim = kv_lora_rank。
 * A2：softmax 融合单遍，scores 写+读各一次。
 * bytes：Q 读（heads）、K/V 读（kvHeads；decode 时即读 KV cache）、
 * 新算 K/V 写回 cache（kvHeads·T·(D+dv)：prefill 全量、decode 1 token）、
 * scores/probs 写+读（heads）、输出写。
 */
function kvReadKeyTokens({ phase, queryTokens, keyTokens, batch = 1, window = null, blockSize = 1 }) {
  const b = Math.max(1, Number(batch) || 1);
  if (phase === "decode") {
    return b * visibleKeysAtPosition(keyTokens, { window, blockSize });
  }
  const perSeqQuery = queryTokens / b;
  const effectiveWindow = Number.isFinite(window) && window > 0 ? window : null;
  const perSeqKeys = effectiveWindow != null
    ? Math.min(keyTokens, perSeqQuery + effectiveWindow - 1)
    : keyTokens;
  return b * perSeqKeys;
}

export function attentionCounts({
  heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads = heads, phase = "prefill", causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const q = heads * queryTokens * headDim;
  const k = kvHeads * readKeys * headDim;
  const v = kvHeads * readKeys * valueDim;
  const scores = heads * scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens });
  const context = heads * queryTokens * valueDim;
  const kvWrite = kvHeads * queryTokens * (headDim + valueDim);
  return {
    matrix: scores * (headDim + valueDim),
    // W5：4·scores = 1（QKᵀ/sqrt(d) 的缩放乘）+ 3（softmax 的减 max/累加/除）。
    // 此前只计 3，漏了 scale 段——融合分解恒等式实测 fused/decompose = 0.75。
    vector: 4 * scores,
    sfu: 2 * scores,
    bytes: {
      weights: 0,
      actIn: (q + k + v + 2 * scores) * bytesPerElement,
      actOut: (2 * scores + context + kvWrite) * bytesPerElement,
    },
  };
}

/**
 * F3 归一化。分解声明：mul / reduce / rsqrt / mul（无单一 aten 对应）。
 * weightOne = true 为 Gemma 风格（×(1+w)，多 TH 次加法）；
 * gated = true 为 gated RMSNorm（多一路 sigmoid 门乘）。
 */
export function rmsnormCounts({ tokens, hidden, bytesPerElement, weightOne = false, gated = false, weightWidth, affineBias = false }) {
  // 权重仍常驻，但该相位没有调用 norm kernel 时不能虚构一次权重读取。
  if (tokens <= 0) return { matrix: 0, vector: 0, sfu: 0,
    bytes: { weights: 0, actIn: 0, actOut: 0 } };
  const gate = gated ? hidden * tokens : 0;
  // 权重宽度默认 = 归一化宽度；**逐头**归一化（q_norm/k_norm/GDN 输出门）必须显式传
  // 最后一维，否则权重被放大 heads 倍（判据见 extractor 的 normWeightWidth 注释）。
  // affineBias = LayerNorm（有 bias，权重 2×宽度），RMSNorm 只有 scale。
  const weightElements = (weightWidth ?? hidden) * (affineBias ? 2 : 1);
  return {
    matrix: 0,
    // W5：均方求和是每组 hidden 个元素做 hidden-1 次加法，故整体 4·T·H - T
    // （x²、求和、缩放乘、乘 weight 四段，减去每 token 少的那一次加法）。
    vector: 4 * hidden * tokens - tokens + (weightOne ? hidden * tokens : 0) + gate,
    sfu: tokens + (gated ? 2 * hidden * tokens : 0),
    bytes: {
      weights: weightElements * bytesPerElement,
      actIn: (hidden * tokens + (gated ? hidden * tokens : 0)) * bytesPerElement,
      actOut: hidden * tokens * bytesPerElement,
    },
  };
}

/**
 * V4 fused compressor 的输出只在压缩块边界产生；norm/rope kernel 不能按原始
 * token 数计费。SGLang 的 c4/c128 kernel 明确以 ratio 对齐的 plan 输出
 * compressed state，再调用 fused_norm_rope_inplace。
 */
export function compressedOutputTokens({ batch = 1, sequence = 1, phase = "prefill", ratio = 1 }) {
  if (ratio <= 1) return batch * (phase === "decode" ? 1 : sequence);
  if (phase === "decode") return sequence % ratio === 0 ? batch : 0;
  return batch * Math.floor(sequence / ratio);
}

/** V4 window gate + weighted reduction. The fused kernel keeps intermediates
 * on chip, but the logical actions remain visible for the cost ledger. */
export function dsv4WindowReduceCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1, width = 1,
  overlap = false, bytesPerElement = 1,
}) {
  const outputsPerBatch = compressedOutputTokens({ batch: 1, sequence, phase, ratio });
  const outputs = batch * outputsPerBatch;
  // C4's overlap window is not full-width on the first emission of each
  // sequence: the previous-window Ca half is initialized to -inf and has
  // zero softmax mass until a prior window exists.  The pinned
  // DeepseekV4CSACompressor/Indexer forward materializes [2r] slots for
  // later windows but only [r] effective slots for the first one.
  const firstWindows = overlap
    ? (phase === "prefill"
      ? (outputsPerBatch > 0 ? batch : 0)
      : (outputsPerBatch > 0 && sequence === ratio ? batch : 0))
    : 0;
  const effectiveSlots = ratio * (outputs + (overlap ? outputs - firstWindows : 0));
  const logits = effectiveSlots * width;
  const reduced = outputs * width;
  return {
    matrix: 0,
    // softmax (3 flops/element), gate multiply, then weighted reduction.
    vector: 4 * logits + Math.max(logits - reduced, 0),
    sfu: 2 * logits,
    bytes: {
      weights: 0,
      actIn: (2 * logits) * bytesPerElement,
      actOut: reduced * bytesPerElement,
    },
  };
}

/** A learned V4 positional bias is read only when a compression window emits. */
export function dsv4PositionBiasCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1,
  weightBytesPerElement = 4, positionElements = 0,
}) {
  const emits = compressedOutputTokens({ batch, sequence, phase, ratio }) > 0;
  return { matrix: 0, vector: 0, sfu: 0,
    bytes: { weights: emits ? positionElements * weightBytesPerElement : 0, actIn: 0, actOut: 0 } };
}

/** V4 compression RoPE. The C4 indexer applies its compression RoPE to both
 * compressed keys and current queries; the outer compressor only has keys. */
export function dsv4CompressionRopeCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1,
  ropeDim = 1, query = false, bytesPerElement = 1,
}) {
  const compressed = compressedOutputTokens({ batch, sequence, phase, ratio });
  const queryTokens = query ? batch * (phase === "decode" ? 1 : sequence) : 0;
  const elements = (compressed + queryTokens) * ropeDim;
  return {
    matrix: 0,
    vector: 3 * elements,
    sfu: 0,
    bytes: { weights: 0, actIn: 2 * elements * bytesPerElement, actOut: elements * bytesPerElement },
  };
}

/**
 * F4 门控乘（sigmoid(G) ⊙ O）。gateProjection = true 时多一个 [W, H] 投影权重。
 */
export function gateCounts({
  tokens, width, gateWidth = width, bytesPerElement, gateProjection = false, gateProjectionInput = 0, inputCount = 1,
}) {
  const actInElements = inputCount === 2
    ? tokens * (width + gateWidth)
    : inputCount * tokens * width;
  return {
    matrix: 0,
    vector: tokens * width,
    sfu: 2 * tokens * gateWidth, // sigmoid = exp + rcp on the gate tensor before broadcast
    bytes: {
      weights: gateProjection ? gateProjectionInput * gateWidth * bytesPerElement : 0,
      actIn: (actInElements + (gateProjection ? tokens * gateProjectionInput : 0)) * bytesPerElement,
      actOut: tokens * width * bytesPerElement,
    },
  };
}

/** F5 逐元素激活（SwiGLU：SiLU(x)·y；vision_activation 同构，φ 由配置决定）。 */
export function swigluCounts({ tokens, intermediate, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 2 * tokens * intermediate,
    sfu: 2 * tokens * intermediate, // silu = sigmoid(2 SFU) + mul
    bytes: { weights: 0, actIn: 2 * tokens * intermediate * bytesPerElement, actOut: tokens * intermediate * bytesPerElement },
  };
}

/**
 * SiTU-GLU, K3 report Eq(12) and SituAndMul.forward.
 * gate: scale(1/beta), tanh, scale(beta), sigmoid(raw gate), multiply.
 * up: optionally scale(1/linear_beta), tanh, scale(linear_beta).
 * final multiply. Constants have precomputed reciprocals (A3), no weights.
 * FP32 elementwise intermediates stay internal in this fused estimate; the
 * boundary tensors retain the input dtype. No measured kernel speedup claimed.
 */
export function situGluCounts({ tokens, intermediate, bytesPerElement, linearBeta }) {
  const elements = tokens * intermediate;
  const cappedUp = linearBeta != null;
  return {
    matrix: 0,
    vector: elements * (cappedUp ? 6 : 4),
    sfu: elements * (cappedUp ? 4 : 3),
    bytes: { weights: 0, actIn: 2 * elements * bytesPerElement, actOut: elements * bytesPerElement },
  };
}

/** Official _apply_attn_res: depth-candidate normalization/scoring in FP32,
 * softmax over C, then [T,1,C] @ [T,C,H]. Parent bills execution; its real
 * norm/proj children own the two H-element weight vectors exactly once. */
export function attentionResidualCounts({ tokens, hidden, candidates, bytesPerElement, skipped = false }) {
  if (skipped) return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  if (!Number.isFinite(candidates) || candidates < 1) return null;
  return {
    matrix: tokens * candidates * hidden,
    vector: tokens * candidates * (5 * hidden + 3) + hidden,
    sfu: 3 * tokens * candidates,
    bytes: { weights: 2 * hidden * bytesPerElement,
      actIn: tokens * candidates * hidden * bytesPerElement,
      actOut: tokens * hidden * bytesPerElement },
  };
}

/**
 * Kimi-K3 reference implementation snapshot write:
 * `torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)`.
 *
 * The bank is a dense [tokens, snapshots, hidden] tensor.  A write reads the
 * previous bank plus the new prefix and writes the expanded bank.  This is
 * the reference-path traffic; allocator reuse or a backend-specific aliasing
 * optimization is deliberately outside this count.
 */
export function attentionResidualSnapshotCounts({
  tokens, hidden, snapshots, previousSnapshots = snapshots - 1, bytesPerElement,
}) {
  if (![tokens, hidden, snapshots, previousSnapshots, bytesPerElement].every(Number.isFinite)
    || tokens < 0 || hidden < 1 || snapshots < 1 || previousSnapshots < 0
    || snapshots !== previousSnapshots + 1) return null;
  const bankElements = tokens * hidden;
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: bankElements * (previousSnapshots + 1) * bytesPerElement,
      actOut: bankElements * snapshots * bytesPerElement,
    },
  };
}

/**
 * F6 旋转位置编码。A3：sin/cos 查表，sfu ≈ 0。每维对 4 乘 2 加 = 3 flop/元素。
 * `ropeDims` = **每 token 被旋转的元素总数**（跨全部 query 头与 kv 头求和，
 * 含 partial_rotary_factor），不是单头的 head_dim。
 * W5 修正两处不一致：
 *   (a) actOut 原为 2·T·ropeDims（把 q 与 k 当两个张量），而 vector 只按一个
 *       张量计 —— 现统一为「一个总量」，读 = 数据 + sin/cos 两份，写 = 数据一份；
 *   (b) 调用方原来传单头 head_dim，等于只算了一个头（见 extractor 的 rope case）。
 */
export function ropeCounts({ tokens, ropeDims, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 3 * tokens * ropeDims,
    sfu: 0,
    bytes: { weights: 0, actIn: 2 * tokens * ropeDims * bytesPerElement, actOut: tokens * ropeDims * bytesPerElement },
  };
}

/** F7a 因果短卷积旧规格（**仅 PLE 复合分解在用**）：含 SiLU（sigmoid=2 SFU + mul）。
 *  Qwen4Exp PLE 的 conv 支路按离线取证含 SiLU（modeling 未入库）；与 GDN 家族的
 *  causal_conv1d 叶（下函数）是不同算子的不同口径，非双源。 */
export function causalConvCounts({ tokens, channels, kernel, bytesPerElement }) {
  return {
    matrix: tokens * channels * kernel,
    vector: tokens * channels,
    sfu: 2 * tokens * channels, // silu = sigmoid(2 SFU) + mul
    bytes: { weights: channels * kernel * bytesPerElement, actIn: tokens * channels * bytesPerElement, actOut: tokens * channels * bytesPerElement },
  };
}

/**
 * F7a 因果短卷积（GDN/KDA 家族的 q/k/v 分支卷积）——运行时权威口径。
 *
 * P0 单源化：本函数此前是含 SiLU 的旧规格（vector=TC、sfu=2TC），与
 * extractor `causal_conv1d` case 的运行时实现构成双源（G2 双轨差）。
 * 统一为 extractor 口径（恒等式与 KV 对账锁定的版本）：
 * - vector/sfu = 0：conv 的 SiLU 不在本叶（归属后续激活路径）；
 * - weights = channels·kernel（卷积核权重读，P2 覆盖判据内）；
 * - decode 相位额外读写 conv state（kernel−1 个历史 token 的通道值，
 *   W3-⑥ 补齐；prefill 的窗口在片上滑动不落 HBM）。
 */
export function causalShortConvCounts({ tokens, channels, kernel, bytesPerElement, phase = "prefill", includeWeights = true, includeConvState }) {
  const convStateElements = (includeConvState ?? phase === "decode") ? channels * Math.max(kernel - 1, 0) : 0;
  return {
    matrix: tokens * channels * kernel,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: includeWeights ? channels * kernel * bytesPerElement : 0,
      actIn: (tokens * channels + convStateElements) * bytesPerElement,
      actOut: (tokens * channels + convStateElements) * bytesPerElement,
    },
  };
}

/**
 * mHC 的 comb/Sinkhorn 段（DeepSeek V4，2026-09-09 kernel 取证后落词汇）。
 * hc_{attn,ffn}_scale[2] 分支在 pre kernel 内对 hc_mult×hc_mult 的 comb tile
 * 逐 token 计算：logits-softmax + (iterations-1) 轮行/列归一化（每轮两方向
 * 各一次除法遍 + 归一化求和）。出处：vLLM deepseek_v4 tilelang_kernels.py@92-142
 * （scale 分支选择）与 torch.py@62-98（comb/softmax/Sinkhorn fp32 全程）；
 * hc_sinkhorn_iters=20 时每 token ≈16 exp + 640 div + ~750 reduce/add，
 * 全部发生在 4×4 寄存器驻留 tile 上，相对 24×hc_dim 的 GEMM 可忽略但非零。
 * exp/div/reduce 分别由 softmax/div/add 原子承载。
 */
export function sinkhornCounts({ tokens, streams, iterations, bytesPerElement }) {
  const comb = tokens * streams * streams;
  const rounds = Math.max(iterations - 1, 0);
  const soft = softmaxCounts({ elements: comb, bytesPerElement });
  const divOnce = { matrix: 0, vector: 0, sfu: comb, bytes: { weights: 0, actIn: 2 * comb * bytesPerElement, actOut: comb * bytesPerElement } };
  const addOnce = { matrix: 0, vector: comb, sfu: 0, bytes: { weights: 0, actIn: 2 * comb * bytesPerElement, actOut: comb * bytesPerElement } };
  let vector = soft.vector + rounds * 2 * addOnce.vector;
  let sfu = soft.sfu + rounds * 2 * divOnce.sfu;
  let actIn = soft.bytes.actIn + rounds * 2 * (divOnce.bytes.actIn + addOnce.bytes.actIn);
  let actOut = soft.bytes.actOut + rounds * 2 * (divOnce.bytes.actOut + addOnce.bytes.actOut);
  return { matrix: 0, vector, sfu, bytes: { weights: 0, actIn, actOut } };
}

/**
 * F7b 线性注意力递推状态（覆盖全部 linearAttentionMode 变体：
 * generic=plain 外积；其余 gated-delta 3 段）。
 * keyDim/valueDim 为**每头**维度；heads 显式给出（state = heads·dk·dv，
 * 多头下 state 流量是主导项，必须显式）。
 * plain：S_t = decay⊙S + k^Tv（外积），o_t = q_t S_t
 *   → matrix = 2T·heads·dk·dv（外积 + query）。
 * delta（gated delta rule，数学修正 2026-09-07：S_{t-1}k_t 是 matvec，
 *   属矩阵 MACs 而非 vector——修正 cost_counts.md 的规格）
 *   → matrix = 3T·heads·dk·dv（外积 + delta matvec + query）。
 * 执行形态假设：按 per-token 递推计；chunked 实现总量等价（仅流量分布不同）。
 * **bytes 由递推状态主导：每 token 状态读+写 2·heads·dk·dv·b。**
 */
export function linearAttentionStateCounts({ tokens, heads = 1, keyDim, valueDim, bytesPerElement, delta = false, stateSteps = undefined }) {
  const state = heads * keyDim * valueDim;
  // W5：递推段的 vector/sfu 与原子分解对齐 —— 外积 / delta matvec / query 三段
  // 都是 matmul（已在 matrix 里），vector 只剩 decay 的逐元素乘、sfu 只剩每步
  // 每头的 exp（delta 另加 beta 的 sigmoid）。次数按 stateSteps（chunked 实现
  // 每块与状态交互一次；不传则退回 per-token 下界，A6）。
  const steps = stateSteps ?? tokens;
  return {
    matrix: (delta ? 3 : 2) * tokens * state,
    vector: steps * state,
    sfu: steps * heads * (delta ? 3 : 1),
    bytes: {
      weights: 0,
      actIn: 2 * steps * state * bytesPerElement,
      actOut: steps * state * bytesPerElement,
    },
  };
}

/**
 * F8 MoE 路由与分发。aten: aten.topk。
 * combine 的加权合并（y = Σ w_e y_e）按诚实数学计 vector = 2·TkH
 * （乘 + 累加；规格文档同步修正）。
 */
export function topkCounts({ tokens, experts, topk, bytesPerElement, normTopkProb = true }) {
  return {
    matrix: 0,
    // W5：T·E 是 top-k 扫描；normTopkProb 时另有权重求和 T·(k-1) 次加法，
    // 除法计 sfu。此前漏了求和段（分解恒等式实测 fused/decompose = 0.9734）。
    vector: tokens * experts + (normTopkProb ? tokens * Math.max(topk - 1, 0) : 0),
    sfu: normTopkProb ? tokens * topk : 0,
    // aten.topk 写出 (values, indices)：values 按激活宽、indices 按 int32。
    // 分解链 reduce_sum 读的就是这份 values。
    bytes: { weights: 0, actIn: tokens * experts * bytesPerElement, actOut: tokens * topk * (bytesPerElement + 4) },
  };
}

export function moeDispatchCounts({ tokens, hidden, topk, bytesPerElement }) {
  return {
    matrix: 0, vector: 0, sfu: 0,
    bytes: { weights: 0, actIn: tokens * hidden * bytesPerElement, actOut: tokens * topk * hidden * bytesPerElement },
  };
}

export function moeCombineCounts({ tokens, hidden, topk, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 2 * tokens * topk * hidden,
    sfu: 0,
    bytes: { weights: 0, actIn: (tokens * topk * hidden + tokens * topk) * bytesPerElement, actOut: tokens * hidden * bytesPerElement },
  };
}

/**
 * MoE 路由专家的融合前馈（fused_moe_mlp 叶）：gate/up/down 三段 GEMM 与 SwiGLU
 * 激活在一个叶内计数 —— 对标 vLLM FusedMoE（model_executor/layers/fused_moe/
 * 打包 w13/w2）与 SGLang fused_moe 的专家内核。N2-4 W-A 前该语义挂在纯激活的
 * swiglu id 下（身份过载；QSA/DSA/MSA 同例不共用条目）。
 * matrix = T·k·3·EH·EI；权重读被触达的专家数 = min(k·T, E)：
 *   - prefill 大 T（k·T >= E）→ 全部 E 份权重都要读一遍
 *   - decode T=1 → 只读 k 份
 * 形式上与相位无关，相位差异由 tokens 自然涌现（这是「T=1 自然涌现」
 * 真正成立的情形）。每专家 3 段 GEMM，各 EH x EI。激活段走 F5 共享实现。
 */
export function fusedMoeMlpCounts({ tokens, topk, experts, expertHidden, expertIntermediate, bytesPerElement, activation: activationId, linearBeta }) {
  const activationCounts = activationId === "situ" ? situGluCounts : swigluCounts;
  const activation = activationCounts({ tokens: tokens * topk, intermediate: expertIntermediate, bytesPerElement, linearBeta });
  const touchedExperts = experts > 0 ? Math.min(topk * tokens, experts) : topk;
  return {
    matrix: tokens * 3 * expertHidden * expertIntermediate * topk,
    vector: activation.vector,
    sfu: activation.sfu,
    bytes: {
      weights: 3 * touchedExperts * expertHidden * expertIntermediate * bytesPerElement,
      actIn: activation.bytes.actIn,
      actOut: activation.bytes.actOut,
    },
  };
}

/**
 * 逐元素加。与 add 原子逐位同构（scratch 证明 120/120 组全字段 Object.is 相等；
 * 护栏 __tests__/countsAtomsConsistency.test.js 固化为永久法则）→ 直接委托，
 * 公式单处化，防抄写漂移（M11.5 子项 3）。
 */
export function addCounts({ tokens, hidden, bytesPerElement }) {
  return add({ elements: tokens * hidden, bytesPerElement });
}

/**
 * Engram 匹配门控写回（DeepSeek V4.1 model.py Engram.forward）。
 * 输入 h [T, hc, dim]、key [T, hc, dim]、value [T, dim]，逐 (token, hc copy) 在
 * dim 上做归一化点积 → signed-sqrt → sigmoid 门 → h + gate·value。无 GEMM。
 * 分解：h²/key² 各 2·wide（平方+归约）、(h·w·key) 3·wide（两次逐元素乘+归约）、
 * 门控写回 2·wide（gate·value + add）≈ 9·wide vector；SFU = 2 rsqrt + sqrt +
 * sigmoid(2) ≈ 5·cells（A5）。q_weight/k_weight 各 [hc, dim] 权重读一遍。
 */
export function engramGateCounts({ tokens, hc = 1, hidden, bytesPerElement }) {
  const cells = tokens * hc;
  const wide = cells * hidden;
  return {
    matrix: 0,
    vector: 9 * wide,
    sfu: 5 * cells,
    bytes: {
      weights: 2 * hc * hidden * bytesPerElement,
      actIn: (2 * wide + tokens * hidden) * bytesPerElement,
      actOut: wide * bytesPerElement,
    },
  };
}

/**
 * Loop region gate: x_{k+1} = x_k + sigmoid(W x_k + b) * (z_k - x_k),
 * with W [1, H] and scalar bias b [1]. Combines the scalar linear projection,
 * sigmoid activation (2 SFU), and elementwise residual interpolation.
 */
export function loopRegionGateCounts({ tokens, hidden, bytesPerElement }) {
  return {
    matrix: tokens * hidden,
    vector: tokens * (1 + 3 * hidden),
    sfu: 2 * tokens,
    bytes: {
      weights: (hidden + 1) * bytesPerElement,
      actIn: 2 * tokens * hidden * bytesPerElement,
      actOut: tokens * hidden * bytesPerElement,
    },
  };
}

/**
 * Two-bank online log-sum-exp attention merge:
 * m = max(lse1, lse2); w1 = exp(lse1 - m); w2 = exp(lse2 - m);
 * O = (w1 * O1 + w2 * O2) / (w1 + w2).
 */
export function lseMergeCounts({ tokens, heads = 1, valueDim = 1, bytesPerElement }) {
  const cells = tokens * heads;
  const width = heads * valueDim;
  const lseBytes = 4; // fp32 LSE statistics per head
  return {
    matrix: 0,
    vector: 4 * cells + 3 * tokens * width,
    sfu: 3 * cells,
    bytes: {
      weights: 0,
      actIn: 2 * tokens * width * bytesPerElement + 2 * cells * lseBytes,
      actOut: tokens * width * bytesPerElement + cells * lseBytes,
    },
  };
}

/** dsv4 hash 路由：纯查表。tableRows = 哈希表条目数（按参数计 weights）。 */
// Hash 路由（DeepSeek V4 tid2eid 静态查表）。2026-09-09 分类裁决：
// tid2eid 是 **buffer 不是参数**（NVIDIA Megatron-Bridge 文档明文 "Buffers are
// not parameters"；MaxText 同；出处 = Hash Layers, Roller et al. 2021）——
// 所以 bytes.weights = 0（与 embedding 表同待遇：不进权重字节恒等式），
// 流量按 gather 的真实拷贝计：每 token 读 topk 个专家 id、写 topk 个。
// 表本身的常驻容量（vocab·k·4B int32）由叶 buffer_elements / bufferBytesFromGraph 计入显存。
// 流量与 gather 原子逐位同构（scratch 证明 100/100 组：读=写=tokens·topk）
// → 直接委托（M11.5 子项 3）。
export function hashRouteCounts({ tokens, topk, bytesPerElement }) {
  return gather({ rows: tokens, width: topk, bytesPerElement });
}

/** 独立 softmax 算子（融合注意力条目用 F2 内含版，这个给独立节点）。A2：单遍。
 *  与 softmax 原子逐位同构（scratch 证明 28/28 组）→ 直接委托（M11.5 子项 3）。 */
export function softmaxCounts({ elements, bytesPerElement }) {
  return softmax({ elements, bytesPerElement });
}

/**
 * F9 重排。A1：split/view 类零流量（fused projection 拆分是视图）。
 * vision_merge 的 permute 是真拷贝（copy=true）。
 */
export function rearrangeCounts({ copy = false, inElements, outElements, bytesPerElement } = {}) {
  if (!copy) return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  return {
    matrix: 0, vector: 0, sfu: 0,
    bytes: { weights: 0, actIn: inElements * bytesPerElement, actOut: outElements * bytesPerElement },
  };
}

/** 文本 embedding gather：每 token 读一行 hidden、写一行 hidden；无 MAC、不读权重矩阵。 */
export function embedGatherCounts({ tokens, hidden, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: 0, actIn: tokens * hidden * bytesPerElement, actOut: tokens * hidden * bytesPerElement },
  };
}

/**
 * F1b 多模态融合。融合本身没有 GEMM 或参数，但会读取文本 embedding
 * 与投影后的视觉特征，并写回 post-fusion language sequence。
 *
 * 视觉 token 数、视觉输出宽度和文本 sequence 都来自当前 workload/config，
 * 因此这里不再把视觉模型的 prefill 搬运量留成 unknown。原始图像像素的
 * decode 外部输入不属于 fusion 节点；视觉塔的 patch embedding 已单独计价。
 */
export function multimodalFusionCounts({
  batch = 1,
  sequence = 1,
  visionTokens = 1,
  hidden,
  visionHidden = hidden,
  bytesPerElement,
  phase = "prefill",
} = {}) {
  if (phase === "decode") {
    return {
      matrix: 0, vector: 0, sfu: 0,
      bytes: { weights: 0, actIn: 0, actOut: 0 },
    };
  }
  if (![batch, sequence, visionTokens, hidden, visionHidden, bytesPerElement]
    .every(value => Number.isFinite(value) && value > 0)) return null;
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: batch * (sequence * hidden + visionTokens * visionHidden) * bytesPerElement,
      actOut: batch * sequence * hidden * bytesPerElement,
    },
  };
}

/**
 * 分解链上的 scores / context 叶（operator_id=matmul）。
 * 融合核走 attentionCounts / sdpaAttentionCounts；本函数按叶切分，并单列 kvRead
 *（GQA/MQA/MLA 读宽、latent 共享防双计）。
 */
export function matmulPartCounts({
  part, heads = 1, queryTokens = 1, keyTokens = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, kReadWidth, vReadWidth, latentShared = false, phase = "prefill", causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kReadWidth ??= headDim;
  vReadWidth ??= valueDim;
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const pairs = heads * scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens });
  if (part === "scores") {
    const kvRead = readKeys * kvHeads * kReadWidth * bytesPerElement;
    return {
      matrix: pairs * headDim,
      vector: 0,
      sfu: 0,
      bytes: {
        weights: 0,
        actIn: (queryTokens * heads * headDim + readKeys * kvHeads * kReadWidth) * bytesPerElement,
        actOut: pairs * bytesPerElement,
        kvRead,
      },
    };
  }
  if (part === "context") {
    const vRead = latentShared ? 0 : readKeys * kvHeads * vReadWidth;
    return {
      matrix: pairs * valueDim,
      vector: 0,
      sfu: 0,
      bytes: {
        weights: 0,
        actIn: (pairs + vRead) * bytesPerElement,
        actOut: queryTokens * heads * valueDim * bytesPerElement,
        kvRead: vRead * bytesPerElement,
      },
    };
  }
  return attentionCounts({
    heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads, phase, causal,
    batch, window, blockSize, prefixTokens,
  });
}

/**
 * SDPA 融合核：matrix/vector/sfu 走 F2 attentionCounts；bytes 按核边界改写
 *（scores 不落 HBM；MLA latent 共享时 K/V 读宽取一份、无 kvWrite）。
 */
export function sdpaAttentionCounts({
  heads = 1, queryTokens = 1, keyTokens = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, phase = "prefill", kReadWidth, vReadWidth, latentShared = false, causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kReadWidth ??= headDim;
  vReadWidth ??= valueDim;
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const fused = attentionCounts({
    heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads, phase, causal,
    batch, window, blockSize, prefixTokens,
  });
  const q = heads * queryTokens * headDim;
  const kRead = kvHeads * readKeys * kReadWidth;
  const vRead = latentShared ? 0 : kvHeads * readKeys * vReadWidth;
  const context = heads * queryTokens * valueDim;
  const kvWrite = latentShared ? 0 : kvHeads * queryTokens * (headDim + valueDim);
  fused.bytes = {
    weights: 0,
    actIn: (q + kRead + vRead) * bytesPerElement,
    actOut: (context + kvWrite) * bytesPerElement,
    kvRead: (kRead + vRead) * bytesPerElement,
  };
  return fused;
}

/**
 * QSA / DSA / DSV4 C4 稀疏主注意力叶。
 * vector/sfu = 0（稀疏模板无独立 softmax 叶的 4·scores 记 bytes 中间量，不进 vector）；
 * latent 共享时 K/V 读宽取 max；C4 另加滑窗。
 */
export function sparseLeafAttentionCounts({
  heads = 1, tokens = 1, selected = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, kWidth, vWidth, latentRead = false, kvWrite = 0, dsv4Window = 0, phase = "prefill",
  scorePairs, indexElements = tokens * selected, indexBytes = bytesPerElement, kvReadBatch,
  batch = 1, keyTokens, budget, blockSize = 1, pool, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kWidth ??= headDim;
  vWidth ??= valueDim;
  const effectiveBatch = kvReadBatch ?? batch;
  const effectiveBlockSize = pool ?? blockSize ?? 1;
  const scores = heads * (scorePairs ?? scoredPairs({
    phase,
    queryTokens: tokens,
    keyTokens: keyTokens ?? selected,
    batch,
    window: budget ?? selected,
    blockSize: effectiveBlockSize,
    prefixTokens,
  }));
  const context = tokens * heads * valueDim;
  const kvSpan = latentRead ? Math.max(kWidth, vWidth) : kWidth + vWidth;
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (tokens * heads * headDim
        + effectiveBatch * kvHeads * selected * kvSpan
        + dsv4Window
        + 2 * scores) * bytesPerElement + indexElements * indexBytes,
      actOut: (2 * scores + context + kvWrite + dsv4Window) * bytesPerElement,
      kvRead: (effectiveBatch * kvHeads * selected * kvSpan + dsv4Window) * bytesPerElement,
    },
  };
}

/** MiniMax 块稀疏 GQA：选中块 + cache 写回（融合核内，dense 侧由 k/v_proj 计）。 */
export function minimaxSparseAttentionCounts({
  heads = 1, tokens = 1, selected = 1, headDim = 1, valueDim = 1, bytesPerElement = 1, kvHeads, phase = "prefill",
  batch = 1, keyTokens, budget, prefixTokens = null,
}) {
  kvHeads ??= heads;
  const scores = heads * scoredPairs({
    phase,
    queryTokens: tokens,
    keyTokens: keyTokens ?? selected,
    batch,
    window: budget ?? selected,
    prefixTokens,
  });
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * tokens * headDim
        + batch * kvHeads * selected * (headDim + valueDim)
        + 2 * scores) * bytesPerElement,
      actOut: (2 * scores
        + heads * tokens * valueDim
        + kvHeads * tokens * (headDim + valueDim)) * bytesPerElement,
      kvRead: batch * kvHeads * selected * (headDim + valueDim) * bytesPerElement,
    },
  };
}

/** DSV4 主注意力可见 key 数（SWA / C4 / C128）。T4 期望侧与叶 counts 共用。 */
export function dsv4VisibleKeys({ sequence, phase = "prefill", ratio = 0, slidingWindow, indexerBudget }) {
  const available = phase === "decode" ? 1 : sequence;
  if (ratio === 0) return Math.min(available, slidingWindow || available);
  if (ratio === 4) {
    return Math.min(Math.ceil(available / ratio) + (slidingWindow || 0), indexerBudget || available);
  }
  return Math.ceil(available / Math.max(ratio, 1));
}

/** DeepSeek V4 sliding-window MQA（compress_ratio=0）。 */
export function dsv4SwaAttentionCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 0, slidingWindow,
  heads = 1, headDim = 1, valueDim = 1, kvHeads = 1, bytesPerElement = 1, prefixTokens = null,
}) {
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  const effectiveSeq = prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : sequence) : sequence;
  const keyTokens = dsv4VisibleKeys({ sequence: effectiveSeq, ratio, slidingWindow });
  const scores = heads * scoredPairs({
    phase,
    queryTokens,
    keyTokens: effectiveSeq,
    batch,
    window: slidingWindow || null,
    prefixTokens,
  });
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * queryTokens * headDim + batch * kvHeads * keyTokens * headDim + 2 * scores) * bytesPerElement,
      actOut: (2 * scores + heads * queryTokens * valueDim + kvHeads * queryTokens * headDim) * bytesPerElement,
      kvRead: batch * kvHeads * keyTokens * headDim * bytesPerElement,
    },
  };
}

/**
 * DeepSeek V4 compressed MLA（compress_ratio=128）。
 * matrix 按压缩可见长度（decode available=1）；bytes 另加未压缩滑窗混合读；
 * 压缩态写入归 compressor 叶，本叶无 kvWrite。
 */
export function dsv4CompressedAttentionCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 0, slidingWindow, indexerBudget,
  heads = 1, headDim = 1, valueDim = 1, kvHeads = 1, bytesPerElement = 1, windowTokens,
}) {
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  const visible = dsv4VisibleKeys({ sequence, phase, ratio, slidingWindow, indexerBudget });
  const keyTokens = dsv4VisibleKeys({ sequence, ratio, slidingWindow });
  const scores = heads * queryTokens * keyTokens;
  const window = windowTokens ?? Math.min(sequence, slidingWindow || 128);
  return {
    matrix: queryTokens * heads * visible * (headDim + headDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * queryTokens * headDim + 2 * kvHeads * keyTokens * headDim + kvHeads * window * headDim + 2 * scores) * bytesPerElement,
      actOut: (2 * scores + heads * queryTokens * valueDim + kvHeads * queryTokens * headDim) * bytesPerElement,
      kvRead: (2 * kvHeads * keyTokens * headDim + kvHeads * window * headDim) * bytesPerElement,
    },
  };
}

/** 业界 chunked linear attention 默认块长（A6）。 */
export const LINEAR_ATTENTION_CHUNK = 64;

/**
 * GDN/KDA 递推状态运行时口径（与 linearAttentionStateCounts 的 F7b 下界不同）：
 * - matrix 按 per-token 递推（generic 外积 vs gated-delta 3 段）；
 * - 状态读写按 chunked steps（prefill ⌈T/64⌉、decode 每 batch 一次）；
 * - 含 conv 环形历史 + dt_bias/A_log（gdn_decay fp32）。
 */
export function gatedDeltaStateCounts({
  batch = 1, sequence = 1, phase = "prefill", bytesPerElement,
  keyHeads = 0, valueHeads = 0, keyDim = 0, valueDim = 0,
  convKernelSize = 0, generic = false, gdnScalars, stateBytesPerSequence,
}) {
  const kernel = Math.max(0, (convKernelSize || 1) - 1);
  const convElements = keyHeads * keyDim * 2 + valueHeads * valueDim;
  const recurrentElements = valueHeads * valueDim * keyDim;
  const stateBytes = stateBytesPerSequence ?? (convElements * kernel + recurrentElements) * bytesPerElement;
  const steps = phase === "decode"
    ? Math.max(batch, 1)
    : Math.ceil(Math.max(sequence, 1) / LINEAR_ATTENTION_CHUNK);
  const recurrentState = (valueHeads || keyHeads || 1) * (keyDim || 0) * (valueDim || 0);
  const heads = valueHeads || keyHeads || 1;
  const scalars = gdnScalars ?? 2 * heads;
  const stateUpdate = generic
    ? keyHeads * valueHeads * keyDim * valueDim
    : 3 * valueHeads * valueDim * keyDim;
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  return {
    matrix: queryTokens * stateUpdate,
    vector: steps * recurrentState,
    sfu: steps * heads * 3,
    bytes: {
      weights: scalars * paramBytes("gdn_decay"),
      actIn: stateBytes * steps,
      actOut: stateBytes * steps,
    },
  };
}

// ---------------------------------------------------------------------------
// 共享 bytes 助手（M11.5 子项 3）：linear / rmsnorm 的原子分解、驻留中间量与
// compulsory 下界的**单处实现**。这六个片段原先住在 modules.js（linearDecompose
// 等私有函数），与本文件的 F1/F3 闭式公式互为镜像 —— 改一边另一边就悄悄漂移。
// 现在模块层（modules.js）统一消费下方导出；函数体为纯搬运，逐字节未改。
// ---------------------------------------------------------------------------

/** linear 的原子分解（p: {tokens, inDim, out, b, bias, expertFraction, weightBytesPerElement}）。 */
function linearDecompose(p) {
  return [
    { atom: "matmul", args: { batch: 1, m: p.tokens * (p.expertFraction ?? 1), k: p.inDim, n: p.out, bytesPerElement: p.b, weightBytesPerElement: p.weightBytesPerElement, rhs: "weight", outElements: p.tokens * p.out } },
    ...(p.bias ? [{ atom: "add", args: { elements: p.tokens * p.out, bytesPerElement: p.b, weightElements: p.out } }] : []),
  ];
}
function linearResident(p) {
  return p.bias ? [{ name: "GEMM 输出在 epilogue 内加 bias", elements: p.tokens * p.out }] : [];
}
function linearCompulsory(p) {
  return (p.tokens * p.inDim + p.tokens * p.out) * p.b + (p.out * p.inDim + (p.bias ? p.out : 0)) * p.b;
}

/** rmsnorm 的原子分解（p: {tokens, hidden, b, weightOne, gated}）。 */
function rmsnormDecompose(p) {
  const e = p.tokens * p.hidden;
  return [
    { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    { atom: "reduce_sum", args: { elements: e, groups: p.tokens, bytesPerElement: p.b } },
    { atom: "rsqrt", args: { elements: p.tokens, bytesPerElement: p.b } },
    { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    { atom: "mul", args: { elements: e, bytesPerElement: p.b, weightElements: p.hidden } },
    ...(p.weightOne ? [{ atom: "add", args: { elements: e, bytesPerElement: p.b } }] : []),
    ...(p.gated ? [
      { atom: "sigmoid", args: { elements: e, bytesPerElement: p.b } },
      { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    ] : []),
  ];
}
function rmsnormResident(p) {
  const e = p.tokens * p.hidden;
  return [
    { name: "x 的平方", elements: e },
    { name: "均方和", elements: p.tokens },
    { name: "rstd", elements: p.tokens },
    { name: "x·rstd", elements: e },
    ...(p.weightOne ? [{ name: "(1+w) 缩放中间态", elements: e }] : []),
    ...(p.gated ? [{ name: "sigmoid(gate)", elements: e }] : []),
  ];
}
function rmsnormCompulsory(p) {
  return (2 * p.tokens * p.hidden + (p.gated ? p.tokens * p.hidden : 0)) * p.b + p.hidden * p.b;
}

/**
 * linear 三件套入口：{ decompose, resident, compulsory }。
 * modules.js 的 linear 与复合模块（mla_query_compress / mla_kv_compress /
 * hyper_connection / ple / mhc_pre / mhc_fused_post_pre）统一走这里，不再各自
 * 持有片段拷贝。调用方形状注意：mhc 的 base/scale 投影传 tokens: 0、b: 4，
 * mhc_fn 传 weightBytesPerElement: 4（分解据此把权重操作数按 fp32 计）。
 */
export function linearAtomSteps(p) {
  return { decompose: linearDecompose(p), resident: linearResident(p), compulsory: linearCompulsory(p) };
}

/**
 * rmsnorm 三件套入口：{ decompose, resident, compulsory }。
 * p: {tokens, hidden, b, weightOne, gated, weightWidth, affineBias} —— 其中
 * weightWidth / affineBias 是与 rmsnormCounts 对齐的签名占位：当前分解/驻留/
 * 下界不消费（与搬运前的 modules.js 片段行为一致），现有调用方也未传。
 */
export function rmsnormAtomSteps(p) {
  return { decompose: rmsnormDecompose(p), resident: rmsnormResident(p), compulsory: rmsnormCompulsory(p) };
}
