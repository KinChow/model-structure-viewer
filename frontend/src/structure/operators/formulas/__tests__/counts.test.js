// golden per-op 用例：手算期望值（照 PyTorch test_flop_counter 风格）。
// 期望值独立于实现手算而来；发现不一致时先查数学，不得改期望值迁就实现。
import assert from "node:assert/strict";
import test from "node:test";
import { formulaForOperator, FORMULAS } from "../index.js";
import {
  linearCounts, attentionCounts, rmsnormCounts, gateCounts, swigluCounts,
  ropeCounts, causalConvCounts, linearAttentionStateCounts, topkCounts,
  moeDispatchCounts, moeCombineCounts, addCounts, hashRouteCounts,
  rearrangeCounts, softmaxCounts, scoredPairs, causalDensity, fusedMoeMlpCounts,
  visibleKeysAtPosition, loopRegionGateCounts, lseMergeCounts,
  dsv4VisibleKeys, dsv4WindowReduceCounts, embedGatherCounts, multimodalFusionCounts,
} from "../counts.js";

const B = 2; // bf16 每元素 2 字节

test("F1 linear：T·out·in MACs，权重整表读一遍", () => {
  const c = linearCounts({ logicalShape: [8, 4], tokens: 3, bytesPerElement: B, bias: true });
  assert.equal(c.matrix, 3 * 8 * 4);
  assert.equal(c.vector, 3 * 8); // bias 加法
  assert.equal(c.sfu, 0);
  // bias 也是权重（out 个），与本模块的原子分解（add 原子带 weightElements: out）
  // 和 compulsoryBytes 同口径。2026-09-09 补齐前只记权重矩阵。
  assert.equal(c.bytes.weights, (8 * 4 + 8) * B);
  assert.equal(c.bytes.actIn, 3 * 4 * B);
  assert.equal(c.bytes.actOut, 3 * 8 * B);
});

test("F2 选择集注意力：两组 bmm + softmax（A2 单遍）+ KV cache 写", () => {
  const c = attentionCounts({ heads: 2, queryTokens: 4, keyTokens: 8, headDim: 16, valueDim: 16, bytesPerElement: B });
  // W3 因果口径手算：T=4、S=8，前缀 4 个 key 全可见（4·4=16）+ 新 4 个因果
  // （1+2+3+4=10）= 26 对/头；scores = heads·26 = 52。
  const scores = 2 * 26;
  assert.equal(scores, 52);
  assert.equal(c.matrix, scores * (16 + 16)); // scores bmm + context bmm
  // W5：4·scores = scale(1) + softmax(3)
  assert.equal(c.vector, 4 * scores);
  assert.equal(c.sfu, 2 * scores);
  const q = 2 * 4 * 16, k = 2 * 8 * 16, v = 2 * 8 * 16;
  assert.equal(c.bytes.actIn, (q + k + v + 2 * scores) * B); // Q/K/V 各一遍 + scores 写读
  // actOut：scores + probs 写读 + 输出 + 新算 K/V 写回 cache（T 个 token，非 S）
  assert.equal(c.bytes.actOut, (2 * scores + 2 * 4 * 16 + 2 * 4 * 32) * B);
});

test("F2 GQA/MQA：matrix 不随 kvHeads 变，K/V 流量随 kvHeads 缩小", () => {
  // 32 query 头、8 KV 头（GQA）：K/V 读/写是 MHA 的 1/4
  const scores = 32 * 26; // 同上：T=4、S=8 → 26 对/头
  const mha = attentionCounts({ heads: 32, queryTokens: 4, keyTokens: 8, headDim: 16, valueDim: 16, bytesPerElement: B });
  const gqa = attentionCounts({ heads: 32, queryTokens: 4, keyTokens: 8, headDim: 16, valueDim: 16, bytesPerElement: B, kvHeads: 8 });
  assert.equal(gqa.matrix, mha.matrix); // 每个 query head 都要做完整点积
  const nonKv = (32 * 4 * 16 + 2 * scores) * B; // Q 读 + scores 写读
  const kvBytesMha = mha.bytes.actIn - nonKv;
  const kvBytesGqa = gqa.bytes.actIn - nonKv;
  assert.equal(kvBytesGqa * 4, kvBytesMha);
  // MQA：kvHeads=1
  const mqa = attentionCounts({ heads: 32, queryTokens: 4, keyTokens: 8, headDim: 16, valueDim: 16, bytesPerElement: B, kvHeads: 1 });
  assert.equal(mqa.bytes.actIn - nonKv, kvBytesMha / 32);
});

test("F2 MLA：共享 latent → kvHeads=1，打分宽度 = latent + rope，V 宽 = latent", () => {
  // DeepSeek MLA 典型值：kv_lora_rank=512, rope=64
  const scores = 128 * 26; // T=4、S=8 因果口径
  const c = attentionCounts({ heads: 128, queryTokens: 4, keyTokens: 8, headDim: 512 + 64, valueDim: 512, bytesPerElement: B, kvHeads: 1 });
  assert.equal(c.matrix, scores * (576 + 512));
  const kvShared = (8 * 576 + 8 * 512) * B;
  assert.equal(c.bytes.actIn - (128 * 4 * 576 + 2 * scores) * B, kvShared);
});

test("F2 prefill vs decode：因果三角 vs 全长，decode 的 K/V 读即读 cache", () => {
  const heads = 8, headDim = 128, valueDim = 128, S = 4096;
  // prefill：T=S=4096，因果对数 = Σ_{t=1..4096} t = 4096·4097/2 = 8,390,656
  const prefillPairs = (S * (S + 1)) / 2;
  assert.equal(prefillPairs, 8390656);
  const prefill = attentionCounts({ heads, queryTokens: S, keyTokens: S, headDim, valueDim, bytesPerElement: B, phase: "prefill" });
  // decode：T=1，S=4096（全部 cached K/V）
  const decode = attentionCounts({ heads, queryTokens: 1, keyTokens: S, headDim, valueDim, bytesPerElement: B, phase: "decode" });
  assert.equal(prefill.matrix, heads * prefillPairs * (headDim + valueDim));
  assert.equal(decode.matrix, heads * S * (headDim + valueDim));
  // 两相位比值 = (S+1)/2，不是 S —— 因果减半是 W3 的核心口径修正
  assert.equal(prefill.matrix / decode.matrix, (S + 1) / 2);
  // decode actIn 的 K/V 部分 = 读整个 KV cache（S 个 token）
  const kvRead = heads * S * (headDim + valueDim) * B;
  assert.equal(decode.bytes.actIn - (heads * 1 * headDim + 2 * heads * S) * B, kvRead);
  // decode 写回 cache 只有当前 1 个 token 的 K/V
  const kvWritePerToken = heads * 1 * (headDim + valueDim) * B;
  const decodeIntermediate = (2 * heads * S + heads * 1 * valueDim) * B;
  assert.equal(decode.bytes.actOut - decodeIntermediate, kvWritePerToken);
  // prefill 写回全量 cache
  const prefillKvWrite = heads * S * (headDim + valueDim) * B;
  const prefillIntermediate = (2 * heads * prefillPairs + heads * S * valueDim) * B;
  assert.equal(prefill.bytes.actOut - prefillIntermediate, prefillKvWrite);
});

test("embedding gather：无 MAC，行拷贝 T·H，不扫全表", () => {
  const c = embedGatherCounts({ tokens: 3, hidden: 8, bytesPerElement: B });
  assert.equal(c.matrix, 0);
  assert.equal(c.vector, 0);
  assert.equal(c.sfu, 0);
  assert.equal(c.bytes.weights, 0);
  assert.equal(c.bytes.actIn, 3 * 8 * B);
  assert.equal(c.bytes.actOut, 3 * 8 * B);
});

test("多模态融合：按文本序列与视觉 token 宽度计 prefill 搬运", () => {
  const c = multimodalFusionCounts({
    batch: 2, sequence: 8, visionTokens: 4, hidden: 16, visionHidden: 12,
    bytesPerElement: B, phase: "prefill",
  });
  assert.equal(c.matrix, 0);
  assert.equal(c.bytes.weights, 0);
  assert.equal(c.bytes.actIn, 2 * (8 * 16 + 4 * 12) * B);
  assert.equal(c.bytes.actOut, 2 * 8 * 16 * B);
  const decode = multimodalFusionCounts({
    batch: 2, sequence: 8, visionTokens: 4, hidden: 16, visionHidden: 12,
    bytesPerElement: B, phase: "decode",
  });
  assert.equal(decode.bytes.actIn, 0);
  assert.equal(decode.bytes.actOut, 0);
});

test("F3 rmsnorm：3TH 向量 + T 次 rsqrt；gemma 多 TH；gated 多一路门", () => {
  const base = rmsnormCounts({ tokens: 5, hidden: 10, bytesPerElement: B });
  assert.equal(base.matrix, 0);
  assert.equal(base.vector, 4 * 5 * 10 - 5); // 均方求和每 token 少一次加法
  assert.equal(base.sfu, 5);
  assert.equal(base.bytes.weights, 10 * B);
  assert.equal(base.bytes.actIn, 5 * 10 * B);
  assert.equal(base.bytes.actOut, 5 * 10 * B);
  const gemma = rmsnormCounts({ tokens: 5, hidden: 10, bytesPerElement: B, weightOne: true });
  assert.equal(gemma.vector, 5 * 5 * 10 - 5);
  const gated = rmsnormCounts({ tokens: 5, hidden: 10, bytesPerElement: B, gated: true });
  assert.equal(gated.vector, 5 * 5 * 10 - 5);
  assert.equal(gated.sfu, 5 + 2 * 5 * 10);
});

test("F4 门控乘：TW 次 sigmoid + TW 次乘；带输入投影时计权重", () => {
  const bare = gateCounts({ tokens: 4, width: 8, bytesPerElement: B });
  assert.equal(bare.matrix, 0);
  assert.equal(bare.sfu, 2 * 4 * 8); // sigmoid = exp + rcp
  assert.equal(bare.bytes.weights, 0);
  const projected = gateCounts({ tokens: 4, width: 8, bytesPerElement: B, gateProjection: true, gateProjectionInput: 6 });
  assert.equal(projected.bytes.weights, 6 * 8 * B);
});

test("F5 SwiGLU：2TI 乘 + TI 次 sigmoid；输入是 gate/up 两路", () => {
  const c = swigluCounts({ tokens: 3, intermediate: 8, bytesPerElement: B });
  assert.equal(c.matrix, 0);
  assert.equal(c.vector, 2 * 3 * 8);
  assert.equal(c.sfu, 2 * 3 * 8); // silu = sigmoid(2 SFU) + mul
  assert.equal(c.bytes.actIn, 2 * 3 * 8 * B);
});

test("F6 rope：查表假设下 sfu=0，每元素 3 flop，读+写 2TD", () => {
  const c = ropeCounts({ tokens: 4, ropeDims: 32, bytesPerElement: B });
  assert.equal(c.matrix, 0);
  assert.equal(c.vector, 3 * 4 * 32);
  assert.equal(c.sfu, 0);
  assert.equal(c.bytes.actIn, 2 * 4 * 32 * B);
});

test("F7a 因果卷积：T·C·w MACs + SiLU", () => {
  const c = causalConvCounts({ tokens: 4, channels: 6, kernel: 3, bytesPerElement: B });
  assert.equal(c.matrix, 4 * 6 * 3);
  assert.equal(c.vector, 4 * 6);
  assert.equal(c.sfu, 2 * 4 * 6); // silu
});

test("F7b 递推状态：plain 2T·dk·dv，delta 3T·dk·dv（delta matvec 是矩阵 MACs）；多头 state 流量显式", () => {
  const plain = linearAttentionStateCounts({ tokens: 3, heads: 4, keyDim: 8, valueDim: 8, bytesPerElement: B });
  assert.equal(plain.matrix, 2 * 3 * 4 * 64);
  assert.equal(plain.vector, 3 * 4 * 64);
  assert.equal(plain.sfu, 4 * 3); // decay exp 每 head 1 次
  const delta = linearAttentionStateCounts({ tokens: 3, heads: 4, keyDim: 8, valueDim: 8, bytesPerElement: B, delta: true });
  assert.equal(delta.matrix, 3 * 3 * 4 * 64);
  // W5：外积/delta matvec/query 三段归 matrix，vector 只剩 decay 逐元素乘 = steps·state
  assert.equal(delta.vector, 3 * 4 * 64);
  assert.equal(delta.sfu, 3 * 4 * 3); // exp decay + sigmoid beta(2)
  // 状态读+写主导：actIn = 2·steps·heads·dk·dv·b（多头 state 显式进入流量）
  assert.equal(plain.bytes.actIn, 2 * 3 * 4 * 64 * B);
  // W5：chunked 实现每块与状态交互一次 —— stateSteps 显式传入时按块数计
  const chunked = linearAttentionStateCounts({ tokens: 128, heads: 4, keyDim: 8, valueDim: 8, bytesPerElement: B, stateSteps: 2 });
  assert.equal(chunked.matrix, 2 * 128 * 4 * 64); // MACs 与分块无关
  assert.equal(chunked.vector, 2 * 4 * 64);       // decay 只做 2 次
  assert.equal(chunked.bytes.actIn, 2 * 2 * 4 * 64 * B);
});

test("F8 MoE：topk 选择 + dispatch/combine 搬运 + combine 加权求和计 vector", () => {
  const top = topkCounts({ tokens: 2, experts: 8, topk: 2, bytesPerElement: B });
  // W5：T·E 扫描 + 归一化求和 T·(k-1) = 16 + 2 = 18
  assert.equal(top.vector, 2 * 8 + 2 * (2 - 1));
  assert.equal(top.sfu, 2 * 2); // norm_topk_prob
  assert.equal(top.matrix, 0);
  assert.equal(top.bytes.actIn, 2 * 8 * B);
  // values T·k·B + indices T·k·4
  assert.equal(top.bytes.actOut, 2 * 2 * (B + 4));
  const dispatch = moeDispatchCounts({ tokens: 2, hidden: 16, topk: 2, bytesPerElement: B });
  assert.equal(dispatch.matrix, 0);
  assert.equal(dispatch.bytes.actOut, 2 * 2 * 16 * B);
  const combine = moeCombineCounts({ tokens: 2, hidden: 16, topk: 2, bytesPerElement: B });
  assert.equal(combine.vector, 2 * 2 * 16 * 2); // 乘 + 累加
  assert.equal(combine.bytes.actIn, (2 * 2 * 16 + 2 * 2) * B); // 专家输出 + 路由权重
});

test("F8 hash 路由：tid2eid 是 buffer（零权重字节），gather 读=写=tokens·topk", () => {
  // 2026-09-09 分类裁决：tid2eid 是 buffer 不是参数（Megatron-Bridge 明文），
  // 表的常驻容量（vocab·k·4B）由叶 buffer_elements 计入显存，不进权重字节；
  // 本算子只计 gather 的真实拷贝流量。
  const c = hashRouteCounts({ tokens: 2, topk: 2, bytesPerElement: B });
  assert.equal(c.matrix + c.vector + c.sfu, 0);
  assert.equal(c.bytes.weights, 0);
  assert.equal(c.bytes.actIn, 2 * 2 * B);
  assert.equal(c.bytes.actOut, 2 * 2 * B);
});

test("F9 重排：split 是视图零流量（A1）；vision_merge 真拷贝", () => {
  const view = rearrangeCounts();
  assert.deepEqual(view.bytes, { weights: 0, actIn: 0, actOut: 0 });
  const copy = rearrangeCounts({ copy: true, inElements: 24, outElements: 24, bytesPerElement: B });
  assert.equal(copy.bytes.actIn, 24 * B);
  assert.equal(copy.bytes.actOut, 24 * B);
});

test("独立 softmax：3E 向量 + 2E SFU（exp+div），A2 单遍", () => {
  const c = softmaxCounts({ elements: 12, bytesPerElement: B });
  assert.equal(c.matrix, 0);
  assert.equal(c.vector, 3 * 12);
  assert.equal(c.sfu, 2 * 12);
});

test("复合节点：mla_query_compress 只计 q_a 投影（norm 与 q_b 都是独立叶）", () => {
  const entry = formulaForOperator("mla_query_compress");
  const c = entry.counts({
    qa: { logicalShape: [16, 32], tokens: 2, bytesPerElement: B },
  });
  assert.equal(c.matrix, 2 * 16 * 32);
  // q_a_layernorm 是独立的 Graph IR 叶，与发布 checkpoint 的模块路径相同；
  // q_b_proj 是独立 linear 叶；算进本叶就是双计。norm 那份由 2026-09-09 的
  // 权重字节逐层归因抓出（Kimi-K2 每层 +1,536，61 层 = 93,696）。
  assert.equal(c.vector, 0);
  assert.equal(c.bytes.weights, 16 * 32 * B);
});

test("因果对数解析检查：scoredPairs 与逐 token 暴力求和一致（破同义重复）", () => {
  // 期望侧与实现侧共用 scoredPairs 会构成同义重复；这里用小尺寸暴力循环
  // 做独立 oracle：prefill 下第 t 个 query（1-based）可见 t 个 key。
  for (const T of [1, 2, 3, 4, 8, 17]) {
    let brute = 0;
    for (let t = 1; t <= T; t += 1) brute += t;
    assert.equal(scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: T }), brute, `T=${T}`);
  }
  // 带前缀 cache：前缀全可见 + 新 token 内部因果
  // T=3, S=10 → 前缀 7 个全可见（3·7=21）+ 新 3 个因果（1+2+3=6）= 27
  assert.equal(scoredPairs({ phase: "prefill", queryTokens: 3, keyTokens: 10 }), 27);
  // decode：T=1 看全长
  assert.equal(scoredPairs({ phase: "decode", queryTokens: 1, keyTokens: 4096 }), 4096);
  // 密度 = 对数 / 稠密对数
  assert.equal(causalDensity({ phase: "prefill", queryTokens: 4, keyTokens: 4 }), 10 / 16);
  assert.equal(causalDensity({ phase: "decode", queryTokens: 1, keyTokens: 8 }), 1);
});

test("scoredPairs 独立逐 token 枚举核验：滑窗、块池化尾块、多 batch 与分块 prefill 等价性", () => {
  // 独立标量枚举 oracle，绝不调用生产 scoredPairs。
  const brutePairs = ({ phase, seq, batch = 1, window = null, blockSize = 1, prefix = 0 }) => {
    let total = 0;
    const startPos = phase === "decode" ? prefix + seq : prefix + 1;
    const endPos = prefix + seq;
    for (let b = 0; b < batch; b += 1) {
      for (let t = startPos; t <= endPos; t += 1) {
        if (window == null) {
          total += t;
        } else if (blockSize <= 1) {
          total += Math.min(t, window);
        } else {
          total += Math.min(Math.floor(t / blockSize), Math.floor(window / blockSize)) * blockSize + (t % blockSize);
        }
      }
    }
    return total;
  };

  for (const W of [4, 8, 128]) {
    for (const T of [W - 1, W, W + 1, 2 * W]) {
      for (const batch of [1, 2]) {
        assert.equal(
          scoredPairs({ phase: "prefill", queryTokens: batch * T, keyTokens: T, batch, window: W }),
          brutePairs({ phase: "prefill", seq: T, batch, window: W }),
          `SWA prefill W=${W} T=${T} B=${batch}`,
        );
        assert.equal(
          scoredPairs({ phase: "decode", queryTokens: batch, keyTokens: T, batch, window: W }),
          brutePairs({ phase: "decode", seq: T, batch, window: W }),
          `SWA decode W=${W} T=${T} B=${batch}`,
        );
      }
    }
  }

  for (const T of [15, 16, 17, 19, 20, 21, 32]) {
    for (const batch of [1, 2]) {
      assert.equal(
        scoredPairs({ phase: "prefill", queryTokens: batch * T, keyTokens: T, batch, window: 16, blockSize: 4 }),
        brutePairs({ phase: "prefill", seq: T, batch, window: 16, blockSize: 4 }),
        `block-pool prefill T=${T} B=${batch}`,
      );
      assert.equal(visibleKeysAtPosition(T, { window: 16, blockSize: 4 }), brutePairs({ phase: "decode", seq: T, window: 16, blockSize: 4 }));
    }
  }

  for (const [window, blockSize] of [[null, 1], [8, 1], [12, 4]]) {
    const full = scoredPairs({ phase: "prefill", queryTokens: 2 * 25, keyTokens: 25, batch: 2, window, blockSize });
    const c1 = scoredPairs({ phase: "prefill", queryTokens: 2 * 10, keyTokens: 10, batch: 2, window, blockSize, prefixTokens: 0 });
    const c2 = scoredPairs({ phase: "prefill", queryTokens: 2 * 15, keyTokens: 25, batch: 2, window, blockSize, prefixTokens: 10 });
    assert.equal(c1 + c2, full, `chunked prefill equivalence window=${window} blockSize=${blockSize}`);
  }
});

test("loop_region_gate 与 lse_merge 算子计数验证", () => {
  const gate = loopRegionGateCounts({ tokens: 4, hidden: 64, bytesPerElement: 2 });
  assert.equal(gate.matrix, 4 * 64);
  assert.equal(gate.vector, 4 * (1 + 3 * 64));
  assert.equal(gate.sfu, 8);
  assert.equal(gate.bytes.weights, 65 * 2);
  assert.equal(gate.bytes.actIn, 2 * 4 * 64 * 2);
  assert.equal(gate.bytes.actOut, 4 * 64 * 2);

  const merge = lseMergeCounts({ tokens: 2, heads: 8, valueDim: 16, bytesPerElement: 2 });
  assert.equal(merge.matrix, 0);
  assert.equal(merge.sfu, 2 * 8 * 3);
  assert.equal(merge.vector, 2 * 8 * 4 + 3 * 2 * 8 * 16);
  assert.equal(merge.bytes.weights, 0);
  assert.equal(merge.bytes.actIn, 2 * 2 * 128 * 2 + 2 * 16 * 4);
  assert.equal(merge.bytes.actOut, 2 * 128 * 2 + 16 * 4);
});

test("DSV4 可见 key：SWA 夹窗、C4 压缩+窗、C128 只压缩", () => {
  // T=128, window=128 → SWA 全长；T=256, window=128 → 夹到窗
  assert.equal(dsv4VisibleKeys({ sequence: 128, ratio: 0, slidingWindow: 128 }), 128);
  assert.equal(dsv4VisibleKeys({ sequence: 256, ratio: 0, slidingWindow: 128 }), 128);
  // C4：ceil(128/4)+128 = 160，再夹 indexerBudget
  assert.equal(dsv4VisibleKeys({ sequence: 128, ratio: 4, slidingWindow: 128, indexerBudget: 512 }), 160);
  assert.equal(dsv4VisibleKeys({ sequence: 128, ratio: 4, slidingWindow: 128, indexerBudget: 64 }), 64);
  // C128：ceil(128/128) = 1
  assert.equal(dsv4VisibleKeys({ sequence: 128, ratio: 128 }), 1);
  assert.equal(dsv4VisibleKeys({ sequence: 128, phase: "decode", ratio: 128 }), 1);
});

test("DSV4 C4 window reduction: first window has no prior overlap half", () => {
  const base = { batch: 1, ratio: 4, width: 8, bytesPerElement: 2, overlap: true };
  const firstPrefill = dsv4WindowReduceCounts({ ...base, sequence: 4, phase: "prefill" });
  const laterPrefill = dsv4WindowReduceCounts({ ...base, sequence: 8, phase: "prefill" });
  const firstDecode = dsv4WindowReduceCounts({ ...base, sequence: 4, phase: "decode" });
  const laterDecode = dsv4WindowReduceCounts({ ...base, sequence: 8, phase: "decode" });
  assert.equal(firstPrefill.sfu, 2 * 4 * 8);
  assert.equal(laterPrefill.sfu, 2 * (4 + 8) * 8);
  assert.equal(firstDecode.sfu, 2 * 4 * 8);
  assert.equal(laterDecode.sfu, 2 * 8 * 8);
  assert.equal(firstPrefill.bytes.actIn, 2 * 4 * 8 * 2);
  assert.equal(laterPrefill.bytes.actIn, 2 * (4 + 8) * 8 * 2);
});

test("F2 分相位：prefill 因果三角、decode 全长", () => {
  const base = { heads: 2, headDim: 4, valueDim: 4, bytesPerElement: 2, kvHeads: 1 };
  const pre = attentionCounts({ ...base, queryTokens: 4, keyTokens: 4, phase: "prefill" });
  const dec = attentionCounts({ ...base, queryTokens: 1, keyTokens: 4, phase: "decode" });
  // prefill: scores = heads·10 = 20；matrix = 20·(4+4) = 160
  assert.equal(pre.matrix, 160);
  assert.equal(pre.vector, 80); // 4·scores = 4·20
  assert.equal(pre.sfu, 40);
  // decode: scores = heads·4 = 8；matrix = 8·8 = 64
  assert.equal(dec.matrix, 64);
});

test("fused_moe_mlp：触达专家数 min(k·T, E) 的相位语义", () => {
  // N2-4 W-A：从 extractor 的 routed swiglu 内联逻辑升为 counts 共享实现，
  // 手算期望锁死语义。prefill T=8（k·T=16 ≥ E=8）→ 全部 8 份专家权重读一遍；
  // decode T=1 → 只读 k=2 份。矩阵 MACs 恒按 T·k 计（每 token 激活 k 个专家）。
  const base = { topk: 2, experts: 8, expertHidden: 4, expertIntermediate: 6, bytesPerElement: B };
  const pre = fusedMoeMlpCounts({ ...base, tokens: 8 });
  const dec = fusedMoeMlpCounts({ ...base, tokens: 1 });
  assert.equal(pre.matrix, 8 * 3 * 4 * 6 * 2);
  assert.equal(pre.bytes.weights, 3 * 8 * 4 * 6 * B); // min(2·8, 8) = 8
  assert.equal(dec.matrix, 1 * 3 * 4 * 6 * 2);
  assert.equal(dec.bytes.weights, 3 * 2 * 4 * 6 * B); // min(2·1, 8) = 2
  // 激活段与 per-expert swiglu 同构：tokens·k 个宽 EI 的激活
  assert.equal(pre.vector, 2 * 8 * 2 * 6);
  assert.equal(dec.bytes.actIn, 2 * 1 * 2 * 6 * B);
});

test("注册表完整性：全部条目终止于 counts（无白名单，§3.1）", () => {
  // W2：单一 qsa_indexer / qsa_attention 拆成四 indexer + 三 sparse attention
  // （算法出处不同不共用条目，见 formulas/index.js 各条 ref）。
  // N2-4 W-A：携带专家 GEMM 的路由专家叶从 swiglu 拆出独立条目 fused_moe_mlp。
  // 清单必须与 FORMULAS 键集逐键一致（W4 的 residual_add 曾漏登记，此处补齐）。
  const live = ["linear","matmul","softmax","sdpa_attention","split","causal_conv1d","rope","vision_position","vision_merge","vision_downsample","vision_activation","rmsnorm","gemma_rmsnorm","swiglu","fused_moe_mlp","topk","moe_dispatch","moe_combine","moe_add","residual_add","identity","index_reuse","linear_attention","linear_attention_gate","gated_delta_attention","gated_rmsnorm","mhc_pre","mhc_fused_post_pre","mhc_post","mhc_contract","mla_query_compress","mla_kv_compress","mla_kv_split","mla_output_gate","attention_residual","hyper_connection","ple","shared_expert_gate","qsa_indexer","dsa_indexer","dsa_kpool_indexer","dsv4_indexer","dsv4_window_reduce","dsv4_position_bias","dsv4_compression_rope","qsa_sparse_attention","dsa_sparse_mla","dsv4_sparse_mla","qwen_qkvz_split","attention_qkv_split","attention_output_gate","minimax_sparse_indexer","minimax_sparse_attention","dsv4_hash_route","dsv4_swa_attention","dsv4_compressed_attention","engram_gate"];
  // 复合节点的 ctx 是嵌套结构，数值由各自的复合用例覆盖（如 mla_query_compress）
  live.push("multimodal_fusion", "situ_glu", "attn_res_snapshot", "loop_region_gate", "lse_merge");
  const composites = new Set(["mhc_pre","mhc_fused_post_pre","mhc_post","mhc_contract","mla_query_compress","mla_kv_compress","attention_residual","hyper_connection","ple","qsa_indexer","dsa_indexer","dsa_kpool_indexer","dsv4_indexer","minimax_sparse_indexer"]);
  // 防漂移（双向）：本清单与 FORMULAS 键集逐键一致，新增条目必须同步登记。
  assert.deepEqual(Object.keys(FORMULAS).sort(), [...live].sort(), "清单与 FORMULAS 键集不一致：新增/删除条目须同步本清单");
  for (const key of live) {
    const entry = formulaForOperator(key);
    assert.ok(entry, `条目缺失: ${key}`);
    assert.equal(typeof entry.counts, "function", `counts 未接线: ${key}`);
    if (composites.has(key)) continue;
    const sample = entry.counts({ elements: 1, tokens: 1, hidden: 1, bytesPerElement: 1, width: 1, intermediate: 1, experts: 1, topk: 1, expertHidden: 1, expertIntermediate: 1, keyDim: 1, valueDim: 1, keyTokens: 1, headDim: 1, heads: 1, queryTokens: 1, valueDim2: 1, ropeDims: 1, channels: 1, kernel: 1, tableRows: 1, logicalShape: [1, 1], inElements: 1, outElements: 1, gateProjection: false, gateProjectionInput: 0, weightOne: false, gated: false, delta: false, normTopkProb: false, copy: false, part: "scores", selected: 1, batch: 1, sequence: 1, keyHeads: 1, valueHeads: 1, convKernelSize: 1, snapshots: 1, previousSnapshots: 0 });
    if (key === "multimodal_fusion") {
      assert.ok(sample && Number.isFinite(sample.matrix), `matrix 非有限: ${key}`);
      assert.ok(Number.isFinite(sample.bytes.actIn));
      assert.equal(entry.counts({ phase: "decode" }).bytes.actIn, 0);
      continue;
    }
    assert.ok(Number.isFinite(sample.matrix), `matrix 非有限: ${key}`);
    if (key === "attn_res_snapshot") {
      assert.equal(sample.bytes.actIn, 1);
      assert.equal(sample.bytes.actOut, 1);
    } else assert.ok(Number.isFinite(sample.bytes.actIn), `bytes 非有限: ${key}`);
  }
});
