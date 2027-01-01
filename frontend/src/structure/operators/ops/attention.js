import { formulaForOperator } from "../formulas/index.js";
import { shapeFlow, shapesAndDims } from "../shapes.js";
import { mlaPaths, recipeAttentionOutputGate } from "../../archs/index.js";
import { cleanAttributes, dimWidth, operatorSpec, weightMatrixDecl } from "./operatorSpec.js";
import { cacheResidentDecl } from "./resident.js";

export function sdpaAttentionModule(prefix, shapes, dims, {
  scoresName = "attention scores", scores = {}, context = {}, modality, attention_mask_kind,
  vision_token_source,
} = {}) {
  const sdpaId = `${prefix}.sdpa`;
  const formula = formulaForOperator("sdpa_attention");
  const children = [
    operatorSpec(`${sdpaId}.scores`, scoresName, "matmul", {
      ...shapeFlow(`${shapes.attentionQuery}, ${shapes.attentionKey}`, shapes.attentionScores),
      formula: "S = Q K^T / sqrt(d)",
      modality,
      attention_mask_kind,
      vision_token_source,
      ...scores,
    }, { input: dims.attentionQuery, output: dims.attentionScores }),
    operatorSpec(`${sdpaId}.softmax`, "attention probabilities", "softmax", {
      ...shapeFlow(shapes.attentionScores, shapes.attentionProbabilities),
      modality,
      attention_mask_kind,
    }, { input: dims.attentionScores, output: dims.attentionProbabilities }),
    operatorSpec(`${sdpaId}.context`, "weighted value", "matmul", {
      ...shapeFlow(`${shapes.attentionProbabilities}, ${shapes.attentionValue}`, shapes.attentionContext),
      formula: "O = P V",
      modality,
      attention_mask_kind,
      vision_token_source,
      ...context,
    }, { input: dims.attentionProbabilities, output: dims.attentionContext }),
  ];
  return {
    kind: "module",
    id: sdpaId,
    name: "SDPA attention",
    type: "operator",
    attributes: cleanAttributes({
      class: "SDPA",
      operator_id: "sdpa_attention",
      formula: formula?.formula,
      explanation: formula?.explanation,
      inputs: formula?.inputs,
      outputs: formula?.outputs,
      attention_kind: scores.attention_kind || context.attention_kind,
      head_dim: scores.head_dim,
      sliding_window: scores.sliding_window,
      attention_mask_kind,
      ...(scores.cacheResident || {}),
      implementation: ["vLLM.Attention", "SGLang.FlashAttentionBackend", "TRT-LLM.GPTAttention"],
      dataflow_edges: [["scores", "softmax"], ["softmax", "context"]],
      modality,
      vision_token_source,
      ...shapeFlow(`${shapes.attentionQuery}, ${shapes.attentionKey}, ${shapes.attentionValue}`, shapes.attentionContext),
    }),
    children,
    input_shape: dims.attentionQuery,
    output_shape: dims.attentionContext,
  };
}

// 打分式注意力的公共尾链：rope → SDPA 核 → o_proj。
// 五处调用（GQA / qwen35Full / MLA / minimaxCommon dense / minimaxM2）的节点结构
// 与数值 shape 完全一致，差异全部落在 attributes：
//   rope: { query_shape, key_shape, position_shape, rotary_dim, partial_rotary_factor, implementation }
//   scores: { attention_kind, formula 覆写, name 覆写（MLA "latent attention scores"）, query/key_shape, explanation 等 }
//   context: { attention_kind, explanation 等 }
//   preOutput: 插在 SDPA 核与 o_proj 之间的节点（MLA 的 g_proj）
//   before: 插在 tail 之前的节点（minimax sparse 的 indexer 链）
// 真语义不同的变体（dsa、dsv4、qsa）不并入本 helper。
export function scaledDotProductTail(prefix, shapes, dims, { useRope = true, ropeName = "rotary position embedding", rope = {}, scoresName = "attention scores", scores = {}, context = {}, preOutput = [], before = [], cacheResident } = {}) {
  return [
    ...before,
    ...(useRope ? [operatorSpec(`${prefix}.rope`, ropeName, "rope", {
      ...shapeFlow(`${shapes.attentionQuery}, ${shapes.attentionKey}`, `${shapes.attentionQuery}, ${shapes.attentionKey}`),
      ...rope,
    }, { input: dims.attentionQuery, output: dims.attentionQuery })] : []),
    sdpaAttentionModule(prefix, shapes, dims, { scoresName, scores: { ...scores, cacheResident }, context }),
    ...preOutput,
    operatorSpec(`${prefix}.o_proj`, "output projection", "linear", {
      ...shapeFlow(shapes.attentionContext, shapes.hidden),
      communication_role: "tp_attention_output",
      // N2-4 层 1：RowParallel 输出投影（vLLM RowParallelLinear，沿 input 切）。
      // 声明与 numericShapes 同源（dims 取宽），五处 tail 调用自动跟随。
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.hidden), dimWidth(dims.attentionContext)], split: "input" })],
    }, { input: dims.attentionContext, output: dims.hidden }),
  ];
}

export function attentionOperatorSpecs(prefix, attentionKind, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const kvHeads = normalized.kvHeads || normalized.attentionHeads || 0;
  const headDim = normalized.headDim || 0;
  const valueDim = normalized.valueHeadDim || headDim;
  return [
    operatorSpec(`${prefix}.q_proj`, "q projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.attentionQuery),
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.attentionQuery), dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: dims.attentionQuery }),
    operatorSpec(`${prefix}.k_proj`, "k projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.attentionKey),
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.attentionKey), dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: dims.attentionKey }),
    operatorSpec(`${prefix}.v_proj`, "v projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.attentionValue),
      weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.attentionValue), dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: dims.attentionValue }),
    ...scaledDotProductTail(prefix, shapes, dims, {
      rope: {
        query_shape: shapes.attentionQuery,
        key_shape: shapes.attentionKey,
        position_shape: "[batch, sequence]",
      },
      scores: {
        explanation: "用旋转后的 Q 与 K^T 计算注意力分数。",
        inputs: ["Q", "K"],
        outputs: ["S"],
        attention_kind: attentionKind,
        query_shape: shapes.attentionQuery,
        key_shape: shapes.attentionKey,
      },
      context: {
        explanation: "用注意力概率 P 对 V 做加权聚合。",
        inputs: ["probabilities", "V"],
        outputs: ["O"],
        probabilities_shape: shapes.attentionProbabilities,
        value_shape: shapes.attentionValue,
      },
      cacheResident: cacheResidentDecl({ kvElements: 2 * kvHeads * headDim }),
    }),
  ];
}

export function qwen35FullAttentionOperatorSpecs(prefix, normalized) {
  const { shapes, dims } = shapesAndDims(normalized);
  const qProjection = (normalized.attentionHeads || 0) * (normalized.headDim || 0);
  const kvProjection = (normalized.kvHeads || normalized.attentionHeads || 0) * (normalized.headDim || 0);
  const fusedWidth = 2 * qProjection + 2 * kvProjection;
  const fusedShape = `[batch, sequence, fused qkv+gate=${fusedWidth}]`;
  const qShape = shapes.attentionQuery;
  const kShape = shapes.attentionKey;
  const vShape = shapes.attentionValue;
  const gateShape = qShape;
  const qkvDims = [-1, -1, fusedWidth];
  return [
    operatorSpec(`${prefix}.qkv_gate_proj`, "fused QKV + attention gate projection", "linear", {
      ...shapeFlow(shapes.hidden, fusedShape),
      projection_layout: ["q", "gate", "k", "v"],
      implementation: ["vLLM.Qwen3NextAttention.qkv_proj", "SGLang.Qwen3_5Attention.qkv_proj"],
    }, { input: dims.hidden, output: qkvDims }),
    operatorSpec(`${prefix}.qkv_gate_split`, "QKV + gate split", "split", {
      ...shapeFlow(fusedShape, `${qShape}, ${gateShape}, ${kShape}, ${vShape}`),
      split_sizes: [qProjection, qProjection, kvProjection, kvProjection],
    }, { input: qkvDims, output: [-1, -1, qProjection] }),
    operatorSpec(`${prefix}.q_norm`, "Q attention Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(qShape, qShape), { input: dims.attentionQuery, output: dims.attentionQuery }),
    operatorSpec(`${prefix}.k_norm`, "K attention Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(kShape, kShape), { input: dims.attentionKey, output: dims.attentionKey }),
    ...scaledDotProductTail(prefix, shapes, dims, {
      rope: { partial_rotary_factor: normalized.partialRotaryFactor },
      scores: { attention_kind: "qwen35_full" },
      context: { attention_kind: "qwen35_full" },
      cacheResident: cacheResidentDecl({ kvElements: 2 * kvProjection }),
      preOutput: [operatorSpec(`${prefix}.output_gate`, "attention output gate", "attention_output_gate", {
        ...shapeFlow(`${shapes.attentionContext}, ${gateShape}`, shapes.attentionContext),
        activation: recipeAttentionOutputGate(normalized) ? "sigmoid" : "none",
        implementation: ["vLLM.fused_sigmoid_mul", "SGLang.fused_sigmoid_mul"],
      }, { input: dims.attentionContext, output: dims.attentionContext })],
    }),
  ];
}

export function mlaAttentionOperatorSpecs(prefix, normalized, { slidingWindow = 0 } = {}) {
  const mlaQkDim = (normalized.qkNopeHeadDim || 0) + (normalized.qkRopeHeadDim || 0);
  const mlaNorm = mlaQkDim > 0 && normalized.headDim !== mlaQkDim
    ? { ...normalized, headDim: mlaQkDim }
    : normalized;
  const { shapes, dims } = shapesAndDims(mlaNorm);
  const paths = mlaPaths(mlaNorm);
  const specs = [];
  if (mlaNorm.qLoraRank != null) {
    // P4-2：q_a + q_a_norm 的组成与 extractor mla_query_compress ctx 同源。
    specs.push(operatorSpec(`${prefix}.q_a_proj`, "query down projection", "mla_query_compress", {
      ...shapeFlow(shapes.hidden, `[batch, sequence, q latent=${mlaNorm.qLoraRank}]`),
      weightMatrices: [
        weightMatrixDecl("tp", { shape: [mlaNorm.qLoraRank, dimWidth(dims.hidden)], split: "output" }),
      ],
    }, { input: dims.hidden, output: [-1, -1, mlaNorm.qLoraRank] }));
    specs.push(operatorSpec(`${prefix}.${paths.qNorm}`, "query latent RMSNorm", "rmsnorm", shapeFlow(`[batch, sequence, q latent=${mlaNorm.qLoraRank}]`, `[batch, sequence, q latent=${mlaNorm.qLoraRank}]`), { input: [-1, -1, mlaNorm.qLoraRank], output: [-1, -1, mlaNorm.qLoraRank] }));
    specs.push(operatorSpec(`${prefix}.q_b_proj`, "query up projection", "linear", shapeFlow(`[batch, sequence, q latent=${mlaNorm.qLoraRank}]`, shapes.attentionQuery), { input: [-1, -1, mlaNorm.qLoraRank], output: dims.attentionQuery }));
  } else {
    specs.push(operatorSpec(`${prefix}.q_proj`, "q projection", "linear", shapeFlow(shapes.hidden, shapes.attentionQuery), { input: dims.hidden, output: dims.attentionQuery }));
  }
  // P4-2：extractor mla_kv_compress ctx 只有一个 proj 项（out 取叶 output 宽）。
  specs.push(operatorSpec(`${prefix}.${paths.kvProjection}`, "KV compression projection", "mla_kv_compress", {
    ...(mlaNorm.mlaUseNope ? { position_encoding: "none", explanation: "KV latent and shared key channels; no positional rotation is applied." } : {}),
    ...shapeFlow(shapes.hidden, `[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"} + rope=${mlaNorm.qkRopeHeadDim ?? "unknown"}]`),
    weightMatrices: [weightMatrixDecl("tp", { shape: [(mlaNorm.kvLoraRank || 0) + (mlaNorm.qkRopeHeadDim || 0), dimWidth(dims.hidden)], split: "output" })],
  }, { input: dims.hidden, output: [-1, -1, (mlaNorm.kvLoraRank || 0) + (mlaNorm.qkRopeHeadDim || 0)] }));
  specs.push(operatorSpec(`${prefix}.kv_split`, mlaNorm.mlaUseNope ? "KV latent and shared key split" : "KV latent and rope split", "mla_kv_split", {
    ...shapeFlow(`[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"} + rope=${mlaNorm.qkRopeHeadDim ?? "unknown"}]`, `[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"}], [batch, sequence, rope=${mlaNorm.qkRopeHeadDim ?? "unknown"}]`),
    split_sizes: [mlaNorm.kvLoraRank, mlaNorm.qkRopeHeadDim],
    ...(mlaNorm.mlaUseNope ? {
      position_encoding: "none", checkpoint_module: false,
      formula: "[c_KV, k_shared] = split(z); K = concat(K_content, broadcast(k_shared))",
      explanation: "The shared key channels bypass latent normalization and expansion. They are broadcast and concatenated to content keys without RoPE; V comes from the latent expansion.",
    } : {}),
  }, { input: [-1, -1, (mlaNorm.kvLoraRank || 0) + (mlaNorm.qkRopeHeadDim || 0)], output: [-1, -1, mlaNorm.kvLoraRank] }));
  specs.push(operatorSpec(`${prefix}.${paths.kvNorm}`, "KV latent RMSNorm", "rmsnorm", shapeFlow(`[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"}]`, `[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"}]`), { input: [-1, -1, mlaNorm.kvLoraRank], output: [-1, -1, mlaNorm.kvLoraRank] }));
  // kv_b 真值输出宽 = qk_nope + v_head_dim（128+128=256），非 headDim（nope+rope=192）
  // ——R1 逐项对账审计登记残差（details/cost_counts.md），2026-09-08 修复。
  specs.push(operatorSpec(`${prefix}.kv_b_proj`, "KV expansion projection", "linear", shapeFlow(`[batch, sequence, kv latent=${mlaNorm.kvLoraRank ?? "unknown"}]`, `[batch, sequence, kv heads=${mlaNorm.kvHeads ?? "unknown"}, kv expansion=${(mlaNorm.qkNopeHeadDim || 0) + (mlaNorm.valueHeadDim || mlaNorm.headDim || 0)}]`), { input: [-1, -1, mlaNorm.kvLoraRank], output: [-1, -1, mlaNorm.kvHeads, (mlaNorm.qkNopeHeadDim || 0) + (mlaNorm.valueHeadDim || mlaNorm.headDim || 0)] }));
  const kvWidth = (mlaNorm.kvLoraRank || 0) + (mlaNorm.qkRopeHeadDim || 0);
  const swa = Number(slidingWindow) > 0 ? Number(slidingWindow) : 0;
  const cacheResident = swa > 0
    ? {
        cache_kv_elements: 0,
        cache_kv_growth_elements: 0,
        cache_window_elements: kvWidth,
        cache_window_size: swa,
        cache_window_dtype: "BF16",
        sliding_window: swa,
      }
    : cacheResidentDecl({ kvElements: kvWidth });
  specs.push(...scaledDotProductTail(prefix, shapes, dims, {
    useRope: !mlaNorm.mlaUseNope,
    rope: {
      query_shape: shapes.attentionQuery,
      key_shape: shapes.attentionKey,
    },
    scoresName: swa > 0 ? `sliding-window latent attention scores (window=${swa})` : "latent attention scores",
    scores: {
      formula: "S = Q K^T / sqrt(d_qk)",
      attention_kind: "mla",
      ...(mlaQkDim > 0 ? { head_dim: mlaQkDim } : {}),
      ...(swa > 0 ? { sliding_window: swa } : {}),
    },
    context: {
      attention_kind: "mla",
      ...(mlaQkDim > 0 ? { head_dim: mlaQkDim } : {}),
      ...(swa > 0 ? { sliding_window: swa } : {}),
    },
    cacheResident,
    preOutput: [
      ...(mlaNorm.mlaUseOutputGate
        ? [
          operatorSpec(`${prefix}.${paths.gateProj || "g_proj"}`, "MLA gate projection", "linear", {
            ...shapeFlow(shapes.hidden, shapes.attentionContext),
            semantic_role: "attention_output_gate_projection",
            weightMatrices: [weightMatrixDecl("tp", { shape: [dimWidth(dims.attentionContext), dimWidth(dims.hidden)], split: "output" })],
          }, { input: dims.hidden, output: dims.attentionContext }),
          operatorSpec(`${prefix}.output_gate`, "MLA output gate", "mla_output_gate", {
            ...shapeFlow(`${shapes.attentionContext}, ${shapes.attentionContext}`, shapes.attentionContext),
            checkpoint_module: false,
          }, { input: dims.attentionContext, output: dims.attentionContext }),
        ]
        : []),
    ],
  }));
  return specs;
}
