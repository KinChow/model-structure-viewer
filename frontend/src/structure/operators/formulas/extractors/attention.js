// Attention, RoPE, softmax, sparse/compressed attention, and indexer fromNode extractors.
import { compressedOutputTokens, scoredPairs } from "../counts.js";
import {
  attentionKvCtx,
  attentionShapePatterns,
  indexSequence,
  layerIndexOf,
  shapeMatchesPattern,
  staticWidth,
  visionTokensForNode,
} from "./helpers.js";

const attentionOutputGate = ({ node, bytesPerElement, tokens }) => {
  const width = staticWidth(node?.output_shape) || 0;
  const gateWidth = node?.attributes?.gate_granularity === "head_wise"
    ? (node?.attributes?.gate_width ?? node?.attributes?.num_attention_heads ?? width)
    : width;
  return { tokens, width, gateWidth, bytesPerElement };
};

const qsaSparseAttention = ({ node, config, options, bytesPerElement, operatorId, kind, vision, tokens, phase }) => {
  const heads = vision ? config?.visionAttentionHeads || 0 : (node?.attributes?.num_attention_heads ?? config?.attentionHeads ?? 0);
  const headDim = vision ? config?.visionHeadDim || 0 : (node?.attributes?.head_dim ?? config?.headDim ?? 0);
  const valueDim = vision ? headDim : (node?.attributes?.value_head_dim ?? config?.valueHeadDim ?? headDim);
  const batch = options.batch ?? 1;
  const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
  const keyTokens = vision
    ? config?.visionTokens || 1
    : (prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : (options.sequence || 1)) : (options.sequence || 1));
  const budget = (operatorId === "qsa_sparse_attention"
    ? config?.qsaIndexerBudget
    : (node?.attributes?.selected_tokens ?? config?.dsaIndexTopk)) ?? keyTokens;
  const blockSize = operatorId === "qsa_sparse_attention"
    ? Math.max(Number(config?.qsaIndexerCompressRatio || 1), 1)
    : Math.max(Number(node?.attributes?.block_size || config?.dsaIndexCompressRatio || 1), 1);
  const effectiveBudget = budget || keyTokens;
  const blockBudget = Math.floor(effectiveBudget / blockSize);
  const completeBlocks = Math.floor(keyTokens / blockSize);
  const selectedBlocks = Math.min(blockBudget, completeBlocks);
  const tailTokens = keyTokens - completeBlocks * blockSize;
  const selected = blockSize > 1
    ? Math.min(keyTokens, selectedBlocks * blockSize + tailTokens)
    : Math.min(keyTokens, effectiveBudget);
  const kvLoraRank = node?.attributes?.kv_lora_rank ?? config?.kvLoraRank ?? 0;
  const qkRopeHeadDim = node?.attributes?.qk_rope_head_dim ?? config?.qkRopeHeadDim ?? 0;
  const latentRead = kind !== "qsa" && kvLoraRank > 0;
  const kvHeads = latentRead ? 1 : (node?.attributes?.num_key_value_heads ?? config?.kvHeads ?? heads);
  const kWidth = latentRead ? kvLoraRank + qkRopeHeadDim : headDim;
  const vWidth = latentRead ? kvLoraRank : valueDim;
  const kvWrite = latentRead || kind === "dsv4_sparse_mla"
    ? 0
    : kvHeads * tokens * (headDim + valueDim);
  const dsv4Window = kind === "dsv4_sparse_mla"
    ? batch * kvHeads * Math.min(keyTokens, config?.slidingWindow || 128) * headDim
    : 0;
  return {
    heads, tokens, selected, selectedBlocks, tailTokens, blockSize, headDim, valueDim, bytesPerElement,
    kvHeads, kWidth, vWidth, latentRead, kvWrite, dsv4Window, phase,
    queryTokens: tokens, keyTokens, budget: effectiveBudget, pool: blockSize, batch, prefixTokens,
  };
};

export const ATTENTION_FROM_NODE = {
  matmul: ({ node, config, options, bytesPerElement, kind, vision, tokens, phase }) => {
    const patterns = attentionShapePatterns(config);
    const output = node?.output_shape;
    const part = patterns.context.some((pattern) => shapeMatchesPattern(output, pattern)) ? "context"
      : patterns.scores.some((pattern) => shapeMatchesPattern(output, pattern)) ? "scores"
      : null;
    if (!part) return null;
    return { part, phase, ...attentionKvCtx({ node, config, vision, kind, tokens, options, bytesPerElement, phase }) };
  },
  sdpa_attention: ({ node, config, options, bytesPerElement, kind, vision, tokens, phase }) => ({
    phase, ...attentionKvCtx({ node, config, vision, kind, tokens, options, bytesPerElement, phase }),
  }),
  qsa_sparse_attention: qsaSparseAttention,
  dsa_sparse_mla: qsaSparseAttention,
  dsv4_sparse_mla: qsaSparseAttention,
  minimax_sparse_attention: ({ config, options, bytesPerElement, vision, tokens, phase }) => {
    const heads = vision ? config?.visionAttentionHeads || 0 : config?.attentionHeads || 0;
    const headDim = vision ? config?.visionHeadDim || 0 : config?.headDim || 0;
    const valueDim = vision ? headDim : config?.valueHeadDim || headDim;
    const batch = options.batch ?? 1;
    const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
    const keyTokens = vision
      ? config?.visionTokens || 1
      : (prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : (options.sequence || 1)) : (options.sequence || 1));
    const selectedTokens = config?.sparseTopkBlocks || 0;
    const size = config?.sparseBlockSize || 1;
    const budget = selectedTokens * size;
    const selected = Math.min(keyTokens, budget);
    return {
      heads, tokens, selected, headDim, valueDim, bytesPerElement,
      kvHeads: config?.kvHeads || heads, phase, batch, keyTokens, budget, prefixTokens,
    };
  },
  dsv4_swa_attention: ({ node, config, options, path, bytesPerElement, phase }) => {
    const layerIndex = layerIndexOf(node?.id || path) ?? 0;
    const headDim = config?.headDim || 0;
    return {
      batch: options.batch ?? 1,
      sequence: options.sequence ?? 1,
      prefixTokens: options.prefix ?? options.prefixTokens ?? null,
      phase,
      ratio: config?.compressRatios?.[layerIndex] ?? 0,
      slidingWindow: config?.slidingWindow,
      heads: config?.attentionHeads || 0,
      headDim,
      valueDim: config?.valueHeadDim || headDim,
      kvHeads: config?.kvHeads || 1,
      bytesPerElement,
    };
  },
  dsv4_compressed_attention: ({ node, config, options, path, bytesPerElement, phase }) => {
    const layerIndex = layerIndexOf(node?.id || path) ?? 0;
    const sequence = options.sequence ?? 1;
    const headDim = config?.headDim || 0;
    const slidingWindow = config?.slidingWindow;
    return {
      batch: options.batch ?? 1,
      sequence,
      phase,
      ratio: config?.compressRatios?.[layerIndex] ?? 0,
      slidingWindow,
      indexerBudget: config?.dsaIndexTopk,
      heads: config?.attentionHeads || 0,
      headDim,
      valueDim: config?.valueHeadDim || headDim,
      kvHeads: config?.kvHeads || 1,
      bytesPerElement,
      windowTokens: Math.min(sequence, slidingWindow || 128),
    };
  },
  softmax: ({ node, config, options, bytesPerElement, vision, tokens, phase }) => {
    const heads = vision ? config?.visionAttentionHeads || 0 : (node?.attributes?.num_attention_heads ?? config?.attentionHeads ?? 0);
    const batch = options.batch ?? 1;
    const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
    const keyTokens = vision
      ? visionTokensForNode(node, config)
      : (prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : (options.sequence ?? 1)) : (options.sequence ?? 1));
    const windowSize = Number(node?.attributes?.sliding_window);
    const window = !vision && Number.isFinite(windowSize) && windowSize > 0 ? windowSize : null;
    return {
      elements: heads * scoredPairs({
        phase, queryTokens: tokens, keyTokens, batch, window, prefixTokens,
        causal: node?.attributes?.attention_mask_kind !== "bidirectional",
      }),
      bytesPerElement,
    };
  },
  rope: ({ node, config, bytesPerElement, vision, tokens }) => {
    const factor = node?.attributes?.partial_rotary_factor ?? config?.partialRotaryFactor ?? 1;
    const ropeHeads = vision
      ? 2 * (config?.visionAttentionHeads || 0)
      : (config?.attentionHeads || 0) + (config?.kvHeads || config?.attentionHeads || 0);
    const ropeDim = (vision ? config?.visionHeadDim || 0 : config?.headDim || 0) * factor;
    return { tokens, ropeDims: ropeHeads * ropeDim, bytesPerElement };
  },
  attention_output_gate: attentionOutputGate,
  mla_output_gate: (context) => ({ ...attentionOutputGate(context), inputCount: 2 }),
  linear_attention_gate: attentionOutputGate,
  shared_expert_gate: attentionOutputGate,
  mla_query_compress: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return {
      qa: { logicalShape: [config?.qLoraRank || 0, H], tokens, bytesPerElement },
      norm: { tokens, hidden: config?.qLoraRank || 0, bytesPerElement },
    };
  },
  mla_kv_compress: ({ node, config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return {
      proj: {
        logicalShape: [
          staticWidth(node?.output_shape) || (config?.kvLoraRank || 0) + (config?.qkRopeHeadDim || 0),
          H,
        ],
        tokens,
        bytesPerElement,
      },
    };
  },
  dsv4_window_reduce: ({ node, config, options, bytesPerElement }) => ({
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    phase: options.phase ?? "prefill",
    ratio: Number(node?.attributes?.compress_ratio ?? 1),
    width: Number(node?.attributes?.reduction_width ?? config?.headDim ?? 0),
    overlap: node?.attributes?.overlap_width > 0,
    bytesPerElement,
  }),
  dsv4_position_bias: ({ node, options }) => ({
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    phase: options.phase ?? "prefill",
    ratio: Number(node?.attributes?.compress_ratio ?? 1),
    positionElements: node?.attributes?.position_bias_shape?.reduce((a, b) => a * b, 1) ?? 0,
  }),
  dsv4_compression_rope: ({ node, config, options, bytesPerElement }) => ({
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    phase: options.phase ?? "prefill",
    ratio: Number(node?.attributes?.compress_ratio ?? 1),
    ropeDim: Number(node?.attributes?.compression_rope_dim ?? config?.headDim ?? 0),
    query: node?.attributes?.rope_roles?.includes("query") === true,
    bytesPerElement,
  }),
  qsa_indexer: ({ config, options, bytesPerElement, tokens, phase }) => ({
    heads: config?.qsaIndexerHeads ?? 0,
    dim: config?.qsaIndexerHeadDim ?? 0,
    inDim: config?.hiddenSize ?? 0,
    ropeDim: Math.min(config?.rotaryDim ?? 0, config?.qsaIndexerHeadDim ?? 0),
    batch: options.batch ?? 1,
    queryTokens: tokens,
    keyTokens: indexSequence(options, phase),
    budget: config?.qsaIndexerBudget ?? 0,
    pool: config?.qsaIndexerCompressRatio ?? 1,
    poolStage: (config?.qsaIndexerCompressRatio ?? 1) > 1 ? "key" : "none",
    perHeadWeights: false,
    phase,
    b: bytesPerElement,
  }),
  dsa_indexer: ({ config, options, bytesPerElement, tokens, phase }) => ({
    batch: options.batch ?? 1,
    heads: config?.dsaIndexHeads ?? 0,
    dim: config?.dsaIndexHeadDim ?? 0,
    queryTokens: tokens,
    keyTokens: (options.prefix ?? options.prefixTokens ?? 0) + (options.prefix != null || options.prefixTokens != null ? (phase === "decode" ? 1 : (options.sequence ?? 1)) : (options.sequence ?? 1)),
    budget: config?.dsaIndexTopk ?? 0,
    pool: 1,
    poolStage: "none",
    perHeadWeights: true,
    phase,
    b: bytesPerElement,
  }),
  dsa_kpool_indexer: ({ node, config, options, bytesPerElement, tokens, phase }) => {
    const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
    const keyTokens = prefixTokens != null
      ? prefixTokens + (phase === "decode" ? 1 : (options.sequence ?? 1))
      : (options.sequence ?? 1);
    return {
      batch: options.batch ?? 1,
      heads: config?.dsaIndexHeads ?? 0,
      dim: config?.dsaIndexHeadDim ?? 0,
      queryTokens: tokens,
      keyTokens,
      budget: Number(node?.attributes?.budget ?? config?.dsaIndexTopk ?? 0),
      pool: Number(node?.attributes?.index_kpool ?? config?.dsaIndexKpool ?? config?.dsaIndexCompressRatio ?? 1),
      poolStage: "key",
      perHeadWeights: true,
      completeBlocksOnly: node?.attributes?.complete_blocks_only === true,
      weightedPooling: node?.attributes?.weighted_pooling === true,
      activationMinSequence: Number(node?.attributes?.activation_min_sequence ?? 0),
      phase,
      b: bytesPerElement,
    };
  },
  dsv4_indexer: ({ node, config, options, bytesPerElement, tokens, phase }) => ({
    batch: options.batch ?? 1,
    ...(node?.attributes?.index_key_domain === "compressed_window" ? {
      keyTokens: Math.floor((options.sequence ?? 1) /
        Math.max(Number(node.attributes?.compress_ratio ?? 1), 1)),
      denseScores: node.attributes?.score_mask_stage === "after_dense_scores",
      keyWriteTokens: compressedOutputTokens({
        batch: options.batch ?? 1, sequence: options.sequence ?? 1,
        phase, ratio: Math.max(Number(node.attributes?.compress_ratio ?? 1), 1),
      }),
    } : { keyTokens: options.sequence ?? 1 }),
    heads: config?.dsaIndexHeads ?? 0,
    dim: config?.dsaIndexHeadDim ?? 0,
    queryTokens: tokens,
    budget: config?.dsaIndexTopk ?? 0,
    pool: 1,
    poolStage: "none",
    perHeadWeights: true,
    phase,
    b: bytesPerElement,
  }),
  minimax_sparse_indexer: ({ config, options, bytesPerElement, tokens, phase }) => ({
    heads: config?.sparseIndexHeads || 0,
    dim: config?.sparseIndexDim || 0,
    queryTokens: tokens,
    batch: options.batch ?? 1,
    keyTokens: indexSequence(options, phase),
    budget: (config?.sparseTopkBlocks || 0) * (config?.sparseBlockSize || 1),
    pool: config?.sparseBlockSize || 1,
    poolStage: "score",
    perHeadWeights: false,
    phase,
    b: bytesPerElement,
  }),
  lse_merge: ({ node, config, bytesPerElement, tokens }) => {
    const out = Array.isArray(node?.output_shape) ? node.output_shape : [];
    const heads = node?.attributes?.num_attention_heads ?? (out.length >= 2 && out.at(-2) > 0 ? out.at(-2) : config?.attentionHeads || 1);
    const valueDim = node?.attributes?.value_head_dim ?? (out.length >= 1 && out.at(-1) > 0 ? out.at(-1) : config?.valueHeadDim || config?.headDim || 1);
    return { tokens, heads, valueDim, bytesPerElement };
  },
};
