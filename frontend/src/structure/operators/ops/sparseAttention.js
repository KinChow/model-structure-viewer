import { shapeFlow, shapesAndDims } from "../shapes.js";
import { indexerScheduleOf, indexShareSourceLayerOf, isIndexShareConfig } from "../../layers/schedule.js";
import { mlaPaths } from "../../archs/index.js";
import { moduleSpec } from "../../layers/base.js";
import { operatorSpec, dimWidth, weightMatrixDecl } from "./operatorSpec.js";
import { cacheResidentDecl } from "./resident.js";

export function qsaAttentionOperatorSpecs(prefix, normalized, layerIndex = 0) {
  // 2026-09-08 证据改判：glm5_next（GLM-5.3-Flash）主注意力是 MLA + DSA
  // indexer（modeling_glm5_next.py:739-741 "DeepSeek Sparse Attention (DSA)
  // indexer with k-pool compression"、:1473 mask 名 deepseek_sparse_attention），
  // 此前误入逐头 QSA 模板。差异：index_kpool=4 池化、qk_rope_head_dim=0。
  if ((normalized.kvLoraRank || 0) > 0) {
    return dsaAttentionOperatorSpecs(prefix, normalized, layerIndex);
  }
  const { shapes, dims } = shapesAndDims(normalized);
  const indexerHeads = normalized.qsaIndexerHeads ?? 0;
  const indexerKVHeads = normalized.qsaIndexerKVHeads ?? 0;
  const indexerDim = normalized.qsaIndexerHeadDim ?? 0;
  const budget = normalized.qsaIndexerBudget ?? 0;
  // Report Fig.3 and Transformers Qwen4ExpTextAttention: q_proj includes Q
  // and output gate. Preserve published checkpoint paths instead of inventing
  // a fused runtime qkv module (header revision de4b8e4d, layer 3).
  const heads = normalized.attentionHeads || 0;
  const kvHeads = normalized.kvHeads || heads;
  const headDim = normalized.headDim || 0;
  const qWidth = heads * headDim;
  const blockSize = Math.max(Number(normalized.qsaIndexerCompressRatio || 1), 1);
  const blockBudget = Math.floor(budget / blockSize);
  const tailMaxTokens = blockSize - 1;
  const indexQkWidth = (indexerHeads + indexerKVHeads) * indexerDim;
  const indexPrefix = `${prefix}.indexer`;
  const indexQ = [-1, -1, indexerHeads, indexerDim];
  const indexK = [-1, -1, indexerDim];
  const selectedShape = [-1, -1, budget + tailMaxTokens];
  // The parent owns execution; these children expose the forward mechanism and
  // own real checkpoint weights, as in the existing composite SDPA convention.
  const stage = (suffix, name, semanticRole, input, output, attributes = {}) => ({
    ...moduleSpec(`${indexPrefix}.${suffix}`, name, "stage", {
      semantic_role: semanticRole, cost_owner: indexPrefix, ...attributes,
    }), input_shape: input, output_shape: output,
  });
  const indexer = operatorSpec(indexPrefix, `QSA indexer (${blockBudget} blocks × ${blockSize} + tail)`, "qsa_indexer", {
    ...shapeFlow(shapes.hidden, `[batch, sequence, up to ${budget + tailMaxTokens} selected token indices]`),
    indexer_heads: indexerHeads, indexer_kv_heads: indexerKVHeads, indexer_head_dim: indexerDim,
    budget, block_budget: blockBudget, block_size: blockSize, tail_max_tokens: tailMaxTokens,
    compress_ratio: blockSize, selection_unit: "complete_block", output_unit: "token_indices",
    index_pipeline: ["index_qk_projection", "q_norm", "key_block_mean_pool", "k_norm",
      "query_and_block_position", "relu_score_sum", "block_topk", "block_expand", "tail_append"],
    dataflow_edges: [["index_qk_proj", "qk_split"], ["qk_split", "q_layernorm"],
      ["qk_split", "raw_key_cache"], ["raw_key_cache", "key_block_mean_pool"],
      ["key_block_mean_pool", "k_layernorm"], ["q_layernorm", "q_rope"],
      ["k_layernorm", "k_rope"], ["q_rope", "score"], ["k_rope", "score"],
      ["score", "block_select"], ["block_select", "block_expand"],
      ["block_expand", "tail_append"], ["visible_indices", "key_block_mean_pool"],
      ["visible_indices", "tail_append"]],
    dataflow_edge_relations: [
      { from: "visible_indices", to: "key_block_mean_pool", relation: "index-control", label: "complete causal blocks" },
      { from: "visible_indices", to: "tail_append", relation: "index-control", label: "visible tail" },
    ],
    implementation: ["transformers.Qwen4ExpTextQSAIndexer"],
    cost_assumption: "complete causal blocks; pool each complete key block once per forward; packed int32 index traffic; allocator padding not estimated",
  }, { input: dims.hidden, output: selectedShape });
  indexer.children = [
    operatorSpec(`${indexPrefix}.index_qk_proj`, "index query/key projection", "linear", {
      projection_layout: ["index_q", "index_k"], semantic_role: "qsa_index_qk_projection",
    }, { input: dims.hidden, output: [-1, -1, indexQkWidth] }),
    operatorSpec(`${indexPrefix}.qk_split`, "index Q/K split", "split", {
      split_sizes: [indexerHeads * indexerDim, indexerKVHeads * indexerDim],
    }, { input: [-1, -1, indexQkWidth], output: indexQ }),
    operatorSpec(`${indexPrefix}.q_layernorm`, "index query zero-centered RMSNorm", "gemma_rmsnorm", {}, { input: indexQ, output: indexQ }),
    stage("raw_key_cache", "raw index key cache", "qsa_raw_key_cache", indexK, indexK),
    stage("visible_indices", "causal visible token indices", "qsa_visible_indices", [-1, -1], [-1, -1], { external_input: true }),
    stage("key_block_mean_pool", "key block mean pool", "qsa_key_block_mean_pool", indexK, indexK, { block_size: blockSize, complete_blocks_only: true }),
    operatorSpec(`${indexPrefix}.k_layernorm`, "pooled key zero-centered RMSNorm", "gemma_rmsnorm", {
      token_axis: "complete_blocks",
    }, { input: indexK, output: indexK }),
    stage("q_rope", "index query partial RoPE", "qsa_query_rope", indexQ, indexQ, { rotary_dim: Math.min(normalized.rotaryDim || 0, indexerDim), position_source: "query_token" }),
    stage("k_rope", "pooled key partial RoPE", "qsa_key_rope", indexK, indexK, { rotary_dim: Math.min(normalized.rotaryDim || 0, indexerDim), position_source: "first_token_of_block" }),
    stage("score", "ReLU scores summed across index heads", "qsa_relu_score_sum", indexQ, [-1, -1], { reduction: "sum_over_index_heads", score_activation: "relu", no_gqa_group_selection: true }),
    stage("block_select", "complete-block Top-k", "qsa_block_topk", [-1, -1], [-1, -1, blockBudget], { block_budget: blockBudget }),
    stage("block_expand", "selected-block token expansion", "qsa_block_expand", [-1, -1, blockBudget], [-1, -1, budget], { tokens_per_block: blockSize }),
    stage("tail_append", "append visible incomplete-block tail", "qsa_tail_append", [-1, -1, budget], selectedShape, { tail_max_tokens: tailMaxTokens }),
  ];
  // Numeric -1 axes are structural, not a promise that every internal axis
  // equals the workload's text sequence length. Explain them without inventing
  // per-stage materialized allocations for a composite implementation.
  for (const child of indexer.children) {
    child.attributes.cost_owner = indexPrefix;
    child.attributes.activation_materialization = "unknown";
  }
  const semanticShapes = {
    raw_key_cache: ["[B, new_tokens, index_dim]", "[B, visible_tokens, index_dim]"],
    visible_indices: ["causal mask / position state", "[B, query, visible indices]"],
    key_block_mean_pool: ["[B, visible_tokens, index_dim]", `[B, floor(visible_tokens / ${blockSize}), index_dim]`],
    k_layernorm: ["[B, complete_blocks, index_dim]", "[B, complete_blocks, index_dim]"],
    k_rope: ["[B, complete_blocks, index_dim]", "[B, complete_blocks, index_dim]"],
    score: ["index Q + pooled K", "[B, query, complete causal blocks]"],
    block_select: ["complete causal block scores", `[B, query, up to ${blockBudget} block indices]`],
    block_expand: ["selected block indices", `[B, query, up to ${blockBudget * blockSize} token indices]`],
    tail_append: ["expanded indices + visible tail", `[B, query, up to ${budget + tailMaxTokens} token indices]`],
  };
  for (const child of indexer.children) {
    const shapes = semanticShapes[child.id.slice(indexPrefix.length + 1)];
    if (shapes) Object.assign(child.attributes, shapeFlow(...shapes));
  }
  return [
    operatorSpec(`${prefix}.q_proj`, "QSA query and output-gate projection", "linear", {
      projection_layout: ["q", "gate"], packing: "per_head_q_then_gate",
      implementation: ["transformers.Qwen4ExpTextAttention.q_proj"],
    }, { input: dims.hidden, output: [-1, -1, 2 * qWidth] }),
    operatorSpec(`${prefix}.q_gate_split`, "query / gate split", "split", {
      split_sizes: [headDim, headDim], split_axis: "per_head_last_dimension",
      heads, semantic_role: "qsa_query_gate_split",
    }, { input: [-1, -1, 2 * qWidth], output: dims.attentionQuery }),
    operatorSpec(`${prefix}.k_proj`, "key projection", "linear", {},
      { input: dims.hidden, output: dims.attentionKey }),
    operatorSpec(`${prefix}.v_proj`, "value projection", "linear", {},
      { input: dims.hidden, output: dims.attentionValue }),
    operatorSpec(`${prefix}.q_norm`, "Q zero-centered RMSNorm", "gemma_rmsnorm", shapeFlow(shapes.attentionQuery, shapes.attentionQuery), { input: dims.attentionQuery, output: dims.attentionQuery }),
    operatorSpec(`${prefix}.k_norm`, "K zero-centered RMSNorm", "gemma_rmsnorm", shapeFlow(shapes.attentionKey, shapes.attentionKey), { input: dims.attentionKey, output: dims.attentionKey }),
    operatorSpec(`${prefix}.rope`, "rotary position embedding", "rope", {
      ...shapeFlow(`${shapes.attentionQuery}, ${shapes.attentionKey}`, `${shapes.attentionQuery}, ${shapes.attentionKey}`),
      query_shape: shapes.attentionQuery,
      key_shape: shapes.attentionKey,
    }, { input: dims.attentionQuery, output: dims.attentionQuery }),
    indexer,
    operatorSpec(`${prefix}.sparse_attention`, "QSA sparse attention", "qsa_sparse_attention", {
      ...shapeFlow(`${shapes.attentionQuery}, selected K/V (blocks + tail)`, shapes.attentionContext),
      selected_tokens: budget,
      selected_tokens_max: budget + tailMaxTokens,
      block_size: blockSize,
      complete_block_budget: blockBudget,
      tail_max_tokens: tailMaxTokens,
      selection_rule: "complete blocks expanded to tokens, then visible tail tokens appended",
      attention_kind: "qsa",
      ...cacheResidentDecl({
        kvElements: (normalized.kvLoraRank != null && normalized.qkRopeHeadDim != null)
          ? (normalized.kvLoraRank + normalized.qkRopeHeadDim)
          : 2 * kvHeads * headDim,
        indexElements: indexerDim || 0,
      }),
      implementation: ["vLLM.Qwen4ExpQSAAttention", "SGLang.qwen4_exp qsa"],
    }, { input: dims.attentionQuery, output: dims.attentionContext }),
    operatorSpec(`${prefix}.output_gate`, "attention output gate", "attention_output_gate", {
      ...shapeFlow(`${shapes.attentionContext}, query gate`, shapes.attentionContext),
      activation: "sigmoid", semantic_role: "qsa_output_gate",
    }, { input: dims.attentionContext, output: dims.attentionContext }),
    operatorSpec(`${prefix}.o_proj`, "output projection", "linear", { ...shapeFlow(shapes.attentionContext, shapes.hidden), communication_role: "tp_attention_output" }, { input: dims.attentionContext, output: dims.hidden }),
  ];
}

// DeepSeek V3.2/GLM DSA 共用一份 MLA + indexer 语义；vLLM/SGLang 的融合方式只记录在 implementation。
function dsaAttentionOperatorSpecs(prefix, normalized, layerIndex) {
  const { shapes, dims } = shapesAndDims(normalized);
  const paths = mlaPaths(normalized);
  const heads = normalized.attentionHeads || 0;
  const qRank = normalized.qLoraRank || 0;
  const kvRank = normalized.kvLoraRank || 0;
  const qkNope = normalized.qkNopeHeadDim || 0;
  const ropeDim = normalized.qkRopeHeadDim || 0;
  const qkDim = qkNope + ropeDim;
  const valueDim = normalized.valueHeadDim || normalized.headDim || 0;
  const indexHeads = normalized.dsaIndexHeads ?? 0;
  const indexDim = normalized.dsaIndexHeadDim ?? 0;
  const budget = normalized.dsaIndexTopk ?? 0;
  const kpool = normalized.dsaIndexKpool ?? 1;
  const indexerMode = indexerScheduleOf(normalized)?.[layerIndex] || "compute";
  const indexShare = isIndexShareConfig(normalized);
  const indexSource = indexShare ? indexShareSourceLayerOf(normalized, layerIndex) : null;
  const qLatentShape = `[batch, sequence, q latent=${qRank}]`;
  const kvLatentShape = `[batch, sequence, kv latent=${kvRank}, rope=${ropeDim}]`;
  const qShape = `[batch, sequence, attention heads=${heads}, head dimension=${qkDim}]`;
  const kShape = `[batch, sequence, attention heads=${heads}, head dimension=${qkDim}]`;
  const vShape = `[batch, sequence, attention heads=${heads}, value head dimension=${valueDim}]`;
  return [
    operatorSpec(`${prefix}.q_a_proj`, "query down projection", "mla_query_compress", {
      ...shapeFlow(shapes.hidden, qLatentShape),
      implementation: ["vLLM.q_a_proj", "SGLang.q_a_proj"],
      // P4-2：只有 q_a 一个矩阵 —— extractor ctx 里的 norm 键未被 counts 函数
      // 消费（q_a_norm 是独立 rmsnorm 叶，memory 教训 3：融合内已有的不再发独立叶
      // 的反向情形：独立 norm 叶在场，组合叶不再计）。
      weightMatrices: [
        weightMatrixDecl("tp", { shape: [qRank, dimWidth(dims.hidden)], split: "output" }),
      ],
    }, { input: dims.hidden, output: [-1, -1, qRank] }),
    operatorSpec(`${prefix}.${paths.qNorm}`, "query latent RMSNorm", "rmsnorm", shapeFlow(qLatentShape, qLatentShape), { input: [-1, -1, qRank], output: [-1, -1, qRank] }),
    operatorSpec(`${prefix}.q_b_proj`, "query up projection", "linear", {
      ...shapeFlow(qLatentShape, qShape),
      implementation: ["vLLM.q_b_proj", "SGLang.q_b_proj"],
    }, { input: [-1, -1, qRank], output: [-1, -1, heads, qkDim] }),
    operatorSpec(`${prefix}.${paths.kvProjection}`, "KV compression projection", "mla_kv_compress", {
      ...shapeFlow(shapes.hidden, kvLatentShape),
      implementation: ["vLLM.kv_a_proj_with_mqa", "SGLang.kv_a_proj_with_mqa"],
      kv_lora_rank: kvRank,
      qk_rope_head_dim: ropeDim,
      weightMatrices: [weightMatrixDecl("tp", { shape: [kvRank + ropeDim, dimWidth(dims.hidden)], split: "output" })],
    }, { input: dims.hidden, output: [-1, -1, kvRank + ropeDim] }),
    operatorSpec(`${prefix}.kv_split`, "KV latent and rope split", "mla_kv_split", {
      ...shapeFlow(kvLatentShape, `[batch, sequence, kv latent=${kvRank}], [batch, sequence, rope=${ropeDim}]`),
      split_sizes: [kvRank, ropeDim],
    }, { input: [-1, -1, kvRank + ropeDim], output: [-1, -1, kvRank] }),
    operatorSpec(`${prefix}.${paths.kvNorm}`, "KV latent RMSNorm", "rmsnorm", shapeFlow(`[batch, sequence, kv latent=${kvRank}]`, `[batch, sequence, kv latent=${kvRank}]`), { input: [-1, -1, kvRank], output: [-1, -1, kvRank] }),
    operatorSpec(`${prefix}.kv_b_proj`, "KV expansion projection", "linear", {
      ...shapeFlow(`[batch, sequence, kv latent=${kvRank}]`, `${kShape}, ${vShape}`),
      implementation: ["vLLM.kv_b_proj", "SGLang.kv_b_proj"],
      qk_nope_head_dim: qkNope,
      value_head_dim: valueDim,
    }, { input: [-1, -1, kvRank], output: [-1, -1, heads, qkNope + valueDim] }),
    operatorSpec(`${prefix}.rope`, "rotary position embedding", "rope", {
      ...shapeFlow(`${qShape}, ${kShape}`, `${qShape}, ${kShape}`),
      qk_rope_head_dim: ropeDim,
      implementation: ["vLLM.DeepseekV32 rotary_emb", "SGLang.Deepseek rotary_emb"],
    }, { input: [-1, -1, heads, qkDim], output: [-1, -1, heads, qkDim] }),
    ...(indexShare && indexerMode === "reuse"
      ? [operatorSpec(`${prefix}.index_reuse`, "shared top-k index reference", "index_reuse", {
          ...shapeFlow(`[batch, sequence, selected=${budget}]`, `[batch, sequence, selected=${budget}]`),
          semantic_role: "index_reuse",
          indexer_mode: "reuse",
          index_source_layer: indexSource,
          index_source_layer_id: `${prefix.replace(/\.\d+(\.[^.]+)$/, `.${indexSource}$1`)}.indexer`,
          index_budget: budget,
          index_storage: "alias",
          index_storage_lifetime: "current query; not autoregressive KV",
          index_storage_dtype: "implementation-dependent",
          implementation: ["transformers.GlmMoeDsaAttention.prev_topk_indices"],
        }, { input: [-1, -1, budget], output: [-1, -1, budget] })]
      : [
          // DSA published modules use physical checkpoint paths wq_b / wk /
          // weights_proj (Transformers GlmMoeDsaIndexer and DeepseekV32Indexer).
          // Keep those canonical IDs instead of the generic q_proj alias so
          // production skeleton truth binds the real tensors exactly once.
          operatorSpec(`${prefix}.indexer.wq_b`, "indexer query projection", "linear", {
            ...shapeFlow(qLatentShape, `[batch, sequence, index heads=${indexHeads}, index head dimension=${indexDim}]`),
            implementation: ["vLLM.Indexer.wq_b", "SGLang.Indexer.wq_b"],
          }, { input: [-1, -1, qRank], output: [-1, -1, indexHeads, indexDim] }),
          operatorSpec(`${prefix}.indexer.wk`, "indexer key projection", "linear", {
            ...shapeFlow(shapes.hidden, `[batch, sequence, index head dimension=${indexDim}]`),
            implementation: ["Transformers.GlmMoeDsaIndexer.wk", "SGLang.Indexer.wk"],
          }, { input: dims.hidden, output: [-1, -1, indexDim] }),
          operatorSpec(`${prefix}.indexer.weights_proj`, "indexer head-weight projection", "linear", {
            ...shapeFlow(shapes.hidden, `[batch, sequence, index heads=${indexHeads}]`),
            implementation: ["Transformers.GlmMoeDsaIndexer.weights_proj", "SGLang.Indexer.weights_proj"],
          }, { input: dims.hidden, output: [-1, -1, indexHeads] }),
          operatorSpec(`${prefix}.indexer.k_norm`, "indexer key LayerNorm", "rmsnorm", {
            ...shapeFlow(`[batch, sequence, index head dimension=${indexDim}]`, `[batch, sequence, index head dimension=${indexDim}]`),
            affine_bias: true,
            implementation: ["vLLM.Indexer.k_norm", "SGLang.Indexer.k_norm"],
          }, { input: [-1, -1, indexDim], output: [-1, -1, indexDim] }),
          operatorSpec(`${prefix}.indexer`, kpool > 1 ? "DSA indexer (k-pool)" : "DSA indexer", kpool > 1 ? "dsa_kpool_indexer" : "dsa_indexer", {
            ...shapeFlow(shapes.hidden, `[batch, sequence, selected=${budget}]`),
            indexer_heads: indexHeads,
            indexer_head_dim: indexDim,
            budget,
            index_kpool: kpool > 1 ? kpool : undefined,
            indexer_mode: indexerMode,
            reuse_previous_indices: indexerMode === "reuse",
            implementation: kpool > 1
              ? ["vLLM.SparseAttnIndexerKpool", "SGLang.dsa_indexer kpool"]
              : ["vLLM.SparseAttnIndexer", "SGLang.dsa_indexer"],
          }, { input: dims.hidden, output: [-1, -1, budget] }),
        ]),
    operatorSpec(`${prefix}.sparse_attention`, "DSA sparse MLA attention", "dsa_sparse_mla", {
      ...shapeFlow(`${qShape}, selected ${kShape}, selected ${vShape}`, `[batch, sequence, attention heads=${heads}, value head dimension=${valueDim}]`),
      selected_tokens: budget,
      attention_kind: "dsa_sparse_mla",
      indexer_mode: indexerMode,
      index_kpool: kpool > 1 ? kpool : undefined,
      ...cacheResidentDecl({
        // 每层保留独立 MLA latent；IndexShare shared 层没有自己的 index key cache。
        kvElements: kvRank + ropeDim,
        indexElements: indexSource == null ? indexDim || 0 : 0,
        // 边际 + 逐 dtype（Bug1 修复，对齐 dsv4_sparse_mla 768-779）：MLA latent bf16 随 token 增长；
        // DSA index 键 = fp8(1B)+E8M0 尺度(4B/128)（SGLang 硬编码 uint8，非 bf16）。无滑窗，growth==full。
        growthKvElements: kvRank + ropeDim,
        growthIndexElements: indexSource == null ? indexDim || 0 : 0,
        kvDtype: "BF16",
        indexDtype: "F8_E8M0S128",
      }),
      implementation: ["vLLM.DeepseekV32MLAAttention", "SGLang.RadixAttention + DSA backend"],
    }, { input: [-1, -1, heads, qkDim], output: [-1, -1, heads, valueDim] }),
    operatorSpec(`${prefix}.o_proj`, "output projection", "linear", {
      ...shapeFlow(`[batch, sequence, attention heads=${heads}, value head dimension=${valueDim}]`, shapes.hidden),
      implementation: ["vLLM.o_proj", "SGLang.o_proj"],
      communication_role: "tp_attention_output",
    }, { input: [-1, -1, heads, valueDim], output: dims.hidden }),
  ];
}
