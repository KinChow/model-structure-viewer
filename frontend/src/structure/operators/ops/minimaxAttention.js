import { formulaForOperator } from "../formulas/index.js";
import { shapeFlow, shapesAndDims } from "../shapes.js";
import { moduleSpec, withShapeDims } from "../../layers/base.js";
import { operatorSpec, dimWidth, weightMatrixDecl } from "./operatorSpec.js";
import { cacheResidentDecl } from "./resident.js";
import { scaledDotProductTail } from "./attention.js";

function minimaxAttentionCommon(prefix, normalized, sparse, layerIndex = 0) {
  const { shapes, dims } = shapesAndDims(normalized);
  const indexerFormula = sparse ? formulaForOperator("minimax_sparse_indexer") : null;
  const heads = normalized.attentionHeads || 0;
  const kvHeads = normalized.kvHeads || heads;
  const headDim = normalized.headDim || 0;
  const qProjection = heads * headDim;
  const kvProjection = kvHeads * headDim;
  const indexHeads = normalized.sparseIndexHeads || kvHeads;
  const indexDim = normalized.sparseIndexDim || headDim;
  const indexProjection = indexHeads * indexDim;
  const disableIndexValue = normalized.sparseDisableIndexValue?.[layerIndex] ?? true;
  // index_k 是**单头共享**的（每 rank 复制一份），不是 index_heads 份：
  //   vLLM linear.py:1405-1414  output_sizes = [q, kv, kv, iq=heads·dim, ik=index_head_size]
  //   vLLM minimax_m3/amd/model.py:983  index_k = qkv[:, start : start + self.idx_head_dim]
  //   SGLang minimax_m3.py:632-639  index_qkv_proj = QKVParallelLinear(..., total_num_kv_heads=1,
  //                                   v_head_size=(0 if disable_index_value else idx_head_dim))
  // index_v 同为单头，且只在该层 sparse_disable_index_value=0 时才存在。
  const indexKeyProjection = indexDim;
  const indexValueProjection = disableIndexValue ? 0 : indexDim;
  const indexKvShape = `[batch, sequence, index kv heads=1, index head dimension=${indexDim}]`;
  const fusedWidth = qProjection + 2 * kvProjection
    + (sparse ? indexProjection + indexKeyProjection + indexValueProjection : 0);
  const fusedShape = `[batch, sequence, fused main QKV + index QKV=${fusedWidth}]`;
  const indexShape = `[batch, sequence, index heads=${indexHeads}, index head dimension=${indexDim}]`;
  const specs = [
    operatorSpec(`${prefix}.qkv_index_proj`, sparse ? "fused QKV + index projection" : "QKV projection", "linear", {
      ...shapeFlow(shapes.hidden, fusedShape),
      projection_layout: sparse ? ["q", "k", "v", "index_q", "index_k", ...(disableIndexValue ? [] : ["index_v"])] : ["q", "k", "v"],
      implementation: sparse
        ? ["vLLM.MinimaxM3QKVParallelLinearWithIndexer", "SGLang._FusedQKVIndexProj"]
        : ["vLLM.QKVParallelLinear", "SGLang.qkv_proj"],
      disable_index_value: disableIndexValue,
    }, { input: dims.hidden, output: [-1, -1, fusedWidth] }),
    operatorSpec(`${prefix}.qkv_index_split`, sparse ? "main/index QKV split" : "QKV split", "split", {
      ...shapeFlow(fusedShape, sparse ? `${shapes.attentionQuery}, ${shapes.attentionKey}, ${shapes.attentionValue}, ${indexShape}, ${indexKvShape}` : `${shapes.attentionQuery}, ${shapes.attentionKey}, ${shapes.attentionValue}`),
      split_sizes: sparse ? [qProjection, kvProjection, kvProjection, indexProjection, indexKeyProjection, ...(disableIndexValue ? [] : [indexValueProjection])] : [qProjection, kvProjection, kvProjection],
    }, { input: [-1, -1, fusedWidth], output: [-1, -1, qProjection] }),
    operatorSpec(`${prefix}.q_norm`, "Q Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(shapes.attentionQuery, shapes.attentionQuery), { input: dims.attentionQuery, output: dims.attentionQuery }),
    operatorSpec(`${prefix}.k_norm`, "K Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(shapes.attentionKey, shapes.attentionKey), { input: dims.attentionKey, output: dims.attentionKey }),
  ];
  if (sparse) {
    specs.push(
      operatorSpec(`${prefix}.rope`, "partial rotary position embedding", "rope", {
        ...shapeFlow(`${shapes.attentionQuery}, ${shapes.attentionKey}`, `${shapes.attentionQuery}, ${shapes.attentionKey}`),
        partial_rotary_factor: normalized.partialRotaryFactor,
        implementation: ["vLLM.MiniMaxM3Attention.rotary_emb", "SGLang.MiniMaxM3Attention.rotary_emb"],
      }, { input: dims.attentionQuery, output: dims.attentionQuery }),
      operatorSpec(`${prefix}.index_q_norm`, "index Q Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(indexShape, indexShape), { input: [-1, -1, indexHeads, indexDim], output: [-1, -1, indexHeads, indexDim] }),
      // index_k / index_rope 的 k 侧都是那颗**单头共享** index-k（vLLM
      // MiniMAXGemmaRMSNorm(self.idx_head_dim) 作用在 1 x idx_head_dim 上）。
      operatorSpec(`${prefix}.index_k_norm`, "index K Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(indexKvShape, indexKvShape), { input: [-1, -1, 1, indexDim], output: [-1, -1, 1, indexDim] }),
      operatorSpec(`${prefix}.index_rope`, "index partial rotary position embedding", "rope", {
        ...shapeFlow(`${indexShape}, ${indexKvShape}`, `${indexShape}, ${indexKvShape}`),
        partial_rotary_factor: normalized.partialRotaryFactor,
      }, { input: [-1, -1, indexHeads, indexDim], output: [-1, -1, indexHeads, indexDim] }),
      withShapeDims(moduleSpec(`${prefix}.indexer`, "MiniMax M3 block indexer", "indexer", {
        operator_id: "minimax_sparse_indexer",
        formula: indexerFormula.formula, explanation: indexerFormula.explanation,
        inputs: indexerFormula.inputs, outputs: indexerFormula.outputs,
        ...shapeFlow(`${indexShape}, ${indexKvShape}`, `[batch, sequence, selected blocks=${normalized.sparseTopkBlocks}]`),
        index_heads: indexHeads,
        index_head_dim: indexDim,
        topk_blocks: normalized.sparseTopkBlocks,
        block_size: normalized.sparseBlockSize,
        init_blocks: normalized.sparseInitBlock,
        local_blocks: normalized.sparseLocalBlock,
        score_type: normalized.sparseScoreType || "max",
        disable_index_value: disableIndexValue,
        index_selection_scope: "gqa_group",
        index_group_count: kvHeads,
        query_heads_per_group: heads / kvHeads,
        selection_shared_by_query_heads: true,
        index_key_heads: 1,
        block_score_reduction: "max",
        local_block_always_included: true,
        selection_budget_includes_local: true,
        index_value_path: disableIndexValue ? "disabled" : "enabled",
        dataflow_edges: [
          ["group_scores", "block_max"], ["block_max", "local_boost"],
          ["local_boost", "group_topk"], ["group_topk", "valid_block_ids"],
        ],
        implementation: ["vLLM.MiniMaxM3Indexer", "SGLang.Minimax sparse indexer"],
      }, [
        operatorSpec(`${prefix}.indexer.group_scores`, "per-GQA-group token scores", "identity", {
          checkpoint_module: false, semantic_role: "msa_group_scores",
          activation_materialization: "unknown", index_selection_scope: "gqa_group",
          formula: "S_r(i,j) = Q_idx,r(i) · K_idx(j) / sqrt(d_idx)",
        }, { input: [-1, -1, indexHeads, indexDim], output: [-1, -1, indexHeads, -1] }),
        operatorSpec(`${prefix}.indexer.block_max`, "block max pooling", "identity", {
          checkpoint_module: false, semantic_role: "msa_block_max",
          activation_materialization: "unknown", block_reduction: "amax",
          formula: "M_r(i,b) = max_{j in block b, j<=i} S_r(i,j)",
        }, { input: [-1, -1, indexHeads, -1], output: [-1, -1, indexHeads, -1] }),
        operatorSpec(`${prefix}.indexer.local_boost`, "local block inclusion", "identity", {
          checkpoint_module: false, semantic_role: "msa_local_block",
          activation_materialization: "unknown", local_block_always_included: true,
          formula: "boost local blocks before TopK",
        }, { input: [-1, -1, indexHeads, -1], output: [-1, -1, indexHeads, -1] }),
        operatorSpec(`${prefix}.indexer.group_topk`, "Top-k blocks per GQA group", "identity", {
          checkpoint_module: false, semantic_role: "msa_group_topk",
          activation_materialization: "unknown", selection_shared_by_query_heads: true,
          formula: "I_i(r) = TopK_b M_r(i,b)",
        }, { input: [-1, -1, indexHeads, -1], output: [-1, -1, indexHeads, normalized.sparseTopkBlocks] }),
        operatorSpec(`${prefix}.indexer.valid_block_ids`, "valid selected block ids", "identity", {
          checkpoint_module: false, semantic_role: "msa_valid_block_ids",
          activation_materialization: "unknown",
          formula: "drop future/empty ids; pass group-shared ids to sparse GQA",
        }, { input: [-1, -1, indexHeads, normalized.sparseTopkBlocks],
          output: [-1, -1, indexHeads, normalized.sparseTopkBlocks] }),
      ]), [-1, -1, indexHeads, indexDim], [-1, -1, indexHeads, normalized.sparseTopkBlocks]),
      operatorSpec(`${prefix}.sparse_attention`, "MiniMax M3 block-sparse GQA", "minimax_sparse_attention", {
        ...shapeFlow(`${shapes.attentionQuery}, selected KV blocks`, shapes.attentionContext),
        topk_blocks: normalized.sparseTopkBlocks,
        block_size: normalized.sparseBlockSize,
        local_blocks: normalized.sparseLocalBlock,
        init_blocks: normalized.sparseInitBlock,
        disable_index_value: disableIndexValue,
        selection_scope: "gqa_group",
        query_heads_per_group: heads / kvHeads,
        selected_blocks_per_group: normalized.sparseTopkBlocks,
        block_token_budget: normalized.sparseTopkBlocks * normalized.sparseBlockSize,
        selection_budget_includes_local: true,
        index_value_path: disableIndexValue ? "disabled" : "enabled",
        attention_kind: "minimax_m3_sparse_gqa",
        ...cacheResidentDecl({
          kvElements: 2 * kvHeads * (normalized.headDim || 0),
          // index cache 是**单头共享** index-k（K，V 仅在该层 disable_index_value=0 时存），
          // 不是 index_heads 份：SGLang minimax_m3.py index_kv/index_k pool 均 head_num=1、
          // head_dim=idx_head_dim（memory_pool.py:5433-5461）。此前误用 query 侧
          // sparseIndexHeads·sparseIndexDim(=4·128=512)，与本文件 874-881 单头建模自相矛盾。
          indexElements: indexKeyProjection + indexValueProjection,
        }),
        implementation: ["vLLM.MiniMaxM3SparseImpl", "SGLang.minimax_sparse_backend"],
      }, { input: dims.attentionQuery, output: dims.attentionContext }),
    );
    specs.push(operatorSpec(`${prefix}.o_proj`, "output projection", "linear", { ...shapeFlow(shapes.attentionContext, shapes.hidden), communication_role: "tp_attention_output" }, { input: dims.attentionContext, output: dims.hidden }));
  } else {
    specs.push(...scaledDotProductTail(prefix, shapes, dims, {
      ropeName: "partial rotary position embedding",
      rope: {
        partial_rotary_factor: normalized.partialRotaryFactor,
        implementation: ["vLLM.MiniMaxM3Attention.rotary_emb", "SGLang.MiniMaxM3Attention.rotary_emb"],
      },
      cacheResident: cacheResidentDecl({ kvElements: 2 * kvHeads * (normalized.headDim || 0) }),
    }));
  }
  return specs;
}

export function minimaxDenseAttentionOperatorSpecs(prefix, normalized) {
  return minimaxAttentionCommon(prefix, normalized, false);
}

export function minimaxSparseAttentionOperatorSpecs(prefix, normalized, layerIndex = 0) {
  return minimaxAttentionCommon(prefix, normalized, true, layerIndex);
}

export function minimaxM2AttentionOperatorSpecs(prefix, normalized, { fused = true } = {}) {
  const { shapes, dims } = shapesAndDims(normalized);
  const qProjection = (normalized.attentionHeads || 0) * (normalized.headDim || 0);
  const kvProjection = (normalized.kvHeads || normalized.attentionHeads || 0) * (normalized.headDim || 0);
  if (!fused) {
    return [
      operatorSpec(`${prefix}.q_proj`, "q projection", "linear", {
        ...shapeFlow(shapes.hidden, shapes.attentionQuery),
        bias: normalized.attentionBias,
        weightMatrices: [
          weightMatrixDecl("tp", { shape: [qProjection, dimWidth(dims.hidden)], split: "output" }),
          ...(normalized.attentionBias ? [weightMatrixDecl("tp", { shape: [qProjection], quantizable: false })] : []),
        ],
      }, { input: dims.hidden, output: dims.attentionQuery }),
      operatorSpec(`${prefix}.k_proj`, "k projection", "linear", {
        ...shapeFlow(shapes.hidden, shapes.attentionKey),
        bias: normalized.attentionBias,
        weightMatrices: [
          weightMatrixDecl("tp", { shape: [kvProjection, dimWidth(dims.hidden)], split: "output" }),
          ...(normalized.attentionBias ? [weightMatrixDecl("tp", { shape: [kvProjection], quantizable: false })] : []),
        ],
      }, { input: dims.hidden, output: dims.attentionKey }),
      operatorSpec(`${prefix}.v_proj`, "v projection", "linear", {
        ...shapeFlow(shapes.hidden, shapes.attentionValue),
        bias: normalized.attentionBias,
        weightMatrices: [
          weightMatrixDecl("tp", { shape: [kvProjection, dimWidth(dims.hidden)], split: "output" }),
          ...(normalized.attentionBias ? [weightMatrixDecl("tp", { shape: [kvProjection], quantizable: false })] : []),
        ],
      }, { input: dims.hidden, output: dims.attentionValue }),
      operatorSpec(`${prefix}.q_norm`, "Q RMSNorm", "rmsnorm", shapeFlow(shapes.attentionQuery, shapes.attentionQuery), {
        input: dims.attentionQuery,
        output: dims.attentionQuery,
        norm_type: normalized.qkNormType || "per_layer",
        implementation: ["Transformers QK RMSNorm"],
      }),
      operatorSpec(`${prefix}.k_norm`, "K RMSNorm", "rmsnorm", shapeFlow(shapes.attentionKey, shapes.attentionKey), {
        input: dims.attentionKey,
        output: dims.attentionKey,
        norm_type: normalized.qkNormType || "per_layer",
        implementation: ["Transformers QK RMSNorm"],
      }),
      ...scaledDotProductTail(prefix, shapes, dims, {
        ropeName: "partial rotary position embedding",
        rope: {
          rotary_dim: normalized.rotaryDim,
          partial_rotary_factor: normalized.partialRotaryFactor,
        },
        cacheResident: cacheResidentDecl({ kvElements: 2 * kvProjection }),
      }),
    ];
  }
  const fusedWidth = qProjection + 2 * kvProjection;
  const fusedShape = `[batch, sequence, fused qkv=${fusedWidth}]`;
  return [
    operatorSpec(`${prefix}.qkv_proj`, "fused QKV projection", "linear", {
      ...shapeFlow(shapes.hidden, fusedShape),
      projection_layout: ["q", "k", "v"],
      bias: normalized.attentionBias,
      implementation: ["vLLM fused QKV", "SGLang fused QKV"],
    }, { input: dims.hidden, output: [-1, -1, fusedWidth] }),
    operatorSpec(`${prefix}.qkv_split`, "QKV split", "attention_qkv_split", {
      ...shapeFlow(fusedShape, `${shapes.attentionQuery}, ${shapes.attentionKey}, ${shapes.attentionValue}`),
      split_sizes: [qProjection, kvProjection, kvProjection],
    }, { input: [-1, -1, fusedWidth], output: [-1, -1, qProjection] }),
    operatorSpec(`${prefix}.q_norm`, "Q RMSNorm", "rmsnorm", shapeFlow(shapes.attentionQuery, shapes.attentionQuery), {
      input: dims.attentionQuery,
      output: dims.attentionQuery,
      norm_type: normalized.qkNormType || "per_layer",
      implementation: ["vLLM QK RMSNorm", "SGLang QK RMSNorm"],
    }),
    operatorSpec(`${prefix}.k_norm`, "K RMSNorm", "rmsnorm", shapeFlow(shapes.attentionKey, shapes.attentionKey), {
      input: dims.attentionKey,
      output: dims.attentionKey,
      norm_type: normalized.qkNormType || "per_layer",
      implementation: ["vLLM QK RMSNorm", "SGLang QK RMSNorm"],
    }),
    ...scaledDotProductTail(prefix, shapes, dims, {
      ropeName: "partial rotary position embedding",
      rope: {
        rotary_dim: normalized.rotaryDim,
        partial_rotary_factor: normalized.partialRotaryFactor,
      },
      cacheResident: cacheResidentDecl({ kvElements: 2 * kvProjection }),
    }),
  ];
}
