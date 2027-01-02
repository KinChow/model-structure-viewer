import { formulaForOperator } from "../formulas/index.js";
import { shapeFlow } from "../shapes.js";
import { tensorDims } from "../../config/dims.js";
import { recipeFlag } from "../../archs/index.js";
import { moduleSpec, withShapeDims } from "../../ir/spec.js";
import { operatorSpec, dimWidth, weightMatrixDecl } from "./operatorSpec.js";
import { cacheResidentDecl } from "./resident.js";

function shapesForHidden(normalized) {
  return `[batch, sequence, hidden size=${normalized.hiddenSize ?? "unknown"}]`;
}

/**
 * Step 1: Select layer source roles (compressor, indexer, sparse/HCA/SWA mode,
 * cache dtypes, and nested APE layout) from normalized config & layer index.
 */
function resolveCompressedLayerRole(normalized, layerIndex) {
  const ratio = normalized.compressRatios?.[layerIndex] ?? 0;
  const kvSourceLayerIds = normalized.kvSourceLayerIds;
  const indexSourceLayerIds = normalized.indexSourceLayerIds;
  const emitCompressor = Array.isArray(kvSourceLayerIds)
    ? kvSourceLayerIds.includes(layerIndex)
    : ratio > 1;
  const emitIndexer = (Array.isArray(indexSourceLayerIds) && indexSourceLayerIds.includes(layerIndex))
    || ratio === 4;
  // Sparse CSA/CSA2 covers ratio in {1, 2, 4}; ratio=128 is dense HCA; ratio=0 is SWA.
  const isSparse = ratio > 0 && ratio !== 128;
  const ownsIndexKey = emitCompressor && emitIndexer;
  const kvDtype = normalized.kvCacheDtype || "BF16";
  const kvCacheDtype = kvDtype === "F4" ? "F4_E4M3S16" : kvDtype;
  const indexCacheDtype = kvDtype === "F4" ? "F4_E8M0S32" : kvDtype;
  const hasCompressorApe = recipeFlag(normalized, "compressorApe");
  // SGLang Compressor coff = 1 + (ratio == 4) for nested V4 APE; flat V4.1 retains ratio > 1 ? 2 : 1.
  const compCoff = hasCompressorApe ? (ratio === 4 ? 2 : 1) : (ratio > 1 ? 2 : 1);
  return {
    ratio,
    emitCompressor,
    emitIndexer,
    isSparse,
    ownsIndexKey,
    kvDtype,
    kvCacheDtype,
    indexCacheDtype,
    hasCompressorApe,
    compCoff,
  };
}

/**
 * Step 2: Declare resident & marginal cache entries for sparse MLA, HCA, or SWA.
 * Evidence: docs/details/evidence/structure/deepseek_v41_tensor_identity.md
 */
function compressedAttentionCacheDecl(role, normalized) {
  const headDim = normalized.headDim;
  const indexDim = normalized.dsaIndexHeadDim;
  if (role.isSparse) {
    return cacheResidentDecl({
      kvElements: headDim + (role.emitCompressor ? (2 * 2 * headDim) / role.ratio : 0),
      indexElements: role.ownsIndexKey ? (indexDim || 0) : 0,
      growthKvElements: role.emitCompressor ? headDim / role.ratio : 0,
      growthIndexElements: role.ownsIndexKey ? (indexDim || 0) / role.ratio : 0,
      kvDtype: role.kvCacheDtype,
      indexDtype: role.indexCacheDtype,
    });
  }
  if (role.ratio === 128) {
    return cacheResidentDecl({
      kvElements: headDim + (2 * headDim) / role.ratio,
      growthKvElements: headDim / role.ratio,
      kvDtype: role.kvDtype,
    });
  }
  return cacheResidentDecl({
    kvElements: headDim,
    growthKvElements: 0,
    kvDtype: role.kvDtype,
  });
}

function buildCompressorAndIndexerSpecs(prefix, role, normalized, dims, ctx) {
  const specs = [];
  const { headDim, qRank, qLatent, indexHeads, indexDim, budget } = ctx;
  if (role.emitCompressor) {
    if (!role.hasCompressorApe) {
      specs.push(operatorSpec(`${prefix}.compressor`, "compressed KV/state compressor", "mla_kv_compress", {
        ...shapeFlow(shapesForHidden(normalized), `[compressed sequence=ceil(sequence/${role.ratio}), state dimension]`),
        compress_ratio: role.ratio,
        implementation: ["vLLM.DeepseekCompressor", "SGLang.Compressor.wkv_gate"],
        cache_role: "compressed_kv_and_score_state",
        weightMatrices: [
          weightMatrixDecl("tp", { shape: [2 * role.compCoff * headDim, dimWidth(dims.hidden)], split: "output" }),
        ],
      }, { input: dims.hidden, output: [-1, -1, 2 * role.compCoff * headDim] }));
    } else {
      const compressorId = `${prefix}.compressor`;
      const compressorWidth = role.compCoff * headDim;
      const compressorFormula = formulaForOperator("mla_kv_compress");
      const compressorChildren = [
        operatorSpec(`${compressorId}.kv_proj`, "compressor KV projection", "linear", {
          ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, compressor width=${compressorWidth}]`),
          projection_role: "compressor_kv",
          implementation: ["transformers.DeepseekV4CSACompressor.kv_proj", "vLLM.DeepseekCompressor.kv_proj"],
        }, { input: dims.hidden, output: [-1, -1, compressorWidth] }),
        operatorSpec(`${compressorId}.gate_proj`, "compressor gate projection", "linear", {
          ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, compressor width=${compressorWidth}]`),
          projection_role: "compressor_gate",
          implementation: ["transformers.DeepseekV4CSACompressor.gate_proj", "vLLM.DeepseekCompressor.gate_proj"],
        }, { input: dims.hidden, output: [-1, -1, compressorWidth] }),
        operatorSpec(`${compressorId}.position_bias`, "compressor position bias", "dsv4_position_bias", {
          checkpoint_module: true,
          semantic_role: "compressor_position_bias",
          compress_ratio: role.ratio,
          position_bias_shape: [role.ratio, compressorWidth],
          weightMatrices: [weightMatrixDecl("replicated", {
            shape: [role.ratio, compressorWidth], quantizable: false, param_dtype: "compressor_ape",
          })],
        }, { input: [role.ratio, compressorWidth], output: [role.ratio, compressorWidth] }),
        operatorSpec(`${compressorId}.window_reduce`, "compressor gated window reduction", "identity", {
          checkpoint_module: false,
          semantic_role: "compressor_window_reduce",
          operator_id: "dsv4_window_reduce",
          reduction: "softmax(gate + position_bias) weighted sum over complete compression windows",
          compress_ratio: role.ratio,
          reduction_width: headDim,
          overlap_width: role.ratio === 4 ? headDim : 0,
        }, { input: [-1, -1, compressorWidth], output: [-1, -1, headDim] }),
        operatorSpec(`${compressorId}.kv_norm`, "compressor latent RMSNorm", "rmsnorm",
          {
            ...shapeFlow(`[batch, compressed sequence=⌊sequence/${role.ratio}⌋, head dimension=${headDim}]`,
              `[batch, compressed sequence=⌊sequence/${role.ratio}⌋, head dimension=${headDim}]`),
            compression_output_ratio: role.ratio,
            implementation: ["transformers.DeepseekV4CSACompressor.kv_norm", "vLLM.DeepseekCompressor.kv_norm"],
          },
          { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
        operatorSpec(`${compressorId}.rotary_emb`, "compressor rotary position embedding", "dsv4_compression_rope", {
          checkpoint_module: true,
          semantic_role: "compressor_rope",
          compress_ratio: role.ratio,
          compression_rope_dim: Math.min(headDim, normalized.qkRopeHeadDim || headDim),
          rope_roles: ["compressed_key"],
          position_encoding: "compress_rope",
          implementation: ["transformers.DeepseekV4CSACompressor.rotary_emb"],
        }, { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
      ];
      const compressorEdges = [
        ["kv_proj", "window_reduce"], ["gate_proj", "window_reduce"], ["position_bias", "window_reduce"],
        ["window_reduce", "kv_norm"], ["kv_norm", "rotary_emb"], ["rotary_emb", compressorId],
      ];
      if (role.emitIndexer) {
        compressorChildren.push(compressedIndexer({
          normalized, compressorId, dims, indexDim, indexHeads, budget, qRank, qLatent, ratio: role.ratio,
        }));
        compressorEdges.push(["indexer", compressorId]);
      }
      specs.push(withShapeDims(moduleSpec(compressorId, "compressed KV/state compressor", "compressor", {
        operator_id: "mla_kv_compress",
        billing_mode: "children",
        formula: compressorFormula?.formula,
        explanation: compressorFormula?.explanation,
        inputs: compressorFormula?.inputs,
        outputs: compressorFormula?.outputs,
        ...shapeFlow(shapesForHidden(normalized), `[compressed sequence=ceil(sequence/${role.ratio}), state dimension]`),
        compress_ratio: role.ratio,
        implementation: ["transformers.DeepseekV4CSACompressor", "vLLM.DeepseekCompressor"],
        cache_role: "compressed_kv_and_score_state",
        dataflow_edges: compressorEdges,
        dataflow_edge_relations: role.emitIndexer
          ? [{ from: "indexer", to: compressorId, relation: "index-control", label: "selected compressed blocks" }]
          : [],
      }, compressorChildren), dims.hidden, [-1, -1, 2 * compressorWidth]));
    }
  }

  if (role.emitIndexer && !role.hasCompressorApe) {
    specs.push(
      operatorSpec(`${prefix}.indexer.weights_proj`, "indexer weight projection", "linear", {
        ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, index heads=${indexHeads}]`),
        implementation: ["vLLM.DeepseekV4Indexer.weights_proj", "SGLang.C4Indexer"],
      }, { input: dims.hidden, output: [-1, -1, indexHeads] }),
      operatorSpec(`${prefix}.indexer.q_proj`, "indexer query projection", "linear", {
        ...shapeFlow(qLatent, `[batch, sequence, index heads=${indexHeads}, index head dimension=${indexDim}]`),
        implementation: ["vLLM.DeepseekV4Indexer.wq_b", "SGLang.C4Indexer"],
      }, { input: [-1, -1, qRank], output: [-1, -1, indexHeads, indexDim] }),
      operatorSpec(`${prefix}.indexer`, "DeepSeek V4.1 sparse indexer", "dsv4_indexer", {
        ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, selected=${budget}]`),
        indexer_heads: indexHeads,
        indexer_head_dim: indexDim,
        budget,
        compress_ratio: role.ratio,
        implementation: ["vLLM.DeepseekV4Indexer", "SGLang.C4Indexer"],
      }, { input: dims.hidden, output: [-1, -1, budget] }),
    );
  }
  return specs;
}

function buildCoreAttentionSpec(prefix, role, normalized, ctx) {
  const { headDim, query, budget } = ctx;
  // Per-head FP32 attention sink (SGLang models/deepseek_v4.py:708).
  const attnSinkMatrices = [weightMatrixDecl("replicated", {
    shape: [normalized.attentionHeads || 0],
    quantizable: false,
    param_dtype: "attn_sink",
  })];
  const cacheDecl = compressedAttentionCacheDecl(role, normalized);
  const headDims = [-1, -1, normalized.attentionHeads, headDim];
  if (role.isSparse) {
    return operatorSpec(`${prefix}.attention`, "C4 sparse MLA attention", "dsv4_sparse_mla", {
      ...shapeFlow(`${query}, selected compressed KV`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      selected_tokens: budget,
      compress_ratio: role.ratio,
      attention_kind: "dsv4_sparse_mla",
      ...cacheDecl,
      implementation: ["vLLM.DeepseekV4FlashMLAAttention", "SGLang.RadixAttention + DSV4 backend"],
      weightMatrices: attnSinkMatrices,
    }, { input: headDims, output: headDims });
  }
  if (role.ratio === 128) {
    return operatorSpec(`${prefix}.attention`, "compressed MLA attention", "dsv4_compressed_attention", {
      ...shapeFlow(`${query}, compressed KV`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      compress_ratio: role.ratio,
      attention_kind: "dsv4_compressed_mla",
      ...cacheDecl,
      implementation: ["vLLM.DeepseekV4FlashMLAAttention", "SGLang.MQALayer"],
      weightMatrices: attnSinkMatrices,
    }, { input: headDims, output: headDims });
  }
  return operatorSpec(`${prefix}.attention`, "sliding-window MQA", "dsv4_swa_attention", {
    ...shapeFlow(`${query}, KV window`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
    sliding_window: normalized.slidingWindow,
    compress_ratio: role.ratio,
    attention_kind: "dsv4_swa_mqa",
    ...cacheDecl,
    implementation: ["vLLM.DeepseekV4SWACache", "SGLang.RadixAttention"],
    weightMatrices: attnSinkMatrices,
  }, { input: headDims, output: headDims });
}

function buildOutputProjectionSpecs(prefix, normalized, dims, ctx) {
  const { headDim, qRank, qLatent, groups, outputRank, outputLatent } = ctx;
  const headDims = [-1, -1, normalized.attentionHeads, headDim];
  return [
    operatorSpec(`${prefix}.inverse_rope`, "inverse output rotary transform", "rope", {
      ...shapeFlow(`[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      phase: "output_inverse_rope",
    }, { input: headDims, output: headDims }),
    operatorSpec(`${prefix}.wo_a`, "output low-rank projection", "linear", {
      ...shapeFlow(`[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`, outputLatent),
      projection_role: "wo_a",
      output_groups: groups,
      output_rank: outputRank,
      implementation: ["vLLM.wo_a", "SGLang.wo_a"],
      weightMatrices: [weightMatrixDecl("tp", {
        shape: [(groups || 0) * (outputRank || 0), ((normalized.attentionHeads || 0) * (headDim || 0)) / Math.max(groups || 1, 1)],
        split: "output",
      })],
    }, { input: headDims, output: [-1, -1, groups, outputRank] }),
    ...(normalized.useGatedAttn
      ? [
          operatorSpec(`${prefix}.gate_proj`, "attention output gate projection", "linear", {
            ...shapeFlow(normalized.gatedAttnUseQLora ? qLatent : shapesForHidden(normalized), outputLatent),
            semantic_role: "attention_output_gate_projection",
            weightMatrices: [weightMatrixDecl("tp", {
              shape: [(groups || 0) * (outputRank || 0), normalized.gatedAttnUseQLora ? (qRank || 0) : dimWidth(dims.hidden)],
              split: "output",
            })],
          }, {
            input: normalized.gatedAttnUseQLora ? [-1, -1, qRank] : dims.hidden,
            output: [-1, -1, groups, outputRank],
          }),
          operatorSpec(`${prefix}.output_gate`, "attention output gate", "mla_output_gate", {
            ...shapeFlow(`${outputLatent}, ${outputLatent}`, outputLatent),
            checkpoint_module: false,
          }, { input: [-1, -1, groups, outputRank], output: [-1, -1, groups, outputRank] }),
        ]
      : []),
    operatorSpec(`${prefix}.wo_b`, "output hidden projection", "linear", {
      ...shapeFlow(outputLatent, shapesForHidden(normalized)),
      projection_role: "wo_b",
      communication_role: "tp_attention_output",
      implementation: ["vLLM.wo_b", "SGLang.wo_b"],
    }, { input: [-1, -1, groups, outputRank], output: dims.hidden }),
  ];
}

// Step 3: Compose the canonical DeepSeek V4 / V4.1 compressed MLA operator chain.
export function deepseekV4AttentionOperatorSpecs(prefix, normalized, layerIndex = 0) {
  const dims = tensorDims(normalized);
  const role = resolveCompressedLayerRole(normalized, layerIndex);
  const qRank = normalized.qLoraRank;
  const headDim = normalized.headDim;
  const groups = normalized.oGroups;
  const outputRank = normalized.oLoraRank;
  const ctx = {
    qRank,
    headDim,
    groups,
    outputRank,
    indexHeads: normalized.dsaIndexHeads,
    indexDim: normalized.dsaIndexHeadDim,
    budget: normalized.dsaIndexTopk,
    qLatent: `[batch, sequence, q latent=${qRank ?? "unknown"}]`,
    kvLatent: `[batch, sequence, kv latent=${headDim ?? "unknown"}]`,
    query: `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim ?? "unknown"}]`,
    outputLatent: `[batch, sequence, output groups=${groups ?? "unknown"}, output rank=${outputRank ?? "unknown"}]`,
  };

  return [
    operatorSpec(`${prefix}.fused_wqa_wkv`, "fused q/kv projection", "linear", {
      ...shapeFlow(shapesForHidden(normalized), `${ctx.qLatent}, ${ctx.kvLatent}`),
      projection_layout: ["q_lora", "kv"],
      q_lora_rank: qRank,
      kv_head_dim: headDim,
      implementation: ["vLLM.fused_wqa_wkv", "SGLang.wqkv_a or wq_a+wkv"],
    }, { input: dims.hidden, output: [-1, -1, (qRank || 0) + (headDim || 0)] }),
    operatorSpec(`${prefix}.qkv_split`, "q/kv latent split", "split", {
      ...shapeFlow(`${ctx.qLatent}, ${ctx.kvLatent}`, `${ctx.qLatent}, ${ctx.kvLatent}`),
      split_sizes: [qRank, headDim],
      implementation: ["vLLM.split_qkv_and_norm", "SGLang._compute_q_a/_compute_kv"],
    }, { input: [-1, -1, (qRank || 0) + (headDim || 0)], output: [-1, -1, qRank || 0] }),
    operatorSpec(`${prefix}.q_norm`, "query latent RMSNorm", "rmsnorm", shapeFlow(ctx.qLatent, ctx.qLatent), { input: [-1, -1, qRank], output: [-1, -1, qRank] }),
    operatorSpec(`${prefix}.kv_norm`, "KV latent RMSNorm", "rmsnorm", shapeFlow(ctx.kvLatent, ctx.kvLatent), { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
    operatorSpec(`${prefix}.q_proj`, "query expansion projection", "linear", {
      ...shapeFlow(ctx.qLatent, ctx.query),
      projection_role: "wq_b",
      implementation: ["vLLM.wq_b", "SGLang.wq_b"],
    }, { input: [-1, -1, qRank], output: [-1, -1, normalized.attentionHeads, headDim] }),
    operatorSpec(`${prefix}.rope`, "query/KV rotary position embedding", "rope", {
      ...shapeFlow(`${ctx.query}, ${ctx.kvLatent}`, `${ctx.query}, ${ctx.kvLatent}`),
      qk_rope_head_dim: normalized.qkRopeHeadDim,
      compress_ratio: role.ratio,
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }),
    ...buildCompressorAndIndexerSpecs(prefix, role, normalized, dims, ctx),
    buildCoreAttentionSpec(prefix, role, normalized, ctx),
    ...buildOutputProjectionSpecs(prefix, normalized, dims, ctx),
  ];
}

function compressedIndexer({ normalized, compressorId, dims, indexDim, indexHeads, budget, qRank, qLatent, ratio }) {
  const indexerId = `${compressorId}.indexer`;
  const indexerWidth = 2 * (indexDim || 0);
  const indexerFormula = formulaForOperator("dsv4_indexer");
  const scorerId = `${indexerId}.scorer`;
  const indexerChildren = [
    operatorSpec(`${indexerId}.kv_proj`, "indexer KV projection", "linear", {
      ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, indexer width=${indexerWidth}]`),
      projection_role: "indexer_kv",
      implementation: ["transformers.DeepseekV4Indexer.kv_proj"],
    }, { input: dims.hidden, output: [-1, -1, indexerWidth] }),
    operatorSpec(`${indexerId}.gate_proj`, "indexer gate projection", "linear", {
      ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, indexer width=${indexerWidth}]`),
      projection_role: "indexer_gate",
      implementation: ["transformers.DeepseekV4Indexer.gate_proj"],
    }, { input: dims.hidden, output: [-1, -1, indexerWidth] }),
    operatorSpec(`${indexerId}.position_bias`, "indexer position bias", "dsv4_position_bias", {
      checkpoint_module: true,
      semantic_role: "indexer_position_bias",
      compress_ratio: 4,
      position_bias_shape: [4, indexerWidth],
      weightMatrices: [weightMatrixDecl("replicated", {
        shape: [4, indexerWidth], quantizable: false, param_dtype: "compressor_ape",
      })],
    }, { input: [4, indexerWidth], output: [4, indexerWidth] }),
    operatorSpec(`${indexerId}.window_reduce`, "indexer gated window reduction", "identity", {
      checkpoint_module: false,
      semantic_role: "compressor_window_reduce",
      operator_id: "dsv4_window_reduce",
      reduction: "softmax(gate + position_bias) weighted sum over complete index windows",
      compress_ratio: 4,
      reduction_width: indexDim,
      overlap_width: indexDim,
    }, { input: [-1, -1, indexerWidth], output: [-1, -1, indexDim] }),
    operatorSpec(`${indexerId}.kv_norm`, "indexer latent RMSNorm", "rmsnorm", {
      ...shapeFlow(`[batch, compressed sequence=⌊sequence/4⌋, index head dimension=${indexDim}]`,
        `[batch, compressed sequence=⌊sequence/4⌋, index head dimension=${indexDim}]`),
      compression_output_ratio: 4,
      implementation: ["transformers.DeepseekV4Indexer.kv_norm"],
    }, { input: [-1, -1, indexDim], output: [-1, -1, indexDim] }),
    operatorSpec(`${indexerId}.q_b_proj`, "indexer query projection", "linear", {
      ...shapeFlow(qLatent, `[batch, sequence, index heads=${indexHeads}, index head dimension=${indexDim}]`),
      projection_role: "indexer_q_b",
      implementation: ["transformers.DeepseekV4Indexer.q_b_proj"],
    }, { input: [-1, -1, qRank], output: [-1, -1, indexHeads, indexDim] }),
    operatorSpec(`${indexerId}.rotary_emb`, "indexer rotary position embedding", "dsv4_compression_rope", {
      checkpoint_module: true,
      semantic_role: "indexer_rope",
      compress_ratio: 4,
      compression_rope_dim: Math.min(indexDim, normalized.qkRopeHeadDim || indexDim),
      rope_roles: ["compressed_key", "query"],
      position_encoding: "compress_rope",
      implementation: ["transformers.DeepseekV4Indexer.rotary_emb"],
    }, { input: [-1, -1, indexDim], output: [-1, -1, indexDim] }),
    withShapeDims(moduleSpec(scorerId, "indexer scorer", "module", {
      semantic_role: "indexer_scorer",
      dataflow_edges: [["weights_proj", scorerId], ["score", scorerId]],
      implementation: ["transformers.DeepseekV4IndexerScorer"],
    }, [
      operatorSpec(`${scorerId}.weights_proj`, "indexer weight projection", "linear", {
        ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, index heads=${indexHeads}]`),
        projection_role: "indexer_weights",
        implementation: ["transformers.DeepseekV4IndexerScorer.weights_proj"],
      }, { input: dims.hidden, output: [-1, -1, indexHeads] }),
      operatorSpec(`${scorerId}.score`, "compressed index score and Top-k", "dsv4_indexer", {
        semantic_role: "indexer_score",
        indexer_heads: indexHeads,
        indexer_head_dim: indexDim,
        budget,
        compress_ratio: 4,
        index_key_domain: "compressed_window",
        score_mask_stage: "after_dense_scores",
        checkpoint_module: false,
      }, { input: [-1, -1, indexHeads, indexDim], output: [-1, -1, budget] }),
    ]), dims.hidden, budget != null ? [-1, -1, budget] : null),
  ];
  indexerChildren.forEach((child) => {
    child.attributes = { ...(child.attributes || {}), cost_owner: indexerId };
  });
  return withShapeDims(moduleSpec(indexerId, "DeepSeek V4 C4 sparse indexer", "indexer", {
    operator_id: "dsv4_indexer",
    billing_mode: "children",
    formula: indexerFormula?.formula,
    explanation: indexerFormula?.explanation,
    inputs: indexerFormula?.inputs,
    outputs: indexerFormula?.outputs,
    ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, selected=${budget}]`),
    indexer_heads: indexHeads,
    indexer_head_dim: indexDim,
    budget,
    compress_ratio: ratio,
    index_key_domain: "compressed_window",
    score_mask_stage: "after_dense_scores",
    implementation: ["transformers.DeepseekV4Indexer", "vLLM.DeepseekV4Indexer"],
    dataflow_edges: [
      ["kv_proj", "window_reduce"], ["gate_proj", "window_reduce"], ["position_bias", "window_reduce"],
      ["window_reduce", "kv_norm"],
      ["kv_norm", "rotary_emb"], ["q_b_proj", "rotary_emb"],
      ["rotary_emb", scorerId], ["scorer", indexerId],
    ],
  }, indexerChildren), dims.hidden, budget != null ? [-1, -1, budget] : null);
}
