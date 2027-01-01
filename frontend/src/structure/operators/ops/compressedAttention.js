import { formulaForOperator } from "../formulas/index.js";
import { shapeFlow } from "../shapes.js";
import { tensorDims } from "../../config/dims.js";
import { recipeFlag } from "../../archs/index.js";
import { moduleSpec, withShapeDims } from "../../layers/base.js";
import { operatorSpec, dimWidth, weightMatrixDecl } from "./operatorSpec.js";
import { cacheResidentDecl } from "./resident.js";

// DeepSeek V4 的 vLLM/SGLang 实现使用不同 fused kernel，但语义都是同一条 MLA 链。
// 这里保留一份 canonical 节点，通过 implementation 与 compress_ratio 描述实现差异。
export function deepseekV4AttentionOperatorSpecs(prefix, normalized, layerIndex = 0) {
  const dims = tensorDims(normalized);
  const ratio = normalized.compressRatios?.[layerIndex] ?? 0;
  // V4.1（deepseek_v41）跨层复用：compressor/indexer 权重只在 source 层，其余层复用。
  // checkpoint index 实证：compressor∈kv_source_layer_ids、indexer∈index_source_layer_ids。
  // 缺省（V4-Flash/Pro 无 source_layer_ids）退回 compress_ratio 启发式，行为不变。
  const kvSourceLayerIds = normalized.kvSourceLayerIds;
  const indexSourceLayerIds = normalized.indexSourceLayerIds;
  const emitCompressor = Array.isArray(kvSourceLayerIds) ? kvSourceLayerIds.includes(layerIndex) : ratio > 1;
  // ratio===4（C4 sparse_mla 注意力）必然依赖 indexer，故除 index_source 层外，
  // ratio===4 也强制 emit indexer，避免出现 sparse_mla 无 indexer 的悬挂结构。
  const emitIndexer = (Array.isArray(indexSourceLayerIds) && indexSourceLayerIds.includes(layerIndex)) || ratio === 4;
  // 压缩稀疏 MLA 判据：V4 CSA(ratio=4) 与 V4.1 CSA2(ratio=2) 都是"压缩 KV + indexer 选择"的稀疏注意力，
  // 只有 ratio=128 是 HCA 稠密、ratio=0 是滑窗。此前硬编码 ratio===4 把 V4.1 的 ratio=2 层误判成滑窗 MQA
  // （41/43 层），并使 source 层的 indexer 悬挂。改用 isSparse 后 V4(0/4/128) 行为不变、V4.1(0/2) 修正。
  // 压缩稀疏 MLA 判据：ratio∈{1,2,4} 都是"压缩 KV + indexer 选择"的稀疏注意力（V4.1 CSA2 含 ratio=1 的
  // Full 模式：全长压缩 KV，仍走 indexer top-k），只有 ratio=128 是 HCA 稠密、ratio=0 是纯滑窗。改为
  // ratio>0&&!=128 后：V4-Flash/Pro（0/4/128）不变、V4.1 的 ratio=1 层（真实 layer 20-39）归入 sparse_mla
  // （消除 ratio=1 source 层的 dangling compressor/indexer）。（全 catalog 实测仅 V4.1 含 ratio=1。）
  const isSparse = ratio > 0 && ratio !== 128;
  const qRank = normalized.qLoraRank;
  const headDim = normalized.headDim;
  // dsv4 KV cache 有效 dtype（边际字节口径）：V4.1=F4、V4-Flash/Pro=F8_E4M3。
  const kvDtype = normalized.kvCacheDtype || "BF16";
  // 逐张量实证（docs/details/evidence/structure/deepseek_v41_tensor_identity.md）：V4.1 压缩 KV cache=fp4+E4M3/16、
  // index k_cache=fp4+E8M0/32（含 scale 摊销的有效字节）；V4（F8）两者同 dtype、不变。
  const kvCacheDtype = kvDtype === "F4" ? "F4_E4M3S16" : kvDtype;
  const indexCacheDtype = kvDtype === "F4" ? "F4_E8M0S32" : kvDtype;
  // index **键缓存**（owns k_cache）仅在 kv_source∩index_source（indexer.wk 实证只在 [2,8,14,20]）；
  // 24/28/32/36 有 index 查询但复用共享键、不自带 k_cache。故 index 常驻门控在 emitCompressor && emitIndexer
  // （V4：ratio>1 && ratio===4 = ratio===4，与原 emitIndexer 等价、行为不变）。
  const ownsIndexKey = emitCompressor && emitIndexer;
  const groups = normalized.oGroups;
  const outputRank = normalized.oLoraRank;
  const indexHeads = normalized.dsaIndexHeads;
  const indexDim = normalized.dsaIndexHeadDim;
  const budget = normalized.dsaIndexTopk;
  const qLatent = `[batch, sequence, q latent=${qRank ?? "unknown"}]`;
  const kvLatent = `[batch, sequence, kv latent=${headDim ?? "unknown"}]`;
  const query = `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim ?? "unknown"}]`;
  const outputLatent = `[batch, sequence, output groups=${groups ?? "unknown"}, output rank=${outputRank ?? "unknown"}]`;
  const specs = [
    operatorSpec(`${prefix}.fused_wqa_wkv`, "fused q/kv projection", "linear", {
      ...shapeFlow(shapesForHidden(normalized), `${qLatent}, ${kvLatent}`),
      projection_layout: ["q_lora", "kv"],
      q_lora_rank: qRank,
      kv_head_dim: headDim,
      implementation: ["vLLM.fused_wqa_wkv", "SGLang.wqkv_a or wq_a+wkv"],
    }, { input: dims.hidden, output: [-1, -1, (qRank || 0) + (headDim || 0)] }),
    operatorSpec(`${prefix}.qkv_split`, "q/kv latent split", "split", {
      ...shapeFlow(`${qLatent}, ${kvLatent}`, `${qLatent}, ${kvLatent}`),
      split_sizes: [qRank, headDim],
      implementation: ["vLLM.split_qkv_and_norm", "SGLang._compute_q_a/_compute_kv"],
    }, { input: [-1, -1, (qRank || 0) + (headDim || 0)], output: [-1, -1, qRank || 0] }),
    operatorSpec(`${prefix}.q_norm`, "query latent RMSNorm", "rmsnorm", shapeFlow(qLatent, qLatent), { input: [-1, -1, qRank], output: [-1, -1, qRank] }),
    operatorSpec(`${prefix}.kv_norm`, "KV latent RMSNorm", "rmsnorm", shapeFlow(kvLatent, kvLatent), { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
    operatorSpec(`${prefix}.q_proj`, "query expansion projection", "linear", {
      ...shapeFlow(qLatent, query),
      projection_role: "wq_b",
      implementation: ["vLLM.wq_b", "SGLang.wq_b"],
    }, { input: [-1, -1, qRank], output: [-1, -1, normalized.attentionHeads, headDim] }),
    operatorSpec(`${prefix}.rope`, "query/KV rotary position embedding", "rope", {
      ...shapeFlow(`${query}, ${kvLatent}`, `${query}, ${kvLatent}`),
      qk_rope_head_dim: normalized.qkRopeHeadDim,
      compress_ratio: ratio,
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }),
  ];

  // dsv4 注意力 sink：per-head fp32 标量参数（SGLang models/deepseek_v4.py:708
  // self.attn_sink = nn.Parameter(torch.empty(n_heads, dtype=torch.float32)）——
  // softmax 分母加一项 exp(sink - max)（decode/extend kernel）。checkpoint layers.N.attn.attn_sink。
  // 无条件挂在 dsv4 注意力（V4/V4.1 独占）的打分算子上；非量化、replicated、不进 KV。
  const attnSinkMatrices = [weightMatrixDecl("replicated", {
    shape: [normalized.attentionHeads || 0],
    quantizable: false,
    param_dtype: "attn_sink",
  })];
  // DeepSeek-V4 嵌套 compressor 架构的绝对位置嵌入 ape（checkpoint 名 position_bias）：
  // compressor 层 [ratio, coff·head_dim]（coff = ratio===4?2:1）、indexer 内嵌 compressor
  // [4, 2·index_head_dim]。仅 V4（recipe compressorApe）；V4.1 flat（wkv）无。非量化 fp32、
  // 驻留辅助参数（锚 1 residency-aux 扣除）。
  const hasCompressorApe = recipeFlag(normalized, "compressorApe");
  // SGLang Compressor（compressor.py:28）coff = 1 + (ratio==4)：ratio=4 overlap→2、其余→1。
  // 仅在真实嵌套 compressor 架构（V4，compressorApe）用此宽；V4.1 是 flat wkv（本处 compressor
  // 为近似），保持旧 (ratio>1?2:1) 不动，避免扰动其已标定的 890 KV 锚点。
  const compCoff = hasCompressorApe ? (ratio === 4 ? 2 : 1) : (ratio > 1 ? 2 : 1);

  if (emitCompressor) {
    if (!hasCompressorApe) {
      // V4.1's published source-ref does not expose the V4 nested APE
      // submodules. Keep its previously calibrated flat approximation intact
      // until a matching V4.1 module manifest is available.
      specs.push(operatorSpec(`${prefix}.compressor`, "compressed KV/state compressor", "mla_kv_compress", {
        ...shapeFlow(shapesForHidden(normalized), `[compressed sequence=ceil(sequence/${ratio}), state dimension]`),
        compress_ratio: ratio,
        implementation: ["vLLM.DeepseekCompressor", "SGLang.Compressor.wkv_gate"],
        cache_role: "compressed_kv_and_score_state",
        weightMatrices: [
          weightMatrixDecl("tp", { shape: [2 * compCoff * headDim, dimWidth(dims.hidden)], split: "output" }),
        ],
      }, { input: dims.hidden, output: [-1, -1, 2 * compCoff * headDim] }));
    } else {
    const compressorId = `${prefix}.compressor`;
    const compressorWidth = compCoff * headDim;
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
        compress_ratio: ratio,
        position_bias_shape: [ratio, compressorWidth],
        weightMatrices: [weightMatrixDecl("replicated", {
          shape: [ratio, compressorWidth], quantizable: false, param_dtype: "compressor_ape",
        })],
      }, { input: [ratio, compressorWidth], output: [ratio, compressorWidth] }),
      operatorSpec(`${compressorId}.window_reduce`, "compressor gated window reduction", "identity", {
        checkpoint_module: false,
        semantic_role: "compressor_window_reduce",
        operator_id: "dsv4_window_reduce",
        reduction: "softmax(gate + position_bias) weighted sum over complete compression windows",
        compress_ratio: ratio,
        reduction_width: headDim,
        overlap_width: ratio === 4 ? headDim : 0,
      }, { input: [-1, -1, compressorWidth], output: [-1, -1, headDim] }),
      operatorSpec(`${compressorId}.kv_norm`, "compressor latent RMSNorm", "rmsnorm",
        { ...shapeFlow(`[batch, compressed sequence=⌊sequence/${ratio}⌋, head dimension=${headDim}]`,
          `[batch, compressed sequence=⌊sequence/${ratio}⌋, head dimension=${headDim}]`),
          compression_output_ratio: ratio,
          implementation: ["transformers.DeepseekV4CSACompressor.kv_norm", "vLLM.DeepseekCompressor.kv_norm"] },
        { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
      operatorSpec(`${compressorId}.rotary_emb`, "compressor rotary position embedding", "dsv4_compression_rope", {
        checkpoint_module: true,
        semantic_role: "compressor_rope",
        compress_ratio: ratio,
        compression_rope_dim: Math.min(headDim, normalized.qkRopeHeadDim || headDim),
        rope_roles: ["compressed_key"],
        position_encoding: "compress_rope",
        implementation: ["transformers.DeepseekV4CSACompressor.rotary_emb"],
      }, { input: [-1, -1, headDim], output: [-1, -1, headDim] }),
    ];
    const compressorEdges = [
      ["kv_proj", "window_reduce"], ["gate_proj", "window_reduce"], ["position_bias", "window_reduce"],
      ["window_reduce", "kv_norm"],
      ["kv_norm", "rotary_emb"], ["rotary_emb", compressorId],
    ];
    if (hasCompressorApe && emitIndexer) {
      // In published V4, the C4 indexer is a child of the CSA compressor, not a
      // sibling of it. Its own module declares the projection/compression path.
      compressorChildren.push(compressedIndexer({
        normalized, compressorId, dims, indexDim, indexHeads, budget, qRank, qLatent, ratio,
      }));
      // CSA returns compressed KV together with an index-controlled block
      // mask. The indexer does not feed the compression RoPE, but its selected
      // indices do feed the enclosing compressor result.
      compressorEdges.push(["indexer", compressorId]);
    }
    specs.push(withShapeDims(moduleSpec(compressorId, "compressed KV/state compressor", "compressor", {
      operator_id: "mla_kv_compress",
      billing_mode: "children",
      formula: compressorFormula?.formula,
      explanation: compressorFormula?.explanation,
      inputs: compressorFormula?.inputs,
      outputs: compressorFormula?.outputs,
      ...shapeFlow(shapesForHidden(normalized), `[compressed sequence=ceil(sequence/${ratio}), state dimension]`),
      compress_ratio: ratio,
      implementation: ["transformers.DeepseekV4CSACompressor", "vLLM.DeepseekCompressor"],
      cache_role: "compressed_kv_and_score_state",
      dataflow_edges: compressorEdges,
      dataflow_edge_relations: hasCompressorApe && emitIndexer
        ? [{ from: "indexer", to: compressorId, relation: "index-control", label: "selected compressed blocks" }]
        : [],
    }, compressorChildren), dims.hidden, [-1, -1, 2 * compressorWidth]));
    }
  }

  if (emitIndexer) {
    if (!hasCompressorApe) {
      specs.push(operatorSpec(`${prefix}.indexer.weights_proj`, "indexer weight projection", "linear", {
        ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, index heads=${indexHeads}]`),
        implementation: ["vLLM.DeepseekV4Indexer.weights_proj", "SGLang.C4Indexer"],
      }, { input: dims.hidden, output: [-1, -1, indexHeads] }));
      specs.push(operatorSpec(`${prefix}.indexer.q_proj`, "indexer query projection", "linear", {
        ...shapeFlow(qLatent, `[batch, sequence, index heads=${indexHeads}, index head dimension=${indexDim}]`),
        implementation: ["vLLM.DeepseekV4Indexer.wq_b", "SGLang.C4Indexer"],
      }, { input: [-1, -1, qRank], output: [-1, -1, indexHeads, indexDim] }));
      specs.push(operatorSpec(`${prefix}.indexer`, "DeepSeek V4.1 sparse indexer", "dsv4_indexer", {
        ...shapeFlow(shapesForHidden(normalized), `[batch, sequence, selected=${budget}]`),
        indexer_heads: indexHeads,
        indexer_head_dim: indexDim,
        budget,
        compress_ratio: ratio,
        implementation: ["vLLM.DeepseekV4Indexer", "SGLang.C4Indexer"],
      }, { input: dims.hidden, output: [-1, -1, budget] }));
    }
  }

  if (isSparse) {
    specs.push(operatorSpec(`${prefix}.attention`, "C4 sparse MLA attention", "dsv4_sparse_mla", {
      ...shapeFlow(`${query}, selected compressed KV`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      selected_tokens: budget,
      compress_ratio: ratio,
      attention_kind: "dsv4_sparse_mla",
      ...cacheResidentDecl({
        // 全驻留（W5 capacity↔kvRead 对账，语义不变）：各层滑窗 head_dim + 压缩 KV（仅 kv_source）；
        // index 键缓存仅 owns_k（kv_source∩index_source）。V4（无 source_layer_ids）emitCompressor=ratio>1、
        // ownsIndexKey=ratio===4，与原 emitIndexer 等价（golden 不变）。
        kvElements: headDim + (emitCompressor ? (2 * (isSparse ? 2 : 1) * headDim) / ratio : 0),
        indexElements: ownsIndexKey ? (indexDim || 0) : 0,
        // 边际 + 逐 dtype（对齐官方 Global KV/token）：压缩 KV 单份 head_dim/ratio（仅 kv_source，fp4+E4M3/16）+
        // index 键 index_head_dim/ratio（仅 owns_k，fp4+E8M0/32），滑窗有界不计。实证见 v41_tensor_identity_reconcile.md。
        growthKvElements: emitCompressor ? headDim / ratio : 0,
        growthIndexElements: ownsIndexKey ? (indexDim || 0) / ratio : 0,
        kvDtype: kvCacheDtype,
        indexDtype: indexCacheDtype,
      }),
      implementation: ["vLLM.DeepseekV4FlashMLAAttention", "SGLang.RadixAttention + DSV4 backend"],
      weightMatrices: attnSinkMatrices,
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }));
  } else if (ratio === 128) {
    specs.push(operatorSpec(`${prefix}.attention`, "compressed MLA attention", "dsv4_compressed_attention", {
      ...shapeFlow(`${query}, compressed KV`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      compress_ratio: ratio,
      attention_kind: "dsv4_compressed_mla",
      // 全驻留不变（W5）：滑窗 + 压缩 KV。边际：压缩 KV 单份 head_dim/ratio（fp4/fp8），滑窗有界不计。
      ...cacheResidentDecl({
        kvElements: headDim + (2 * 1 * headDim) / ratio,
        growthKvElements: headDim / ratio,
        kvDtype,
      }),
      implementation: ["vLLM.DeepseekV4FlashMLAAttention", "SGLang.MQALayer"],
      weightMatrices: attnSinkMatrices,
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }));
  } else {
    specs.push(operatorSpec(`${prefix}.attention`, "sliding-window MQA", "dsv4_swa_attention", {
      ...shapeFlow(`${query}, KV window`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      sliding_window: normalized.slidingWindow,
      compress_ratio: ratio,
      attention_kind: "dsv4_swa_mqa",
      // 全驻留不变（W5）：滑窗 head_dim。边际=0（滑窗有界，不随 token 增长）。
      ...cacheResidentDecl({ kvElements: headDim, growthKvElements: 0, kvDtype }),
      implementation: ["vLLM.DeepseekV4SWACache", "SGLang.RadixAttention"],
      weightMatrices: attnSinkMatrices,
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }));
  }

  specs.push(
    operatorSpec(`${prefix}.inverse_rope`, "inverse output rotary transform", "rope", {
      ...shapeFlow(`[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`, `[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`),
      phase: "output_inverse_rope",
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, normalized.attentionHeads, headDim] }),
    operatorSpec(`${prefix}.wo_a`, "output low-rank projection", "linear", {
      ...shapeFlow(`[batch, sequence, attention heads=${normalized.attentionHeads}, head dimension=${headDim}]`, outputLatent),
      projection_role: "wo_a",
      output_groups: groups,
      output_rank: outputRank,
      implementation: ["vLLM.wo_a", "SGLang.wo_a"],
      // vLLM DeepseekV4Attention：ColumnParallelLinear(
      //   n_heads*head_dim/o_groups, o_groups*o_lora_rank)，is_bmm=True。
      // 权重是 [o_groups*o_lora, head_dim*n_heads/o_groups]，不是 grouped
      // 输出维乘积 (o_groups*o_lora) × (n_heads*head_dim)。
      weightMatrices: [weightMatrixDecl("tp", {
        shape: [(groups || 0) * (outputRank || 0), ((normalized.attentionHeads || 0) * (headDim || 0)) / Math.max(groups || 1, 1)],
        split: "output",
      })],
    }, { input: [-1, -1, normalized.attentionHeads, headDim], output: [-1, -1, groups, outputRank] }),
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
  );
  return specs;
}

function shapesForHidden(normalized) {
  return `[batch, sequence, hidden size=${normalized.hiddenSize ?? "unknown"}]`;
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
