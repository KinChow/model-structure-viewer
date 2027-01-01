import { moduleSpec, withShapeDims } from "./base.js";
import { attentionOperatorSpecs, deepseekV4AttentionOperatorSpecs, linearAttentionOperatorSpecs, minimaxDenseAttentionOperatorSpecs, minimaxM2AttentionOperatorSpecs, minimaxSparseAttentionOperatorSpecs, mlaAttentionOperatorSpecs, qsaAttentionOperatorSpecs, qwen35FullAttentionOperatorSpecs } from "../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../operators/shapes.js";
import { tensorDims } from "../config/dims.js";
import { hfNamedClass, mlaPaths, recipeFlag, recipeLinearAttentionMode } from "../archs/index.js";
import { indexerScheduleOf, isIndexShareConfig } from "./schedule.js";

// 组件表：attentionKind × 字段/配方匹配 → { name, ops, edges }。
// ops 与 edges 必须取自同一表项 —— children 改了 edges 没跟着改在结构上不可能。
// 条目按序首个匹配生效；edges 允许 undefined（未声明组合仍依赖 module-order，D 阶段收口）。
function hybridMlaNormalized(normalized) {
  if (!normalized?.hybridMlaKvLoraRank) return normalized;
  const qkNope = normalized.hybridMlaQkNopeHeadDim ?? normalized.qkNopeHeadDim;
  const qkRope = normalized.hybridMlaQkRopeHeadDim ?? normalized.qkRopeHeadDim;
  return {
    ...normalized,
    attentionHeads: normalized.hybridMlaHeads ?? normalized.attentionHeads,
    kvHeads: normalized.hybridMlaKvHeads ?? normalized.kvHeads,
    qLoraRank: normalized.hybridMlaQLoraRank ?? normalized.qLoraRank,
    kvLoraRank: normalized.hybridMlaKvLoraRank ?? normalized.kvLoraRank,
    qkNopeHeadDim: qkNope,
    qkRopeHeadDim: qkRope,
    valueHeadDim: normalized.hybridMlaVHeadDim ?? normalized.valueHeadDim,
    headDim: qkNope && qkRope ? qkNope + qkRope : normalized.headDim,
    mlaUseOutputGate: normalized.mlaUseOutputGate || Boolean(normalized.useGatedAttn),
  };
}

function effectiveAttentionConfig(normalized, attentionKind, layerIndex = 0) {
  if (attentionKind === "qsa") {
    const eff = hybridMlaNormalized(normalized);
    if ((eff.kvLoraRank || 0) > 0) {
      const qkDim = (eff.qkNopeHeadDim || 0) + (eff.qkRopeHeadDim || 0);
      if (qkDim > 0 && eff.headDim !== qkDim) return { ...eff, headDim: qkDim };
    }
    return eff;
  }
  if (attentionKind === "mla") {
    const layerType = String(normalized.textConfig?.layer_types?.[layerIndex] || normalized.raw?.layer_types?.[layerIndex] || "").toLowerCase();
    const isSliding = layerType.includes("sliding");
    let eff = isSliding && normalized.swaAttentionHeads
      ? { ...normalized, attentionHeads: normalized.swaAttentionHeads, kvHeads: normalized.swaAttentionHeads }
      : normalized;
    const qkDim = (eff.qkNopeHeadDim || 0) + (eff.qkRopeHeadDim || 0);
    if (qkDim > 0 && eff.headDim !== qkDim) eff = { ...eff, headDim: qkDim };
    return eff;
  }
  return normalized;
}
const ATTENTION_COMPONENTS = [
  {
    kind: "linear",
    ops: (id, normalized) => linearAttentionOperatorSpecs(id, normalized),
    edges: (normalized) => {
      const mode = recipeLinearAttentionMode(normalized);
      if (mode === "qwen3_5" || mode === "qwen4_exp") {
        return [["qkv_projection", "qkvz_split"], ["qkvz_split", "short_conv"], ["qkvz_split", "output_gate_norm"], ["beta_projection", "state_update"], ["decay_projection", "state_update"], ["short_conv", "state_update"], ["state_update", "output_gate_norm"], ["output_gate_norm", "out_proj"]];
      }
      if (mode === "bailing_kda") {
        return [
          ["qkv_projection", "short_conv"],
          ["qkv_projection", "state_update"],
          ["qkv_projection", "output_gate_norm"],
          ["short_conv", "state_update"],
          ["state_update", "output_gate_norm"],
          ["output_gate_norm", "out_proj"],
        ];
      }
      if (mode === "kimi_k3" || mode === "glm5_next") {
        const lowRankGate = mode === "glm5_next";
        return [
          ["qkv_projection", "short_conv"],
          ["qkv_projection", "f_b_proj"],
          ["f_b_proj", "state_update"],
          ...(lowRankGate
            ? [["qkv_projection", "g_b_proj"], ["g_b_proj", "output_gate_norm"]]
            : [["qkv_projection", "output_gate_norm"]]),
          ["short_conv", "state_update"],
          ["state_update", "output_gate_norm"],
          ["output_gate_norm", "out_proj"],
        ];
      }
      return undefined;
    },
  },
  {
    kind: "sparse",
    match: (normalized) => Boolean(normalized.sparseTopkBlocks),
    ops: (id, normalized, layerIndex) => minimaxSparseAttentionOperatorSpecs(id, normalized, layerIndex),
    edges: () => [["qkv_index_proj", "qkv_index_split"], ["qkv_index_split", "q_norm"], ["qkv_index_split", "k_norm"], ["q_norm", "rope"], ["k_norm", "rope"], ["qkv_index_split", "index_q_norm"], ["qkv_index_split", "index_k_norm"], ["index_q_norm", "index_rope"], ["index_k_norm", "index_rope"], ["index_rope", "indexer"], ["rope", "sparse_attention"], ["indexer.valid_block_ids", "sparse_attention"], ["sparse_attention", "o_proj"]],
  },
  {
    kind: "gqa",
    match: (normalized) => Boolean(normalized.sparseTopkBlocks),
    ops: (id, normalized) => minimaxDenseAttentionOperatorSpecs(id, normalized),
    edges: () => [["qkv_index_proj", "qkv_index_split"], ["qkv_index_split", "q_norm"], ["qkv_index_split", "k_norm"], ["q_norm", "rope"], ["k_norm", "rope"], ["rope", "sdpa"], ["sdpa", "o_proj"]],
  },
  {
    kind: "gqa",
    match: (normalized) => recipeFlag(normalized, "separateQkvQkNorm"),
    ops: (id, normalized) => minimaxM2AttentionOperatorSpecs(id, normalized, { fused: false }),
    edges: () => [["q_proj", "q_norm"], ["k_proj", "k_norm"], ["q_norm", "rope"], ["k_norm", "rope"], ["rope", "sdpa"], ["v_proj", "sdpa"], ["sdpa", "o_proj"]],
  },
  {
    kind: "gqa",
    match: (normalized) => recipeFlag(normalized, "fusedQkv") && !normalized.sparseTopkBlocks,
    ops: (id, normalized) => minimaxM2AttentionOperatorSpecs(id, normalized),
    edges: () => [["qkv_proj", "qkv_split"], ["qkv_split", "q_norm"], ["qkv_split", "k_norm"], ["q_norm", "rope"], ["k_norm", "rope"], ["rope", "sdpa"], ["sdpa", "o_proj"]],
  },
  {
    kind: "qwen35_full",
    name: () => "Qwen3.5 Full Attention",
    ops: (id, normalized) => qwen35FullAttentionOperatorSpecs(id, normalized),
    edges: () => [["qkv_gate_proj", "qkv_gate_split"], ["qkv_gate_split", "q_norm"], ["qkv_gate_split", "k_norm"], ["qkv_gate_split", "output_gate"], ["q_norm", "rope"], ["k_norm", "rope"], ["rope", "sdpa"], ["sdpa", "output_gate"], ["output_gate", "o_proj"]],
  },
  {
    kind: "qsa",
    ops: (id, normalized, layerIndex, _kind, opts) => qsaAttentionOperatorSpecs(id, normalized, layerIndex, opts),
    edges: (normalized, layerIndex = 0, id, opts = {}) => {
      const effective = normalized;
      // DSA over MLA：有 kv_lora_rank。逐头 QSA：没有。
      if ((effective.kvLoraRank || 0) > 0) {
        const isLoopReplay = (opts.loopCycle || 0) > 0;
        const loopSwaWindow = isLoopReplay ? (effective.loopSwaWindow || 0) : 0;
        const schedule = opts.indexerSchedule || indexerScheduleOf(effective);
        const shared = isLoopReplay || (isIndexShareConfig(effective) && schedule?.[layerIndex] === "reuse");
        const paths = mlaPaths(effective);
        const common = [
          ["q_a_proj", paths.qNorm], [paths.qNorm, "q_b_proj"], [paths.kvProjection, "kv_split"],
          ["kv_split", paths.kvNorm], [paths.kvNorm, "kv_b_proj"],
          ...(effective.mlaUseNope
            ? [["q_b_proj", "sparse_attention"], ["kv_b_proj", "sparse_attention"], ["kv_split", "sparse_attention"]]
            : [["q_b_proj", "rope"], ["kv_b_proj", "rope"]]),
        ];
        const ropeToSparse = effective.mlaUseNope ? [] : [["rope", "sparse_attention"]];
        const twoBank = loopSwaWindow > 0
          ? [
              [effective.mlaUseNope ? "q_b_proj" : "rope", "local_swa_attention"],
              ["sparse_attention", "bank_merge"],
              ["local_swa_attention", "bank_merge"],
            ]
          : [];
        const preOutputSource = loopSwaWindow > 0 ? "bank_merge" : "sparse_attention";
        const hasOutputGate = Boolean(effective.mlaUseOutputGate || effective.mlaGateGranularity || effective.useGatedAttn);
        const oProjName = paths.oProj || "o_proj";
        const gateName = paths.gateProj || "g_proj";
        const tail = hasOutputGate
          ? [
              ...(effective.gatedAttnUseQLora ? [[paths.qNorm, gateName]] : []),
              [gateName, "output_gate"],
              [preOutputSource, "output_gate"],
              ["output_gate", oProjName],
            ]
          : [[preOutputSource, oProjName]];
        return shared
          ? [...common, ...ropeToSparse, ["index_reuse", "sparse_attention"], ...twoBank, ...tail]
          : [...common, [paths.qNorm, "wq_b"], ["wq_b", "indexer"],
            ["wk", "k_norm"], ["k_norm", "indexer"],
            ...(effective.dsaIndexWeightedPooling ? [["wk_gate", "indexer"]] : []),
            ["weights_proj", "indexer"],
            ["indexer", "sparse_attention"], ...ropeToSparse, ...twoBank, ...tail];
      }
      if (recipeLinearAttentionMode(normalized) === "qwen4_exp" || normalized.qsaIndexerHeads) {
        return [["q_proj", "q_gate_split"], ["q_gate_split", "q_norm"], ["q_gate_split", "output_gate"],
          ["k_proj", "k_norm"], ["q_norm", "rope"], ["k_norm", "rope"], ["indexer", "sparse_attention"],
          ["rope", "sparse_attention"], ["v_proj", "sparse_attention"],
          ["sparse_attention", "output_gate"], ["output_gate", "o_proj"]];
      }
      return undefined;
    },
  },
  {
    kind: "dsv4",
    ops: (id, normalized, layerIndex) => deepseekV4AttentionOperatorSpecs(id, normalized, layerIndex),
    // 逐层连线（与 ops 的 compressor/indexer 发射条件同源）：只有 kv_source 层有 compressor、
    // index_source(或 ratio===4) 层有 indexer——此前用 compressRatios[0] 全局判据导致这些子算子
    // 在 Full/Reindex 层悬空无边。ratio、kv_source、index_source 与 ops/index.js 完全一致。
    edges: (normalized, layerIndex = 0, id) => {
      const ratio = Number(normalized.compressRatios?.[layerIndex] ?? 0);
      const kvSrc = normalized.kvSourceLayerIds;
      const idxSrc = normalized.indexSourceLayerIds;
      const emitCompressor = Array.isArray(kvSrc) ? kvSrc.includes(layerIndex) : ratio > 1;
      const emitIndexer = (Array.isArray(idxSrc) && idxSrc.includes(layerIndex)) || ratio === 4;
      const e = [
        ["fused_wqa_wkv", "qkv_split"], ["qkv_split", "q_norm"], ["qkv_split", "kv_norm"],
        ["q_norm", "q_proj"], ["q_proj", "rope"], ["kv_norm", "rope"],
        ["rope", "attention"], ["attention", "inverse_rope"], ["inverse_rope", "wo_a"],
        ...(normalized.useGatedAttn
          ? [
              ...(normalized.gatedAttnUseQLora ? [["q_norm", "gate_proj"]] : []),
              ["wo_a", "output_gate"],
              ["gate_proj", "output_gate"],
              ["output_gate", "wo_b"],
            ]
          : [["wo_a", "wo_b"]]),
      ];
      // 压缩 KV：compressor 是包含投影、窗口压缩、norm/rope 的复合前向；
      // norm.weight 在 fused kernel 内应用，不是 compressor 输出之后的第二次归一化。
      // V4 的真实发布拓扑是 compressor.indexer 嵌套在 compressor 内；
      // 内部投影/归一化边由嵌套模块声明，外层只连接复合输出。
      if (emitCompressor) {
        e.push(["compressor", "attention"]);
      }
      // V4 indexer 是 compressor 的子模块；使用完整 canonical ID 连接到
      // attention，避免把嵌套 endpoint 误解析成 self_attn 的同名兄弟。
      // V4.1 保持其独立的 flat indexer（q_norm → q_proj/weights_proj）。
      if (emitIndexer) {
        if (recipeFlag(normalized, "compressorApe")) {
          e.push([`${id}.compressor.indexer`, `${id}.attention`]);
        } else {
          e.push(["q_norm", "indexer.q_proj"], ["indexer.q_proj", "indexer"],
            ["indexer.weights_proj", "indexer"], ["indexer", "attention"]);
        }
      }
      return e;
    },
  },
  {
    kind: "mla",
    ops: (id, normalized, layerIndex, _kind, opts = {}) => {
      const layerType = String(normalized.textConfig?.layer_types?.[layerIndex] || normalized.raw?.layer_types?.[layerIndex] || "").toLowerCase();
      const isSliding = layerType.includes("sliding");
      const swa = opts.slidingWindow ?? (isSliding ? (normalized.slidingWindow || 0) : 0);
      const specs = mlaAttentionOperatorSpecs(id, normalized, { slidingWindow: swa });
      if (isSliding && normalized.swaAttentionHeads) {
        const sdpa = specs.find((spec) => spec.attributes?.operator_id === "sdpa_attention");
        if (sdpa) {
          sdpa.attributes.num_attention_heads = normalized.swaAttentionHeads;
          for (const child of sdpa.children || []) {
            child.attributes.num_attention_heads = normalized.swaAttentionHeads;
          }
        }
      }
      return specs;
    },
    edges: (normalized) => {
      const paths = mlaPaths(normalized);
      const gateName = paths.gateProj || "g_proj";
      const compressedQuery = normalized.qLoraRank != null;
      return [
        ...(compressedQuery ? [["q_a_proj", paths.qNorm], [paths.qNorm, "q_b_proj"]] : []),
        [paths.kvProjection, "kv_split"], ["kv_split", paths.kvNorm], [paths.kvNorm, "kv_b_proj"],
        ...(normalized.mlaUseNope
          ? [[compressedQuery ? "q_b_proj" : "q_proj", "sdpa"], ["kv_b_proj", "sdpa"], ["kv_split", "sdpa"]]
          : [[compressedQuery ? "q_b_proj" : "q_proj", "rope"], ["kv_b_proj", "rope"], ["rope", "sdpa"]]),
        ...(normalized.mlaUseOutputGate
          ? [[gateName, "output_gate"], ["sdpa", "output_gate"], ["output_gate", "o_proj"]]
          : [["sdpa", "o_proj"]]),
      ];
    },
  },
  {
    kind: "gqa",
    ops: (id, normalized) => attentionOperatorSpecs(id, "gqa", normalized),
    edges: () => [["q_proj", "rope"], ["k_proj", "rope"], ["rope", "sdpa"], ["v_proj", "sdpa"], ["sdpa", "o_proj"]],
  },
  {
    // 兜底：未列出组合的 children 走默认 GQA 链（attentionKind 透传给 scores 标注），
    // edges 未声明（undefined）。
    ops: (id, normalized, layerIndex, kind) => attentionOperatorSpecs(id, kind, normalized),
    edges: () => undefined,
  },
];

function matchAttentionComponent(kind, normalized) {
  return ATTENTION_COMPONENTS.find((entry) =>
    (entry.kind === undefined || entry.kind === kind)
    && (!entry.match || entry.match(normalized)));
}

export function attentionModule(id, normalized, attentionKind, layerIndex = 0, opts = {}) {
  const effective = effectiveAttentionConfig(normalized, attentionKind, layerIndex);
  const shapes = tensorShapes(effective);
  const dims = tensorDims(effective);
  const component = matchAttentionComponent(attentionKind, effective);
  // 调度 kind "qsa" 在有 kv_lora 时是 DSA over MLA，模块标注跟叶口径对齐。
  const moduleKind = attentionKind === "qsa" && (effective.kvLoraRank || 0) > 0
    ? "dsa_sparse_mla"
    : attentionKind;
  const displayName = component.name
    ? component.name(attentionKind)
    : `${attentionKind.toUpperCase()} Attention`;
  const children = component.ops(id, effective, layerIndex, attentionKind, opts);
  const declaredEdges = component.edges(effective, layerIndex, id, opts);
  const edgeRelations = [];
  if ((attentionKind === "mla" || moduleKind === "dsa_sparse_mla") && effective.mlaUseNope) {
    const target = moduleKind === "dsa_sparse_mla" ? "sparse_attention" : "sdpa";
    edgeRelations.push(
      { from: "kv_split", to: target, label: "shared key channels (NoPE)" },
      { from: "kv_b_proj", to: target, label: "content K, V" },
    );
  }
  if ((attentionKind === "mla" || moduleKind === "dsa_sparse_mla") && (effective.mlaUseOutputGate || effective.mlaGateGranularity || effective.useGatedAttn)) {
    const source = moduleKind === "dsa_sparse_mla" ? "sparse_attention" : "sdpa";
    const gateName = mlaPaths(effective).gateProj || "g_proj";
    edgeRelations.push({ from: gateName, to: "output_gate", label: "gate logits" },
      { from: source, to: "output_gate", label: "attention output" });
  }
  if (Array.isArray(declaredEdges)) {
    if (declaredEdges.some(([from, to]) => from === "qkvz_split" && to === "short_conv")) {
      edgeRelations.push({ from: "qkvz_split", to: "short_conv", label: "q, k, v" });
    }
    if (declaredEdges.some(([from, to]) => from === "qkvz_split" && to === "output_gate_norm")) {
      edgeRelations.push({ from: "qkvz_split", to: "output_gate_norm", label: "z" });
    }
    if (declaredEdges.some(([from, to]) => from === "qkv_gate_split" && to === "output_gate")) {
      edgeRelations.push({ from: "qkv_gate_split", to: "output_gate", label: "gate" });
    }
    if (declaredEdges.some(([from, to]) => from === "q_gate_split" && to === "output_gate")) {
      edgeRelations.push({ from: "q_gate_split", to: "output_gate", label: "gate" });
    }
  }
  return withShapeDims(moduleSpec(
    id,
    displayName,
    "attention",
    {
      class: hfNamedClass(effective, "attentionClass", "Attention", "Attention", { kind: attentionKind }),
      attention_kind: moduleKind,
      model_variant: effective.modelType,
      ...(attentionKind === "mla" || (moduleKind === "dsa_sparse_mla" && effective.mlaUseNope)
        ? { position_encoding: effective.mlaUseNope ? "none" : "rope" }
        : {}),
      hidden_size: effective.hiddenSize,
      num_attention_heads: effective.attentionHeads,
      num_key_value_heads: effective.kvHeads,
      head_dim: effective.headDim,
      value_head_dim: effective.valueHeadDim,
      compress_ratio: attentionKind === "dsv4" ? effective.compressRatios?.[layerIndex] : undefined,
      attention_variant: attentionKind === "dsv4" ? "deepseek_v4" : undefined,
      ...shapeFlow(shapes.hidden, shapes.hidden, {
        query_shape: shapes.attentionQuery,
        key_shape: shapes.attentionKey,
        value_shape: shapes.attentionValue,
      }),
      dataflow_edges: declaredEdges,
      ...(edgeRelations.length ? { dataflow_edge_relations: edgeRelations } : {}),
    },
    children,
  ), dims.hidden, dims.hidden);
}
