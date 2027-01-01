// Attention, MLA, linear-attention/SSM, and sparse-indexer field normalization.

const KV_LORA_RANK_KEYS = ["kv_lora_rank", "kv_lora_dim"];
const Q_LORA_RANK_KEYS = ["q_lora_rank", "q_lora_dim"];
const O_LORA_RANK_KEYS = ["o_lora_rank", "o_lora_dim"];
const O_GROUP_KEYS = ["o_groups", "output_groups"];
const QK_ROPE_HEAD_DIM_KEYS = ["qk_rope_head_dim", "rope_head_dim"];
const VALUE_HEAD_DIM_KEYS = ["v_head_dim", "value_head_dim"];
const LINEAR_KEY_HEADS_KEYS = ["linear_num_key_heads", "linear_key_heads"];
const LINEAR_VALUE_HEADS_KEYS = ["linear_num_value_heads", "linear_value_heads"];
const LINEAR_KEY_DIM_KEYS = ["linear_key_head_dim", "linear_head_dim"];
const LINEAR_VALUE_DIM_KEYS = ["linear_value_head_dim", "linear_head_dim"];
const MAMBA_SSM_DTYPE_KEYS = ["mamba_ssm_dtype", "ssm_dtype", "mamba2_state_dtype"];

/** Extract normalized attention, sparse indexer, linear attention, and RoPE fields. */
export function normalizeAttentionFields(config, textConfig, { pick, pickSparse, firstNumber, headDim }) {
  const linearAttentionConfig = typeof textConfig?.linear_attn_config === "object" && textConfig.linear_attn_config
    ? textConfig.linear_attn_config
    : null;
  const dsaConfig = typeof textConfig?.dsa_config === "object" && textConfig.dsa_config
    ? textConfig.dsa_config
    : (typeof config?.dsa_config === "object" && config.dsa_config ? config.dsa_config : null);
  const hasCompressRatios = Array.isArray(textConfig?.compress_ratios) || Array.isArray(config?.compress_ratios);

  return {
    kvLoraRank: pick(KV_LORA_RANK_KEYS),
    qLoraRank: pick(Q_LORA_RANK_KEYS),
    oLoraRank: pick(O_LORA_RANK_KEYS),
    oGroups: pick(O_GROUP_KEYS),
    compressRatios: Array.isArray(textConfig?.compress_ratios)
      ? textConfig.compress_ratios.map((value) => Number(value)).filter((value) => Number.isFinite(value))
      : Array.isArray(config?.compress_ratios)
        ? config.compress_ratios.map((value) => Number(value)).filter((value) => Number.isFinite(value))
        : [],
    kvCacheDtype: hasCompressRatios
      ? (() => {
        const q = textConfig?.quantization_config ?? config?.quantization_config ?? {};
        if (q.expert_dtype === "fp4") return "F4";
        if (q.quant_method === "fp8") return "F8_E4M3";
        return "BF16";
      })()
      : undefined,
    kvSourceLayerIds: Array.isArray(textConfig?.kv_source_layer_ids)
      ? textConfig.kv_source_layer_ids.map(Number).filter(Number.isFinite)
      : (Array.isArray(config?.kv_source_layer_ids) ? config.kv_source_layer_ids.map(Number).filter(Number.isFinite) : undefined),
    indexSourceLayerIds: Array.isArray(textConfig?.index_source_layer_ids)
      ? textConfig.index_source_layer_ids.map(Number).filter(Number.isFinite)
      : (Array.isArray(config?.index_source_layer_ids) ? config.index_source_layer_ids.map(Number).filter(Number.isFinite) : undefined),
    candidateSourceLayerId: (() => {
      const raw = textConfig?.candidate_source_layer_id ?? config?.candidate_source_layer_id;
      const value = Number(raw);
      return Number.isFinite(value) && value >= 0 ? value : undefined;
    })(),
    candidateTopkBlocks: firstNumber(textConfig, ["candidate_topk_blocks"]) ?? firstNumber(config, ["candidate_topk_blocks"]),
    candidateBlockSize: firstNumber(textConfig, ["candidate_block_size"]) ?? firstNumber(config, ["candidate_block_size"]),
    linearKeyHeads: pick(LINEAR_KEY_HEADS_KEYS, { source: linearAttentionConfig, keys: ["num_heads"] }),
    linearValueHeads: pick(LINEAR_VALUE_HEADS_KEYS, { source: linearAttentionConfig, keys: ["num_heads"] }),
    linearKeyDim: pick(LINEAR_KEY_DIM_KEYS, { source: linearAttentionConfig, keys: ["head_dim"] }),
    linearValueDim: pick(LINEAR_VALUE_DIM_KEYS, { source: linearAttentionConfig, keys: ["head_dim"] }),
    linearConvKernelSize: pick(["linear_conv_kernel_dim", "linear_conv_kernel_size", "short_conv_kernel_size"], { source: linearAttentionConfig, keys: ["short_conv_kernel_size"] }),
    linearLowerBound: pick(["linear_lower_bound", "kda_lower_bound"], { source: linearAttentionConfig, keys: ["gate_lower_bound"] }),
    linearUseFullRankGate: Boolean(textConfig?.linear_attn_config?.use_full_rank_gate ?? config?.linear_attn_config?.use_full_rank_gate),
    mambaSsmDtype: [textConfig, linearAttentionConfig, config]
      .flatMap((src) => MAMBA_SSM_DTYPE_KEYS.map((k) => src?.[k]))
      .find((v) => typeof v === "string" && v.trim()) || undefined,
    dsaIndexHeads: pick(["index_n_heads", "index_heads"], { source: dsaConfig, keys: ["index_num_heads", "index_n_heads", "index_heads"] }),
    dsaIndexHeadDim: pick(["index_head_dim"], { source: dsaConfig, keys: ["index_head_dim"] }),
    dsaIndexTopk: pick(["index_topk"], { source: dsaConfig, keys: ["index_topk"] }),
    dsaIndexRopeDim: pick(["index_rope_dim"], { source: dsaConfig, keys: ["index_rope_dim"] }),
    dsaIndexKpool: pick(["index_kpool"], { source: dsaConfig, keys: ["index_kpool"] }),
    dsaIndexCompressRatio: pick(["index_compress_ratio", "compressed_indexer_compress_ratio"], { source: dsaConfig, keys: ["index_compress_ratio"] }),
    dsaIndexWeightedPooling: Boolean(textConfig?.index_weighted_pooling ?? config?.index_weighted_pooling) || undefined,
    dsaIndexKpoolSelectTail: Boolean(textConfig?.index_kpool_always_select_tail ?? config?.index_kpool_always_select_tail),
    qsaIndexerHeads: pick(["indexer_n_heads"]),
    qsaIndexerKVHeads: pick(["indexer_kv_heads"]),
    qsaIndexerHeadDim: pick(["indexer_head_dim"]),
    qsaIndexerBudget: pick(["indexer_budget"]),
    qsaIndexerCompressRatio: pick(["indexer_compress_ratio"]),
    sparseIndexHeads: pickSparse(["sparse_num_index_heads"]),
    sparseIndexDim: pickSparse(["sparse_index_dim"]),
    sparseTopkBlocks: pickSparse(["sparse_topk_blocks"]),
    sparseBlockSize: pickSparse(["sparse_block_size"]),
    sparseInitBlock: pickSparse(["sparse_init_block"]),
    sparseLocalBlock: pickSparse(["sparse_local_block"]),
    sparseScoreType: textConfig?.sparse_attention_config?.sparse_score_type ?? config?.sparse_attention_config?.sparse_score_type,
    sparseDisableIndexValue: Array.isArray(textConfig?.sparse_attention_config?.sparse_disable_index_value)
      ? textConfig.sparse_attention_config.sparse_disable_index_value.map((value) => Boolean(value))
      : Array.isArray(config?.sparse_attention_config?.sparse_disable_index_value)
        ? config.sparse_attention_config.sparse_disable_index_value.map((value) => Boolean(value))
        : [],
    slidingWindow: pick(["sliding_window", "window_size"]),
    qkRopeHeadDim: pick(QK_ROPE_HEAD_DIM_KEYS),
    qkNopeHeadDim: pick(["qk_nope_head_dim"]),
    valueHeadDim: pick(VALUE_HEAD_DIM_KEYS) ?? headDim,
    hybridMlaHeads: pick(["hybrid_mla_num_attention_heads"]),
    hybridMlaKvHeads: pick(["hybrid_mla_num_key_value_heads"]),
    hybridMlaQLoraRank: pick(["hybrid_mla_q_lora_rank"]),
    hybridMlaKvLoraRank: pick(["hybrid_mla_kv_lora_rank"]),
    hybridMlaQkNopeHeadDim: pick(["hybrid_mla_qk_nope_head_dim"]),
    hybridMlaQkRopeHeadDim: pick(["hybrid_mla_qk_rope_head_dim"]),
    hybridMlaVHeadDim: pick(["hybrid_mla_v_head_dim"]),
    useGatedAttn: Boolean(textConfig?.use_gated_attn ?? config?.use_gated_attn) || undefined,
    gatedAttnUseQLora: Boolean(textConfig?.gated_attn_use_q_lora ?? config?.gated_attn_use_q_lora) || undefined,
    swaAttentionHeads: pick(["swa_num_attention_heads"]),
    attentionBias: Boolean(textConfig?.attention_bias ?? config?.attention_bias),
    outputGateType: String(textConfig?.output_gate_type ?? config?.output_gate_type ?? "silu"),
    partialRotaryFactor: firstNumber(textConfig, ["partial_rotary_factor"])
      ?? firstNumber(textConfig?.rope_parameters, ["partial_rotary_factor"])
      ?? firstNumber(textConfig?.rope_scaling, ["partial_rotary_factor"]),
    rotaryDim: pick(["rotary_dim"]),
    useQkNorm: Boolean(textConfig?.use_qk_norm ?? config?.use_qk_norm),
    qkNormType: textConfig?.qk_norm_type ?? config?.qk_norm_type,
    mlaUseNope: Boolean(textConfig?.mla_use_nope ?? config?.mla_use_nope),
    mlaUseOutputGate: Boolean(textConfig?.mla_use_output_gate ?? config?.mla_use_output_gate ?? textConfig?.gated_mla ?? config?.gated_mla),
    mlaGateGranularity: textConfig?.gated_attention_proj_granularity_type ?? config?.gated_attention_proj_granularity_type,
  };
}
