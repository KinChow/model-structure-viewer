// structure/archs/ —— declarative architecture recipes & field rules.
// 每 architectures[0] 的类名 / 路径例外（写在 modeling 之前的过渡表）。
//
// 类名与 _modules 键对标 vLLM/SGLang 每个模型文件手写 class Foo / self.mlp，
// 不从 architectures[0] 剥前缀再拼。checkpoint 绑定按模块路径相等，不再经角色表。

// ===========================================================================
// ARCH_RECIPES —— 「模型 → 配方」声明表（W5，§8.1 认可的"一处数据文件"）。
//
// 这里放的是**写不出 config 字段判据**的配方位。判据能用字段表达的一律不进来
// （逐层调度走 layer_types / moe_layer_freq / first_k_dense_replace /
// compress_ratios / sparse_attention_freq；kernel 变体走 index_topk /
// index_kpool / indexer_budget / sparse_attention_config 的存在性；输出门走
// attn_output_gate）。剩下这四位在 config 里没有对应字段，属于必须人工登记的
// 家族知识 —— 显式声明比藏在 `model_type.includes(...)` 里诚实（用户原则：
// 不把人工适配当自动推断）。
//
// key = `architectures[0]` 原字符串（vLLM `_MODELS` 的键形态），不做子串匹配。
// 反例证据：`use_gemma_norm` 全库仅 2/59 命中，却有 35 个模型实际走 gemma
// norm —— 这就是「没有字段判据」的实证，只能登记。
//
// 命名不是配方轴。路径默认 self_attn / mlp；类名配方写 HF 全名，没写就用词干
//（Attention / MLP / MoE），不从 architectures[0] 剥前缀再拼。vLLM/SGLang 每个
// 模型文件手写 class Foo，没有这套构词器。attn/ffn 变体清单不进本表。
export const ARCH_RECIPES = {
  BailingMoeV3VLForConditionalGeneration: {
    requiresMoe: true,
    visionFusion: "placeholder_scatter",
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionProjectorPath: "linear_proj",
    visionProjectorKind: "mlp_gelu_sequential",
    visionBlockClass: "Qwen3VLMoeVisionBlock",
    patchMergerClass: "Qwen3VLMoeVisionPatchMerger",
    visionModelClass: "BailingMoeV3VLVisionModel",
    linearAttentionMode: "bailing_kda",
    mlaPaths: { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm", oProj: "dense" },
    attention: { linear: "attention", qsa: "attention", mla: "attention" },
    moeClass: "BailingMoeV3SparseMoeBlock",
    decoderLayerClass: "BailingMoeV3DecoderLayer",
    mlpClass: "BailingMoeV3MLP",
    rmsNormClass: "BailingMoeV3RMSNorm",
    modelClass: "BailingMoeV3Model",
    attentionClass: { linear: "BailingMoeV3KimiDeltaAttention", qsa: "BailingMoeV3MultiLatentAttention", mla: "BailingMoeV3MultiLatentAttention" },
  },
  HYV4FlashForConditionalGeneration: {
    requiresMoe: true,
    visionFusion: "placeholder_scatter",
    visionAttr: "vit",
    visionInternalMerger: true,
    mlaPaths: { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm", gateProj: "linear_gate" },
    latentMoE: true,
    moeClass: "HYV4FlashMoE",
    decoderLayerClass: "HYV4FlashDecoderLayer",
    mlpClass: "HYV4FlashMLP",
    rmsNormClass: "HYV4FlashRMSNorm",
    modelClass: "HYV4FlashModel",
    attentionClass: { qsa: "HYV4FlashDSAAttention", mla: "HYV4FlashSWAMLAAttention" },
  },
  Ernie5_5_MoeForCausalLM: {
    requiresMoe: true,
    compressorApe: true,
    latentMoE: true,
    ffn: { moe: "block_sparse_moe" },
    mlaPaths: { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm", gateProj: "gate_proj" },
    moeClass: "Ernie5_5SparseMoeBlock",
    decoderLayerClass: "Ernie5_5DecoderLayer",
    mlpClass: "Ernie5_5MLP",
    rmsNormClass: "Ernie5_5RMSNorm",
    modelClass: "Ernie5_5Model",
    attentionClass: { dsv4: "Ernie5_5HCAAttention", qsa: "Ernie5_5MLADSAAttention" },
  },
  DeepseekV4ForCausalLM: {
    requiresMoe: true,
    visionFusion: "image_span_overwrite",
    visionAttr: "vision",
    visionNativeVit: true,
    visionProjectorPath: "aligner",
    visionProjectorKind: "deepseek_aligner",
    moeClass: "DeepseekV4SparseMoeBlock",
    hashMoE: true,
    compressorApe: true,
  },
  // DeepSeek V4.1：与 V4 同族（sqrtsoftplus/noaux_tc 路由、o_lora 分组输出投影、
  // 逐层 compress_ratios、MHC、DSpark 投机头、视觉塔）。差异 = 无 hash 层
  // （config 无 num_hash_layers → numHashLayers=0，moe.js 的 isHashMoe 恒 false，
  // 全部走 sqrtsoftplus routed MoE）+ 每层入口 Engram（engramLayerIds 注入，
  // 见 decoderLayer.js）。类名取自随附 model.py 原生实现（Block/Transformer/MoE）。
  DeepseekV41ForCausalLM: {
    requiresMoe: true,
    visionFusion: "image_span_overwrite",
    visionAttr: "vision",
    visionNativeVit: true,
    visionProjectorPath: "aligner",
    visionProjectorKind: "deepseek_aligner",
    hashMoE: true,
    moeClass: "MoE",
    decoderLayerClass: "Block",
    modelClass: "Transformer",
  },
  Glm5NextForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    // The released GLM-5.3-Flash checkpoints keep one DeepSeek-style MTP
    // predictor under `model.language_model.layers.<num_hidden_layers>.*`
    // rather than a top-level `mtp.*` module.  The Transformers model
    // intentionally ignores that tail layer, so production truth needs the
    // same explicit aliasing as DeepSeek/GLM-5 DSA.
    mtpLayerAtTail: true,
    // Unlike the four-stream main stack, the released tail predictor carries
    // ordinary input/post-attention norms and reuses the main lm head.
    mtpStandardDecoderLayer: true,
    mtpLocalEmbedding: false,
    mtpSharedHeadProjection: false,
    visionFusion: "placeholder_scatter",
    linearAttentionMode: "glm5_next",
    visionInternalMerger: true,
    visionMergerMlp: true,
    visionSpecializedMerger: true,
    visionBlockClass: "Glm5NextVisionBlock",
    visionModelClass: "Glm5NextVisionModel",
    patchMergerClass: "Glm5NextVisionPatchMerger",
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionSpecialized: true,
    moeClass: "Glm5NextTextMoE",
    decoderLayerClass: "Glm5NextTextDecoderLayer",
    mlpClass: "Glm5NextTextMLP",
    rmsNormClass: "Glm5NextTextRMSNorm",
    attentionClass: { linear: "Glm5NextTextLinearAttention", gqa: "Glm5NextTextAttention", qwen35_full: "Glm5NextTextAttention" },
  },
  GlmLoopForConditionalGeneration: {
    requiresMoe: true,
    mtpLayerAtTail: true,
    mtpStandardDecoderLayer: true,
    mtpLocalEmbedding: false,
    mtpSharedHeadProjection: false,
    visionFusion: "placeholder_scatter",
    visionInternalMerger: true,
    visionMergerMlp: true,
    visionSpecializedMerger: true,
    visionBlockClass: "GlmLoopVisionBlock",
    visionModelClass: "GlmLoopVisionModel",
    patchMergerClass: "GlmLoopVisionPatchMerger",
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionSpecialized: true,
    moeClass: "GlmLoopTextMoE",
    decoderLayerClass: "GlmLoopTextDecoderLayer",
    mlpClass: "GlmLoopTextMLP",
    rmsNormClass: "GlmLoopTextRMSNorm",
    modelClass: "GlmLoopTextModel",
    attentionClass: { qsa: "GlmLoopTextAttention", mla: "GlmLoopTextAttention" },
  },
  KimiK25ForConditionalGeneration: {
    requiresMoe: true,
    visionFusion: "placeholder_expand",
    visionProjectorPath: "mm_projector",
    visionProjectorKind: "patchmerger",
    // K2.5/K2.6/K2.7 publish MoonViT tensors under
    // vision_tower.encoder.blocks.* (wqkv/wo/norm0/norm1/fc0/fc1).
    // The generic vision recipe used vision_tower.0 with a different
    // checkpoint layout, which left full production headers in checkpoint_gaps.
    visionTowerLayout: "encoder_blocks_fused",
    linearAttentionMode: "kimi",
    visionAttr: "vision_tower",
    moeClass: "DeepseekV3MoE",
    mlpClass: "DeepseekV3MLP",
    attentionClass: "DeepseekV3Attention",
    decoderLayerClass: "DeepseekV3DecoderLayer",
    rmsNormClass: "DeepseekV3RMSNorm",
    modelClass: "DeepseekV3Model",
  },
  KimiK3ForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_expand",
    visionProjectorPath: "mm_projector",
    visionProjectorKind: "patchmergerv2",
    linearAttentionMode: "kimi_k3",
    mlaPaths: { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm" },
    visionRope2d: true,
    visionTowerLayout: "encoder_blocks_fused",
    visionModelClass: "MoonViT3dPretrainedModel",
    sharedExpertsAreFused: true,
    ffn: { moe: "block_sparse_moe" },
    moeClass: "KimiSparseMoeBlock",
    latentMoE: true,
    mlpClass: "KimiMLP",
    attentionClass: { mla: "KimiMLAAttention", linear: "KimiDeltaAttention" },
    decoderLayerClass: "KimiDecoderLayer",
    rmsNormClass: "KimiRMSNorm",
    modelClass: "KimiLinearModel",
    visionAttr: "vision_tower",
  },
  KimiK31ForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_expand",
    visionProjectorPath: "mm_projector",
    visionProjectorKind: "patchmergerv2",
    linearAttentionMode: "kimi_k3",
    mlaPaths: { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm" },
    visionRope2d: true,
    visionTowerLayout: "encoder_blocks_fused",
    visionModelClass: "MoonViT3dPretrainedModel",
    sharedExpertsAreFused: true,
    ffn: { moe: "block_sparse_moe" },
    moeClass: "KimiSparseMoeBlock",
    latentMoE: true,
    mlpClass: "KimiMLP",
    attentionClass: { qsa: "KimiDSAAttention", mla: "KimiMLAAttention", linear: "KimiDeltaAttention" },
    decoderLayerClass: "KimiDecoderLayer",
    rmsNormClass: "KimiRMSNorm",
    modelClass: "KimiLinearModel",
    visionAttr: "vision_tower",
  },
  // Transformers' published MiniMax-M2 and GLM-4.7 implementations expose
  // separate q_proj/k_proj/v_proj leaves.  Do not infer a fused QKV weight
  // from the runtime's possible kernel fusion.
  DeepseekV3ForCausalLM: { requiresMoe: true, mtpLayerAtTail: true },
  DeepseekV32ForCausalLM: { requiresMoe: true, mtpLayerAtTail: true },
  GlmMoeDsaForCausalLM: { requiresMoe: true, mtpLayerAtTail: true },
  MiniMaxM2ForCausalLM: { requiresMoe: true, ffn: "block_sparse_moe", moeClass: "MiniMaxM2SparseMoeBlock", separateQkvQkNorm: true, sigmoidRouter: true },
  Glm4MoeForCausalLM: { requiresMoe: true, separateQkvQkNorm: true, sigmoidRouter: true, mtpLayerAtTail: true },
  Qwen3MoeForCausalLM: { requiresMoe: true },
  MiniMaxM3SparseForConditionalGeneration: {
    requiresMoe: true,
    visionFusion: "placeholder_scatter",
    visionProjectorPath: "multi_modal_projector",
    visionProjectorKind: "two_stage_patch_merge",
    visionProjectorMergePath: "patch_merge_mlp",
    visionNativeMiniMax: true,
    normMode: "gemma_rmsnorm",
    moeClass: "MiniMaxM3VLSparseMoeBlock",
    mlpClass: "MiniMaxM3VLDenseMLP",
    attentionClass: "MiniMaxM3VLAttention",
    decoderLayerClass: "MiniMaxM3VLDecoderLayer",
    rmsNormClass: "MiniMaxM3VLRMSNorm",
    modelClass: "MiniMaxM3VLTextModel",
    visionBlockClass: "MiniMaxM3VLVisionEncoderLayer",
    visionModelClass: "MiniMaxM3VLVisionModel",
    visionAttr: "vision_tower",
    // The forward module is vision_tower.vision_model, while the released
    // state dict places the same CLIP tower below that wrapper. Keep the
    // public Graph IR names readable, but bind header truth through these
    // exact, evidence-backed module aliases.
    checkpointPathAliases: [
      { from: "vision_tower.vision_model.embeddings.patch_embedding", to: "vision_tower.embeddings.proj" },
      { from: "vision_tower.vision_model.encoder.layers", to: "vision_tower.layers" },
      { from: "vision_tower.vision_model.pre_layrnorm", to: "vision_tower.pre_layrnorm" },
      { from: "vision_tower.vision_model.rotary_emb", to: "vision_tower.rotary_emb" },
    ],
    layersAttr: "language_model.layers",
    swigluVariant: "swigluoai",
    sigmoidRouter: true,
  },
  Qwen3_5ForConditionalGeneration: {
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_scatter",
    normMode: "gemma_rmsnorm",
    linearAttentionMode: "qwen3_5",
    visionInternalMerger: true,
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionBlockClass: "Qwen3_5VisionBlock",
    patchMergerClass: "Qwen3_5VisionPatchMerger",
    visionModelClass: "Qwen3_5VisionModel",
    attention: { linear: "linear_attn" },
    attentionClass: { linear: "Qwen3_5GatedDeltaNet", qwen35_full: "Qwen3_5Attention" },
    decoderLayerClass: "Qwen3_5DecoderLayer",
    mlpClass: "Qwen3_5MLP",
    rmsNormClass: "Qwen3_5RMSNorm",
    modelClass: "Qwen3_5TextModel",
  },
  Qwen3_5MoeForCausalLM: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    normMode: "gemma_rmsnorm",
    linearAttentionMode: "qwen3_5",
    attention: { linear: "linear_attn" },
    moeClass: "Qwen3_5MoeSparseMoeBlock",
    attentionClass: { linear: "Qwen3_5MoeGatedDeltaNet", qwen35_full: "Qwen3_5MoeAttention" },
    decoderLayerClass: "Qwen3_5MoeDecoderLayer",
    mlpClass: "Qwen3_5MoeMLP",
    rmsNormClass: "Qwen3_5MoeRMSNorm",
  },
  Qwen3_5MoeForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_scatter",
    normMode: "gemma_rmsnorm",
    linearAttentionMode: "qwen3_5",
    visionInternalMerger: true,
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionBlockClass: "Qwen3_5VisionBlock",
    patchMergerClass: "Qwen3_5VisionPatchMerger",
    visionModelClass: "Qwen3_5VisionModel",
    attention: { linear: "linear_attn" },
    moeClass: "Qwen3_5MoeSparseMoeBlock",
    attentionClass: { linear: "Qwen3_5MoeGatedDeltaNet", qwen35_full: "Qwen3_5MoeAttention" },
    decoderLayerClass: "Qwen3_5MoeDecoderLayer",
    mlpClass: "Qwen3_5MoeMLP",
    rmsNormClass: "Qwen3_5MoeRMSNorm",
    modelClass: "Qwen3_5MoeTextModel",
  },
  Qwen4ExpForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_scatter",
    linearAttentionMode: "qwen4_exp",
    visionInternalMerger: true,
    visionPackedAttention: true,
    visionPositionInterpolation: "bilinear",
    visionPositionAlignCorners: true,
    visionMergerPostshuffleNorm: false,
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionBlockClass: "Qwen3_5VisionBlock",
    patchMergerClass: "Qwen3_5VisionPatchMerger",
    visionModelClass: "Qwen3_5VisionModel",
    attention: { linear: "linear_attn" },
    moeClass: "Qwen4ExpTextSparseMoeBlock",
    decoderLayerClass: "Qwen4ExpTextDecoderLayer",
    mlpClass: "Qwen4ExpTextMLP",
    rmsNormClass: "Qwen4ExpTextRMSNorm",
    gatedResidualClass: "Qwen4ExpTextGatedResidual",
    layerMix: "hyper_connection",
    pleClass: "Qwen4ExpTextPLELayer",
    attentionClass: { linear: "Qwen4ExpTextGatedDeltaNet", qsa: "Qwen4ExpTextAttention", gqa: "Qwen4ExpTextAttention" },
  },
  Qwen4MoeForConditionalGeneration: {
    requiresMoe: true,
    requiresLinearAttentionDims: true,
    visionFusion: "placeholder_scatter",
    linearAttentionMode: "qwen4_exp",
    visionInternalMerger: true,
    visionPackedAttention: true,
    visionPositionInterpolation: "bilinear",
    visionPositionAlignCorners: true,
    visionMergerPostshuffleNorm: false,
    visionAttr: "visual",
    visionTowerLayout: "blocks",
    visionBlockClass: "Qwen4MoeVisionBlock",
    patchMergerClass: "Qwen4MoeVisionPatchMerger",
    visionModelClass: "Qwen4MoeVisionModel",
    attention: { linear: "linear_attn" },
    moeClass: "Qwen4MoeTextSparseMoeBlock",
    decoderLayerClass: "Qwen4MoeTextDecoderLayer",
    mlpClass: "Qwen4MoeTextMLP",
    rmsNormClass: "Qwen4MoeTextRMSNorm",
    gatedResidualClass: "Qwen4MoeTextGatedResidual",
    layerMix: "hyper_connection",
    pleClass: "Qwen4MoeTextPLELayer",
    attentionClass: { linear: "Qwen4MoeTextGatedDeltaNet", qsa: "Qwen4MoeTextAttention", gqa: "Qwen4MoeTextAttention" },
  },
};

/** 取某架构的配方；未登记的架构返回空配方（走各位的默认值）。 */
export function archRecipe(architecture) {
  return ARCH_RECIPES[String(architecture || "")] || {};
}

/** Public terminology used by the architecture gallery; display only. */
export function galleryAttentionLabel(architecture, kind) {
  const recipe = archRecipe(architecture);
  if (kind === "linear") return ["kimi_k3", "glm5_next", "bailing_kda"].includes(recipe.linearAttentionMode) ? "KDA" : "DeltaNet";
  if (kind === "mla" && recipe.linearAttentionMode === "kimi_k3") return "Gated MLA";
  if (kind === "dsa_sparse_mla" && recipe.linearAttentionMode === "kimi_k3") return "Gated DSA";
  if (kind === "dsa_sparse_mla" && recipe.linearAttentionMode === "bailing_kda") return "CSA";
  if (kind === "qwen35_full") return "Gated Attention";
  return {
    gqa: "GQA",
    qsa: "QSA",
    dsv4: "CSA/HCA",
    sparse: "MiniMax Sparse",
    dsa_sparse_mla: "DSA / MLA",
    mla: "MLA",
  }[kind] || String(kind || "Attention");
}

/** Explicit checkpoint path aliases for published wrapper/state-dict layouts. */
export function checkpointPathAliases(normalized) {
  const recipe = archRecipe(normalized?.architecture);
  const aliases = [...(recipe.checkpointPathAliases || [])];
  if (recipe.mtpLayerAtTail && normalized?.layers != null && normalized?.mtpModules > 0) {
    const layer = `layers.${normalized.layers}`;
    const suffixes = [
      ["embed_tokens", "mtp.embed_tokens"],
      ["enorm", "mtp.enorm"],
      ["hnorm", "mtp.hnorm"],
      ["eh_proj", "mtp.eh_proj"],
      ["shared_head", "mtp.shared_head"],
      ["input_layernorm", "mtp.layer.input_layernorm"],
      ["post_attention_layernorm", "mtp.layer.post_attention_layernorm"],
      ["self_attn", "mtp.layer.self_attn"],
      ["mlp", "mtp.layer.mlp"],
      ["mlp.gate", "mtp.layer.mlp.router"],
    ];
    for (const [source, target] of suffixes) {
      aliases.push({ from: `${layer}.${source}`, to: target });
    }
  }
  return aliases;
}

// 类名：配方 *Class 写 HF 全名；没写就用词干。不从 architectures[0] 剥前缀再拼
//（vLLM/SGLang 每个模型文件手写 class Foo）。
export function hfNamedClass(normalized, classKey, defaultStem, fallback, { kind } = {}) {
  const override = archRecipe(normalized?.architecture)[classKey];
  if (kind != null && override && typeof override === "object" && override[kind]) return override[kind];
  if (typeof override === "string") return override;
  return fallback || defaultStem || null;
}

// 路径段 = HF self.<name>。默认 self_attn / mlp；配方 attention / ffn 只登记偏离。
export function hfAttentionAttr(normalized, attentionKind) {
  const attention = archRecipe(normalized?.architecture).attention;
  if (attentionKind && attention?.[attentionKind]) return attention[attentionKind];
  return "self_attn";
}

export function hfFfnAttr(normalized, layerKind) {
  const ffn = archRecipe(normalized?.architecture).ffn;
  if (ffn && typeof ffn === "object" && layerKind && ffn[layerKind]) return ffn[layerKind];
  if (typeof ffn === "string") return ffn;
  return "mlp";
}

// 文本层 ModuleList 与视觉塔的 _modules 键。默认 layers（Llama/Qwen/DeepSeek 文本塔）；
// Qwen/GLM VL 的视觉塔叫 visual（modeling_qwen3_5 / modeling_glm5_next / modeling_qwen4_exp）；
// Kimi / MiniMax-M3 叫 vision_tower。MiniMax-M3 文本塔挂在 language_model 下。
export function hfLayersAttr(normalized) {
  return archRecipe(normalized?.architecture).layersAttr || "layers";
}

export function hfVisionAttr(normalized) {
  return archRecipe(normalized?.architecture).visionAttr || "visual";
}

function recipeOf(config) {
  return archRecipe(config?.architecture || (Array.isArray(config?.architectures) ? config.architectures[0] : undefined));
}

/** 配方位：写不出 config 字段判据的家族知识，直接读 ARCH_RECIPES。
 *  对象上已有同名布尔/字符串时用它（测试夹具 / 组网出口显式声明），否则读配方。 */
export function recipeLinearAttentionMode(config) {
  const raw = config?.raw ?? config;
  if (typeof raw?.linearAttentionMode === "string") return raw.linearAttentionMode;
  if (typeof config?.linearAttentionMode === "string") return config.linearAttentionMode;
  return recipeOf(config).linearAttentionMode || "generic";
}

// Runtime state dtype defaults differ between KDA and GDN even though both use
// the gated_delta_attention operator. Keep this architecture knowledge in the
// existing recipe registry, not in cost/profile consumers.
export function recipeStateKind(config, modelKind = recipeLinearAttentionMode(config)) {
  return ["kimi_k3", "glm5_next", "bailing_kda"].includes(modelKind) ? "kda" : "gdn";
}

export function recipeNormMode(config) {
  const raw = config?.raw ?? config;
  if (typeof raw?.normMode === "string") return raw.normMode;
  if (typeof config?.normMode === "string") return config.normMode;
  const text = typeof raw?.text_config === "object" && raw.text_config ? raw.text_config : raw;
  if (text?.use_gemma_norm ?? raw?.use_gemma_norm) return "gemma_rmsnorm";
  return recipeOf(config).normMode || "rmsnorm";
}

export function recipeSharedExpertsAreFused(config) {
  const raw = config?.raw ?? config;
  if (typeof raw?.sharedExpertsAreFused === "boolean") return raw.sharedExpertsAreFused;
  if (typeof config?.sharedExpertsAreFused === "boolean") return config.sharedExpertsAreFused;
  return Boolean(recipeOf(config).sharedExpertsAreFused);
}

export function recipeVisionInternalMerger(config) {
  const raw = config?.raw ?? config;
  if (typeof raw?.visionInternalMerger === "boolean") return raw.visionInternalMerger;
  if (typeof config?.visionInternalMerger === "boolean") return config.visionInternalMerger;
  const hasVision = typeof raw?.vision_config === "object" && raw.vision_config
    || raw?.hasVision
    || (typeof raw?.vision_n_layers === "number");
  return Boolean(hasVision && recipeOf(config).visionInternalMerger);
}

// Primary forward evidence: Qwen/GLM/MiniMax masked_scatter; Kimi
// _merge_input_ids_with_image_features; DeepSeek inference merge_image_embeddings.
// Do not infer an unfamiliar model's fusion mode from its display name or shape.
export function recipeVisionFusion(config) {
  return recipeOf(config).visionFusion || "unknown";
}

export function recipeAttentionOutputGate(config) {
  const raw = config?.raw ?? config;
  if (typeof raw?.attentionOutputGate === "boolean") return raw.attentionOutputGate;
  if (typeof config?.attentionOutputGate === "boolean") return config.attentionOutputGate;
  const text = typeof raw?.text_config === "object" && raw.text_config ? raw.text_config : raw;
  return Boolean(text?.attn_output_gate ?? raw?.attn_output_gate);
}

export function recipeFlag(config, key) {
  return Boolean(recipeOf(config)[key]);
}

export function recipeValue(config, key) {
  return recipeOf(config)[key];
}

// Canonical checkpoint names, shared by node emission and edge declarations.
export function mlaPaths(config) {
  // DeepSeekV3Attention and its Kimi/GLM descendants publish these exact
  // Module attributes.  Keep Graph IR canonical IDs aligned with checkpoint
  // paths; "q_a_norm"/"kv_a_norm" were display aliases, not real weights.
  return { qNorm: "q_a_layernorm", kvProjection: "kv_a_proj_with_mqa", kvNorm: "kv_a_layernorm",
    ...recipeValue(config, "mlaPaths") };
}
