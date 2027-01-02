# 架构台账参考（Architectures Reference）

> **定位**：架构识别的机器台账——`MODELS` 注册表（`architectures[0]` 精确键，
> 对标 vLLM `_TEXT_GENERATION_MODELS` / SGLang `_ModelRegistry.models`）+
> 配方表（类名 / 路径例外）。机器段由 `node scripts/gen-model-reference.mjs` 生成，
> 经 `npm --prefix frontend run docs:check` 逐字节守护。

## 人工段：识别链与纪律

- 识别链：`config.architectures[0]` 精确查 `MODELS`（**不做子串**，认不出即 `unsupported`）。
  视觉塔是该建模函数内部的可选子模块，不升格第二种架构名。
- `ARCH_RECIPES` 只收类名 / 路径例外与没有 config 字段判据的配方位；
  能用字段表达的一律走 `layers/schedule.js`。
- 新架构接入：registry 一行 + 一份组装函数；台账随后由生成器重写，
  `docs:check` 保证不落后于源文件。

<!-- BEGIN GENERATED: architectures -->

> **本节由 `node scripts/gen-model-reference.mjs` 生成，请勿手改。**
> 事实源 = `frontend/src/structure/models/index.js` 的 `MODELS`
>（key=`architectures[0]` 原字符串，对标 vLLM `_TEXT_GENERATION_MODELS` / SGLang `_ModelRegistry.models`）+
> `structure/archs/index.js` 的 `ARCH_RECIPES`（类名 / 路径例外）。
> `catalog 命中` = 75 个内置模型的精确计数。

## MODELS 注册表（23 条）

| architectures[0] | catalog 命中 |
|---|---|
| `DeepseekV3ForCausalLM` | 6 |
| `DeepseekV32ForCausalLM` | 1 |
| `DeepseekV4ForCausalLM` | 5 |
| `DeepseekV41ForCausalLM` | 3 |
| `Glm4MoeForCausalLM` | 1 |
| `GlmMoeDsaForCausalLM` | 6 |
| `Qwen3ForCausalLM` | 0 |
| `Qwen3_5ForConditionalGeneration` | 15 |
| `Qwen3_5MoeForConditionalGeneration` | 12 |
| `Qwen3_5MoeForCausalLM` | 2 |
| `Qwen3MoeForCausalLM` | 0 |
| `Qwen4ExpForConditionalGeneration` | 2 |
| `Qwen4MoeForConditionalGeneration` | 2 |
| `KimiK25ForConditionalGeneration` | 3 |
| `KimiK3ForConditionalGeneration` | 1 |
| `KimiK31ForConditionalGeneration` | 1 |
| `Glm5NextForConditionalGeneration` | 2 |
| `GlmLoopForConditionalGeneration` | 3 |
| `MiniMaxM2ForCausalLM` | 1 |
| `MiniMaxM3SparseForConditionalGeneration` | 3 |
| `BailingMoeV3VLForConditionalGeneration` | 1 |
| `HYV4FlashForConditionalGeneration` | 2 |
| `Ernie5_5_MoeForCausalLM` | 3 |

## 配方表 ARCH_RECIPES（22 条）

> 四个配方位（normMode / linearAttentionMode / visionInternalMerger / sharedExpertsAreFused）在 config 里没有对应字段，属人工登记的
> 家族知识（archs/index.js 头注：显式声明比藏在 `model_type.includes(...)` 里诚实）；
> 能用 config 字段表达的判据一律走 `layers/schedule.js`，不进配方表。

| architectures[0] | normMode | linearAttentionMode | visionInternalMerger | sharedExpertsAreFused | requiresMoe | visionFusion | visionAttr | visionTowerLayout | visionProjectorPath | visionProjectorKind | visionBlockClass | patchMergerClass | visionModelClass | mlaPaths | attention | moeClass | decoderLayerClass | mlpClass | rmsNormClass | modelClass | attentionClass | latentMoE | compressorApe | ffn | visionNativeVit | hashMoE | requiresLinearAttentionDims | mtpLayerAtTail | mtpStandardDecoderLayer | mtpLocalEmbedding | mtpSharedHeadProjection | visionMergerMlp | visionSpecializedMerger | visionSpecialized | visionRope2d | separateQkvQkNorm | sigmoidRouter | visionProjectorMergePath | visionNativeMiniMax | checkpointPathAliases | layersAttr | swigluVariant | visionPackedAttention | visionPositionInterpolation | visionPositionAlignCorners | visionMergerPostshuffleNorm | gatedResidualClass | layerMix | pleClass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `BailingMoeV3VLForConditionalGeneration` | — | `bailing_kda` | — | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | `linear_proj` | `mlp_gelu_sequential` | `Qwen3VLMoeVisionBlock` | `Qwen3VLMoeVisionPatchMerger` | `BailingMoeV3VLVisionModel` | `qNorm=q_a_layernorm, kvProjection=kv_a_proj_with_mqa, kvNorm=kv_a_layernorm, oProj=dense` | `linear=attention, qsa=attention, mla=attention` | `BailingMoeV3SparseMoeBlock` | `BailingMoeV3DecoderLayer` | `BailingMoeV3MLP` | `BailingMoeV3RMSNorm` | `BailingMoeV3Model` | `linear=BailingMoeV3KimiDeltaAttention, qsa=BailingMoeV3MultiLatentAttention, mla=BailingMoeV3MultiLatentAttention` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `HYV4FlashForConditionalGeneration` | — | — | ✓ | — | ✓ | `placeholder_scatter` | `vit` | — | — | — | — | — | — | `qNorm=q_a_layernorm, kvProjection=kv_a_proj_with_mqa, kvNorm=kv_a_layernorm, gateProj=linear_gate` | — | `HYV4FlashMoE` | `HYV4FlashDecoderLayer` | `HYV4FlashMLP` | `HYV4FlashRMSNorm` | `HYV4FlashModel` | `qsa=HYV4FlashDSAAttention, mla=HYV4FlashSWAMLAAttention` | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `Ernie5_5_MoeForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | `qNorm=q_a_layernorm, kvProjection=kv_a_proj_with_mqa, kvNorm=kv_a_layernorm, gateProj=gate_proj` | — | `Ernie5_5SparseMoeBlock` | `Ernie5_5DecoderLayer` | `Ernie5_5MLP` | `Ernie5_5RMSNorm` | `Ernie5_5Model` | `dsv4=Ernie5_5HCAAttention, qsa=Ernie5_5MLADSAAttention` | ✓ | ✓ | `moe=block_sparse_moe` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `DeepseekV4ForCausalLM` | — | — | — | — | ✓ | `image_span_overwrite` | `vision` | — | `aligner` | `deepseek_aligner` | — | — | — | — | — | `DeepseekV4SparseMoeBlock` | — | — | — | — | — | — | ✓ | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `DeepseekV41ForCausalLM` | — | — | — | — | ✓ | `image_span_overwrite` | `vision` | — | `aligner` | `deepseek_aligner` | — | — | — | — | — | `MoE` | `Block` | — | — | `Transformer` | — | — | — | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `Glm5NextForConditionalGeneration` | — | `glm5_next` | ✓ | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | — | — | `Glm5NextVisionBlock` | `Glm5NextVisionPatchMerger` | `Glm5NextVisionModel` | — | — | `Glm5NextTextMoE` | `Glm5NextTextDecoderLayer` | `Glm5NextTextMLP` | `Glm5NextTextRMSNorm` | — | `linear=Glm5NextTextLinearAttention, gqa=Glm5NextTextAttention, qwen35_full=Glm5NextTextAttention` | — | — | — | — | — | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `GlmLoopForConditionalGeneration` | — | — | ✓ | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | — | — | `GlmLoopVisionBlock` | `GlmLoopVisionPatchMerger` | `GlmLoopVisionModel` | — | — | `GlmLoopTextMoE` | `GlmLoopTextDecoderLayer` | `GlmLoopTextMLP` | `GlmLoopTextRMSNorm` | `GlmLoopTextModel` | `qsa=GlmLoopTextAttention, mla=GlmLoopTextAttention` | — | — | — | — | — | — | ✓ | ✓ | — | — | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `KimiK25ForConditionalGeneration` | — | `kimi` | — | — | ✓ | `placeholder_expand` | `vision_tower` | `encoder_blocks_fused` | `mm_projector` | `patchmerger` | — | — | — | — | — | `DeepseekV3MoE` | `DeepseekV3DecoderLayer` | `DeepseekV3MLP` | `DeepseekV3RMSNorm` | `DeepseekV3Model` | `DeepseekV3Attention` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `KimiK3ForConditionalGeneration` | — | `kimi_k3` | — | ✓ | ✓ | `placeholder_expand` | `vision_tower` | `encoder_blocks_fused` | `mm_projector` | `patchmergerv2` | — | — | `MoonViT3dPretrainedModel` | `qNorm=q_a_layernorm, kvProjection=kv_a_proj_with_mqa, kvNorm=kv_a_layernorm` | — | `KimiSparseMoeBlock` | `KimiDecoderLayer` | `KimiMLP` | `KimiRMSNorm` | `KimiLinearModel` | `mla=KimiMLAAttention, linear=KimiDeltaAttention` | ✓ | — | `moe=block_sparse_moe` | — | — | ✓ | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `KimiK31ForConditionalGeneration` | — | `kimi_k3` | — | ✓ | ✓ | `placeholder_expand` | `vision_tower` | `encoder_blocks_fused` | `mm_projector` | `patchmergerv2` | — | — | `MoonViT3dPretrainedModel` | `qNorm=q_a_layernorm, kvProjection=kv_a_proj_with_mqa, kvNorm=kv_a_layernorm` | — | `KimiSparseMoeBlock` | `KimiDecoderLayer` | `KimiMLP` | `KimiRMSNorm` | `KimiLinearModel` | `qsa=KimiDSAAttention, mla=KimiMLAAttention, linear=KimiDeltaAttention` | ✓ | — | `moe=block_sparse_moe` | — | — | ✓ | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `DeepseekV3ForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `DeepseekV32ForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `GlmMoeDsaForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `MiniMaxM2ForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | `MiniMaxM2SparseMoeBlock` | — | — | — | — | — | — | — | `block_sparse_moe` | — | — | — | — | — | — | — | — | — | — | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — |
| `Glm4MoeForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — |
| `Qwen3MoeForCausalLM` | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `MiniMaxM3SparseForConditionalGeneration` | `gemma_rmsnorm` | — | — | — | ✓ | `placeholder_scatter` | `vision_tower` | — | `multi_modal_projector` | `two_stage_patch_merge` | `MiniMaxM3VLVisionEncoderLayer` | — | `MiniMaxM3VLVisionModel` | — | — | `MiniMaxM3VLSparseMoeBlock` | `MiniMaxM3VLDecoderLayer` | `MiniMaxM3VLDenseMLP` | `MiniMaxM3VLRMSNorm` | `MiniMaxM3VLTextModel` | `MiniMaxM3VLAttention` | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | `patch_merge_mlp` | ✓ | `0=[object Object], 1=[object Object], 2=[object Object], 3=[object Object]` | `language_model.layers` | `swigluoai` | — | — | — | — | — | — | — |
| `Qwen3_5ForConditionalGeneration` | `gemma_rmsnorm` | `qwen3_5` | ✓ | — | — | `placeholder_scatter` | `visual` | `blocks` | — | — | `Qwen3_5VisionBlock` | `Qwen3_5VisionPatchMerger` | `Qwen3_5VisionModel` | — | `linear=linear_attn` | — | `Qwen3_5DecoderLayer` | `Qwen3_5MLP` | `Qwen3_5RMSNorm` | `Qwen3_5TextModel` | `linear=Qwen3_5GatedDeltaNet, qwen35_full=Qwen3_5Attention` | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `Qwen3_5MoeForCausalLM` | `gemma_rmsnorm` | `qwen3_5` | — | — | ✓ | — | — | — | — | — | — | — | — | — | `linear=linear_attn` | `Qwen3_5MoeSparseMoeBlock` | `Qwen3_5MoeDecoderLayer` | `Qwen3_5MoeMLP` | `Qwen3_5MoeRMSNorm` | — | `linear=Qwen3_5MoeGatedDeltaNet, qwen35_full=Qwen3_5MoeAttention` | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `Qwen3_5MoeForConditionalGeneration` | `gemma_rmsnorm` | `qwen3_5` | ✓ | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | — | — | `Qwen3_5VisionBlock` | `Qwen3_5VisionPatchMerger` | `Qwen3_5VisionModel` | — | `linear=linear_attn` | `Qwen3_5MoeSparseMoeBlock` | `Qwen3_5MoeDecoderLayer` | `Qwen3_5MoeMLP` | `Qwen3_5MoeRMSNorm` | `Qwen3_5MoeTextModel` | `linear=Qwen3_5MoeGatedDeltaNet, qwen35_full=Qwen3_5MoeAttention` | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `Qwen4ExpForConditionalGeneration` | — | `qwen4_exp` | ✓ | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | — | — | `Qwen3_5VisionBlock` | `Qwen3_5VisionPatchMerger` | `Qwen3_5VisionModel` | — | `linear=linear_attn` | `Qwen4ExpTextSparseMoeBlock` | `Qwen4ExpTextDecoderLayer` | `Qwen4ExpTextMLP` | `Qwen4ExpTextRMSNorm` | — | `linear=Qwen4ExpTextGatedDeltaNet, qsa=Qwen4ExpTextAttention, gqa=Qwen4ExpTextAttention` | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | `bilinear` | ✓ | — | `Qwen4ExpTextGatedResidual` | `hyper_connection` | `Qwen4ExpTextPLELayer` |
| `Qwen4MoeForConditionalGeneration` | — | `qwen4_exp` | ✓ | — | ✓ | `placeholder_scatter` | `visual` | `blocks` | — | — | `Qwen4MoeVisionBlock` | `Qwen4MoeVisionPatchMerger` | `Qwen4MoeVisionModel` | — | `linear=linear_attn` | `Qwen4MoeTextSparseMoeBlock` | `Qwen4MoeTextDecoderLayer` | `Qwen4MoeTextMLP` | `Qwen4MoeTextRMSNorm` | — | `linear=Qwen4MoeTextGatedDeltaNet, qsa=Qwen4MoeTextAttention, gqa=Qwen4MoeTextAttention` | — | — | — | — | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | ✓ | `bilinear` | ✓ | — | `Qwen4MoeTextGatedResidual` | `hyper_connection` | `Qwen4MoeTextPLELayer` |

<!-- END GENERATED: architectures -->
