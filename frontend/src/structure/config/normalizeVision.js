// Vision config field normalization (pure helper for normalizeConfig).
import { recipeVisionInternalMerger } from "../archs/index.js";
import { derivedHeadDim, firstNumber as firstNum } from "./primitives.js";

function visionPatchTokenCount(config) {
  const imageSize = firstNum(config, ["image_size"]);
  const patchSize = firstNum(config, ["patch_size"]);
  if (!imageSize || !patchSize) {
    const positionCount = firstNum(config, ["num_position_embeddings"]);
    if (positionCount) return positionCount;
    const height = firstNum(config, ["init_pos_emb_height"]);
    const width = firstNum(config, ["init_pos_emb_width"]);
    if (height && width) return height * width;
    return undefined;
  }
  const patches = Math.floor(imageSize / patchSize);
  return patches * patches;
}

function visionMergeSize(config) {
  return firstNum(config, ["spatial_merge_size"])
    ?? firstNum(config?.img_token_compression_config, ["spatial_merge_size"])
    ?? (Array.isArray(config?.merge_kernel_size) ? firstNum({ value: config.merge_kernel_size[0] }, ["value"]) : undefined)
    ?? 1;
}

function visionTokenCount(config) {
  const declared = firstNum(config, ["max_n_token", "max_image_tokens", "img_max_token_num"]);
  if (declared) return declared;
  const patchTokens = visionPatchTokenCount(config);
  const merge = visionMergeSize(config);
  return patchTokens ? Math.floor(patchTokens / (merge * merge)) : undefined;
}

/** Extract normalized vision fields from nested or flat vision configuration. */
export function normalizeVisionFields(config, { hiddenSize, layerKeys, hiddenKeys }) {
  const nestedVisionConfig = typeof config?.vision_config === "object" && config.vision_config ? config.vision_config : null;
  const flatVisionConfig = firstNum(config, ["vision_n_layers"]) != null
    ? {
      num_hidden_layers: firstNum(config, ["vision_n_layers"]),
      hidden_size: firstNum(config, ["vision_dim"]),
      num_attention_heads: firstNum(config, ["vision_n_heads"]),
      intermediate_size: firstNum(config, ["vision_inter_dim"]),
      patch_size: firstNum(config, ["vision_patch_size"]),
      spatial_merge_size: firstNum(config, ["vision_downsample_ratio"]),
      max_n_token: firstNum(config, ["vision_max_n_token"]),
    }
    : null;
  const visionConfig = nestedVisionConfig || flatVisionConfig;
  const hasVision = Boolean(visionConfig) && config?.language_model_only !== true;
  const visionLayers = visionConfig ? firstNum(visionConfig, [...layerKeys, "depth", "vt_num_hidden_layers"]) : undefined;
  const hasVisionProjector = Boolean(nestedVisionConfig)
    || (hasVision && (visionConfig?.hidden_size ?? 0) !== hiddenSize);
  const visionOutputSize = visionConfig
    ? firstNum(visionConfig, ["out_hidden_size", "vision_hidden_size"])
      ?? firstNum(visionConfig, ["vt_hidden_size", "mm_hidden_size"])
      ?? firstNum(visionConfig, hiddenKeys)
    : undefined;
  const visionFusionInputSize = hasVision
    ? (recipeVisionInternalMerger(config)
      ? (visionOutputSize ?? hiddenSize)
      : hasVisionProjector
        ? hiddenSize
        : (visionOutputSize ?? hiddenSize))
    : undefined;

  return {
    visionConfig,
    hasVision,
    hasVisionProjector,
    visionLayers,
    visionHiddenSize: visionConfig ? firstNum(visionConfig, [...hiddenKeys, "vt_hidden_size"]) : undefined,
    visionOutputSize,
    visionFusionInputSize,
    visionAttentionHeads: visionConfig ? firstNum(visionConfig, ["num_heads", "num_attention_heads", "vt_num_attention_heads"]) : undefined,
    visionQkvHiddenSize: visionConfig ? firstNum(visionConfig, ["qkv_hidden_size"]) : undefined,
    visionProjectorType: visionConfig?.mm_projector_type || visionConfig?.projector_type || undefined,
    visionDownsampleRatio: firstNum(visionConfig, ["downsample_ratio"])
      ?? firstNum(config, ["vision_downsample_ratio"]),
    visionHeadDim: visionConfig
      ? firstNum(visionConfig, ["head_dim", "attention_head_dim"])
        ?? derivedHeadDim(
          firstNum(visionConfig, ["qkv_hidden_size"]) ?? firstNum(visionConfig, [...hiddenKeys, "vt_hidden_size"]),
          firstNum(visionConfig, ["num_heads", "num_attention_heads", "vt_num_attention_heads"]),
        )
      : undefined,
    visionIntermediateSize: visionConfig ? firstNum(visionConfig, ["intermediate_size", "vt_intermediate_size"]) : undefined,
    visionPatchSize: visionConfig ? firstNum(visionConfig, ["patch_size"]) : undefined,
    visionTemporalPatchSize: visionConfig
      ? firstNum(visionConfig, ["temporal_patch_size"])
        ?? firstNum(visionConfig?.img_token_compression_config, ["temporal_patch_size"])
      : undefined,
    visionChannels: visionConfig ? firstNum(visionConfig, ["in_channels", "num_channels"]) : undefined,
    visionImageSize: visionConfig ? firstNum(visionConfig, ["image_size"]) : undefined,
    visionSpatialMergeSize: visionConfig
      ? firstNum(visionConfig, ["spatial_merge_size"])
        ?? firstNum(visionConfig?.img_token_compression_config, ["spatial_merge_size"])
        ?? (Array.isArray(visionConfig?.merge_kernel_size) ? firstNum({ value: visionConfig.merge_kernel_size[0] }, ["value"]) : undefined)
      : undefined,
    visionTokens: visionConfig ? visionTokenCount(visionConfig) : undefined,
    visionPatchTokens: visionConfig ? visionPatchTokenCount(visionConfig) : undefined,
    visionPositionHeight: visionConfig ? firstNum(visionConfig, ["init_pos_emb_height"]) : undefined,
    visionPositionWidth: visionConfig ? firstNum(visionConfig, ["init_pos_emb_width"]) : undefined,
    visionPositionCount: visionConfig ? firstNum(visionConfig, ["num_position_embeddings"]) : undefined,
    visionMergeSize: visionConfig ? visionMergeSize(visionConfig) : 1,
    visionMergerIntermediateSize: visionConfig ? firstNum(visionConfig, ["projection_intermediate_size"]) : undefined,
    visionMlpGated: visionConfig
      ? String(visionConfig.hidden_act || "").toLowerCase().includes("silu")
        || String(visionConfig.hidden_act || "").toLowerCase().includes("swish")
      : false,
  };
}
