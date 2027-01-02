// Linear, norm, activation, vision, MoE, linear-attention/SSM, and residual fromNode extractors.
import { compressedOutputTokens } from "../counts.js";
import { paramBytes } from "../paramDtypes.js";
import { recipeLinearAttentionMode } from "../../../archs/index.js";
import {
  derivedLinearShape,
  expertFractionFor,
  gatedDeltaStateCtx,
  linearAttentionDimensions,
  linearLogicalShape,
  mhcDim,
  mhcMixRows,
  normWeightWidth,
  staticWidth,
} from "./helpers.js";

const rmsnorm = ({ node, bytesPerElement, operatorId, tokens, options }) => ({
  tokens: node?.attributes?.compression_output_ratio
    ? compressedOutputTokens({
      batch: options?.batch ?? 1,
      sequence: options?.sequence ?? 1,
      phase: options?.phase ?? "prefill",
      ratio: node.attributes.compression_output_ratio,
    })
    : tokens,
  hidden: staticWidth(node?.input_shape) || 0,
  bytesPerElement,
  weightOne: operatorId === "gemma_rmsnorm",
  weightWidth: normWeightWidth(node?.input_shape) || undefined,
  affineBias: node?.attributes?.affine_bias === true,
});

const split = () => ({});

export const LINEAR_AND_MOE_FROM_NODE = {
  linear: ({ node, config, path, bytesPerElement, tokens }) => {
    if (/(^|\.)embed(_tokens)?$/.test(String(node?.id || path))) {
      const hidden = staticWidth(node?.output_shape) || config?.hiddenSize || 0;
      return { embedGather: true, tokens, hidden, bytesPerElement };
    }
    const expertFraction = expertFractionFor(node?.id || path, config);
    const logical = linearLogicalShape(node) || derivedLinearShape(node);
    if (!logical) return null;
    return {
      logicalShape: logical,
      tokens: tokens * (node?.attributes?.linear_application_groups || 1),
      bytesPerElement,
      expertFraction,
      bias: node?.attributes?.bias === true,
    };
  },
  rmsnorm,
  gemma_rmsnorm: rmsnorm,
  gated_rmsnorm: ({ node, bytesPerElement, tokens }) => ({
    tokens,
    hidden: staticWidth(node?.input_shape) || 0,
    bytesPerElement,
    gated: true,
    weightWidth: normWeightWidth(node?.input_shape) || undefined,
  }),
  vision_activation: ({ node, bytesPerElement, tokens }) => ({
    tokens, intermediate: staticWidth(node?.output_shape) || 0, bytesPerElement,
  }),
  vision_position: ({ node, bytesPerElement, tokens }) => ({
    tokens,
    hidden: staticWidth(node?.output_shape) || 0,
    bytesPerElement,
    weightElements: node?.attributes?.position_weight_elements || 0,
  }),
  vision_merge: ({ node, config, bytesPerElement, tokens }) => {
    const inWidth = staticWidth(node?.input_shape) || 0;
    const outWidth = staticWidth(node?.output_shape) || 0;
    const mergeSize = Math.max(config?.visionMergeSize || 1, 1);
    const outTokens = Math.max(1, Math.floor(tokens / (mergeSize * mergeSize)));
    return { inElements: inWidth * tokens, outElements: outWidth * outTokens, bytesPerElement };
  },
  vision_downsample: ({ node, config, bytesPerElement, tokens }) => {
    const logical = linearLogicalShape(node) || derivedLinearShape(node);
    if (!logical) return null;
    const mergeSize = Math.max(config?.visionMergeSize || 1, 1);
    return {
      logicalShape: logical,
      tokens: Math.max(1, Math.floor(tokens / (mergeSize * mergeSize))),
      bytesPerElement,
      bias: node?.attributes?.bias === true,
    };
  },
  split,
  mla_kv_split: split,
  qwen_qkvz_split: split,
  attention_qkv_split: split,
  attn_res_snapshot: ({ node, tokens, bytesPerElement }) => ({
    tokens,
    hidden: staticWidth(node?.output_shape) || 0,
    snapshots: node?.attributes?.snapshot_count,
    previousSnapshots: node?.attributes?.previous_snapshot_count,
    bytesPerElement,
  }),
  swiglu: ({ node, bytesPerElement, tokens }) => ({
    tokens, intermediate: staticWidth(node?.output_shape) || 0, bytesPerElement,
  }),
  situ_glu: ({ node, bytesPerElement, tokens }) => ({
    tokens,
    intermediate: staticWidth(node?.output_shape) || 0,
    bytesPerElement,
    linearBeta: node?.attributes?.situ_linear_beta,
  }),
  fused_moe_mlp: ({ node, config, bytesPerElement, tokens }) => ({
    tokens,
    topk: config?.expertsPerToken || 1,
    experts: node?.attributes?.weightMatrices?.[0]?.count ?? config?.experts ?? 0,
    expertHidden: node?.attributes?.latent_size || config?.routedExpertHiddenSize || config?.hiddenSize || 0,
    expertIntermediate: config?.moeIntermediateSize || config?.intermediateSize || 0,
    activation: node?.attributes?.activation,
    linearBeta: node?.attributes?.situ_linear_beta,
    bytesPerElement,
  }),
  causal_conv1d: ({ config, bytesPerElement, tokens, phase }) => {
    const { keyProjection, valueProjection } = linearAttentionDimensions(config);
    return {
      tokens,
      channels: 2 * keyProjection + valueProjection,
      kernel: config?.linearConvKernelSize || 0,
      bytesPerElement,
      phase,
    };
  },
  linear_attention: ({ node, config, options, path, bytesPerElement, tokens, phase }) => {
    const idPath = String(node?.id || path);
    if (/short_conv|conv/.test(idPath)) {
      const { keyProjection, valueProjection } = linearAttentionDimensions(config);
      return {
        variant: "conv",
        tokens,
        channels: 2 * keyProjection + valueProjection,
        kernel: config?.linearConvKernelSize || 0,
        bytesPerElement,
        phase,
        includeWeights: false,
        includeConvState: false,
      };
    }
    if (/state|recurrent/.test(idPath)) {
      return {
        variant: "state",
        ...gatedDeltaStateCtx(
          config,
          { batch: options.batch ?? 1, sequence: options.sequence ?? 1, phase, stateBytesPerSequence: options.stateBytesPerSequence },
          bytesPerElement,
          String(node?.attributes?.model_kind || ""),
          recipeLinearAttentionMode(config) === "generic",
        ),
      };
    }
    return { variant: "zero" };
  },
  gated_delta_attention: ({ node, config, options, bytesPerElement, phase }) => gatedDeltaStateCtx(
    config,
    { batch: options.batch ?? 1, sequence: options.sequence ?? 1, phase, stateBytesPerSequence: options.stateBytesPerSequence },
    bytesPerElement,
    String(node?.attributes?.model_kind || ""),
    recipeLinearAttentionMode(config) === "generic",
  ),
  topk: ({ config, bytesPerElement, tokens }) => ({
    tokens, experts: config?.experts || 0, topk: config?.expertsPerToken || 0, bytesPerElement, normTopkProb: config?.normTopkProb ?? true,
  }),
  moe_dispatch: ({ node, config, bytesPerElement, tokens }) => ({
    tokens, hidden: staticWidth(node?.input_shape) || config?.hiddenSize || 0, topk: config?.expertsPerToken || 0, bytesPerElement,
  }),
  moe_combine: ({ node, config, bytesPerElement, tokens }) => ({
    tokens, hidden: staticWidth(node?.input_shape) || config?.hiddenSize || 0, topk: config?.expertsPerToken || 0, bytesPerElement,
  }),
  residual_add: ({ node, config, bytesPerElement, tokens }) => ({
    tokens, hidden: staticWidth(node?.output_shape) || config?.hiddenSize || 0, bytesPerElement,
  }),
  identity: () => ({ copy: false }),
  multimodal_fusion: ({ config, options, bytesPerElement, phase }) => ({
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    visionTokens: config?.visionTokens || 1,
    hidden: config?.hiddenSize,
    visionHidden: config?.visionFusionInputSize
      || config?.visionOutputSize
      || config?.visionHiddenSize
      || config?.hiddenSize,
    bytesPerElement,
    phase,
  }),
  index_reuse: () => ({ copy: false }),
  moe_add: ({ node, config, bytesPerElement, tokens }) => ({
    tokens, hidden: staticWidth(node?.output_shape) || config?.hiddenSize || 0, bytesPerElement,
  }),
  dsv4_hash_route: ({ config, bytesPerElement, tokens }) => ({
    tokens, topk: config?.expertsPerToken || 0, bytesPerElement,
  }),
  attention_residual: ({ node, config, bytesPerElement, tokens }) => ({
    tokens,
    hidden: config?.hiddenSize || 0,
    bytesPerElement,
    candidates: node?.attributes?.candidate_states,
    skipped: node?.attributes?.execution_skipped === true,
  }),
  hyper_connection: ({ node, config, bytesPerElement, tokens }) => ({
    tokens,
    hidden: config?.hiddenSize || 0,
    streams: config?.hyperConnectionCount || 1,
    lowrank: config?.hyperConnectionLowrank || 0,
    b: bytesPerElement,
    useCombine: node?.attributes?.hc_use_combine !== false,
    stage: node?.attributes?.hc_stage || "read",
  }),
  ple: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    const hcHidden = H * (config?.hyperConnectionCount || 1);
    const ple = config?.pleEmbedDim || 0;
    return {
      key: { logicalShape: [hcHidden, ple], tokens, bytesPerElement },
      value: { logicalShape: [H, ple], tokens, bytesPerElement },
      norm: { tokens, hidden: hcHidden, bytesPerElement },
      conv: { tokens, channels: hcHidden, kernel: config?.pleConvKernelSize || 1, bytesPerElement },
      add: { tokens, hidden: H, bytesPerElement },
    };
  },
  mhc_pre: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return {
      mix: { tokens, width: H, bytesPerElement },
      matrix: { logicalShape: [mhcMixRows(config), mhcDim(config, H)], tokens, bytesPerElement, weightBytesPerElement: paramBytes("mhc_fn") },
      base: { logicalShape: [mhcMixRows(config), 1], tokens: 0, bytesPerElement: paramBytes("mhc_base") },
      scale: { logicalShape: [3, 1], tokens: 0, bytesPerElement: paramBytes("mhc_scale") },
      norm: { tokens, hidden: H, bytesPerElement },
      sinkhorn: { tokens, streams: config?.mhcNumResidualStreams || 0, iterations: config?.mhcSinkhornIterations || 0, bytesPerElement },
      merge: { tokens, hidden: H, bytesPerElement },
    };
  },
  mhc_post: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return {
      combine: { logicalShape: [mhcMixRows(config), mhcDim(config, H)], tokens, bytesPerElement, weightsShared: true },
      inject: { tokens, hidden: H, bytesPerElement },
    };
  },
  mhc_fused_post_pre: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return {
      post: { tokens, width: H, bytesPerElement },
      inject: { tokens, hidden: H, bytesPerElement },
      pre: { tokens, width: H, bytesPerElement },
      matrix: { logicalShape: [mhcMixRows(config), mhcDim(config, H)], tokens, bytesPerElement, weightBytesPerElement: paramBytes("mhc_fn") },
      base: { logicalShape: [mhcMixRows(config), 1], tokens: 0, bytesPerElement: paramBytes("mhc_base") },
      scale: { logicalShape: [3, 1], tokens: 0, bytesPerElement: paramBytes("mhc_scale") },
      norm: { tokens, hidden: H, bytesPerElement },
      sinkhorn: { tokens, streams: config?.mhcNumResidualStreams || 0, iterations: config?.mhcSinkhornIterations || 0, bytesPerElement },
    };
  },
  mhc_contract: ({ config, bytesPerElement, tokens }) => {
    const H = config?.hiddenSize || 0;
    return { contract: { tokens, hidden: H, bytesPerElement } };
  },
  engram_gate: ({ config, bytesPerElement, tokens }) => ({
    tokens, hc: config?.mhcNumResidualStreams || 1, hidden: config?.hiddenSize || 0, bytesPerElement,
  }),
  loop_region_gate: ({ node, config, bytesPerElement, tokens }) => ({
    tokens, hidden: staticWidth(node?.output_shape) || config?.hiddenSize || 0, bytesPerElement,
  }),
};
