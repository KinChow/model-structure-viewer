// MoE, router bias, residual stream (HC/MHC/AttnRes), PLE, MTP, DSpark, Engram, and Loop config normalization.
import { archRecipe } from "../archs/index.js";

const MOE_INTERMEDIATE_KEYS = ["moe_intermediate_size", "expert_intermediate_size"];
const EXPERT_KEYS = ["num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"];
const EXPERTS_PER_TOKEN_KEYS = ["num_experts_per_tok", "num_experts_per_token", "moe_top_k"];
const SHARED_EXPERT_KEYS = ["num_shared_experts", "n_shared_experts"];
const SHARED_EXPERT_INTERMEDIATE_KEYS = [
  "shared_expert_intermediate_size",
  "shared_expert_hidden_size",
  "shared_intermediate_size",
  "moe_shared_expert_intermediate_size",
];
const SHARED_EXPERT_GATE_WIDTH_KEYS = ["shared_expert_intermediate_size", "shared_expert_hidden_size"];
const NUM_HASH_LAYER_KEYS = ["num_hash_layers", "hash_moe_layers"];

/** Extract normalized MoE, residual-stream, and speculative/memory-block fields. */
export function normalizeMoeAndSpecialFields(config, textConfig, { pick, firstNumber, hasVision }) {
  const archName = Array.isArray(config?.architectures) ? config.architectures[0] : undefined;
  const recipe = archRecipe(archName);
  const sharedExpertsFused = Boolean(recipe.sharedExpertsAreFused);
  const mhcStreams = pick(["mhc_num_residual_streams", "hc_mult"]);
  const mhcOn = Boolean(textConfig?.mhc ?? config?.mhc) || mhcStreams != null;
  const sharedGateWidth = pick(SHARED_EXPERT_GATE_WIDTH_KEYS);
  const topkMethod = textConfig?.topk_method ?? config?.topk_method;
  const isSigmoidRouter = String(textConfig?.scoring_func ?? config?.scoring_func ?? "").toLowerCase() === "sigmoid"
    || Boolean(recipe.sigmoidRouter);
  const routerCorrectionBias = topkMethod === "noaux_tc"
    || isSigmoidRouter
    || Boolean(textConfig?.moe_router_enable_expert_bias ?? config?.moe_router_enable_expert_bias)
    || Boolean(textConfig?.moe_router_use_sigmoid ?? config?.moe_router_use_sigmoid);
  const hasCompressRatios = Array.isArray(textConfig?.compress_ratios) || Array.isArray(config?.compress_ratios);
  const routerBiasVl = routerCorrectionBias && hasVision && hasCompressRatios;

  return {
    numHashLayers: pick(NUM_HASH_LAYER_KEYS),
    scoringFunc: textConfig?.scoring_func ?? config?.scoring_func,
    routerCorrectionBias: routerCorrectionBias || undefined,
    routerBiasVl: routerBiasVl || undefined,
    routedScalingFactor: pick(["routed_scaling_factor"]),
    numExpertGroup: pick(["n_group", "num_expert_group", "n_groups"]),
    topkGroup: pick(["topk_group", "topk_groups"]),
    swigluLimit: pick(["swiglu_limit"]),
    swigluAlpha: pick(["swiglu_alpha"]),
    swigluBeta: pick(["swiglu_beta"]),
    hiddenAct: textConfig?.hidden_act ?? config?.hidden_act,
    situBeta: pick(["activation_situ_beta"]),
    situLinearBeta: pick(["activation_situ_linear_beta"]),
    normTopkProb: textConfig?.norm_topk_prob ?? config?.norm_topk_prob,
    moeSplitFeatureRouting: Boolean(textConfig?.moe_split_feature_routing ?? config?.moe_split_feature_routing) || undefined,
    moeIntermediateSize: pick(MOE_INTERMEDIATE_KEYS),
    experts: pick(EXPERT_KEYS),
    routedExpertHiddenSize: pick(["routed_expert_hidden_size", "moe_latent_size"]),
    latentMoeUseNorm: textConfig?.latent_moe_use_norm ?? config?.latent_moe_use_norm,
    dflyNumHiddenLayers: pick(["dfly_num_hidden_layers"]),
    dflyIntermediateSize: pick(["dfly_intermediate_size"]),
    dflyHasOwnLmHead: Boolean(textConfig?.dfly_has_own_lm_head ?? config?.dfly_has_own_lm_head) || undefined,
    dflyLogitCorrectionRank: pick(["dfly_logit_correction_rank"]),
    dflyLogitCorrectionIntermediateSize: pick(["dfly_logit_correction_intermediate_size"]),
    engramLayerHeadVocabSizes: textConfig?.engram_layer_head_vocab_sizes ?? config?.engram_layer_head_vocab_sizes,
    expertsPerToken: pick(EXPERTS_PER_TOKEN_KEYS),
    sharedExperts: pick(SHARED_EXPERT_KEYS) ?? (sharedGateWidth > 0 ? 1 : undefined),
    sharedExpertIntermediateSize: pick(SHARED_EXPERT_INTERMEDIATE_KEYS)
      ?? ((firstNumber(textConfig, EXPERT_KEYS) ?? firstNumber(config, EXPERT_KEYS))
        ? (() => {
          const moeI = firstNumber(textConfig, MOE_INTERMEDIATE_KEYS) ?? firstNumber(config, MOE_INTERMEDIATE_KEYS);
          return moeI != null && sharedExpertsFused
            ? moeI * (pick(SHARED_EXPERT_KEYS) ?? 1)
            : moeI;
        })()
        : undefined),
    sharedExpertGate: sharedGateWidth > 0,
    hyperConnectionCount: pick(["hc_count"]),
    hyperConnectionLowrank: pick(["hc_lowrank"]),
    pleLayerIds: Array.isArray(textConfig?.ple_layer_ids) ? textConfig.ple_layer_ids : Array.isArray(config?.ple_layer_ids) ? config.ple_layer_ids : [],
    pleEmbedDim: pick(["ple_embed_dim"]),
    pleNgramSize: pick(["ngram_size"]),
    pleHeadsPerNgram: pick(["heads_per_ngram"]),
    pleConvKernelSize: pick(["ple_conv_kernel_size"]),
    ngramVocabSizeBase: pick(["ngram_vocab_size_base"]),
    makeNgramVocabSizeDivisibleBy: pick(["make_ngram_vocab_size_divisible_by"]),
    attnResBlockSize: pick(["attn_res_block_size"]),
    multiHyperConnection: mhcOn,
    mhcNumResidualStreams: mhcStreams,
    mhcSinkhornIterations: pick(["mhc_sinkhorn_iterations", "hc_sinkhorn_iters"]),
    mhcTau: pick(["mhc_tau"]),
    mhcEps: pick(["hc_eps", "mhc_eps"]),
    mhcPostMultValue: pick(["mhc_post_mult_value"]) ?? (mhcOn ? 2 : undefined),
    mtpModules: pick(["num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_modules"])
      ?? ((textConfig?.use_mtp ?? config?.use_mtp) ? 1 : undefined),
    dsparkTargetLayerIds: Array.isArray(textConfig?.dspark_target_layer_ids)
      ? textConfig.dspark_target_layer_ids
      : Array.isArray(config?.dspark_target_layer_ids) ? config.dspark_target_layer_ids : [],
    dsparkBlockSize: pick(["dspark_block_size"]),
    dsparkMarkovRank: pick(["dspark_markov_rank"]),
    dsparkNoiseTokenId: pick(["dspark_noise_token_id"]),
    dsparkNRoutedExperts: pick(["dspark_n_routed_experts"]),
    dsparkNumExpertsPerTok: pick(["dspark_num_experts_per_tok"]),
    engramLayerIds: Array.isArray(textConfig?.engram_layer_ids)
      ? textConfig.engram_layer_ids
      : Array.isArray(config?.engram_layer_ids) ? config.engram_layer_ids : [],
    engramNumEmbeddings: Array.isArray(textConfig?.engram_num_embeddings)
      ? textConfig.engram_num_embeddings.map((value) => Number(value)).filter((value) => Number.isFinite(value))
      : Array.isArray(config?.engram_num_embeddings)
        ? config.engram_num_embeddings.map((value) => Number(value)).filter((value) => Number.isFinite(value))
        : [],
    engramMaxNgramSize: pick(["engram_max_ngram_size"]),
    engramNHeads: pick(["engram_n_heads", "engram_n_head_per_ngram"]),
    engramHeadDim: pick(["engram_head_dim"]) ?? (() => {
      const perNgram = pick(["engram_n_embed_per_ngram"]);
      const heads = pick(["engram_n_head_per_ngram"]);
      return perNgram && heads ? perNgram / heads : undefined;
    })(),
    loopPreludeLayers: pick(["loop_prelude_layers"]),
    loopLayers: pick(["loop_layers"]),
    loopCodaLayers: pick(["loop_coda_layers"]),
    loopCycles: pick(["loop_cycles"]),
    loopSwaWindow: pick(["loop_swa_window"]),
  };
}
