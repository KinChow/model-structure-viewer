// MoE routing/dispatch/combine, fused MoE MLP, causal conv, and linear-attention/SSM state counts.
import { gather } from "../atoms.js";
import { paramBytes } from "../paramDtypes.js";
import { situGluCounts, swigluCounts } from "./linearAndElementwise.js";

export function causalConvCounts({ tokens, channels, kernel, bytesPerElement }) {
  return {
    matrix: tokens * channels * kernel,
    vector: tokens * channels,
    sfu: 2 * tokens * channels,
    bytes: {
      weights: channels * kernel * bytesPerElement,
      actIn: tokens * channels * bytesPerElement,
      actOut: tokens * channels * bytesPerElement,
    },
  };
}

export function causalShortConvCounts({ tokens, channels, kernel, bytesPerElement, phase = "prefill", includeWeights = true, includeConvState }) {
  const convStateElements = (includeConvState ?? phase === "decode") ? channels * Math.max(kernel - 1, 0) : 0;
  return {
    matrix: tokens * channels * kernel,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: includeWeights ? channels * kernel * bytesPerElement : 0,
      actIn: (tokens * channels + convStateElements) * bytesPerElement,
      actOut: (tokens * channels + convStateElements) * bytesPerElement,
    },
  };
}

export function linearAttentionStateCounts({ tokens, heads = 1, keyDim, valueDim, bytesPerElement, delta = false, stateSteps = undefined }) {
  const state = heads * keyDim * valueDim;
  const steps = stateSteps ?? tokens;
  return {
    matrix: (delta ? 3 : 2) * tokens * state,
    vector: steps * state,
    sfu: steps * heads * (delta ? 3 : 1),
    bytes: {
      weights: 0,
      actIn: 2 * steps * state * bytesPerElement,
      actOut: steps * state * bytesPerElement,
    },
  };
}

export function topkCounts({ tokens, experts, topk, bytesPerElement, normTopkProb = true }) {
  return {
    matrix: 0,
    vector: tokens * experts + (normTopkProb ? tokens * Math.max(topk - 1, 0) : 0),
    sfu: normTopkProb ? tokens * topk : 0,
    bytes: { weights: 0, actIn: tokens * experts * bytesPerElement, actOut: tokens * topk * (bytesPerElement + 4) },
  };
}

export function moeDispatchCounts({ tokens, hidden, topk, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: 0, actIn: tokens * hidden * bytesPerElement, actOut: tokens * topk * hidden * bytesPerElement },
  };
}

export function moeCombineCounts({ tokens, hidden, topk, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 2 * tokens * topk * hidden,
    sfu: 0,
    bytes: { weights: 0, actIn: (tokens * topk * hidden + tokens * topk) * bytesPerElement, actOut: tokens * hidden * bytesPerElement },
  };
}

export function fusedMoeMlpCounts({ tokens, topk, experts, expertHidden, expertIntermediate, bytesPerElement, activation: activationId, linearBeta }) {
  const activationCounts = activationId === "situ" ? situGluCounts : swigluCounts;
  const activation = activationCounts({ tokens: tokens * topk, intermediate: expertIntermediate, bytesPerElement, linearBeta });
  const touchedExperts = experts > 0 ? Math.min(topk * tokens, experts) : topk;
  return {
    matrix: tokens * 3 * expertHidden * expertIntermediate * topk,
    vector: activation.vector,
    sfu: activation.sfu,
    bytes: {
      weights: 3 * touchedExperts * expertHidden * expertIntermediate * bytesPerElement,
      actIn: activation.bytes.actIn,
      actOut: activation.bytes.actOut,
    },
  };
}

export function hashRouteCounts({ tokens, topk, bytesPerElement }) {
  return gather({ rows: tokens, width: topk, bytesPerElement });
}

/** Standard chunked linear attention block length (A6). */
export const LINEAR_ATTENTION_CHUNK = 64;

export function gatedDeltaStateCounts({
  batch = 1, sequence = 1, phase = "prefill", bytesPerElement,
  keyHeads = 0, valueHeads = 0, keyDim = 0, valueDim = 0,
  convKernelSize = 0, generic = false, gdnScalars, stateBytesPerSequence,
}) {
  const kernel = Math.max(0, (convKernelSize || 1) - 1);
  const convElements = keyHeads * keyDim * 2 + valueHeads * valueDim;
  const recurrentElements = valueHeads * valueDim * keyDim;
  const stateBytes = stateBytesPerSequence ?? (convElements * kernel + recurrentElements) * bytesPerElement;
  const safeBatch = Math.max(batch, 1);
  const steps = phase === "decode"
    ? safeBatch
    : safeBatch * Math.ceil(Math.max(sequence, 1) / LINEAR_ATTENTION_CHUNK);
  const recurrentState = (valueHeads || keyHeads || 1) * (keyDim || 0) * (valueDim || 0);
  const heads = valueHeads || keyHeads || 1;
  const scalars = gdnScalars ?? 2 * heads;
  const stateUpdate = generic
    ? keyHeads * valueHeads * keyDim * valueDim
    : 3 * valueHeads * valueDim * keyDim;
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  return {
    matrix: queryTokens * stateUpdate,
    vector: steps * recurrentState,
    sfu: steps * heads * 3,
    bytes: {
      weights: scalars * paramBytes("gdn_decay"),
      actIn: stateBytes * steps,
      actOut: stateBytes * steps,
    },
  };
}
