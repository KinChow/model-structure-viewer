// Linear projections, norms, activations, residuals, and memory-movement action counts.
import { add, softmax } from "../atoms.js";

export function linearCounts({ logicalShape, tokens, bytesPerElement, weightBytesPerElement, bias = false, expertFraction = 1, weightsShared = false }) {
  const [out, inDim] = logicalShape;
  return {
    matrix: tokens * out * inDim * expertFraction,
    vector: bias ? tokens * out : 0,
    sfu: 0,
    bytes: {
      weights: weightsShared ? 0 : (out * inDim + (bias ? out : 0)) * (weightBytesPerElement ?? bytesPerElement),
      actIn: tokens * inDim * bytesPerElement,
      actOut: tokens * out * bytesPerElement,
    },
  };
}

export function rmsnormCounts({ tokens, hidden, bytesPerElement, weightOne = false, gated = false, weightWidth, affineBias = false }) {
  if (tokens <= 0) {
    return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  }
  const gate = gated ? hidden * tokens : 0;
  const weightElements = (weightWidth ?? hidden) * (affineBias ? 2 : 1);
  return {
    matrix: 0,
    vector: 4 * hidden * tokens - tokens + (weightOne ? hidden * tokens : 0) + gate,
    sfu: tokens + (gated ? 2 * hidden * tokens : 0),
    bytes: {
      weights: weightElements * bytesPerElement,
      actIn: (hidden * tokens + (gated ? hidden * tokens : 0)) * bytesPerElement,
      actOut: hidden * tokens * bytesPerElement,
    },
  };
}

export function gateCounts({
  tokens, width, gateWidth = width, bytesPerElement, gateProjection = false, gateProjectionInput = 0, inputCount = 1,
}) {
  const actInElements = inputCount === 2
    ? tokens * (width + gateWidth)
    : inputCount * tokens * width;
  return {
    matrix: 0,
    vector: tokens * width,
    sfu: 2 * tokens * gateWidth,
    bytes: {
      weights: gateProjection ? gateProjectionInput * gateWidth * bytesPerElement : 0,
      actIn: (actInElements + (gateProjection ? tokens * gateProjectionInput : 0)) * bytesPerElement,
      actOut: tokens * width * bytesPerElement,
    },
  };
}

export function swigluCounts({ tokens, intermediate, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 2 * tokens * intermediate,
    sfu: 2 * tokens * intermediate,
    bytes: { weights: 0, actIn: 2 * tokens * intermediate * bytesPerElement, actOut: tokens * intermediate * bytesPerElement },
  };
}

export function situGluCounts({ tokens, intermediate, bytesPerElement, linearBeta }) {
  const elements = tokens * intermediate;
  const cappedUp = linearBeta != null;
  return {
    matrix: 0,
    vector: elements * (cappedUp ? 6 : 4),
    sfu: elements * (cappedUp ? 4 : 3),
    bytes: { weights: 0, actIn: 2 * elements * bytesPerElement, actOut: elements * bytesPerElement },
  };
}

export function attentionResidualCounts({ tokens, hidden, candidates, bytesPerElement, skipped = false }) {
  if (skipped) return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  if (!Number.isFinite(candidates) || candidates < 1) return null;
  return {
    matrix: tokens * candidates * hidden,
    vector: tokens * candidates * (5 * hidden + 3) + hidden,
    sfu: 3 * tokens * candidates,
    bytes: {
      weights: 2 * hidden * bytesPerElement,
      actIn: tokens * candidates * hidden * bytesPerElement,
      actOut: tokens * hidden * bytesPerElement,
    },
  };
}

export function attentionResidualSnapshotCounts({
  tokens, hidden, snapshots, previousSnapshots = snapshots - 1, bytesPerElement,
}) {
  if (![tokens, hidden, snapshots, previousSnapshots, bytesPerElement].every(Number.isFinite)
    || tokens < 0 || hidden < 1 || snapshots < 1 || previousSnapshots < 0
    || snapshots !== previousSnapshots + 1) return null;
  const bankElements = tokens * hidden;
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: bankElements * (previousSnapshots + 1) * bytesPerElement,
      actOut: bankElements * snapshots * bytesPerElement,
    },
  };
}

export function sinkhornCounts({ tokens, streams, iterations, bytesPerElement }) {
  const comb = tokens * streams * streams;
  const rounds = Math.max(iterations - 1, 0);
  const soft = softmax({ elements: comb, bytesPerElement });
  const divOnce = { matrix: 0, vector: 0, sfu: comb, bytes: { weights: 0, actIn: 2 * comb * bytesPerElement, actOut: comb * bytesPerElement } };
  const addOnce = { matrix: 0, vector: comb, sfu: 0, bytes: { weights: 0, actIn: 2 * comb * bytesPerElement, actOut: comb * bytesPerElement } };
  const vector = soft.vector + rounds * 2 * addOnce.vector;
  const sfu = soft.sfu + rounds * 2 * divOnce.sfu;
  const actIn = soft.bytes.actIn + rounds * 2 * (divOnce.bytes.actIn + addOnce.bytes.actIn);
  const actOut = soft.bytes.actOut + rounds * 2 * (divOnce.bytes.actOut + addOnce.bytes.actOut);
  return { matrix: 0, vector, sfu, bytes: { weights: 0, actIn, actOut } };
}

export function addCounts({ tokens, hidden, bytesPerElement }) {
  return add({ elements: tokens * hidden, bytesPerElement });
}

export function engramGateCounts({ tokens, hc = 1, hidden, bytesPerElement }) {
  const cells = tokens * hc;
  const wide = cells * hidden;
  return {
    matrix: 0,
    vector: 9 * wide,
    sfu: 5 * cells,
    bytes: {
      weights: 2 * hc * hidden * bytesPerElement,
      actIn: (2 * wide + tokens * hidden) * bytesPerElement,
      actOut: wide * bytesPerElement,
    },
  };
}

export function loopRegionGateCounts({ tokens, hidden, bytesPerElement }) {
  return {
    matrix: tokens * hidden,
    vector: tokens * (1 + 3 * hidden),
    sfu: 2 * tokens,
    bytes: {
      weights: (hidden + 1) * bytesPerElement,
      actIn: 2 * tokens * hidden * bytesPerElement,
      actOut: tokens * hidden * bytesPerElement,
    },
  };
}

export function rearrangeCounts({ copy = false, inElements, outElements, bytesPerElement } = {}) {
  if (!copy) return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: 0, actIn: inElements * bytesPerElement, actOut: outElements * bytesPerElement },
  };
}

export function embedGatherCounts({ tokens, hidden, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: 0, actIn: tokens * hidden * bytesPerElement, actOut: tokens * hidden * bytesPerElement },
  };
}

export function multimodalFusionCounts({
  batch = 1,
  sequence = 1,
  visionTokens = 1,
  hidden,
  visionHidden = hidden,
  bytesPerElement,
  phase = "prefill",
} = {}) {
  if (phase === "decode") {
    return {
      matrix: 0,
      vector: 0,
      sfu: 0,
      bytes: { weights: 0, actIn: 0, actOut: 0 },
    };
  }
  if (![batch, sequence, visionTokens, hidden, visionHidden, bytesPerElement]
    .every((value) => Number.isFinite(value) && value > 0)) return null;
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: batch * (sequence * hidden + visionTokens * visionHidden) * bytesPerElement,
      actOut: batch * sequence * hidden * bytesPerElement,
    },
  };
}
