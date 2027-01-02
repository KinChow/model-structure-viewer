// Attention, RoPE, softmax, compressed/sparse/sliding attention action counts.
import { softmax } from "../atoms.js";

export function completeBlockPrefix(n, r) {
  if (!(n > 0)) return 0;
  const m = Math.floor(n / r);
  return (r * m * (m - 1)) / 2 + m * ((n % r) + 1);
}

/** Single-position visible key count under optional sliding window / top-k budget and block pooling. */
export function visibleKeysAtPosition(position, { window = null, blockSize = 1 } = {}) {
  const pos = Math.max(0, position);
  const r = Math.max(1, Number(blockSize) || 1);
  const w = Number.isFinite(window) && window > 0 ? window : null;
  if (w == null) return pos;
  if (r <= 1) return Math.min(pos, w);
  const blockBudget = Math.floor(w / r);
  return Math.min(Math.floor(pos / r), blockBudget) * r + (pos % r);
}

function visibleKeysPrefixSum(n, { window = null, blockSize = 1 } = {}) {
  if (!(n > 0)) return 0;
  const r = Math.max(1, Number(blockSize) || 1);
  const w = Number.isFinite(window) && window > 0 ? window : null;
  if (w == null) return (n * (n + 1)) / 2;
  if (r <= 1) {
    if (n <= w) return (n * (n + 1)) / 2;
    return (w * (w + 1)) / 2 + (n - w) * w;
  }
  const k = Math.floor(w / r);
  const complete = completeBlockPrefix(n, r);
  const capStart = Math.max(0, k * r - 1);
  const selectedBlocks = completeBlockPrefix(Math.min(n, capStart), r) + Math.max(0, n - capStart) * k;
  const tails = (n * (n + 1)) / 2 - r * complete;
  return selectedBlocks * r + tails;
}

export function scoredPairs({
  phase, queryTokens, keyTokens, causal = true, batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const b = Math.max(1, Number(batch) || 1);
  const effectiveWindow = Number.isFinite(window) && window > 0 ? window : null;
  const r = Math.max(1, Number(blockSize) || 1);
  if (!causal) {
    const visible = visibleKeysAtPosition(keyTokens, { window: effectiveWindow, blockSize: r });
    return queryTokens * visible;
  }
  if (phase === "decode") {
    const visible = visibleKeysAtPosition(keyTokens, { window: effectiveWindow, blockSize: r });
    return queryTokens * visible;
  }
  const perSeqQuery = queryTokens / b;
  const end = Number.isFinite(prefixTokens) && prefixTokens >= 0
    ? prefixTokens + perSeqQuery
    : keyTokens;
  if (end < perSeqQuery && effectiveWindow == null) {
    return b * visibleKeysPrefixSum(perSeqQuery, { window: keyTokens, blockSize: r });
  }
  const start = Math.max(0, end - perSeqQuery);
  const hi = visibleKeysPrefixSum(end, { window: effectiveWindow, blockSize: r });
  const lo = visibleKeysPrefixSum(start, { window: effectiveWindow, blockSize: r });
  return b * (hi - lo);
}

export function causalDensity({
  phase, queryTokens, keyTokens, causal = true, batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const dense = queryTokens * keyTokens;
  return dense > 0
    ? scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens }) / dense
    : 0;
}

function kvReadKeyTokens({ phase, queryTokens, keyTokens, batch = 1, window = null, blockSize = 1 }) {
  const b = Math.max(1, Number(batch) || 1);
  if (phase === "decode") {
    return b * visibleKeysAtPosition(keyTokens, { window, blockSize });
  }
  const perSeqQuery = queryTokens / b;
  const effectiveWindow = Number.isFinite(window) && window > 0 ? window : null;
  const perSeqKeys = effectiveWindow != null
    ? Math.min(keyTokens, perSeqQuery + effectiveWindow - 1)
    : keyTokens;
  return b * perSeqKeys;
}

export function attentionCounts({
  heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads = heads, phase = "prefill", causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const q = heads * queryTokens * headDim;
  const k = kvHeads * readKeys * headDim;
  const v = kvHeads * readKeys * valueDim;
  const scores = heads * scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens });
  const context = heads * queryTokens * valueDim;
  const kvWrite = kvHeads * queryTokens * (headDim + valueDim);
  return {
    matrix: scores * (headDim + valueDim),
    vector: 4 * scores,
    sfu: 2 * scores,
    bytes: {
      weights: 0,
      actIn: (q + k + v + 2 * scores) * bytesPerElement,
      actOut: (2 * scores + context + kvWrite) * bytesPerElement,
    },
  };
}

export function compressedOutputTokens({ batch = 1, sequence = 1, phase = "prefill", ratio = 1 }) {
  if (ratio <= 1) return batch * (phase === "decode" ? 1 : sequence);
  if (phase === "decode") return sequence % ratio === 0 ? batch : 0;
  return batch * Math.floor(sequence / ratio);
}

export function dsv4WindowReduceCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1, width = 1,
  overlap = false, bytesPerElement = 1,
}) {
  const outputsPerBatch = compressedOutputTokens({ batch: 1, sequence, phase, ratio });
  const outputs = batch * outputsPerBatch;
  const firstWindows = overlap
    ? (phase === "prefill"
      ? (outputsPerBatch > 0 ? batch : 0)
      : (outputsPerBatch > 0 && sequence === ratio ? batch : 0))
    : 0;
  const effectiveSlots = ratio * (outputs + (overlap ? outputs - firstWindows : 0));
  const logits = effectiveSlots * width;
  const reduced = outputs * width;
  return {
    matrix: 0,
    vector: 4 * logits + Math.max(logits - reduced, 0),
    sfu: 2 * logits,
    bytes: {
      weights: 0,
      actIn: (2 * logits) * bytesPerElement,
      actOut: reduced * bytesPerElement,
    },
  };
}

export function dsv4PositionBiasCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1,
  weightBytesPerElement = 4, positionElements = 0,
}) {
  const emits = compressedOutputTokens({ batch, sequence, phase, ratio }) > 0;
  return {
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: emits ? positionElements * weightBytesPerElement : 0, actIn: 0, actOut: 0 },
  };
}

export function dsv4CompressionRopeCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 1,
  ropeDim = 1, query = false, bytesPerElement = 1,
}) {
  const compressed = compressedOutputTokens({ batch, sequence, phase, ratio });
  const queryTokens = query ? batch * (phase === "decode" ? 1 : sequence) : 0;
  const elements = (compressed + queryTokens) * ropeDim;
  return {
    matrix: 0,
    vector: 3 * elements,
    sfu: 0,
    bytes: { weights: 0, actIn: 2 * elements * bytesPerElement, actOut: elements * bytesPerElement },
  };
}

export function ropeCounts({ tokens, ropeDims, bytesPerElement }) {
  return {
    matrix: 0,
    vector: 3 * tokens * ropeDims,
    sfu: 0,
    bytes: { weights: 0, actIn: 2 * tokens * ropeDims * bytesPerElement, actOut: tokens * ropeDims * bytesPerElement },
  };
}

export function lseMergeCounts({ tokens, heads = 1, valueDim = 1, bytesPerElement }) {
  const cells = tokens * heads;
  const width = heads * valueDim;
  const lseBytes = 4;
  return {
    matrix: 0,
    vector: 4 * cells + 3 * tokens * width,
    sfu: 3 * cells,
    bytes: {
      weights: 0,
      actIn: 2 * tokens * width * bytesPerElement + 2 * cells * lseBytes,
      actOut: tokens * width * bytesPerElement + cells * lseBytes,
    },
  };
}

export function softmaxCounts({ elements, bytesPerElement }) {
  return softmax({ elements, bytesPerElement });
}

export function matmulPartCounts({
  part, heads = 1, queryTokens = 1, keyTokens = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, kReadWidth, vReadWidth, latentShared = false, phase = "prefill", causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kReadWidth ??= headDim;
  vReadWidth ??= valueDim;
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const pairs = heads * scoredPairs({ phase, queryTokens, keyTokens, causal, batch, window, blockSize, prefixTokens });
  if (part === "scores") {
    const kvRead = readKeys * kvHeads * kReadWidth * bytesPerElement;
    return {
      matrix: pairs * headDim,
      vector: 0,
      sfu: 0,
      bytes: {
        weights: 0,
        actIn: (queryTokens * heads * headDim + readKeys * kvHeads * kReadWidth) * bytesPerElement,
        actOut: pairs * bytesPerElement,
        kvRead,
      },
    };
  }
  if (part === "context") {
    const vRead = latentShared ? 0 : readKeys * kvHeads * vReadWidth;
    return {
      matrix: pairs * valueDim,
      vector: 0,
      sfu: 0,
      bytes: {
        weights: 0,
        actIn: (pairs + vRead) * bytesPerElement,
        actOut: queryTokens * heads * valueDim * bytesPerElement,
        kvRead: vRead * bytesPerElement,
      },
    };
  }
  return attentionCounts({
    heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads, phase, causal,
    batch, window, blockSize, prefixTokens,
  });
}

export function sdpaAttentionCounts({
  heads = 1, queryTokens = 1, keyTokens = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, phase = "prefill", kReadWidth, vReadWidth, latentShared = false, causal = true,
  batch = 1, window = null, blockSize = 1, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kReadWidth ??= headDim;
  vReadWidth ??= valueDim;
  const readKeys = kvReadKeyTokens({ phase, queryTokens, keyTokens, batch, window, blockSize });
  const fused = attentionCounts({
    heads, queryTokens, keyTokens, headDim, valueDim, bytesPerElement, kvHeads, phase, causal,
    batch, window, blockSize, prefixTokens,
  });
  const q = heads * queryTokens * headDim;
  const kRead = kvHeads * readKeys * kReadWidth;
  const vRead = latentShared ? 0 : kvHeads * readKeys * vReadWidth;
  const context = heads * queryTokens * valueDim;
  const kvWrite = latentShared ? 0 : kvHeads * queryTokens * (headDim + valueDim);
  fused.bytes = {
    weights: 0,
    actIn: (q + kRead + vRead) * bytesPerElement,
    actOut: (context + kvWrite) * bytesPerElement,
    kvRead: (kRead + vRead) * bytesPerElement,
  };
  return fused;
}

export function sparseLeafAttentionCounts({
  heads = 1, tokens = 1, selected = 1, headDim = 1, valueDim = 1, bytesPerElement = 1,
  kvHeads, kWidth, vWidth, latentRead = false, kvWrite = 0, dsv4Window = 0, phase = "prefill",
  scorePairs, indexElements = tokens * selected, indexBytes = bytesPerElement, kvReadBatch,
  batch = 1, keyTokens, budget, blockSize = 1, pool, prefixTokens = null,
}) {
  kvHeads ??= heads;
  kWidth ??= headDim;
  vWidth ??= valueDim;
  const effectiveBatch = kvReadBatch ?? batch;
  const effectiveBlockSize = pool ?? blockSize ?? 1;
  const scores = heads * (scorePairs ?? scoredPairs({
    phase,
    queryTokens: tokens,
    keyTokens: keyTokens ?? selected,
    batch,
    window: budget ?? selected,
    blockSize: effectiveBlockSize,
    prefixTokens,
  }));
  const context = tokens * heads * valueDim;
  const kvSpan = latentRead ? Math.max(kWidth, vWidth) : kWidth + vWidth;
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (tokens * heads * headDim
        + effectiveBatch * kvHeads * selected * kvSpan
        + dsv4Window
        + 2 * scores) * bytesPerElement + indexElements * indexBytes,
      actOut: (2 * scores + context + kvWrite + dsv4Window) * bytesPerElement,
      kvRead: (effectiveBatch * kvHeads * selected * kvSpan + dsv4Window) * bytesPerElement,
    },
  };
}

export function minimaxSparseAttentionCounts({
  heads = 1, tokens = 1, selected = 1, headDim = 1, valueDim = 1, bytesPerElement = 1, kvHeads, phase = "prefill",
  batch = 1, keyTokens, budget, prefixTokens = null,
}) {
  kvHeads ??= heads;
  const scores = heads * scoredPairs({
    phase,
    queryTokens: tokens,
    keyTokens: keyTokens ?? selected,
    batch,
    window: budget ?? selected,
    prefixTokens,
  });
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * tokens * headDim
        + batch * kvHeads * selected * (headDim + valueDim)
        + 2 * scores) * bytesPerElement,
      actOut: (2 * scores
        + heads * tokens * valueDim
        + kvHeads * tokens * (headDim + valueDim)) * bytesPerElement,
      kvRead: batch * kvHeads * selected * (headDim + valueDim) * bytesPerElement,
    },
  };
}

export function dsv4VisibleKeys({ sequence, phase = "prefill", ratio = 0, slidingWindow, indexerBudget }) {
  const available = phase === "decode" ? 1 : sequence;
  if (ratio === 0) return Math.min(available, slidingWindow || available);
  if (ratio === 4) {
    return Math.min(Math.ceil(available / ratio) + (slidingWindow || 0), indexerBudget || available);
  }
  return Math.ceil(available / Math.max(ratio, 1));
}

export function dsv4SwaAttentionCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 0, slidingWindow,
  heads = 1, headDim = 1, valueDim = 1, kvHeads = 1, bytesPerElement = 1, prefixTokens = null,
}) {
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  const effectiveSeq = prefixTokens != null ? prefixTokens + (phase === "decode" ? 1 : sequence) : sequence;
  const keyTokens = dsv4VisibleKeys({ sequence: effectiveSeq, ratio, slidingWindow });
  const scores = heads * scoredPairs({
    phase,
    queryTokens,
    keyTokens: effectiveSeq,
    batch,
    window: slidingWindow || null,
    prefixTokens,
  });
  return {
    matrix: scores * (headDim + valueDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * queryTokens * headDim + batch * kvHeads * keyTokens * headDim + 2 * scores) * bytesPerElement,
      actOut: (2 * scores + heads * queryTokens * valueDim + kvHeads * queryTokens * headDim) * bytesPerElement,
      kvRead: batch * kvHeads * keyTokens * headDim * bytesPerElement,
    },
  };
}

export function dsv4CompressedAttentionCounts({
  batch = 1, sequence = 1, phase = "prefill", ratio = 0, slidingWindow, indexerBudget,
  heads = 1, headDim = 1, valueDim = 1, kvHeads = 1, bytesPerElement = 1, windowTokens,
}) {
  const queryTokens = batch * (phase === "decode" ? 1 : sequence);
  const visible = dsv4VisibleKeys({ sequence, phase, ratio, slidingWindow, indexerBudget });
  const keyTokens = dsv4VisibleKeys({ sequence, ratio, slidingWindow });
  const scores = heads * queryTokens * keyTokens;
  const window = windowTokens ?? Math.min(sequence, slidingWindow || 128);
  const kvRead = batch * (2 * kvHeads * keyTokens * headDim + kvHeads * window * headDim) * bytesPerElement;
  return {
    matrix: queryTokens * heads * visible * (headDim + headDim),
    vector: 0,
    sfu: 0,
    bytes: {
      weights: 0,
      actIn: (heads * queryTokens * headDim + 2 * scores) * bytesPerElement + kvRead,
      actOut: (2 * scores + heads * queryTokens * valueDim + kvHeads * queryTokens * headDim) * bytesPerElement,
      kvRead,
    },
  };
}
