// Sparse attention indexer decomposition, fused-from-decomposition reduction,
// and compulsory byte lower bounds (DSA / DSA-kpool / CSA / MSA).
import { evaluateDecomposition } from "./atoms.js";
import { completeBlockPrefix, scoredPairs } from "./counts.js";

/** Block & candidate counts for sparse indexers across poolStage variants. */
export function indexerBlockCounts(p) {
  const pool = Math.max(p.pool ?? 1, 1);
  const stage = p.poolStage ?? "none";
  const completeOnly = Boolean(p.completeBlocksOnly);
  const blockCount = completeOnly
    ? Math.floor((p.keyTokens || 0) / pool)
    : Math.ceil((p.keyTokens || 0) / pool);
  const scored = stage === "key" ? blockCount : (p.keyTokens || 0);
  const candidates = stage === "none" ? (p.keyTokens || 0) : blockCount;
  const k = stage === "none"
    ? p.budget
    : (completeOnly ? Math.floor(p.budget / pool) : Math.ceil(p.budget / pool));
  return { pool, stage, scored, candidates, k };
}

function indexPairs(p, scored, batch) {
  if (p.denseScores) return p.queryTokens * scored;
  if (!p.completeBlocksOnly || p.phase === "decode") {
    return scoredPairs({ phase: p.phase, queryTokens: p.queryTokens, keyTokens: scored, batch });
  }
  const start = Math.max(0, p.keyTokens - p.queryTokens / batch);
  return batch * (completeBlockPrefix(p.keyTokens, p.pool) - completeBlockPrefix(start, p.pool));
}

/** Atomic operation decomposition for DSA, DSA-kpool, CSA, and MSA indexers. */
export function indexerDecomposition(p) {
  const { pool, stage, scored, candidates, k } = indexerBlockCounts(p);
  const batch = Math.max(1, p.batch ?? 1);
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return [];
  }
  const density = scored && p.queryTokens ? indexPairs(p, scored, batch) / (p.queryTokens * scored) : 0;
  const pairs = p.heads * indexPairs(p, scored, batch);
  const scoreBytes = p.scoreBytes ?? 4;
  const msa = stage === "score";
  const pooledElements = batch * scored * pool * p.dim;
  const poolSteps = stage !== "key" ? []
    : p.weightedPooling
      ? [
          { atom: "add", args: { elements: pooledElements, bytesPerElement: p.b } },
          { atom: "softmax", args: { elements: pooledElements, bytesPerElement: scoreBytes } },
          { atom: "mul", args: { elements: pooledElements, bytesPerElement: scoreBytes } },
          { atom: "reduce_sum", args: { elements: pooledElements, groups: batch * scored * p.dim, bytesPerElement: scoreBytes } },
        ]
      : [{ atom: "reduce_sum", args: { elements: batch * p.keyTokens * p.dim, groups: batch * scored * p.dim, bytesPerElement: p.b } }];
  return [
    ...poolSteps,
    { atom: "matmul", args: {
      batch: p.heads, m: p.queryTokens, k: p.dim, n: scored, density, bytesPerElement: p.b,
      lhsElements: p.heads * p.queryTokens * p.dim,
      rhsElements: batch * scored * p.dim,
      outElements: pairs,
    } },
    { atom: "scale", args: { elements: pairs, bytesPerElement: scoreBytes } },
    ...(!msa ? [{ atom: "relu", args: { elements: pairs, bytesPerElement: scoreBytes } }] : []),
    ...(p.perHeadWeights ? [{ atom: "mul", args: { elements: pairs, bytesPerElement: scoreBytes } }] : []),
    ...(!msa ? [{ atom: "reduce_sum", args: { elements: pairs, groups: p.queryTokens * scored, bytesPerElement: scoreBytes } }] : []),
    ...(msa ? [{ atom: "reduce_max", args: { elements: p.heads * p.queryTokens * scored, groups: p.heads * p.queryTokens * candidates, bytesPerElement: scoreBytes } }] : []),
    { atom: "topk", args: {
      rows: msa ? p.heads * p.queryTokens : p.queryTokens,
      candidates, k, bytesPerElement: scoreBytes,
    } },
    { atom: "scatter", args: { rows: p.keyWriteTokens ?? p.queryTokens, width: p.dim, bytesPerElement: p.b, readIn: false } },
  ];
}

/** Resident SRAM intermediates kept on-chip in fused sparse indexer kernels. */
export function indexerResident(p) {
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return [];
  }
  const { pool, stage, scored } = indexerBlockCounts(p);
  const batch = Math.max(1, p.batch ?? 1);
  const pairs = p.heads * indexPairs(p, scored, batch);
  const scoreBytes = p.scoreBytes ?? 4;
  const pooledElements = batch * scored * pool * p.dim;
  return [
    { name: "逐头打分 scores（fp32，不落 HBM）", elements: pairs, bytesPerElement: scoreBytes },
    ...((stage === "score") ? [] : [{ name: "ReLU 后的打分", elements: pairs, bytesPerElement: scoreBytes }]),
    ...(stage === "key" && p.weightedPooling ? [
      { name: "池化门控 softmax 权重", elements: pooledElements, bytesPerElement: scoreBytes },
      { name: "加权后的块内 key", elements: pooledElements, bytesPerElement: scoreBytes },
    ] : []),
    ...(stage === "key" ? [{ name: "池化后的 index key", elements: batch * scored * p.dim }] : []),
  ];
}

/**
 * Derive fused counts directly from atomic decomposition minus on-chip resident
 * intermediates (read + write saved once each, no clamping so over-claiming fails checks).
 */
export function fusedFromDecomposition(entry, p) {
  const dec = evaluateDecomposition(entry.decompose(p));
  let savedIn = 0;
  let savedOut = 0;
  for (const item of entry.residentIntermediates?.(p) || []) {
    const w = item.elements * (item.bytesPerElement ?? p.b);
    savedIn += w;
    savedOut += w;
  }
  return {
    matrix: dec.matrix,
    vector: dec.vector,
    sfu: dec.sfu,
    bytes: {
      weights: dec.bytes.weights,
      actIn: dec.bytes.actIn - savedIn,
      actOut: dec.bytes.actOut - savedOut,
    },
  };
}

/** Parameterized sparse indexer action counts (DSA / DSA-kpool / CSA / MSA). */
export function sparseIndexerCounts(params) {
  const p = { scoreBytes: 4, ...params };
  if (p.activationMinSequence > 0 && (p.keyTokens || 0) < p.activationMinSequence) {
    return {
      matrix: 0,
      vector: 0,
      sfu: 0,
      bytes: { weights: 0, actIn: 0, actOut: 0, indexRead: 0 },
    };
  }
  const counts = fusedFromDecomposition(
    { decompose: indexerDecomposition, residentIntermediates: indexerResident },
    p,
  );
  const { scored } = indexerBlockCounts(p);
  return {
    ...counts,
    bytes: {
      ...counts.bytes,
      indexRead: (p.batch ?? 1) * scored * (p.dim || 0) * (p.b || 0),
    },
  };
}

/** Compulsory HBM byte lower bound for sparse indexers. */
export function indexerCompulsory(p) {
  const pool = Math.max(p.pool ?? 1, 1);
  const stage = p.poolStage ?? "none";
  const scored = stage === "key" ? Math.ceil(p.keyTokens / pool) : p.keyTokens;
  const candidates = stage === "none" ? p.keyTokens : Math.ceil(p.keyTokens / pool);
  const selected = p.queryTokens * (stage === "score" ? p.heads : 1) *
    Math.min(Math.ceil(p.budget / (stage === "none" ? 1 : pool)), candidates);
  const scoreBytes = p.scoreBytes ?? 4;
  return p.queryTokens * p.heads * p.dim * p.b
    + scored * p.dim * p.b
    + p.queryTokens * p.dim * p.b
    + selected * (scoreBytes + 4);
}
