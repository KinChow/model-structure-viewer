import assert from "node:assert/strict";
import test from "node:test";
import {
  fusedFromDecomposition,
  indexerBlockCounts,
  indexerCompulsory,
  indexerDecomposition,
  indexerResident,
  sparseIndexerCounts,
} from "../sparseIndexer.js";

test("sparseIndexer covers none, key (weighted & unweighted), and score pooling variants", () => {
  const base = { phase: "prefill", batch: 1, queryTokens: 64, keyTokens: 64, heads: 8, dim: 32, budget: 16, b: 2 };

  const none = sparseIndexerCounts({ ...base, poolStage: "none", perHeadWeights: true });
  assert.ok(none.matrix > 0);
  assert.equal(none.bytes.indexRead, 64 * 32 * 2);

  const keyWeighted = sparseIndexerCounts({
    ...base, poolStage: "key", pool: 4, weightedPooling: true, completeBlocksOnly: true, perHeadWeights: true,
  });
  assert.ok(keyWeighted.matrix > 0);
  assert.equal(indexerBlockCounts({ ...base, poolStage: "key", pool: 4, completeBlocksOnly: true }).scored, 16);

  const scorePooled = sparseIndexerCounts({ ...base, poolStage: "score", pool: 4, perHeadWeights: false, denseScores: true });
  assert.ok(scorePooled.matrix > 0);
  assert.ok(indexerCompulsory({ ...base, poolStage: "score", pool: 4 }) > 0);

  // Below activationMinSequence returns zero counts and empty decomposition
  const inactive = sparseIndexerCounts({ ...base, activationMinSequence: 128 });
  assert.equal(inactive.matrix, 0);
  assert.equal(inactive.bytes.indexRead, 0);
  assert.deepEqual(indexerDecomposition({ ...base, activationMinSequence: 128 }), []);
  assert.deepEqual(indexerResident({ ...base, activationMinSequence: 128 }), []);

  // Direct fusedFromDecomposition with no residentIntermediates
  const raw = fusedFromDecomposition({ decompose: () => [] }, { b: 2 });
  assert.equal(raw.matrix, 0);
});
