import assert from "node:assert/strict";
import test from "node:test";
import { validateActionCounts, validateFormulaRegistry } from "../contract.js";
import { FORMULAS } from "../index.js";

test("Stage 6: validateFormulaRegistry confirms 1-to-1 metadata, groups, counts, and fromNode wiring", () => {
  const result = validateFormulaRegistry();
  assert.equal(result.ok, true, `Registry errors: ${result.errors.join("; ")}`);
  assert.equal(result.totalFormulas, Object.keys(FORMULAS).length);
  assert.ok(result.totalFormulas >= 62);
});

test("Stage 6: validateActionCounts enforces non-negative finite/null unit contract", () => {
  assert.equal(validateActionCounts(null).ok, true);
  assert.equal(validateActionCounts({
    matrix: 1024,
    vector: 0,
    sfu: null,
    bytes: { weights: 2048, actIn: 512, actOut: 512, kvRead: 0, indexRead: null },
  }).ok, true);

  assert.equal(validateActionCounts("bad").ok, false);
  assert.equal(validateActionCounts({ matrix: -1, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } }).ok, false);
  assert.equal(validateActionCounts({ matrix: Number.NaN, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0 }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: -2, actIn: 0, actOut: 0 } }).ok, false);
  assert.equal(validateActionCounts({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: Infinity } }).ok, false);
});
