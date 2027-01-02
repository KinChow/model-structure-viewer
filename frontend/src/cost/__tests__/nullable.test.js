import assert from "node:assert/strict";
import test from "node:test";
import {
  addActions,
  addNullable,
  divideComputeDtypes,
  divNullable,
  extractComputeDtypes,
  mergeComputeDtypes,
} from "../nullable.js";
import { actionsByFormulaGroup, costByFormulaGroup } from "../groupActions.js";
import { classifyRoofline } from "../roofline.js";
import { PUBLIC_CHIPS } from "../chips/public.js";

test("addNullable and divNullable preserve known zeroes and propagate null", () => {
  assert.equal(addNullable(0, 0), 0);
  assert.equal(addNullable(3, 5), 8);
  assert.equal(addNullable(null, 5), null);
  assert.equal(addNullable(5, undefined), null);

  assert.equal(divNullable(0, 100), 0);
  assert.equal(divNullable(10, 2), 5);
  assert.equal(divNullable(null, 100), null);
  assert.equal(divNullable(100, 0), null);
  assert.equal(divNullable(100, -1), null);
  assert.equal(divNullable(100, null), null);
});

test("computeDtype helpers extract, merge, and scale buckets while propagating null", () => {
  assert.deepEqual(extractComputeDtypes(null), {});
  assert.deepEqual(extractComputeDtypes({ computeDtype: "tf32", matrix: 40 }), { tf32: 40 });
  assert.deepEqual(extractComputeDtypes({ computeDtypes: { tf32: 20 } }), { tf32: 20 });
  assert.deepEqual(extractComputeDtypes({ matrix: 10 }), {});

  assert.deepEqual(mergeComputeDtypes({ tf32: 10 }, { tf32: 25, fp8: 5 }), { tf32: 35, fp8: 5 });
  assert.deepEqual(mergeComputeDtypes({ tf32: 10 }, { tf32: null }), { tf32: null });
  assert.deepEqual(divideComputeDtypes({ tf32: 40, fp8: null }, 4), { tf32: 10, fp8: null });
  assert.equal(divideComputeDtypes(null, 2), undefined);
});

test("addActions merges computeDtypes and propagates null bytes without coercing to 0", () => {
  const a = {
    matrix: 100,
    vector: 10,
    sfu: 2,
    computeDtype: "tf32",
    bytes: { weights: 64, actIn: 32, actOut: 32, kvRead: 0, indexRead: 0 },
  };
  const b = {
    matrix: 200,
    vector: 5,
    sfu: 1,
    bytes: { weights: null, actIn: 16, actOut: 16, kvRead: 8, indexRead: 4 },
  };
  const sum = addActions(a, b);
  assert.equal(sum.matrix, 300);
  assert.equal(sum.vector, 15);
  assert.equal(sum.sfu, 3);
  assert.deepEqual(sum.computeDtypes, { tf32: 100 });
  assert.equal(sum.bytes.weights, null);
  assert.equal(sum.bytes.actIn, 48);
  assert.equal(sum.bytes.kvRead, 8);
  assert.equal(sum.bytes.indexRead, 4);
  assert.equal(addActions(null, a), a);
  assert.equal(addActions(a, null), a);
});

test("actionsByFormulaGroup propagates unknown weights so roofline stays unknown", () => {
  const cost = {
    computeComplete: true,
    nodes: [
      {
        node: { attributes: { operator_id: "linear" } },
        compute_macs: 1000,
        actions: {
          matrix: 1000,
          vector: 0,
          sfu: 0,
          computeDtype: "tf32",
          bytes: { weights: null, actIn: 128, actOut: 128, kvRead: 0, indexRead: 0 },
        },
      },
      {
        node: { attributes: { operator_id: "linear" } },
        compute_macs: 500,
        actions: {
          matrix: 500,
          vector: 0,
          sfu: 0,
          bytes: { weights: 64, actIn: 64, actOut: 64, kvRead: 0, indexRead: 0 },
        },
      },
    ],
  };
  const groups = actionsByFormulaGroup(cost);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].group, "gemm");
  assert.equal(groups[0].actions.matrix, 1500);
  assert.equal(groups[0].actions.bytes.weights, null);
  assert.deepEqual(groups[0].actions.computeDtypes, { tf32: 1000 });

  const rl = classifyRoofline({ actions: groups[0].actions }, PUBLIC_CHIPS[0]);
  assert.equal(rl.bound, "unknown");
  assert.equal(rl.times.memory, null);
  assert.ok(rl.missing.includes("bytes_moved"));

  const macGroups = costByFormulaGroup(cost);
  assert.equal(macGroups[0].group, "gemm");
  assert.equal(macGroups[0].macs, 1500);
  assert.equal(macGroups[0].pct, 1);
});
