import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { FROM_NODE, staticWidth } from "../fromNode.js";
import { FORMULAS } from "../index.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../../..");

test("FROM_NODE exports align 1:1 with FORMULAS and staticWidth extracts trailing static dims", () => {
  const formulaIds = Object.keys(FORMULAS).sort();
  const fromNodeIds = Object.keys(FROM_NODE).sort();
  assert.deepEqual(fromNodeIds, formulaIds);
  for (const id of formulaIds) {
    assert.equal(typeof FORMULAS[id].fromNode, "function");
    assert.equal(typeof FROM_NODE[id], "function");
  }
  assert.equal(staticWidth(["B", "L", 4096]), 4096);
  assert.equal(staticWidth(["B", "L", "H"]), null);
  assert.equal(staticWidth(null), null);
});

test("importing formulas/index.js standalone eagerly wires 100% of counts and fromNode without importing extractor.js", () => {
  const indexUrl = path.join(repoRoot, "frontend/src/structure/operators/formulas/index.js");
  const script = `
    import { FORMULAS } from ${JSON.stringify(indexUrl)};
    const keys = Object.keys(FORMULAS);
    const missingCounts = keys.filter((k) => typeof FORMULAS[k].counts !== "function");
    const missingFromNode = keys.filter((k) => typeof FORMULAS[k].fromNode !== "function");
    console.log(JSON.stringify({ total: keys.length, missingCounts, missingFromNode }));
  `;
  const run = spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr);
  const parsed = JSON.parse(run.stdout.trim());
  assert.ok(parsed.total >= 62);
  assert.deepEqual(parsed.missingCounts, []);
  assert.deepEqual(parsed.missingFromNode, []);
});
