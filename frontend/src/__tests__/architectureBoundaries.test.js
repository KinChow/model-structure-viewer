import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { scanArchitectureBoundaries } from "../../../scripts/check-architecture-boundaries.mjs";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");

function withTempSrc(files, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "msv-arch-test-"));
  try {
    for (const [rel, content] of Object.entries(files)) {
      const full = path.join(dir, rel);
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, content, "utf8");
    }
    return fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test("architecture boundary scanner passes on production frontend/src with zero cycles and zero reverse operator deps", () => {
  const result = scanArchitectureBoundaries(path.join(repoRoot, "frontend/src"));
  assert.equal(result.ok, true, JSON.stringify({
    fileCycles: result.fileCycles,
    dirCycles: result.dirCycles,
    forbidden: result.forbidden,
    offlineExternals: result.offlineExternals,
  }));
});

test("architecture boundary scanner fails on forbidden cross-layer, operator->layer reverse dep, dynamic cycle, Worker cycle, and offline npm dep", () => {
  // 1) Forbidden cross-layer (shared -> cost) & operators -> layers reverse import
  withTempSrc({
    "shared/util.js": `import { x } from "../cost/a.js"; export const u = x;\n`,
    "cost/a.js": `export const x = 1;\n`,
    "structure/layers/l.js": `export const L = 1;\n`,
    "structure/operators/o.js": `import { L } from "../layers/l.js"; export const O = L;\n`,
  }, (dir) => {
    const res = scanArchitectureBoundaries(dir, { offlineRoots: [] });
    assert.equal(res.ok, false);
    assert.ok(res.forbidden.some((msg) => msg.includes("shared/util.js -> cost/a.js")));
    assert.ok(res.forbidden.some((msg) => msg.includes("structure/operators/o.js -> structure/layers/l.js")));
  });

  // 2) Dynamic import() cycle
  withTempSrc({
    "diagram/a.js": `export const load = () => import("./b.js");\n`,
    "diagram/b.js": `import { load } from "./a.js"; export const run = load;\n`,
  }, (dir) => {
    const res = scanArchitectureBoundaries(dir, { offlineRoots: [] });
    assert.equal(res.ok, false);
    assert.ok(res.fileCycles.length > 0);
  });

  // 3) Worker URL cycle
  withTempSrc({
    "diagram/host.js": `export const w = () => new Worker(new URL("./worker.js", import.meta.url));\n`,
    "diagram/worker.js": `import { w } from "./host.js"; export const x = w;\n`,
  }, (dir) => {
    const res = scanArchitectureBoundaries(dir, { offlineRoots: [] });
    assert.equal(res.ok, false);
    assert.ok(res.fileCycles.length > 0);
  });

  // 4) Offline build external npm dependency
  withTempSrc({
    "structure/buildStructure.js": `import pkg from "some-npm-pkg"; export const b = pkg;\n`,
  }, (dir) => {
    const res = scanArchitectureBoundaries(dir, { offlineRoots: ["structure/buildStructure.js"] });
    assert.equal(res.ok, false);
    assert.ok(res.offlineExternals.some((e) => e.includes("some-npm-pkg")));
  });
});
