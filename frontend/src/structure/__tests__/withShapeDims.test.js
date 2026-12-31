import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { moduleSpec, withShapeDims } from "../layers/base.js";
import { buildStructureFromConfig } from "../buildStructure.js";
import { normalizeConfig } from "../config/normalize.js";
import { buildNodeLens, classifyNodeLensForChip, prepareNodeLensRows } from "../../cost/nodeLens.js";
import { PUBLIC_CHIPS } from "../../cost/chips/public.js";
import { DEFAULT_EFFICIENCY } from "../../cost/efficiency.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

test("withShapeDims validates integer array shapes and rejects scalar dimensions", () => {
  const base = moduleSpec("m", "M", "module");
  const ok = withShapeDims(base, [-1, -1, 128], [-1, -1, 64]);
  assert.deepEqual(ok.input_shape, [-1, -1, 128]);
  assert.deepEqual(ok.output_shape, [-1, -1, 64]);

  const nullable = withShapeDims(base, null, undefined);
  assert.equal(nullable.input_shape, null);
  assert.equal(nullable.output_shape, null);

  assert.throws(() => withShapeDims(base, [-1, -1, 128], 64), TypeError);
  assert.throws(() => withShapeDims(base, 128, [-1, -1, 64]), TypeError);
  assert.throws(() => withShapeDims(base, [-1, 1.5], null), TypeError);
});

test("DeepSeek-V4 indexer and scorer emit valid integer array output_shape instead of bare scalars", () => {
  for (const modelId of [
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-ai/DeepSeek-V4-Pro-0813",
  ]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models", modelId, "config.json"), "utf8"));
    const structure = buildStructureFromConfig(config, { modelId });
    const scalarNodes = structure.graph.nodes.filter(
      (n) => (n.input_shape != null && !Array.isArray(n.input_shape))
        || (n.output_shape != null && !Array.isArray(n.output_shape)),
    );
    assert.deepEqual(scalarNodes, [], `${modelId} must have zero scalar shapes`);

    const scorers = structure.graph.nodes.filter((n) => n.attributes?.semantic_role === "indexer_scorer");
    const expectedBudget = normalizeConfig(config).dsaIndexTopk;
    assert.ok(scorers.length > 0, `${modelId} should contain indexer_scorer nodes`);
    for (const node of scorers) {
      assert.equal(Array.isArray(node.output_shape), true);
      assert.equal(node.output_shape.length, 3);
      assert.equal(node.output_shape[2], expectedBudget);
    }
  }
});

test("prepareNodeLensRows + classifyNodeLensForChip matches full buildNodeLens when switching chips/assumptions on same plan", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));
  const structure = buildStructureFromConfig(config, { modelId: "Qwen/Qwen3.5-0.8B" });
  const a100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");
  const h100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-h100-80gb-sxm");
  assert.ok(a100 && h100);

  const plan = { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" };
  const projectionOpts = {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    chunked: true,
    chunkSize: 512,
    plan,
    frameworkProfile: "neutral",
  };
  let prepareCalls = 0;
  const prepared = (() => {
    prepareCalls += 1;
    return prepareNodeLensRows(structure, projectionOpts);
  })();
  assert.equal(prepared.ok, true);
  assert.equal(prepareCalls, 1);

  for (const [chip, linkOpts] of [
    [a100, { efficiency: DEFAULT_EFFICIENCY, interNode: false, commLatencySeconds: 10e-6 }],
    [h100, { efficiency: DEFAULT_EFFICIENCY, interNode: true, interNodeBandwidth: 50e9, commLatencySeconds: 25e-6 }],
  ]) {
    const reused = classifyNodeLensForChip(prepared, chip, linkOpts);
    const full = buildNodeLens(structure, chip, { ...projectionOpts, ...linkOpts });
    assert.deepEqual(reused.nodes, full.nodes);
  }
  assert.equal(prepareCalls, 1);
});
