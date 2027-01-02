import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { mountHook } from "../../__tests__/mountHook.js";
import { useWorkspaceDeployment } from "../useWorkspaceDeployment.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { PUBLIC_CHIPS } from "../../cost/chips/public.js";
import { COMPARISON_MODE } from "../../diagram/compare.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function loadQwen08B() {
  const dir = path.join(REPO_ROOT, "models/Qwen/Qwen3.5-0.8B");
  const config = JSON.parse(fs.readFileSync(path.join(dir, "config.json"), "utf8"));
  const truth = JSON.parse(fs.readFileSync(path.join(dir, "header-truth.json"), "utf8"));
  return buildStructureFromArtifacts(createModelArtifacts({ config, modelId: "Qwen/Qwen3.5-0.8B", checkpointTruth: truth }));
}

test("useWorkspaceDeployment manages deployment defaults, mode/phase switches, comparison state, and node lens", () => {
  const structure = loadQwen08B();
  const hook = mountHook((props) => useWorkspaceDeployment(props), {
    structure,
    forwardSupported: true,
    chips: PUBLIC_CHIPS,
    frameworkProfile: "neutral",
    costOpen: true,
  });

  const initial = hook.result();
  assert.equal(initial.activeMode, "centralized");
  assert.equal(initial.lensPhase, "prefill");
  assert.equal(initial.comparisonMode, COMPARISON_MODE.OFF);
  assert.ok(initial.analysis.cost);
  assert.ok(initial.nodeLensResult?.ok);
  assert.ok(initial.nodeLens);

  // Switch to PD decode mode and chip comparison
  hook.result().setActiveMode("pd");
  hook.result().setActivePhase("decode");
  hook.result().setComparisonMode(COMPARISON_MODE.CHIP);
  assert.equal(hook.result().activeMode, "pd");
  assert.equal(hook.result().lensPhase, "decode");
  assert.equal(hook.result().comparisonMode, COMPARISON_MODE.CHIP);

  // When forwardSupported is false, cost analysis is suppressed cleanly
  hook.render({
    structure,
    forwardSupported: false,
    chips: PUBLIC_CHIPS,
    frameworkProfile: "neutral",
    costOpen: true,
  });
  assert.equal(hook.result().analysis.cost, null);
  hook.unmount();
});
