import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { mountHook } from "../../__tests__/mountHook.js";
import { usePrimaryLens } from "../usePrimaryLens.js";
import { PUBLIC_CHIPS } from "../../cost/chips/public.js";
import { DEFAULT_EFFICIENCY } from "../../cost/efficiency.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { normalizeConfig } from "../../structure/config/normalize.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

test("usePrimaryLens reuses prepared node rows when switching chips under identical parallel plan", () => {
  const config = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));
  const structure = buildStructureFromArtifacts(createModelArtifacts({ config }));
  const normalized = normalizeConfig(config);
  const baseProps = {
    structure,
    checkpointOnly: false,
    load: { batch: 1, sequence: 128, chunked: false, chunkSize: 128 },
    plan: { tp: 1, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
    efficiency: DEFAULT_EFFICIENCY,
    frameworkProfile: "neutral",
    assumptions: { interNode: false, interNodeBandwidth: 0, commLatencyUs: 0 },
    config: normalized,
    nodeCosts: undefined,
    lensPhase: "prefill",
    activeChip: PUBLIC_CHIPS[0],
  };

  const mounted = mountHook((props) => usePrimaryLens(props), baseProps);
  const firstResult = mounted.result().nodeLensResult;
  assert.equal(firstResult.ok, true);
  assert.ok(firstResult.prepared);

  // Switch chip while keeping plan & load identical -> prepared object reference MUST be reused!
  mounted.render({ ...baseProps, activeChip: PUBLIC_CHIPS[1] });
  const secondResult = mounted.result().nodeLensResult;
  assert.equal(secondResult.ok, true);
  assert.equal(secondResult.prepared, firstResult.prepared, "chip switch must reuse preparedRows");

  // Checkpoint-only returns null lens cleanly
  mounted.render({ ...baseProps, checkpointOnly: true });
  assert.equal(mounted.result().nodeLensResult, null);
  mounted.unmount();
});
