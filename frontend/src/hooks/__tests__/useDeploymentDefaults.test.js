import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { useDeploymentDefaults } from "../useDeploymentDefaults.js";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { PUBLIC_CHIPS } from "../../cost/chips/public.js";

const CONFIG_A = {
  model_type: "qwen3",
  architectures: ["Qwen3ForCausalLM"],
  num_hidden_layers: 2,
  hidden_size: 1024,
  num_attention_heads: 16,
  num_key_value_heads: 8,
  intermediate_size: 2048,
  vocab_size: 32000,
};

const CONFIG_B = {
  ...CONFIG_A,
  hidden_size: 2048,
};

const STRUCTURE_A = buildStructureFromConfig(CONFIG_A, { modelId: "org/a", revision: "main" });
const STRUCTURE_B = buildStructureFromConfig(CONFIG_B, { modelId: "org/b", revision: "main" });
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm") || PUBLIC_CHIPS[0];
const H100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-h100-80gb-sxm") || PUBLIC_CHIPS[1];

test("useDeploymentDefaults tracks auto recommendation, manual overrides, no-op commits, reset, and model switch", () => {
  const hook = mountHook((props) => useDeploymentDefaults(props), {
    structure: STRUCTURE_A,
    chip: A100,
    frameworkProfile: "neutral",
  });

  assert.equal(hook.result().manual, false);
  assert.ok(hook.result().recommendation);
  const autoPlans = hook.result().plans;

  // No-op commit (same values) does not switch to manual mode
  hook.result().setPlans(autoPlans);
  assert.equal(hook.result().manual, false);

  // Explicit change enables manual mode and survives chip switching
  const customPlans = {
    prefill: { tp: 4, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
    decode: { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
  };
  hook.result().setPlans(customPlans);
  assert.equal(hook.result().manual, true);
  assert.deepEqual(hook.result().plans, customPlans);

  hook.result().setNodes({ centralized: 2, prefill: 2, decode: 1 });
  assert.equal(hook.result().nodes.centralized, 2);

  hook.result().setGpusPerNode(4);
  assert.equal(hook.result().gpusPerNode, 4);

  hook.render({ structure: STRUCTURE_A, chip: H100, frameworkProfile: "neutral" });
  assert.equal(hook.result().manual, true);
  assert.equal(hook.result().gpusPerNode, 4);

  // Reset restores automatic recommendation
  hook.result().reset();
  assert.equal(hook.result().manual, false);

  // Manual override clears when switching to a different model
  hook.result().setGpusPerNode(2);
  assert.equal(hook.result().manual, true);
  hook.render({ structure: STRUCTURE_B, chip: H100, frameworkProfile: "neutral" });
  assert.equal(hook.result().manual, false);

  hook.unmount();
});
