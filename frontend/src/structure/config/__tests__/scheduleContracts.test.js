import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { normalizeConfig } from "../normalize.js";
import { attentionScheduleOf, indexerScheduleOf, validateLayerSchedules } from "../schedule.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { analyzeModel } from "../../../cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../../../cost/chips/public.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

test("P1-2: Ling-3.3-flash boolean layer_group_size produces identical schedule and cost as 0/1 flags", () => {
  const numericCfg = readConfig("inclusionAI/Ling-3.3-flash");
  const boolCfg = structuredClone(numericCfg);
  boolCfg.text_config.layer_group_size = boolCfg.text_config.layer_group_size.map(Boolean);

  const normNum = normalizeConfig(numericCfg);
  const normBool = normalizeConfig(boolCfg);
  assert.deepEqual(attentionScheduleOf(normBool), attentionScheduleOf(normNum));
  assert.deepEqual(indexerScheduleOf(normBool), indexerScheduleOf(normNum));

  const aNum = analyzeModel({ structure: buildStructureFromConfig(numericCfg), machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } } });
  const aBool = analyzeModel({ structure: buildStructureFromConfig(boolCfg), machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } } });
  assert.equal(aBool.cost.memory.weightBytes, aNum.cost.memory.weightBytes);
  assert.equal(aBool.cost.memory.kvBytes, aNum.cost.memory.kvBytes);
  assert.equal(aBool.cost.memory.stateBytes, aNum.cost.memory.stateBytes);
  assert.equal(aBool.peakCardVram, aNum.peakCardVram);
});

test("P1-2: Kimi-K3.1-Pro 0-based hybrid layer lists match 1-based schedule, indexer count, and cost", () => {
  const oneBased = readConfig("moonshotai/Kimi-K3.1-Pro");
  const zeroBased = structuredClone(oneBased);
  const tc = zeroBased.text_config;
  tc.linear_attn_config.kda_layers = tc.linear_attn_config.kda_layers.map((x) => x - 1);
  tc.linear_attn_config.full_attn_layers = tc.linear_attn_config.full_attn_layers.map((x) => x - 1);
  tc.dsa_config.dsa_layers = tc.dsa_config.dsa_layers.map((x) => x - 1);

  const norm1 = normalizeConfig(oneBased);
  const norm0 = normalizeConfig(zeroBased);
  assert.deepEqual(attentionScheduleOf(norm0), attentionScheduleOf(norm1));
  assert.deepEqual(indexerScheduleOf(norm0), indexerScheduleOf(norm1));

  const a1 = analyzeModel({ structure: buildStructureFromConfig(oneBased), machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } } });
  const a0 = analyzeModel({ structure: buildStructureFromConfig(zeroBased), machine: A100, gpusPerNode: 8, plans: { prefill: { tp: 8 } } });
  assert.equal(a0.cost.memory.weightBytes, a1.cost.memory.weightBytes);
  assert.equal(a0.cost.memory.kvBytes, a1.cost.memory.kvBytes);
  assert.equal(a0.cost.memory.stateBytes, a1.cost.memory.stateBytes);
});

test("P1-2: conflicting 0-and-N indices or ambiguous uncovered index base fail schedule validation", () => {
  const mixed = validateLayerSchedules({
    layers: 4,
    raw: { linear_attn_config: { kda_layers: [0, 4], full_attn_layers: [] } },
  });
  assert.equal(mixed.valid, false);

  const ambiguous = validateLayerSchedules({
    layers: 4,
    raw: { linear_attn_config: { kda_layers: [1, 2], full_attn_layers: [] } },
  });
  assert.equal(ambiguous.valid, false);
});
