import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { normalizeConfig } from "../normalize.js";
import { expandScheduleToLayers, validateLayerSchedules } from "../schedule.js";
import { validateLoopConfigGeometry, validateNormalizedConfig } from "../validateConfig.js";
import { summarizeLayerConservation } from "../../ir/createStructureIr.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { analyzeModel } from "../../../cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../../../cost/chips/public.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

test("Stage 1: all 20 critical config mutations on Qwen3.5-122B-A10B block forward fit", () => {
  const mutations = [
    ["delete hidden_size", (c) => { delete c.text_config.hidden_size; }],
    ["delete num_hidden_layers", (c) => { delete c.text_config.num_hidden_layers; }],
    ["delete num_experts", (c) => { delete c.text_config.num_experts; }],
    ["delete num_experts_per_tok", (c) => { delete c.text_config.num_experts_per_tok; }],
    ["delete both MoE fields", (c) => { delete c.text_config.num_experts; delete c.text_config.num_experts_per_tok; }],
    ["delete linear_num_value_heads", (c) => { delete c.text_config.linear_num_value_heads; }],
    ["delete linear_key_head_dim", (c) => { delete c.text_config.linear_key_head_dim; }],
    ["delete num_key_value_heads", (c) => { delete c.text_config.num_key_value_heads; }],
    ["delete vision.depth", (c) => { delete c.vision_config.depth; }],
    ["delete vision.hidden_size", (c) => { delete c.vision_config.hidden_size; }],
    ["delete vision.num_heads", (c) => { delete c.vision_config.num_heads; }],
    ["delete vision.intermediate_size", (c) => { delete c.vision_config.intermediate_size; }],
    ["head_dim=0 without MLA", (c) => { c.text_config.head_dim = 0; }],
    ["head_dim='bad'", (c) => { c.text_config.head_dim = "bad"; }],
    ["num_key_value_heads=33 (>32)", (c) => { c.text_config.num_key_value_heads = 33; }],
    ["num_key_value_heads=3 (32%3!=0)", (c) => { c.text_config.num_key_value_heads = 3; }],
    ["linear_num_value_heads=0", (c) => { c.text_config.linear_num_value_heads = 0; }],
    ["num_hidden_layers=2.5", (c) => { c.text_config.num_hidden_layers = 2.5; }],
    ["num_hidden_layers=-1", (c) => { c.text_config.num_hidden_layers = -1; }],
  ];
  for (const [label, mutate] of mutations) {
    const cfg = readConfig("Qwen/Qwen3.5-122B-A10B");
    mutate(cfg);
    const structure = buildStructureFromConfig(cfg);
    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.forwardSupported, false, `${label}: forwardSupported must be false`);
    assert.equal(analysis.capabilities.reason, "incomplete-config", `${label}: reason`);
    assert.equal(analysis.peakCardVram, null, `${label}: peakCardVram must be null`);
    assert.equal(analysis.maxContext, null, `${label}: maxContext must be null`);
    assert.equal(analysis.cost?.computeComplete, false, `${label}: computeComplete must be false`);
  }

  // Non-integral derived head_dim (127/4 = 31.75) is rejected
  const nonIntegral = buildStructureFromConfig({
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 2,
    hidden_size: 127,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    vocab_size: 100,
    intermediate_size: 256,
  });
  assert.equal(nonIntegral.capabilities.forward, false);
  assert.equal(nonIntegral.capabilities.reason, "incomplete-config");
});

test("Stage 1: GLM-5.3-Flash zero head_dim with MLA components and Ling-3.3-flash Bailing KDA remain valid", () => {
  for (const modelId of ["zai-org/GLM-5.3-Flash", "inclusionAI/Ling-3.3-flash"]) {
    const cfg = readConfig(modelId);
    const normalized = normalizeConfig(cfg);
    const resolved = resolveArchitecture(normalized);
    const check = validateNormalizedConfig(normalized, resolved);
    assert.equal(check.valid, true, `${modelId} must remain valid: ${JSON.stringify(check.issues)}`);
  }
});

test("Stage 1: vision head_dim explicit/derived validation and shared validateLoopConfigGeometry", () => {
  const badVisHead = readConfig("Qwen/Qwen3.5-0.8B");
  badVisHead.vision_config.hidden_size = 1153; // not divisible by num_heads
  const normVis = normalizeConfig(badVisHead);
  const resVis = validateNormalizedConfig(normVis, resolveArchitecture(normVis));
  assert.equal(resVis.valid, false);
  assert.ok(resVis.invalidFields.includes("vision_head_dim"));

  const explicitVisHead = readConfig("Qwen/Qwen3.5-0.8B");
  explicitVisHead.vision_config.head_dim = 0;
  const normVis2 = normalizeConfig(explicitVisHead);
  const resVis2 = validateNormalizedConfig(normVis2, resolveArchitecture(normVis2));
  assert.equal(resVis2.valid, false);
  assert.ok(resVis2.invalidFields.includes("vision_head_dim"));

  // Loop geometry shared contract checks all invalid branches
  assert.equal(validateLoopConfigGeometry({ layers: 0 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopPreludeLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopCodaLayers: -1 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopCycles: 0 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopCycles: 65 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 4, loopPreludeLayers: 2, loopLayers: 2, loopCodaLayers: 2 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 100, loopPreludeLayers: 0, loopLayers: 100, loopCodaLayers: 0, loopCycles: 50 }).valid, false);
  assert.equal(validateLoopConfigGeometry({ layers: 6, loopPreludeLayers: 2, loopLayers: 2, loopCodaLayers: 2, loopCycles: 2 }).valid, true);
});

test("Stage 1: all 21 MoE models block deployment when mlp_layer_types or moe_layer_freq truncates layers", () => {
  const catalog = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", "catalog.json"), "utf8"));
  let checked = 0;
  for (const entry of catalog.models) {
    const cfg = readConfig(entry.model_id);
    const text = cfg.text_config ?? cfg;
    if (!(text.num_experts > 0 && text.num_hidden_layers > 1)) continue;
    checked += 1;
    const mutated = structuredClone(cfg);
    (mutated.text_config ?? mutated).mlp_layer_types = ["moe_mlp"];
    const structure = buildStructureFromConfig(mutated);
    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.forwardSupported, false, `${entry.model_id}: short mlp_layer_types must block forward`);
    assert.equal(analysis.capabilities.reason, "incomplete-config");
    assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
    assert.equal(analysis.peakCardVram, null);
  }
  assert.ok(checked >= 20, `expected >= 20 MoE models, checked ${checked}`);

  // Specific schedule & linear head divisibility mutations from review
  const badVariants = [
    { mlp_layer_types: ["moe_mlp"] },
    { mlp_layer_types: Array(48).fill("garbage") },
    { moe_layer_freq: [1] },
    { moe_layer_freq: Array(48).fill(2) },
    { moe_layer_freq: 0 },
    { first_k_dense_replace: 49 },
    { layer_types: ["garbage"] },
    { layer_types: Array(48).fill("garbage") },
    { compress_ratios: [0, 4] },
    { compress_ratios: Array(48).fill("bad") },
    { layer_group_size: [1] },
    { layer_group_size: Array(48).fill(5) },
    { indexer_types: ["full"] },
    { indexer_types: ["shared", ...Array(47).fill("full")] },
    { indexer_types: Array(48).fill("unknown") },
    { index_topk_pattern: ["F"] },
    { index_topk_pattern: Array(48).fill("X") },
    { sparse_attention_config: { sparse_attention_freq: [1] } },
    { sparse_attention_config: { sparse_attention_freq: Array(48).fill(9) } },
    { linear_attn_config: { kda_layers: [99], full_attn_layers: [] } },
    { linear_attn_config: { kda_layers: [1], full_attn_layers: [] }, dsa_config: { dsa_layers: [1] } },
    { linear_num_value_heads: 17 },
  ];
  for (const patch of badVariants) {
    const cfg = readConfig("Qwen/Qwen3.5-122B-A10B");
    Object.assign(cfg.text_config, patch);
    const norm = normalizeConfig(cfg);
    const check = validateNormalizedConfig(norm, resolveArchitecture(norm));
    assert.equal(check.valid, false, `patch ${JSON.stringify(patch)} must be rejected`);
  }

  assert.deepEqual(expandScheduleToLayers(["dense"], 3, "moe"), ["dense", "moe", "moe"]);
  assert.deepEqual(expandScheduleToLayers(undefined, 2, "dense"), ["dense", "dense"]);
  assert.deepEqual(expandScheduleToLayers(["a", "b"], 0, "c"), ["a", "b"]);
  assert.equal(validateLayerSchedules({ layers: 0 }).valid, true);
});

test("Stage 1: summarizeLayerConservation distinguishes physical, executed, and folded counts and flags mismatch", () => {
  const loopCfg = readConfig("zai-org/GLM-5.4");
  const loopStruct = buildStructureFromConfig(loopCfg);
  const lc = loopStruct.source.diagnostics.layer_conservation;
  assert.equal(lc.conserved, true);
  assert.equal(lc.physicalLayers, lc.declaredPhysicalLayers);
  assert.ok(lc.executedLayers > lc.physicalLayers, "Loop Transformer executes more layers than physical weights");
  assert.ok(lc.foldedGroups < lc.executedLayers, "folded groups are distinct from executed layers");

  // Synthetic conservation failure when network drops layers
  const broken = summarizeLayerConservation(
    { id: "model", type: "model", children: [{ id: "layers", type: "decoder", children: [{ id: "layers.0", type: "layer-group", repeat: 1, attributes: { range: "0..0" } }] }] },
    { layers: 4 },
    { resolution: "architecture-alias" },
  );
  assert.equal(broken.conserved, false);
  assert.equal(broken.physicalLayers, 1);
  assert.equal(broken.declaredPhysicalLayers, 4);
});
