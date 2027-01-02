import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createModelArtifacts } from "../../../model/modelArtifacts.js";
import { readLocalSafetensorsHeaders } from "../../../model/safetensorsReader.js";
import { buildStructureFromArtifacts, buildStructureFromConfig } from "../../buildStructure.js";
import { analyzeModel } from "../../../cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../../../cost/chips/public.js";
import {
  checkSummaryStorageConsistency,
  inspectPerLayerSkeleton,
  isBitPackedCheckpoint,
} from "../checkpointInventory.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function makeSyntheticSafetensors(tensors) {
  const header = {};
  let offset = 0;
  const widthByDtype = { BF16: 2, F8_E4M3: 1, I32: 4, F16: 2 };
  for (const [name, dtype, shape] of tensors) {
    const start = offset;
    offset += shape.reduce((a, b) => a * b, widthByDtype[dtype] ?? 2);
    header[name] = { dtype, shape, data_offsets: [start, offset] };
  }
  const json = JSON.stringify(header);
  const raw = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(raw.length));
  return {
    name: "model.safetensors",
    size: 8 + raw.length + offset,
    slice: (a, b) => new Blob([prefix, raw]).slice(a, b),
  };
}

function buildQwen3Tensors({ layers, h, d, v, kv, dtype }) {
  const tensors = [
    ["model.embed_tokens.weight", "BF16", [v, h]],
    ["lm_head.weight", "BF16", [v, h]],
    ["model.norm.weight", "BF16", [h]],
  ];
  for (let i = 0; i < layers; i += 1) {
    const p = `model.layers.${i}.`;
    for (const [n, s] of Object.entries({ q_proj: [h, h], k_proj: [kv, h], v_proj: [kv, h], o_proj: [h, h] })) {
      tensors.push([`${p}self_attn.${n}.weight`, dtype, s]);
    }
    for (const [n, s] of Object.entries({ gate_proj: [d, h], up_proj: [d, h], down_proj: [h, d] })) {
      tensors.push([`${p}mlp.${n}.weight`, dtype, s]);
    }
    for (const n of ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]) {
      tensors.push([`${p}${n}.weight`, "BF16", [n.includes("attn") ? 128 : h]]);
    }
  }
  return tensors;
}

test("P0-4: missing ANY required projection, swapped 2D shape, or stray I32 tensor cannot pass as complete", async () => {
  for (const dtype of ["BF16", "F8_E4M3"]) {
    const layers = dtype === "BF16" ? 96 : 112;
    const h = dtype === "BF16" ? 6144 : 8192;
    const d = 3 * h;
    const v = 32000;
    const kv = h / 4;
    const config = {
      architectures: ["Qwen3ForCausalLM"],
      num_hidden_layers: layers,
      hidden_size: h,
      num_attention_heads: h / 128,
      num_key_value_heads: kv / 128,
      head_dim: 128,
      vocab_size: v,
      intermediate_size: d,
      tie_word_embeddings: false,
      ...(dtype === "BF16" ? {} : { quantization_config: { quant_method: "fp8", activation_scheme: "dynamic" } }),
    };
    const fullTensors = buildQwen3Tensors({ layers, h, d, v, kv, dtype });

    // Full checkpoint is complete & accurately reports not-fit on 1x A100
    const fullTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(fullTensors)]);
    const sFull = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: fullTruth, source: "local directory" }));
    const aFull = analyzeModel({ structure: sFull, machine: A100, gpusPerNode: 1 });
    assert.equal(sFull.source.checkpoint_trust.structuralMatch, "complete");
    assert.equal(sFull.source.checkpoint_trust.capacityUsable, true);
    assert.equal(aFull.deploymentFit.overall.deploymentFit, false);

    // Deleting ANY of the 7 projections blocks capacityUsable & fit
    for (const dropProj of ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]) {
      const missing = fullTensors.filter(([name]) => !name.includes(dropProj));
      const truth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(missing)]);
      const s = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth, source: "local directory" }));
      const a = analyzeModel({ structure: s, machine: A100, gpusPerNode: 1 });
      assert.equal(s.source.checkpoint_trust.structuralMatch, "partial", `${dtype} missing ${dropProj}`);
      assert.equal(s.source.checkpoint_trust.reason, "incomplete-layers");
      assert.equal(s.source.checkpoint_trust.capacityUsable, false);
      assert.equal(a.deploymentFit.overall.deploymentFit, null);
      assert.equal(a.peakCardVram, null);
    }

    // Swapping down_proj [h, d] -> [d, h] triggers shape-conflict
    const swapped = fullTensors.map(([n, t, s]) => [n, t, n.includes("down_proj") ? [...s].reverse() : s]);
    const swapTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(swapped)]);
    const sSwap = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: swapTruth, source: "local directory" }));
    assert.equal(sSwap.source.checkpoint_trust.structuralMatch, "conflict");
    assert.equal(sSwap.source.checkpoint_trust.reason, "shape-conflict");
    assert.equal(sSwap.source.checkpoint_trust.capacityUsable, false);

    // Only q_proj + gate_proj + a stray 1-element I32 tensor cannot trigger bit-packed bypass
    const onlyQG = fullTensors.filter(([n]) => !/(k_proj|v_proj|o_proj|up_proj|down_proj)/.test(n));
    const strayI32 = [...onlyQG, ["aux.count", "I32", [1]]];
    const strayTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(strayI32)]);
    assert.equal(isBitPackedCheckpoint(strayTruth, config), false);
    const sStray = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: strayTruth, source: "local directory" }));
    assert.equal(sStray.source.checkpoint_trust.structuralMatch, "partial");
    assert.equal(sStray.source.checkpoint_trust.capacityUsable, false);
  }
});

test("P0-4 positive cases: fused qkv_proj/gate_up_proj and GPTQ bit-packed qweight remain complete", async () => {
  const config = {
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 2,
    hidden_size: 256,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    head_dim: 64,
    vocab_size: 1024,
    intermediate_size: 512,
    tie_word_embeddings: true,
  };
  const fusedTensors = [
    ["model.embed_tokens.weight", "BF16", [1024, 256]],
    ["model.norm.weight", "BF16", [256]],
  ];
  for (let i = 0; i < 2; i += 1) {
    fusedTensors.push(
      [`model.layers.${i}.self_attn.qkv_proj.weight`, "BF16", [256 + 128 + 128, 256]],
      [`model.layers.${i}.self_attn.o_proj.weight`, "BF16", [256, 256]],
      [`model.layers.${i}.mlp.gate_up_proj.weight`, "BF16", [1024, 256]],
      [`model.layers.${i}.mlp.down_proj.weight`, "BF16", [256, 512]],
    );
  }
  const fusedTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(fusedTensors)]);
  const sFused = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: fusedTruth, source: "local directory" }));
  assert.equal(sFused.source.checkpoint_trust.structuralMatch, "complete");
  assert.equal(sFused.source.checkpoint_trust.capacityUsable, true);

  // GPTQ 4-bit packed qweight (pack factor 8 in I32)
  const gptqCfg = { ...config, quantization_config: { quant_method: "gptq", bits: 4, group_size: 128 } };
  const gptqTensors = [
    ["model.embed_tokens.weight", "BF16", [1024, 256]],
    ["model.norm.weight", "BF16", [256]],
  ];
  for (let i = 0; i < 2; i += 1) {
    gptqTensors.push(
      [`model.layers.${i}.self_attn.q_proj.qweight`, "I32", [32, 256]],
      [`model.layers.${i}.self_attn.k_proj.qweight`, "I32", [32, 128]],
      [`model.layers.${i}.self_attn.v_proj.qweight`, "I32", [32, 128]],
      [`model.layers.${i}.self_attn.o_proj.qweight`, "I32", [32, 256]],
      [`model.layers.${i}.mlp.gate_proj.qweight`, "I32", [32, 512]],
      [`model.layers.${i}.mlp.up_proj.qweight`, "I32", [32, 512]],
      [`model.layers.${i}.mlp.down_proj.qweight`, "I32", [64, 256]],
    );
  }
  const gptqTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(gptqTensors)]);
  const sGptq = buildStructureFromArtifacts(createModelArtifacts({ config: gptqCfg, checkpointTruth: gptqTruth, source: "local directory" }));
  assert.equal(sGptq.source.checkpoint_trust.structuralMatch, "complete");
  assert.equal(sGptq.source.checkpoint_trust.capacityUsable, true);

  // Bad GPTQ packed shape triggers shape-conflict
  const badGptq = gptqTensors.map(([n, t, s]) => [n, t, n.includes("down_proj") ? [7, 7] : s]);
  const badGptqTruth = await readLocalSafetensorsHeaders([makeSyntheticSafetensors(badGptq)]);
  const sBadGptq = buildStructureFromArtifacts(createModelArtifacts({ config: gptqCfg, checkpointTruth: badGptqTruth, source: "local directory" }));
  assert.equal(sBadGptq.source.checkpoint_trust.structuralMatch, "conflict");
  assert.equal(sBadGptq.source.checkpoint_trust.reason, "shape-conflict");
});

test("P1-1: truncated skeleton and contradictory summaries are rejected while intact builtin files remain usable", () => {
  const kimiCfg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/moonshotai/Kimi-K3.1-Pro/config.json"), "utf8"));
  const kimiSkel = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/moonshotai/Kimi-K3.1-Pro/skeleton-truth.json"), "utf8"));

  // Full 93-layer skeleton passes
  const sFull = buildStructureFromConfig(kimiCfg, { truth: kimiSkel, modelId: "moonshotai/Kimi-K3.1-Pro", checkpointTruthEndpoint: "built-in" });
  assert.equal(sFull.source.checkpoint_trust.structuralMatch, "complete");
  assert.equal(sFull.source.checkpoint_trust.missingLayerIndicesCount, 0);
  assert.equal(sFull.source.checkpoint_trust.capacityUsable, true);

  // Truncated to 92 or 1 layer fails with missing-layers
  for (const keep of [92, 1]) {
    const truncated = structuredClone(kimiSkel);
    const layersNode = truncated.skeleton.children[0].children.find((x) => x.name === "model").children.find((x) => x.name === "layers");
    layersNode.children = layersNode.children.slice(0, keep);
    const s = buildStructureFromConfig(kimiCfg, { truth: truncated, modelId: "moonshotai/Kimi-K3.1-Pro", checkpointTruthEndpoint: "built-in" });
    const a = analyzeModel({ structure: s, machine: A100 });
    assert.equal(s.source.checkpoint_trust.structuralMatch, "partial");
    assert.equal(s.source.checkpoint_trust.missingLayerIndicesCount, 93 - keep);
    assert.equal(s.source.checkpoint_trust.reason, "missing-layers");
    assert.equal(s.source.checkpoint_trust.capacityUsable, false);
    assert.equal(a.cost.memory.weightBytes, null);
  }

  // Folded repeat skeleton helper coverage (both folded container and folded layer node)
  const foldedContainer = inspectPerLayerSkeleton(
    { id: "model.layers", repeat: 4, children: [{ id: "model.layers.0", children: [{ id: "model.layers.0.self_attn" }, { id: "model.layers.0.mlp" }] }] },
    { layers: 4 },
    [],
    { requiresLayerAttention: true, requiresLayerFfn: true },
  );
  assert.equal(foldedContainer.missingLayerIndicesCount, 0);
  assert.equal(foldedContainer.incompleteLayerIndicesCount, 0);

  const foldedGroup = inspectPerLayerSkeleton(
    { id: "model", children: [{ id: "model.layers.0", repeat: 4, children: [{ id: "model.layers.0.self_attn" }] }] },
    { layers: 4 },
    [],
    { requiresLayerAttention: true, requiresLayerFfn: true },
  );
  assert.equal(foldedGroup.missingLayerIndicesCount, 0);
  assert.equal(foldedGroup.incompleteLayerIndicesCount, 4);

  // Contradictory summary: 125B BF16 parameters claiming 10 GB storageBytes
  const qwenCfg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/Qwen/Qwen3.5-122B-A10B/config.json"), "utf8"));
  const fakeSummary = {
    method: "manual",
    parameterTotal: 125_086_351_088,
    parameterCount: { BF16: 125_086_351_088 },
    storageBytes: 10_000_000_000,
  };
  const sFake = buildStructureFromConfig(qwenCfg, { modelId: "Qwen/Qwen3.5-122B-A10B", truth: fakeSummary });
  const aFake = analyzeModel({ structure: sFake, machine: A100, gpusPerNode: 1 });
  assert.equal(sFake.source.checkpoint_trust.structuralMatch, "conflict");
  assert.equal(sFake.source.checkpoint_trust.capacityUsable, false);
  assert.equal(aFake.cost.memory.weightBytes, null);
  assert.equal(aFake.deploymentFit.overall.deploymentFit, null);

  // Direct summary consistency edge checks
  assert.equal(checkSummaryStorageConsistency({ parameterCount: { BF16: -1 } }, 10)?.reason, "invalid-parameter-count");
  assert.equal(checkSummaryStorageConsistency({ parameterTotal: 1000, parameterCount: { BF16: 100 } }, 200)?.reason, "parameter-total-dtype-mismatch");
  assert.equal(checkSummaryStorageConsistency({ parameterTotal: 100, parameterCount: { BF16: 100 } }, 50)?.reason, "storage-bytes-dtype-mismatch");
  assert.equal(checkSummaryStorageConsistency({ parameterTotal: 100, parameterCount: { BF16: 100 } }, 200), null);
  assert.equal(checkSummaryStorageConsistency({ parameterCount: { BF16: 0, CUSTOM: 10 } }, 20), null);
  assert.equal(checkSummaryStorageConsistency(null, 10), null);
});

test("checkpointInventory: w1/w2/w3/out_proj aliases, expert per-layer matches, bit-packed variants, and edge inputs", async () => {
  const {
    buildRequiredWeightInventory,
    inspectPerLayerTensors,
    isDiagnosticOrOptionalNode,
  } = await import("../checkpointInventory.js");

  assert.equal(isDiagnosticOrOptionalNode(null), true);
  assert.equal(inspectPerLayerTensors(null, { layers: 2 }).missingLayerIndicesCount, 0);
  assert.equal(inspectPerLayerSkeleton(null, { layers: 2 }).missingLayerIndicesCount, 0);

  // Synthetic graph exercising w1/w2/w3, o_proj, experts count>1, shape-only weightMatrices, and non-2D matrices
  const graph = {
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "root", parent_id: null, type: "model" },
      { id: "root.l", canonical_id: "model.layers", parent_id: "root", type: "layer-group", repeat: 2, attributes: { range: "0..1" } },
      { id: "root.l.w1", canonical_id: "model.layers.0.mlp.w1", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ shape: [64, 32] }] } },
      { id: "root.l.w2", canonical_id: "model.layers.0.mlp.w2", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ in: 64, out: 32 }] } },
      { id: "root.l.w3", canonical_id: "model.layers.0.mlp.w3", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ in: 32, out: 64 }] } },
      { id: "root.l.o", canonical_id: "model.layers.0.self_attn.o_proj", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ in: 32, out: 32 }] } },
      { id: "root.l.exp", canonical_id: "model.layers.0.mlp.experts.down_proj", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ in: 64, out: 32, count: 4, matrices: 1 }] } },
      { id: "root.l.shared", canonical_id: "model.layers.0.mlp.gate_proj", parent_id: "root.l", type: "linear", attributes: { weightMatrices: [{ in: 32, out: 64, shared: true }] } },
      { id: "root.l.norm", canonical_id: "model.layers.0.input_layernorm", parent_id: "root.l", type: "norm", attributes: { weightMatrices: [{ shape: [32] }] } },
    ],
  };
  const inv = buildRequiredWeightInventory(graph, { layers: 2 });
  assert.equal(inv.expectedLayerProjections.get(0).length, 5);
  assert.equal(inv.expectedLayerProjections.get(1).length, 5);

  // Match via gate_proj/up_proj/down_proj/out_proj aliases + per-expert experts.0.down_proj + weight_packed + _packed
  const tensors = [];
  for (let i = 0; i < 2; i += 1) {
    tensors.push(
      { name: `model.layers.${i}.mlp.gate_proj.weight`, dtype: "BF16", shape: [64, 32] },
      { name: `model.layers.${i}.mlp.up_proj.weight`, dtype: "BF16", shape: [64, 32] },
      { name: `model.layers.${i}.mlp.down_proj.weight_packed`, dtype: "I32", shape: [32, 8] },
      { name: `model.layers.${i}.self_attn.out_proj_packed`, dtype: "U8", shape: [16, 32] },
      { name: `model.layers.${i}.mlp.experts.0.down_proj.weight`, dtype: "BF16", shape: [32, 64] },
      { name: `model.layers.${i}.mlp.experts.0.down_proj.weight_scale`, dtype: "F32", shape: [1] },
    );
  }
  const res = inspectPerLayerTensors({ tensors }, { layers: 2 }, [], { ...inv, bitPacked: true });
  assert.equal(res.missingLayerIndicesCount, 0);
  assert.equal(res.incompleteLayerIndicesCount, 0);
  assert.deepEqual(res.shapeConflicts, []);

  // Bit-packed orientations: [out, in], [out, in/pack], [in, out/pack], [out/pack, in] and unknown dtype passthrough
  const packedShapes = [
    { name: "model.layers.0.mlp.w1.weight_packed", dtype: "I32", shape: [64, 32] },
    { name: "model.layers.0.mlp.w2.weight_packed", dtype: "I32", shape: [64, 4] },
    { name: "model.layers.0.mlp.w3.weight_packed", dtype: "I32", shape: [8, 32] },
    { name: "model.layers.0.self_attn.o_proj.weight", dtype: "CUSTOM_X", shape: [32, 32] },
    { name: "model.layers.0.mlp.experts.0.down_proj.weight", dtype: "BF16", shape: [32, 64] },
  ];
  const resPacked = inspectPerLayerTensors({ tensors: packedShapes }, { layers: 1 }, [], { ...inv, bitPacked: true });
  assert.deepEqual(resPacked.shapeConflicts, []);

  // Bit-packed checkpoint detection via expert_dtype fp4, compressed-tensors <8-bit, and >=10% I32 parameterCount
  assert.equal(isBitPackedCheckpoint({}, { quantization_config: { quant_method: "fp8", expert_dtype: "fp4" } }), true);
  assert.equal(isBitPackedCheckpoint({}, { quantization_config: { quant_method: "compressed-tensors", config_groups: { g: { weights: { num_bits: 4 } } } } }), true);
  assert.equal(isBitPackedCheckpoint({ parameterCount: { I32: 20, BF16: 80 } }, {}), true);
  assert.equal(isBitPackedCheckpoint({ parameterCount: { I32: 1, BF16: 1000 } }, {}), false);
});
