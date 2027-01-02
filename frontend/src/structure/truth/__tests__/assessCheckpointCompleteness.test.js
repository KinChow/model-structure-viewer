import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromArtifacts } from "../../buildStructure.js";
import { createModelArtifacts } from "../../../model/modelArtifacts.js";
import { readLocalSafetensorsHeaders } from "../../../model/safetensorsReader.js";
import { analyzeModel } from "../../../cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../../../cost/chips/public.js";
import { prepareNodeLensRows } from "../../../cost/nodeLens.js";
import { loadModelArtifacts } from "../../../model/loadModelArtifacts.js";
import { assessCheckpointCompleteness } from "../assessCheckpointCompleteness.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readModelJson(modelId, name) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, `${name}.json`), "utf8"));
}

function makeSafetensorsFile(headerObj, payloadBytes, name = "model.safetensors") {
  const raw = Buffer.from(JSON.stringify(headerObj));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(raw.length));
  return new File([len, raw, Buffer.alloc(payloadBytes)], name);
}

test("Stage 2: single BF16 tensor [2] (4 B) and single CUSTOM tensor (12 B) never make 122B fit on 1 GPU", async () => {
  const config = readModelJson("Qwen/Qwen3.5-122B-A10B", "config");

  const singleBf16 = await readLocalSafetensorsHeaders([
    makeSafetensorsFile({ "model.embed_tokens.weight": { dtype: "BF16", shape: [2], data_offsets: [0, 4] } }, 4),
  ]);
  const sPartial = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: singleBf16 }));
  assert.equal(sPartial.summary.parameters_storage_bytes, 4, "observed physical bytes preserved");
  assert.equal(sPartial.source.checkpoint_trust.capacityUsable, false);
  assert.equal(sPartial.source.checkpoint_trust.structuralMatch, "conflict");
  assert.ok(sPartial.source.checkpoint_trust.shapeConflicts.length > 0);
  const aPartial = analyzeModel({ structure: sPartial, machine: A100, gpusPerNode: 1 });
  assert.equal(aPartial.cost.memory.weightBytes, null);
  assert.equal(aPartial.cost.memory.observedStorageBytes, 4);
  assert.equal(aPartial.peakCardVram, null);
  assert.equal(aPartial.deploymentFit.overall.deploymentFit, null);
  assert.equal(aPartial.maxContext, null);

  const singleCustom = await readLocalSafetensorsHeaders([
    makeSafetensorsFile({ "model.embed_tokens.weight": { dtype: "CUSTOM", shape: [2], data_offsets: [0, 12] } }, 12),
  ]);
  const sCustom = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: singleCustom }));
  assert.equal(sCustom.summary.parameters_storage_bytes, 12, "observed physical bytes preserved");
  assert.equal(sCustom.source.checkpoint_trust.capacityUsable, false);
  assert.equal(sCustom.source.checkpoint_trust.dtypeVerified, false);
  assert.equal(sCustom.source.checkpoint_trust.reason, "unknown-dtype");
  const aCustom = analyzeModel({ structure: sCustom, machine: A100, gpusPerNode: 1 });
  assert.equal(aCustom.cost.memory.weightBytes, null);
  assert.equal(aCustom.cost.memory.observedStorageBytes, 12);
  assert.equal(aCustom.peakCardVram, null);
  assert.equal(aCustom.deploymentFit.overall.deploymentFit, null);
  assert.equal(aCustom.maxContext, null);

  // Malformed file (length short by 1 byte) fails at file layer and falls back to template (not fit on 1x A100)
  const malformed = await readLocalSafetensorsHeaders([
    makeSafetensorsFile({ "model.embed_tokens.weight": { dtype: "BF16", shape: [2], data_offsets: [0, 3] } }, 3),
  ]);
  assert.equal(malformed.status, "unavailable");
  const sMalformed = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: malformed }));
  const aMalformed = analyzeModel({ structure: sMalformed, machine: A100, gpusPerNode: 1 });
  assert.equal(aMalformed.deploymentFit.overall.deploymentFit, false);
  assert.ok(aMalformed.cost.memory.weightBytes > 200e9);
});

test("Stage 2: trusted summary-only header-truth and full skeleton-truth remain capacityUsable", () => {
  const headerStruct = buildStructureFromArtifacts(createModelArtifacts({
    config: readModelJson("Qwen/Qwen3.5-122B-A10B", "config"),
    checkpointTruth: readModelJson("Qwen/Qwen3.5-122B-A10B", "header-truth"),
  }));
  assert.equal(headerStruct.source.checkpoint_trust.evidenceKind, "summary-only");
  assert.equal(headerStruct.source.checkpoint_trust.structuralMatch, "summary-trusted");
  assert.equal(headerStruct.source.checkpoint_trust.capacityUsable, true);

  const skelStruct = buildStructureFromArtifacts(createModelArtifacts({
    config: readModelJson("moonshotai/Kimi-K3.1-Pro", "config"),
    checkpointTruth: readModelJson("moonshotai/Kimi-K3.1-Pro", "skeleton-truth"),
  }));
  assert.equal(skelStruct.source.checkpoint_trust.evidenceKind, "skeleton");
  assert.equal(skelStruct.source.checkpoint_trust.structuralMatch, "complete");
  assert.equal(skelStruct.source.checkpoint_trust.capacityUsable, true);
});

test("Stage 2: missing physical layers in tensor-level truth marks partial and unusable", () => {
  const config = {
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 4,
    hidden_size: 16,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    vocab_size: 32,
    intermediate_size: 32,
    tie_word_embeddings: true,
  };
  // Provide embed + layer 0 only (missing layers 1, 2, 3)
  const truth = {
    status: "available",
    storageBytes: 4096,
    parameterTotal: 2048,
    parameterCount: { BF16: 2048 },
    tensors: [
      { name: "model.embed_tokens.weight", dtype: "BF16", shape: [32, 16] },
      { name: "model.layers.0.self_attn.q_proj.weight", dtype: "BF16", shape: [16, 16] },
      { name: "model.layers.0.mlp.gate_proj.weight", dtype: "BF16", shape: [32, 16] },
    ],
    diagnostic: { offsetsVerified: true, dtypeVerified: true, capacityUsable: true },
  };
  const s = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth }));
  assert.equal(s.source.checkpoint_trust.capacityUsable, false);
  assert.equal(s.source.checkpoint_trust.reason, "missing-layers");
  assert.equal(s.source.checkpoint_trust.missingLayerIndicesCount, 3);

  // Direct unit check on unverified offsets & unsupported architecture
  const unverified = assessCheckpointCompleteness({
    graph: { nodes: [] },
    truth: { tensors: [{ name: "a", dtype: "BF16", shape: [2] }], storageBytes: 4 },
    hasBuilder: false,
    truthDiagnostic: { offsetsVerified: false, dtypeVerified: true },
  });
  assert.equal(unverified.capacityUsable, false);
  assert.equal(unverified.reason, "unverified-offsets");
});

test("Stage 2: 3-layer (6-tensor) and 80-layer (83-tensor) partial-FFN checkpoints never report complete or fit", async () => {
  for (const [layers, hidden, heads, kvHeads, headDim, vocab, inter] of [
    [3, 128, 4, 2, 32, 100, 256],
    [80, 8192, 64, 8, 128, 32000, 28672],
  ]) {
    const config = {
      architectures: ["Qwen3ForCausalLM"],
      num_hidden_layers: layers,
      hidden_size: hidden,
      num_attention_heads: heads,
      num_key_value_heads: kvHeads,
      head_dim: headDim,
      vocab_size: vocab,
      intermediate_size: inter,
      tie_word_embeddings: false,
    };
    const header = {};
    let offset = 0;
    const add = (name, shape) => {
      const start = offset;
      offset += shape.reduce((a, b) => a * b, 2);
      header[`${name}.weight`] = { dtype: "BF16", shape, data_offsets: [start, offset] };
    };
    add("model.embed_tokens", [vocab, hidden]);
    add("lm_head", [vocab, hidden]);
    for (let i = 0; i < layers; i += 1) add(`model.layers.${i}.self_attn.q_proj`, [hidden, hidden]);
    add("model.layers.0.mlp.gate_proj", [inter, hidden]);
    const raw = Buffer.from(JSON.stringify(header));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(raw.length));
    const fileLike = {
      name: "model.safetensors",
      size: 8 + raw.length + offset,
      slice: (a, b) => new Blob([len, raw]).slice(a, b),
    };
    const truth = await readLocalSafetensorsHeaders([fileLike]);
    const structure = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth }));
    const trust = structure.source.checkpoint_trust;
    assert.equal(trust.structuralMatch, "partial");
    assert.equal(trust.incompleteLayerIndicesCount, layers);
    assert.equal(trust.missingLayerFfnCount, layers - 1);
    assert.equal(trust.capacityUsable, false);
    assert.equal(trust.reason, "incomplete-layers");

    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.cost.memory.weightBytes, null);
    assert.equal(analysis.deploymentFit.overall.deploymentFit, null);

    // Node lens / comparison path also honors untrusted checkpoint capacity
    const prepared = prepareNodeLensRows(structure, { phase: "prefill", plan: { tp: 1, pp: 1 } });
    assert.equal(prepared.ok, true);
    const weighted = prepared.rows.find((row) => row.node?.attributes?.weightMatrices?.length > 0);
    assert.equal(weighted.aggregate_weightBytes, null);
  }
});

test("Stage 3: unverified 4 B summary evidence and mismatched commits never make 122B fit on 1 GPU", async () => {
  const configJson = readModelJson("Qwen/Qwen3.5-122B-A10B", "config");
  const badSummaries = [
    { parameterTotal: 2, storageBytes: 4, diagnostic: { offsetsVerified: false } },
    { parameterTotal: 2, storageBytes: 4 },
    { parameterTotal: 2, storageBytes: 4, parameterCount: { BF16: 2 }, method: "manual" },
  ];
  for (const checkpoint_truth of badSummaries) {
    const artifacts = await loadModelArtifacts({ source: "config", config_json: configJson, checkpoint_truth });
    const structure = buildStructureFromArtifacts(artifacts);
    assert.equal(structure.source.checkpoint_trust.capacityUsable, false);
    const analysis = analyzeModel({ structure, machine: A100, gpusPerNode: 1 });
    assert.equal(analysis.cost.memory.weightBytes, null);
    assert.equal(analysis.deploymentFit.overall.deploymentFit, null);
  }

  // Commit mismatch between config and checkpoint truth is rejected
  const headerTruth = readModelJson("Qwen/Qwen3.5-122B-A10B", "header-truth");
  const mismatch = buildStructureFromArtifacts(createModelArtifacts({
    config: configJson,
    checkpointTruth: headerTruth,
    configCommit: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    checkpointTruthCommit: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  }));
  assert.equal(mismatch.source.checkpoint_trust.versionBound, false);
  assert.equal(mismatch.source.checkpoint_trust.capacityUsable, false);
  assert.equal(mismatch.source.checkpoint_trust.reason, "revision-mismatch");

  // Unverified summary without provenance/method even with plausible size is blocked
  const untrustedSummary = buildStructureFromArtifacts(createModelArtifacts({
    config: configJson,
    checkpointTruth: { parameterTotal: headerTruth.parameterTotal },
  }));
  assert.equal(untrustedSummary.source.checkpoint_trust.capacityUsable, false);
  assert.equal(untrustedSummary.source.checkpoint_trust.reason, "unverified-summary");
});
