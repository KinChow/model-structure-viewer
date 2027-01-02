import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../../api/client.js";
import { aggregateCost, aggregateModelMemory } from "../../../cost/aggregate.js";
import { isCheckpointOnly } from "../../../diagnostics.js";
import { buildStructureForPayload } from "../../../hooks/useStructure.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { normalizeConfig } from "../../config/normalize.js";
import { attentionScheduleOf, indexerScheduleOf } from "../../layers/schedule.js";
import { skeletonTruthGraph } from "../../truth/graphTruth.js";
import { assembleKimiK31 } from "../kimi_k31.js";
import { assembleDecoderModel } from "../common.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";

const models = new URL("../../../../../models/", import.meta.url);
const modelId = "moonshotai/Kimi-K3.1-Pro";
const revision = "c51ef0766d2cef8b78c972f97710245f9866c939";
const indexerPath = /^language_model\.model\.layers\.(\d+)\.self_attn\.indexer$/;

test("Kimi K3.1 Pro builds 69 KDA + 24 Gated DSA with pinned checkpoint truth and full cost accounting", async (t) => {
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url.startsWith("/models/"), url);
    const file = new URL(url.slice("/models/".length), models);
    return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response(null, { status: 404 });
  });
  const catalog = await fetchBuiltinCatalogApi();
  const entry = catalog.models.find((row) => row.modelId === modelId);
  assert.equal(entry?.revision, revision);
  assert.equal(entry.structureMode, "template");

  const structure = await buildStructureForPayload({ source: "builtin", builtin_entry: entry });
  assert.equal(structure.source.config_commit, revision);
  assert.equal(structure.source.checkpoint_truth_commit, revision);
  assert.equal(structure.source.checkpoint_truth, "available");
  assert.equal(structure.source.strategy, "template+truth-file");
  assert.equal(isCheckpointOnly(structure), false);
  assert.equal(structure.source.diagnostics.total_tensors, 497_340);
  assert.equal(structure.source.diagnostics.ambiguous_truth_matches?.length, 0);
  assert.equal(structure.summary.text_layers, 93);
  assert.equal(structure.summary.parameters_total, 2_780_110_363_392);
  assert.equal(structure.summary.parameters_storage_total, 1_503_825_599_232);

  const normalized = normalizeConfig(structure.extra_config);
  assert.equal(normalized.dsaIndexHeads, 32);
  assert.equal(normalized.dsaIndexHeadDim, 128);
  assert.equal(normalized.dsaIndexTopk, 2048);
  assert.equal(normalized.dsaIndexRopeDim, 0);

  const attnSchedule = attentionScheduleOf(normalized);
  assert.equal(attnSchedule.length, 93);
  assert.equal(attnSchedule.filter((kind) => kind === "linear").length, 69);
  assert.equal(attnSchedule.filter((kind) => kind === "qsa").length, 24);
  assert.equal(attnSchedule.indexOf("qsa"), 3);
  assert.equal(attnSchedule[91], "qsa");
  assert.equal(attnSchedule[92], "qsa");
  const dsaLayerNumbers = attnSchedule
    .map((kind, index) => (kind === "qsa" ? index + 1 : null))
    .filter((n) => n != null);
  assert.deepEqual(dsaLayerNumbers, structure.extra_config.text_config.dsa_config.dsa_layers);

  const idxSchedule = indexerScheduleOf(normalized);
  assert.equal(idxSchedule.filter((mode) => mode === "compute").length, 24);
  assert.equal(idxSchedule.filter((mode) => mode == null).length, 69);

  // K3 remains 69 KDA + 24 plain MLA without indexers.
  const k3Config = JSON.parse(fs.readFileSync(new URL("moonshotai/Kimi-K3/config.json", models), "utf8"));
  const k3Attn = attentionScheduleOf(normalizeConfig(k3Config));
  assert.equal(k3Attn.filter((kind) => kind === "linear").length, 69);
  assert.equal(k3Attn.filter((kind) => kind === "mla").length, 24);
  const k3 = JSON.parse(fs.readFileSync(new URL("moonshotai/Kimi-K3/skeleton-truth.json", models), "utf8"));
  assert.ok(!skeletonTruthGraph(k3.skeleton).nodes.some((node) => indexerPath.test(node.canonical_id)));

  // First DSA layer (0-based layer 3): NoPE (no rope node), bias LayerNorm on indexer k_norm,
  // output gate g_proj + output_gate, and zero checkpoint binding gaps in self_attn.
  const { graph } = structure;
  const attention = "layers.3.self_attn";
  assert.ok(!graph.nodes.some((node) => node.canonical_id === `${attention}.rope`));
  assert.equal(
    (structure.source.diagnostics.template_gaps || []).filter((gap) => gap.includes("layers.3.self_attn")).length,
    0,
  );
  const indexerNode = graph.nodes.find((node) => node.canonical_id === `${attention}.indexer`);
  assert.equal(indexerNode?.attributes?.operator_id, "dsa_indexer");
  assert.equal(indexerNode?.attributes?.indexer_heads, 32);
  assert.equal(indexerNode?.attributes?.indexer_head_dim, 128);
  assert.equal(indexerNode?.attributes?.budget, 2048);
  assert.equal(indexerNode?.attributes?.index_rope_dim, 0);
  const kNorm = graph.nodes.find((node) => node.canonical_id === `${attention}.indexer.k_norm`);
  assert.equal(kNorm?.attributes?.affine_bias, true);
  assert.ok(graph.nodes.some((node) => node.canonical_id === `${attention}.output_gate` && node.attributes?.operator_id === "mla_output_gate"));

  const weights = [
    ["g_proj", "weight", [12288, 7168]],
    ["indexer.wq_b", "weight", [4096, 1536]],
    ["indexer.wk", "weight", [128, 7168]],
    ["indexer.k_norm", "weight", [128]],
    ["indexer.k_norm", "bias", [128]],
    ["indexer.weights_proj", "weight", [32, 7168]],
  ];
  for (const [suffix, parameter, shape] of weights) {
    const moduleId = `${attention}.${suffix}`;
    const node = graph.nodes.find((candidate) => candidate.canonical_id === moduleId);
    assert.deepEqual(node?.weight_shapes?.[parameter], shape, moduleId);
    assert.equal(node.attributes.weight_dtypes[parameter], "BF16", moduleId);
    assert.ok(node.tensor_names.includes(`language_model.model.${moduleId}.${parameter}`));
  }

  // Weight memory benchmark and separated KDA state / MLA KV / DSA index key cache.
  const { memory, weightSource } = aggregateModelMemory({
    graph,
    config: normalized,
    parameterCount: structure.summary.parameters_by_dtype,
    logicalParameterTotal: structure.summary.parameters_total,
  });
  assert.equal(weightSource, "checkpoint");
  assert.equal(memory.weightBytes, 1_561_217_377_280);
  assert.equal(memory.kvBytesPerToken, 24 * ((512 + 64) * 2 + 128 * 1.03125));
  assert.equal(memory.stateBytesPerSequence, 69 * (96 * 128 * 128 * 4 + 3 * 96 * 128 * 3 * 2));

  // Boundary check at index_topk = 2048: 2047->2048 grows both sparse attention and indexer;
  // 2048->2049 caps sparse attention at 2048 and grows only the 24 DSA indexers (24 * 32 * 128 MACs).
  const costAt = (phase, sequence, extra = {}) => aggregateCost({
    graph,
    config: normalized,
    parameterCount: structure.summary.parameters_by_dtype,
    logicalParameterTotal: structure.summary.parameters_total,
    phase,
    batch: 1,
    sequence,
    ...extra,
  });
  const dec2047 = costAt("decode", 2047);
  const dec2048 = costAt("decode", 2048);
  const dec2049 = costAt("decode", 2049);
  assert.equal(dec2047.computeComplete, true);
  assert.equal(dec2048.computeComplete, true);
  assert.equal(dec2049.computeComplete, true);
  assert.ok(dec2048.totalMacs - dec2047.totalMacs > dec2049.totalMacs - dec2048.totalMacs);
  assert.equal(dec2049.totalMacs - dec2048.totalMacs, 24 * 32 * 128);

  // Prefill, chunked prefill (with prefix), batch scaling, and skeleton-truth MAC invariance.
  const prefill = costAt("prefill", 512, { visionTokens: 256 });
  const prefillMoreVision = costAt("prefill", 512, { visionTokens: 1024 });
  assert.equal(prefill.computeComplete, true);
  assert.ok(prefillMoreVision.totalMacs > prefill.totalMacs);

  // Skeleton truth diagnostic gaps must not add any forward MACs compared to template-only.
  const templateOnly = buildStructureFromConfig(structure.extra_config, { modelId });
  const templateDecode = aggregateCost({
    graph: templateOnly.graph,
    config: normalized,
    phase: "decode",
    batch: 1,
    sequence: 2048,
  });
  assert.equal(dec2048.totalMacs, templateDecode.totalMacs);

  // Prefill batch=2 scales sparse_attention MACs strictly linearly vs batch=1.
  const preB1 = costAt("prefill", 128, { batch: 1 });
  const preB2 = costAt("prefill", 128, { batch: 2 });
  const sparseB1 = preB1.nodes.find((r) => r.node.id === "layers.3.self_attn.sparse_attention");
  const sparseB2 = preB2.nodes.find((r) => r.node.id === "layers.3.self_attn.sparse_attention");
  assert.equal(sparseB2.compute_macs, sparseB1.compute_macs * 2);

  // Text-only Kimi K3.1 assembly branch (hasVision=false) builds cleanly without vision tower.
  const textOnlyNorm = { ...normalized, hasVision: false, visionLayers: 0 };
  const textArch = resolveArchitecture(textOnlyNorm);
  const textNet = assembleKimiK31(textArch, textOnlyNorm);
  assert.ok(textNet.children.some((c) => c.id === "embed_tokens"));
  assert.ok(!textNet.children.some((c) => c.type === "vision-encoder"));
  // Direct shared assembler helper produces matching top-level structure.
  const viaHelper = assembleDecoderModel(textArch, textOnlyNorm, { hasVision: () => false });
  assert.deepEqual(
    viaHelper.children.map((c) => c.id),
    textNet.children.map((c) => c.id),
  );
});

test("unregistered architecture still degrades safely to unsupported without inventing forward semantics", () => {
  const result = buildStructureFromConfig({
    architectures: ["UnregisteredFutureForCausalLM"],
    model_type: "unregistered_future",
    hidden_size: 4096,
    num_hidden_layers: 12,
  });
  assert.equal(result.source.diagnostics.resolution, "unsupported");
  assert.equal(result.graph.nodes.filter((node) => node.type === "operator").length, 0);
});
