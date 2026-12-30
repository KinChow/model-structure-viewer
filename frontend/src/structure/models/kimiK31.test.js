import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../api/client.js";
import { aggregateModelMemory } from "../../cost/aggregate.js";
import { isCheckpointOnly } from "../../diagnostics.js";
import { buildStructureForPayload } from "../../hooks/useStructure.js";
import { normalizeConfig } from "../config/normalize.js";
import { skeletonTruthGraph } from "../truth/graphTruth.js";

const models = new URL("../../../../models/", import.meta.url);
const modelId = "moonshotai/Kimi-K3.1-Pro";
const revision = "c51ef0766d2cef8b78c972f97710245f9866c939";
const indexerPath = /^language_model\.model\.layers\.(\d+)\.self_attn\.indexer$/;

test("Kimi K3.1 exposes its pinned checkpoint indexers and keeps forward cost unknown", async (t) => {
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url.startsWith("/models/"), url);
    const file = new URL(url.slice("/models/".length), models);
    return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response(null, { status: 404 });
  });
  const catalog = await fetchBuiltinCatalogApi();
  const entry = catalog.models.find((row) => row.modelId === modelId);
  assert.equal(entry?.revision, revision);
  assert.equal(entry.structureMode, "checkpoint-skeleton");

  const structure = await buildStructureForPayload({ source: "builtin", builtin_entry: entry });
  assert.equal(structure.source.config_commit, revision);
  assert.equal(structure.source.checkpoint_truth_commit, revision);
  assert.equal(structure.source.checkpoint_truth, "available");
  assert.equal(structure.source.strategy, "skeleton-truth-file");
  assert.equal(isCheckpointOnly(structure), true);
  assert.equal(structure.source.diagnostics.total_tensors, 497_340);
  assert.equal(structure.summary.text_layers, 93);

  const { graph } = structure;
  const indexerLayers = graph.nodes
    .map((node) => node.canonical_id.match(indexerPath))
    .filter(Boolean)
    .map((match) => Number(match[1]) + 1)
    .sort((left, right) => left - right);
  assert.equal(indexerLayers.length, 24);
  assert.deepEqual(indexerLayers, structure.extra_config.text_config.dsa_config.dsa_layers);
  const k3 = JSON.parse(fs.readFileSync(new URL("moonshotai/Kimi-K3/skeleton-truth.json", models), "utf8"));
  assert.ok(!skeletonTruthGraph(k3.skeleton).nodes.some((node) => indexerPath.test(node.canonical_id)));

  // First DSA layer, model-00004-of-000096.safetensors at the catalog revision.
  const attention = "language_model.model.layers.3.self_attn";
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
    assert.ok(node.tensor_names.includes(`${moduleId}.${parameter}`));
  }
  assert.ok(graph.nodes.every((node) => node.value_source === "checkpoint" && node.type !== "operator"));
  assert.ok(graph.nodes.every((node) => node.input_shape == null && node.output_shape == null));
  assert.ok(graph.edges.every((edge) => edge.evidence === "module-order"));
  const { memory, weightSource } = aggregateModelMemory({
    graph,
    config: normalizeConfig(structure.extra_config),
    parameterCount: structure.summary.parameters_by_dtype,
    logicalParameterTotal: structure.summary.parameters_total,
  });
  assert.equal(weightSource, "checkpoint");
  assert.equal(memory.weightBytes, 1_561_217_377_280);
});
