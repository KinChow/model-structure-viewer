import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../../api/client.js";
import { aggregateCost } from "../../../cost/aggregate.js";
import { graphWeightCapacity } from "../../../cost/memory.js";
import { projectPlan } from "../../../cost/parallel.js";
import { planCommunicationBytes } from "../../../cost/comm.js";
import { buildStructureForPayload } from "../../../hooks/useStructure.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { normalizeConfig } from "../../config/normalize.js";
import { attentionScheduleOf, indexerScheduleOf } from "../../layers/schedule.js";
import { countsForNode } from "../../operators/formulas/extractor.js";
import { assembleBailingMoeV3 } from "../bailing_moe_v3.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";

const modelsDir = new URL("../../../../../models/", import.meta.url);
const modelId = "inclusionAI/Ling-3.3-flash";
const revision = "074dfaeb977591ddd9a86e813f3426e76ac070cc";

test("Ling-3.3-flash builds 63 KDA + 9 CSA (weighted 4-token pool, 512-block + tail budget) with exact parameter reconciliation", async (t) => {
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url.startsWith("/models/"), url);
    const file = new URL(url.slice("/models/".length), modelsDir);
    return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response(null, { status: 404 });
  });

  const catalog = await fetchBuiltinCatalogApi();
  const entry = catalog.models.find((row) => row.modelId === modelId);
  assert.equal(entry?.revision, revision);
  assert.equal(entry.structureMode, "template");
  // Auxiliary draft-only repo must not be listed as a standalone full model.
  assert.ok(!catalog.models.some((row) => row.modelId === "inclusionAI/Ling-3.3-flash-dspark"));

  const structure = await buildStructureForPayload({ source: "builtin", builtin_entry: entry });
  const { graph, source, summary } = structure;
  assert.equal(source.config_commit, revision);
  assert.equal(source.checkpoint_truth_commit, revision);
  assert.equal(source.checkpoint_truth, "available");
  assert.equal(summary.text_layers, 72);
  assert.equal(summary.vision_layers, 27);
  assert.equal(summary.parameters_total, 564_465_283_888);
  assert.equal(summary.parameters_storage_bytes, 566_654_500_960);

  const normalized = normalizeConfig(structure.extra_config);
  const attn = attentionScheduleOf(normalized);
  const idx = indexerScheduleOf(normalized);
  assert.equal(attn.length, 72);
  assert.equal(attn.filter((kind) => kind === "linear").length, 63);
  assert.equal(attn.filter((kind) => kind === "qsa").length, 9);
  const csaLayers = attn.map((kind, i) => (kind === "qsa" ? i : null)).filter((i) => i != null);
  assert.deepEqual(csaLayers, [7, 15, 23, 31, 39, 47, 55, 63, 71]);
  assert.equal(idx.filter((mode) => mode === "compute").length, 9);
  assert.equal(idx.filter((mode) => mode == null).length, 63);

  // Declared graph elements match the 53-shard FP8 checkpoint logical elements to the exact parameter.
  const template = buildStructureFromConfig(structure.extra_config, { modelId });
  assert.equal(graphWeightCapacity(template.graph).elements, 564_465_283_888);

  // Layer 7 (first CSA layer): weighted pooling indexer, head-wise g_proj, dense output projection.
  const nodesById = new Map(graph.nodes.map((node) => [node.canonical_id, node]));
  assert.ok(nodesById.get("layers.7.attention.indexer.wk_gate"));
  const indexer7 = nodesById.get("layers.7.attention.indexer");
  assert.equal(indexer7?.attributes?.operator_id, "dsa_kpool_indexer");
  assert.equal(indexer7?.attributes?.block_size, 4);
  assert.equal(indexer7?.attributes?.block_budget, 512);
  assert.equal(indexer7?.attributes?.weighted_pooling, true);
  assert.deepEqual(nodesById.get("layers.7.attention.g_proj")?.output_shape, [-1, -1, 64]);
  assert.ok(nodesById.get("layers.7.attention.dense"));
  // Vision tower + disabled merger proj + external 2-layer linear_proj.
  assert.ok(nodesById.get("visual.merger.norm"));
  assert.ok(!nodesById.get("visual.merger.linear_fc1"));
  assert.ok(nodesById.get("linear_proj.0"));
  assert.ok(nodesById.get("linear_proj.2"));

  // Exact CSA indexer activation threshold at total = (512 + 1) * 4 = 2052 (modeling_bailing_moe_v3_3.py:1047):
  // - Below 2052 (2048, 2049, 2051): indexer scoring and wq_b/weights_proj are skipped (0 MACs),
  //   while sparse_attention attends to all causal tokens.
  // - At 2052 and 2053: 513 complete 4-token blocks are scored (NOT ceil=514 at 2053); wq_b activates
  //   (1536 * 32 * 128 = 6,291,456 MACs/layer) and sparse_attention attends to 2048 (at 2052) and 2049 (at 2053).
  const lookup = (suffix) => nodesById.get(`layers.7.attention.${suffix}`);
  const countAt = (node, seq) => countsForNode(node, {
    config: normalized, options: { phase: "decode", sequence: seq, batch: 1 }, path: node.canonical_id, bytesPerElement: 2,
  });
  for (const seq of [2048, 2049, 2051]) {
    assert.equal(countAt(lookup("indexer"), seq).matrix, 0, `indexer must be inactive at seq=${seq}`);
    assert.equal(countAt(lookup("indexer.wq_b"), seq).matrix, 0, `wq_b must be inactive at seq=${seq}`);
    // wk and wk_gate always run to cache features.
    assert.ok(countAt(lookup("indexer.wk"), seq).matrix > 0);
    assert.ok(countAt(lookup("indexer.wk_gate"), seq).matrix > 0);
  }
  for (const seq of [2052, 2053]) {
    assert.equal(countAt(lookup("indexer"), seq).matrix, 32 * 513 * 128, `513 complete blocks at seq=${seq}`);
    assert.equal(countAt(lookup("indexer.wq_b"), seq).matrix, 1536 * 32 * 128, `wq_b active at seq=${seq}`);
  }
  // Exact CSA sparse_attention decode MACs with effective QK=192, V=128, 64 heads.
  assert.equal(countAt(lookup("sparse_attention"), 2048).matrix, 2048 * 64 * (192 + 128));
  assert.equal(countAt(lookup("sparse_attention"), 2052).matrix, 2048 * 64 * (192 + 128));
  assert.equal(countAt(lookup("sparse_attention"), 2053).matrix, 2049 * 64 * (192 + 128));
  // Head-wise output gate: sigmoid on 64 scalars (128 SFU), broadcast multiply on 64*128=8192 elements.
  const headGate = countAt(lookup("output_gate"), 2048);
  assert.equal(headGate.sfu, 128);
  assert.equal(headGate.vector, 8192);
  // Parent attention metadata matches leaf effective dimensions (64 heads, QK=192, V=128).
  const parentAttn7 = nodesById.get("layers.7.attention");
  assert.equal(parentAttn7.attributes.head_dim, 192);
  assert.equal(parentAttn7.attributes.value_head_dim, 128);

  const evalDecode = (sequence) => aggregateCost({
    graph,
    config: normalized,
    parameterCount: summary.parameters_by_dtype,
    logicalParameterTotal: summary.parameters_total,
    storageBytes: summary.parameters_storage_bytes,
    phase: "decode",
    batch: 1,
    sequence,
  });
  const c2048 = evalDecode(2048);
  const c2051 = evalDecode(2051);
  const c2052 = evalDecode(2052);
  const c2053 = evalDecode(2053);
  assert.equal(c2048.computeComplete, true);
  assert.equal(c2048.memory.weightBytes, 566_654_500_960);
  assert.ok(c2051.totalMacs > c2048.totalMacs);
  // At 2052, all 9 CSA indexers activate (+wq_b, +weights_proj, +513-block scoring) while attention drops 3 tail tokens.
  assert.ok(c2052.totalMacs > c2051.totalMacs);
  // At 2053, indexer stays at 513 complete blocks while attention adds 1 tail token across 9 layers.
  assert.equal(c2053.totalMacs - c2052.totalMacs, 9 * 64 * (192 + 128));

  // KDA state (63 layers) + CSA MLA KV & index key cache (9 layers) + TP/EP projection.
  assert.equal(c2048.memory.kvBytesPerToken, 9 * ((512 + 64) * 2 + 128 * 1.03125));
  assert.equal(c2048.memory.stateBytesPerSequence, 63 * (64 * 128 * 128 * 4 + 3 * 64 * 128 * 3 * 2));
  const plan = { tp: 8, ep: 8, pp: 1, dp: 1 };
  assert.equal(projectPlan({ graph, accounting: c2048.memory.accounting, config: normalized, plan }).ok, true);
  assert.ok(planCommunicationBytes({ graph, config: normalized, plan, batch: 1, sequence: 2048, phase: "decode" }).totalBytes > 0);

  // Text-only branch of assembleBailingMoeV3.
  const textOnlyNorm = { ...normalized, hasVision: false, visionLayers: 0 };
  const textNet = assembleBailingMoeV3(resolveArchitecture(textOnlyNorm), textOnlyNorm);
  assert.ok(textNet.children.some((c) => c.id === "embed_tokens"));
  assert.ok(!textNet.children.some((c) => c.type === "vision-encoder"));
});
