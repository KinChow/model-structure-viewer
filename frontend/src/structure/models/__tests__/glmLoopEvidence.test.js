import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../../api/client.js";
import { aggregateCost } from "../../../cost/aggregate.js";
import { planCommunicationBytes } from "../../../cost/comm.js";
import { graphWeightCapacity } from "../../../cost/memory.js";
import { projectPlan } from "../../../cost/parallel.js";
import { isCheckpointOnly } from "../../../diagnostics.js";
import { buildStructureForPayload } from "../../../hooks/useStructure.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { normalizeConfig } from "../../config/normalize.js";
import { attentionScheduleOf, indexerScheduleOf } from "../../layers/schedule.js";
import { assembleGlmLoop } from "../glm_loop.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";

const modelsDir = new URL("../../../../../models/", import.meta.url);
const variants = [
  {
    modelId: "zai-org/GLM-5.4",
    tensorCount: 118_980,
    indexerDtype: "F8_E4M3",
    storageTotal: 777_461_679_106,
    weightBytes: 780_221_386_756,
  },
  {
    modelId: "zai-org/GLM-5.4-BF16",
    tensorCount: 59_936,
    indexerDtype: "BF16",
    storageTotal: 753_985_860_610,
    weightBytes: 1_507_971_760_132,
  },
  {
    modelId: "zai-org/GLM-5.4-FP8",
    tensorCount: 118_980,
    indexerDtype: "F8_E4M3",
    storageTotal: 754_031_713_714,
    weightBytes: 756_928_980_676,
  },
];

test("GLM-5.4 built-ins build Loop Transformer (78 unique layers, 106 executions) with two-bank KV and zero duplicate weights", async (t) => {
  const requests = [];
  t.mock.method(globalThis, "fetch", async (path) => {
    requests.push(path);
    assert.ok(path.startsWith("/models/"), `Unexpected remote request: ${path}`);
    try {
      return new Response(await readFile(new URL(path.slice("/models/".length), modelsDir)));
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return new Response(null, { status: 404 });
    }
  });

  const catalog = await fetchBuiltinCatalogApi();
  for (const { modelId, tensorCount, indexerDtype, storageTotal, weightBytes } of variants) {
    await t.test(modelId, async () => {
      const entry = catalog.models.find((candidate) => candidate.modelId === modelId);
      assert.ok(entry, `Missing catalog entry for ${modelId}`);
      assert.equal(entry.structureMode, "template");
      assert.match(entry.revision, /^[a-f0-9]{40}$/);

      const structure = await buildStructureForPayload({
        source: "builtin",
        builtin_entry: entry,
        model_id: modelId,
      });
      const { graph, source, summary } = structure;
      assert.equal(source.config_commit, entry.revision);
      assert.equal(source.checkpoint_truth_commit, entry.revision);
      assert.equal(source.checkpoint_truth, "available");
      assert.equal(source.checkpoint_truth_endpoint, "built-in");
      assert.equal(source.strategy, "template+truth-file");
      assert.equal(isCheckpointOnly(structure), false);
      assert.equal(source.diagnostics.total_tensors, tensorCount);
      assert.equal(source.diagnostics.ambiguous_truth_matches?.length, 0);
      assert.equal(summary.text_layers, 78);
      assert.equal(summary.vision_layers, 24);
      assert.equal(summary.parameters_total, 753_985_860_610);
      assert.equal(summary.parameters_storage_total, storageTotal);

      const normalized = normalizeConfig(structure.extra_config);
      const attn = attentionScheduleOf(normalized);
      const idx = indexerScheduleOf(normalized);
      assert.equal(attn.filter((k) => k === "qsa").length, 78);
      assert.equal(idx.filter((m) => m === "compute").length, 21);
      assert.equal(idx.filter((m) => m === "reuse").length, 57);

      const nodesById = new Map(graph.nodes.map((node) => [node.canonical_id, node]));
      const decoder = nodesById.get("layers");
      assert.equal(decoder?.attributes?.unique_physical_layers, 78);
      assert.equal(decoder?.attributes?.executed_layers, 106);

      // Unique canonical ids across the entire forward template DAG; no duplicate weights in Cycle 2.
      const templateNodes = graph.nodes.filter((n) => !n.id.startsWith(`${nodesById.get("checkpoint_gaps")?.id ?? "__none__"}`));
      assert.equal(new Set(templateNodes.map((n) => n.canonical_id)).size, templateNodes.length);
      const cycle2Groups = graph.nodes.filter((n) => n.type === "layer-group" && n.attributes?.loop_cycle === 1);
      assert.equal(cycle2Groups.reduce((sum, n) => sum + (n.repeat || 1), 0), 28);
      assert.ok(cycle2Groups.every((n) => n.attributes.weight_resident === false && n.attributes.weight_source_path?.startsWith("layers.")));
      // Cycle 2 has zero DSA indexers (reuses Cycle 1) and explicit Bank 2 local SWA + merge.
      const cycle2Indexers = graph.nodes.filter((n) => n.canonical_id.startsWith("layers_cycle1.") && n.attributes?.operator_id === "dsa_indexer");
      assert.equal(cycle2Indexers.length, 0);
      assert.ok(nodesById.get("layers_cycle1.26.self_attn.index_reuse"));
      assert.ok(nodesById.get("layers_cycle1.26.self_attn.local_swa_attention"));
      assert.ok(nodesById.get("layers_cycle1.26.self_attn.bank_merge"));
      // Cross-cycle edges exist for index-reuse and kv-reuse.
      assert.ok(graph.edges.some((e) => e.source_canonical_id === "layers.26.self_attn.indexer" && e.target_canonical_id === "layers_cycle1.26.self_attn.index_reuse" && e.relation === "index-reuse"));
      assert.ok(graph.edges.some((e) => e.source_canonical_id === "layers.26.self_attn.sparse_attention" && e.target_canonical_id === "layers_cycle1.26.self_attn.sparse_attention" && e.relation === "kv-reuse"));

      // Pinned truth binds directly onto physical Cycle 1, region gates, MTP tail, and vision tower.
      const indexer = nodesById.get("layers.26.self_attn.indexer.wq_b");
      assert.deepEqual(indexer?.weight_shapes?.weight, [4096, 2048]);
      assert.equal(indexer.attributes.weight_dtypes.weight, indexerDtype);
      for (const gate of ["loop_region_gate_1_0", "loop_region_gate_1_1"]) {
        assert.deepEqual(nodesById.get(gate)?.weight_shapes, { bias: [1], weight: [1, 6144] });
      }
      assert.deepEqual(nodesById.get("mtp.enorm")?.weight_shapes?.weight, [6144]);
      assert.deepEqual(nodesById.get("visual.patch_embed.proj")?.weight_shapes?.weight, [1024, 3, 2, 14, 14]);

      // Weight ledger counts 78 physical layers + MTP + vision + gates once (zero Cycle 2 double count).
      const cap = graphWeightCapacity(graph);
      assert.ok(cap.bytes > 0);

      // Boundaries: 127/128/129 (Bank 2 local SWA) and 2047/2048/2049 (Bank 1 global sparse + 21 indexers).
      const evalDecode = (sequence, frameworkProfile = "neutral") => aggregateCost({
        graph,
        config: normalized,
        parameterCount: summary.parameters_by_dtype,
        logicalParameterTotal: summary.parameters_total,
        phase: "decode",
        batch: 1,
        sequence,
        frameworkProfile,
      });
      const d127 = evalDecode(127);
      const d128 = evalDecode(128);
      const d129 = evalDecode(129);
      const d2047 = evalDecode(2047);
      const d2048 = evalDecode(2048);
      const d2049 = evalDecode(2049);
      assert.equal(d128.computeComplete, true);
      assert.equal(d128.memory.weightBytes, weightBytes);
      // 78 main + 1 MTP MLA KV (576*2) + 21 main + 1 MTP index keys (128*1.03125).
      assert.equal(d128.memory.kvBytesPerToken, 79 * 576 * 2 + 22 * 128 * 1.03125);
      // Bank 2 bounded SWA cache: 28 loop layers * 128 window * 576 * 2 B.
      assert.equal(d128.memory.boundedKvBytes, 28 * 128 * 576 * 2);
      // Local SWA caps at 128 (drop of 28 * 64 * 512 = 917,504 MACs).
      assert.equal((d128.totalMacs - d127.totalMacs) - (d129.totalMacs - d128.totalMacs), 28 * 64 * 512);
      // Global sparse caps at 2048; beyond 2048 only 21 Cycle 1 indexers grow (21 * 32 * 128 = 86,016 MACs).
      assert.equal(d2049.totalMacs - d2048.totalMacs, 21 * 32 * 128);
      // Framework profile explicitly records engine vs algorithmic SWA cache rule.
      const vllmCost = evalDecode(128, "vllm");
      assert.ok(vllmCost.memory.accounting.evidence.profileRules.includes("vllm-loop-two-bank-paged-swa-cache"));
      assert.ok(vllmCost.memory.accounting.evidence.unknownFields.includes("loopCycleBackendPageHeadroom"));

      // TP/EP projection & communication verify 106-execution comms, exact PP hops, and non-duplicated weights.
      const plan = { tp: 8, ep: 8, pp: 1, dp: 1 };
      const projection = projectPlan({ graph, accounting: d128.memory.accounting, config: normalized, plan });
      assert.equal(projection.ok, true);
      assert.ok(projection.stages[0].weightBytes < weightBytes);
      const comm = planCommunicationBytes({ graph, config: normalized, plan, batch: 1, sequence: 128, phase: "decode" });
      assert.ok(comm.totalBytes > 0);
      assert.ok(comm.totalOps >= 106);

      // Loop execution order crosses PP stage boundaries multiple times (0->1->0->1 at PP=2).
      for (const [pp, expectedHops] of [[1, 0], [2, 3], [3, 4], [4, 5]]) {
        const ppComm = planCommunicationBytes({
          graph, config: normalized, plan: { tp: 1, ep: 1, dp: 1, pp }, batch: 1, tokens: 1, phase: "decode",
        });
        assert.equal(ppComm.ppOps, expectedHops, `${modelId} PP=${pp} hops`);
        assert.equal(ppComm.ppBytes, expectedHops * normalized.hiddenSize * 2, `${modelId} PP=${pp} bytes`);
      }

      // Loop region gate and two-bank LSE merge account for SFU and full-hidden output traffic.
      const gateRow = d128.nodes.find((r) => r.node.id === "loop_region_gate_1_0");
      assert.equal(gateRow.actions.sfu, 2);
      assert.equal(gateRow.actions.bytes.actOut, normalized.hiddenSize * 2);
      const mergeRow = d128.nodes.find((r) => r.node.id === "layers_cycle1.26.self_attn.bank_merge");
      assert.equal(mergeRow.node.attributes.operator_id, "lse_merge");
      assert.ok(mergeRow.actions.sfu > 0);

      // Diagnostic checkpoint_gaps must not add forward MACs vs template-only graph.
      const tpl = buildStructureFromConfig(structure.extra_config, { modelId });
      const tplDecode = aggregateCost({ graph: tpl.graph, config: normalized, phase: "decode", batch: 1, sequence: 2048 });
      assert.equal(d2048.totalMacs, tplDecode.totalMacs);

      // Text-only & no-draft branches of assembleGlmLoop.
      if (modelId === "zai-org/GLM-5.4") {
        const textOnly = { ...normalized, hasVision: false, visionLayers: 0, mtpModules: 0 };
        const textNet = assembleGlmLoop(resolveArchitecture(textOnly), textOnly);
        assert.ok(textNet.children.some((c) => c.id === "embed_tokens"));
        assert.ok(!textNet.children.some((c) => c.id === "mtp"));
        const badCycles = structuredClone(structure.extra_config);
        badCycles.text_config.loop_cycles = 1.5;
        assert.throws(() => buildStructureFromConfig(badCycles), RangeError);
        const badCoda = structuredClone(structure.extra_config);
        badCoda.text_config.loop_coda_layers = 23;
        assert.throws(() => buildStructureFromConfig(badCoda), RangeError);
      }
    });
  }
  assert.ok(requests.every((path) => path.startsWith("/models/")));
});
