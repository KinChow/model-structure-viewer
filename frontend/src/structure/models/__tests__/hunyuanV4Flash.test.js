import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../../api/client.js";
import { aggregateCost, aggregateModelMemory } from "../../../cost/aggregate.js";
import { graphWeightCapacity, graphWeightLedger } from "../../../cost/memory.js";
import { projectPlan } from "../../../cost/parallel.js";
import { communicationCounter, planCommunicationBytes } from "../../../cost/comm.js";
import { buildStructureForPayload } from "../../../hooks/useStructure.js";
import { buildStructureFromConfig } from "../../buildStructure.js";
import { normalizeConfig } from "../../config/normalize.js";
import { attentionScheduleOf, indexerScheduleOf } from "../../layers/schedule.js";
import { resolveArchitecture } from "../../registry/resolveArchitecture.js";
import { assembleHunyuanV4Flash, normalizeHyEngram } from "../hunyuan_v4_flash.js";
import { hyVisionTowerModule } from "../hunyuan_v4_vision.js";
import { dflyDraftModule } from "../hunyuan_v4_dfly.js";

const modelsDir = new URL("../../../../../models/", import.meta.url);
const variants = [
  {
    modelId: "tencent/Hy4.1-flash",
    revision: "e08355106a4203e212bc512c809912a28d2509ff",
    logicalParams: 220_257_630_765,
    storageBytes: 440_533_691_524,
    hasOwnDflyHead: false,
  },
  {
    modelId: "tencent/Hy4.1-flash-INT4",
    revision: "511b3709fccd1889fbc2f5abb8b957fbdbaf1872",
    logicalParams: 220_628_826_669,
    storageBytes: 215_391_551_556,
    hasOwnDflyHead: true,
  },
];

test("Hy4.1-flash and Hy4.1-flash-INT4 build 12 DSA + 30 SWA (window 512), 0-based Engram, and DFly with exact mixed-quant reconciliation", async (t) => {
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.ok(url.startsWith("/models/"), url);
    const file = new URL(url.slice("/models/".length), modelsDir);
    return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response(null, { status: 404 });
  });

  const catalog = await fetchBuiltinCatalogApi();
  for (const { modelId, revision, logicalParams, storageBytes, hasOwnDflyHead } of variants) {
    await t.test(modelId, async () => {
      const entry = catalog.models.find((row) => row.modelId === modelId);
      assert.equal(entry?.revision, revision);
      assert.equal(entry.structureMode, "template");

      const structure = await buildStructureForPayload({ source: "builtin", builtin_entry: entry });
      const { graph, source, summary } = structure;
      assert.equal(source.config_commit, revision);
      assert.equal(source.checkpoint_truth_commit, revision);
      assert.equal(source.checkpoint_truth, "available");
      assert.equal(summary.text_layers, 42);
      assert.equal(summary.vision_layers, 27);
      assert.equal(summary.parameters_total, logicalParams);
      assert.equal(summary.parameters_storage_bytes, storageBytes);

      const normalized = normalizeConfig(structure.extra_config);
      const attn = attentionScheduleOf(normalized);
      const idx = indexerScheduleOf(normalized);
      assert.equal(attn.length, 42);
      assert.equal(attn.filter((k) => k === "qsa").length, 12);
      assert.equal(attn.filter((k) => k === "mla").length, 30);
      assert.equal(idx.filter((m) => m === "compute").length, 12);
      assert.equal(idx.filter((m) => m == null).length, 30);

      // Config 1-based Engram [2, 12, 22, 32] converts to 0-based [1, 11, 21, 31] only in Hy4.1.
      const hyNorm = normalizeHyEngram(normalized);
      assert.deepEqual(normalized.engramLayerIds, [2, 12, 22, 32]);
      assert.deepEqual(hyNorm.engramLayerIds, [1, 11, 21, 31]);
      const nodesById = new Map(graph.nodes.map((node) => [node.canonical_id, node]));
      for (const layerIdx of [1, 11, 21, 31]) {
        assert.ok(nodesById.get(`layers.${layerIdx}.engram`), `missing 0-based engram at layer ${layerIdx}`);
      }
      for (const wrongIdx of [2, 12, 22, 32]) {
        assert.ok(!nodesById.get(`layers.${wrongIdx}.engram`), `unexpected 1-based engram at layer ${wrongIdx}`);
      }

      // Separate 5-layer DFly draft branch with conditional private lm_head.
      const dfly = nodesById.get("dfly_layers");
      assert.equal(dfly?.type, "mtp");
      assert.equal(dfly?.repeat, 0);
      assert.equal(Boolean(nodesById.get("dfly_layers.lm_head")), hasOwnDflyHead);

      // Vision tower vit + perceive adapter.
      assert.ok(nodesById.get("vit.embeddings.patch_embedding"));
      assert.ok(nodesById.get("vit.perceive.proj.2"));

      // Declared graph elements match checkpoint logical elements within 0.01%,
      // and DFly draft weights are excluded from withoutMtp consistently with draftBytes.
      const template = buildStructureFromConfig(structure.extra_config, { modelId });
      const ledger = graphWeightLedger(template.graph);
      assert.ok(Math.abs(ledger.withMtp.elements / logicalParams - 1) < 1e-4);
      assert.ok(ledger.withMtp.elements > ledger.withoutMtp.elements, "DFly draft must be excluded from backbone withoutMtp");
      assert.ok(ledger.draftBytes > 0);

      // Config-only weight estimate matches true storage within 0.1% (including INT4 mixed precision).
      const configOnlyMem = aggregateModelMemory({ graph: template.graph, config: normalized });
      assert.ok(Math.abs(configOnlyMem.memory.weightBytes / storageBytes - 1) < 1e-3,
        `${modelId}: config-only ${configOnlyMem.memory.weightBytes} vs header ${storageBytes}`);

      // Parent vs leaf metadata consistency on SWA layer 2 (64 heads, head_dim=256).
      const attn2 = nodesById.get("layers.2.self_attn");
      const sdpa2 = nodesById.get("layers.2.self_attn.sdpa");
      assert.equal(attn2.attributes.num_attention_heads, 64);
      assert.equal(attn2.attributes.head_dim, 256);
      assert.equal(sdpa2.attributes.num_attention_heads, 64);
      assert.equal(sdpa2.attributes.head_dim, 256);

      // Sliding window (512) boundary & bounded SWA KV accounting.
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
      const c511 = evalDecode(511);
      const c512 = evalDecode(512);
      const c513 = evalDecode(513);
      assert.equal(c512.computeComplete, true);
      assert.equal(c512.memory.weightBytes, storageBytes);
      // 30 SWA layers * 512 window * 576 elements * 2 B.
      assert.equal(c512.memory.boundedKvBytes, 30 * 512 * 576 * 2);
      // At 512->513, 30 SWA layers (64 heads * (256+256)) cap at 512 while 12 DSA compressed indexers add 1 pooled key (12*16*128).
      assert.equal(
        (c512.totalMacs - c511.totalMacs) - (c513.totalMacs - c512.totalMacs),
        30 * 64 * 512 - 12 * 16 * 128,
      );

      // Disabled DFly draft subtree must produce ZERO MACs and ZERO communication across ALL descendants.
      const dflyRows = c512.nodes.filter((r) => r.node.id.startsWith("dfly_layers."));
      assert.ok(dflyRows.length > 0);
      assert.equal(dflyRows.filter((r) => r.compute_macs > 0).length, 0, "all disabled DFly descendants must have 0 MACs");
      const plan = { tp: 8, ep: 8, pp: 1, dp: 1 };
      const dflyComm = planCommunicationBytes({ nodeCosts: dflyRows, graph, config: normalized, plan, batch: 1, tokens: 1, phase: "decode" });
      assert.equal(dflyComm.totalBytes, 0);
      assert.equal(dflyComm.totalOps, 0);

      // EP dispatch communication uses latent width 1536 (49,152 B), not global hidden 3072 (98,304 B).
      const dispatchNode = c512.nodes.find((r) => r.node.attributes.communication_role === "ep_dispatch")?.node;
      assert.equal(communicationCounter(normalized, plan, { tokens: 1, batch: 1 })(dispatchNode), 1536 * 16 * 2);

      // TP/EP projection: mixed-precision INT4 per-card expert weight matches ~9.58 GB (not 18.13 GB).
      const projected = projectPlan({ graph, accounting: c512.memory.accounting, config: normalized, plan });
      assert.equal(projected.ok, true);
      if (modelId.endsWith("INT4")) {
        assert.ok(Math.abs(projected.stages[0].expertWeightAverageBytes - 9_576_382_464) / 9_576_382_464 < 0.002);
        // Authoritative header with mtp_tensor_count=0 omits dfly_layers.
        const noDraft = buildStructureFromConfig(structure.extra_config, {
          modelId,
          truth: { status: "available", mtp_tensor_count: 0, parameterTotal: 50, parameterCount: { BF16: 50 } },
          checkpointTruthStatus: "available",
        });
        assert.equal(noDraft.graph.nodes.some((n) => n.canonical_id === "dfly_layers"), false);
        // Missing logical parameter total under what-if override returns unknown (null) instead of fabricating.
        const unknownWhatIf = aggregateModelMemory({
          graph, config: normalized, parameterCount: summary.parameters_by_dtype,
          logicalParameterTotal: null, storageBytes, weightBytesPerParameter: 2,
        });
        assert.equal(unknownWhatIf.weightSource, "unknown");
        assert.equal(unknownWhatIf.memory.weightBytes, null);
      }
      assert.ok(planCommunicationBytes({ graph, config: normalized, plan, batch: 1, sequence: 512, phase: "decode" }).totalBytes > 0);
    });
  }

  // Edge branches: invalid engram ids, text-only assembly, no-DFly branch, direct helper exports.
  const edgeNorm = normalizeHyEngram({ engramLayerIds: [0, -1, "bad", 2], engramLayerHeadVocabSizes: { "2": [[10, "x"]] } });
  assert.deepEqual(edgeNorm.engramLayerIds, [1]);
  assert.deepEqual(edgeNorm.engramNumEmbeddings, [10]);
  assert.deepEqual(normalizeHyEngram({}).engramLayerIds, []);
  assert.equal(dflyDraftModule({ dflyNumHiddenLayers: 0 }), null);
  assert.equal(dflyDraftModule({ dflyNumHiddenLayers: 5, checkpointMtpTensorCount: 0 }), null);

  const rawBase = JSON.parse(fs.readFileSync(new URL("tencent/Hy4.1-flash/config.json", modelsDir), "utf8"));
  const baseNorm = normalizeConfig(rawBase);
  assert.equal(hyVisionTowerModule(baseNorm).id, "vit");
  const textOnly = { ...baseNorm, hasVision: false, visionLayers: 0, dflyNumHiddenLayers: 0 };
  const textNet = assembleHunyuanV4Flash(resolveArchitecture(textOnly), textOnly);
  assert.ok(textNet.children.some((c) => c.id === "embed_tokens"));
  assert.ok(!textNet.children.some((c) => c.id === "vit"));
  assert.ok(!textNet.children.some((c) => c.id === "dfly_layers"));

  // DeepSeek-V4.1 still preserves its 0-based engram_layer_ids unchanged.
  const dsv41Config = JSON.parse(fs.readFileSync(new URL("deepseek-ai/DeepSeek-V4.1-Flash/config.json", modelsDir), "utf8"));
  const dsv41Norm = normalizeConfig(dsv41Config);
  const dsv41Struct = buildStructureFromConfig(dsv41Config, { modelId: "deepseek-ai/DeepSeek-V4.1-Flash" });
  for (const idx of dsv41Norm.engramLayerIds) {
    assert.ok(dsv41Struct.graph.nodes.some((n) => n.canonical_id.endsWith(`.${idx}.engram`)));
  }
});
