import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { fetchBuiltinCatalogApi } from "../../api/client.js";
import { isCheckpointOnly } from "../../diagnostics.js";
import { buildStructureForPayload } from "../../hooks/useStructure.js";

const modelsDir = new URL("../../../../models/", import.meta.url);
const variants = [
  { modelId: "zai-org/GLM-5.4", tensorCount: 118_980, indexerDtype: "F8_E4M3", storageTotal: 777_461_679_106 },
  { modelId: "zai-org/GLM-5.4-BF16", tensorCount: 59_936, indexerDtype: "BF16", storageTotal: 753_985_860_610 },
  { modelId: "zai-org/GLM-5.4-FP8", tensorCount: 118_980, indexerDtype: "F8_E4M3", storageTotal: 754_031_713_714 },
];

test("GLM-5.4 built-ins load their pinned checkpoint skeletons without a runtime template", async (t) => {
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
  for (const { modelId, tensorCount, indexerDtype, storageTotal } of variants) {
    await t.test(modelId, async () => {
      const entry = catalog.models.find((candidate) => candidate.modelId === modelId);
      assert.ok(entry, `Missing catalog entry for ${modelId}`);
      assert.equal(entry.structureMode, "checkpoint-skeleton");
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
      assert.equal(source.strategy, "skeleton-truth-file");
      assert.equal(isCheckpointOnly(structure), true);
      assert.equal(source.diagnostics.total_tensors, tensorCount);
      assert.equal(summary.text_layers, 78);
      assert.equal(summary.vision_layers, 24);
      assert.equal(summary.parameters_total, 753_985_860_610);
      assert.equal(summary.parameters_storage_total, storageTotal);

      const nodesById = new Map(graph.nodes.map((node) => [node.canonical_id, node]));
      const indexer = nodesById.get("model.language_model.layers.26.self_attn.indexer.wq_b");
      assert.deepEqual(indexer?.weight_shapes?.weight, [4096, 2048]);
      assert.equal(indexer.attributes.weight_dtypes.weight, indexerDtype);
      for (const gate of ["loop_region_gate_1_0", "loop_region_gate_1_1"]) {
        assert.deepEqual(nodesById.get(gate)?.weight_shapes, { bias: [1], weight: [1, 6144] });
      }
      assert.deepEqual(nodesById.get("model.language_model.layers.78.enorm")?.weight_shapes?.weight, [6144]);
      assert.deepEqual(nodesById.get("model.visual.patch_embed.proj")?.weight_shapes?.weight, [1024, 3, 2, 14, 14]);
      assert.ok(graph.nodes.every((node) => node.value_source === "checkpoint" && node.type !== "operator"));
      assert.ok(graph.edges.every((edge) => edge.evidence === "module-order"));
    });
  }
  assert.ok(requests.every((path) => path.startsWith("/models/")));
});
