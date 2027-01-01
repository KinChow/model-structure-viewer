import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { normalizeConfig } from "../../structure/config/normalize.js";
import { countsForNode } from "../../structure/operators/formulas/extractor.js";
import { completeBlockPrefix } from "../../structure/operators/formulas/counts.js";
import { computeNodeCosts } from "../compute.js";
import { aggregateModelMemory } from "../aggregate.js";
import { evaluateDeploymentFit, maxContextForStages, projectNodePlan, projectPlan, projectPdFit, planFitsCard } from "../parallel.js";
import { bindTruthToGraph } from "../../structure/truth/graphTruth.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { computeWorkspaceCostAnalysis } from "../../hooks/useWorkspaceCost.js";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../nodeLens.js";

function read(id, name = "config") {
  return JSON.parse(readFileSync(new URL("../../../../models/" + id + "/" + name + ".json", import.meta.url)));
}

test("expert ranks must exist and fit the most loaded device in both deployments", () => {
  const id = "Qwen/Qwen3.5-35B-A3B";
  const raw = read(id);
  const config = normalizeConfig(raw);
  const { graph } = buildStructureFromConfig(raw, { modelId: id });
  const accounting = aggregateModelMemory({ graph, config, sequence: 2048 }).memory.accounting;
  const args = { graph, config, accounting, availableGpus: 8, capacityBytes: 1e12 };
  for (const tp of [1, 8]) {
    const fit = evaluateDeploymentFit({ ...args, plan: { tp, ep: 8 } });
    assert.equal(fit.active.planValid, tp === 8);
    assert.equal(fit.active.deploymentFit, tp === 8);
  }
  const plan = { tp: 1, dp: 3, ep: 3, attnMode: "dp" };
  const projection = projectPlan({ graph, config, accounting, plan });
  const chip = { memory_bytes: 28077000000 };
  assert.ok(projection.stages[0].totalBytes < chip.memory_bytes);
  assert.equal(planFitsCard(projection, chip.memory_bytes), false);
  const pd = projectPdFit({ graph, config, prefillAccounting: accounting, decodeAccounting: accounting,
    pdPlan: { prefill_plan: plan, decode_plan: plan }, prefillChip: chip, decodeChip: chip });
  assert.equal(pd.prefill.fit, false);
  assert.equal(pd.decode.fit, false);
  assert.equal(maxContextForStages([{ weightBytes: null, kvBytes: 10 }], { capacityBytes: 100 }), null);
});

test("Hy INT4 node weights reconcile and BF16 experts use logical matrix sizes", () => {
  const modelId = "tencent/Hy4.1-flash-INT4";
  const structure = buildStructureFromConfig(read(modelId), { modelId, truth: read(modelId, "header-truth") });
  const args = { structure, machine: PUBLIC_CHIPS[0], phase: "decode" };
  const actual = computeWorkspaceCostAnalysis(args);
  const { rows } = prepareNodeLensRows(structure, { ...actual.load, config: actual.config, nodeCosts: actual.nodeCosts, phase: "decode" });
  assert.ok(Math.abs(rows[0].aggregate_weightBytes - 215391551556) < 1);
  assert.ok(actual.cost.actions.weights < actual.cost.memory.weightBytes);
  assert.ok(Math.abs(actual.roofline.bytesMoved - actual.cost.actions.actIn - actual.cost.actions.actOut - actual.cost.actions.weights) < 1);
  const bf16 = computeWorkspaceCostAnalysis({ ...args, weightMode: "2", plans: { decode: { tp: 8, ep: 8 } } });
  // Reference from the 82 packed expert tensors, with a tolerance for template estimates.
  assert.ok(Math.abs(bf16.projected.stages[0].expertWeightAverageBytes / 37144756224 - 1) < 0.001);
});

test("graph identity, binding units, disabled execution, and ambiguous placement", () => {
  const root = { id: "root", parent_id: null, type: "model", attributes: {} };
  const leaf = { id: "root.0", parent_id: "root", type: "operator", canonical_id: "x", module_id: "other",
    attributes: { weightMatrices: [{ class: "tp", out: 10, in: 5 }] } };
  const graph = { root_id: "root", nodes: [root, leaf, { ...leaf, id: "root.1", canonical_id: "y", module_id: "y" }] };
  assert.equal(projectNodePlan({ graph }).stages[0].weightBytes, 200);
  const draft = { ...leaf, type: "mtp", repeat: 0, canonical_id: "mtp", module_id: "mtp", attributes: {} };
  const child = { ...leaf, id: "root.0.0", parent_id: draft.id, canonical_id: "mtp.x", module_id: "mtp.x", attributes: { operator_id: "unregistered" } };
  const disabled = { root_id: "root", nodes: [root, draft, child] };
  assert.equal(computeNodeCosts(disabled, {}).at(-1).compute_macs, 0);
  const truth = { ...child, params: 20, weight_shapes: { weight: [4, 4], bias: [4] }, tensor_names: ["mtp.x.weight", "mtp.x.bias"], dtype: "BF16" };
  const { diagnostics } = bindTruthToGraph(disabled, { nodes: [root, draft, truth] });
  assert.equal(diagnostics.graph_bound_modules, 1);
  assert.equal(diagnostics.graph_bound_tensors, 2);
  const uncertain = { ok: true, stages: [{ totalBytes: 100, placementUncertainty: 75 }] };
  assert.equal(planFitsCard(uncertain, 150), null);
  assert.equal(planFitsCard(uncertain, 176), true);
});

test("index queries respect batch and previously cached tokens", () => {
  for (const n of [0, 1, 3, 4, 5, 2048, 2049]) {
    let pairs = 0;
    for (let i = 1; i <= n; i++) pairs += Math.floor(i / 4);
    assert.equal(completeBlockPrefix(n, 4), pairs);
  }
  for (const [modelId, operator] of [
    ["MiniMaxAI/MiniMax-M3", "minimax_sparse_indexer"],
    ["Qwen/Qwen4-35B-A3B", "qsa_indexer"],
    ["inclusionAI/Ling-3.3-flash", "dsa_kpool_indexer"],
  ]) {
    const raw = read(modelId);
    const config = normalizeConfig(raw);
    const node = buildStructureFromConfig(raw, { modelId }).graph.nodes.find(n => n.attributes.operator_id === operator);
    const count = (batch, sequence, prefixTokens = 0) => countsForNode(node, { path: node.canonical_id, config,
      options: { phase: "prefill", batch, sequence, prefixTokens }, bytesPerElement: 2 });
    for (const b of [1, 2, 4]) {
      const whole = count(b, 8192);
      assert.equal(whole.matrix, count(b, 4096).matrix + count(b, 4096, 4096).matrix);
      assert.equal(whole.matrix, b * count(1, 8192).matrix);
      if (operator === "minimax_sparse_indexer") {
        assert.equal(whole.matrix, b * 4 * 128 * 8192 * 8193 / 2);
        assert.equal(whole.bytes.indexRead, b * 8192 * 128 * 2);
      }
    }
  }
});

test("unknown packed logical size stays unknown from target precision to the root lens", () => {
  const modelId = "Qwen/Qwen3.5-35B-A3B";
  const model = buildStructureFromConfig(read(modelId), { modelId });
  const structure = {
    ...model,
    summary: { ...model.summary, parameters_total: null, parameters_by_dtype: { I32: 123 }, parameters_storage_bytes: 492 },
    source: { ...model.source, checkpoint_truth: "available" },
  };
  const machine = PUBLIC_CHIPS[0];
  const result = computeWorkspaceCostAnalysis({ structure, machine, phase: "decode", weightMode: "2" });
  const lens = prepareNodeLensRows(structure, { ...result.load, config: result.config, nodeCosts: result.nodeCosts, phase: "decode" });
  assert.equal(result.cost.memory.weightBytes, null);
  assert.equal(result.cost.actions.weights, null);
  assert.equal(lens.rows[0].aggregate_weightBytes, null);
  const root = classifyNodeLensForChip(lens, machine).nodes[lens.rows[0].path];
  assert.equal(root.metrics.vramBytes, null);
  assert.equal(root.metrics.memorySeconds, null);
});
