import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { createModelArtifacts } from "../../model/modelArtifacts.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { PUBLIC_CHIPS } from "../chips/public.js";
import { aggregateNodeCosts } from "../compute.js";
import { graphWeightLedger } from "../weightLedger.js";
import { classifyRoofline, stageTimingSummary } from "../roofline.js";
import { evaluateDeploymentFit } from "../deploymentFit.js";
import { pdKvTransferBytes, resolveCommunicationChunks } from "../comm.js";
import { projectPdFit, projectPlan } from "../planProjection.js";
import { analyzeModel } from "../analyzeModel.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const A100 = PUBLIC_CHIPS.find((c) => c.id === "nvidia-a100-80gb-sxm");

function readModelConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

test("compute.js, weightLedger.js, roofline.js, and deploymentFit.js edge branches", () => {
  // aggregateNodeCosts with dot-path fallback (no graph.nodes) & explicit parentId & missing parent
  const agg = aggregateNodeCosts([
    { path: "root", node: { id: "root" }, compute_macs: 0 },
    { path: "root.a", node: { id: "root.a" }, compute_macs: 10, weightBytes: 20 },
    { path: "root.a.leaf", parentId: "root.a", node: { id: "root.a.leaf" }, compute_macs: 5, weightBytes: undefined },
    { path: "orphan.node", parentId: "missing_parent", node: { id: "orphan.node" }, compute_macs: 1 },
  ], null);
  assert.equal(agg.find((r) => r.path === "root").aggregate_macs, 15);

  // weightLedger.js: LRU cache eviction (> 4 precision/quant entries) + invalid weight_shapes + headerElements <= 0
  const tinyGraph = {
    root_id: "r",
    nodes: [
      { id: "r", parent_id: null, type: "model" },
      {
        id: "r.l",
        parent_id: "r",
        type: "linear",
        weight_shapes: { empty: [], neg: [-1, 4], ok: [4, 4] },
        attributes: { weightMatrices: [{ in: 4, out: 4 }] },
      },
    ],
  };
  for (const precision of ["bf16", "fp16", "fp8", "int8", "int4", "fp32"]) {
    const ledger = graphWeightLedger(tinyGraph, { targetPrecision: precision });
    assert.ok(ledger);
  }
  const ledgerBadHeader = graphWeightLedger(tinyGraph, { headerBytes: 100, headerElements: 0 });
  assert.ok(ledgerBadHeader);

  // roofline.js: flat action fields (no nested .bytes) + stageTimingSummary edge cases
  const flatRl = classifyRoofline({
    actions: { matrix: 1e9, vector: 0, sfu: 0, weights: 1e6, actIn: 1e5, actOut: 1e5, kvRead: 0, indexRead: 0 },
  }, A100);
  assert.ok(flatRl.bound);
  assert.equal(stageTimingSummary(null), null);
  assert.ok(stageTimingSummary(flatRl));

  // deploymentFit.js: chip capacity fallback, invalid nodes/gpusPerNode, missing plan
  const fitChipFallback = evaluateDeploymentFit({
    mode: "centralized",
    chip: A100,
    config: { layers: 4, attentionHeads: 8, kvHeads: 8, hiddenSize: 128 },
    nodes: NaN,
    gpusPerNode: NaN,
    weightBytes: 1e9,
  });
  assert.equal(fitChipFallback.active.availableGpus, 0);
});

test("comm.js, planProjection.js, and analyzeModel.js edge branches", () => {
  // resolveCommunicationChunks with invalid/zero tokens
  assert.equal(resolveCommunicationChunks({ tokens: 0, phase: "prefill", chunked: true }).numChunks, 1);
  assert.equal(resolveCommunicationChunks({ tokens: -5, phase: "prefill", chunked: false }).numChunks, 1);

  // pdKvTransferBytes: invalid plan, attn-mode-mismatch, inter/intra link combinations
  const badPd = pdKvTransferBytes({
    totalKvBytes: 1e6,
    config: { layers: 4, attentionHeads: 8, kvHeads: 4 },
    pdPlan: { prefill_plan: { tp: 0, pp: 1 }, decode_plan: { tp: 1, pp: 1 } },
    prefillChip: A100,
    decodeChip: A100,
  });
  assert.equal(badPd.ok, false);

  const attnMismatch = pdKvTransferBytes({
    totalKvBytes: 1e6,
    totalStateBytes: 1e5,
    config: { layers: 4, attentionHeads: 8, kvHeads: 4, hiddenSize: 128 },
    pdPlan: { prefill_plan: { tp: 2, pp: 1, attnMode: "tp" }, decode_plan: { tp: 2, pp: 1, attnMode: "dp" } },
    prefillChip: { interconnect: { intra_node: { bandwidth: 600e9 }, inter_node: { bandwidth: 100e9 } } },
    decodeChip: { interconnect: { intra_node: { bandwidth: 400e9 }, inter_node: { bandwidth: 50e9 } } },
    interNode: false,
  });
  assert.equal(attnMismatch.ok, true);
  assert.ok(attnMismatch.repackReasons.includes("attn-mode-mismatch"));

  const oneSidedLink = pdKvTransferBytes({
    totalKvBytes: 1e6,
    config: { layers: 4, attentionHeads: 8, kvHeads: 4 },
    pdPlan: { prefill_plan: { tp: 1, pp: 1 }, decode_plan: { tp: 1, pp: 1 } },
    prefillChip: { interconnect: { inter_node: { bandwidth: 100e9 } } },
    decodeChip: {},
    interNode: false,
  });
  assert.equal(oneSidedLink.ok, true);

  // projectPlan cache eviction (> MAX_PROJECTION_CACHE_PER_LEDGER = 16) + null weightBytes + projectPdFit without chip capacity
  const cfg = readModelConfig("Qwen/Qwen3.5-0.8B");
  const struct = buildStructureFromArtifacts(createModelArtifacts({ config: cfg, modelId: "Qwen/Qwen3.5-0.8B" }));
  const norm = { layers: 24, attentionHeads: 8, kvHeads: 2, hiddenSize: 1024 };
  for (let i = 1; i <= 20; i += 1) {
    const p = projectPlan({
      graph: struct.graph,
      weightBytes: 1e9,
      kvBytes: 1e6,
      stateBytes: 1e5,
      config: norm,
      plan: { tp: 1, pp: 1, dp: i },
    });
    assert.equal(p.ok, true);
  }
  const nullW = projectPlan({ weightBytes: null, kvBytes: null, stateBytes: null, config: norm, plan: { tp: 1, pp: 2 } });
  assert.equal(nullW.ok, true);
  assert.equal(nullW.stages[0].weightBytes, null);

  const pdFitNoChip = projectPdFit({
    graph: struct.graph,
    config: norm,
    pdPlan: { prefill_plan: { tp: 1, pp: 1 }, decode_plan: { tp: 1, pp: 1 } },
    prefillChip: null,
    decodeChip: null,
  });
  assert.equal(pdFitNoChip.ok, true);
  assert.equal(pdFitNoChip.prefill.capacityBytes, null);

  // analyzeModel with null machine & visible=false
  const noMachine = analyzeModel({ structure: struct, machine: null, visible: false, phase: "unknown_phase" });
  assert.equal(noMachine.roofline, null);
  assert.equal(noMachine.stageRoofline.length, 0);
});
