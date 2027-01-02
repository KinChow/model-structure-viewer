import assert from "node:assert/strict";
import test from "node:test";

import { loadModelArtifacts } from "../loadModelArtifacts.js";
import { isAuthoritativeCheckpointTruth, materializeModelStructure } from "../../structure/materializers/modelStructure.js";
import { bindSourceRefToGraph, canonicalSourceRefPath, displaySourceRef } from "../../structure/source_ref/bindSourceRef.js";
import { MODULES } from "../../structure/operators/formulas/modules.js";
import {
  buildDeploymentSummaryText,
  buildScenarioPaneLabel,
} from "../../components/workspaceViewModel.js";
import { actionsByFormulaGroup, costByFormulaGroup } from "../../cost/groupActions.js";
import { stageSharesForScope } from "../../cost/stagePlacement.js";
import { computeNodeCosts } from "../../cost/compute.js";

test("loadModelArtifacts: local directory error/status paths, invalid source, deferred truth, and auto fallback", async () => {
  await assert.rejects(() => loadModelArtifacts({ source: "local" }));
  await assert.rejects(() => loadModelArtifacts({ source: "unknown-source" }));

  // Local directory without config.json
  await assert.rejects(() => loadModelArtifacts({
    source: "config",
    files: [{ name: "readme.md", webkitRelativePath: "dir/readme.md", text: async () => "hi" }],
  }));

  // Local directory with malformed config.json
  await assert.rejects(() => loadModelArtifacts({
    source: "config",
    files: [{ name: "config.json", webkitRelativePath: "dir/config.json", text: async () => "{bad-json" }],
  }));

  // Local directory with valid config.json and NO safetensors files -> NOT_REQUESTED
  const validConfigText = JSON.stringify({ model_type: "qwen3", architectures: ["Qwen3ForCausalLM"], hidden_size: 64, num_hidden_layers: 1, num_attention_heads: 2, num_key_value_heads: 2, intermediate_size: 128, vocab_size: 100 });
  const localNoSt = await loadModelArtifacts({
    source: "config",
    files: [{ name: "config.json", webkitRelativePath: "dir/config.json", text: async () => validConfigText }],
  });
  assert.equal(localNoSt.checkpointTruth, null);
  assert.equal(localNoSt.checkpointTruthStatus, "not-requested");

  // Local directory with corrupt safetensors file (triggers unavailable/partial branch)
  const badStFile = {
    name: "model.safetensors",
    webkitRelativePath: "dir/model.safetensors",
    size: 4,
    slice: () => new Blob([new Uint8Array([1, 2, 3, 4])]),
  };
  const localBadSt = await loadModelArtifacts({
    source: "config",
    files: [
      { name: "config.json", webkitRelativePath: "dir/config.json", text: async () => validConfigText },
      badStFile,
    ],
  });
  assert.equal(localBadSt.checkpointTruth, null);
  assert.ok(localBadSt.checkpointTruthStatus === "unavailable" || localBadSt.checkpointTruthStatus === "empty");

  // Builtin with deferCheckpointTruth=true
  const deferred = await loadModelArtifacts(
    { source: "builtin", model_id: "org/m" },
    {
      fetchBuiltinConfig: async () => ({ config: JSON.parse(validConfigText), revision: "r1" }),
      fetchBuiltinHeaderTruth: async () => null,
      fetchBuiltinSkeletonTruth: async () => null,
      fetchBuiltinSourceRef: async () => null,
      deferCheckpointTruth: true,
    },
  );
  assert.ok(deferred.deferredTruth);

  // source="auto" falls back from builtin error to hf
  const autoFallback = await loadModelArtifacts(
    { source: "auto", model_id: "org/m", endpoint: "huggingface" },
    {
      fetchBuiltinConfig: async () => { throw new Error("not builtin"); },
      fetchHfConfig: async () => ({ config: JSON.parse(validConfigText), endpoint: "huggingface", revision: "main", configCommit: "a".repeat(40) }),
      fetchTruth: async () => { throw new Error("no truth"); },
    },
  );
  assert.equal(autoFallback.configEndpoint, "huggingface");
});

test("modelStructure: authoritative truth checks, operator specs, edge normalization, and trust warning codes", () => {
  assert.equal(isAuthoritativeCheckpointTruth(null, "available"), false);
  assert.equal(isAuthoritativeCheckpointTruth({}, "unavailable"), false);
  assert.equal(isAuthoritativeCheckpointTruth({ status: "partial" }, null), false);
  assert.equal(isAuthoritativeCheckpointTruth({ status: "available" }, "available"), true);

  const baseIr = {
    strategy: "template",
    normalized: { modelType: "qwen3", architecture: "Qwen3ForCausalLM", layers: 1, hiddenSize: 64, vocabSize: 100, attentionHeads: 2, kvHeads: 2 },
    resolved: { architecture: "Qwen3ForCausalLM" },
    configValidation: { valid: false, missingFields: ["intermediate_size"], invalidFields: ["hidden_size"] },
    layerConservation: { physicalLayers: 1, executedLayers: 1, foldedGroups: 0 },
    network: {
      id: "model",
      name: "Model",
      children: [
        { id: "model.op", kind: "operator", operatorId: "linear", name: "Linear", attributes: {} },
      ],
    },
    options: {
      source: "config",
      modelId: "demo/m",
      checkpointTruthStatus: "available",
      checkpointTruthDiagnostic: { dtypeVerified: false },
      truth: { storageBytes: 100, parameterTotal: 50, parameterCount: { CUSTOM: 50 }, method: "header-truth" },
    },
    diagnostics: { warnings: [] },
  };
  const s1 = materializeModelStructure(baseIr);
  assert.ok(s1.source.checkpoint_trust.reason === "unknown-dtype");
  assert.equal(s1.capabilities.physicalStorage, true);
  assert.equal(s1.summary.physical_layers, 1);

  // Trigger revision-mismatch & unverified-summary warning branches
  const s2 = materializeModelStructure({
    ...baseIr,
    configValidation: { valid: true },
    options: {
      source: "config",
      configCommit: "a".repeat(40),
      checkpointTruthCommit: "b".repeat(40),
      truth: { storageBytes: 100000, parameterTotal: 50000, method: "header-truth" },
    },
  });
  assert.equal(s2.source.checkpoint_trust.reason, "revision-mismatch");

  const s3 = materializeModelStructure({
    ...baseIr,
    configValidation: { valid: true },
    options: {
      source: "config",
      truth: { storageBytes: 100000, parameterTotal: 50000 },
    },
  });
  assert.equal(s3.source.checkpoint_trust.reason, "unverified-summary");
});

test("bindSourceRef: version mismatch anchor stripping, exact/path/class disambiguation, and aggregates", () => {
  assert.equal(canonicalSourceRefPath("root.model.language_model.layers.0.group1.pattern2.self_attn"), "layers.self_attn");
  assert.equal(displaySourceRef(null), null);
  const mismatched = displaySourceRef({
    file: "modeling.py",
    line: 42,
    version: "4.40.0",
    url: "https://github.com/org/repo/blob/v4.40.0/modeling.py#L42",
    class_name: "Demo",
  }, "4.41.0");
  assert.equal(mismatched.versionMismatch, true);
  assert.equal(mismatched.url, "https://github.com/org/repo/blob/v4.40.0/modeling.py");
  assert.equal(mismatched.label, "modeling.py:42");
  const noLine = displaySourceRef({ file: "a.py" });
  assert.equal(noLine.label, "a.py");
  const classOnly = displaySourceRef({ class_name: "OnlyClass" });
  assert.equal(classOnly.label, "OnlyClass");

  // Null catalog passthrough
  assert.equal(bindSourceRefToGraph({ nodes: [] }, null).diagnostics.bound, 0);

  const catalog = {
    transformers_version: "4.40.0",
    modules: [
      { module_path: "model.embed_tokens", class_name: "Embed", source_ref: { file: "e.py", line: 10 } },
      { module_path: "model.layers.0.mlp", class_name: "MLP", source_ref: { file: "m.py", line: 20 } },
      { module_path: "model.layers.1.mlp", class_name: "MLP", source_ref: { file: "m.py", line: 20 } },
      { module_path: "model.conflict", class_name: "A", source_ref: { file: "a.py", line: 1 } },
      { module_path: "model.conflict", class_name: "B", source_ref: { file: "b.py", line: 2 } },
      { module_path: "model.cls_only", class_name: "UniqueClass", source_ref: { file: "u.py", line: 5 } },
    ],
  };
  const g = {
    nodes: [
      { id: "lg", type: "layer-group", canonical_id: "layers" },
      { id: "emb", type: "embedding", canonical_id: "model.embed_tokens", attributes: { class: "Embed" } },
      { id: "mlp", type: "ffn", canonical_id: "model.layers.2.mlp", attributes: { class: "MLP" } },
      { id: "cls", type: "module", canonical_id: "other.path", attributes: { class: "UniqueClass" } },
      { id: "conf", type: "operator", canonical_id: "model.conflict", attributes: {} },
      { id: "miss", canonical_id: "unknown.path", attributes: {} },
    ],
  };
  const res = bindSourceRefToGraph(g, catalog);
  assert.equal(res.diagnostics.intentional_aggregate, 1);
  assert.equal(res.diagnostics.bound, 3);
  assert.equal(res.diagnostics.generated_operator, 1);
});

test("modules.js, workspaceViewModel, groupActions, stagePlacement, and compute edge branches", () => {
  // Exercise modules.js linear_attention_state decode/non-delta & indexers (activationMinSequence, denseScores, weightedPooling, completeBlocksOnly)
  const linMod = MODULES.linear_attention_state;
  for (const delta of [true, false]) {
    for (const phase of ["prefill", "decode"]) {
      const p = { tokens: 64, heads: 4, keyDim: 32, valueDim: 32, delta, phase, b: 2 };
      assert.ok(linMod.fused(p).matrix > 0);
      assert.ok(linMod.decompose(p).length > 0);
      assert.ok(linMod.compulsoryBytes(p) > 0);
    }
  }
  const dsaKpool = MODULES.dsa_kpool_indexer;
  const dsaBase = { heads: 4, dim: 32, queryTokens: 64, keyTokens: 128, budget: 32, pool: 4, b: 2, phase: "prefill" };
  // activationMinSequence skips when keyTokens < min
  assert.deepEqual(dsaKpool.decompose({ ...dsaBase, activationMinSequence: 512 }), []);
  assert.deepEqual(dsaKpool.residentIntermediates({ ...dsaBase, activationMinSequence: 512 }), []);
  // weightedPooling + denseScores + completeBlocksOnly
  assert.ok(dsaKpool.decompose({ ...dsaBase, weightedPooling: true, denseScores: true, completeBlocksOnly: true }).length > 0);
  assert.ok(dsaKpool.residentIntermediates({ ...dsaBase, weightedPooling: true, completeBlocksOnly: true }).length > 0);

  // workspaceViewModel edge branches
  assert.ok(buildDeploymentSummaryText({
    activeMode: "pd", activeMachineName: "", activeNodes: {}, activePhase: "decode", activeGpusPerNode: 8, requiredGpus: 8,
  }).includes("PD · GPU"));
  assert.ok(buildDeploymentSummaryText({
    activeMode: "centralized", activeMachineName: "H200", activeNodes: { centralized: 2 }, activeGpusPerNode: 8, requiredGpus: 16, language: "en",
  }).includes("using 16 GPU"));
  assert.equal(buildScenarioPaneLabel("A", null), "A");
  const enHyp = buildScenarioPaneLabel("A", { chip: {}, plan: { tp: 2, ep: 1, attnMode: "tp" } }, {
    language: "en",
    lensResult: { ok: true, planExecutable: false, topologyFit: false, requiredGpus: 8, availableGpus: 4 },
  });
  assert.ok(enHyp.includes("needs 8 GPUs"));
  const enNotExec = buildScenarioPaneLabel("A", { chip: { name: "X", interconnect: { intra_node: { bandwidth: 900e9 } } }, plan: { tp: 2, ep: 1, attnMode: "tp" } }, {
    language: "en",
    lensResult: { ok: true, planExecutable: false, topologyFit: true },
  });
  assert.ok(enNotExec.includes("not executable"));
  const zhNotExec = buildScenarioPaneLabel("A", { chip: {}, plan: { tp: 2, ep: 1, attnMode: "tp" } }, {
    language: "zh",
    lensResult: { ok: true, planExecutable: false, topologyFit: true },
  });
  assert.ok(zhNotExec.includes("不可执行"));

  // groupActions edge branches (unknown operator group, null matrix sorting, missing kvRead/indexRead)
  assert.deepEqual(costByFormulaGroup({ computeComplete: false }), []);
  assert.deepEqual(actionsByFormulaGroup({ computeComplete: false }), []);
  const gCost = costByFormulaGroup({
    computeComplete: true,
    nodes: [
      { compute_macs: 0, node: { attributes: { operator_id: "linear" } } },
      { compute_macs: 100, node: { attributes: { operator_id: "unknown_op" } } },
      { compute_macs: 200, node: { attributes: { operator_id: "linear" } } },
    ],
  });
  assert.equal(gCost[0].group, "gemm");
  const gActs = actionsByFormulaGroup({
    computeComplete: true,
    nodes: [
      { actions: null },
      { node: { attributes: { operator_id: "unknown_op" } }, actions: { matrix: null, vector: 1, sfu: 0, bytes: { weights: 10, actIn: 5, actOut: 5 } } },
      { node: { attributes: { operator_id: "linear" } }, actions: { matrix: 50, vector: 0, sfu: 0, bytes: { weights: 10, actIn: 5, actOut: 5, kvRead: 2, indexRead: 1 } } },
    ],
  });
  assert.equal(gActs[0].group, "gemm");

  // stageSharesForScope edge cases
  assert.ok(stageSharesForScope({ scope: "all-layers" }, 0, 2).length >= 1);
  assert.equal(stageSharesForScope({ scope: "layers", start: 0, end: 1 }, 4, 2).length, 1);
  assert.equal(stageSharesForScope({ scope: "unknown" }, 4, 2).length, 0);

  // computeNodeCosts empty/null guard
  assert.deepEqual(computeNodeCosts(null, {}), []);
});
