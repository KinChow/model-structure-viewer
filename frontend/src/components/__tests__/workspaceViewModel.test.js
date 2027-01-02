import assert from "node:assert/strict";
import test from "node:test";
import {
  buildDeploymentSummaryText,
  buildModelSummaryRows,
  buildNodeLensOptions,
  buildScenarioPaneLabel,
  buildWorkspaceFitView,
} from "../workspaceViewModel.js";

const baseCost = { memory: { totalBytes: 32 * 1024 ** 3 } };
const baseChip = { memory_bytes: 80 * 1024 ** 3 };

test("buildWorkspaceFitView handles centralized fit, not-fit, and unknown in zh and en", () => {
  const missing = buildWorkspaceFitView({
    cost: null,
    activeChip: baseChip,
    deploymentFit: null,
    roofline: null,
    requiredGpus: 1,
    totalGpus: 8,
    activeMode: "centralized",
    language: "zh",
  });
  assert.deepEqual(missing, { costFitStatus: null, fitLabel: null, fitClass: "unknown" });

  const fitZh = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: { overall: { deploymentFit: true } },
    roofline: { bound: "matrix" },
    requiredGpus: 2,
    totalGpus: 8,
    activeMode: "centralized",
    language: "zh",
  });
  assert.equal(fitZh.fitLabel, "已适配");
  assert.equal(fitZh.fitClass, "fit");
  assert.equal(fitZh.costFitStatus.fit, true);
  assert.equal(fitZh.costFitStatus.known, true);
  assert.equal(fitZh.costFitStatus.phaseFits, null);
  assert.equal(fitZh.costFitStatus.requiredGpus, 2);
  assert.equal(fitZh.costFitStatus.totalGpus, 8);
  assert.ok(fitZh.costFitStatus.boundCategoryLabel);

  const notFitEn = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: { overall: { deploymentFit: false } },
    roofline: { bound: "memory" },
    requiredGpus: 4,
    totalGpus: 8,
    activeMode: "centralized",
    language: "en",
  });
  assert.equal(notFitEn.fitLabel, "not fit");
  assert.equal(notFitEn.fitClass, "no-fit");
  assert.equal(notFitEn.costFitStatus.fit, false);
  assert.equal(notFitEn.costFitStatus.known, true);

  const unknownZh = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: { memory_bytes: null },
    deploymentFit: { overall: { deploymentFit: null } },
    roofline: null,
    requiredGpus: 1,
    totalGpus: 8,
    activeMode: "centralized",
    language: "zh",
  });
  assert.equal(unknownZh.fitLabel, "未知");
  assert.equal(unknownZh.fitClass, "unknown");
  assert.equal(unknownZh.costFitStatus.known, false);

  const unknownEn = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: { memory_bytes: null },
    deploymentFit: { overall: { deploymentFit: null } },
    roofline: null,
    requiredGpus: 1,
    totalGpus: 8,
    activeMode: "centralized",
    language: "en",
  });
  assert.equal(unknownEn.fitLabel, "unknown");
  assert.equal(unknownEn.fitClass, "unknown");
});

test("buildWorkspaceFitView formats PD mode fit verdicts across all combinations", () => {
  const pNoDYes = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: {
      overall: { deploymentFit: false },
      prefill: { deploymentFit: false },
      decode: { deploymentFit: true },
    },
    roofline: { bound: "matrix" },
    requiredGpus: 4,
    totalGpus: 8,
    activeMode: "pd",
    language: "zh",
  });
  assert.equal(pNoDYes.fitLabel, "P 不适配 · D 已适配");
  assert.equal(pNoDYes.fitClass, "no-fit");

  const bothFitEn = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: {
      overall: { deploymentFit: true },
      prefill: { deploymentFit: true },
      decode: { deploymentFit: true },
    },
    roofline: { bound: "memory" },
    requiredGpus: 4,
    totalGpus: 8,
    activeMode: "pd",
    language: "en",
  });
  assert.equal(bothFitEn.fitLabel, "P fit · D fit");
  assert.equal(bothFitEn.fitClass, "fit");

  const unknownCapacity = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: {
      overall: { deploymentFit: null },
      prefill: { deploymentFit: null },
      decode: { deploymentFit: true },
    },
    roofline: { bound: "comm" },
    requiredGpus: 4,
    totalGpus: 8,
    activeMode: "pd",
    language: "zh",
  });
  assert.equal(unknownCapacity.fitLabel, "P 未知 · D 已适配");
  assert.equal(unknownCapacity.fitClass, "unknown");

  const bothNotFit = buildWorkspaceFitView({
    cost: baseCost,
    activeChip: baseChip,
    deploymentFit: {
      overall: { deploymentFit: false },
      prefill: { deploymentFit: false },
      decode: { deploymentFit: false },
    },
    roofline: { bound: "comm" },
    requiredGpus: 16,
    totalGpus: 8,
    activeMode: "pd",
    language: "en",
  });
  assert.equal(bothNotFit.fitLabel, "P not fit · D not fit");
  assert.equal(bothNotFit.fitClass, "no-fit");
});

test("buildDeploymentSummaryText formats centralized and PD strings in zh and en", () => {
  const centralizedZh = buildDeploymentSummaryText({
    activeMode: "centralized",
    activeMachineName: "H100 80GB",
    activeNodes: { centralized: 2, prefill: 1, decode: 1 },
    activePhase: "prefill",
    activeGpusPerNode: 8,
    requiredGpus: 8,
    lensPhase: "prefill",
    language: "zh",
  });
  assert.equal(centralizedZh, "H100 80GB · 2×8 GPU · 使用 8 GPU");

  const centralizedEn = buildDeploymentSummaryText({
    activeMode: "centralized",
    activeMachineName: "H100 80GB",
    activeNodes: { centralized: 2, prefill: 1, decode: 1 },
    activePhase: "prefill",
    activeGpusPerNode: 8,
    requiredGpus: 4,
    lensPhase: "prefill",
    language: "en",
  });
  assert.equal(centralizedEn, "H100 80GB · 2×8 GPU · using 4 GPU");

  const pdZh = buildDeploymentSummaryText({
    activeMode: "pd",
    activeMachineName: "A100 80GB",
    activeNodes: { centralized: 1, prefill: 2, decode: 4 },
    activePhase: "decode",
    activeGpusPerNode: 8,
    requiredGpus: 16,
    lensPhase: "decode",
    language: "zh",
  });
  assert.equal(pdZh, "PD · A100 80GB · P 2×8 GPU · D 4×8 GPU · decode");

  const pdEn = buildDeploymentSummaryText({
    activeMode: "pd",
    activeMachineName: "",
    activeNodes: { prefill: 1, decode: 2 },
    activePhase: "prefill",
    activeGpusPerNode: 4,
    requiredGpus: 4,
    lensPhase: "prefill",
    language: "en",
  });
  assert.equal(pdEn, "PD · GPU · P 1×4 GPU · D 2×4 GPU · prefill");
});

test("buildNodeLensOptions converts interNode bandwidth, commLatencyUs, and chunked flags", () => {
  const enabled = buildNodeLensOptions({
    load: { batch: 4, sequence: 4096, chunked: 1, chunkSize: 1024 },
    plan: { tp: 4, pp: 1, ep: 1, dp: 1 },
    efficiency: { flops: 0.7, hbm: 0.9, intra_node_comm: 0.8 },
    frameworkProfile: "vllm",
    assumptions: { interNode: true, interNodeBandwidth: 50, commLatencyUs: 12 },
    config: { hiddenSize: 4096 },
    nodeCosts: [{ id: "a" }],
    phase: "prefill",
  });

  assert.equal(enabled.phase, "prefill");
  assert.equal(enabled.batch, 4);
  assert.equal(enabled.sequence, 4096);
  assert.equal(enabled.chunked, true);
  assert.equal(enabled.chunkSize, 1024);
  assert.equal(enabled.interNode, true);
  assert.equal(enabled.interNodeBandwidth, 50e9);
  assert.equal(enabled.commLatencySeconds, 12e-6);
  assert.equal(enabled.frameworkProfile, "vllm");

  const disabled = buildNodeLensOptions({
    load: { batch: 1, sequence: 512, chunked: false, chunkSize: 8192 },
    plan: { tp: 1 },
    efficiency: { flops: 0.7 },
    frameworkProfile: "neutral",
    assumptions: { interNode: false, interNodeBandwidth: 50, commLatencyUs: 0 },
    config: {},
    nodeCosts: [],
    phase: "decode",
  });

  assert.equal(disabled.chunked, false);
  assert.equal(disabled.interNode, false);
  assert.equal(disabled.interNodeBandwidth, undefined);
  assert.equal(disabled.commLatencySeconds, undefined);
});

test("buildModelSummaryRows formats derived and checkpoint parameters in zh and en", () => {
  const summary = {
    architecture: "DeepseekV3ForCausalLM",
    gallery_alignment: { attention_mix: "MLA" },
    text_layers: 61,
    hidden_size: 7168,
    n_routed_experts: 256,
    max_position_embeddings: 163840,
  };

  const checkpointRows = buildModelSummaryRows({
    summary,
    sourceLabel: "Hugging Face",
    status: { label: "完整真值" },
    parameterTotal: { value: 671e9, derived: false },
    language: "zh",
  });
  assert.deepEqual(checkpointRows, [
    ["架构", "DeepseekV3ForCausalLM"],
    ["图库对照", "MLA"],
    ["参数量", "671.00B"],
    ["层数", 61],
    ["Hidden Size", 7168],
    ["Experts", 256],
    ["Context", 163840],
    ["来源", "Hugging Face"],
    ["状态", "完整真值"],
  ]);

  const derivedRows = buildModelSummaryRows({
    summary: {
      architecture: "Qwen3MoeForCausalLM",
      gallery_alignment: { decoder_type: "MoE" },
      text_layers: 48,
      hidden_size: 4096,
      num_local_experts: 128,
      max_position_embeddings: 32768,
    },
    sourceLabel: "Local",
    status: { label: "Config derived" },
    parameterTotal: { value: 30.5e9, derived: true },
    language: "en",
  });
  assert.deepEqual(derivedRows, [
    ["Architecture", "Qwen3MoeForCausalLM"],
    ["Gallery profile", "MoE"],
    ["Parameters", "30.50B · derived"],
    ["Layers", 48],
    ["Hidden Size", 4096],
    ["Experts", 128],
    ["Context", 32768],
    ["Source", "Local"],
    ["Status", "Config derived"],
  ]);

  const emptyRows = buildModelSummaryRows({
    summary: {},
    sourceLabel: null,
    status: {},
    parameterTotal: { value: null, derived: false },
    language: "en",
  });
  assert.equal(emptyRows[2][1], "-");
});

test("buildScenarioPaneLabel formats chip/plan labels and hypothetical GPU notices in zh and en", () => {
  assert.equal(buildScenarioPaneLabel("Base", null), "Base");
  const scenario = {
    chip: { name: "A100 80GB", interconnect: { intra_node: { bandwidth: 600e9 } } },
    plan: { tp: 8, ep: 1, attnMode: "tp" },
  };
  const normal = buildScenarioPaneLabel("Base", scenario, { language: "en" });
  assert.match(normal, /A100 80GB · TP 8 \/ EP 1 \/ Attention TP · 600 GB\/s/);

  const hypoEn = buildScenarioPaneLabel("Plan comparison", scenario, {
    language: "en",
    lensResult: { ok: true, planExecutable: false, topologyFit: false, requiredGpus: 8, availableGpus: 1 },
  });
  assert.match(hypoEn, /Hypothetical: needs 8 GPUs \(1 available\)/);

  const hypoZh = buildScenarioPaneLabel("方案对比", scenario, {
    language: "zh",
    lensResult: { ok: true, planExecutable: false, topologyFit: false, requiredGpus: 8, availableGpus: 1 },
  });
  assert.match(hypoZh, /假设参考：需 8 卡（当前 1 卡）/);

  const unknownLink = buildScenarioPaneLabel("基准", { chip: {}, plan: { tp: 1, ep: 1, attnMode: "tp" } }, {
    language: "zh",
    lensResult: { ok: true, planExecutable: false, topologyFit: true },
  });
  assert.match(unknownLink, /未知芯片/);
  assert.match(unknownLink, /链路未知/);
  assert.match(unknownLink, /假设参考：不可执行/);
});
