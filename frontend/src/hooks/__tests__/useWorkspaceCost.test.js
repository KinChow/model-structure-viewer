import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { computeWorkspaceCostAnalysis, useWorkspaceCost } from "../useWorkspaceCost.js";
import { mountHook } from "../../__tests__/mountHook.js";
import { normalizeConfig } from "../../structure/config/normalize.js";
import { resolveArchitecture } from "../../structure/registry/resolveArchitecture.js";
import { buildNetwork } from "../../structure/models/index.js";
import { createStructureIr } from "../../structure/ir/createStructureIr.js";
import { materializeModelStructure } from "../../structure/materializers/modelStructure.js";
import { PUBLIC_CHIPS } from "../../cost/chips/public.js";
import { DEFAULT_EFFICIENCY } from "../../cost/efficiency.js";
import { DEFAULT_LOADS } from "../../cost/defaults.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function loadBuiltinStructure(modelId) {
  const catalog = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/catalog.json"), "utf8"));
  const entry = catalog.models.find((item) => item.model_id === modelId);
  assert.ok(entry, `Missing catalog entry for ${modelId}`);
  const rawConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models", entry.config_path), "utf8"));
  const normalized = normalizeConfig(rawConfig);
  const resolved = resolveArchitecture(normalized, { modelId: entry.model_id });
  return materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
}

const QWEN_08B = loadBuiltinStructure("Qwen/Qwen3.5-0.8B");
const A100_80G = PUBLIC_CHIPS.find((chip) => chip.id === "nvidia-a100-80gb-sxm");
assert.ok(A100_80G, "Expected nvidia-a100-80gb-sxm in PUBLIC_CHIPS");

test("P1-2 repro: Qwen3.5-0.8B PD mode Prefill TP2 on 1 GPU vs Decode TP1 on 1 GPU stays consistent across tabs", () => {
  const plans = {
    prefill: { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
    decode: { tp: 1, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
  };
  const base = {
    structure: QWEN_08B,
    machine: A100_80G,
    mode: "pd",
    plans,
    loads: DEFAULT_LOADS,
    nodes: { centralized: 1, prefill: 1, decode: 1 },
    gpusPerNode: 1,
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  };

  const prefillTab = computeWorkspaceCostAnalysis({ ...base, phase: "prefill" });
  const decodeTab = computeWorkspaceCostAnalysis({ ...base, phase: "decode" });

  for (const analysis of [prefillTab, decodeTab]) {
    assert.equal(analysis.deploymentFit.prefill.memoryFit, true);
    assert.equal(analysis.deploymentFit.prefill.topologyFit, false);
    assert.equal(analysis.deploymentFit.prefill.deploymentFit, false);
    assert.deepEqual(analysis.deploymentFit.prefill.reasons, ["insufficient-gpus"]);

    assert.equal(analysis.deploymentFit.decode.memoryFit, true);
    assert.equal(analysis.deploymentFit.decode.topologyFit, true);
    assert.equal(analysis.deploymentFit.decode.deploymentFit, true);
    assert.deepEqual(analysis.deploymentFit.decode.reasons, []);

    assert.equal(analysis.deploymentFit.overall.deploymentFit, false);
  }

  assert.equal(prefillTab.planFitsTopology, false);
  assert.equal(prefillTab.planFitsMemory, true);
  assert.equal(decodeTab.planFitsTopology, true);
  assert.equal(decodeTab.planFitsMemory, true);
});

test("P1-3 repro: Qwen3.5-0.8B TP2 chunked prefill keeps full-forward Roofline and exposes per-chunk breakdown", () => {
  const base = {
    structure: QWEN_08B,
    machine: A100_80G,
    phase: "prefill",
    mode: "centralized",
    plans: { prefill: { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" } },
    nodes: { centralized: 1, prefill: 1, decode: 1 },
    gpusPerNode: 2,
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  };

  const unchunked = computeWorkspaceCostAnalysis({
    ...base,
    loads: { prefill: { batch: 1, sequence: 2048, chunked: false, chunkSize: 512 }, decode: DEFAULT_LOADS.decode },
    commLatencyUs: 100,
  });
  const chunked = computeWorkspaceCostAnalysis({
    ...base,
    loads: { prefill: { batch: 1, sequence: 2048, chunked: true, chunkSize: 512 }, decode: DEFAULT_LOADS.decode },
    commLatencyUs: 100,
  });

  // Full-forward communication bytes match unchunked 2048 tokens; per-chunk is 1/4 (512 tokens).
  assert.equal(chunked.communication.numChunks, 4);
  assert.equal(chunked.communication.chunkTokens, 512);
  assert.equal(chunked.communication.totalBytes, unchunked.communication.totalBytes);
  assert.equal(chunked.communication.totalBytes, 4 * chunked.communication.perChunkBytes);
  assert.equal(chunked.communication.totalOps, 4 * unchunked.communication.totalOps);
  assert.equal(chunked.communication.perChunkOps, unchunked.communication.totalOps);

  // Full-forward compute/memory in Roofline stays identical, while comm latency reflects 4x collective rounds.
  assert.equal(chunked.roofline.times.matrix, unchunked.roofline.times.matrix);
  assert.equal(chunked.roofline.times.memory, unchunked.roofline.times.memory);
  const expectedExtraLatency = (chunked.communication.totalOps - unchunked.communication.totalOps) * 100 * 1e-6;
  assert.ok(expectedExtraLatency > 0);
  assert.ok(Math.abs((chunked.roofline.times.comm - unchunked.roofline.times.comm) - expectedExtraLatency) < 1e-12);

  // stageRoofline uses full-forward communication by group as well.
  const gemmUnchunked = unchunked.stageRoofline.find((entry) => entry.group === "gemm");
  const gemmChunked = chunked.stageRoofline.find((entry) => entry.group === "gemm");
  assert.ok(gemmUnchunked && gemmChunked);
  assert.ok(gemmChunked.seconds >= gemmUnchunked.seconds);
});

test("centralized mode deploymentFit covers fit, topology failure, OOM, and unknown capacity", () => {
  const base = {
    structure: QWEN_08B,
    phase: "prefill",
    mode: "centralized",
    loads: { prefill: { batch: 1, sequence: 2048, chunked: false, chunkSize: 8192 }, decode: DEFAULT_LOADS.decode },
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  };

  const fit = computeWorkspaceCostAnalysis({
    ...base,
    machine: A100_80G,
    plans: { prefill: { tp: 1, pp: 1, ep: 1, dp: 1 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(fit.deploymentFit.deploymentFit, true);
  assert.deepEqual(fit.deploymentFit.reasons, []);

  const badTopo = computeWorkspaceCostAnalysis({
    ...base,
    machine: A100_80G,
    plans: { prefill: { tp: 4, pp: 1, ep: 1, dp: 1 } },
    nodes: { centralized: 1 },
    gpusPerNode: 2,
  });
  assert.equal(badTopo.deploymentFit.deploymentFit, false);
  assert.equal(badTopo.deploymentFit.memoryFit, true);
  assert.equal(badTopo.deploymentFit.topologyFit, false);
  assert.deepEqual(badTopo.deploymentFit.reasons, ["insufficient-gpus"]);

  const oom = computeWorkspaceCostAnalysis({
    ...base,
    machine: { ...A100_80G, memory_bytes: 1024 },
    plans: { prefill: { tp: 1, pp: 1, ep: 1, dp: 1 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(oom.deploymentFit.deploymentFit, false);
  assert.equal(oom.deploymentFit.memoryFit, false);
  assert.deepEqual(oom.deploymentFit.reasons, ["insufficient-memory"]);

  const unknownCap = computeWorkspaceCostAnalysis({
    ...base,
    machine: { ...A100_80G, memory_bytes: 0 },
    plans: { prefill: { tp: 1, pp: 1, ep: 1, dp: 1 } },
    nodes: { centralized: 1 },
    gpusPerNode: 1,
  });
  assert.equal(unknownCap.deploymentFit.deploymentFit, null);
  assert.equal(unknownCap.deploymentFit.memoryFit, null);
  assert.deepEqual(unknownCap.deploymentFit.reasons, ["unknown-capacity"]);
});

test("useWorkspaceCost hook wires assumptions state setters, memoized projections, and PD mode", () => {
  const plans = {
    prefill: { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
    decode: { tp: 1, pp: 1, ep: 1, dp: 1, attnMode: "tp" },
  };
  const hook = mountHook((props) => useWorkspaceCost(props), {
    structure: QWEN_08B,
    machine: A100_80G,
    phase: "prefill",
    mode: "centralized",
    plans,
    loads: DEFAULT_LOADS,
    nodes: { centralized: 1, prefill: 1, decode: 1 },
    gpusPerNode: 2,
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  });

  const initial = hook.result();
  assert.equal(initial.deploymentFit.deploymentFit, true);
  assert.equal(initial.assumptions.kvElementBytes, 2);
  assert.equal(initial.assumptions.interNode, false);
  assert.equal(initial.assumptions.commLatencyUs, 0);
  const initialComm = initial.roofline.times.comm;

  // Adjusting commLatencyUs updates roofline comm time through the hook
  hook.result().assumptions.setCommLatencyUs(50);
  assert.equal(hook.result().assumptions.commLatencyUs, 50);
  assert.ok(hook.result().roofline.times.comm > initialComm);

  // Enabling interNode + custom bandwidth updates roofline comm time
  hook.result().assumptions.setInterNode(true);
  hook.result().assumptions.setInterNodeBandwidth(10);
  const slowInterNodeComm = hook.result().roofline.times.comm;
  hook.result().assumptions.setInterNodeBandwidth(100);
  assert.ok(hook.result().roofline.times.comm < slowInterNodeComm);

  // Weight what-if mode overrides weightBytes
  const baselineWeights = hook.result().cost.memory.weightBytes;
  hook.result().assumptions.setWeightMode("1");
  assert.ok(hook.result().cost.memory.weightBytes < baselineWeights);

  // Switching to PD mode computes both prefill and decode ledgers + pd transfer
  hook.render({
    structure: QWEN_08B,
    machine: A100_80G,
    phase: "decode",
    mode: "pd",
    plans,
    loads: DEFAULT_LOADS,
    nodes: { centralized: 1, prefill: 1, decode: 1 },
    gpusPerNode: 2,
    frameworkProfile: "sglang",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  });
  assert.ok(hook.result().pd);
  assert.ok(hook.result().pdFit);
  hook.result().assumptions.setSpeculativeDraftTokens(4);
  hook.result().assumptions.setSpeculativeMaxRequests(8);
  assert.equal(hook.result().assumptions.speculativeDraftTokens, 4);
  assert.equal(hook.result().assumptions.speculativeMaxRequests, 8);

  // Null structure returns null cost cleanly
  hook.render({
    structure: null,
    machine: A100_80G,
    phase: "prefill",
    mode: "centralized",
    plans,
    loads: DEFAULT_LOADS,
    nodes: { centralized: 1 },
    gpusPerNode: 2,
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: false,
  });
  assert.equal(hook.result().cost, null);

  hook.unmount();
});

test("useWorkspaceCost hook matches pure computeWorkspaceCostAnalysis and honors physical storageBytes", () => {
  const withPhysicalStorage = {
    ...QWEN_08B,
    summary: {
      ...QWEN_08B.summary,
      parameters_total: 4096,
      parameters_by_dtype: { I32: 644, F16: 32 },
      parameters_storage_total: 676,
      parameters_storage_bytes: 2640,
    },
    source: { ...QWEN_08B.source, checkpoint_truth: "available" },
  };
  const props = {
    structure: withPhysicalStorage,
    machine: A100_80G,
    phase: "prefill",
    mode: "centralized",
    plans: { prefill: { tp: 2, pp: 1, ep: 1, dp: 1, attnMode: "tp" } },
    loads: { prefill: { batch: 1, sequence: 2048, chunked: true, chunkSize: 512 }, decode: DEFAULT_LOADS.decode },
    nodes: { centralized: 1, prefill: 1, decode: 1 },
    gpusPerNode: 2,
    frameworkProfile: "neutral",
    efficiency: DEFAULT_EFFICIENCY,
    visible: true,
  };

  const pure = computeWorkspaceCostAnalysis(props);
  const hook = mountHook((p) => useWorkspaceCost(p), props);
  const fromHook = hook.result();

  assert.equal(pure.cost.memory.weightBytes, 2640);
  assert.equal(fromHook.cost.memory.weightBytes, pure.cost.memory.weightBytes);
  assert.deepEqual(fromHook.roofline, pure.roofline);
  assert.deepEqual(fromHook.communication, pure.communication);
  assert.deepEqual(fromHook.deploymentFit, pure.deploymentFit);

  // What-if mode must still bill logical parameters (4096 * 2 B = 8192 B)
  hook.result().assumptions.setWeightMode("2");
  assert.equal(hook.result().cost.memory.weightBytes, 8192);
  hook.unmount();
});
