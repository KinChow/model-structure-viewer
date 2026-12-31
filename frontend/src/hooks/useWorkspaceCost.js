import { useCallback, useMemo, useState } from "react";
import { normalizeConfig } from "../structure/config/normalize.js";
import { aggregateCost, aggregateModelMemory } from "../cost/aggregate.js";
import { computeNodeCosts } from "../cost/compute.js";
import { resolveFrameworkPlan } from "../cost/sharding.js";
import { evaluateDeploymentFit, projectPdFit, projectPlan } from "../cost/parallel.js";
import { pdKvTransferBytes, planCommunicationBytes } from "../cost/comm.js";
import { DEFAULT_LOADS, DEFAULT_NODES, DEFAULT_PLAN } from "../cost/defaults.js";
import { classifyRoofline } from "../cost/roofline.js";
import { actionsByFormulaGroup, stageTimingSummary } from "../cost/ui.js";

function buildMemoryOptions({
  graph, config, parameterCount, logicalParameterTotal, kvElementBytes, weightMode,
  frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests,
}, targetPhase, targetLoad) {
  return {
    graph,
    config,
    parameterCount,
    logicalParameterTotal,
    batch: targetLoad.batch,
    sequence: targetLoad.sequence,
    kvBytes: kvElementBytes,
    weightBytesPerParameter: weightMode === "actual" ? undefined : Number(weightMode),
    frameworkProfile,
    speculative: frameworkProfile === "sglang" ? {
      enabled: speculativeDraftTokens > 0 || speculativeMaxRequests > 0,
      draftTokens: speculativeDraftTokens,
      stateSlots: speculativeMaxRequests,
      disaggregationMode: mode === "pd" ? targetPhase : "null",
    } : {},
  };
}

/**
 * Pure calculation core behind useWorkspaceCost; keeps full-forward Roofline
 * scope consistent with chunked-prefill communication and produces a single
 * deploymentFit verdict shared by all UI panels.
 */
export function computeWorkspaceCostAnalysis({
  structure,
  machine,
  phase = "prefill",
  mode = "centralized",
  plans = {},
  loads = DEFAULT_LOADS,
  nodes = DEFAULT_NODES,
  gpusPerNode = 8,
  frameworkProfile = "neutral",
  efficiency,
  visible = true,
  kvElementBytes = 2,
  interNode = false,
  interNodeBandwidth = 0,
  commLatencyUs = 0,
  weightMode = "actual",
  speculativeDraftTokens = 0,
  speculativeMaxRequests = 0,
  precomputed,
} = {}) {
  const graph = structure?.graph;
  const rawConfig = structure?.extra_config;
  const parameterCount = structure?.summary?.parameters_by_dtype;
  const logicalParameterTotal = structure?.summary?.parameters_total;
  const config = precomputed && "config" in precomputed
    ? precomputed.config
    : (rawConfig ? normalizeConfig(rawConfig) : null);

  const load = loads?.[phase] ?? DEFAULT_LOADS[phase] ?? DEFAULT_LOADS.prefill;
  const { batch, sequence, visionTokens = 1024 } = load;
  const rawPlan = plans?.[phase] ?? DEFAULT_PLAN;
  const plan = precomputed?.plan ?? resolveFrameworkPlan(rawPlan, frameworkProfile, config ?? {});

  const nodeCosts = precomputed && "nodeCosts" in precomputed
    ? precomputed.nodeCosts
    : (graph && config ? computeNodeCosts(graph, config, { batch, sequence, phase, visionTokens, frameworkProfile }) : null);

  const memCtx = {
    graph, config, parameterCount, logicalParameterTotal, kvElementBytes, weightMode,
    frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests,
  };
  const cost = precomputed && "cost" in precomputed
    ? precomputed.cost
    : (nodeCosts && aggregateCost({ ...buildMemoryOptions(memCtx, phase, { batch, sequence }), phase, visionTokens, nodeCosts }));

  const accounting = cost?.memory?.accounting;
  const available = machine?.memory_bytes || 0;
  const projected = precomputed && "projected" in precomputed
    ? precomputed.projected
    : (accounting && machine ? projectPlan({ graph, accounting, config, plan }) : null);

  // Full-forward communication matches full-forward cost.actions in the same Roofline;
  // chunked prefill splits collectives across numChunks and exposes per-chunk breakdown alongside.
  const communicationTokens = phase === "decode" ? 1 : sequence;
  const communication = graph && config
    ? planCommunicationBytes({
      graph,
      config,
      plan,
      batch,
      tokens: communicationTokens,
      phase,
      chunked: Boolean(load.chunked),
      chunkSize: load.chunkSize,
      frameworkProfile,
      nodeCosts,
      includeGroups: true,
    })
    : null;

  // 用户可调跨节点带宽：UI 取 GB/s，内部换算 bytes/s；仅在 interNode 开启且 > 0 时生效。
  const interNodeOverrideBytesPerSecond = interNode && interNodeBandwidth > 0 ? interNodeBandwidth * 1e9 : undefined;
  // µs → s；默认 0 时传 undefined（roofline 视为无 α，逐位等于旧下界口径）。
  const commLatencySeconds = commLatencyUs > 0 ? commLatencyUs * 1e-6 : undefined;
  const roofline = cost && machine ? classifyRoofline({
    // M11-P0-5：访存侧切到 counts.bytes 通道（逐算子一阶流量：actIn/actOut
    // 为聚合 actions 的扁平字段）。weights 仍以 memory 侧为权威（what-if
    // 覆盖生效）；counts.bytes.weights 与 natural weights 的统一留 M11.5。
    actions: cost.actions && {
      ...cost.actions,
      matrixTf32: cost.actions.matrixTf32 ?? cost.actions.computeDtypes?.tf32 ?? 0,
      bytes: {
        weights: cost.memory.weightBytes,
        actIn: cost.actions.actIn,
        actOut: cost.actions.actOut,
        kvRead: cost.actions.kvRead,
        indexRead: cost.actions.indexRead,
      },
      commBytes: communication?.totalBytes || 0,
      commOps: communication?.totalOps || 0,
    },
  }, machine, { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds }) : null;

  // P/D Fit needs both memory ledgers. Only the active phase needs operator costs.
  const otherPhase = phase === "prefill" ? "decode" : "prefill";
  const otherLoad = loads?.[otherPhase] ?? DEFAULT_LOADS[otherPhase];
  const otherMemory = precomputed && "otherMemory" in precomputed
    ? precomputed.otherMemory
    : (mode === "pd" && graph && config
      ? aggregateModelMemory(buildMemoryOptions(memCtx, otherPhase, otherLoad)).memory
      : null);
  const prefillMemory = phase === "prefill" ? cost?.memory : otherMemory;
  const decodeMemory = phase === "decode" ? cost?.memory : otherMemory;
  const prefillPlan = resolveFrameworkPlan(plans?.prefill ?? DEFAULT_PLAN, frameworkProfile, config ?? {});
  const decodePlan = resolveFrameworkPlan(plans?.decode ?? DEFAULT_PLAN, frameworkProfile, config ?? {});
  const pdFit = mode === "pd" && prefillMemory && decodeMemory && machine
    ? projectPdFit({
      graph,
      prefillAccounting: prefillMemory.accounting,
      decodeAccounting: decodeMemory.accounting,
      config,
      pdPlan: { prefill_plan: prefillPlan, decode_plan: decodePlan },
      prefillChip: machine,
      decodeChip: machine,
    })
    : null;
  const pd = visible && mode === "pd" && prefillMemory && machine
    ? pdKvTransferBytes({
      totalKvBytes: prefillMemory.kvBytes,
      totalStateBytes: prefillMemory.stateBytes,
      config,
      pdPlan: { prefill_plan: prefillPlan, decode_plan: decodePlan },
      prefillChip: machine,
      decodeChip: machine,
    })
    : null;

  const deploymentFit = evaluateDeploymentFit({
    mode,
    phase,
    config: config ?? {},
    frameworkProfile,
    nodes,
    gpusPerNode,
    capacityBytes: available,
    ...(mode === "pd" ? {
      plans: { prefill: prefillPlan, decode: decodePlan },
      pdFit,
      prefillProjection: phase === "prefill" ? projected : undefined,
      decodeProjection: phase === "decode" ? projected : undefined,
      graph,
      prefillAccounting: prefillMemory?.accounting,
      decodeAccounting: decodeMemory?.accounting,
    } : {
      plan,
      projection: projected,
      graph,
      accounting,
    }),
  });

  // N4-逐 stage：每个功能域动作向量过 roofline，取五路 max 作为该 stage 理论时间下界。
  // 通信按 role 归属到发起算子自身的功能域（TP all-reduce→gemm、EP all-to-all→moe）；
  // PP P2P 是 stage 边界、不计入。标注为下界/估计。
  let stageRoofline = [];
  if (visible && cost?.computeComplete && machine && config) {
    const opts = { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds };
    const commByGroup = communication?.byGroup || {};
    const grouped = actionsByFormulaGroup(cost);
    const seen = new Set(grouped.map((entry) => entry.group));
    // 通信-only 域（无算力叶但发起通信）也要出现，据实呈现为通信瓶颈
    const commOnly = Object.keys(commByGroup).filter((group) => !seen.has(group)).map((group) => ({
      group,
      actions: { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 }, computeDtypes: {}, commBytes: commByGroup[group].bytes, commOps: commByGroup[group].ops },
    }));
    stageRoofline = [...grouped, ...commOnly].map(({ group, actions }) => {
      const result = classifyRoofline({ actions: { ...actions, commBytes: commByGroup[group]?.bytes || 0, commOps: commByGroup[group]?.ops || 0 } }, machine, opts);
      return { group, seconds: stageTimingSummary(result), bound: result.bound };
    });
  }

  const activeFit = deploymentFit.active;
  const currentNodes = mode === "pd" ? (nodes?.[phase] ?? 1) : (nodes?.centralized ?? 1);
  return {
    config,
    nodeCosts,
    plan,
    load,
    cost,
    projected,
    communication,
    roofline,
    pd,
    pdFit,
    deploymentFit,
    stageRoofline,
    currentNodes,
    totalGpus: activeFit.availableGpus,
    requiredGpus: activeFit.requiredGpus,
    planFitsTopology: activeFit.topologyFit,
    planInvalid: !activeFit.planValid,
    planFitsMemory: activeFit.memoryFit,
  };
}

export function useWorkspaceCost({
  structure, machine, phase, mode, plans, loads, nodes, gpusPerNode,
  frameworkProfile, efficiency, visible,
}) {
  const [kvElementBytes, setKvElementBytes] = useState(2);
  // P10（协议 Q7①）：interNode 显式开关，默认 false（保守取 intra-node 费率）。
  // 开启后 roofline 的通信时间按 chips/rates.js 的 inter_node 行计。
  const [interNode, setInterNode] = useState(false);
  // N4-第4项：跨节点带宽用户可调覆盖（GB/s，仅在 interNode 开启时生效）。默认 0 = 不覆盖，
  // 公开卡缺 inter_node 规格时保持 unknown。
  const [interNodeBandwidth, setInterNodeBandwidth] = useState(0);
  // N4-α（opt-in）：每次集合通信的固定延迟（µs）。默认 0 → comm 仍是纯带宽下界；
  // >0 时按 Hockney T=α·次数 + n/β 计入，comm 变"含固定开销的估计"（UI 标注）。
  const [commLatencyUs, setCommLatencyUs] = useState(0);
  const [weightMode, setWeightMode] = useState("actual");
  const [speculativeDraftTokens, setSpeculativeDraftTokens] = useState(0);
  const [speculativeMaxRequests, setSpeculativeMaxRequests] = useState(0);
  const graph = structure?.graph;
  const rawConfig = structure?.extra_config;
  const parameterCount = structure?.summary?.parameters_by_dtype;
  const logicalParameterTotal = structure?.summary?.parameters_total;
  const config = useMemo(() => rawConfig ? normalizeConfig(rawConfig) : null, [rawConfig]);
  const load = loads[phase] ?? DEFAULT_LOADS[phase];
  const { batch, sequence, visionTokens = 1024 } = load;
  const rawPlan = plans[phase] ?? DEFAULT_PLAN;
  const plan = useMemo(
    () => resolveFrameworkPlan(rawPlan, frameworkProfile, config ?? {}),
    [rawPlan, frameworkProfile, config],
  );
  const nodeCosts = useMemo(
    () => graph && config ? computeNodeCosts(graph, config, { batch, sequence, phase, visionTokens, frameworkProfile }) : null,
    [graph, config, batch, sequence, phase, visionTokens, frameworkProfile],
  );

  const memoryOptions = useCallback((targetPhase, targetLoad) => buildMemoryOptions({
    graph, config, parameterCount, logicalParameterTotal, kvElementBytes, weightMode,
    frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests,
  }, targetPhase, targetLoad), [
    graph, config, parameterCount, logicalParameterTotal, kvElementBytes, weightMode,
    frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests,
  ]);

  const cost = useMemo(() => nodeCosts && aggregateCost({
    ...memoryOptions(phase, { batch, sequence }),
    phase, visionTokens, nodeCosts,
  }), [nodeCosts, memoryOptions, phase, batch, sequence, visionTokens]);

  const accounting = cost?.memory.accounting;
  const projected = useMemo(() => accounting && machine
    ? projectPlan({ graph, accounting, config, plan }) : null,
  [graph, accounting, machine, config, plan]);

  const otherPhase = phase === "prefill" ? "decode" : "prefill";
  const otherLoad = loads[otherPhase] ?? DEFAULT_LOADS[otherPhase];
  const otherMemory = useMemo(() => mode === "pd" && graph && config
    ? aggregateModelMemory(memoryOptions(otherPhase, otherLoad)).memory : null,
  [mode, graph, config, memoryOptions, otherPhase, otherLoad]);

  const analysis = useMemo(() => computeWorkspaceCostAnalysis({
    structure,
    machine,
    phase,
    mode,
    plans,
    loads,
    nodes,
    gpusPerNode,
    frameworkProfile,
    efficiency,
    visible,
    kvElementBytes,
    interNode,
    interNodeBandwidth,
    commLatencyUs,
    weightMode,
    speculativeDraftTokens,
    speculativeMaxRequests,
    precomputed: { config, plan, nodeCosts, cost, projected, otherMemory },
  }), [
    structure, machine, phase, mode, plans, loads, nodes, gpusPerNode,
    frameworkProfile, efficiency, visible, kvElementBytes, interNode,
    interNodeBandwidth, commLatencyUs, weightMode, speculativeDraftTokens,
    speculativeMaxRequests, config, plan, nodeCosts, cost, projected, otherMemory,
  ]);

  return {
    ...analysis,
    assumptions: {
      kvElementBytes, setKvElementBytes, interNode, setInterNode, interNodeBandwidth, setInterNodeBandwidth,
      commLatencyUs, setCommLatencyUs, weightMode, setWeightMode,
      speculativeDraftTokens, setSpeculativeDraftTokens, speculativeMaxRequests, setSpeculativeMaxRequests,
    },
  };
}
