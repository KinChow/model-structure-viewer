import { useCallback, useMemo, useState } from "react";
import { normalizeConfig } from "../structure/config/normalize.js";
import { aggregateCost, aggregateModelMemory } from "../cost/aggregate.js";
import { computeNodeCosts } from "../cost/compute.js";
import { resolveFrameworkPlan } from "../cost/sharding.js";
import { planFitsCard, projectPdFit, projectPlan } from "../cost/parallel.js";
import { pdKvTransferBytes, planCommunicationBytes } from "../cost/comm.js";
import { DEFAULT_LOADS, DEFAULT_PLAN } from "../cost/defaults.js";
import { classifyRoofline } from "../cost/roofline.js";
import { actionsByFormulaGroup, stageTimingSummary } from "../cost/ui.js";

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

  const memoryOptions = useCallback((targetPhase, targetLoad) => ({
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
  }), [graph, config, parameterCount, logicalParameterTotal, kvElementBytes, weightMode, frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests]);

  const cost = useMemo(() => nodeCosts && aggregateCost({
    ...memoryOptions(phase, { batch, sequence }),
    phase, visionTokens, nodeCosts,
  }), [nodeCosts, memoryOptions, phase, batch, sequence, visionTokens]);

  const accounting = cost?.memory.accounting;
  const available = machine?.memory_bytes || 0;
  const projected = useMemo(() => accounting && machine
    ? projectPlan({ graph, accounting, config, plan }) : null,
  [graph, accounting, machine, config, plan]);

  const communicationTokens = phase === "decode" ? 1 : load.chunked
    ? Math.min(sequence, load.chunkSize) : sequence;
  const communication = useMemo(() => graph && config
    ? planCommunicationBytes({ graph, config, plan, batch, tokens: communicationTokens, frameworkProfile, nodeCosts, includeGroups: true }) : null,
  [graph, config, plan, batch, communicationTokens, frameworkProfile, nodeCosts]);
  // 用户可调跨节点带宽：UI 取 GB/s，内部换算 bytes/s；仅在 interNode 开启且 > 0 时生效。
  const interNodeOverrideBytesPerSecond = interNode && interNodeBandwidth > 0 ? interNodeBandwidth * 1e9 : undefined;
  // µs → s；默认 0 时传 undefined（roofline 视为无 α，逐位等于旧下界口径）。
  const commLatencySeconds = commLatencyUs > 0 ? commLatencyUs * 1e-6 : undefined;
  const roofline = useMemo(() => cost && machine ? classifyRoofline({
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
  }, machine, { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds }) : null, [cost, machine, communication, efficiency, interNode, interNodeOverrideBytesPerSecond, commLatencySeconds]);

  // P/D Fit needs both memory ledgers. Only the active phase needs operator costs.
  const otherPhase = phase === "prefill" ? "decode" : "prefill";
  const otherLoad = loads[otherPhase] ?? DEFAULT_LOADS[otherPhase];
  const otherMemory = useMemo(() => mode === "pd" && graph && config
    ? aggregateModelMemory(memoryOptions(otherPhase, otherLoad)).memory : null,
  [mode, graph, config, memoryOptions, otherPhase, otherLoad]);
  const prefillMemory = phase === "prefill" ? cost?.memory : otherMemory;
  const decodeMemory = phase === "decode" ? cost?.memory : otherMemory;
  const pdFit = useMemo(() => mode === "pd" && prefillMemory && decodeMemory && machine
    ? projectPdFit({
      graph, prefillAccounting: prefillMemory.accounting, decodeAccounting: decodeMemory.accounting, config,
      pdPlan: { prefill_plan: plans.prefill, decode_plan: plans.decode },
      prefillChip: machine, decodeChip: machine,
    }) : null,
  [mode, prefillMemory, decodeMemory, machine, graph, config, plans]);
  const pd = useMemo(() => visible && mode === "pd" && prefillMemory && machine
    ? pdKvTransferBytes({
      totalKvBytes: prefillMemory.kvBytes, totalStateBytes: prefillMemory.stateBytes, config,
      pdPlan: {
        prefill_plan: resolveFrameworkPlan(plans.prefill, frameworkProfile, config),
        decode_plan: resolveFrameworkPlan(plans.decode, frameworkProfile, config),
      },
      prefillChip: machine, decodeChip: machine,
    }) : null,
  [visible, mode, prefillMemory, machine, config, plans, frameworkProfile]);

  // N4-逐 stage：每个功能域动作向量过 roofline，取五路 max 作为该 stage 理论时间下界。
  // 通信按 role 归属到发起算子自身的功能域（TP all-reduce→gemm、EP all-to-all→moe）；
  // PP P2P 是 stage 边界、不计入。标注为下界/估计。
  const stageRoofline = useMemo(() => {
    if (!visible || !cost?.computeComplete || !machine || !config) return [];
    const opts = { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds };
    const commByGroup = communication?.byGroup || {};
    const grouped = actionsByFormulaGroup(cost);
    const seen = new Set(grouped.map((entry) => entry.group));
    // 通信-only 域（无算力叶但发起通信）也要出现，据实呈现为通信瓶颈
    const commOnly = Object.keys(commByGroup).filter((group) => !seen.has(group)).map((group) => ({
      group,
      actions: { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 }, computeDtypes: {}, commBytes: commByGroup[group].bytes, commOps: commByGroup[group].ops },
    }));
    return [...grouped, ...commOnly].map(({ group, actions }) => {
      const result = classifyRoofline({ actions: { ...actions, commBytes: commByGroup[group]?.bytes || 0, commOps: commByGroup[group]?.ops || 0 } }, machine, opts);
      return { group, seconds: stageTimingSummary(result), bound: result.bound };
    });
  }, [visible, cost, machine, config, communication, efficiency, interNode, interNodeOverrideBytesPerSecond, commLatencySeconds]);

  const currentNodes = mode === "pd" ? nodes[phase] : nodes.centralized;
  const totalGpus = currentNodes * gpusPerNode;
  const requiredGpus = plan.tp * plan.pp * plan.dp;
  const planFitsTopology = requiredGpus <= totalGpus;
  const planInvalid = projected?.ok === false;
  const planFitsMemory = mode === "pd" ? pdFit?.[phase]?.fit : planFitsCard(projected, available);

  return {
    config, nodeCosts, plan, load, cost, projected, communication, roofline, pd, pdFit, stageRoofline,
    currentNodes, totalGpus, requiredGpus, planFitsTopology, planInvalid, planFitsMemory,
    assumptions: {
      kvElementBytes, setKvElementBytes, interNode, setInterNode, interNodeBandwidth, setInterNodeBandwidth,
      commLatencyUs, setCommLatencyUs, weightMode, setWeightMode,
      speculativeDraftTokens, setSpeculativeDraftTokens, speculativeMaxRequests, setSpeculativeMaxRequests,
    },
  };
}
