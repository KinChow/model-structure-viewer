// Pure React-free unified cost analysis engine (Facade).
// Consumed by useWorkspaceCost, CostSummary, comparison views, and export paths
// so every view derives deployment fit, max context, and roofline from one truth.
import { normalizeConfig } from "../structure/config/normalize.js";
import { resolveStructureCapabilities } from "../structure/capabilities.js";
import { graphSupportsForwardAnalysis } from "../structure/graph/selectors.js";
import { aggregateCost, aggregateModelMemory } from "./aggregate.js";
import { computeNodeCosts } from "./compute.js";
import { resolveFrameworkPlan } from "./sharding.js";
import {
  evaluateDeploymentFit,
  maxContextForStages,
  peakCardVramForStages,
  projectPdFit,
  projectPlan,
} from "./parallel.js";
import { pdKvTransferBytes, planCommunicationBytes } from "./comm.js";
import { DEFAULT_LOADS, DEFAULT_NODES, DEFAULT_PLAN } from "./defaults.js";
import { classifyRoofline, stageTimingSummary } from "./roofline.js";
import { normalizeCommAssumptions } from "./scenario.js";
import { actionsByFormulaGroup } from "./groupActions.js";

function normalizeAnalysisOptions(params = {}) {
  return {
    structure: params.structure,
    machine: params.machine,
    phase: params.phase ?? "prefill",
    mode: params.mode ?? "centralized",
    plans: params.plans ?? {},
    loads: params.loads ?? DEFAULT_LOADS,
    nodes: params.nodes ?? DEFAULT_NODES,
    gpusPerNode: params.gpusPerNode ?? 8,
    frameworkProfile: params.frameworkProfile ?? "neutral",
    efficiency: params.efficiency,
    visible: params.visible ?? true,
    memoryAssumptions: {
      kvElementBytes: params.kvElementBytes ?? 2,
      weightMode: params.weightMode ?? "actual",
      speculativeDraftTokens: params.speculativeDraftTokens ?? 0,
      speculativeMaxRequests: params.speculativeMaxRequests ?? 0,
    },
    commAssumptions: {
      interNode: params.interNode ?? false,
      interNodeBandwidth: params.interNodeBandwidth ?? 0,
      commLatencyUs: params.commLatencyUs ?? 0,
    },
  };
}

function buildMemoryOptions({
  graph, config, parameterCount, logicalParameterTotal, storageBytes, checkpointTruthStatus, checkpointCapacityUsable = true,
  kvElementBytes, weightMode, frameworkProfile, mode, speculativeDraftTokens, speculativeMaxRequests,
}, targetPhase, targetLoad) {
  return {
    graph,
    config,
    parameterCount,
    logicalParameterTotal,
    storageBytes,
    checkpointTruthStatus,
    checkpointCapacityUsable,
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

/** Build the shared memory accounting context from structure and cost assumptions. */
export function buildWorkspaceMemoryContext(structure, {
  config,
  kvElementBytes = 2,
  weightMode = "actual",
  frameworkProfile = "neutral",
  mode = "centralized",
  speculativeDraftTokens = 0,
  speculativeMaxRequests = 0,
} = {}) {
  return {
    graph: structure?.graph,
    config,
    parameterCount: structure?.summary?.parameters_by_dtype,
    logicalParameterTotal: structure?.summary?.parameters_total,
    storageBytes: structure?.summary?.parameters_storage_bytes,
    checkpointTruthStatus: structure?.source?.checkpoint_truth,
    checkpointCapacityUsable: structure?.source?.checkpoint_trust?.capacityUsable !== false,
    kvElementBytes,
    weightMode,
    frameworkProfile,
    mode,
    speculativeDraftTokens,
    speculativeMaxRequests,
  };
}

export function resolveCostStageConfig(structure) {
  const rawConfig = structure?.extra_config;
  return rawConfig ? normalizeConfig(rawConfig) : null;
}

export function computeStageNodeCosts({ graph, config, load, phase, frameworkProfile }) {
  if (!graph || !config || !graphSupportsForwardAnalysis(graph)) return null;
  const { batch, sequence, visionTokens = 1024 } = load;
  return computeNodeCosts(graph, config, { batch, sequence, phase, visionTokens, frameworkProfile });
}

export function computeStageCost({ nodeCosts, memCtx, phase, load }) {
  if (!nodeCosts) {
    if (memCtx?.graph && !graphSupportsForwardAnalysis(memCtx.graph)) {
      const { batch, sequence, visionTokens = 1024 } = load;
      return aggregateCost({
        ...buildMemoryOptions(memCtx, phase, { batch, sequence }),
        phase,
        visionTokens,
      });
    }
    return null;
  }
  const { batch, sequence, visionTokens = 1024 } = load;
  return aggregateCost({
    ...buildMemoryOptions(memCtx, phase, { batch, sequence }),
    phase,
    visionTokens,
    nodeCosts,
  });
}

export function computeStageProjection({ graph, accounting, machine, config, plan }) {
  return accounting && machine && graphSupportsForwardAnalysis(graph)
    ? projectPlan({ graph, accounting, config, plan })
    : null;
}

export function computeOtherPhaseMemory({ mode, graph, config, memCtx, otherPhase, otherLoad }) {
  return mode === "pd" && graph && config && graphSupportsForwardAnalysis(graph)
    ? aggregateModelMemory(buildMemoryOptions(memCtx, otherPhase, otherLoad)).memory
    : null;
}

function unsupportedPhaseFit(plan, nodesCount, gpusPerNode, reason) {
  const tp = plan?.tp ?? 1;
  const pp = plan?.pp ?? 1;
  const dp = plan?.dp ?? 1;
  const requiredGpus = tp * pp * dp;
  const availableGpus = Math.max(0, Number.isFinite(nodesCount) ? nodesCount : 0)
    * Math.max(0, Number.isFinite(gpusPerNode) ? gpusPerNode : 0);
  return {
    planValid: false,
    planExecutable: false,
    requiredGpus,
    availableGpus,
    memoryFit: null,
    topologyFit: requiredGpus <= availableGpus,
    deploymentFit: null,
    reasons: [reason || "forward-unsupported"],
    errors: [{ code: "cost.forwardUnsupported", params: { reason: reason || "forward-unsupported" } }],
    plan,
  };
}

function buildUnsupportedWorkspaceAnalysis({
  capabilities,
  config,
  cost,
  plan,
  plans,
  load,
  mode,
  phase,
  nodes,
  gpusPerNode,
}) {
  const currentNodes = mode === "pd" ? (nodes?.[phase] ?? 1) : (nodes?.centralized ?? 1);
  const activeFit = unsupportedPhaseFit(plan, currentNodes, gpusPerNode, capabilities.reason);
  const deploymentFit = mode === "pd"
    ? (() => {
      const prefillFit = unsupportedPhaseFit(plans?.prefill ?? DEFAULT_PLAN, nodes?.prefill ?? 1, gpusPerNode, capabilities.reason);
      const decodeFit = unsupportedPhaseFit(plans?.decode ?? DEFAULT_PLAN, nodes?.decode ?? 1, gpusPerNode, capabilities.reason);
      const active = phase === "decode" ? decodeFit : prefillFit;
      return {
        mode: "pd",
        prefill: prefillFit,
        decode: decodeFit,
        active,
        overall: {
          planValid: false,
          planExecutable: false,
          requiredGpus: prefillFit.requiredGpus + decodeFit.requiredGpus,
          availableGpus: prefillFit.availableGpus + decodeFit.availableGpus,
          memoryFit: null,
          topologyFit: prefillFit.topologyFit && decodeFit.topologyFit,
          deploymentFit: null,
          reasons: [capabilities.reason || "forward-unsupported"],
        },
      };
    })()
    : {
      mode: "centralized",
      ...activeFit,
      active: activeFit,
      overall: {
        planValid: false,
        planExecutable: false,
        requiredGpus: activeFit.requiredGpus,
        availableGpus: activeFit.availableGpus,
        memoryFit: null,
        topologyFit: activeFit.topologyFit,
        deploymentFit: null,
        reasons: activeFit.reasons,
      },
    };
  const unknownRoofline = {
    dtype: "bf16",
    overlapUpperBound: true,
    bound: "unknown",
    arithmeticIntensity: null,
    ridgePoint: null,
    times: { matrix: null, vector: null, sfu: null, memory: null, comm: null },
    bytesMoved: null,
    missing: ["forward_graph"],
  };
  return {
    capabilities,
    forwardSupported: false,
    config,
    nodeCosts: [],
    plan,
    load,
    cost,
    projected: { ok: false, errors: [{ code: "cost.forwardUnsupported", params: { reason: capabilities.reason } }], stages: [] },
    communication: null,
    roofline: unknownRoofline,
    pd: null,
    pdFit: null,
    deploymentFit,
    stageRoofline: [],
    currentNodes,
    totalGpus: activeFit.availableGpus,
    requiredGpus: activeFit.requiredGpus,
    planFitsTopology: activeFit.topologyFit,
    planInvalid: true,
    planExecutable: false,
    planFitsMemory: null,
    peakCardVram: null,
    maxContext: null,
    hypotheticalMaxContext: null,
  };
}

function buildStageRooflineSummary({ cost, machine, communication, opts }) {
  const commByGroup = communication?.byGroup || {};
  const grouped = actionsByFormulaGroup(cost);
  const seen = new Set(grouped.map((entry) => entry.group));
  const commOnly = Object.keys(commByGroup).filter((group) => !seen.has(group)).map((group) => ({
    group,
    actions: {
      matrix: 0,
      vector: 0,
      sfu: 0,
      bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 },
      computeDtypes: {},
      commBytes: commByGroup[group].bytes,
      commOps: commByGroup[group].ops,
    },
  }));
  return [...grouped, ...commOnly].map(({ group, actions }) => {
    const result = classifyRoofline({
      actions: {
        ...actions,
        commBytes: commByGroup[group]?.bytes || 0,
        commOps: commByGroup[group]?.ops || 0,
      },
    }, machine, opts);
    return { group, seconds: stageTimingSummary(result), bound: result.bound };
  });
}

export function assembleWorkspaceCostAnalysis({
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
  interNode = false,
  interNodeBandwidth = 0,
  commLatencyUs = 0,
  config,
  plan,
  load,
  nodeCosts,
  cost,
  projected,
  otherMemory,
}) {
  const graph = structure?.graph;
  const capabilities = resolveStructureCapabilities(structure);
  const { batch, sequence } = load;
  const accounting = cost?.memory?.accounting;
  const available = machine?.memory_bytes || 0;

  if (!capabilities.forward) {
    return buildUnsupportedWorkspaceAnalysis({
      capabilities, config, cost, plan, plans, load, mode, phase, nodes, gpusPerNode,
    });
  }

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

  const {
    interNodeBandwidth: interNodeOverrideBytesPerSecond,
    commLatencySeconds,
  } = normalizeCommAssumptions({ interNode, interNodeBandwidth, commLatencyUs });
  const roofline = cost && machine ? classifyRoofline({
    actions: cost.actions && {
      ...cost.actions,
      matrixTf32: cost.actions.matrixTf32 ?? cost.actions.computeDtypes?.tf32 ?? 0,
      bytes: {
        weights: cost.memory.weightBytes == null ? null : cost.actions.weights,
        actIn: cost.actions.actIn,
        actOut: cost.actions.actOut,
        kvRead: cost.actions.kvRead,
        indexRead: cost.actions.indexRead,
      },
      commBytes: communication?.totalBytes || 0,
      commOps: communication?.totalOps || 0,
    },
  }, machine, { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds }) : null;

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
      prefillAccounting: prefillMemory.accounting,
      config,
      pdPlan: { prefill_plan: prefillPlan, decode_plan: decodePlan },
      prefillChip: machine,
      decodeChip: machine,
      interNode,
      interNodeBandwidth: interNodeOverrideBytesPerSecond,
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

  const stageRoofline = visible && cost?.computeComplete && machine && config
    ? buildStageRooflineSummary({
      cost,
      machine,
      communication,
      opts: { dtype: "bf16", efficiency, interNode, interNodeBandwidth: interNodeOverrideBytesPerSecond, commLatencySeconds },
    })
    : [];

  const activeFit = deploymentFit.active;
  const currentNodes = mode === "pd" ? (nodes?.[phase] ?? 1) : (nodes?.centralized ?? 1);
  const planExecutable = Boolean(activeFit.planValid && activeFit.topologyFit);
  const hypotheticalMaxContext = projected?.ok
    ? maxContextForStages(projected.stages, { capacityBytes: available, sequence: load.sequence })
    : null;
  // Hardware max context requires BOTH a valid parallel plan AND sufficient GPUs on the current
  // hardware topology. Hypothetical sharding stays separate for reference when not executable.
  const maxContext = planExecutable ? hypotheticalMaxContext : null;
  const peakCardVram = projected?.ok ? peakCardVramForStages(projected.stages) : null;

  return {
    capabilities,
    forwardSupported: true,
    config,
    nodeCosts: cost?.nodes ?? nodeCosts,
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
    planExecutable,
    planFitsMemory: activeFit.memoryFit,
    peakCardVram,
    maxContext,
    hypotheticalMaxContext,
  };
}

/**
 * Unified pure analysis facade: computes config, node costs, memory accounting,
 * parallel projection, communication, roofline, deployment fit, and max context.
 */
export function analyzeModel(params = {}) {
  const opts = normalizeAnalysisOptions(params);
  const { structure, machine, phase, mode, plans, loads, frameworkProfile, memoryAssumptions, commAssumptions } = opts;
  const graph = structure?.graph;
  const config = resolveCostStageConfig(structure);
  const load = loads?.[phase] ?? DEFAULT_LOADS[phase] ?? DEFAULT_LOADS.prefill;
  const rawPlan = plans?.[phase] ?? DEFAULT_PLAN;
  const plan = resolveFrameworkPlan(rawPlan, frameworkProfile, config ?? {});
  const nodeCosts = computeStageNodeCosts({ graph, config, load, phase, frameworkProfile });
  const memCtx = buildWorkspaceMemoryContext(structure, {
    config,
    frameworkProfile,
    mode,
    ...memoryAssumptions,
  });
  const cost = computeStageCost({ nodeCosts, memCtx, phase, load });
  const projected = computeStageProjection({
    graph,
    accounting: cost?.memory?.accounting,
    machine,
    config,
    plan,
  });
  const otherPhase = phase === "prefill" ? "decode" : "prefill";
  const otherLoad = loads?.[otherPhase] ?? DEFAULT_LOADS[otherPhase];
  const otherMemory = computeOtherPhaseMemory({ mode, graph, config, memCtx, otherPhase, otherLoad });

  return assembleWorkspaceCostAnalysis({
    ...opts,
    ...commAssumptions,
    config,
    plan,
    load,
    nodeCosts,
    cost,
    projected,
    otherMemory,
  });
}
