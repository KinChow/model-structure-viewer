import { useMemo, useState } from "react";
import { resolveFrameworkPlan } from "../cost/sharding.js";
import { DEFAULT_LOADS, DEFAULT_PLAN } from "../cost/defaults.js";
import {
  analyzeModel,
  assembleWorkspaceCostAnalysis,
  buildWorkspaceMemoryContext,
  computeOtherPhaseMemory,
  computeStageCost,
  computeStageNodeCosts,
  computeStageProjection,
  resolveCostStageConfig,
} from "../cost/analyzeModel.js";

export {
  computeOtherPhaseMemory,
  computeStageCost,
  computeStageNodeCosts,
  computeStageProjection,
  resolveCostStageConfig,
};

/**
 * Pure calculation core behind useWorkspaceCost; delegates to the unified
 * React-free analyzeModel facade so UI, comparison, and export share one truth.
 */
export function computeWorkspaceCostAnalysis(params = {}) {
  return analyzeModel(params);
}

export function useWorkspaceCost({
  structure, machine, phase, mode, plans, loads, nodes, gpusPerNode,
  frameworkProfile, efficiency, visible,
}) {
  const [kvElementBytes, setKvElementBytes] = useState(2);
  const [interNode, setInterNode] = useState(false);
  const [interNodeBandwidth, setInterNodeBandwidth] = useState(0);
  const [commLatencyUs, setCommLatencyUs] = useState(0);
  const [weightMode, setWeightMode] = useState("actual");
  const [speculativeDraftTokens, setSpeculativeDraftTokens] = useState(0);
  const [speculativeMaxRequests, setSpeculativeMaxRequests] = useState(0);

  const graph = structure?.graph;
  const parameterCount = structure?.summary?.parameters_by_dtype;
  const logicalParameterTotal = structure?.summary?.parameters_total;
  const storageBytes = structure?.summary?.parameters_storage_bytes;
  const checkpointTruthStatus = structure?.source?.checkpoint_truth;

  const config = useMemo(() => resolveCostStageConfig(structure), [structure?.extra_config]);
  const load = loads[phase] ?? DEFAULT_LOADS[phase];
  const rawPlan = plans[phase] ?? DEFAULT_PLAN;
  const plan = useMemo(
    () => resolveFrameworkPlan(rawPlan, frameworkProfile, config ?? {}),
    [rawPlan, frameworkProfile, config],
  );
  const nodeCosts = useMemo(
    () => computeStageNodeCosts({ graph, config, load, phase, frameworkProfile }),
    [graph, config, load.batch, load.sequence, load.visionTokens, phase, frameworkProfile],
  );
  const memCtx = useMemo(() => buildWorkspaceMemoryContext(structure, {
    config,
    kvElementBytes,
    weightMode,
    frameworkProfile,
    mode,
    speculativeDraftTokens,
    speculativeMaxRequests,
  }), [
    structure, config, kvElementBytes, weightMode, frameworkProfile, mode,
    speculativeDraftTokens, speculativeMaxRequests,
  ]);
  const cost = useMemo(
    () => computeStageCost({ nodeCosts, memCtx, phase, load }),
    [nodeCosts, memCtx, phase, load.batch, load.sequence, load.visionTokens],
  );
  const accounting = cost?.memory?.accounting;
  // Projection depends only on graph, accounting, config, and plan (NOT chip),
  // so switching chips with an identical parallel plan reuses the projection.
  const projected = useMemo(
    () => computeStageProjection({ graph, accounting, machine: Boolean(machine), config, plan }),
    [graph, accounting, Boolean(machine), config, plan],
  );
  const otherPhase = phase === "prefill" ? "decode" : "prefill";
  const otherLoad = loads[otherPhase] ?? DEFAULT_LOADS[otherPhase];
  const otherMemory = useMemo(
    () => computeOtherPhaseMemory({ mode, graph, config, memCtx, otherPhase, otherLoad }),
    [mode, graph, config, memCtx, otherPhase, otherLoad],
  );

  const analysis = useMemo(() => assembleWorkspaceCostAnalysis({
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
    interNode,
    interNodeBandwidth,
    commLatencyUs,
    config,
    plan,
    load,
    nodeCosts,
    cost,
    projected,
    otherMemory,
  }), [
    structure, machine, phase, mode, plans, loads, nodes, gpusPerNode,
    frameworkProfile, efficiency, visible, interNode, interNodeBandwidth,
    commLatencyUs, config, plan, load, nodeCosts, cost, projected, otherMemory,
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
