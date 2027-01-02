import { useState } from "react";
import { COMPARISON_MODE } from "../diagram/compare.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_LOADS } from "../cost/defaults.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { useDeploymentDefaults } from "./useDeploymentDefaults.js";
import { useWorkspaceCost } from "./useWorkspaceCost.js";
import { usePrimaryLens } from "./usePrimaryLens.js";

/**
 * Cohesive owner for workspace deployment topology, workload, comparison mode,
 * hardware efficiency, cost analysis, and primary node lens derivation.
 */
export function useWorkspaceDeployment({
  structure,
  forwardSupported,
  chips = [],
  frameworkProfile = "neutral",
  costOpen = false,
}) {
  const costStructure = forwardSupported ? structure : null;
  const [activePhase, setActivePhase] = useState("prefill");
  const [activeMode, setActiveMode] = useState("centralized");
  const [activeMachineId, setActiveMachineId] = useState(chips?.[0]?.id || "");
  const activeChip = chips.find((chip) => chip.id === activeMachineId) || chips[0];
  const {
    plans: activePlans,
    setPlans: setActivePlans,
    nodes: activeNodes,
    setNodes: setActiveNodes,
    gpusPerNode: activeGpusPerNode,
    setGpusPerNode: setActiveGpusPerNode,
    recommendation: deploymentRecommendation,
    manual: deploymentManual,
    reset: resetDeployment,
  } = useDeploymentDefaults({ structure: costStructure, chip: activeChip, frameworkProfile });

  const [activeLoads, setActiveLoads] = useState(DEFAULT_LOADS);
  const [comparisonMode, setComparisonMode] = useState(COMPARISON_MODE.OFF);
  const [compareChipId, setCompareChipId] = useState(chips?.[1]?.id || chips?.[0]?.id || "");
  const [comparePlan, setComparePlan] = useState(DEFAULT_COMPARE_PLAN);
  const [efficiency, setEfficiency] = useState(DEFAULT_EFFICIENCY);
  const lensPhase = activeMode === "pd" ? activePhase : "prefill";

  const analysis = useWorkspaceCost({
    structure: costStructure,
    machine: activeChip,
    phase: lensPhase,
    mode: activeMode,
    plans: activePlans,
    loads: activeLoads,
    nodes: activeNodes,
    gpusPerNode: activeGpusPerNode,
    frameworkProfile,
    efficiency,
    visible: costOpen,
  });

  const { nodeLensOptions, nodeLensResult, primaryPreparedRows } = usePrimaryLens({
    structure,
    checkpointOnly: !forwardSupported,
    load: analysis.load,
    plan: analysis.plan,
    efficiency,
    frameworkProfile,
    assumptions: analysis.assumptions,
    config: analysis.config,
    nodeCosts: analysis.nodeCosts,
    lensPhase,
    activeChip,
    availableGpus: analysis.totalGpus,
  });

  return {
    activePhase,
    setActivePhase,
    activeMode,
    setActiveMode,
    activeMachineId,
    setActiveMachineId,
    activeChip,
    activePlans,
    setActivePlans,
    activeNodes,
    setActiveNodes,
    activeGpusPerNode,
    setActiveGpusPerNode,
    deploymentRecommendation,
    deploymentManual,
    resetDeployment,
    activeLoads,
    setActiveLoads,
    comparisonMode,
    setComparisonMode,
    compareChipId,
    setCompareChipId,
    comparePlan,
    setComparePlan,
    efficiency,
    setEfficiency,
    lensPhase,
    analysis,
    nodeLensOptions,
    nodeLensResult,
    primaryPreparedRows,
    nodeLens: nodeLensResult?.nodes,
  };
}
