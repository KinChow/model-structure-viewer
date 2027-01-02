import { useMemo } from "react";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../diagram/lens.js";
import { buildAnalysisScenario } from "../cost/scenario.js";

/**
 * Two-stage primary node lens cache:
 * 1) chip-independent per-card node projection (reused across chip / link / efficiency changes),
 * 2) chip-specific roofline classification.
 */
export function usePrimaryLens({
  structure,
  checkpointOnly,
  load,
  plan,
  efficiency,
  frameworkProfile,
  assumptions,
  config,
  nodeCosts,
  lensPhase,
  activeChip,
  availableGpus,
}) {
  const nodeLensOptions = useMemo(
    () => buildAnalysisScenario({
      load,
      plan,
      efficiency,
      frameworkProfile,
      assumptions,
      config,
      nodeCosts,
      phase: lensPhase,
      availableGpus,
    }),
    [
      load.batch,
      load.sequence,
      load.chunked,
      load.chunkSize,
      plan,
      efficiency,
      frameworkProfile,
      assumptions?.interNode,
      assumptions?.interNodeBandwidth,
      assumptions?.commLatencyUs,
      config,
      nodeCosts,
      lensPhase,
      availableGpus,
    ],
  );

  const primaryPreparedRows = useMemo(
    () => (checkpointOnly ? null : prepareNodeLensRows(structure, {
      phase: lensPhase,
      batch: load.batch,
      sequence: load.sequence,
      chunked: Boolean(load.chunked),
      chunkSize: load.chunkSize,
      plan,
      frameworkProfile,
      config,
      nodeCosts,
      availableGpus,
    })),
    [
      checkpointOnly,
      structure,
      lensPhase,
      load.batch,
      load.sequence,
      load.chunked,
      load.chunkSize,
      plan,
      frameworkProfile,
      config,
      nodeCosts,
      availableGpus,
    ],
  );

  const nodeLensResult = useMemo(
    () => (checkpointOnly ? null : classifyNodeLensForChip(primaryPreparedRows, activeChip, {
      efficiency,
      interNode: nodeLensOptions.interNode,
      interNodeBandwidth: nodeLensOptions.interNodeBandwidth,
      commLatencySeconds: nodeLensOptions.commLatencySeconds,
    })),
    [
      checkpointOnly,
      primaryPreparedRows,
      activeChip,
      efficiency,
      nodeLensOptions.interNode,
      nodeLensOptions.interNodeBandwidth,
      nodeLensOptions.commLatencySeconds,
    ],
  );
  return { nodeLensOptions, nodeLensResult, primaryPreparedRows };
}
