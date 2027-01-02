/**
 * Unified analysis scenario normalization shared across workspace cost
 * calculation, primary node lens, and dual-canvas comparison.
 */

export function normalizeCommAssumptions(assumptions = {}) {
  const interNode = Boolean(assumptions?.interNode);
  const rawBandwidth = assumptions?.interNodeBandwidth;
  const interNodeBandwidth = interNode && rawBandwidth > 0
    ? rawBandwidth * 1e9
    : undefined;
  const rawLatencyUs = assumptions?.commLatencyUs;
  const commLatencySeconds = rawLatencyUs > 0
    ? rawLatencyUs / 1e6
    : undefined;
  return {
    interNode,
    interNodeBandwidth,
    commLatencySeconds,
  };
}

/**
 * Build the single canonical options object passed into buildNodeLens.
 * Normalizes UI units (GB/s -> bytes/s, microseconds -> seconds) once so
 * primary and compare panes cannot drift.
 */
export function buildAnalysisScenario({
  load = {},
  plan,
  efficiency,
  frameworkProfile = "neutral",
  assumptions,
  config,
  nodeCosts,
  phase = "prefill",
  availableGpus,
  dtype,
  bytesPerElement,
} = {}) {
  const comm = normalizeCommAssumptions(assumptions);
  const scenario = {
    phase,
    batch: load.batch,
    sequence: load.sequence,
    chunked: Boolean(load.chunked),
    chunkSize: load.chunkSize,
    plan,
    efficiency,
    frameworkProfile,
    interNode: comm.interNode,
    interNodeBandwidth: comm.interNodeBandwidth,
    commLatencySeconds: comm.commLatencySeconds,
    config,
    nodeCosts,
  };
  if (availableGpus !== undefined) scenario.availableGpus = availableGpus;
  if (dtype !== undefined) scenario.dtype = dtype;
  if (bytesPerElement !== undefined) scenario.bytesPerElement = bytesPerElement;
  return scenario;
}

function plansMatchForProjection(planA, planB) {
  if (planA === planB) return true;
  if (!planA || !planB) return false;
  const keys = new Set([...Object.keys(planA), ...Object.keys(planB)]);
  for (const key of keys) {
    if (planA[key] !== planB[key]) return false;
  }
  return true;
}

/**
 * Derive a comparison scenario from a base scenario by overriding only the
 * compared axis (e.g. plan). When the parallel plan is unchanged (chip
 * comparison), attaches the base prepared per-card rows so projection and
 * aggregation are reused instead of recomputed.
 */
export function deriveComparisonScenario(baseScenario, { plan, basePlan, baseLensResult, availableGpus } = {}) {
  const nextPlan = plan ?? baseScenario?.plan;
  const nextAvailableGpus = availableGpus !== undefined ? availableGpus : baseScenario?.availableGpus;
  const baseAvailableGpus = baseLensResult?.availableGpus ?? baseScenario?.availableGpus;
  const canReusePrepared = Boolean(
    baseLensResult?.ok
    && baseLensResult?.prepared
    && plansMatchForProjection(basePlan ?? baseScenario?.plan, nextPlan)
    && baseAvailableGpus === nextAvailableGpus,
  );
  return {
    ...baseScenario,
    ...(nextAvailableGpus !== undefined ? { availableGpus: nextAvailableGpus } : {}),
    plan: nextPlan,
    preparedRows: canReusePrepared ? baseLensResult.prepared : undefined,
  };
}
