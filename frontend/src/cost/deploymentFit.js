// Unified deployment fit evaluation (plan validity x GPU topology x card VRAM)
// for both centralized and disaggregated PD modes.
import { expertShardDivisor, resolveFrameworkPlan } from "./sharding.js";
import { combineThreeValuedFit, planFitsCard, ranksAvailable } from "./capacityFit.js";
import { projectPlan, validatePlan } from "./planProjection.js";

function positiveInteger(value) {
  return Number.isInteger(value) && value > 0;
}

function positiveNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function evaluateSingleDeploymentFit({
  plan = {},
  config = {},
  frameworkProfile,
  projection,
  sideFit,
  graph,
  accounting,
  weightBytes,
  kvBytes,
  stateBytes,
  capacityBytes,
  chip,
  nodes = 1,
  gpusPerNode = 1,
  availableGpus,
} = {}) {
  const inputPlan = plan ?? projection?.plan ?? {};
  const resolvedInputPlan = frameworkProfile
    ? resolveFrameworkPlan(inputPlan, frameworkProfile, config)
    : inputPlan;
  const checked = validatePlan(resolvedInputPlan, config);
  const effectivePlan = projection?.ok && projection?.plan ? projection.plan : checked.plan;
  const ranksOk = ranksAvailable(checked.plan) && ranksAvailable(effectivePlan);
  const planValid = checked.ok && ranksOk && projection?.ok !== false;
  const errors = [...checked.errors];
  if (checked.ok && !ranksOk) {
    const planForIssue = effectivePlan || checked.plan;
    errors.push({
      code: "plan.epRanksUnavailable",
      params: {
        ep: planForIssue?.ep ?? 1,
        availableRanks: (planForIssue?.tp ?? 1) * (planForIssue?.dp ?? 1),
        requiredRanks: expertShardDivisor(planForIssue || {}).divisor,
      },
    });
  }
  const tp = effectivePlan?.tp ?? 1;
  const pp = effectivePlan?.pp ?? 1;
  const dp = effectivePlan?.dp ?? 1;
  const requiredGpus = positiveInteger(tp) && positiveInteger(pp) && positiveInteger(dp)
    ? tp * pp * dp
    : 0;
  const resolvedAvailableGpus = availableGpus != null
    ? availableGpus
    : Math.max(0, Number.isFinite(nodes) ? nodes : 0) * Math.max(0, Number.isFinite(gpusPerNode) ? gpusPerNode : 0);
  const topologyFit = requiredGpus <= resolvedAvailableGpus;
  const capacity = capacityBytes ?? chip?.memory_bytes;
  const hasCapacity = positiveNumber(capacity);

  let memoryFit = null;
  if (planValid) {
    if (sideFit) {
      memoryFit = hasCapacity ? (sideFit.fit ?? null) : null;
    } else if (projection) {
      memoryFit = planFitsCard(projection, capacity) ?? null;
    } else if (accounting || graph || weightBytes != null) {
      const computedProjection = projectPlan({
        graph, accounting, weightBytes, kvBytes, stateBytes, config, plan: resolvedInputPlan,
      });
      memoryFit = planFitsCard(computedProjection, capacity) ?? null;
    }
  }

  let deploymentFit;
  if (!planValid || !topologyFit || memoryFit === false) {
    deploymentFit = false;
  } else if (memoryFit === true) {
    deploymentFit = true;
  } else {
    deploymentFit = null;
  }

  const reasons = [];
  if (!planValid) reasons.push("invalid-plan");
  if (!topologyFit) reasons.push("insufficient-gpus");
  if (memoryFit === false) reasons.push("insufficient-memory");
  else if (!hasCapacity || (planValid && memoryFit == null)) reasons.push("unknown-capacity");

  const planExecutable = planValid && topologyFit;

  return {
    planValid,
    planExecutable,
    requiredGpus,
    availableGpus: resolvedAvailableGpus,
    memoryFit,
    topologyFit,
    deploymentFit,
    reasons,
    errors,
    plan: effectivePlan,
  };
}

/**
 * Evaluate overall deployment fit across plan validity, GPU topology, and per-card VRAM.
 * In PD mode, prefill and decode are always evaluated independently regardless of active tab.
 */
export function evaluateDeploymentFit(options = {}) {
  const {
    mode = "centralized",
    phase = "prefill",
    config = {},
    frameworkProfile,
    nodes = 1,
    gpusPerNode = 1,
  } = options;

  if (mode === "pd") {
    const prefillNodes = typeof nodes === "number" ? nodes : (nodes?.prefill ?? options.prefillNodes ?? 1);
    const decodeNodes = typeof nodes === "number" ? nodes : (nodes?.decode ?? options.decodeNodes ?? 1);
    const prefillPlan = options.plans?.prefill ?? options.pdPlan?.prefill_plan ?? options.pdPlan?.prefillPlan ?? options.prefillPlan ?? {};
    const decodePlan = options.plans?.decode ?? options.pdPlan?.decode_plan ?? options.pdPlan?.decodePlan ?? options.decodePlan ?? {};
    const prefill = evaluateSingleDeploymentFit({
      plan: prefillPlan,
      config,
      frameworkProfile,
      projection: options.prefillProjection,
      sideFit: options.pdFit?.ok ? options.pdFit.prefill : undefined,
      graph: options.graph,
      accounting: options.prefillAccounting,
      weightBytes: options.weightBytes,
      kvBytes: options.prefillKvBytes ?? options.kvBytes,
      stateBytes: options.prefillStateBytes ?? options.stateBytes,
      capacityBytes: options.prefillCapacityBytes ?? options.capacityBytes,
      chip: options.prefillChip ?? options.chip,
      nodes: prefillNodes,
      gpusPerNode,
      availableGpus: options.prefillAvailableGpus,
    });
    const decode = evaluateSingleDeploymentFit({
      plan: decodePlan,
      config,
      frameworkProfile,
      projection: options.decodeProjection,
      sideFit: options.pdFit?.ok ? options.pdFit.decode : undefined,
      graph: options.graph,
      accounting: options.decodeAccounting,
      weightBytes: options.weightBytes,
      kvBytes: options.decodeKvBytes ?? options.kvBytes,
      stateBytes: options.decodeStateBytes ?? options.stateBytes,
      capacityBytes: options.decodeCapacityBytes ?? options.capacityBytes,
      chip: options.decodeChip ?? options.chip,
      nodes: decodeNodes,
      gpusPerNode,
      availableGpus: options.decodeAvailableGpus,
    });
    const active = phase === "decode" ? decode : prefill;
    const overall = {
      planValid: prefill.planValid && decode.planValid,
      planExecutable: prefill.planExecutable && decode.planExecutable,
      requiredGpus: prefill.requiredGpus + decode.requiredGpus,
      availableGpus: prefill.availableGpus + decode.availableGpus,
      memoryFit: combineThreeValuedFit(prefill.memoryFit, decode.memoryFit),
      topologyFit: prefill.topologyFit && decode.topologyFit,
      deploymentFit: combineThreeValuedFit(prefill.deploymentFit, decode.deploymentFit),
      reasons: [...new Set([...prefill.reasons, ...decode.reasons])],
    };
    return { mode: "pd", prefill, decode, active, overall };
  }

  const centralNodes = typeof nodes === "number" ? nodes : (nodes?.centralized ?? 1);
  const active = evaluateSingleDeploymentFit({
    ...options,
    nodes: centralNodes,
    gpusPerNode,
  });
  return {
    mode: "centralized",
    ...active,
    active,
    overall: {
      planValid: active.planValid,
      planExecutable: active.planExecutable,
      requiredGpus: active.requiredGpus,
      availableGpus: active.availableGpus,
      memoryFit: active.memoryFit,
      topologyFit: active.topologyFit,
      deploymentFit: active.deploymentFit,
      reasons: active.reasons,
    },
  };
}
