// Per-card and per-stage TP/PP/EP/DP resource projection with cached weight-ledger
// projections and sparse stage-scope scanning.
import { graphSupportsForwardAnalysis } from "../structure/graph/selectors.js";
import { graphWeightLedger } from "./memory.js";
import { childResidentRepeat, isDiagnosticNode, walkStructure } from "./traverse.js";
import { LAYER_INDEX_RE } from "../shared/modulePath.js";
import { declaredWeightBytesPerCard, expertShardDivisor, resolveFrameworkPlan } from "./sharding.js";
import { normalizeParallelPlan } from "./parallelPlan.js";
import { quantizationConfigOf } from "./quantBytes.js";
import { addNullable, divideComputeDtypes, extractComputeDtypes } from "./nullable.js";
import {
  layerSpanForNode,
  stageIndexForNonLayerPath,
  stageLayerBounds,
  stageOverlapsForSpan,
  stageSharesForScope,
} from "./stagePlacement.js";
import { planFitsCard, stagePeakVramBytes, validatePdPlan } from "./capacityFit.js";

function positiveInteger(value) {
  return Number.isInteger(value) && value > 0;
}

function positiveNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

/** Validate and normalize a parallel plan against model configuration. */
export function validatePlan(plan = {}, config = {}) {
  return normalizeParallelPlan(plan, config);
}

/** Per-card KV cache bytes: GQA = min(TP, kv_heads), MLA unsharded, DP-attention replicated. */
export function kvBytesPerCard(totalKvBytes, config = {}, plan = {}) {
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { bytes: null, shardFactor: null, errors: checked.errors };
  const { tp, attnMode } = checked.plan;
  const isMla = config.kvLoraRank != null && config.qkRopeHeadDim != null;
  const shardFactor = isMla || attnMode === "dp"
    ? 1
    : Math.min(tp, config.kvHeads || config.attentionHeads || 1);
  const keepRatio = checked.plan.kvKeepRatio ?? 1;
  const bytes = typeof totalKvBytes === "number" && Number.isFinite(totalKvBytes) && totalKvBytes >= 0
    ? (totalKvBytes / shardFactor) * keepRatio
    : null;
  return { bytes, shardFactor, keepRatio, errors: [] };
}

/** KDA / linear-attention request state is sharded with attention TP, replicated under DP-attention. */
export function stateBytesPerCard(totalStateBytes, config = {}, plan = {}) {
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { bytes: null, shardFactor: null, errors: checked.errors };
  const shardFactor = checked.plan.attnMode === "dp" ? 1 : checked.plan.tp;
  const bytes = typeof totalStateBytes === "number" && Number.isFinite(totalStateBytes) && totalStateBytes >= 0
    ? totalStateBytes / shardFactor
    : null;
  return { bytes, shardFactor, errors: [] };
}

function stateBytesForLayerRange(graph, totalStateBytes, start = 0, end = -1) {
  if (!graph?.nodes?.length || end < start) return 0;
  let selected = 0;
  let total = 0;
  walkStructure(graph, ({ node, multiplier }) => {
    const elements = (node?.attributes?.state_elements || 0) * multiplier;
    if (!elements) return;
    total += elements;
    const match = String(node?.id || "").match(LAYER_INDEX_RE);
    const layer = match ? Number(match[1]) : null;
    if (layer != null && layer >= start && layer <= end) selected += elements;
  });
  if (!total) return 0;
  return totalStateBytes * selected / total;
}

/** Project node weight bytes onto a single card according to declared weightMatrices sharding. */
export function weightBytesPerCard(totalBytes, node, plan = {}) {
  const declaration = node?.attributes?.weightMatrices;
  if (Array.isArray(declaration) && declaration.length > 0) {
    return declaredWeightBytesPerCard(totalBytes, declaration, plan, node);
  }
  if (totalBytes > 0) {
    return { bytes: totalBytes, divisor: 1, axis: "unknown" };
  }
  return { bytes: 0, divisor: 1, axis: "replicated" };
}

function activationSplitOf(node) {
  const groups = node?.attributes?.weightMatrices;
  if (!Array.isArray(groups) || groups.length === 0) return null;
  const dominant = groups.reduce((best, group) => {
    const elements = (group.count ?? 1) * (group.matrices ?? 1) * (group.out || 0) * (group.in || 0);
    if (!best || elements > best.elements) return { split: group.split || null, elements };
    return best;
  }, null);
  return dominant?.split || null;
}

/** Project a single graph node's theoretical compute and memory traffic onto one rank. */
export function nodeCostPerCard(cost = {}, node, plan = {}) {
  const projection = weightBytesPerCard(cost.weightBytes || 0, node, plan);
  const tp = plan.tp ?? plan.TP ?? 1;
  const split = activationSplitOf(node);
  const actInDivisor = split === "input" ? tp : 1;
  const actOutDivisor = split === "output" ? tp : 1;
  const divide = (value, divisor) => (value == null ? value : value / divisor);
  const rawDtypes = cost.actions ? extractComputeDtypes(cost.actions) : null;
  const projectedDtypes = rawDtypes && Object.keys(rawDtypes).length > 0
    ? divideComputeDtypes(rawDtypes, projection.divisor)
    : {};
  const actions = cost.actions ? {
    matrix: divide(cost.actions.matrix, projection.divisor),
    vector: divide(cost.actions.vector, projection.divisor),
    sfu: divide(cost.actions.sfu, projection.divisor),
    ...(cost.actions.computeDtype ? { computeDtype: cost.actions.computeDtype } : {}),
    computeDtypes: projectedDtypes,
    ...(cost.actions.matrixTf32 != null ? { matrixTf32: divide(cost.actions.matrixTf32, projection.divisor) } : {}),
    bytes: {
      weights: divide(cost.actions.bytes?.weights, projection.divisor),
      actIn: divide(cost.actions.bytes?.actIn, actInDivisor),
      actOut: divide(cost.actions.bytes?.actOut, actOutDivisor),
      ...(Object.hasOwn(cost.actions.bytes ?? {}, "kvRead")
        ? { kvRead: divide(cost.actions.bytes.kvRead, actInDivisor) } : {}),
      ...(Object.hasOwn(cost.actions.bytes ?? {}, "indexRead")
        ? { indexRead: divide(cost.actions.bytes.indexRead, actInDivisor) } : {}),
    },
    commBytes: cost.actions.commBytes ?? null,
  } : undefined;
  return {
    ...cost,
    ...(actions ? { actions } : {}),
    macs: divide(cost.macs, projection.divisor),
    weightBytes: cost.weightBytes === null ? null : projection.bytes,
    actInBytes: divide(cost.actInBytes, actInDivisor),
    actOutBytes: divide(cost.actOutBytes, actOutDivisor),
    projection: { axis: projection.axis, divisor: projection.divisor, split },
  };
}

/** Average and worst-rank expert weight residency across EP ranks. */
export function expertWeightRange(totalBytes, experts, ep = 1) {
  if (!Number.isFinite(totalBytes) || totalBytes < 0 || !positiveInteger(experts) || !positiveInteger(ep)) {
    return { averageBytes: null, worstBytes: null, expertsPerRank: null };
  }
  const expertsPerRank = Math.ceil(experts / ep);
  return {
    averageBytes: totalBytes / ep,
    worstBytes: (totalBytes / experts) * expertsPerRank,
    expertsPerRank,
  };
}

const MAX_PROJECTION_CACHE_PER_LEDGER = 8;
const weightProjectionsByLedger = new WeakMap();

function weightStagesForPlan(graph, targetWeightBytes, layerCount, plan, quant = null) {
  const weights = graphWeightLedger(graph, { quant });
  let cache = weightProjectionsByLedger.get(weights);
  if (!cache) {
    cache = new Map();
    weightProjectionsByLedger.set(weights, cache);
  }
  const cacheKey = `${JSON.stringify(plan)}|${targetWeightBytes === null ? "null" : targetWeightBytes}|${layerCount ?? ""}`;
  if (cache.has(cacheKey)) {
    const hit = cache.get(cacheKey);
    cache.delete(cacheKey);
    cache.set(cacheKey, hit);
    return hit;
  }
  const remember = (stages) => {
    cache.set(cacheKey, stages);
    if (cache.size > MAX_PROJECTION_CACHE_PER_LEDGER) {
      cache.delete(cache.keys().next().value);
    }
    return stages;
  };
  const { pp, dp } = plan;
  if (targetWeightBytes === null) {
    const stages = Array.from({ length: pp }, (_, stage) => ({
      stage, ranks: plan.tp * dp, weightBytes: null, kvBytes: 0, stateBytes: 0, dpRanks: dp,
      expertWeightBytes: null, expertCount: null,
    }));
    return remember(stages);
  }
  const naturalWeightBytes = weights.graphBytes;
  const weightScale = Number.isFinite(targetWeightBytes) && targetWeightBytes >= 0 && naturalWeightBytes > 0
    ? targetWeightBytes / naturalWeightBytes : 1;
  const stages = Array.from({ length: pp }, (_, stage) => ({
    stage, ranks: plan.tp * dp, weightBytes: 0, kvBytes: 0, stateBytes: 0, dpRanks: dp,
    expertWeightBytes: 0, expertCount: null,
  }));

  if (graph?.nodes?.length) {
    walkStructure(graph, ({ node, path: nodeId, diagnostic, parentContext }) => {
      if (diagnostic || isDiagnosticNode(node) || node?.attributes?.weight_resident === false) {
        return { skip: true, repeat: 0, layerSpan: null };
      }
      if (parentContext?.skip) return parentContext;
      const inheritedRepeat = parentContext ? parentContext.repeat : 1;
      const inheritedLayerSpan = parentContext ? parentContext.layerSpan : null;
      const path = String(node?.id || "").toLowerCase();
      const ownLayerSpan = layerSpanForNode(node);
      const layerSpan = ownLayerSpan || inheritedLayerSpan;
      const ownBytes = weights.byPath.get(nodeId) ?? 0;
      const epGroups = Array.isArray(node?.attributes?.weightMatrices)
        ? node.attributes.weightMatrices.filter((group) => group.class === "ep")
        : [];
      const isExpert = epGroups.length > 0;
      const declaredCount = isExpert
        ? Math.max(...epGroups.map((group) => group.count ?? 1))
        : null;
      const foldedSpans = weights.byPathSpans?.get(nodeId);
      if (foldedSpans && layerSpan && layerCount) {
        for (const span of foldedSpans) {
          const rawPerLayer = span.bytesPerLayer * weightScale;
          const projectedPerLayer = rawPerLayer === 0 ? 0 : weightBytesPerCard(rawPerLayer, node, plan).bytes;
          for (const { stage: stageIdx, overlap } of stageOverlapsForSpan(span, layerCount, pp)) {
            const stage = stages[stageIdx];
            stage.weightBytes += projectedPerLayer * overlap;
            if (isExpert) {
              stage.expertWeightBytes += rawPerLayer * overlap;
              if (declaredCount) stage.expertCount = declaredCount;
            }
          }
        }
      } else {
        const rawWeight = ownBytes * inheritedRepeat * weightScale;
        const projected = rawWeight === 0 ? 0 : weightBytesPerCard(rawWeight, node, plan).bytes;
        if (layerSpan && layerCount) {
          for (const { stage: stageIdx, overlap } of stageOverlapsForSpan(layerSpan, layerCount, pp)) {
            const stage = stages[stageIdx];
            stage.weightBytes += projected * overlap;
            if (isExpert) {
              stage.expertWeightBytes += rawWeight * overlap;
              if (declaredCount) stage.expertCount = declaredCount;
            }
          }
        } else {
          const stage = stageIndexForNonLayerPath(path, pp);
          stages[stage].weightBytes += projected;
          if (isExpert) {
            stages[stage].expertWeightBytes += rawWeight;
            if (declaredCount) stages[stage].expertCount = declaredCount;
          }
        }
      }
      const layerRepeatHandled = Boolean(ownLayerSpan);
      const childMultiplier = childResidentRepeat(node, inheritedRepeat, { repeatHandled: layerRepeatHandled });
      return { skip: false, repeat: childMultiplier, layerSpan };
    });
  }
  return remember(stages);
}

/** Project node weights, KV, and state onto PP stages using the graph's layer structure. */
export function projectNodePlan({ graph, targetWeightBytes, kvBytes = 0, stateBytes = 0, config = {}, plan = {} } = {}) {
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { ok: false, errors: checked.errors, stages: [] };
  const { pp } = checked.plan;
  const quant = config.targetPrecision ? null : quantizationConfigOf(config);
  const stages = weightStagesForPlan(graph, targetWeightBytes, config.layers, checked.plan, quant).map((stage) => ({ ...stage }));
  const kv = kvBytesPerCard(kvBytes, config, checked.plan);
  const state = stateBytesPerCard(stateBytes, config, checked.plan);
  for (const stage of stages) {
    const bounds = config.layers ? stageLayerBounds(stage.stage, config.layers, pp) : null;
    const stageLayers = bounds ? Math.max(0, bounds.end - bounds.start + 1) : 0;
    stage.kvBytes = kv.bytes == null
      ? null
      : (config.layers ? kv.bytes * stageLayers / config.layers : kv.bytes / pp);
    stage.stateBytes = state.bytes == null
      ? null
      : config.layers
        ? (state.bytes === 0 ? 0 : state.bytes * (stateBytesForLayerRange(graph, stateBytes, bounds.start, bounds.end) / Math.max(stateBytes, 1)))
        : state.bytes / pp;
    const sharding = expertShardDivisor(checked.plan);
    const expertRange = stage.expertWeightBytes == null
      ? { averageBytes: null, worstBytes: null }
      : expertWeightRange(stage.expertWeightBytes / sharding.moeTp, stage.expertCount ?? config.experts, sharding.setDegree);
    stage.expertWeightAverageBytes = expertRange.averageBytes;
    stage.expertWeightWorstBytes = expertRange.worstBytes;
    stage.weightAverageBytes = stage.weightBytes;
    stage.weightWorstBytes = stage.weightBytes == null
      ? null
      : expertRange.averageBytes != null
        ? stage.weightBytes - expertRange.averageBytes + expertRange.worstBytes
        : stage.weightBytes;
    stage.totalBytes = addNullable(addNullable(stage.weightBytes, stage.kvBytes), stage.stateBytes);
    stage.averageTotalBytes = stage.totalBytes;
    const expertDelta = stage.weightWorstBytes === null
      ? null
      : (stage.weightWorstBytes != null && stage.weightBytes != null ? stage.weightWorstBytes - stage.weightBytes : 0);
    stage.worstTotalBytes = addNullable(stage.totalBytes, expertDelta);
    delete stage.expertWeightBytes;
    delete stage.expertCount;
  }
  return { ok: true, errors: [], plan: checked.plan, stages, kvShardFactor: kv.shardFactor };
}

/** Project accounting pools, buffers, and weights onto PP stages for downstream Fit & Max Context. */
export function projectPlan({ graph, accounting, weightBytes = 0, kvBytes = 0, stateBytes = 0, config = {}, plan = {} } = {}) {
  if (graph && !graphSupportsForwardAnalysis(graph)) {
    return { ok: false, errors: [{ code: "cost.forwardUnsupported" }], stages: [] };
  }
  if (accounting) {
    const effective = resolveFrameworkPlan(plan, accounting.framework, config);
    const projection = projectPlan({
      graph,
      weightBytes: accounting.total.weightBytes,
      config: accounting.targetPrecision ? { ...config, targetPrecision: accounting.targetPrecision } : config,
      plan: effective,
    });
    if (!projection.ok) return projection;
    const pp = projection.plan.pp;
    const kv = kvBytesPerCard(0, config, projection.plan);
    const state = stateBytesPerCard(0, config, projection.plan);
    for (const stage of projection.stages) {
      stage.kvBytes = 0;
      stage.boundedKvBytes = 0;
      stage.stateBytes = 0;
      stage.speculativeStateBytes = 0;
      stage.bufferBytes = 0;
    }
    for (const pool of accounting.pools) {
      const shares = stageSharesForScope(pool.scope, config.layers || (pool.scope?.end ?? 0) + 1, pp);
      for (const { stage: stageIndex, share } of shares) {
        if (!(share > 0)) continue;
        const stage = projection.stages[stageIndex];
        if (!stage) continue;
        const poolKv = pool.kvBytes != null && Number.isFinite(pool.kvBytes) && pool.kvBytes >= 0 ? pool.kvBytes : null;
        const poolBounded = pool.boundedKvBytes != null && Number.isFinite(pool.boundedKvBytes) && pool.boundedKvBytes >= 0 ? pool.boundedKvBytes : null;
        const poolState = pool.stateBytes != null && Number.isFinite(pool.stateBytes) && pool.stateBytes >= 0 ? pool.stateBytes : null;
        const poolSpecState = pool.speculativeStateBytes != null && Number.isFinite(pool.speculativeStateBytes) && pool.speculativeStateBytes >= 0 ? pool.speculativeStateBytes : null;
        stage.kvBytes = addNullable(
          stage.kvBytes,
          poolKv == null || kv.shardFactor == null ? null : (poolKv * share / kv.shardFactor) * kv.keepRatio,
        );
        stage.boundedKvBytes = addNullable(
          stage.boundedKvBytes,
          poolBounded == null || kv.shardFactor == null ? null : (poolBounded * share / kv.shardFactor) * kv.keepRatio,
        );
        stage.stateBytes = addNullable(
          stage.stateBytes,
          poolState == null || state.shardFactor == null ? null : poolState * share / state.shardFactor,
        );
        stage.speculativeStateBytes = addNullable(
          stage.speculativeStateBytes,
          poolSpecState == null || state.shardFactor == null ? null : poolSpecState * share / state.shardFactor,
        );
      }
    }
    for (const buffer of accounting.buffers) {
      const shares = stageSharesForScope(buffer.scope, config.layers || (buffer.scope?.end ?? 0) + 1, pp);
      for (const { stage: stageIndex, share } of shares) {
        if (!(share > 0)) continue;
        const stage = projection.stages[stageIndex];
        if (!stage) continue;
        const bufBytes = buffer.bytes != null && Number.isFinite(buffer.bytes) && buffer.bytes >= 0 ? buffer.bytes : null;
        stage.bufferBytes = addNullable(
          stage.bufferBytes,
          bufBytes == null ? null : bufBytes * share,
        );
      }
    }
    for (const stage of projection.stages) {
      if (accounting.unattributedWeightBytes > 0 && stage.weightBytes != null) {
        const gap = Math.min(accounting.unattributedWeightBytes, accounting.total.weightBytes);
        const ranks = stage.ranks * pp;
        stage.placementUncertainty = gap * (1 - 1 / ranks);
      }
      stage.totalBytes = [
        stage.weightBytes,
        stage.kvBytes,
        stage.stateBytes,
        stage.speculativeStateBytes,
        stage.bufferBytes,
      ].reduce((sum, value) => addNullable(sum, value), 0);
      stage.averageTotalBytes = stage.totalBytes;
      const expertDelta = stage.weightWorstBytes === null
        ? null
        : (stage.weightWorstBytes != null && stage.weightBytes != null ? stage.weightWorstBytes - stage.weightBytes : 0);
      stage.worstTotalBytes = addNullable(stage.totalBytes, expertDelta);
    }
    return { ...projection, accounting };
  }
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { ok: false, errors: checked.errors, stages: [] };
  const { pp, dp } = checked.plan;
  if (graph?.nodes?.length) {
    const projected = projectNodePlan({ graph, targetWeightBytes: weightBytes, kvBytes, stateBytes, config, plan: checked.plan });
    if (weightBytes == null || projected.stages.some((stage) => stage.weightBytes > 0) || weightBytes <= 0) return projected;
  }
  const kv = kvBytesPerCard(kvBytes, config, checked.plan);
  const state = stateBytesPerCard(stateBytes, config, checked.plan);
  const perStageWeight = weightBytes == null ? null : weightBytes / pp;
  return {
    ok: true,
    errors: [],
    plan: checked.plan,
    fallbackEnvelope: pp > 1,
    stages: Array.from({ length: pp }, (_, stage) => {
      const kvStage = kv.bytes;
      const stateStage = state.bytes == null ? null : state.bytes / pp;
      const totalBytes = addNullable(addNullable(perStageWeight, kvStage), stateStage);
      return {
        stage,
        ranks: checked.plan.tp * dp,
        weightBytes: perStageWeight,
        kvBytes: kvStage,
        stateBytes: stateStage,
        dpRanks: dp,
        kvScope: pp > 1 ? "conservative-no-graph" : "single-stage",
        totalBytes,
        averageTotalBytes: totalBytes,
        worstTotalBytes: totalBytes,
      };
    }),
  };
}

/** Disaggregated PD per-stage fit projection for prefill and decode pools. */
export function projectPdFit({
  graph, prefillAccounting, decodeAccounting, weightBytes = 0, kvBytes = 0,
  prefillKvBytes, decodeKvBytes, stateBytes = 0, prefillStateBytes, decodeStateBytes,
  config = {}, pdPlan = {}, prefillChip, decodeChip,
} = {}) {
  if (prefillAccounting || decodeAccounting) {
    pdPlan = {
      prefill_plan: resolveFrameworkPlan(pdPlan.prefill_plan || pdPlan.prefillPlan, prefillAccounting?.framework, config),
      decode_plan: resolveFrameworkPlan(pdPlan.decode_plan || pdPlan.decodePlan, decodeAccounting?.framework, config),
    };
  }
  const checked = validatePdPlan(pdPlan, config);
  if (!checked.ok) return { ok: false, errors: checked.errors, prefill: null, decode: null };
  function side(plan, chip, sideKvBytes, sideStateBytes, accounting) {
    const projection = projectPlan({ graph, accounting, weightBytes, kvBytes: sideKvBytes, stateBytes: sideStateBytes, config, plan });
    const capacity = chip?.memory_bytes;
    const stages = projection.stages.map((stage) => {
      const totalBytes = stage.totalBytes;
      const worstTotalBytes = stagePeakVramBytes(stage);
      return {
        ...stage,
        totalBytes,
        worstTotalBytes,
        averageFit: positiveNumber(capacity) && Number.isFinite(totalBytes) ? totalBytes <= capacity : null,
        fit: planFitsCard({ ...projection, stages: [stage] }, capacity),
        worstFit: positiveNumber(capacity) && Number.isFinite(worstTotalBytes) ? worstTotalBytes <= capacity : null,
      };
    });
    const fit = planFitsCard(projection, capacity);
    return { chipId: chip?.id || null, capacityBytes: capacity ?? null, stages, fit };
  }
  return {
    ok: true,
    errors: [],
    prefill: side(checked.prefillPlan, prefillChip, prefillKvBytes ?? kvBytes, prefillStateBytes ?? stateBytes, prefillAccounting),
    decode: side(checked.decodePlan, decodeChip, decodeKvBytes ?? kvBytes, decodeStateBytes ?? stateBytes, decodeAccounting),
  };
}
