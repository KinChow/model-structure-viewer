import { graphChildren, graphNodeAt, graphSupportsForwardAnalysis } from "../structure/graph/selectors.js";
// 给定 TP/PP/EP/DP 计划的资源投影；不搜索计划，也不预测吞吐或延迟。
// 容量 walk 图声明；切分规则见 details/parallel_protocol.md。不再参考 llm-analysis。

import { graphWeightLedger } from "./memory.js";
import { childResidentRepeat, graphNodeToNode, isDiagnosticNode, walkStructure } from "./traverse.js";
import { LAYER_INDEX_RE } from "../shared/modulePath.js";
import { declaredWeightBytesPerCard, expertShardDivisor, resolveFrameworkPlan } from "./sharding.js";
import { normalizeParallelPlan } from "./parallelPlan.js";
import { quantizationConfigOf } from "./quantBytes.js";
import { addNullable, divideComputeDtypes, extractComputeDtypes } from "./nullable.js";
import {
  layerSpanForNode,
  stageFractionForScope,
  stageIndexForNonLayerPath,
  stageLayerBounds,
} from "./stagePlacement.js";

export { layerSpanForNode, stageFractionForScope, stageIndexForNonLayerPath, stageLayerBounds };

function positiveInteger(value) {
  return Number.isInteger(value) && value > 0;
}

function positiveNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

/** 校验用户给定的并行计划，避免静默接受不可能的卡数配置。
 *  P6：归一化与校验单源迁至 parallelPlan.js（协议 Q8：并行 plan 独立 schema），
 *  本函数保留原签名委托——validatePlan 的全部消费者（kvBytesPerCard/state/
 *  projectPlan/PD/lens/comm）行为不变。 */
export function validatePlan(plan = {}, config = {}) {
  return normalizeParallelPlan(plan, config);
}

/**
 * 计算单卡 KV cache 字节数。
 * 除法规则见 details/parallel_protocol.md 与原则 §3.6：GQA = min(TP, kv_heads)，MLA 不切，DP-attention 复制。
 */
export function kvBytesPerCard(totalKvBytes, config = {}, plan = {}) {
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { bytes: null, shardFactor: null, errors: checked.errors };
  const { tp, attnMode } = checked.plan;
  const isMla = config.kvLoraRank != null && config.qkRopeHeadDim != null;
  const shardFactor = isMla || attnMode === "dp"
    ? 1
    : Math.min(tp, config.kvHeads || config.attentionHeads || 1);
  // P10：KV keep-ratio（streaming/滑窗估算口径，非运行时行为承诺）。
  const keepRatio = checked.plan.kvKeepRatio ?? 1;
  const bytes = typeof totalKvBytes === "number" && Number.isFinite(totalKvBytes)
    ? (totalKvBytes / shardFactor) * keepRatio
    : null;
  return { bytes, shardFactor, keepRatio, errors: [] };
}

/** KDA request state is sharded with attention TP, but replicated under DP-attention. */
export function stateBytesPerCard(totalStateBytes, config = {}, plan = {}) {
  const checked = validatePlan(plan, config);
  if (!checked.ok) return { bytes: null, shardFactor: null, errors: checked.errors };
  const shardFactor = checked.plan.attnMode === "dp" ? 1 : checked.plan.tp;
  const bytes = typeof totalStateBytes === "number" && Number.isFinite(totalStateBytes)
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

/** 按模块类别计算权重在单卡上的 TP/EP 投影；PP 只负责 stage 归属。
 *
 * P5（执行路线步骤 3 收口）：路径正则规则表已删除——weightMatrices 是权重
 * 归属**唯一**入口（`details/parallel_protocol.md` §一分层纪律）。P2 覆盖率
 * 棘轮归零后（18399/18399 带权叶全声明），回退路径失去存在理由；保留它只会
 * 让"路径猜归属"的知识复活（router ÷tp 的分片轴错误正是规则表时代的产物）。
 * 无声明的带权叶（新接入模型未声明时）返回 axis: "unknown"——诚实缺项，
 * 不再猜；覆盖率护栏测试会立即红并指认该叶。
 */
export function weightBytesPerCard(totalBytes, node, plan = {}) {
  const declaration = node?.attributes?.weightMatrices;
  if (Array.isArray(declaration) && declaration.length > 0) {
    return declaredWeightBytesPerCard(totalBytes, declaration, plan, node);
  }
  if (totalBytes > 0) {
    // 无声明但确有驻留权重：unknown（不伪造归属，不静默按复制处理）。
    return { bytes: totalBytes, divisor: 1, axis: "unknown" };
  }
  return { bytes: 0, divisor: 1, axis: "replicated" };
}

/**
 * 把单个图节点的理论成本投影到一个 rank。
 * 权重 / MAC 按 class 切；激活按 weightMatrices.split（Megatron Column/Row）。
 * 仅做解析式除法，不模拟 kernel、通信重叠或负载不均衡。
 */
export function nodeCostPerCard(cost = {}, node, plan = {}) {
  const projection = weightBytesPerCard(cost.weightBytes || 0, node, plan);
  const tp = plan.tp ?? plan.TP ?? 1;
  const split = activationSplitOf(node);
  const actInDivisor = split === "input" ? tp : 1;
  const actOutDivisor = split === "output" ? tp : 1;
  const divide = (value, divisor) => value == null ? value : value / divisor;
  // MAC / 权重跟 class；actIn/actOut 跟 split；computeDtypes 按同 divisor 投影。未知保持 null。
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

/** ColumnParallel = output（输入完整、输出 /TP）；RowParallel = input（输入 /TP、输出完整）。 */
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

/** 专家权重在 EP rank 上的平均/最坏区间；来源：vLLM MoE 负载不均衡建模讨论。 */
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

/** 逐 stage 返回已投影的权重与 KV，供后续 fit UI 使用。 */
// P7（步骤 7）：root 兜底取点退役——图缺位时才走平坦摊薄的兜底投影。
export function projectPlan({ graph, accounting, weightBytes = 0, kvBytes = 0, stateBytes = 0, config = {}, plan = {} } = {}) {
  if (graph && !graphSupportsForwardAnalysis(graph)) {
    return { ok: false, errors: [{ code: "cost.forwardUnsupported" }], stages: [] };
  }
  if (accounting) {
    const effective = resolveFrameworkPlan(plan, accounting.framework, config);
    const projection = projectPlan({ graph, weightBytes: accounting.total.weightBytes,
      config: accounting.targetPrecision ? { ...config, targetPrecision: accounting.targetPrecision } : config,
      plan: effective });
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
      for (const pool of accounting.pools) {
        const share = stageFractionForScope(pool.scope, stage.stage, config.layers || (pool.scope?.end ?? 0) + 1, pp);
        stage.kvBytes += (pool.kvBytes * share / kv.shardFactor) * kv.keepRatio;
        stage.boundedKvBytes += (pool.boundedKvBytes * share / kv.shardFactor) * kv.keepRatio;
        stage.stateBytes += pool.stateBytes * share / state.shardFactor;
        stage.speculativeStateBytes += pool.speculativeStateBytes * share / state.shardFactor;
      }
      for (const buffer of accounting.buffers) {
        stage.bufferBytes += buffer.bytes * stageFractionForScope(buffer.scope, stage.stage, config.layers || (buffer.scope?.end ?? 0) + 1, pp);
      }
      // Unknown placement can range from fully partitioned to replicated.
      if (accounting.unattributedWeightBytes > 0 && stage.weightBytes != null) {
        const gap = Math.min(accounting.unattributedWeightBytes, accounting.total.weightBytes);
        const ranks = stage.ranks * pp;
        stage.placementUncertainty = gap * (1 - 1 / ranks);
      }
      stage.totalBytes = stage.weightBytes == null
        ? null
        : stage.weightBytes + stage.kvBytes + stage.stateBytes
          + stage.speculativeStateBytes + stage.bufferBytes;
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
      // Conservative no-graph fallback: without a layer ledger, KV stays as a full per-card envelope.
      const kvStage = kv.bytes;
      const stateStage = state.bytes == null ? null : state.bytes / pp;
      return {
        stage,
        ranks: checked.plan.tp * dp,
        weightBytes: perStageWeight,
        kvBytes: kvStage,
        stateBytes: stateStage,
        dpRanks: dp,
        kvScope: pp > 1 ? "conservative-no-graph" : "single-stage",
        totalBytes: addNullable(addNullable(perStageWeight, kvStage), stateStage),
      };
    }),
  };
}

/**
 * 根据 IR 节点路径把权重归属到 PP stage，避免 embedding/lm_head 被平均摊薄。
 * 模块切分走本文件的 TP/EP 规则（weightMatrices）。
 * N2-4 W-B：无 weight_shapes 的声明叶（内置模型默认路径）按 weightMatrices
 * 声明计驻留字节（bf16）——此前派生路径全零，专家/非专家的 EP/TP 切分塌缩，
 * 树投影整体死路（stages 恒 0 → 退平摊）。
 */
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
  const stages = Array.from({ length: pp }, (_, stage) => ({ stage, ranks: plan.tp * dp, weightBytes: 0, kvBytes: 0, stateBytes: 0, dpRanks: dp, expertWeightBytes: 0, expertCount: null }));
  const boundsByStage = layerCount ? stages.map(({ stage }) => stageLayerBounds(stage, layerCount, pp)) : [];
  function accountNode(node, ownBytes, inheritedRepeat, inheritedLayerSpan, children, visitChild) {
    if (isDiagnosticNode(node) || node?.attributes?.weight_resident === false) return;
    const nodeForScope = children.length ? { ...node, children } : node;
    const path = String(node?.id || "").toLowerCase();
    const ownLayerSpan = layerSpanForNode(nodeForScope);
    const layerSpan = ownLayerSpan || inheritedLayerSpan;
    const rawWeight = ownBytes * inheritedRepeat * weightScale;
    const projected = rawWeight === 0 ? 0 : weightBytesPerCard(rawWeight, node, plan).bytes;
    // P5：专家块识别改走声明（ep 组在场）——与权重归属同一事实源，路径正则
    // 随规则表一起退役。
    const epGroups = Array.isArray(node?.attributes?.weightMatrices)
      ? node.attributes.weightMatrices.filter((group) => group.class === "ep")
      : [];
    const isExpert = epGroups.length > 0;
    // N2-4 W-B：expertWeightRange 的专家数接声明的 count（多个矩阵组属于同一批
    // E 个专家，取最大 count 而非相加）；无声明的专家叶保持 config.experts。
    const declaredCount = isExpert
      ? Math.max(...epGroups.map((group) => group.count ?? 1))
      : null;
    if (layerSpan && layerCount) {
      for (const stage of stages) {
        const bounds = boundsByStage[stage.stage];
        const overlap = Math.max(0, Math.min(layerSpan.end, bounds.end) - Math.max(layerSpan.start, bounds.start) + 1);
        if (overlap > 0) {
          stage.weightBytes += projected * overlap;
          if (isExpert) {
            stage.expertWeightBytes += rawWeight * overlap;
            if (declaredCount) stage.expertCount = declaredCount;
          }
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
    const layerRepeatHandled = Boolean(ownLayerSpan);
    const childMultiplier = childResidentRepeat(nodeForScope, inheritedRepeat, { repeatHandled: layerRepeatHandled });
    children.forEach((_, index) => visitChild(index, childMultiplier, layerSpan));
  }
  function visitGraph(graphValue) {
    function visitNode(nodeId, inheritedRepeat = 1, inheritedLayerSpan = null) {
      const graphNode = graphNodeAt(graphValue, nodeId);
      if (!graphNode) return;
      const node = graphNodeToNode(graphNode);
      const children = graphChildren(graphValue, nodeId);
      const childNodes = children.map(graphNodeToNode);
      accountNode(node, weights.byPath.get(nodeId) ?? 0, inheritedRepeat, inheritedLayerSpan, childNodes, (index, multiplier, layerSpan) => {
        visitNode(children[index].id, multiplier, layerSpan);
      });
    }
    visitNode(graphValue.root_id || graphValue.nodes.find((node) => node.parent_id == null)?.id || "root");
  }
  if (graph?.nodes?.length) visitGraph(graph);
  return remember(stages);
}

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
    // N2-4 W-B：不均衡区间的集合切分度来自组合语义（EP 启用 = epSize，未启用 =
    // dp——DP 也切专家集合）；专家数优先用声明的 count，缺省回 config.experts。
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
    delete stage.expertWeightBytes;
    delete stage.expertCount;
  }
  return { ok: true, errors: [], plan: checked.plan, stages, kvShardFactor: kv.shardFactor };
}

/** PD 两侧逐 stage fit；只计算显存容纳性，不预测吞吐或服务延迟。
 *  P7（步骤 7）：root 入参退役，projectPlan 与本函数一致只收 Graph IR。 */
export function projectPdFit({ graph, prefillAccounting, decodeAccounting, weightBytes = 0, kvBytes = 0, prefillKvBytes, decodeKvBytes, stateBytes = 0, prefillStateBytes, decodeStateBytes, config = {}, pdPlan = {}, prefillChip, decodeChip } = {}) {
  if (prefillAccounting || decodeAccounting) pdPlan = {
    prefill_plan: resolveFrameworkPlan(pdPlan.prefill_plan || pdPlan.prefillPlan, prefillAccounting?.framework, config),
    decode_plan: resolveFrameworkPlan(pdPlan.decode_plan || pdPlan.decodePlan, decodeAccounting?.framework, config),
  };
  const checked = validatePdPlan(pdPlan, config);
  if (!checked.ok) return { ok: false, errors: checked.errors, prefill: null, decode: null };
  function side(plan, chip, sideKvBytes, sideStateBytes, accounting) {
    const projection = projectPlan({ graph, accounting, weightBytes, kvBytes: sideKvBytes, stateBytes: sideStateBytes, config, plan });
    const capacity = chip?.memory_bytes;
    const stages = projection.stages.map((stage) => {
      const totalBytes = stage.totalBytes;
      const worstWeight = stage.weightWorstBytes ?? stage.weightBytes;
      const worstTotalBytes = worstWeight == null
        ? null
        : worstWeight + stage.kvBytes
          + (stage.stateBytes || 0) + (stage.speculativeStateBytes || 0) + (stage.bufferBytes || 0);
      return { ...stage, totalBytes, worstTotalBytes,
        averageFit: positiveNumber(capacity) && Number.isFinite(totalBytes) ? totalBytes <= capacity : null,
        fit: planFitsCard({ ...projection, stages: [stage] }, capacity),
        worstFit: positiveNumber(capacity) && Number.isFinite(worstTotalBytes) ? worstTotalBytes <= capacity : null };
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

/** 集中式 Fit / card：只比投影后每卡驻留和芯片容量。plan 无效 → 未知。 */
export function planFitsCard(projection, capacityBytes) {
  if (projection == null) return undefined;
  if (!projection.ok || (projection.plan && !ranksAvailable(projection.plan))) return null;
  if (!positiveNumber(capacityBytes) || !projection.stages?.length) return null;
  if (!projection.stages.every((stage) => Number.isFinite(stage.totalBytes))) return null;
  let fit = true;
  for (const stage of projection.stages) {
    const worst = stage.totalBytes + ((stage.weightWorstBytes ?? stage.weightBytes ?? 0) - (stage.weightBytes ?? 0));
    const margin = stage.placementUncertainty || 0;
    if (worst - margin > capacityBytes) return false;
    if (worst + margin > capacityBytes) fit = null;
  }
  return fit;
}

function combineThreeValuedFit(left, right) {
  if (left === false || right === false) return false;
  if (left === true && right === true) return true;
  return null;
}

// Expert groups share TP/DP ranks. Pipeline stages cannot lend ranks to each other.
export function ranksAvailable(plan) {
  const ranks = (plan.tp ?? 1) * (plan.dp ?? 1);
  return ranks % expertShardDivisor(plan).divisor === 0;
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
 * 统一评估部署适配性（计划有效性 × 拓扑卡数 × 单卡显存），支持集中式与 PD 分离模式。
 * PD 模式下 prefill 与 decode 始终各自按其独立的 nodes 与 plan 评估，不受当前激活 tab 影响。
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

/** 给定 stage 投影下，由最紧张 stage 决定最大上下文。 */
export function maxContextForStages(stages = [], { capacityBytes, sequence = 1, plan, topologyFit = true } = {}) {
  if (topologyFit === false || (plan && !ranksAvailable(plan))) return null;
  if (!positiveNumber(capacityBytes) || !positiveNumber(sequence) || stages.length === 0) return null;
  if (stages.some(stage => stage.weightBytes == null || stage.kvBytes == null || stage.placementUncertainty > 0)) return null;
  const limits = stages.map((stage) => {
    const fixedBytes = (stage.weightWorstBytes ?? stage.weightBytes) + (stage.stateBytes || 0)
      + (stage.speculativeStateBytes || 0) + (stage.bufferBytes || 0)
      + (stage.boundedKvBytes || 0);
    if (fixedBytes > capacityBytes) return 0;
    const kvPerContextToken = (stage.kvBytes - (stage.boundedKvBytes || 0)) / sequence;
    if (!positiveNumber(kvPerContextToken)) return null;
    return Math.max(0, Math.floor((capacityBytes - fixedBytes) / kvPerContextToken));
  }).filter((value) => value != null);
  return limits.length ? Math.min(...limits) : null;
}

/** 校验 PD 分离的 prefill/decode 两侧计划；两侧可以使用不同 TP/PP/DP。 */
export function validatePdPlan(pdPlan = {}, config = {}) {
  const prefill = validatePlan(pdPlan.prefill_plan || pdPlan.prefillPlan || {}, config);
  const decode = validatePlan(pdPlan.decode_plan || pdPlan.decodePlan || {}, config);
  return {
    ok: prefill.ok && decode.ok,
    errors: [
      ...prefill.errors.map((error) => ({ code: "plan.pdWrap", params: { phase: "prefill" }, inner: error })),
      ...decode.errors.map((error) => ({ code: "plan.pdWrap", params: { phase: "decode" }, inner: error })),
    ],
    prefillPlan: prefill.plan,
    decodePlan: decode.plan,
  };
}
