// 给定并行计划的通信量估算；不建模 overlap、调度和实际链路拥塞。
// 公式见 details/modules.md §9.5 与 details/parallel_protocol.md Q6。不再参考 llm-analysis。

import { kvBytesPerCard, stateBytesPerCard, validatePdPlan } from "./parallel.js";
import { stageLayerBounds, stageSharesForScope } from "./stagePlacement.js";
import { addNullable } from "./nullable.js";
import { isDiagnosticNode, walkStructure } from "./traverse.js";
import { getFrameworkRuntimeProfile } from "../frameworkProfiles.js";
import { FORMULAS } from "../structure/operators/formulas/index.js";


/**
 * Ring all-reduce 的每层通信字节数。
 * o_proj 与 MLP down 各触发一次；字节公式见 details/modules.md §9.5。
 */
export function ringAllReduceBytes({ batch = 1, tokens = 1, hidden, bytesPerElement = 2, tp = 1, operations = 2 } = {}) {
  if (!Number.isInteger(tp) || tp < 1 || !Number.isFinite(hidden) || hidden < 0) return 0;
  return operations * 2 * ((tp - 1) / tp) * batch * tokens * hidden * bytesPerElement;
}

/**
 * Expert all-to-all 的近似通信字节数。
 * 注意使用每 token 激活的专家数，不使用专家总数。
 */
export function expertAllToAllBytes({ batch = 1, tokens = 1, hidden, expertsPerToken, bytesPerElement = 2, operations = 2 } = {}) {
  if (!Number.isFinite(hidden) || hidden < 0 || !Number.isFinite(expertsPerToken) || expertsPerToken < 0) return 0;
  return operations * batch * tokens * expertsPerToken * hidden * bytesPerElement;
}

/** PP 相邻 stage 间一次激活传输的字节数；总量按实际跨 stage 边界数（顺序模型为 pp-1，循环模型按执行序列跨段跳数）扩展。 */
export function pipelineP2PBytes({ batch = 1, tokens = 1, hidden, bytesPerElement = 2, pp = 1, hops } = {}) {
  if (!Number.isInteger(pp) || pp < 1 || !Number.isFinite(hidden) || hidden < 0) return 0;
  const transitions = Number.isInteger(hops) && hops >= 0 ? hops : Math.max(0, pp - 1);
  return transitions * batch * tokens * hidden * bytesPerElement;
}

/**
 * Count actual pipeline stage boundary crossings along the executed layer
 * sequence when physical layer ranges are declared (e.g., Loop Transformer
 * cycle replay crossing stage boundaries multiple times). Falls back to
 * `pp - 1` for plain sequential models.
 */
export function pipelineStageHops({ graph, config = {}, pp = 1 } = {}) {
  if (!Number.isInteger(pp) || pp <= 1) return 0;
  const totalLayers = Number(config?.layers);
  if (!graph?.nodes?.length || !Number.isFinite(totalLayers) || totalLayers <= 0) {
    return pp - 1;
  }
  const executedPhysicalLayers = [];
  walkStructure(graph, ({ node, multiplier, diagnostic }) => {
    if (diagnostic || !(multiplier > 0)) return;
    if (node?.type !== "layer-group") return;
    const raw = node?.attributes?.physical_range;
    if (typeof raw !== "string" || !/^\d+\.\.\d+$/.test(raw)) return;
    const [start, end] = raw.split("..").map(Number);
    for (let idx = start; idx <= end; idx += 1) executedPhysicalLayers.push(idx);
  });
  if (executedPhysicalLayers.length === 0) return pp - 1;
  const bounds = Array.from({ length: pp }, (_, stage) => ({
    start: Math.floor((stage * totalLayers) / pp),
    end: Math.floor(((stage + 1) * totalLayers) / pp) - 1,
  }));
  const stageOf = (layerIdx) => {
    const found = bounds.findIndex((b) => layerIdx >= b.start && layerIdx <= b.end);
    return found >= 0 ? found : Math.min(pp - 1, Math.max(0, Math.floor((layerIdx * pp) / totalLayers)));
  };
  let hops = 0;
  let prevStage = stageOf(executedPhysicalLayers[0]);
  for (let i = 1; i < executedPhysicalLayers.length; i += 1) {
    const nextStage = stageOf(executedPhysicalLayers[i]);
    if (nextStage !== prevStage) {
      hops += 1;
      prevStage = nextStage;
    }
  }
  return hops;
}

function shapeWidth(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return null;
  const positive = shape.filter((value) => Number.isFinite(value) && value > 0);
  if (positive.length === 0) return null;
  return positive.reduce((product, value) => product * value, 1);
}

function payloadWidthForNode(node, config, preferredShape = "input_shape") {
  const primary = shapeWidth(node?.[preferredShape]);
  if (primary != null) return primary;
  const fallback = shapeWidth(preferredShape === "input_shape" ? node?.output_shape : node?.input_shape);
  if (fallback != null) return fallback;
  return config?.hiddenSize;
}

export function communicationCounter(config, plan, options) {
  const tp = plan.tp ?? plan.TP ?? 1;
  const ep = plan.ep ?? plan.EP ?? 1;
  const attnMode = plan.attnMode ?? plan.attn_mode ?? "tp";
  const bytesPerElement = options.bytesPerElement ?? 2;
  const batch = options.batch ?? 1;
  const tokens = options.tokens ?? options.sequence ?? 1;
  // C3c（2026-09-21 H20 实证修正）：SGLang 只有在**显式** --enforce-shared-experts-fusion 且 config 合规时
  // 才把 shared expert 折成额外 routed 专家进 all-to-all；**默认关**（DeepEP/EP>1@NV 均默认 fusion off，
  // 见 evidence/parallelism/deepep_shared_expert_h20.md）。故默认 shared expert 是独立本地 MLP、不进 all-to-all
  // （dispatch 保持 topk）；仅 enforceSharedExpertsFusion=true 时 +n_shared。vLLM/neutral 恒不折叠。
  const profile = getFrameworkRuntimeProfile(options.frameworkProfile);
  const sharedFused = profile.resolveCommunication(plan, options.enforceSharedExpertsFusion).sharedExpertsFusion
    && (config.sharedExperts ?? 0) > 0;
  const dispatchExpertsPerToken = (config.expertsPerToken ?? 0) + (sharedFused ? config.sharedExperts : 0);
  const dp = plan.dp ?? plan.DP ?? 1;
  return (node) => {
    if (isDiagnosticNode(node)) return 0;
    const path = String(node?.id || "").toLowerCase();
    const role = node?.attributes?.communication_role;
    if (role === "tp_attention_output") {
      if (attnMode === "dp") return 0;
      const hidden = payloadWidthForNode(node, config, "output_shape");
      return ringAllReduceBytes({ batch, tokens, hidden, bytesPerElement, tp, operations: 1 });
    }
    if (role === "tp_mlp_output") {
      const hidden = payloadWidthForNode(node, config, "output_shape");
      return ringAllReduceBytes({ batch, tokens, hidden, bytesPerElement, tp, operations: 1 });
    }
    if (role === "ep_dispatch" || role === "ep_combine") {
      if (ep <= 1 && dp <= 1) return 0;
      const hidden = payloadWidthForNode(node, config, "input_shape");
      return expertAllToAllBytes({ batch, tokens, hidden, expertsPerToken: dispatchExpertsPerToken, bytesPerElement, operations: 1 });
    }
    const routedExpert = /(?:^|\.)(?:experts|expert_mlp)(?:\.|$)/.test(path);
    if (/(o_proj|output projection|down_proj)/.test(path) && !routedExpert) {
      if (attnMode === "dp" && /(self_attn|attention|o_proj)/.test(path) && !/down_proj/.test(path)) return 0;
      const hidden = payloadWidthForNode(node, config, "output_shape");
      return ringAllReduceBytes({ batch, tokens, hidden, bytesPerElement, tp, operations: 1 });
    }
    // 来源：evolution_design.md F12；dispatch 与 combine 各归因一次，合计正好两次 all-to-all。
    if (/(?:^|\.)(?:dispatch|combine)(?:\.|$)/.test(path)) {
      // P10（协议 Q6 + Q4）：无 EP 时专家被 DP 切（DP-shards-experts），DP 副本间
      // 仍需 all-to-all；EP 启用时走上面 ep 分支。attnMode=tp 时 token 已按
      // DP 复制、专家域含 dp——同样触发。口径标注近似（Q3：无 moe_dp 轴，用 dp 近似）。
      if (ep <= 1 && !(dp > 1)) return 0;
      const hidden = payloadWidthForNode(node, config, "input_shape");
      return expertAllToAllBytes({ batch, tokens, hidden, expertsPerToken: dispatchExpertsPerToken, bytesPerElement, operations: 1 });
    }
    return 0;
  };
}

/** 从节点路径和计划推导该节点的通信字节数。 */
export function nodeCommunicationBytes(node, config = {}, plan = {}, options = {}) {
  return communicationCounter(config, plan, options)(node);
}

/**
 * PD 分离的 KV/状态传输量：将 Prefill 产生的持久数据按 Decode 侧的 PP 阶段与
 * TP/DP/GQA/MLA 布局映射到物理接收 rank，分别返回逐 stage 接收量、最重 rank 峰值、
 * 集群传输总量和物理 Decode rank 数。不包含投机解码临时 scratch。
 * 来源：evolution_design.md §5.3(7) 与 F15；只给出理论传输量，不建模 overlap。
 */
export function pdKvTransferBytes({
  totalKvBytes = 0,
  totalStateBytes = 0,
  prefillAccounting = null,
  config = {},
  pdPlan = {},
  prefillChip,
  decodeChip,
  interNode,
  interNodeBandwidth,
} = {}) {
  const checked = validatePdPlan(pdPlan, config);
  if (!checked.ok) return { ok: false, errors: checked.errors, perDecodeRankBytes: null, aggregateBytes: null };
  const { prefillPlan, decodePlan } = checked;
  const pp = decodePlan.pp;
  const ranksPerStage = decodePlan.tp * decodePlan.dp;
  const decodeRanks = ranksPerStage * pp;

  // 投机 scratch 是每个 prefill/decode worker 的临时工作区，不是请求持久化
  // KV/state；它进入 resident Fit/Max Context，但不随 PD prefix-cache 传输。
  const kvShard = kvBytesPerCard(totalKvBytes, config, decodePlan);
  const stateShard = stateBytesPerCard(totalStateBytes, config, decodePlan);
  const hasPoolLedger = Array.isArray(prefillAccounting?.pools) && prefillAccounting.pools.length > 0;
  const hasLayerCount = Number.isFinite(config?.layers) && config.layers > 0;
  const scope = hasPoolLedger
    ? "pool-ledger"
    : pp > 1
      ? (hasLayerCount ? "layer-proportional" : "uniform-no-ledger")
      : "single-stage";

  let stageAccumulators = null;
  if (hasPoolLedger) {
    stageAccumulators = Array.from({ length: pp }, () => ({ kvBytesPerRank: 0, stateBytesPerRank: 0 }));
    for (const pool of prefillAccounting.pools) {
      const shares = stageSharesForScope(pool.scope, config.layers || (pool.scope?.end ?? 0) + 1, pp);
      for (const { stage: stageIndex, share } of shares) {
        if (!(share > 0)) continue;
        const acc = stageAccumulators[stageIndex];
        if (!acc) continue;
        acc.kvBytesPerRank = addNullable(
          acc.kvBytesPerRank,
          pool.kvBytes == null || kvShard.shardFactor == null
            ? null
            : (pool.kvBytes * share / kvShard.shardFactor) * kvShard.keepRatio,
        );
        acc.stateBytesPerRank = addNullable(
          acc.stateBytesPerRank,
          pool.stateBytes == null || stateShard.shardFactor == null
            ? null
            : (pool.stateBytes * share / stateShard.shardFactor),
        );
      }
    }
  }

  const stages = Array.from({ length: pp }, (_, stage) => {
    let kvBytesPerRank;
    let stateBytesPerRank;
    if (stageAccumulators) {
      kvBytesPerRank = stageAccumulators[stage].kvBytesPerRank;
      stateBytesPerRank = stageAccumulators[stage].stateBytesPerRank;
    } else if (pp > 1 && hasLayerCount) {
      const bounds = stageLayerBounds(stage, config.layers, pp);
      const frac = Math.max(0, bounds.end - bounds.start + 1) / config.layers;
      kvBytesPerRank = kvShard.bytes == null ? null : kvShard.bytes * frac;
      stateBytesPerRank = stateShard.bytes == null ? null : stateShard.bytes * frac;
    } else {
      const frac = 1 / pp;
      kvBytesPerRank = kvShard.bytes == null ? null : kvShard.bytes * frac;
      stateBytesPerRank = stateShard.bytes == null ? null : stateShard.bytes * frac;
    }
    const totalBytesPerRank = addNullable(kvBytesPerRank, stateBytesPerRank);
    const aggregateKvBytes = kvBytesPerRank == null ? null : kvBytesPerRank * ranksPerStage;
    const aggregateStateBytes = stateBytesPerRank == null ? null : stateBytesPerRank * ranksPerStage;
    const aggregateBytes = addNullable(aggregateKvBytes, aggregateStateBytes);
    return {
      stage,
      ranks: ranksPerStage,
      kvBytesPerRank,
      stateBytesPerRank,
      totalBytesPerRank,
      aggregateKvBytes,
      aggregateStateBytes,
      aggregateBytes,
    };
  });

  const allStagesKnown = stages.every((entry) => entry.totalBytesPerRank != null);
  const bottleneckStage = allStagesKnown
    ? stages.reduce((peak, entry) => (entry.totalBytesPerRank > peak.totalBytesPerRank ? entry : peak), stages[0])
    : null;
  const perDecodeRankBytes = bottleneckStage ? bottleneckStage.kvBytesPerRank : null;
  const perDecodeRankStateBytes = bottleneckStage ? bottleneckStage.stateBytesPerRank : null;
  const peakDecodeRankTotalBytes = bottleneckStage ? bottleneckStage.totalBytesPerRank : null;
  const aggregateKvBytes = stages.reduce((acc, entry) => addNullable(acc, entry.aggregateKvBytes), 0);
  const aggregateStateBytes = stages.reduce((acc, entry) => addNullable(acc, entry.aggregateStateBytes), 0);
  const aggregateBytes = addNullable(aggregateKvBytes, aggregateStateBytes);

  const repackReasons = [];
  if (prefillPlan.tp !== decodePlan.tp) repackReasons.push("tp-mismatch");
  if (prefillPlan.pp !== decodePlan.pp) repackReasons.push("pp-mismatch");
  if (prefillPlan.attnMode !== decodePlan.attnMode) repackReasons.push("attn-mode-mismatch");
  if (prefillPlan.dp !== decodePlan.dp) repackReasons.push("dp-mismatch");
  const layoutRepackRequired = prefillPlan.tp !== decodePlan.tp
    || prefillPlan.pp !== decodePlan.pp
    || prefillPlan.attnMode !== decodePlan.attnMode;

  const pInter = prefillChip?.interconnect?.inter_node?.bandwidth;
  const dInter = decodeChip?.interconnect?.inter_node?.bandwidth;
  const pIntra = prefillChip?.interconnect?.intra_node?.bandwidth;
  const dIntra = decodeChip?.interconnect?.intra_node?.bandwidth;
  let linkBandwidth = null;
  let linkSourceCode = "comm.missingLink";
  if (Number.isFinite(interNodeBandwidth) && interNodeBandwidth > 0) {
    linkBandwidth = interNodeBandwidth;
    linkSourceCode = "comm.interNodeOverride";
  } else if (interNode === true) {
    if (pInter > 0 && dInter > 0) {
      linkBandwidth = Math.min(pInter, dInter);
      linkSourceCode = "comm.bothInterNode";
    } else {
      linkBandwidth = null;
      linkSourceCode = "comm.missingInterNode";
    }
  } else if (interNode === false) {
    const pLink = pIntra || pInter;
    const dLink = dIntra || dInter;
    linkBandwidth = pLink && dLink ? Math.min(pLink, dLink) : pLink || dLink || null;
    if (pIntra > 0 && dIntra > 0) linkSourceCode = "comm.intraNode";
    else if (linkBandwidth) linkSourceCode = "comm.minAvailable";
  } else {
    const pLink = pInter || pIntra;
    const dLink = dInter || dIntra;
    linkBandwidth = pLink && dLink ? Math.min(pLink, dLink) : pLink || dLink || null;
    if (pInter > 0 && dInter > 0) linkSourceCode = "comm.bothInterNode";
    else if (linkBandwidth) linkSourceCode = "comm.minAvailable";
  }
  return {
    ok: true,
    errors: [],
    scope,
    stages,
    bottleneckStage: bottleneckStage ? bottleneckStage.stage : null,
    perDecodeRankBytes,
    decodeRanks,
    perDecodeRankStateBytes,
    peakDecodeRankTotalBytes,
    aggregateKvBytes,
    aggregateStateBytes,
    aggregateBytes,
    linkBandwidth,
    linkSourceCode,
    // P10（协议 Q7②）：传输时间 = 最重接收 rank 字节 / 链路带宽（闭式，不建模 overlap/协议开销）。
    transferSeconds: linkBandwidth && peakDecodeRankTotalBytes != null
      ? peakDecodeRankTotalBytes / linkBandwidth
      : null,
    layoutRepackRequired,
    repackReasons,
    shardFactor: kvShard.shardFactor,
    stateShardFactor: stateShard.shardFactor,
    prefillPlan,
    decodePlan,
  };
}

/** Resolve chunked-prefill splitting consistently across comm and node lens. */
export function resolveCommunicationChunks({ tokens = 1, phase = "prefill", chunked = false, chunkSize } = {}) {
  const safeTokens = Number.isFinite(tokens) && tokens > 0 ? tokens : 0;
  const isChunked = Boolean(
    chunked && phase !== "decode" && Number.isFinite(chunkSize) && chunkSize > 0 && chunkSize < safeTokens,
  );
  if (!isChunked) {
    return { isChunked: false, numChunks: 1, chunkTokens: tokens };
  }
  return {
    isChunked: true,
    numChunks: Math.ceil(safeTokens / chunkSize),
    chunkTokens: Math.min(safeTokens, chunkSize),
  };
}

/** Summarize collectives and PP boundary traffic. Optionally attribute collectives to formula groups. */
export function planCommunicationBytes({
  graph, config = {}, plan = {}, batch = 1, tokens = 1, phase = "prefill", chunked = false, chunkSize,
  bytesPerElement = 2, frameworkProfile, enforceSharedExpertsFusion, includeGroups = false, nodeCosts,
} = {}) {
  plan = getFrameworkRuntimeProfile(frameworkProfile).resolvePlan(plan, config);
  const { isChunked, numChunks, chunkTokens } = resolveCommunicationChunks({ tokens, phase, chunked, chunkSize });
  let nodeBytes = 0;
  let perChunkNodeBytes = 0;
  let perChunkNodeOps = 0;
  const byGroup = includeGroups ? {} : null;
  const perChunkByGroup = includeGroups ? {} : null;
  const commonOpts = { batch, bytesPerElement, frameworkProfile, enforceSharedExpertsFusion };
  const bytesForFull = communicationCounter(config, plan, { ...commonOpts, tokens });
  const bytesForChunk = isChunked
    ? communicationCounter(config, plan, { ...commonOpts, tokens: chunkTokens })
    : bytesForFull;

  const account = ({ node, multiplier, diagnostic }) => {
    if (diagnostic || !(multiplier > 0)) return;
    const fullBytes = bytesForFull(node) * multiplier;
    const chunkBytes = isChunked ? bytesForChunk(node) * multiplier : fullBytes;
    nodeBytes += fullBytes;
    perChunkNodeBytes += chunkBytes;
    if (!(fullBytes > 0)) return;
    perChunkNodeOps += multiplier;
    if (byGroup) {
      const operatorId = String(node?.attributes?.operator_id || "").toLowerCase();
      const group = FORMULAS[operatorId]?.group || "other";
      const fullEntry = byGroup[group] || (byGroup[group] = { bytes: 0, ops: 0 });
      fullEntry.bytes += fullBytes;
      fullEntry.ops += multiplier * numChunks;
      const chunkEntry = perChunkByGroup[group] || (perChunkByGroup[group] = { bytes: 0, ops: 0 });
      chunkEntry.bytes += chunkBytes;
      chunkEntry.ops += multiplier;
    }
  };
  if (nodeCosts) nodeCosts.forEach(account);
  else walkStructure(graph, account);

  const pp = plan.pp ?? plan.PP ?? 1;
  const perChunkPpOps = pipelineStageHops({ graph, config, pp });
  const ppBytes = pipelineP2PBytes({ batch, tokens, hidden: config.hiddenSize, bytesPerElement, pp, hops: perChunkPpOps });
  const perChunkPpBytes = isChunked
    ? pipelineP2PBytes({ batch, tokens: chunkTokens, hidden: config.hiddenSize, bytesPerElement, pp, hops: perChunkPpOps })
    : ppBytes;
  const perChunkOps = perChunkNodeOps + perChunkPpOps;
  const nodeOps = perChunkNodeOps * numChunks;
  const ppOps = perChunkPpOps * numChunks;
  const totalOps = nodeOps + ppOps;
  return {
    nodeBytes,
    ppBytes,
    totalBytes: nodeBytes + ppBytes,
    nodeOps,
    ppOps,
    totalOps,
    numChunks,
    chunkTokens,
    perChunkNodeBytes,
    perChunkPpBytes,
    perChunkBytes: perChunkNodeBytes + perChunkPpBytes,
    perChunkNodeOps,
    perChunkPpOps,
    perChunkOps,
    ...(byGroup && { byGroup, perChunkByGroup }),
  };
}

/** PP traffic belongs to pipeline boundaries, outside the operator formula groups. */
export function communicationBytesByFormulaGroup(options) {
  return planCommunicationBytes({ ...options, includeGroups: true }).byGroup;
}
