import { aggregateNodeCosts, computeNodeCosts } from "./compute.js";
import {
  communicationCounter,
  pipelineP2PBytes,
  pipelineStageHops,
  resolveCommunicationChunks,
} from "./comm.js";
import { activationTensorBytes } from "./memory.js";
import { addNullable } from "./nullable.js";
import {
  nodeCostPerCard,
  ranksAvailable,
  validatePlan,
} from "./parallel.js";
import {
  layerSpanForNode,
  stageIndexForNonLayerPath,
  stageOverlapsForSpan,
} from "./stagePlacement.js";
import { createRooflineClassifier } from "./roofline.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { resolveFrameworkPlan } from "./sharding.js";
import {
  graphChildren,
  graphNodeAt,
  graphSupportsForwardAnalysis,
} from "../structure/graph/selectors.js";
import { graphNodeToNode } from "./traverse.js";

/**
 * Sparse PP-stage weight map: each node stores only the stages it actually
 * touches (O(nodes) instead of O(nodes * PP)), preventing memory blowup at large PP.
 * Returns Map<nodeId, Map<stageIndex, number | null>>.
 */
function buildSparseStageWeightMap(graph, perCardRows, layerCount, pp) {
  if (!graph?.nodes?.length || pp <= 1) return null;
  const rowByPath = new Map(perCardRows.map((row) => [row.path, row]));
  const stageWeightsByPath = new Map();

  function addOwnWeight(target, node, path, weightBytes, layerSpan) {
    if (weightBytes === 0) return;
    if (layerSpan && layerCount) {
      const spanLen = Math.max(1, layerSpan.end - layerSpan.start + 1);
      for (const { stage, overlap } of stageOverlapsForSpan(layerSpan, layerCount, pp)) {
        const contribution = weightBytes == null ? null : (weightBytes * overlap) / spanLen;
        target.set(stage, target.has(stage) ? addNullable(target.get(stage), contribution) : contribution);
      }
      return;
    }
    const stage = stageIndexForNonLayerPath(node?.id || path, pp);
    target.set(stage, target.has(stage) ? addNullable(target.get(stage), weightBytes) : weightBytes);
  }

  function visit(nodeId, inheritedLayerSpan = null) {
    const graphNode = graphNodeAt(graph, nodeId);
    if (!graphNode) return new Map();
    const node = graphNodeToNode(graphNode);
    const children = graphChildren(graph, nodeId);
    const childNodes = children.map(graphNodeToNode);
    const nodeForScope = childNodes.length ? { ...node, children: childNodes } : node;
    const ownLayerSpan = layerSpanForNode(nodeForScope);
    const layerSpan = ownLayerSpan || inheritedLayerSpan;
    const row = rowByPath.get(nodeId);
    const ownWeight = row ? (row.weightBytes === undefined ? 0 : row.weightBytes) : 0;
    const acc = new Map();
    addOwnWeight(acc, node, nodeId, ownWeight, layerSpan);

    for (const child of children) {
      const childMap = visit(child.id, layerSpan);
      for (const [stage, value] of childMap.entries()) {
        if (value === 0) continue;
        acc.set(stage, acc.has(stage) ? addNullable(acc.get(stage), value) : value);
      }
    }
    stageWeightsByPath.set(nodeId, acc);
    return acc;
  }

  const rootId = graph.root_id || graph.nodes.find((n) => n.parent_id == null)?.id || "root";
  visit(rootId, null);
  return stageWeightsByPath;
}

/** Post-order subtree collective traffic aggregation (excluding PP boundary hops). */
function buildSubtreeCommMap(graph, ownCommByPath) {
  const result = new Map();
  if (!graph?.nodes?.length) return result;
  function visit(nodeId) {
    const own = ownCommByPath.get(nodeId) || { bytes: 0, ops: 0 };
    let bytes = own.bytes;
    let ops = own.ops;
    const children = graphChildren(graph, nodeId);
    for (const child of children) {
      const childTotal = visit(child.id);
      bytes += childTotal.bytes;
      ops += childTotal.ops;
    }
    const entry = {
      ownBytes: own.bytes,
      ownOps: own.ops,
      subtreeBytes: bytes,
      subtreeOps: ops,
      hasChildren: children.length > 0,
    };
    result.set(nodeId, entry);
    return { bytes, ops };
  }
  const rootId = graph.root_id || graph.nodes.find((n) => n.parent_id == null)?.id || "root";
  visit(rootId);
  return result;
}

function summarizeSparseStages(stageMap, pp, fallbackWeight) {
  if (!stageMap) {
    return {
      heaviestStageWeightBytes: fallbackWeight,
      activeStages: [0],
      spansMultipleStages: false,
      stageWeightMap: null,
    };
  }
  const activeStages = [];
  let heaviest = 0;
  let hasUnknown = false;
  for (const [stage, value] of stageMap.entries()) {
    if (value == null) {
      hasUnknown = true;
      activeStages.push(stage);
    } else if (value > 0) {
      activeStages.push(stage);
      if (value > heaviest) heaviest = value;
    }
  }
  activeStages.sort((a, b) => a - b);
  return {
    heaviestStageWeightBytes: hasUnknown ? null : heaviest,
    activeStages: activeStages.length > 0 ? activeStages : [0],
    spansMultipleStages: activeStages.length > 1,
    stageWeightMap: stageMap,
    stageCount: pp,
  };
}

/** Materialize a dense per-stage weight array on demand (e.g., for inspector display). */
export function expandStageWeightBytes(stageWeightMap, pp = 1) {
  if (!stageWeightMap || pp <= 1) return null;
  const out = Array(pp).fill(0);
  for (const [stage, value] of stageWeightMap.entries()) {
    if (stage >= 0 && stage < pp) out[stage] = value;
  }
  return out;
}

/**
 * Chip-independent per-card node cost projection, aggregation, and
 * communication volume computation. Can be shared across multiple chips in
 * chip-comparison mode when the parallel plan and load are identical.
 */
export function prepareNodeLensRows(structure, {
  phase = "prefill",
  batch = 1,
  sequence = 2048,
  chunked = false,
  chunkSize,
  bytesPerElement = 2,
  plan = {},
  frameworkProfile = "neutral",
  config,
  nodeCosts,
  availableGpus,
} = {}) {
  if (!structure?.graph || !structure.extra_config) {
    return { ok: false, errors: [{ code: "lens.missingInputs" }] };
  }
  if (!graphSupportsForwardAnalysis(structure.graph)) {
    return { ok: false, errors: [{ code: "cost.forwardUnsupported" }] };
  }
  config ??= normalizeConfig(structure.extra_config);
  const checked = validatePlan(resolveFrameworkPlan(plan, frameworkProfile, config), config);
  if (!checked.ok) return { ok: false, errors: checked.errors };
  const requiredGpus = (checked.plan.tp ?? 1) * (checked.plan.pp ?? 1) * (checked.plan.dp ?? 1);
  const topologyFit = availableGpus == null ? true : requiredGpus <= availableGpus;
  const planValid = ranksAvailable(checked.plan);
  const planExecutable = planValid && topologyFit;

  // 切分是叶的事：对本行 own 权重 nodeCostPerCard 一次，再 aggregate。
  // 禁止把已切的 aggregate_weightBytes 再送进 nodeCostPerCard（会 /TP²）。
  const shapeOptions = { batch, sequence, phase, attentionHeads: config.attentionHeads };
  const visionShapeOptions = { ...shapeOptions, vision: true, visionTokens: config.visionTokens || 1 };
  const rowsForLoad = nodeCosts ?? computeNodeCosts(structure.graph, config, { batch, sequence, phase, frameworkProfile });
  const untrustedCheckpoint = structure?.source?.checkpoint_trust?.capacityUsable === false;
  const ownPerCard = rowsForLoad.map((row) => {
    const nodeShapeOptions = row.node.attributes?.modality === "vision" ? visionShapeOptions : shapeOptions;
    const effectiveWeightBytes = untrustedCheckpoint && row.weightBytes ? null : row.weightBytes;
    const effectiveActions = untrustedCheckpoint && row.actions?.bytes?.weights
      ? { ...row.actions, bytes: { ...row.actions.bytes, weights: null } }
      : row.actions;
    const actInBytes = effectiveActions ? effectiveActions.bytes.actIn
      : activationTensorBytes(row.node.input_shape, nodeShapeOptions, bytesPerElement) * row.multiplier;
    const actOutBytes = effectiveActions ? effectiveActions.bytes.actOut
      : activationTensorBytes(row.node.output_shape, nodeShapeOptions, bytesPerElement) * row.multiplier;
    const perCard = nodeCostPerCard({
      macs: row.compute_macs,
      weightBytes: effectiveWeightBytes,
      actions: effectiveActions,
      actInBytes,
      actOutBytes,
    }, row.node, checked.plan);
    return {
      ...row,
      compute_macs: perCard.macs,
      weightBytes: perCard.weightBytes,
      actions: perCard.actions,
      actInBytes: perCard.actInBytes,
      actOutBytes: perCard.actOutBytes,
    };
  });
  const aggregatedRows = aggregateNodeCosts(ownPerCard, structure.graph);
  const pp = checked.plan.pp ?? 1;
  const stageWeightMap = buildSparseStageWeightMap(structure.graph, ownPerCard, config.layers, pp);
  const tokens = phase === "decode" ? 1 : sequence;
  const forwardTokens = batch * tokens;
  const { numChunks, chunkTokens } = resolveCommunicationChunks({ tokens, phase, chunked, chunkSize });
  const communication = communicationCounter(config, checked.plan, { batch, tokens, bytesPerElement, frameworkProfile });

  const ownCommByPath = new Map();
  for (const row of aggregatedRows) {
    const ownBytes = communication(row.node) * row.multiplier;
    const ownOps = ownBytes > 0 ? row.multiplier * numChunks : 0;
    ownCommByPath.set(row.path, { bytes: ownBytes, ops: ownOps });
  }
  const subtreeCommMap = buildSubtreeCommMap(structure.graph, ownCommByPath);
  const rootId = structure.graph.root_id || structure.graph.nodes.find((n) => n.parent_id == null)?.id || "root";
  const ppHops = pipelineStageHops({ graph: structure.graph, config, pp });
  const rootPpBytes = pipelineP2PBytes({ batch, tokens, hidden: config.hiddenSize, bytesPerElement, pp, hops: ppHops });
  const rootPpOps = ppHops * numChunks;

  const rows = aggregatedRows.map((row) => {
    const comm = subtreeCommMap.get(row.path) || { ownBytes: 0, ownOps: 0, subtreeBytes: 0, subtreeOps: 0, hasChildren: false };
    const isRoot = row.path === rootId;
    const ppCommBytes = isRoot ? rootPpBytes : 0;
    const ppCommOps = isRoot ? rootPpOps : 0;
    const effectiveCommBytes = comm.subtreeBytes + ppCommBytes;
    const effectiveCommOps = comm.subtreeOps + ppCommOps;
    const actions = row.aggregate_actions
      ? { ...row.aggregate_actions, commBytes: effectiveCommBytes, commOps: effectiveCommOps }
      : row.aggregate_actions;
    const stageSummary = summarizeSparseStages(stageWeightMap?.get(row.path), pp, row.aggregate_weightBytes);
    const commScope = isRoot && ppCommBytes > 0
      ? "subtree-plus-pp"
      : comm.hasChildren
        ? "subtree-collectives"
        : "own";
    return {
      path: row.path,
      node: row.node,
      macs_source: row.macs_source,
      aggregate_macs: row.aggregate_macs,
      aggregate_weightBytes: row.aggregate_weightBytes,
      crossStageWeightBytes: row.aggregate_weightBytes,
      heaviestStageWeightBytes: stageSummary.heaviestStageWeightBytes,
      stageWeightMap: stageSummary.stageWeightMap,
      activeStages: stageSummary.activeStages,
      spansMultipleStages: stageSummary.spansMultipleStages,
      unknownComputePaths: row.unknown_compute_paths || [],
      actInBytes: row.actInBytes,
      actOutBytes: row.actOutBytes,
      ownCommBytes: comm.ownBytes,
      ownCommOps: comm.ownOps,
      subtreeCommBytes: comm.subtreeBytes,
      subtreeCommOps: comm.subtreeOps,
      ppCommBytes,
      ppCommOps,
      commScope,
      commBytes: effectiveCommBytes,
      commOps: effectiveCommOps,
      actions,
    };
  });

  return {
    ok: true,
    errors: [],
    plan: checked.plan,
    requiredGpus,
    availableGpus: availableGpus ?? null,
    planValid,
    topologyFit,
    planExecutable,
    rows,
    forwardTokens,
    numChunks,
    chunkTokens,
  };
}

/** Classify pre-projected per-card node rows against a specific chip and link assumptions. */
export function classifyNodeLensForChip(prepared, chip, {
  efficiency,
  dtype = "bf16",
  interNode = false,
  interNodeBandwidth,
  commLatencySeconds,
} = {}) {
  if (!prepared?.ok || !chip) {
    return {
      ok: false,
      errors: prepared?.errors?.length ? prepared.errors : [{ code: "lens.missingInputs" }],
      nodes: {},
    };
  }
  const classify = createRooflineClassifier(chip, {
    dtype,
    efficiency,
    interNode,
    interNodeBandwidth,
    commLatencySeconds,
  });
  const { forwardTokens } = prepared;
  const pp = prepared.plan?.pp ?? 1;
  const nodes = Object.fromEntries(prepared.rows.map((row) => {
    const perCardWeightBytes = row.heaviestStageWeightBytes !== undefined
      ? row.heaviestStageWeightBytes
      : row.aggregate_weightBytes;
    const perCardCost = {
      macs: row.aggregate_macs,
      weightBytes: perCardWeightBytes,
      actions: row.actions,
      actInBytes: row.actInBytes,
      actOutBytes: row.actOutBytes,
      commBytes: row.commBytes,
      commOps: row.commOps,
    };
    const roofline = classify(perCardCost);
    const activationUnknown = row.node.attributes?.activation_materialization === "unknown";
    const boundaryActivationBytes = activationUnknown ? null : (row.actInBytes || 0) + (row.actOutBytes || 0);
    return [row.path, {
      ...roofline,
      planValid: prepared.planValid ?? true,
      topologyFit: prepared.topologyFit ?? true,
      planExecutable: prepared.planExecutable ?? true,
      unknownComputePaths: row.unknownComputePaths || [],
      metrics: {
        macs: perCardCost.macs,
        macsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? perCardCost.macs / forwardTokens : null,
        flops: Number.isFinite(perCardCost.macs) ? perCardCost.macs * 2 : null,
        flopsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? (perCardCost.macs * 2) / forwardTokens : null,
        macsSource: row.macs_source,
        computeSeconds: roofline.times.matrix,
        memorySeconds: roofline.times.memory,
        communicationSeconds: roofline.times.comm,
        ownCommBytes: row.ownCommBytes ?? 0,
        subtreeCommBytes: row.subtreeCommBytes ?? row.commBytes ?? 0,
        ppCommBytes: row.ppCommBytes ?? 0,
        commBytes: row.commBytes ?? 0,
        commScope: row.commScope ?? "own",
        // Per-card node footprint: peak PP-stage subtree weights + boundary activations.
        // Cross-stage sum is preserved separately so PP>1 subtrees never overstate single-card VRAM.
        vramBytes: perCardWeightBytes == null || activationUnknown
          ? null : (perCardWeightBytes || 0) + boundaryActivationBytes,
        heaviestStageWeightBytes: perCardWeightBytes,
        crossStageWeightBytes: row.crossStageWeightBytes ?? row.aggregate_weightBytes,
        stageWeightMap: row.stageWeightMap ?? null,
        stageCount: pp,
        activeStages: row.activeStages ?? [0],
        spansMultipleStages: Boolean(row.spansMultipleStages),
        weightScope: row.spansMultipleStages ? "peak-stage" : "single-card",
        memoryBytes: boundaryActivationBytes,
        bytesMoved: roofline.bytesMoved,
      },
    }];
  }));
  return {
    ok: true,
    errors: [],
    nodes,
    plan: prepared.plan,
    requiredGpus: prepared.requiredGpus ?? null,
    availableGpus: prepared.availableGpus ?? null,
    planValid: prepared.planValid ?? true,
    topologyFit: prepared.topologyFit ?? true,
    planExecutable: prepared.planExecutable ?? true,
    numChunks: prepared.numChunks,
    chunkTokens: prepared.chunkTokens,
    prepared,
  };
}

/** 构建一组给定芯片和并行计划下的逐节点理论 roofline 结果。 */
export function buildNodeLens(structure, chip, options = {}) {
  if (!structure?.graph || !structure.extra_config || !chip) {
    return { ok: false, errors: [{ code: "lens.missingInputs" }], nodes: {} };
  }
  const prepared = options.preparedRows?.ok
    ? options.preparedRows
    : prepareNodeLensRows(structure, options);
  if (!prepared.ok) return { ok: false, errors: prepared.errors, nodes: {} };
  return classifyNodeLensForChip(prepared, chip, options);
}
