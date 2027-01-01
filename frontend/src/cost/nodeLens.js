import { aggregateNodeCosts, computeNodeCosts } from "./compute.js";
import { communicationCounter, resolveCommunicationChunks } from "./comm.js";
import { activationTensorBytes } from "./memory.js";
import { nodeCostPerCard, validatePlan } from "./parallel.js";
import { createRooflineClassifier } from "./roofline.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { resolveFrameworkPlan } from "./sharding.js";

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
} = {}) {
  if (!structure?.graph || !structure.extra_config) {
    return { ok: false, errors: [{ code: "lens.missingInputs" }] };
  }
  config ??= normalizeConfig(structure.extra_config);
  const checked = validatePlan(resolveFrameworkPlan(plan, frameworkProfile, config), config);
  if (!checked.ok) return { ok: false, errors: checked.errors };

  // 切分是叶的事：对本行 own 权重 nodeCostPerCard 一次，再 aggregate。
  // 禁止把已切的 aggregate_weightBytes 再送进 nodeCostPerCard（会 /TP²）。
  const shapeOptions = { batch, sequence, phase, attentionHeads: config.attentionHeads };
  const visionShapeOptions = { ...shapeOptions, vision: true, visionTokens: config.visionTokens || 1 };
  const rowsForLoad = nodeCosts ?? computeNodeCosts(structure.graph, config, { batch, sequence, phase, frameworkProfile });
  const ownPerCard = rowsForLoad.map((row) => {
    const nodeShapeOptions = row.node.attributes?.modality === "vision" ? visionShapeOptions : shapeOptions;
    const actInBytes = row.actions ? row.actions.bytes.actIn
      : activationTensorBytes(row.node.input_shape, nodeShapeOptions, bytesPerElement) * row.multiplier;
    const actOutBytes = row.actions ? row.actions.bytes.actOut
      : activationTensorBytes(row.node.output_shape, nodeShapeOptions, bytesPerElement) * row.multiplier;
    const perCard = nodeCostPerCard({
      macs: row.compute_macs,
      weightBytes: row.weightBytes,
      actions: row.actions,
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
  const aggregatedRows = aggregateNodeCosts(ownPerCard);
  const tokens = phase === "decode" ? 1 : sequence;
  const forwardTokens = batch * tokens;
  const { numChunks, chunkTokens } = resolveCommunicationChunks({ tokens, phase, chunked, chunkSize });
  const communication = communicationCounter(config, checked.plan, { batch, tokens, bytesPerElement, frameworkProfile });

  const rows = aggregatedRows.map((row) => {
    const commBytes = communication(row.node) * row.multiplier;
    const commOps = commBytes > 0 ? row.multiplier * numChunks : 0;
    const actions = row.aggregate_actions
      ? { ...row.aggregate_actions, commBytes, commOps }
      : row.aggregate_actions;
    return {
      path: row.path,
      node: row.node,
      macs_source: row.macs_source,
      aggregate_macs: row.aggregate_macs,
      aggregate_weightBytes: row.aggregate_weightBytes,
      actInBytes: row.actInBytes,
      actOutBytes: row.actOutBytes,
      commBytes,
      commOps,
      actions,
    };
  });

  return {
    ok: true,
    errors: [],
    plan: checked.plan,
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
  const nodes = Object.fromEntries(prepared.rows.map((row) => {
    const perCardCost = {
      macs: row.aggregate_macs,
      weightBytes: row.aggregate_weightBytes,
      actions: row.actions,
      actInBytes: row.actInBytes,
      actOutBytes: row.actOutBytes,
      commBytes: row.commBytes,
      commOps: row.commOps,
    };
    const roofline = classify(perCardCost);
    return [row.path, {
      ...roofline,
      metrics: {
        macs: perCardCost.macs,
        macsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? perCardCost.macs / forwardTokens : null,
        flops: Number.isFinite(perCardCost.macs) ? perCardCost.macs * 2 : null,
        flopsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? (perCardCost.macs * 2) / forwardTokens : null,
        macsSource: row.macs_source,
        computeSeconds: roofline.times.matrix,
        memorySeconds: roofline.times.memory,
        communicationSeconds: roofline.times.comm,
        // Explanatory children of a billed composite do not establish actual
        // intermediate materialization. Generic -1 -> sequence substitution
        // would, e.g., turn pooled block axes into full token axes.
        vramBytes: row.aggregate_weightBytes == null || row.node.attributes?.activation_materialization === "unknown"
          ? null : (row.aggregate_weightBytes || 0) + (row.actInBytes || 0) + (row.actOutBytes || 0),
        memoryBytes: row.node.attributes?.activation_materialization === "unknown"
          ? null : (row.actInBytes || 0) + (row.actOutBytes || 0),
      },
    }];
  }));
  return {
    ok: true,
    errors: [],
    nodes,
    plan: prepared.plan,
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
