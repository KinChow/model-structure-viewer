import { aggregateNodeCosts, computeNodeCosts } from "../cost/compute.js";
import { communicationCounter, resolveCommunicationChunks } from "../cost/comm.js";
import { activationTensorBytes } from "../cost/memory.js";
import { nodeCostPerCard, validatePlan } from "../cost/parallel.js";
import { createRooflineClassifier } from "../cost/roofline.js";
import { normalizeConfig } from "../structure/config/normalize.js";
import { resolveFrameworkPlan } from "../cost/sharding.js";

/** 构建一组给定芯片和并行计划下的逐节点理论 roofline 结果。 */
export function buildNodeLens(structure, chip, {
  phase = "prefill",
  batch = 1,
  sequence = 2048,
  chunked = false,
  chunkSize,
  bytesPerElement = 2,
  plan = {},
  efficiency,
  dtype = "bf16",
  frameworkProfile = "neutral",
  interNode = false,
  interNodeBandwidth,
  commLatencySeconds,
  config,
  nodeCosts,
} = {}) {
  if (!structure?.graph || !structure.extra_config || !chip) {
    return { ok: false, errors: [{ code: "lens.missingInputs" }], nodes: {} };
  }
  config ??= normalizeConfig(structure.extra_config);
  const checked = validatePlan(resolveFrameworkPlan(plan, frameworkProfile, config), config);
  if (!checked.ok) return { ok: false, errors: checked.errors, nodes: {} };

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
  const rows = aggregateNodeCosts(ownPerCard);
  const tokens = phase === "decode" ? 1 : sequence;
  const forwardTokens = batch * tokens;
  const { numChunks, chunkTokens } = resolveCommunicationChunks({ tokens, phase, chunked, chunkSize });
  const communication = communicationCounter(config, checked.plan, { batch, tokens, bytesPerElement, frameworkProfile });
  const classify = createRooflineClassifier(chip, { dtype, efficiency, interNode, interNodeBandwidth, commLatencySeconds });
  const nodes = Object.fromEntries(rows.map((row) => {
    const perCardCost = {
      macs: row.aggregate_macs,
      weightBytes: row.aggregate_weightBytes,
      actions: row.aggregate_actions,
      actInBytes: row.actInBytes,
      actOutBytes: row.actOutBytes,
    };
    perCardCost.commBytes = communication(row.node) * row.multiplier;
    perCardCost.commOps = perCardCost.commBytes > 0 ? row.multiplier * numChunks : 0;
    if (perCardCost.actions) {
      perCardCost.actions.commBytes = perCardCost.commBytes;
      perCardCost.actions.commOps = perCardCost.commOps;
    }
    const roofline = classify(perCardCost);
    return [row.path, {
      ...roofline,
      metrics: {
        macs: perCardCost.macs,
        macsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? perCardCost.macs / forwardTokens : null,
        flops: Number.isFinite(perCardCost.macs) ? perCardCost.macs * 2 : null,
        flopsPerToken: Number.isFinite(perCardCost.macs) && forwardTokens > 0 ? (perCardCost.macs * 2) / forwardTokens : null,
        macsSource: row.macs_source,
        // M11-P0-4：W5-2 更名后 times.compute 键已不存在，此行长期渲染 "-"
        computeSeconds: roofline.times.matrix,
        memorySeconds: roofline.times.memory,
        communicationSeconds: roofline.times.comm,
        // Explanatory children of a billed composite do not establish actual
        // intermediate materialization. Generic -1 -> sequence substitution
        // would, e.g., turn pooled block axes into full token axes.
        vramBytes: row.node.attributes?.activation_materialization === "unknown"
          ? null : (row.aggregate_weightBytes || 0) + (row.actInBytes || 0) + (row.actOutBytes || 0),
        memoryBytes: row.node.attributes?.activation_materialization === "unknown"
          ? null : (row.actInBytes || 0) + (row.actOutBytes || 0),
      },
    }];
  }));
  return { ok: true, errors: [], nodes, plan: checked.plan, numChunks, chunkTokens };
}
