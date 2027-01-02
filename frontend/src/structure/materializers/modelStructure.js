import { hasModelArchitecture } from "../registry/resolveArchitecture.js";
import { materializeStructureGraph } from "../graph/materializeStructureGraph.js";
import { deriveStructureCapabilities } from "../capabilities.js";
import { enrichGraphWithTruth } from "../truth/graphTruth.js";
import { assessCheckpointCompleteness } from "../truth/assessCheckpointCompleteness.js";
import { bindSourceRefToGraph } from "../source_ref/bindSourceRef.js";
import { checkpointPathAliases } from "../archs/index.js";
import { galleryAlignmentForGraph } from "../galleryAlignment.js";
import {
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  quantizationConfigOf,
} from "../../shared/quantization.js";

function structureNodeFromSpec(spec) {
  if (spec.kind === "operator") {
    return {
      id: spec.id,
      name: spec.name,
      type: "operator",
      attributes: {
        class: spec.name,
        operator_id: spec.operatorId,
        ...spec.attributes,
      },
      source_fields: Object.keys(spec.attributes || {}),
      confidence: "high",
      children: (spec.children || []).map(structureNodeFromSpec),
      // 节点扩展字段仅在 spec 携带时透传；图边由 Structure IR 单独承载。
      params: spec.params,
      weight_shapes: spec.weight_shapes,
      dtype: spec.dtype,
      input_shape: spec.input_shape,
      output_shape: spec.output_shape,
      value_source: spec.value_source,
      tensor_names: spec.tensor_names,
    };
  }
  return {
    id: spec.id,
    name: spec.name,
    type: spec.type,
    repeat: spec.repeat,
    attributes: spec.attributes || {},
    source_fields: Object.keys(spec.attributes || {}),
    confidence: "high",
    children: (spec.children || []).map(structureNodeFromSpec),
    // 节点扩展字段仅在 spec 携带时透传；图边由 Structure IR 单独承载。
    params: spec.params,
    weight_shapes: spec.weight_shapes,
    dtype: spec.dtype,
    input_shape: spec.input_shape,
    output_shape: spec.output_shape,
    value_source: spec.value_source,
    tensor_names: spec.tensor_names,
  };
}

function normalizeGraphEdges(graph) {
  if (!graph?.edges) return graph;
  return {
    ...graph,
    edges: graph.edges.map((edge) => ({
      ...edge,
      ...(edge.kind === "dataflow" && !edge.evidence ? { evidence: "unknown" } : {}),
      relation: edge.relation ?? null,
      label: edge.label ?? null,
    })),
  };
}

export function isAuthoritativeCheckpointTruth(truth, status) {
  if (!truth) return false;
  if (status != null && status !== "available") return false;
  if (truth.status != null && truth.status !== "available") return false;
  return true;
}

export function materializeModelStructure(ir) {
  const { network, normalized, resolved, configValidation = null, layerConservation = null, options = {}, diagnostics = {} } = ir;
  const rawTruth = isAuthoritativeCheckpointTruth(options.truth, options.checkpointTruthStatus)
    ? options.truth
    : null;
  const quant = quantizationConfigOf(normalized);
  const logicalRoleSummary = rawTruth
    ? logicalParameterSummaryFromTensors(rawTruth.tensors, quant)
    : null;
  const logicalParameterTotal = rawTruth
    ? logicalParameterTotalFromHeader(rawTruth, quant, { roleSummary: logicalRoleSummary })
    : null;
  const truth = rawTruth
    ? {
        ...rawTruth,
        logicalParameterTotal,
        ...(logicalRoleSummary && !rawTruth.logicalParameterCount
          ? { logicalParameterCount: logicalRoleSummary.logicalParameterCount }
          : {}),
      }
    : rawTruth;

  const hasBuilder = hasModelArchitecture(resolved?.architecture);
  const truthDiagnostics = truth ? { strategy: "graph-truth" } : { strategy: "no-truth" };
  let mergedDiagnostics = { ...diagnostics, ...truthDiagnostics };
  const effectiveStrategy = truthDiagnostics.strategy === "no-truth" || !truth
    ? ir.strategy
    : truthDiagnostics.strategy;
  // 根模块即 model（transformers/vLLM 惯例）：瞬态 StructureNode 树，仅用于
  // 物化——Graph IR 是唯一载荷（P7 步骤 7）。
  const incompleteAttrs = hasBuilder && configValidation && !configValidation.valid
    ? {
        structure_scope: "incomplete-config",
        ...(configValidation.missingFields?.length ? { missing_config_fields: configValidation.missingFields } : {}),
        ...(configValidation.invalidFields?.length ? { invalid_config_fields: configValidation.invalidFields } : {}),
      }
    : {};
  const model = {
    id: network.id,
    name: network.name,
    type: "model",
    attributes: {
      class: network.name,
      model_type: normalized.modelType,
      architecture: resolved.architecture || normalized.architecture,
      ...(network.attributes || {}),
      ...incompleteAttrs,
    },
    source_fields: ["model_type", "architecture"],
    confidence: "high",
    children: network.children.map(structureNodeFromSpec),
  };
  let graph = materializeStructureGraph(model, { modelId: options.modelId || network.name });
  const truthPathAliases = checkpointPathAliases(normalized);
  const graphTruth = enrichGraphWithTruth(graph, truth, {
    hasBuilder,
    modelName: network?.name,
    architecture: resolved?.architecture,
    truthPathAliases,
  });
  graph = normalizeGraphEdges(graphTruth.graph);
  const checkpointTrust = assessCheckpointCompleteness({
    graph,
    truth,
    normalized,
    hasBuilder,
    configValidation,
    truthStatus: options.checkpointTruthStatus || (rawTruth ? "available" : "not-requested"),
    truthDiagnostic: options.checkpointTruthDiagnostic || rawTruth?.diagnostic || null,
    truthDiagnostics: graphTruth.diagnostics,
    truthPathAliases,
    sourceKind: options.source || null,
    truthEndpoint: options.checkpointTruthEndpoint || null,
    configCommit: options.configCommit ?? null,
    configRevision: options.configRevision === undefined ? (options.revision ?? null) : options.configRevision,
    truthCommit: options.checkpointTruthCommit ?? null,
    truthRevision: options.checkpointTruthRevision ?? rawTruth?.revision ?? null,
  });
  const sourceRefBound = bindSourceRefToGraph(graph, options.sourceRef);
  graph = sourceRefBound.graph;
  const trustWarnings = [];
  if (rawTruth && !checkpointTrust.capacityUsable) {
    const reasonToCode = {
      "unknown-dtype": "checkpoint-unknown-dtype",
      "shape-conflict": "checkpoint-shape-conflict",
      "summary-size-mismatch": "checkpoint-shape-conflict",
      "unverified-offsets": "checkpoint-unverified-offsets",
      "revision-mismatch": "checkpoint-revision-mismatch",
      "unverified-summary": "checkpoint-unverified-summary",
    };
    const code = reasonToCode[checkpointTrust.reason] || "checkpoint-incomplete-for-capacity";
    const reasonMessages = {
      "unknown-dtype": "Checkpoint contains unverified dtype(s); observed physical bytes are preserved but whole-model deployment capacity is unknown",
      "shape-conflict": "Checkpoint tensor shapes conflict with model config; observed physical bytes are preserved but whole-model deployment capacity is unknown",
      "summary-size-mismatch": "Checkpoint summary size conflicts with declared model architecture; observed physical bytes are preserved but whole-model deployment capacity is unknown",
      "unverified-offsets": "Checkpoint byte offsets are unverified; observed physical bytes are preserved but whole-model deployment capacity is unknown",
      "revision-mismatch": "Checkpoint revision does not match config commit; observed physical bytes are preserved but whole-model deployment capacity is unknown",
      "unverified-summary": "Checkpoint summary lacks verified provenance; observed physical bytes are preserved but whole-model deployment capacity is unknown",
    };
    trustWarnings.push({
      code,
      params: {
        reason: checkpointTrust.reason || "incomplete",
        missingGroups: checkpointTrust.missingGroups.join(", "),
      },
      message: reasonMessages[checkpointTrust.reason]
        || "Checkpoint does not cover all required model weight groups/layers; observed physical bytes are preserved but whole-model deployment capacity is unknown",
    });
  }
  mergedDiagnostics = {
    ...diagnostics,
    ...graphTruth.diagnostics,
    warnings: [...(diagnostics.warnings || []), ...trustWarnings],
    checkpoint_trust: checkpointTrust,
    source_ref: sourceRefBound.diagnostics,
    ...(options.checkpointTruthDiagnostic ? { checkpoint_truth_diagnostic: options.checkpointTruthDiagnostic } : {}),
  };
  const graphRoot = graph.nodes.find((node) => node.id === graph.root_id);
  const physicalStorage = Boolean(
    rawTruth && (
      (Number.isFinite(rawTruth.storageBytes) && rawTruth.storageBytes > 0)
      || (Number.isFinite(rawTruth.parameterTotal) && rawTruth.parameterTotal > 0)
      || (rawTruth.parameterCount && Object.values(rawTruth.parameterCount).some((n) => Number.isFinite(n) && n > 0))
    ),
  );
  const capabilities = deriveStructureCapabilities({
    graph,
    hasBuilder,
    configValidation,
    physicalStorage,
    diagnostics: mergedDiagnostics,
  });

  return {
    capabilities,
    summary: {
      strategy: graphTruth.diagnostics.strategy === "no-truth" ? ir.strategy : graphTruth.diagnostics.strategy,
      model_family: graphRoot?.name || network.name,
      model_type: normalized.modelType,
      architecture: resolved.architecture || normalized.architecture || normalized.modelType,
      text_layers: normalized.layers,
      ...(layerConservation ? {
        physical_layers: layerConservation.physicalLayers,
        executed_layers: layerConservation.executedLayers,
        folded_layer_groups: layerConservation.foldedGroups,
      } : {}),
      vision_layers: normalized.visionLayers,
      vision_hidden_size: normalized.visionHiddenSize,
      vision_output_size: normalized.visionOutputSize,
      hidden_size: normalized.hiddenSize,
      num_attention_heads: normalized.attentionHeads,
      num_key_value_heads: normalized.kvHeads,
      num_local_experts: normalized.experts,
      n_routed_experts: normalized.experts,
      num_experts_per_tok: normalized.expertsPerToken,
      max_position_embeddings: normalized.contextLength,
      // 真值：逻辑模型参数量与物理存储口径分离；packed checkpoint 的 storage-elements
      // 及 storage_bytes 单独保留，无法确认逻辑参数量时显式留空。
      parameters_total: truth ? (truth.logicalParameterTotal ?? null) : null,
      parameters_by_dtype: truth?.parameterCount ?? null,
      parameters_by_logical_dtype: truth?.logicalParameterCount ?? null,
      parameters_storage_total: truth?.parameterTotal ?? null,
      parameters_storage_bytes: truth?.storageBytes ?? null,
      gallery_alignment: galleryAlignmentForGraph(graph, resolved.architecture || normalized.architecture),
    },
    source: {
      kind: options.source || "config",
      model_id: options.modelId,
      revision: options.revision,
      strategy: graphTruth.diagnostics.strategy === "no-truth" ? effectiveStrategy : graphTruth.diagnostics.strategy,
      checkpoint_truth: options.checkpointTruthStatus || (rawTruth ? "available" : "not-requested"),
      checkpoint_truth_method: options.checkpointTruthMethod || rawTruth?.method || null,
      checkpoint_truth_error: options.checkpointTruthError || null,
      checkpoint_trust: checkpointTrust,
      ...(options.checkpointTruthDiagnostic ? { checkpoint_truth_diagnostic: options.checkpointTruthDiagnostic } : {}),
      config_endpoint: options.configEndpoint || null,
      config_revision: options.configRevision === undefined ? (options.revision ?? null) : options.configRevision,
      config_commit: options.configCommit ?? null,
      checkpoint_truth_endpoint: options.checkpointTruthEndpoint || null,
      checkpoint_truth_revision: options.checkpointTruthRevision ?? null,
      checkpoint_truth_commit: options.checkpointTruthCommit ?? null,
      diagnostics: mergedDiagnostics,
    },
    graph,
    extra_config: normalized.raw,
  };
}
