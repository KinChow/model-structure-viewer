import {
  graphSupportsForwardAnalysis,
  isCheckpointSkeletonGraph,
  isIncompleteConfigGraph,
  isUnsupportedArchitectureGraph,
} from "../structure/graph/selectors.js";
import { bytesPerDtype, graphWeightLedger, memoryBreakdown } from "./memory.js";
import { computeNodeCosts } from "./compute.js";
import { addNullable, extractComputeDtypes, mergeComputeDtypes } from "./nullable.js";
import { logicalParameterTotalFromHeader, quantizationConfigOf } from "./quantBytes.js";

const PACKED_OR_SCALE_DTYPES = new Set([
  "I32", "INT32", "U32", "UINT32", "I16", "INT16", "U16", "UINT16",
  "I8", "INT8", "U8", "UINT8", "F8_E8M0",
]);

/** 仅供部署默认策略使用的内存入口；与 Cost 复用同一份驻留账本。 */
export function aggregateModelMemory({ graph, config, parameterCount, logicalParameterTotal, storageBytes, checkpointTruthStatus, checkpointCapacityUsable = true, batch = 1, sequence = 1,
  kvBytes = 2, weightBytesPerParameter, frameworkProfile = "neutral", speculative = {} } = {}) {
  const truthAuthoritative = checkpointTruthStatus == null || checkpointTruthStatus === "available";
  const counts = truthAuthoritative
    ? Object.entries(parameterCount || {}).filter(([, count]) => Number.isFinite(count) && count > 0)
    : [];
  const effectiveLogicalTotal = truthAuthoritative ? logicalParameterTotal : null;
  const explicitUnknownLogical = truthAuthoritative && logicalParameterTotal === null;
  const effectiveStorageBytes = truthAuthoritative && Number.isFinite(storageBytes) && storageBytes > 0
    ? storageBytes
    : null;
  const hasCheckpoint = counts.length > 0 || effectiveStorageBytes != null;
  const hasWeightOverride = typeof weightBytesPerParameter === "number" && weightBytesPerParameter > 0;
  const quant = quantizationConfigOf(config);
  let weightBytes = 0;
  let weightSource;
  if (hasCheckpoint && checkpointCapacityUsable === false) {
    weightBytes = null;
    weightSource = "unknown";
  } else if (hasWeightOverride && Number.isFinite(effectiveLogicalTotal) && effectiveLogicalTotal > 0) {
    weightBytes = effectiveLogicalTotal * weightBytesPerParameter;
    weightSource = "what-if";
  } else if (hasWeightOverride && hasCheckpoint) {
    const hasPackedOrScale = counts.some(([dtype]) => PACKED_OR_SCALE_DTYPES.has(String(dtype).toUpperCase()));
    if (explicitUnknownLogical || counts.length === 0) {
      weightBytes = null;
      weightSource = "unknown";
    } else if (quant || hasPackedOrScale) {
      const derivedLogical = logicalParameterTotalFromHeader({ parameterCount }, quant);
      if (Number.isFinite(derivedLogical) && derivedLogical > 0) {
        weightBytes = derivedLogical * weightBytesPerParameter;
        weightSource = "what-if";
      } else {
        weightBytes = null;
        weightSource = "unknown";
      }
    } else {
      for (const [, count] of counts) weightBytes += count;
      weightBytes *= weightBytesPerParameter;
      weightSource = "what-if";
    }
  } else if (!hasWeightOverride && effectiveStorageBytes != null) {
    weightBytes = effectiveStorageBytes;
    weightSource = "checkpoint";
  } else if (hasCheckpoint && counts.length > 0) {
    let allDtypesKnown = true;
    for (const [dtype, count] of counts) {
      const unitBytes = bytesPerDtype(dtype, null);
      if (unitBytes == null) {
        allDtypesKnown = false;
        break;
      }
      weightBytes += count * unitBytes;
    }
    if (allDtypesKnown) {
      weightSource = "checkpoint";
    } else {
      weightBytes = null;
      weightSource = "unknown";
    }
  } else {
    const ledger = graphWeightLedger(graph);
    if (hasWeightOverride) {
      weightBytes = ledger.withMtp.elements * weightBytesPerParameter;
      weightSource = "what-if";
    } else {
      const quantResult = quantCapacityResult(graph, quant, config);
      if (quantResult.incomplete) {
        weightBytes = null;
        weightSource = "unknown";
      } else {
        weightBytes = quantResult.bytes;
        weightSource = (ledger.shapedBytes > 0 || ledger.withMtp.bytes > 0)
          ? (quant ? "derived-quantized" : "node")
          : "empty";
      }
    }
  }
  const memory = memoryBreakdown({
    weightBytes, graph, batch, tokens: sequence, kvBytes, frameworkProfile, config, speculative,
  });
  if (hasCheckpoint && checkpointCapacityUsable === false && effectiveStorageBytes != null) {
    memory.observedStorageBytes = effectiveStorageBytes;
  }
  if (hasWeightOverride) memory.accounting.targetPrecision = weightBytesPerParameter;
  return { memory, weightSource };
}

export function aggregateCost({ graph, config, parameterCount, logicalParameterTotal, storageBytes, checkpointTruthStatus, checkpointCapacityUsable = true, batch = 1, sequence = 1, phase = "prefill", visionTokens,
  kvBytes = 2, weightBytesPerParameter, frameworkProfile = "neutral", speculative = {}, nodeCosts } = {}) {
  const skeleton = isCheckpointSkeletonGraph(graph);
  const unsupported = isUnsupportedArchitectureGraph(graph);
  const incompleteConfig = isIncompleteConfigGraph(graph);
  if (skeleton || unsupported || incompleteConfig || (!graphSupportsForwardAnalysis(graph) && !nodeCosts?.length)) {
    const capabilityReason = skeleton
      ? "checkpoint-skeleton"
      : unsupported
        ? "unsupported-architecture"
        : incompleteConfig
          ? "incomplete-config"
          : "empty-graph";
    const truthAuthoritative = checkpointTruthStatus == null || checkpointTruthStatus === "available";
    const physicalStorageBytes = truthAuthoritative && Number.isFinite(storageBytes) && storageBytes > 0
      ? storageBytes
      : null;
    const weightSource = physicalStorageBytes != null ? "checkpoint" : "empty";
    const memory = physicalStorageBytes != null && !skeleton
      ? {
        weightBytes: physicalStorageBytes,
        bufferBytes: null,
        kvBytes: null,
        stateBytes: null,
        speculativeStateBytes: null,
        totalBytes: null,
        accounting: null,
      }
      : null;
    return {
      phase, batch, sequence, memory, weightSource, physicalStorageBytes,
      forwardSupported: false, capabilityReason,
      nodes: [], actions: null, computeComplete: false,
      unknownComputePaths: [graph?.root_id || "root"], totalMacs: null, totalFlops: null, knownMacs: null,
      macsPerToken: null, flopsPerToken: null,
    };
  }
  const { memory, weightSource } = aggregateModelMemory({
    graph, config, parameterCount, logicalParameterTotal, storageBytes, checkpointTruthStatus, checkpointCapacityUsable, batch, sequence, kvBytes, weightBytesPerParameter, frameworkProfile, speculative,
  });
  const rawNodes = nodeCosts ?? computeNodeCosts(graph, config, { batch, sequence, phase, visionTokens: visionTokens ?? undefined, frameworkProfile });
  const nodes = projectWeightRows(graph, config, rawNodes, memory.weightBytes, weightBytesPerParameter);
  const unknownComputePaths = nodes
    .filter((row) => row.compute_macs == null)
    .map((row) => row.path);
  const knownMacs = nodes.reduce((sum, row) => sum + (row.compute_macs ?? 0), 0);
  const computeComplete = unknownComputePaths.length === 0;
  const totalMacs = computeComplete ? knownMacs : null;
  const forwardTokens = batch * (phase === "decode" ? 1 : sequence);
  const actions = summarizeActions(nodes, computeComplete);
  return { phase, batch, sequence, memory, weightSource, forwardSupported: true, capabilityReason: null,
    nodes, totalMacs, totalFlops: totalMacs == null ? null : totalMacs * 2,
    actions,
    knownMacs, computeComplete, unknownComputePaths,
    macsPerToken: totalMacs != null && forwardTokens > 0 ? totalMacs / forwardTokens : null,
    flopsPerToken: totalMacs != null && forwardTokens > 0 ? (totalMacs * 2) / forwardTokens : null,
    macsSources: summarizeMacsSources(nodes),
    assumptions: { theoretical: true, kvBytes, frameworkProfile, quantization: config?.quantizationMethod || null,
      weightBytesPerParameter: config?.quantizationBytesPerParameter || null } };
}

// 模型级动作向量汇总（§3.4：ERT 与 counts 分离）；任一叶子未实现则整体 unknown。
// 严格逐字段传播 null（与 actionsByFormulaGroup / addActions 同口径）。
function summarizeActions(nodes, computeComplete) {
  if (!computeComplete) return null;
  const optByte = (bytes, key) => (bytes && Object.hasOwn(bytes, key) ? bytes[key] : 0);
  return nodes.reduce((acc, row) => {
    const a = row.actions;
    if (!a) return acc;
    acc.matrix = addNullable(acc.matrix, a.matrix);
    acc.computeDtypes = mergeComputeDtypes(acc.computeDtypes, extractComputeDtypes(a));
    acc.vector = addNullable(acc.vector, a.vector);
    acc.sfu = addNullable(acc.sfu, a.sfu);
    acc.weights = addNullable(acc.weights, a.bytes?.weights);
    acc.actIn = addNullable(acc.actIn, a.bytes?.actIn);
    acc.actOut = addNullable(acc.actOut, a.bytes?.actOut);
    acc.kvRead = addNullable(acc.kvRead, optByte(a.bytes, "kvRead"));
    acc.indexRead = addNullable(acc.indexRead, optByte(a.bytes, "indexRead"));
    return acc;
  }, { matrix: 0, vector: 0, sfu: 0, weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0, computeDtypes: {} });
}

function summarizeMacsSources(nodes) {
  return nodes.reduce((counts, row) => {
    const source = row.macs_source || "unknown";
    counts[source] = (counts[source] || 0) + 1;
    return counts;
  }, {});
}

/**
 * 量化容量（无 checkpoint、树可枚举时）：
 *   base = 图上声明的驻留字节（bf16 + 已标 param_dtype 的 fp32）；被量化矩阵换为其精确
 *   字节（fp8 1B + scale / gptq 0.5B + scales+zeros）。
 * **排除矩阵（modules_to_not_convert / dynamic 命中）必须留在 bf16 桶** ——
 * 它们以未量化精度运行，若留在标量量化宽（如 fp8 的 1B）会把排除项算小
 *（M2.7 实测 lm_head/gate 排除后出现 -150,048 的反常下降，2026-09-09 修正）。
 * 无图 → 0，不编造闭式（原则 §3.8）。
 */
function quantCapacityResult(graph, quant, config) {
  const scalarBytes = config?.quantizationBytesPerParameter || 2;
  const fallbackBytes = !quant && scalarBytes !== 2 ? scalarBytes : 2;
  const ledger = graphWeightLedger(graph, { fallbackBytes, quant });
  return {
    bytes: ledger.withMtp.bytes,
    incomplete: Boolean(quant && ledger.quantEstimateIncomplete),
  };
}

// Keep the checkpoint total authoritative. Matrix declarations determine
// relative storage, while action counts already account for active experts.
function projectWeightRows(graph, config, rows, total, precision) {
  if (!graph) return rows;
  // Packed storage alone cannot establish a target-precision matrix size.
  // Preserve known zeroes, but never expose the template's BF16 fallback.
  if (total == null) return rows.map(row => {
    const reads = row.actions?.bytes?.weights;
    if (!row.weightBytes && !reads) return row;
    const actions = reads ? { ...row.actions, bytes: { ...row.actions.bytes, weights: null } } : row.actions;
    return { ...row, weightBytes: row.weightBytes ? null : row.weightBytes, actions };
  });
  const base = graphWeightLedger(graph);
  const actual = graphWeightLedger(graph, { quant: precision ? null : quantizationConfigOf(config) });
  if (!actual.graphBytes) return rows;
  const scale = total / actual.graphBytes;
  return rows.map(row => {
    const natural = base.byPath.get(row.path);
    if (!natural) return row;
    const ratio = (actual.byPath.get(row.path) ?? natural) / natural;
    const weightBytes = row.weightBytes * ratio * scale;
    const read = row.actions?.bytes?.weights;
    if (read == null || !read) return { ...row, weightBytes };
    const bytes = { ...row.actions.bytes, weights: read * (precision ? precision / 2 : ratio) };
    return { ...row, weightBytes, actions: { ...row.actions, bytes } };
  });
}
