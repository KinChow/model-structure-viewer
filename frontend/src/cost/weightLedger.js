// Static Graph IR weight ledger, draft-path classification, and dtype byte-width lookup.
import { paramBytes } from "../structure/operators/formulas/paramDtypes.js";
import { walkStructure } from "./traverse.js";
import { graphNodeAt } from "../structure/graph/selectors.js";
import {
  isExcludedByQuant,
  isQuantizedPath,
  quantLinearWeightBytes,
  quantizationConfigOf,
} from "./quantBytes.js";

const BYTES_PER_DTYPE = {
  BF16: 2, F16: 2, FP16: 2, F32: 4, FP32: 4,
  F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1, F8_E4M3FNUZ: 1, F8_E5M2FNUZ: 1, I8: 1,
  BFLOAT16: 2, FLOAT16: 2, FLOAT32: 4,
  U8: 1, UINT8: 1, INT8: 1, I16: 2, INT16: 2, I32: 4, INT32: 4, I64: 8, INT64: 8,
  F4: 0.5, FP4: 0.5, F4_E2M1: 0.5, F4_E4M3S16: 0.5625, F4_E8M0S32: 0.53125,
  F8_E8M0S128: 1.03125,
};

const DRAFT_PATH_RE = /(^|\.)(?:mtp|dfly_layers)(\.|$)/;
const draftPathsByNodes = new WeakMap();
const weightLedgers = new WeakMap();

export function bytesPerDtype(dtype, fallback = 2) {
  return BYTES_PER_DTYPE[String(dtype || "").replace(/^torch\./i, "").toUpperCase()] ?? fallback;
}

function product(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return 0;
  return shape.reduce((total, value) => total * (Number.isFinite(value) && value >= 0 ? value : 0), 1);
}

export function nodeWeightBytes(node) {
  if (!node?.weight_shapes) return 0;
  const dtypes = node.attributes?.weight_dtypes || {};
  const fallback = bytesPerDtype(node.dtype);
  return Object.entries(node.weight_shapes).reduce(
    (total, [name, shape]) => total + product(shape) * bytesPerDtype(dtypes[name] || node.dtype, fallback),
    0,
  );
}

function groupElements(group) {
  return (group.count ?? 1) * (group.matrices ?? 1) * (group.out || 0) * (group.in || 0);
}

function groupBytes(group, fallbackBytes = 2) {
  return groupElements(group) * (group.param_dtype ? paramBytes(group.param_dtype) : fallbackBytes);
}

/** Single-node resident weight bytes: checkpoint shapes take precedence over weightMatrices. */
export function nodeWeightCapacityBytes(node, { fallbackBytes = 2 } = {}) {
  const shaped = nodeWeightBytes(node);
  if (shaped > 0) return shaped;
  const declaration = node?.attributes?.weightMatrices;
  if (!Array.isArray(declaration) || declaration.length === 0) return 0;
  return declaration.reduce((total, group) => (
    total + (group.shared ? 0 : groupBytes(group, fallbackBytes))
  ), 0);
}

/** Identify draft (MTP / DSpark / DFLY) canonical paths in the graph (cached per nodes array). */
export function cachePathSets(graph) {
  const nodes = graph?.nodes;
  const cached = nodes && draftPathsByNodes.get(nodes);
  if (cached) return cached;
  const canonOf = (node) => node?.canonical_id || node?.module_id || node?.id;
  const draft = new Set();
  const dspark = new Set();
  for (const node of nodes || []) {
    let current = node;
    let draftPath = false;
    let dsparkPath = false;
    while (current) {
      if (current.type === "dspark") {
        draftPath = true;
        dsparkPath = true;
        break;
      }
      if (current.type === "mtp" || DRAFT_PATH_RE.test(String(canonOf(current) || ""))) {
        draftPath = true;
      }
      current = current.parent_id != null ? graphNodeAt(graph, current.parent_id) : null;
    }
    if (draftPath) draft.add(canonOf(node));
    if (dsparkPath) dspark.add(canonOf(node));
  }
  const paths = { draft, dspark };
  if (nodes) draftPathsByNodes.set(nodes, paths);
  return paths;
}

function declaredGroupBytes(group, nodePath, nodeExcluded, fallbackBytes, quant) {
  if (!quant || nodeExcluded || group.quantizable === false) {
    return groupBytes(group, fallbackBytes);
  }
  const targetPath = group.physical_target || nodePath;
  if (!isQuantizedPath(targetPath, quant)) {
    return groupBytes(group, fallbackBytes);
  }
  const perMatrix = quantLinearWeightBytes({ out: group.out, inn: group.in, quant, path: targetPath });
  if (perMatrix == null) return groupBytes(group, fallbackBytes);
  return perMatrix * (group.count ?? 1) * (group.matrices ?? 1);
}

function buildWeightLedger(graph, fallbackBytes = 2, quant = null) {
  const withMtp = { elements: 0, bytes: 0 };
  const withoutMtp = { elements: 0, bytes: 0 };
  const byPath = new Map();
  const { draft } = cachePathSets(graph);
  const containersWithChildWeights = new Set();
  for (const rawNode of graph?.nodes || []) {
    if (rawNode.type === "checkpoint-gaps" || rawNode.attributes?.execution_role === "diagnostic") continue;
    if (!(rawNode.attributes?.weightMatrices?.length > 0)) continue;
    let parentId = rawNode.parent_id;
    while (parentId != null && !containersWithChildWeights.has(parentId)) {
      containersWithChildWeights.add(parentId);
      parentId = graphNodeAt(graph, parentId)?.parent_id ?? null;
    }
  }
  let shapedBytes = 0;
  let bufferElements = 0;
  let draftBytes = 0;
  let graphBytes = 0;
  let unattributedBytes = 0;
  walkStructure(graph, ({ node, path, weightResident, diagnostic }) => {
    if (diagnostic) {
      const gapBytes = nodeWeightBytes(node);
      if (gapBytes > 0) unattributedBytes += gapBytes;
      return;
    }
    if (weightResident === 0) return;
    bufferElements += (node.attributes.buffer_elements || 0) * weightResident;
    const isDraft = draft.has(node.id);
    const includeInBackbone = !isDraft;
    const isContainerShadowedByChildren = node.children.length > 0
      && !(node.attributes?.weightMatrices?.length > 0)
      && containersWithChildWeights.has(path);
    const shaped = isContainerShadowedByChildren ? 0 : nodeWeightBytes(node);
    let ownBytes = shaped;
    if (shaped > 0) {
      const bytes = shaped * weightResident;
      shapedBytes += bytes;
      withMtp.bytes += bytes;
      if (includeInBackbone) withoutMtp.bytes += bytes;
    } else {
      ownBytes = 0;
      const declaration = node.attributes.weightMatrices;
      const nodePath = String(node.id || "");
      const nodeExcluded = quant ? isExcludedByQuant(nodePath, quant, { expandFused: false }) : false;
      for (const group of Array.isArray(declaration) ? declaration : []) {
        if (group.shared) continue;
        const elements = groupElements(group) * weightResident;
        const bytes = declaredGroupBytes(group, nodePath, nodeExcluded, fallbackBytes, quant);
        ownBytes += bytes;
        withMtp.elements += elements;
        withMtp.bytes += bytes * weightResident;
        if (includeInBackbone) {
          withoutMtp.elements += elements;
          withoutMtp.bytes += bytes * weightResident;
        }
      }
    }
    if (ownBytes !== 0) byPath.set(path, ownBytes);
    const residentBytes = ownBytes * weightResident;
    graphBytes += residentBytes;
    if (isDraft) draftBytes += residentBytes;
  });
  return { withMtp, withoutMtp, byPath, shapedBytes, bufferElements, draftBytes, graphBytes, unattributedBytes };
}

const EMPTY_WEIGHT_LEDGER = buildWeightLedger();

/** Static Graph IR facts shared by workload accounting, Fit and node costs. */
export function graphWeightLedger(graph, { fallbackBytes = 2, quant = null } = {}) {
  if (!graph?.nodes?.length) return EMPTY_WEIGHT_LEDGER;
  let cache = weightLedgers.get(graph);
  if (!cache || cache.nodes !== graph.nodes || cache.rootId !== graph.root_id) {
    cache = { nodes: graph.nodes, rootId: graph.root_id, entries: [] };
    weightLedgers.set(graph, cache);
  }
  const hit = cache.entries.find((entry) => entry.fallbackBytes === fallbackBytes && entry.quant === quant);
  if (hit) return hit.ledger;
  const ledger = buildWeightLedger(graph, fallbackBytes, quant);
  cache.entries.push({ fallbackBytes, quant, ledger });
  if (cache.entries.length > 4) cache.entries.shift();
  return ledger;
}

/** Preserve checkpoint-shape precedence and the config-only parameter tally. */
export function graphWeightCapacity(graph, { fallbackBytes = 2, includeMtp = true, quant = null } = {}) {
  const ledger = graphWeightLedger(graph, { fallbackBytes, quant });
  return { ...(includeMtp ? ledger.withMtp : ledger.withoutMtp) };
}

export function declaredElementsForHeader(graph, header) {
  const withMtp = graphWeightCapacity(graph).elements;
  const withoutMtp = graphWeightCapacity(graph, { includeMtp: false }).elements;
  if (Number.isFinite(header?.mtp_tensor_count)) {
    const includeMtp = header.mtp_tensor_count > 0;
    return { declared: includeMtp ? withMtp : withoutMtp, withMtp, withoutMtp, includeMtp };
  }
  const headerElements = Number(header?.parameterTotal);
  if (!Number.isFinite(headerElements) || headerElements <= 0) {
    return { declared: withMtp, withMtp, withoutMtp, includeMtp: true };
  }
  const closerWithout = Math.abs(withoutMtp - headerElements) < Math.abs(withMtp - headerElements);
  return { declared: closerWithout ? withoutMtp : withMtp, withMtp, withoutMtp, includeMtp: !closerWithout };
}

export function graphShapedWeightBytes(graph) {
  return graphWeightLedger(graph).shapedBytes;
}

/** Buffer bytes (e.g. tid2eid): leaf `buffer_elements` * 4B int32. */
export function bufferBytesFromGraph(graph, bytesPerElement = 4) {
  return graphWeightLedger(graph).bufferElements * bytesPerElement;
}

/** Resident weight bytes of draft subtrees (MTP / DSpark), scaled to total weight if supplied. */
export function draftWeightBytes(graph, weightBytesTotal = null, config = null) {
  const quant = config ? quantizationConfigOf(config) : null;
  const { draftBytes, graphBytes } = graphWeightLedger(graph, { quant });
  if (!(graphBytes > 0)) return 0;
  if (typeof weightBytesTotal === "number" && weightBytesTotal > 0) {
    return weightBytesTotal * (draftBytes / graphBytes);
  }
  return draftBytes;
}
