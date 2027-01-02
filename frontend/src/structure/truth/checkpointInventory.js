// Pure checkpoint evidence extraction & structural/per-layer/summary inspection.
// Separated from trust policy decisions in assessCheckpointCompleteness.js so
// evidence gathering and projection/shape matching can be tested independently.
import { canonicalModulePath } from "../../shared/modulePath.js";
import { collectCompressedTensorGroups, parseQuantizationSpec, quantizationConfigOf } from "../../shared/quantization.js";

export const OPTIONAL_DRAFT_RE = /(?:^|\.)(?:mtp|dspark|draft|dfly_layers)(?:\.|$)/i;
export const LAYER_INDEX_RE = /(?:^|\.)layers\.(\d+)(?:\.|$)/;
export const LAYER_RANGE_RE = /^(\d+)\.\.(\d+)$/;
export const ATTN_SEGMENT_RE = /(?:^|\.)(?:self_attn|linear_attn|attention|attn|mamba|mixer|temporal_block|q_proj|k_proj|v_proj|o_proj|qkv_proj|q_a_proj|kv_a_proj|in_proj|out_proj)(?:\.|$)/;
export const FFN_SEGMENT_RE = /(?:^|\.)(?:mlp|block_sparse_moe|experts|moe|feed_forward|ffn|switch_mlp|shared_experts|gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|fc1|fc2)(?:\.|$)/;
export const VISION_ROOT_RE = /^(?:visual|vision_tower|vision|vit)(?:\.|$)/;

// Only dtypes that pack multiple sub-byte parameters into a single storage element
// allow storage element counts below 1:1 logical ratio.
const BIT_PACKED_DTYPES = new Set([
  "I32", "INT32", "U32", "UINT32", "I16", "INT16", "U16", "UINT16",
  "I8", "INT8", "U8", "UINT8", "F4", "F6_E3M2", "F6_E2M3",
]);
const SCALAR_WEIGHT_DTYPES = new Set([
  "BF16", "BFLOAT16", "F16", "FP16", "FLOAT16", "F32", "FP32", "FLOAT32",
  "F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ",
]);
const SUMMARY_BYTES_PER_DTYPE = {
  BF16: 2, BFLOAT16: 2, F16: 2, FP16: 2, FLOAT16: 2, F32: 4, FP32: 4, FLOAT32: 4,
  F64: 8, FLOAT64: 8,
  F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1, F8_E4M3FNUZ: 1, F8_E5M2FNUZ: 1,
  I8: 1, INT8: 1, U8: 1, UINT8: 1, I16: 2, INT16: 2, U16: 2, UINT16: 2,
  I32: 4, INT32: 4, U32: 4, UINT32: 4, I64: 8, INT64: 8,
  F4: 0.5, FP4: 0.5, F4_E2M1: 0.5,
};
const REQUIRED_LINEAR_PROJECTIONS = new Set([
  "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj",
  "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
  "in_proj_qkv", "in_proj_qkvz", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
  "gate_proj", "up_proj", "down_proj", "gate_up_proj",
  "w1", "w2", "w3", "fc1", "fc2",
]);
const AUX_TENSOR_SUFFIX_RE = /(?:^|\.)(?:qzeros|g_idx|scales|weight_scale|weight_scale_inv|weight_shape|weight_zero_point|weight_global_scale|input_global_scale|scale_inv|bias)$|_(?:scale|shape|zero_point)$/;
const PACK_FACTORS = [2, 4, 8, 16];

export function isDiagnosticOrOptionalNode(node) {
  if (!node) return true;
  if (node.type === "checkpoint-gaps") return true;
  if (node.attributes?.execution_role === "diagnostic") return true;
  if (node.attributes?.weight_resident === false) return true;
  if (node.attributes?.checkpoint_module === false) return true;
  const cid = canonicalModulePath(node.canonical_id || node.module_id || "");
  if (OPTIONAL_DRAFT_RE.test(cid)) return true;
  return false;
}

function isEmbeddingNode(node, cid) {
  return node.type === "embedding" || /(?:^|\.)embed_tokens$/.test(cid);
}

function isLmHeadNode(cid) {
  return /(?:^|\.)lm_head$/.test(cid);
}

function isDecoderLayerPath(cid) {
  return LAYER_INDEX_RE.test(cid);
}

function declaredElementsOf(node) {
  const decls = node?.attributes?.weightMatrices;
  if (!Array.isArray(decls) || decls.length === 0) return 0;
  let total = 0;
  for (const decl of decls) {
    if (decl?.shared) continue;
    const count = Number.isFinite(decl?.count) && decl.count > 0 ? decl.count : 1;
    const matrices = Number.isFinite(decl?.matrices) && decl.matrices > 0 ? decl.matrices : 1;
    let elems = 0;
    if (Array.isArray(decl?.shape) && decl.shape.length > 0) {
      elems = decl.shape.reduce((acc, dim) => acc * (Number.isFinite(dim) && dim > 0 ? dim : 0), 1);
    } else if (Number.isFinite(decl?.in) && Number.isFinite(decl?.out) && decl.in > 0 && decl.out > 0) {
      elems = decl.in * decl.out;
    }
    total += count * matrices * elems;
  }
  return total;
}

function parseLayerRange(node) {
  const raw = node?.attributes?.physical_range || node?.attributes?.range;
  const match = LAYER_RANGE_RE.exec(String(raw || ""));
  if (!match) return null;
  const start = Number(match[1]);
  const end = Number(match[2]);
  return Number.isSafeInteger(start) && Number.isSafeInteger(end) && end >= start ? { start, end } : null;
}

function substituteLayerIndex(path, fromIdx, toIdx) {
  if (!path || fromIdx === toIdx) return path;
  return String(path).replace(
    new RegExp(`(^|\\.)layers\\.${fromIdx}(?=\\.|$)`),
    `$1layers.${toIdx}`,
  );
}

function extractLinearProjectionSpec(cid, node) {
  const decls = node?.attributes?.weightMatrices;
  if (!Array.isArray(decls) || decls.length !== 1) return null;
  const decl = decls[0];
  if (!decl || decl.shared) return null;
  const count = Number.isFinite(decl.count) && decl.count > 0 ? decl.count : 1;
  const matrices = Number.isFinite(decl.matrices) && decl.matrices > 0 ? decl.matrices : 1;
  const out = Number.isSafeInteger(decl.out) && decl.out > 1
    ? decl.out
    : (Array.isArray(decl.shape) && decl.shape.length === 2 && Number.isSafeInteger(decl.shape[0]) && decl.shape[0] > 1 ? decl.shape[0] : 0);
  const inn = Number.isSafeInteger(decl.in) && decl.in > 1
    ? decl.in
    : (Array.isArray(decl.shape) && decl.shape.length === 2 && Number.isSafeInteger(decl.shape[1]) && decl.shape[1] > 1 ? decl.shape[1] : 0);
  if (!(out > 1 && inn > 1)) return null;
  const targetPath = canonicalModulePath(decl.physical_target || cid);
  const lastDot = targetPath.lastIndexOf(".");
  if (lastDot < 0) return null;
  const container = targetPath.slice(0, lastDot);
  const leafName = targetPath.slice(lastDot + 1);
  if (!REQUIRED_LINEAR_PROJECTIONS.has(leafName)) return null;
  const roleGroup = ATTN_SEGMENT_RE.test(targetPath)
    ? "decoder_attention"
    : FFN_SEGMENT_RE.test(targetPath)
      ? "decoder_ffn"
      : null;
  if (!roleGroup) return null;
  return {
    path: targetPath,
    container,
    leafName,
    roleGroup,
    out,
    in: inn,
    count,
    matrices,
  };
}

/**
 * Extract global weight groups, per-physical-layer expected element baselines,
 * and per-layer required linear projections from the materialized template graph.
 */
export function buildRequiredWeightInventory(graph, normalized) {
  const groups = {
    embedding: { expected: false, bound: [] },
    decoder_attention: { expected: false, bound: [] },
    decoder_ffn: { expected: false, bound: [] },
    output_head: { expected: false, bound: [] },
    vision: { expected: false, bound: [] },
  };
  const expectedLayerElements = new Map();
  const expectedLayerProjections = new Map();
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const childrenByParent = new Map();
  const nodeById = new Map();
  for (const node of nodes) {
    nodeById.set(node.id, node);
    const parentId = node.parent_id ?? null;
    if (!childrenByParent.has(parentId)) childrenByParent.set(parentId, []);
    childrenByParent.get(parentId).push(node);
  }

  let expectedModelElements = 0;
  function walk(nodeId, inheritedRepeat = 1, activeLayerRange = null) {
    const node = nodeById.get(nodeId);
    if (!node || isDiagnosticOrOptionalNode(node)) return;
    const cid = canonicalModulePath(node.canonical_id || node.module_id || "");
    const isBound = node.value_source === "checkpoint";
    const ownDeclared = declaredElementsOf(node);
    const hasWeights = ownDeclared > 0;
    const children = childrenByParent.get(nodeId) || [];
    const childHasExplicitRepeat = children.some((child) => Number.isFinite(child.repeat));
    const ownRepeat = Number.isFinite(node.repeat) && node.repeat > 0 ? node.repeat : 1;
    const effectiveMultiplier = inheritedRepeat * ownRepeat;
    expectedModelElements += ownDeclared * inheritedRepeat;

    let layerRange = activeLayerRange;
    if (!layerRange && node.type === "layer-group" && !VISION_ROOT_RE.test(cid)) {
      layerRange = parseLayerRange(node);
    }
    if (ownDeclared > 0 && layerRange) {
      const projSpec = extractLinearProjectionSpec(cid, node);
      for (let idx = layerRange.start; idx <= layerRange.end; idx += 1) {
        expectedLayerElements.set(idx, (expectedLayerElements.get(idx) || 0) + ownDeclared);
        if (projSpec) {
          if (!expectedLayerProjections.has(idx)) expectedLayerProjections.set(idx, []);
          expectedLayerProjections.get(idx).push({
            ...projSpec,
            path: substituteLayerIndex(projSpec.path, layerRange.start, idx),
            container: substituteLayerIndex(projSpec.container, layerRange.start, idx),
          });
        }
      }
    }

    if (cid) {
      if (isEmbeddingNode(node, cid)) {
        groups.embedding.expected = true;
        if (isBound) groups.embedding.bound.push(node);
      } else if (isLmHeadNode(cid)) {
        if (!normalized?.tieWordEmbeddings) {
          groups.output_head.expected = true;
          if (isBound) groups.output_head.bound.push(node);
        }
      } else if (VISION_ROOT_RE.test(cid)) {
        if (normalized?.hasVision && (hasWeights || isBound)) {
          groups.vision.expected = true;
          if (isBound) groups.vision.bound.push(node);
        }
      } else if (isDecoderLayerPath(cid)) {
        if (ATTN_SEGMENT_RE.test(cid) && (hasWeights || isBound)) {
          groups.decoder_attention.expected = true;
          if (isBound) groups.decoder_attention.bound.push(node);
        } else if (FFN_SEGMENT_RE.test(cid) && (hasWeights || isBound)) {
          groups.decoder_ffn.expected = true;
          if (isBound) groups.decoder_ffn.bound.push(node);
        }
      }
    }

    const nextRepeat = childHasExplicitRepeat ? inheritedRepeat : effectiveMultiplier;
    for (const child of children) {
      walk(child.id, nextRepeat, layerRange);
    }
  }

  const rootId = graph?.root_id || nodes.find((n) => n.parent_id == null)?.id || "root";
  if (nodeById.has(rootId)) walk(rootId, 1, null);

  return {
    groups,
    expectedModelElements,
    expectedLayerElements,
    expectedLayerProjections,
    requiresLayerAttention: groups.decoder_attention.expected,
    requiresLayerFfn: groups.decoder_ffn.expected,
  };
}

export function prepareAliases(truthPathAliases = []) {
  return [...(truthPathAliases || [])]
    .sort((a, b) => String(b.from || "").length - String(a.from || "").length)
    .map((alias) => ({
      from: canonicalModulePath(alias?.from),
      to: canonicalModulePath(alias?.to),
    }))
    .filter(({ from, to }) => Boolean(from && to));
}

export function applyAliases(path, aliases) {
  for (const { from, to } of aliases) {
    if (path === from) return to;
    if (path.startsWith(`${from}.`)) return `${to}${path.slice(from.length)}`;
  }
  return path;
}

/**
 * Determine whether the checkpoint uses bit-packed sub-byte storage (e.g. INT4 in I32/U8).
 * A tiny auxiliary I32 tensor (e.g. 1-element counter) never reclassifies a scalar
 * BF16/FP8 checkpoint as bit-packed.
 */
export function isBitPackedCheckpoint(truth, normalized) {
  const quant = quantizationConfigOf(normalized);
  if (quant && typeof quant === "object") {
    const spec = parseQuantizationSpec(quant);
    const method = spec.method;
    if (method === "gptq" || method === "awq") return true;
    if (spec.expertDtype?.includes("fp4")) return true;
    if (spec.valid && Number.isSafeInteger(spec.bits) && spec.bits > 0 && spec.bits < 8) return true;
    for (const group of collectCompressedTensorGroups(quant)) {
      const bits = group?.weights?.num_bits;
      if (Number.isSafeInteger(bits) && bits > 0 && bits < 8) return true;
    }
  }
  const counts = truth?.parameterCount;
  if (counts && typeof counts === "object") {
    let totalElems = 0;
    let packedElems = 0;
    for (const [dtype, count] of Object.entries(counts)) {
      if (!Number.isFinite(count) || count <= 0) continue;
      totalElems += count;
      if (BIT_PACKED_DTYPES.has(String(dtype).toUpperCase())) packedElems += count;
    }
    if (totalElems > 0 && packedElems / totalElems >= 0.10) return true;
  }
  return false;
}

function tensorElements(tensor) {
  if (!tensor || typeof tensor !== "object" || !Array.isArray(tensor.shape)) return 0;
  let elems = 1;
  for (const dim of tensor.shape) {
    if (!Number.isSafeInteger(dim) || dim < 0) return 0;
    elems *= dim;
  }
  return elems;
}

function stripWeightTensorSuffix(normalizedPath) {
  if (normalizedPath.endsWith(".weight")) return normalizedPath.slice(0, -".weight".length);
  if (normalizedPath.endsWith(".qweight")) return normalizedPath.slice(0, -".qweight".length);
  if (normalizedPath.endsWith(".weight_packed")) return normalizedPath.slice(0, -".weight_packed".length);
  if (normalizedPath.endsWith("_packed")) return normalizedPath.slice(0, -"_packed".length);
  return null;
}

function projectionEquivalents(proj) {
  const { container, leafName } = proj;
  const direct = [proj.path];
  const fused = [];
  if (leafName === "q_proj" || leafName === "k_proj" || leafName === "v_proj") {
    fused.push(
      `${container}.qkv_proj`,
      `${container}.query_key_value`,
      `${container}.wqkv`,
      `${container}.in_proj_qkv`,
      `${container}.in_proj_qkvz`,
    );
  } else if (leafName === "gate_proj" || leafName === "up_proj") {
    direct.push(`${container}.${leafName === "gate_proj" ? "w1" : "w3"}`);
    fused.push(`${container}.gate_up_proj`, `${container}.w13`);
  } else if (leafName === "down_proj") {
    direct.push(`${container}.w2`);
  } else if (leafName === "o_proj") {
    direct.push(`${container}.out_proj`, `${container}.dense`);
  } else if (leafName === "w1") {
    direct.push(`${container}.gate_proj`);
    fused.push(`${container}.gate_up_proj`, `${container}.w13`);
  } else if (leafName === "w3") {
    direct.push(`${container}.up_proj`);
    fused.push(`${container}.gate_up_proj`, `${container}.w13`);
  } else if (leafName === "w2") {
    direct.push(`${container}.down_proj`);
  }
  return { direct, fused };
}

function matchesDirect2dShape(observed, expectedOut, expectedIn) {
  const shape = observed?.shape;
  if (!Array.isArray(shape) || shape.length !== 2) return true;
  const [obs0, obs1] = shape;
  if (!Number.isSafeInteger(obs0) || !Number.isSafeInteger(obs1)) return false;
  const dtype = String(observed.dtype || "").toUpperCase();
  if (!dtype || SCALAR_WEIGHT_DTYPES.has(dtype)) {
    return obs0 === expectedOut && obs1 === expectedIn;
  }
  if (BIT_PACKED_DTYPES.has(dtype)) {
    if (obs0 === expectedOut && obs1 === expectedIn) return true;
    for (const pack of PACK_FACTORS) {
      if (obs0 === expectedOut && obs1 * pack === expectedIn) return true;
      if (obs1 === expectedOut && obs0 * pack === expectedIn) return true;
      if (obs0 === expectedIn && obs1 * pack === expectedOut) return true;
      if (obs1 === expectedIn && obs0 * pack === expectedOut) return true;
    }
    return false;
  }
  return true;
}

function hasPerExpertMatch(observedByModule, proj) {
  if (!(proj.count > 1)) return false;
  const expertPrefix = `${proj.container}.0.`;
  const candidates = projectionEquivalents({ ...proj, container: `${proj.container}.0`, path: `${expertPrefix}${proj.leafName}` });
  return [...candidates.direct, ...candidates.fused].some((p) => observedByModule.has(p));
}

/**
 * Inspect tensor-level checkpoint evidence for per-layer presence, required
 * linear projections (handling fused & packed equivalents), 2D shape agreement,
 * and per-layer element coverage.
 */
export function inspectPerLayerTensors(truth, normalized, truthPathAliases = [], {
  requiresLayerAttention = false,
  requiresLayerFfn = false,
  expectedLayerElements = new Map(),
  expectedLayerProjections = new Map(),
  bitPacked = false,
} = {}) {
  const expectedLayers = normalized?.layers;
  if (!Number.isSafeInteger(expectedLayers) || expectedLayers <= 0 || !Array.isArray(truth?.tensors) || truth.tensors.length === 0) {
    return {
      missingLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      incompleteLayerIndicesCount: 0,
      missingProjections: [],
      shapeConflicts: [],
    };
  }
  const preparedAliases = prepareAliases(truthPathAliases);
  const seenLayers = new Set();
  const seenAttentionLayers = new Set();
  const seenFfnLayers = new Set();
  const observedLayerElements = new Map();
  const observedByModule = new Map();
  let hasTensorShapes = false;

  for (const tensor of truth.tensors) {
    const rawName = typeof tensor === "string" ? tensor : tensor?.name;
    if (!rawName) continue;
    const normalizedPath = applyAliases(canonicalModulePath(rawName), preparedAliases);
    if (OPTIONAL_DRAFT_RE.test(normalizedPath)) continue;
    const match = LAYER_INDEX_RE.exec(normalizedPath);
    if (!match) continue;
    const idx = Number(match[1]);
    if (!Number.isSafeInteger(idx) || idx < 0 || idx >= expectedLayers) continue;
    seenLayers.add(idx);
    if (ATTN_SEGMENT_RE.test(normalizedPath)) seenAttentionLayers.add(idx);
    if (FFN_SEGMENT_RE.test(normalizedPath)) seenFfnLayers.add(idx);
    const elems = tensorElements(tensor);
    if (elems > 0) {
      hasTensorShapes = true;
      observedLayerElements.set(idx, (observedLayerElements.get(idx) || 0) + elems);
    }
    if (!AUX_TENSOR_SUFFIX_RE.test(normalizedPath)) {
      const modulePath = stripWeightTensorSuffix(normalizedPath);
      if (modulePath && !observedByModule.has(modulePath)) {
        observedByModule.set(modulePath, {
          name: normalizedPath,
          dtype: typeof tensor === "object" ? tensor.dtype : null,
          shape: typeof tensor === "object" && Array.isArray(tensor.shape) ? tensor.shape : null,
        });
      }
    }
  }

  let incompleteLayerIndicesCount = 0;
  const missingProjections = [];
  const shapeConflicts = [];

  for (let idx = 0; idx < expectedLayers; idx += 1) {
    if (!seenLayers.has(idx)) continue;
    const missingGroup = (requiresLayerAttention && !seenAttentionLayers.has(idx))
      || (requiresLayerFfn && !seenFfnLayers.has(idx));
    const expectedElems = expectedLayerElements.get(idx) || 0;
    const observedElems = observedLayerElements.get(idx) || 0;
    const minLayerRatio = bitPacked ? (1 / 16) : 0.80;
    const underSized = hasTensorShapes && expectedElems > 0 && observedElems < expectedElems * minLayerRatio;

    let layerMissingProjection = false;
    const layerProjs = expectedLayerProjections.get(idx) || [];
    for (const proj of layerProjs) {
      const { direct, fused } = projectionEquivalents(proj);
      const directHit = direct.map((p) => observedByModule.get(p)).find(Boolean);
      const fusedHit = !directHit ? fused.map((p) => observedByModule.get(p)).find(Boolean) : null;
      const expertHit = !directHit && !fusedHit && hasPerExpertMatch(observedByModule, proj);
      if (!directHit && !fusedHit && !expertHit) {
        layerMissingProjection = true;
        if (missingProjections.length < 24) missingProjections.push(proj.path);
        continue;
      }
      if (directHit && proj.count === 1 && proj.matrices === 1 && Array.isArray(directHit.shape)) {
        if (!matchesDirect2dShape(directHit, proj.out, proj.in)) {
          shapeConflicts.push({
            nodeId: proj.path,
            group: proj.roleGroup,
            expectedShape: [proj.out, proj.in],
            observedShape: directHit.shape,
            reason: "shape-mismatch",
          });
        }
      }
    }

    if (missingGroup || underSized || layerMissingProjection) {
      incompleteLayerIndicesCount += 1;
    }
  }

  return {
    missingLayerIndicesCount: expectedLayers - seenLayers.size,
    missingLayerAttentionCount: requiresLayerAttention ? (expectedLayers - seenAttentionLayers.size) : 0,
    missingLayerFfnCount: requiresLayerFfn ? (expectedLayers - seenFfnLayers.size) : 0,
    incompleteLayerIndicesCount,
    missingProjections,
    shapeConflicts,
  };
}

/**
 * Inspect skeleton-level checkpoint evidence across all physical layers,
 * verifying explicit layer children, folded repeat ranges, and per-layer
 * attention/FFN coverage so truncated skeletons cannot appear complete.
 */
export function inspectPerLayerSkeleton(skeleton, normalized, truthPathAliases = [], {
  requiresLayerAttention = false,
  requiresLayerFfn = false,
} = {}) {
  const expectedLayers = normalized?.layers;
  if (!Number.isSafeInteger(expectedLayers) || expectedLayers <= 0 || !skeleton || typeof skeleton !== "object") {
    return {
      missingLayerIndicesCount: 0,
      missingLayerAttentionCount: 0,
      missingLayerFfnCount: 0,
      incompleteLayerIndicesCount: 0,
    };
  }
  const preparedAliases = prepareAliases(truthPathAliases);
  const seenLayers = new Set();
  const seenAttentionLayers = new Set();
  const seenFfnLayers = new Set();

  function markLayerRange(start, count, hasAttn, hasFfn) {
    const end = Math.min(expectedLayers - 1, start + count - 1);
    for (let idx = Math.max(0, start); idx <= end; idx += 1) {
      seenLayers.add(idx);
      if (hasAttn) seenAttentionLayers.add(idx);
      if (hasFfn) seenFfnLayers.add(idx);
    }
  }

  function subtreeHasRoles(node) {
    let hasAttn = false;
    let hasFfn = false;
    const stack = [node];
    while (stack.length > 0 && !(hasAttn && hasFfn)) {
      const cur = stack.pop();
      if (!cur || typeof cur !== "object") continue;
      const cid = applyAliases(canonicalModulePath(cur.id || cur.name || ""), preparedAliases);
      if (ATTN_SEGMENT_RE.test(cid)) hasAttn = true;
      if (FFN_SEGMENT_RE.test(cid)) hasFfn = true;
      if (Array.isArray(cur.children)) {
        for (const child of cur.children) stack.push(child);
      }
    }
    return { hasAttn, hasFfn };
  }

  function walk(node, inheritedLayer = null) {
    if (!node || typeof node !== "object") return;
    const rawId = node.id || "";
    const cid = rawId ? applyAliases(canonicalModulePath(rawId), preparedAliases) : "";
    if (cid && (OPTIONAL_DRAFT_RE.test(cid) || VISION_ROOT_RE.test(cid))) return;

    const children = Array.isArray(node.children) ? node.children : [];
    const repeat = Number.isSafeInteger(node.repeat) && node.repeat > 1 ? node.repeat : 1;

    // Folded `layers` container (e.g. id ending in `.layers` with repeat === N and 1 representative child).
    if (/(?:^|\.)layers$/.test(cid) && repeat > 1 && children.length <= 1) {
      const roles = subtreeHasRoles(node);
      markLayerRange(0, repeat, roles.hasAttn, roles.hasFfn);
      return;
    }

    let currentLayer = inheritedLayer;
    const match = LAYER_INDEX_RE.exec(cid);
    if (match) {
      const idx = Number(match[1]);
      if (Number.isSafeInteger(idx) && idx >= 0 && idx < expectedLayers) {
        currentLayer = idx;
        if (repeat > 1 && /(?:^|\.)layers\.\d+$/.test(cid)) {
          const roles = subtreeHasRoles(node);
          markLayerRange(idx, repeat, roles.hasAttn, roles.hasFfn);
          return;
        }
        seenLayers.add(idx);
      }
    }
    if (currentLayer != null) {
      if (ATTN_SEGMENT_RE.test(cid)) seenAttentionLayers.add(currentLayer);
      if (FFN_SEGMENT_RE.test(cid)) seenFfnLayers.add(currentLayer);
    }
    for (const child of children) {
      walk(child, currentLayer);
    }
  }

  walk(skeleton, null);

  let incompleteLayerIndicesCount = 0;
  for (let idx = 0; idx < expectedLayers; idx += 1) {
    if (!seenLayers.has(idx)) continue;
    const missingGroup = (requiresLayerAttention && !seenAttentionLayers.has(idx))
      || (requiresLayerFfn && !seenFfnLayers.has(idx));
    if (missingGroup) incompleteLayerIndicesCount += 1;
  }

  return {
    missingLayerIndicesCount: expectedLayers - seenLayers.size,
    missingLayerAttentionCount: requiresLayerAttention ? (expectedLayers - seenAttentionLayers.size) : 0,
    missingLayerFfnCount: requiresLayerFfn ? (expectedLayers - seenFfnLayers.size) : 0,
    incompleteLayerIndicesCount,
  };
}

/**
 * Reconcile summary-level dtype breakdown against reported storageBytes and parameterTotal.
 * Catches contradictory summaries (e.g. 125B BF16 parameters claiming 10 GB storageBytes).
 */
export function checkSummaryStorageConsistency(truth, physicalStorageBytes) {
  const counts = truth?.parameterCount;
  if (!counts || typeof counts !== "object") return null;
  let totalCount = 0;
  let expectedBytes = 0;
  let allDtypesKnown = true;
  for (const [dtype, count] of Object.entries(counts)) {
    if (!Number.isFinite(count) || count < 0) {
      return { reason: "invalid-parameter-count", dtype, count };
    }
    if (count === 0) continue;
    totalCount += count;
    const unit = SUMMARY_BYTES_PER_DTYPE[String(dtype).toUpperCase()];
    if (unit == null) allDtypesKnown = false;
    else expectedBytes += count * unit;
  }
  if (totalCount > 0 && Number.isFinite(truth.parameterTotal) && truth.parameterTotal > 0) {
    const ratio = truth.parameterTotal / totalCount;
    if (ratio < 0.95 || ratio > 1.05) {
      return {
        reason: "parameter-total-dtype-mismatch",
        reportedTotal: truth.parameterTotal,
        dtypeSumTotal: totalCount,
      };
    }
  }
  if (allDtypesKnown && expectedBytes > 0 && physicalStorageBytes != null) {
    const ratio = physicalStorageBytes / expectedBytes;
    if (ratio < 0.95 || ratio > 1.05) {
      return {
        reason: "storage-bytes-dtype-mismatch",
        reportedStorageBytes: physicalStorageBytes,
        expectedStorageBytes: expectedBytes,
      };
    }
  }
  return null;
}
