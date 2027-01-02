// Runtime memory accounting (activations, KV pools, recurrent/SSM state, buffers,
// and total VRAM breakdown). Static weight ledgers live in ./weightLedger.js.
import { walkStructure } from "./traverse.js";
import { graphNodeAt } from "../structure/graph/selectors.js";
import { getFrameworkRuntimeProfile } from "../frameworkProfiles.js";
import { addNullable } from "./nullable.js";
import {
  bufferBytesFromGraph,
  bytesPerDtype,
  cachePathSets,
  declaredElementsForHeader,
  draftWeightBytes,
  graphShapedWeightBytes,
  graphWeightCapacity,
  graphWeightLedger,
  nodeWeightBytes,
  nodeWeightCapacityBytes,
} from "./weightLedger.js";

export {
  bufferBytesFromGraph,
  bytesPerDtype,
  declaredElementsForHeader,
  draftWeightBytes,
  graphShapedWeightBytes,
  graphWeightCapacity,
  graphWeightLedger,
  nodeWeightBytes,
  nodeWeightCapacityBytes,
};

/** Resolve dynamic IR tensor shapes into concrete element counts for a workload. */
export function tensorElements(shape, { batch = 1, sequence = 1, phase = "prefill", attentionHeads = 1, vision = false, visionTokens = 1 } = {}) {
  if (!Array.isArray(shape) || shape.length === 0 || shape.some((value) => value == null)) return 0;
  if (shape.length === 5 && shape.every((value) => value === -1)) return 0;
  if (shape.length === 4 && shape[0] === -1 && shape[2] === -1 && shape[3] === -1) {
    return batch * (shape[1] > 0 ? shape[1] : attentionHeads) * (phase === "decode" ? 1 : sequence) * sequence;
  }
  let dynamicIndex = 0;
  return shape.reduce((total, value) => {
    if (value !== -1) return total * value;
    const replacement = dynamicIndex++ === 0
      ? batch
      : vision
        ? visionTokens
        : phase === "decode" ? 1 : sequence;
    return total * replacement;
  }, 1);
}

export function activationTensorBytes(shape, options = {}, bytesPerElement = 2) {
  return tensorElements(shape, options) * bytesPerElement;
}

function cacheBytesForNode(a = {}, fallback = 2, {
  fallbackToCapacity = false,
  indexGrowthDivisor = 1,
} = {}) {
  if (a.cache_kv_dtype != null) {
    const kv = fallbackToCapacity
      ? (a.cache_kv_growth_elements > 0 ? a.cache_kv_growth_elements : (a.cache_kv_elements || 0))
      : (a.cache_kv_growth_elements ?? a.cache_kv_elements ?? 0);
    const index = fallbackToCapacity
      ? (a.cache_index_growth_elements > 0 ? a.cache_index_growth_elements : (a.cache_index_elements || 0))
      : (a.cache_index_growth_elements ?? a.cache_index_elements ?? 0);
    return kv * bytesPerDtype(a.cache_kv_dtype, fallback)
      + (index / Math.max(1, indexGrowthDivisor))
        * bytesPerDtype(a.cache_index_dtype || a.cache_kv_dtype, fallback);
  }
  const kv = a.cache_kv_growth_elements ?? a.cache_kv_elements ?? 0;
  const index = a.cache_index_growth_elements ?? a.cache_index_elements ?? 0;
  return kv * fallback
    + (index / Math.max(1, indexGrowthDivisor))
      * bytesPerDtype(a.cache_index_dtype, fallback);
}

export function stateBytesForNode(attributes = {}, kvBytes = 2, { frameworkProfile = "neutral", config = {} } = {}) {
  if (attributes.state_recurrent_elements != null || attributes.state_conv_elements != null) {
    const dtype = getFrameworkRuntimeProfile(frameworkProfile).resolveStateDtype(attributes, config);
    const recB = bytesPerDtype(dtype, 4);
    return (attributes.state_conv_elements || 0) * 2
      + (attributes.state_recurrent_elements || 0) * recB;
  }
  return (attributes.state_elements || 0) * kvBytes;
}

function nonNegativeFinite(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

function scaleNonNegative(value, factor) {
  const base = nonNegativeFinite(value);
  const mult = nonNegativeFinite(factor);
  if (base == null || mult == null) return null;
  return nonNegativeFinite(base * mult);
}

/** Map graph leaves to logical cache pools before multiplying by the workload. */
export function cacheAccountingFromGraph(graph, {
  kvBytes = 2,
  batch = 1,
  tokens = 1,
  frameworkProfile = "neutral",
  config = {},
  speculative = {},
} = {}) {
  const profile = getFrameworkRuntimeProfile(frameworkProfile);
  const { draft: draftPaths, dspark: dsparkPaths } = cachePathSets(graph);
  const pools = new Map();
  const buffers = [];
  const rules = new Set();
  const unknownFields = new Set(["runtimeWorkspace", "allocatorPadding", "backendCacheLayout"]);
  function layerScope(path, draft) {
    if (draft) return { placement: "last" };
    let cur = graphNodeAt(graph, path);
    let scope = { placement: "first" };
    while (cur) {
      const id = cur.canonical_id || cur.module_id || cur.id;
      const match = String(id).match(/(?:^|\.)(?:layers|language_model|decoder)\.(\d+)(?:\.|$)/);
      const range = String(cur.attributes?.range || "").match(/^(\d+)\.\.(\d+)$/);
      if (range) return { start: Number(range[1]), end: Number(range[2]) };
      if (match) {
        const start = Number(match[1]);
        scope = { start, end: start + Math.max(1, cur.repeat || 1) - 1 };
      }
      cur = graphNodeAt(graph, cur.parent_id);
    }
    return scope;
  }

  if (graph?.nodes?.length) {
    walkStructure(graph, ({ node, resident, diagnostic, path }) => {
      if (diagnostic) return;
      const attrs = node?.attributes || {};
      const id = node?.id;
      if (attrs.modality === "vision") return;
      const isDraft = draftPaths.has(id);
      const isDspark = dsparkPaths.has(id);
      const descriptor = profile.resolveCacheAllocation(node, { draft: isDraft, dspark: isDspark, config });
      const rawGrowth = descriptor.boundedDraft ? 0
        : cacheBytesForNode(attrs, kvBytes, {
          fallbackToCapacity: isDraft,
          indexGrowthDivisor: descriptor.indexGrowthDivisor,
        }) * resident;
      const rawState = stateBytesForNode(attrs, kvBytes, { frameworkProfile, config }) * resident;
      const speculativeState = profile.resolveSpeculativeState(attrs, { config, speculative, draft: isDraft });
      const rawSpeculativeStateBytes = speculativeState
        ? (speculativeState.intermediateSsmBytes + speculativeState.intermediateConvBytes) * resident
        : 0;
      const rawWindow = descriptor.windowElements > 0 && descriptor.windowSize > 0
        ? descriptor.windowElements * descriptor.windowSize * bytesPerDtype(descriptor.windowDtype) * resident
        : (attrs.cache_window_elements || 0) * (attrs.cache_window_size || 0)
          * bytesPerDtype(attrs.cache_window_dtype, kvBytes) * resident;
      const growth = nonNegativeFinite(rawGrowth);
      const state = nonNegativeFinite(rawState);
      const speculativeStateBytes = nonNegativeFinite(rawSpeculativeStateBytes);
      const window = nonNegativeFinite(rawWindow);
      if (growth == null) unknownFields.add("invalidNegativeKvBytes");
      if (state == null) unknownFields.add("invalidNegativeStateBytes");
      if (speculativeStateBytes == null) unknownFields.add("invalidNegativeSpeculativeStateBytes");
      if (window == null) unknownFields.add("invalidNegativeWindowBytes");
      if (isDspark) unknownFields.add("dsparkBackendPackingAndPageHeadroom");
      if (attrs.loop_swa_window > 0) unknownFields.add("loopCycleBackendPageHeadroom");
      if (String(attrs.attention_kind || "").startsWith("dsv4_")) {
        unknownFields.add("compressedStateAndBackendWindowAllocation");
      }
      if (speculative?.enabled && frameworkProfile === "sglang" && (state == null || state > 0) && !speculativeState) {
        unknownFields.add("speculativeStateScratch");
      }
      if (speculativeState) rules.add(speculativeState.rule);
      if (descriptor.indexGrowthDivisor > 1) {
        rules.add(`vllm-dsa-kpool-index-growth=base/${descriptor.indexKpool}`);
      }
      const hasPool = growth !== 0 || state !== 0 || window !== 0 || attrs.cache_pool_id != null;
      const rawBufferBytes = attrs.buffer_elements ? attrs.buffer_elements * 4 * resident : 0;
      if (!hasPool && !attrs.buffer_elements) return;
      const scope = layerScope(path, isDraft);
      if (attrs.buffer_elements) {
        const bufferVal = nonNegativeFinite(rawBufferBytes);
        if (bufferVal == null) unknownFields.add("invalidNegativeBufferBytes");
        buffers.push({ bytes: bufferVal, scope, owner: descriptor.owner });
      }
      if (!hasPool) return;
      rules.add(descriptor.rule);
      const pool = {
        ...descriptor,
        kvBytesPerToken: growth,
        stateBytesPerSequence: state,
        speculativeStateBytes,
        boundedKvBytesPerSequence: window,
        scope,
      };
      const previous = pools.get(descriptor.id);
      if (previous) {
        const shared = previous.shared || pool.shared || previous.owner !== pool.owner;
        for (const key of ["kvBytesPerToken", "stateBytesPerSequence", "speculativeStateBytes", "boundedKvBytesPerSequence"]) {
          if (previous[key] !== pool[key]) unknownFields.add(`pool:${descriptor.id}:inconsistent-${key}`);
          previous[key] = previous[key] == null || pool[key] == null
            ? null
            : Math.max(previous[key], pool[key]);
        }
        previous.shared = shared;
        previous.owner = shared ? "shared" : previous.owner;
        if (!isDraft) previous.scope = scope;
      } else {
        pools.set(descriptor.id, pool);
      }
    });
  }

  const bucket = () => ({
    kvBytes: 0,
    kvBytesPerToken: 0,
    boundedKvBytes: 0,
    stateBytes: 0,
    stateBytesPerSequence: 0,
    speculativeStateBytes: 0,
  });
  const buckets = { main: bucket(), draft: bucket(), shared: bucket() };
  const validBatch = nonNegativeFinite(batch);
  const validTokens = nonNegativeFinite(tokens);
  const batchTokens = scaleNonNegative(validBatch, validTokens);
  for (const pool of pools.values()) {
    pool.boundedKvBytes = scaleNonNegative(pool.boundedKvBytesPerSequence, validBatch);
    pool.kvBytes = addNullable(scaleNonNegative(pool.kvBytesPerToken, batchTokens), pool.boundedKvBytes);
    pool.stateBytes = scaleNonNegative(pool.stateBytesPerSequence, validBatch);
    const target = buckets[pool.owner] || buckets.main;
    for (const key of Object.keys(target)) target[key] = addNullable(target[key], pool[key]);
  }
  const { main, draft, shared } = buckets;
  const sum3 = (a, b, c) => addNullable(addNullable(a, b), c);
  return {
    framework: profile.id,
    ...buckets,
    mainKvBytes: main.kvBytes, draftKvBytes: draft.kvBytes, sharedKvBytes: shared.kvBytes,
    totalKvBytes: sum3(main.kvBytes, draft.kvBytes, shared.kvBytes),
    mainKvBytesPerToken: main.kvBytesPerToken,
    draftKvBytesPerToken: draft.kvBytesPerToken,
    sharedKvBytesPerToken: shared.kvBytesPerToken,
    totalKvBytesPerToken: sum3(main.kvBytesPerToken, draft.kvBytesPerToken, shared.kvBytesPerToken),
    boundedKvBytes: sum3(main.boundedKvBytes, draft.boundedKvBytes, shared.boundedKvBytes),
    mainStateBytes: main.stateBytes, draftStateBytes: draft.stateBytes, sharedStateBytes: shared.stateBytes,
    totalStateBytes: sum3(main.stateBytes, draft.stateBytes, shared.stateBytes),
    totalStateBytesPerSequence: sum3(main.stateBytesPerSequence, draft.stateBytesPerSequence, shared.stateBytesPerSequence),
    totalSpeculativeStateBytes: sum3(main.speculativeStateBytes, draft.speculativeStateBytes, shared.speculativeStateBytes),
    pools: [...pools.values()],
    buffers,
    evidence: {
      formulaSources: ["Graph IR cache attributes", `${profile.id} runtime profile; docs/details/framework_accounting.md`],
      profileRules: [
        ...rules,
        "totalKv=unique cache pools",
        "totalVram=weights+buffers+kv+state+speculativeState",
      ],
      unknownFields: [...unknownFields],
    },
  };
}

export function residentMemoryFromGraph(graph, options = {}) {
  const accounting = cacheAccountingFromGraph(graph, options);
  return {
    kvBytesPerToken: accounting.totalKvBytesPerToken,
    kvBytes: accounting.totalKvBytes,
    stateBytesPerSequence: accounting.totalStateBytesPerSequence,
    stateBytes: accounting.totalStateBytes,
  };
}

export function linearStateBytesPerSequence(graph, bytesPerElement = 2) {
  return residentMemoryFromGraph(graph, { kvBytes: bytesPerElement }).stateBytesPerSequence;
}

export function kvBytesPerToken(graph, kvBytes = 2) {
  return residentMemoryFromGraph(graph, { kvBytes }).kvBytesPerToken;
}

export function draftKvBytesPerToken(graph, config = {}, kvBytes = 2, { draftTokens = 0, frameworkProfile = "neutral" } = {}) {
  const accounting = cacheAccountingFromGraph(graph, {
    kvBytes, config, frameworkProfile,
    batch: 1,
    tokens: 1,
  });
  return accounting.draftKvBytesPerToken * (1 + Math.max(0, draftTokens));
}

/** Single resident-memory ledger; measurements never enter this function. */
export function buildCostAccounting({
  weightBytes = 0,
  bufferBytes,
  graph,
  batch = 1,
  tokens = 1,
  kvBytes = 2,
  frameworkProfile = "neutral",
  config = {},
  speculative = {},
} = {}) {
  const allocation = cacheAccountingFromGraph(graph, {
    kvBytes, batch, tokens, frameworkProfile, config, speculative,
  });
  const rawBuffers = bufferBytes ?? bufferBytesFromGraph(graph);
  const buffers = nonNegativeFinite(rawBuffers);
  const validWeightBytes = weightBytes == null ? null : nonNegativeFinite(weightBytes);
  const weightUnknown = validWeightBytes == null;
  const draftWeight = weightUnknown ? null : (validWeightBytes === 0 ? 0 : draftWeightBytes(graph, validWeightBytes, config));
  const hasUnknownBuffer = allocation.buffers.some((entry) => entry.bytes == null);
  const graphBuffers = hasUnknownBuffer ? null : allocation.buffers.reduce((sum, entry) => sum + entry.bytes, 0);
  const bufferScale = buffers != null && graphBuffers != null && graphBuffers > 0 ? buffers / graphBuffers : 0;
  const draftBuffers = buffers == null || hasUnknownBuffer
    ? null
    : allocation.buffers.filter((entry) => entry.owner === "draft")
      .reduce((sum, entry) => sum + entry.bytes * bufferScale, 0);
  const main = {
    ...allocation.main,
    weightBytes: weightUnknown ? null : validWeightBytes - draftWeight,
    bufferBytes: buffers == null || draftBuffers == null ? null : buffers - draftBuffers,
  };
  const draft = { ...allocation.draft, weightBytes: draftWeight, bufferBytes: draftBuffers };
  const shared = { ...allocation.shared, weightBytes: 0, bufferBytes: 0 };
  const sumVram = (parts) => parts.reduce((acc, part) => addNullable(acc, nonNegativeFinite(part)), 0);
  for (const bucket of [main, draft, shared]) {
    bucket.vramBytes = sumVram([
      bucket.weightBytes,
      bucket.bufferBytes,
      bucket.kvBytes,
      bucket.stateBytes,
      bucket.speculativeStateBytes,
    ]);
  }
  const ledger = graphWeightLedger(graph);
  const unknownFields = [...allocation.evidence.unknownFields];
  if (weightUnknown) unknownFields.push("whatIfLogicalParameterTotal");
  return {
    ...allocation,
    evidence: {
      ...allocation.evidence,
      unknownFields,
    },
    main, draft, shared,
    unattributedWeightBytes: ledger.unattributedBytes,
    buffers: buffers == null
      ? [{ bytes: null, scope: { placement: "first" }, owner: "main" }]
      : graphBuffers != null && graphBuffers > 0
        ? allocation.buffers.map((entry) => ({ ...entry, bytes: entry.bytes == null ? null : entry.bytes * bufferScale }))
        : [{ bytes: buffers, scope: { placement: "first" }, owner: "main" }],
    total: {
      weightBytes: validWeightBytes, bufferBytes: buffers,
      unattributedWeightBytes: ledger.unattributedBytes,
      kvBytes: allocation.totalKvBytes,
      kvBytesPerToken: allocation.totalKvBytesPerToken,
      boundedKvBytes: allocation.boundedKvBytes,
      stateBytes: allocation.totalStateBytes,
      stateBytesPerSequence: allocation.totalStateBytesPerSequence,
      speculativeStateBytes: allocation.totalSpeculativeStateBytes,
      vramBytes: sumVram([
        validWeightBytes,
        buffers,
        allocation.totalKvBytes,
        allocation.totalStateBytes,
        allocation.totalSpeculativeStateBytes,
      ]),
    },
  };
}

/** Legacy flat fields are projections of the ledger, never a second formula. */
export function memoryBreakdown(options = {}) {
  const accounting = buildCostAccounting(options);
  const { total, main, draft, shared } = accounting;
  return {
    ...total,
    mainKvBytes: main.kvBytes, draftKvBytes: draft.kvBytes, sharedKvBytes: shared.kvBytes,
    mainStateBytes: main.stateBytes, draftStateBytes: draft.stateBytes, sharedStateBytes: shared.stateBytes,
    mainSpeculativeStateBytes: main.speculativeStateBytes,
    draftSpeculativeStateBytes: draft.speculativeStateBytes,
    sharedSpeculativeStateBytes: shared.speculativeStateBytes,
    accounting,
    totalBytes: total.vramBytes,
  };
}
