// Runtime memory accounting (activations, KV pools, recurrent/SSM state, buffers,
// and total VRAM breakdown). Static weight ledgers live in ./weightLedger.js.
import { walkStructure } from "./traverse.js";
import { graphNodeAt } from "../structure/graph/selectors.js";
import { getFrameworkRuntimeProfile } from "../frameworkProfiles.js";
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
      const growth = descriptor.boundedDraft ? 0
        : cacheBytesForNode(attrs, kvBytes, {
          fallbackToCapacity: isDraft,
          indexGrowthDivisor: descriptor.indexGrowthDivisor,
        }) * resident;
      const state = stateBytesForNode(attrs, kvBytes, { frameworkProfile, config }) * resident;
      const speculativeState = profile.resolveSpeculativeState(attrs, { config, speculative, draft: isDraft });
      const speculativeStateBytes = speculativeState
        ? (speculativeState.intermediateSsmBytes + speculativeState.intermediateConvBytes) * resident
        : 0;
      const window = descriptor.windowElements > 0 && descriptor.windowSize > 0
        ? descriptor.windowElements * descriptor.windowSize * bytesPerDtype(descriptor.windowDtype) * resident
        : (attrs.cache_window_elements || 0) * (attrs.cache_window_size || 0)
          * bytesPerDtype(attrs.cache_window_dtype, kvBytes) * resident;
      if (isDspark) unknownFields.add("dsparkBackendPackingAndPageHeadroom");
      if (attrs.loop_swa_window > 0) unknownFields.add("loopCycleBackendPageHeadroom");
      if (String(attrs.attention_kind || "").startsWith("dsv4_")) {
        unknownFields.add("compressedStateAndBackendWindowAllocation");
      }
      if (speculative?.enabled && frameworkProfile === "sglang" && state > 0 && !speculativeState) {
        unknownFields.add("speculativeStateScratch");
      }
      if (speculativeState) rules.add(speculativeState.rule);
      if (descriptor.indexGrowthDivisor > 1) {
        rules.add(`vllm-dsa-kpool-index-growth=base/${descriptor.indexKpool}`);
      }
      const hasPool = growth || state || window || attrs.cache_pool_id != null;
      if (!hasPool && !attrs.buffer_elements) return;
      const scope = layerScope(path, isDraft);
      if (attrs.buffer_elements) buffers.push({ bytes: attrs.buffer_elements * 4 * resident, scope, owner: descriptor.owner });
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
          previous[key] = Math.max(previous[key], pool[key]);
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
  for (const pool of pools.values()) {
    pool.boundedKvBytes = pool.boundedKvBytesPerSequence * batch;
    pool.kvBytes = pool.kvBytesPerToken * batch * tokens + pool.boundedKvBytes;
    pool.stateBytes = pool.stateBytesPerSequence * batch;
    const target = buckets[pool.owner] || buckets.main;
    for (const key of Object.keys(target)) target[key] += pool[key] || 0;
  }
  const { main, draft, shared } = buckets;
  return {
    framework: profile.id,
    ...buckets,
    mainKvBytes: main.kvBytes, draftKvBytes: draft.kvBytes, sharedKvBytes: shared.kvBytes,
    totalKvBytes: main.kvBytes + draft.kvBytes + shared.kvBytes,
    mainKvBytesPerToken: main.kvBytesPerToken,
    draftKvBytesPerToken: draft.kvBytesPerToken,
    sharedKvBytesPerToken: shared.kvBytesPerToken,
    totalKvBytesPerToken: main.kvBytesPerToken + draft.kvBytesPerToken + shared.kvBytesPerToken,
    boundedKvBytes: main.boundedKvBytes + draft.boundedKvBytes + shared.boundedKvBytes,
    mainStateBytes: main.stateBytes, draftStateBytes: draft.stateBytes, sharedStateBytes: shared.stateBytes,
    totalStateBytes: main.stateBytes + draft.stateBytes + shared.stateBytes,
    totalStateBytesPerSequence: main.stateBytesPerSequence + draft.stateBytesPerSequence + shared.stateBytesPerSequence,
    totalSpeculativeStateBytes: main.speculativeStateBytes + draft.speculativeStateBytes + shared.speculativeStateBytes,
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
  const buffers = bufferBytes ?? bufferBytesFromGraph(graph);
  const weightUnknown = weightBytes == null;
  const draftWeight = weightUnknown ? null : (weightBytes === 0 ? 0 : draftWeightBytes(graph, weightBytes, config));
  const graphBuffers = allocation.buffers.reduce((sum, entry) => sum + entry.bytes, 0);
  const bufferScale = graphBuffers > 0 ? buffers / graphBuffers : 0;
  const draftBuffers = allocation.buffers.filter((entry) => entry.owner === "draft")
    .reduce((sum, entry) => sum + entry.bytes * bufferScale, 0);
  const main = { ...allocation.main, weightBytes: weightUnknown ? null : weightBytes - draftWeight, bufferBytes: buffers - draftBuffers };
  const draft = { ...allocation.draft, weightBytes: draftWeight, bufferBytes: draftBuffers };
  const shared = { ...allocation.shared, weightBytes: 0, bufferBytes: 0 };
  for (const bucket of [main, draft, shared]) {
    bucket.vramBytes = bucket.weightBytes == null
      ? null
      : bucket.weightBytes + bucket.bufferBytes + bucket.kvBytes
        + bucket.stateBytes + bucket.speculativeStateBytes;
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
    buffers: graphBuffers > 0 ? allocation.buffers.map((entry) => ({ ...entry, bytes: entry.bytes * bufferScale }))
      : [{ bytes: buffers, scope: { placement: "first" }, owner: "main" }],
    total: {
      weightBytes, bufferBytes: buffers,
      unattributedWeightBytes: ledger.unattributedBytes,
      kvBytes: allocation.totalKvBytes,
      kvBytesPerToken: allocation.totalKvBytesPerToken,
      boundedKvBytes: allocation.boundedKvBytes,
      stateBytes: allocation.totalStateBytes,
      stateBytesPerSequence: allocation.totalStateBytesPerSequence,
      speculativeStateBytes: allocation.totalSpeculativeStateBytes,
      vramBytes: weightUnknown
        ? null
        : weightBytes + buffers + allocation.totalKvBytes
          + allocation.totalStateBytes + allocation.totalSpeculativeStateBytes,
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
