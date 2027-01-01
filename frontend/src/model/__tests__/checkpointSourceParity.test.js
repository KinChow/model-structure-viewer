import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { fetchCheckpointTruth } from "../checkpointTruth.js";
import { readLocalSafetensorsHeaders, readSafetensorsHeaders } from "../safetensorsReader.js";
import { createModelArtifacts } from "../modelArtifacts.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { aggregateModelMemory } from "../../cost/aggregate.js";
import { normalizeConfig } from "../../structure/config/normalize.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const qwenConfig = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));

const SINGLE = "model.safetensors";
const INDEX = `${SINGLE}.index.json`;
const SHARD1 = "model-00001-of-00002.safetensors";
const SHARD2 = "model-00002-of-00002.safetensors";

function info(n, offset = 0) {
  return { dtype: "F16", shape: [n], data_offsets: [offset, offset + n * 2] };
}

function pack(header) {
  const raw = JSON.stringify(header);
  const json = Buffer.from(raw.padEnd(Math.ceil(raw.length / 8) * 8));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(json.length));
  const maxEnd = Math.max(0, ...Object.values(header).map((x) => x.data_offsets?.[1] ?? 0));
  return Buffer.concat([len, json, Buffer.alloc(maxEnd)]);
}

function mockFetch(files, exposeRange) {
  return async (url, opts = {}) => {
    const key = new URL(url).pathname.split("/").pop();
    const data = files[key];
    if (!data) return new Response(null, { status: 404, headers: { "X-Error-Code": "EntryNotFound" } });
    const range = new Headers(opts.headers).get("range");
    if (range) {
      let [start, end] = range.slice(6).split("-");
      start = Number(start);
      end = end === "" ? data.length - 1 : Math.min(Number(end), data.length - 1);
      return new Response(data.slice(start, end + 1), {
        status: 206,
        headers: exposeRange
          ? { "Content-Range": `bytes ${start}-${end}/${data.length}`, ETag: `"test-${key}"` }
          : {},
      });
    }
    return new Response(opts.method === "HEAD" ? null : data, { status: 200 });
  };
}

async function runAllSources(fixture) {
  const files = { ...fixture, "config.json": Buffer.from(JSON.stringify(qwenConfig)) };
  const hub = await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: mockFetch(files, true) });
  const manualNoRange = await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: mockFetch(files, false) });
  const rangeWithLen = await readSafetensorsHeaders({ modelId: "demo/model", fetchImpl: mockFetch(files, true) });
  const local = await readLocalSafetensorsHeaders(
    Object.entries(files).map(([name, data]) => new File([data], name)),
  );
  return { hub, manualNoRange, rangeWithLen, local };
}

test("Hub, Range (with Content-Range), and Local enforce identical validation on size mismatch, truncation, missing offsets, and unknown dtype", async () => {
  const weightMap = { "a.weight": SHARD1, "b.weight": SHARD2 };
  const validBase = {
    [INDEX]: Buffer.from(JSON.stringify({ metadata: { total_size: 10 }, weight_map: weightMap })),
    [SHARD1]: pack({ "a.weight": info(2) }),
    [SHARD2]: pack({ "b.weight": info(3) }),
  };

  // 1) Valid 2-shard checkpoint: all sources agree (10 B, tailVerified matches exposure)
  const validRes = await runAllSources(validBase);
  assert.equal(validRes.hub.method, "hub");
  assert.equal(validRes.manualNoRange.method, "manual");
  for (const [label, res] of Object.entries(validRes)) {
    assert.equal(res.status, "available", `${label} valid status`);
    assert.equal(res.storageBytes, 10, `${label} storageBytes`);
    assert.equal(res.diagnostic.dtypeVerified, true, `${label} dtypeVerified`);
  }
  assert.equal(validRes.hub.diagnostic.tailVerified, true);
  assert.equal(validRes.rangeWithLen.diagnostic.tailVerified, true);
  assert.equal(validRes.local.diagnostic.tailVerified, true);
  assert.equal(validRes.manualNoRange.diagnostic.tailVerified, false);
  assert.equal(validRes.manualNoRange.diagnostic.verificationScope, "header-only");

  // 2) Index total_size mismatch (999 vs 10): Hub, Manual, Range, Local ALL reject!
  const sizeMismatch = await runAllSources({
    ...validBase,
    [INDEX]: Buffer.from(JSON.stringify({ metadata: { total_size: 999 }, weight_map: weightMap })),
  });
  for (const [label, res] of Object.entries(sizeMismatch)) {
    assert.equal(res.status, "unavailable", `${label} must reject size mismatch`);
    assert.equal(res.diagnostic.reason, "size-mismatch", `${label} size-mismatch reason`);
  }

  // 3) Truncated payload (header declares 4 B, data section is 0 B): Hub, Range-with-length, Local ALL reject!
  const truncatedSingle = await runAllSources({
    [SINGLE]: validBase[SHARD1].subarray(0, -4),
  });
  for (const label of ["hub", "rangeWithLen", "local"]) {
    assert.equal(truncatedSingle[label].status, "unavailable", `${label} must reject truncated payload`);
    assert.equal(truncatedSingle[label].diagnostic.reason, "corrupt-shard-header");
  }
  // Manual without Content-Range cannot inspect file tail without downloading body, so explicitly marks header-only.
  assert.equal(truncatedSingle.manualNoRange.diagnostic.tailVerified, false);

  const truncatedIndexed = await runAllSources({
    ...validBase,
    [SHARD1]: validBase[SHARD1].subarray(0, -4),
  });
  for (const label of ["hub", "rangeWithLen", "local"]) {
    assert.equal(truncatedIndexed[label].status, "unavailable", `${label} must reject truncated indexed shard`);
  }

  // 4) Raw safetensors file missing data_offsets: ALL sources reject!
  const missingOffset = await runAllSources({
    [SINGLE]: Buffer.from(pack({ "a.weight": info(2) }).toString().replace("data_offsets", "ignoreoffset")),
  });
  for (const [label, res] of Object.entries(missingOffset)) {
    assert.equal(res.status, "unavailable", `${label} must reject missing data_offsets`);
  }

  // 5) Unknown dtype (CUSTOM, 2 elements, physical interval 12 B):
  // Physical storageBytes = 12 (never BF16 4 B fallback!), dtypeVerified = false, logicalParameterTotal = null
  const unknownType = await runAllSources({
    [SINGLE]: pack({ "a.weight": { dtype: "CUSTOM", shape: [2], data_offsets: [0, 12] } }),
  });
  for (const [label, res] of Object.entries(unknownType)) {
    assert.equal(res.status, "available", `${label} unknownType physical interval available`);
    assert.equal(res.storageBytes, 12, `${label} physical interval must be 12 B`);
    assert.equal(res.diagnostic.dtypeVerified, false, `${label} dtypeVerified must be false`);
    assert.deepEqual(res.diagnostic.unknownDtypes, ["CUSTOM"]);
    const s = buildStructureFromArtifacts(createModelArtifacts({ config: qwenConfig, checkpointTruth: res }));
    assert.equal(s.summary.parameters_total, null, `${label} logical params unknown for CUSTOM dtype`);
    const mem = aggregateModelMemory({
      graph: s.graph,
      config: normalizeConfig(qwenConfig),
      parameterCount: s.summary.parameters_by_dtype,
      storageBytes: s.summary.parameters_storage_bytes,
      logicalParameterTotal: s.summary.parameters_total,
      checkpointTruthStatus: s.source.checkpoint_truth,
    });
    assert.equal(mem.memory.weightBytes, 12, `${label} weightBytes must use physical 12 B, never 4 B BF16`);
  }

  // 6) Compact sidecar without storageBytes and with unknown dtype must stay unknown (never BF16 4 B)
  const sidecarUnknown = aggregateModelMemory({
    graph: buildStructureFromArtifacts(createModelArtifacts({ config: qwenConfig })).graph,
    config: normalizeConfig(qwenConfig),
    parameterCount: { CUSTOM: 2 },
    storageBytes: null,
    logicalParameterTotal: null,
    checkpointTruthStatus: "available",
  });
  assert.equal(sidecarUnknown.weightSource, "unknown");
  assert.equal(sidecarUnknown.memory.weightBytes, null);

  // 7) Discontiguous intervals (leading gap & inter-tensor gap) rejected identically across ALL 4 sources
  const leadGap = await runAllSources({ [SINGLE]: pack({ "a.weight": info(2, 2) }) });
  for (const [label, res] of Object.entries(leadGap)) {
    assert.equal(res.status, "unavailable", `${label} must reject leading gap`);
    assert.equal(res.diagnostic.detail, "leading-gap", `${label} leading gap detail`);
  }
  const midGap = await runAllSources({ [SINGLE]: pack({ "a.weight": info(2, 0), "b.weight": info(2, 6) }) });
  for (const [label, res] of Object.entries(midGap)) {
    assert.equal(res.status, "unavailable", `${label} must reject inter-tensor gap`);
    assert.equal(res.diagnostic.detail, "discontiguous-byte-ranges", `${label} inter-tensor gap detail`);
  }

  // 8) Trailing extra bytes rejected whenever payload length is known; header-only marks tailVerified=false
  const extraTail = await runAllSources({ [SINGLE]: Buffer.concat([pack({ "a.weight": info(2, 0) }), Buffer.alloc(2)]) });
  for (const label of ["hub", "rangeWithLen", "local"]) {
    assert.equal(extraTail[label].status, "unavailable", `${label} must reject trailing extra bytes`);
    assert.equal(extraTail[label].diagnostic.detail, "trailing-bytes");
  }
  assert.equal(extraTail.manualNoRange.diagnostic.tailVerified, false);

  // 9) Unrecognized prefixed dtype F16_CUSTOM must NOT match F16 regex; dtypeVerified=false, logical params=null
  const fakeDtype = await runAllSources({
    [SINGLE]: pack({ "a.weight": { ...info(2, 0), dtype: "F16_CUSTOM" } }),
  });
  for (const [label, res] of Object.entries(fakeDtype)) {
    assert.equal(res.diagnostic.dtypeVerified, false, `${label} F16_CUSTOM must not be dtypeVerified`);
    assert.deepEqual(res.diagnostic.unknownDtypes, ["F16_CUSTOM"]);
    const s = buildStructureFromArtifacts(createModelArtifacts({ config: qwenConfig, checkpointTruth: res }));
    assert.equal(s.summary.parameters_total, null, `${label} logical params must stay null for F16_CUSTOM`);
  }

  // 10) Valid empty tensor [0, 0] contiguous with non-empty tensor [0, 4] succeeds across all sources
  const emptyTensor = await runAllSources({
    [SINGLE]: pack({
      "empty.weight": { dtype: "F16", shape: [0], data_offsets: [0, 0] },
      "a.weight": info(2, 0),
    }),
  });
  for (const [label, res] of Object.entries(emptyTensor)) {
    assert.equal(res.status, "available", `${label} valid empty tensor must succeed`);
    assert.equal(res.storageBytes, 4);
  }
});
