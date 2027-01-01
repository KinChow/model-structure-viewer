import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { fetchCheckpointTruth } from "../checkpointTruth.js";
import { readLocalSafetensorsHeaders, readSafetensorsHeaders } from "../safetensorsReader.js";
import { CHECKPOINT_TRUTH_STATUS, createModelArtifacts, loadModelArtifacts } from "../loadModelArtifacts.js";
import { buildStructureFromArtifacts } from "../../structure/buildStructure.js";
import { aggregateCost, aggregateModelMemory } from "../../cost/aggregate.js";
import { evaluateDeploymentFit, projectPlan } from "../../cost/parallel.js";
import { normalizeConfig } from "../../structure/config/normalize.js";
import {
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  quantizationConfigOf,
} from "../../shared/quantization.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const qwenConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8"));
const gptqConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4/config.json"), "utf8"));

const mtpConfig = {
  model_type: "deepseek_v3",
  architectures: ["DeepseekV3ForCausalLM"],
  num_hidden_layers: 2,
  hidden_size: 128,
  num_attention_heads: 4,
  num_key_value_heads: 4,
  intermediate_size: 256,
  vocab_size: 256,
  n_routed_experts: 4,
  num_experts_per_tok: 2,
  first_k_dense_replace: 1,
  num_nextn_predict_layers: 1,
};

function packSafetensors(header) {
  const raw = JSON.stringify(header);
  const json = Buffer.from(raw.padEnd(Math.ceil(raw.length / 8) * 8));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(json.length));
  const maxEnd = Math.max(0, ...Object.values(header).filter((v) => Array.isArray(v?.data_offsets)).map((v) => v.data_offsets[1]));
  return Buffer.concat([len, json, Buffer.alloc(maxEnd)]);
}

function createByteMockFetch(files, { exposeHeaders = true } = {}) {
  return async (url, opts = {}) => {
    const key = new URL(url).pathname.split("/").pop();
    const data = files[key];
    if (!data) {
      return new Response(null, { status: 404, headers: { "X-Error-Code": "EntryNotFound" } });
    }
    if ((opts.method || "GET").toUpperCase() === "HEAD") {
      return new Response(null, { status: 200 });
    }
    const range = new Headers(opts.headers).get("range");
    if (range) {
      let [start, end] = range.slice(6).split("-");
      start = Number(start);
      end = end === "" ? data.length - 1 : Math.min(Number(end), data.length - 1);
      const headers = exposeHeaders
        ? { "Content-Range": `bytes ${start}-${end}/${data.length}`, ETag: `"etag-${key}"` }
        : {};
      return new Response(data.slice(start, end + 1), { status: 206, headers });
    }
    return new Response(data, { status: 200 });
  };
}

function makeSidecarFromTruth(truth, config) {
  const quant = quantizationConfigOf(config);
  const logicalRoleSummary = logicalParameterSummaryFromTensors(truth.tensors, quant);
  const logicalParameterTotal = logicalParameterTotalFromHeader(truth, quant);
  return {
    tensor_count: truth.tensors.length,
    parameterTotal: truth.parameterTotal,
    parameterCount: truth.parameterCount,
    storageBytes: truth.storageBytes,
    logicalParameterTotal,
    logicalParameterCount: logicalRoleSummary?.logicalParameterCount || null,
  };
}

async function readAllFourSources(files, config) {
  const hub = await fetchCheckpointTruth({
    modelId: "demo/model",
    fetchImpl: createByteMockFetch(files, { exposeHeaders: true }),
  });
  const manual = await fetchCheckpointTruth({
    modelId: "demo/model",
    fetchImpl: createByteMockFetch(files, { exposeHeaders: false }),
  });
  const local = await readLocalSafetensorsHeaders(
    Object.entries(files).map(([name, data]) => new File([data], name)),
  );
  const sidecar = hub.status === "available" ? makeSidecarFromTruth(hub, config) : null;
  return { hub, manual, local, sidecar };
}

function hasMtpNode(structure) {
  return structure.graph.nodes.some((node) => /mtp/i.test(`${node.canonical_id || node.id} ${node.name}`));
}

test("P1 same-byte GPTQ parity across Hub, manual, local, and sidecar (including Fit threshold)", async () => {
  const gptqFiles = {
    "config.json": Buffer.from(JSON.stringify(gptqConfig)),
    "model.safetensors": packSafetensors({
      "model.proj.qweight": { dtype: "I32", shape: [16, 32], data_offsets: [0, 2048] },
      "model.proj.qzeros": { dtype: "I32", shape: [1, 4], data_offsets: [2048, 2064] },
      "model.proj.scales": { dtype: "F16", shape: [1, 32], data_offsets: [2064, 2128] },
      "model.proj.g_idx": { dtype: "I32", shape: [128], data_offsets: [2128, 2640] },
    }),
  };

  const sources = await readAllFourSources(gptqFiles, gptqConfig);
  assert.equal(sources.hub.method, "hub");
  assert.equal(sources.manual.method, "manual");

  const normalizedGptq = normalizeConfig(gptqConfig);
  // Use a tiny config so KV/state is small while the weight Fit threshold lies
  // strictly between true physical storage (2,640 B) and the old Hub bug (16,384 B).
  const tinyGptqConfig = {
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 1,
    hidden_size: 32,
    num_attention_heads: 2,
    num_key_value_heads: 2,
    intermediate_size: 64,
    vocab_size: 64,
    quantization_config: gptqConfig.quantization_config,
  };
  const normalizedTiny = normalizeConfig(tinyGptqConfig);

  for (const [label, truth] of Object.entries(sources)) {
    const structure = buildStructureFromArtifacts(createModelArtifacts({ config: gptqConfig, checkpointTruth: truth }));
    assert.equal(structure.summary.parameters_total, 4096, `${label}: logical params`);
    assert.equal(structure.summary.parameters_storage_total, 676, `${label}: storage elements`);
    assert.equal(structure.summary.parameters_storage_bytes, 2640, `${label}: storage bytes`);
    assert.deepEqual(structure.summary.parameters_by_dtype, { I32: 644, F16: 32 }, `${label}: physical dtype buckets`);
    assert.deepEqual(structure.summary.parameters_by_logical_dtype, { GPTQ: 4096 }, `${label}: logical dtype buckets`);

    const mem = aggregateModelMemory({
      graph: structure.graph,
      config: normalizedGptq,
      parameterCount: structure.summary.parameters_by_dtype,
      logicalParameterTotal: structure.summary.parameters_total,
      storageBytes: structure.summary.parameters_storage_bytes,
      checkpointTruthStatus: structure.source.checkpoint_truth,
    });
    assert.equal(mem.weightSource, "checkpoint", `${label}: weightSource`);
    assert.equal(mem.memory.weightBytes, 2640, `${label}: physical weightBytes`);

    // What-if override must bill logical parameters (4,096 * 2 B = 8,192 B), not physical storage
    const whatIf = aggregateModelMemory({
      graph: structure.graph,
      config: normalizedGptq,
      parameterCount: structure.summary.parameters_by_dtype,
      logicalParameterTotal: structure.summary.parameters_total,
      storageBytes: structure.summary.parameters_storage_bytes,
      checkpointTruthStatus: structure.source.checkpoint_truth,
      weightBytesPerParameter: 2,
    });
    assert.equal(whatIf.weightSource, "what-if", `${label}: what-if source`);
    assert.equal(whatIf.memory.weightBytes, 8192, `${label}: what-if weightBytes`);

    // Fit threshold check: 8,192 B capacity fits physical 2,640 B + tiny KV,
    // whereas the old Hub overestimate (16,384 B) would falsely fail memoryFit.
    const tinyStruct = buildStructureFromArtifacts(createModelArtifacts({ config: tinyGptqConfig, checkpointTruth: truth }));
    const tinyMem = aggregateModelMemory({
      graph: tinyStruct.graph,
      config: normalizedTiny,
      parameterCount: tinyStruct.summary.parameters_by_dtype,
      logicalParameterTotal: tinyStruct.summary.parameters_total,
      storageBytes: tinyStruct.summary.parameters_storage_bytes,
      checkpointTruthStatus: tinyStruct.source.checkpoint_truth,
      batch: 1,
      sequence: 1,
    });
    const plan = { tp: 1, pp: 1, ep: 1, dp: 1, attnMode: "tp" };
    const projection = projectPlan({
      graph: tinyStruct.graph,
      accounting: tinyMem.memory.accounting,
      config: normalizedTiny,
      plan,
    });
    const fitPass = evaluateDeploymentFit({
      mode: "centralized",
      phase: "prefill",
      config: normalizedTiny,
      nodes: { centralized: 1 },
      gpusPerNode: 1,
      capacityBytes: 8192,
      plan,
      projection,
      graph: tinyStruct.graph,
      accounting: tinyMem.memory.accounting,
    });
    assert.equal(fitPass.active.memoryFit, true, `${label}: 8 KiB capacity should fit 2,640 B weights`);

    const fitFail = evaluateDeploymentFit({
      mode: "centralized",
      phase: "prefill",
      config: normalizedTiny,
      nodes: { centralized: 1 },
      gpusPerNode: 1,
      capacityBytes: 2048,
      plan,
      projection,
      graph: tinyStruct.graph,
      accounting: tinyMem.memory.accounting,
    });
    assert.equal(fitFail.active.memoryFit, false, `${label}: 2 KiB capacity should not fit 2,640 B weights`);
  }
});

test("P1 same-byte scale-only F8_E8M0 without quantization_config and unsupported quant scheme parity", async () => {
  const scaleFiles = {
    "config.json": Buffer.from(JSON.stringify(qwenConfig)),
    "model.safetensors": packSafetensors({
      "a.weight": { dtype: "F16", shape: [32], data_offsets: [0, 64] },
      "a.weight_scale": { dtype: "F8_E8M0", shape: [1], data_offsets: [64, 65] },
    }),
  };
  const scaleSources = await readAllFourSources(scaleFiles, qwenConfig);
  const normalizedQwen = normalizeConfig(qwenConfig);
  for (const [label, truth] of Object.entries(scaleSources)) {
    const s = buildStructureFromArtifacts(createModelArtifacts({ config: qwenConfig, checkpointTruth: truth }));
    assert.equal(s.summary.parameters_total, 32, `${label}: excludes F8_E8M0 from logical params`);
    assert.equal(s.summary.parameters_storage_total, 33, `${label}: retains F8_E8M0 in physical storage elements`);
    assert.equal(s.summary.parameters_storage_bytes, 65, `${label}: exact physical bytes`);
    const mem = aggregateModelMemory({
      graph: s.graph,
      config: normalizedQwen,
      parameterCount: s.summary.parameters_by_dtype,
      logicalParameterTotal: s.summary.parameters_total,
      storageBytes: s.summary.parameters_storage_bytes,
      checkpointTruthStatus: s.source.checkpoint_truth,
    });
    assert.equal(mem.memory.weightBytes, 65, `${label}: bills 65 B physical storage`);
  }

  // Unsupported packed quantization method: logical params explicitly left null, physical storage still billed.
  const unknownQuantConfig = { ...qwenConfig, quantization_config: { quant_method: "awq", bits: 4 } };
  const unknownFiles = {
    "config.json": Buffer.from(JSON.stringify(unknownQuantConfig)),
    "model.safetensors": packSafetensors({
      "model.proj.qweight": { dtype: "I32", shape: [16, 32], data_offsets: [0, 2048] },
      "model.proj.scales": { dtype: "F16", shape: [1, 32], data_offsets: [2048, 2112] },
    }),
  };
  const unknownSources = await readAllFourSources(unknownFiles, unknownQuantConfig);
  for (const [label, truth] of Object.entries(unknownSources)) {
    const s = buildStructureFromArtifacts(createModelArtifacts({ config: unknownQuantConfig, checkpointTruth: truth }));
    assert.equal(s.summary.parameters_total, null, `${label}: unsupported quant leaves logical total null`);
    assert.equal(s.summary.parameters_storage_total, 544, `${label}: physical storage elements preserved`);
    assert.equal(s.summary.parameters_storage_bytes, 2112, `${label}: physical storage bytes preserved`);
  }
});

test("P1 same-byte indexed shard validation parity across Hub, manual, and local", async () => {
  const index = "model.safetensors.index.json";
  const one = "model-00001-of-00002.safetensors";
  const two = "model-00002-of-00002.safetensors";
  const tensor = (n, offset = 0) => ({ dtype: "F16", shape: [n], data_offsets: [offset, offset + n * 2] });
  const baseMap = { "a.weight": one, "b.weight": two };
  const base = {
    [index]: Buffer.from(JSON.stringify({ weight_map: baseMap })),
    [one]: packSafetensors({ "a.weight": tensor(2) }),
    [two]: packSafetensors({ "b.weight": tensor(3) }),
  };

  const cases = [
    { name: "valid", fixture: base, expectStatus: "available", expectReason: "ok", expectParams: 5, expectMtp: false },
    {
      name: "missingTensor",
      fixture: { ...base, [index]: Buffer.from(JSON.stringify({ weight_map: { ...baseMap, "mtp.0.weight": one } })) },
      expectStatus: "unavailable",
      expectReason: "tensor-mismatch",
      expectParams: null,
      expectMtp: true,
    },
    {
      name: "wrongOwner",
      fixture: { ...base, [index]: Buffer.from(JSON.stringify({ weight_map: { "a.weight": two, "b.weight": one } })) },
      expectStatus: "unavailable",
      expectReason: "tensor-mismatch",
      expectParams: null,
      expectMtp: true,
    },
    {
      name: "duplicate",
      fixture: { ...base, [two]: packSafetensors({ "a.weight": tensor(2) }) },
      expectStatus: "unavailable",
      expectReason: "duplicate-tensor",
      expectParams: null,
      expectMtp: true,
    },
    {
      name: "unlisted",
      fixture: { ...base, [two]: packSafetensors({ "b.weight": tensor(3), "c.weight": tensor(20, 6) }) },
      expectStatus: "unavailable",
      expectReason: "unlisted-tensor",
      expectParams: null,
      expectMtp: true,
    },
  ];

  for (const tc of cases) {
    const files = { ...tc.fixture, "config.json": Buffer.from(JSON.stringify(qwenConfig)) };
    const hub = await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: createByteMockFetch(files, { exposeHeaders: true }) });
    const manual = await fetchCheckpointTruth({ modelId: "demo/model", fetchImpl: createByteMockFetch(files, { exposeHeaders: false }) });
    const local = await readLocalSafetensorsHeaders(Object.entries(files).map(([name, data]) => new File([data], name)));

    assert.equal(hub.method, "hub", `${tc.name}: hub method`);
    assert.equal(manual.method, "manual", `${tc.name}: manual method`);

    for (const [sourceName, truth] of [["hub", hub], ["manual", manual], ["local", local]]) {
      assert.equal(truth.status, tc.expectStatus, `${tc.name}/${sourceName}: status`);
      assert.equal(truth.diagnostic?.reason, tc.expectReason, `${tc.name}/${sourceName}: diagnostic reason`);
      const s = buildStructureFromArtifacts(createModelArtifacts({ config: qwenConfig, checkpointTruth: truth }));
      assert.equal(s.summary.parameters_total, tc.expectParams, `${tc.name}/${sourceName}: parameters_total`);
      const m = buildStructureFromArtifacts(createModelArtifacts({ config: mtpConfig, checkpointTruth: truth }));
      assert.equal(hasMtpNode(m), tc.expectMtp, `${tc.name}/${sourceName}: MTP presence`);
    }
  }
});

test("P2 readSafetensorsHeaders rejects HTTP 503 index instead of silently falling back to single file", async () => {
  const single = packSafetensors({ "a.weight": { dtype: "F16", shape: [2], data_offsets: [0, 4] } });
  const baseFetch = createByteMockFetch({ "model.safetensors": single }, { exposeHeaders: true });

  // 404 on index -> valid single-file fallback
  const ok404 = await readSafetensorsHeaders({
    modelId: "demo/model",
    fetchImpl: (url, opts) => (String(url).endsWith(".index.json") ? new Response(null, { status: 404 }) : baseFetch(url, opts)),
  });
  assert.equal(ok404.status, "available");
  assert.equal(ok404.parameterTotal, 2);
  assert.equal(ok404.storageBytes, 4);

  // 503 on index -> must NOT fall back to single file
  await assert.rejects(
    () => readSafetensorsHeaders({
      modelId: "demo/model",
      fetchImpl: (url, opts) => (String(url).endsWith(".index.json") ? new Response(null, { status: 503 }) : baseFetch(url, opts)),
    }),
    /safetensors index HTTP 503/,
  );
});

test("P2 loadModelArtifacts preserves partial status and original endpoint when mirror fallback is skipped without commit", async () => {
  const partial = {
    status: CHECKPOINT_TRUTH_STATUS.PARTIAL,
    diagnostic: { reason: "missing-shards", missingShards: ["model-00002-of-00002.safetensors"] },
    error: "Failed to read remote safetensors shard(s): model-00002-of-00002.safetensors",
  };
  const requestedEndpoints = [];
  const artifacts = await loadModelArtifacts(
    { source: "hf", model_id: "org/model", endpoint: "huggingface" },
    {
      fetchHfConfig: async () => qwenConfig,
      fetchTruth: async ({ hubUrl }) => {
        requestedEndpoints.push(hubUrl);
        return partial;
      },
    },
  );
  assert.deepEqual(requestedEndpoints, ["https://huggingface.co"]);
  assert.equal(artifacts.checkpointTruthStatus, CHECKPOINT_TRUTH_STATUS.PARTIAL);
  assert.equal(artifacts.checkpointTruthEndpoint, "huggingface");
  assert.equal(artifacts.checkpointTruthRevision, "main");
  assert.equal(artifacts.checkpointTruthDiagnostic?.reason, "missing-shards");
  assert.equal(artifacts.checkpointTruthDiagnostic?.skippedEndpoint, "modelscope");
});

test("P1 mixed-precision compressed-tensors (fused INT4 experts + FP8 block + learnable hc_scale): 4-path parity", async () => {
  const mixedConfig = {
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    hidden_size: 64,
    num_hidden_layers: 1,
    num_attention_heads: 4,
    num_key_value_heads: 4,
    head_dim: 16,
    intermediate_size: 128,
    vocab_size: 256,
    quantization_config: {
      format: "mixed-precision",
      quant_method: "compressed-tensors",
      ignore: ["lm_head"],
      config_groups: {
        group_0: {
          targets: ["re:.*self_attn\\.q_proj$"],
          weights: { type: "float", num_bits: 8, strategy: "block", block_structure: [128, 128] },
        },
        group_1: {
          targets: ["re:.*mlp\\.experts\\.\\d+\\.(down_proj|gate_proj|up_proj)$"],
          weights: { type: "int", num_bits: 4, strategy: "group", group_size: 32, symmetric: true },
        },
      },
    },
  };

  // Fused expert down_proj_packed: [2, 32, 4] I32 -> 256 packed I32 = 2,048 logical INT4 elements (1,024 B)
  // Paired down_proj_scale: [2, 32, 1] BF16 -> 64 elements (128 B), excluded from logical count
  // Dense FP8 q_proj: [64, 64] F8_E4M3 -> 4,096 logical elements (4,096 B) + weight_scale_inv [1, 1] F32 (4 B, excluded)
  // Learnable hc_scale: [1] F32 -> 1 logical element (4 B, MUST be preserved!)
  const shard = packSafetensors({
    "model.layers.0.self_attn.q_proj.weight": { dtype: "F8_E4M3", shape: [64, 64], data_offsets: [0, 4096] },
    "model.layers.0.self_attn.q_proj.weight_scale_inv": { dtype: "F32", shape: [1, 1], data_offsets: [4096, 4100] },
    "model.layers.0.mlp.experts.down_proj_packed": { dtype: "I32", shape: [2, 32, 4], data_offsets: [4100, 5124] },
    "model.layers.0.mlp.experts.down_proj_scale": { dtype: "BF16", shape: [2, 32, 1], data_offsets: [5124, 5252] },
    "model.layers.0.hc_scale": { dtype: "F32", shape: [1], data_offsets: [5252, 5256] },
  });
  const expectedStorageBytes = 5256;
  const expectedStorageElements = 4096 + 1 + 256 + 64 + 1; // 4,418
  const expectedLogicalElements = 4096 + 2048 + 1; // 6,145

  const files = {
    "config.json": Buffer.from(JSON.stringify(mixedConfig)),
    "model.safetensors": shard,
  };

  const hub = await fetchCheckpointTruth({ modelId: "demo/mixed", fetchImpl: createByteMockFetch(files, { exposeHeaders: true }) });
  const manual = await fetchCheckpointTruth({ modelId: "demo/mixed", fetchImpl: createByteMockFetch(files, { exposeHeaders: false }) });
  const local = await readLocalSafetensorsHeaders([new File([shard], "model.safetensors")]);
  const sidecar = {
    status: "available",
    method: "range-verified",
    parameterCount: local.parameterCount,
    parameterTotal: local.parameterTotal,
    storageBytes: local.storageBytes,
    logicalParameterTotal: expectedLogicalElements,
  };

  const paths = [["hub", hub], ["manual", manual], ["local", local], ["sidecar", sidecar]];
  for (const [label, truth] of paths) {
    assert.equal(truth.status, "available", `${label}: status`);
    assert.equal(truth.parameterTotal, expectedStorageElements, `${label}: physical storage elements`);
    assert.equal(truth.storageBytes, expectedStorageBytes, `${label}: physical storage bytes`);
    const structure = buildStructureFromArtifacts(createModelArtifacts({ config: mixedConfig, checkpointTruth: truth }));
    assert.equal(structure.summary.parameters_total, expectedLogicalElements, `${label}: logical parameters_total`);
    assert.equal(structure.summary.parameters_storage_bytes, expectedStorageBytes, `${label}: parameters_storage_bytes`);
    const cost = aggregateCost({
      graph: structure.graph,
      config: normalizeConfig(mixedConfig),
      parameterCount: truth.parameterCount,
      logicalParameterTotal: structure.summary.parameters_total,
      storageBytes: truth.storageBytes,
      checkpointTruthStatus: truth.status,
      phase: "decode",
      batch: 1,
      sequence: 64,
    });
    assert.equal(cost.memory.weightBytes, expectedStorageBytes, `${label}: memory weightBytes uses physical storage`);
  }

  // Cross-source MAC invariance: full tensor truth (with checkpoint-gaps diagnostic nodes)
  // must produce identical forward MACs as config-only and summary sidecar.
  const cfgNorm = normalizeConfig(mixedConfig);
  const configOnlyStruct = buildStructureFromArtifacts(createModelArtifacts({ config: mixedConfig }));
  const fullStruct = buildStructureFromArtifacts(createModelArtifacts({ config: mixedConfig, checkpointTruth: local }));
  const sidecarStruct = buildStructureFromArtifacts(createModelArtifacts({ config: mixedConfig, checkpointTruth: sidecar }));
  const evalMacs = (g) => aggregateCost({ graph: g, config: cfgNorm, phase: "decode", batch: 1, sequence: 64 }).totalMacs;
  assert.equal(evalMacs(fullStruct.graph), evalMacs(configOnlyStruct.graph), "full truth diagnostic gaps must not alter forward MACs");
  assert.equal(evalMacs(sidecarStruct.graph), evalMacs(configOnlyStruct.graph), "sidecar summary must match config-only MACs");

  // Missing logical parameter total on mixed-precision checkpoint refuses what-if fabrication.
  const unknownWhatIf = aggregateModelMemory({
    graph: sidecarStruct.graph,
    config: cfgNorm,
    parameterCount: local.parameterCount,
    logicalParameterTotal: null,
    storageBytes: local.storageBytes,
    weightBytesPerParameter: 2,
  });
  assert.equal(unknownWhatIf.weightSource, "unknown");
  assert.equal(unknownWhatIf.memory.weightBytes, null);
  assert.equal(unknownWhatIf.memory.totalBytes, null);
});
