import assert from "node:assert/strict";
import test from "node:test";
import { communicationBytesByFormulaGroup, expertAllToAllBytes, nodeCommunicationBytes, pdKvTransferBytes, pipelineP2PBytes, pipelineStageHops, planCommunicationBytes, ringAllReduceBytes } from "../comm.js";
import { computeNodeCosts } from "../compute.js";
import { materializeStructureGraph } from "../../structure/graph/materializeStructureGraph.js";

// P7（步骤 7）：planCommunicationBytes 只收 Graph IR——夹具 tree root 统一转图。
const toGraph = (root) => materializeStructureGraph(root);

test("F11 TP ring all-reduce 每层两次时包含 2×(TP-1)/TP 系数", () => {
  assert.equal(ringAllReduceBytes({ batch: 2, tokens: 3, hidden: 4, bytesPerElement: 2, tp: 4 }), 144);
  assert.equal(ringAllReduceBytes({ hidden: 4, tp: 1 }), 0);
});

test("F12 EP all-to-all 使用 expertsPerToken 而不是专家总数", () => {
  assert.equal(expertAllToAllBytes({ batch: 2, tokens: 3, hidden: 4, expertsPerToken: 2, bytesPerElement: 2 }), 192);
});

test("PP P2P 按相邻 stage 边界计算", () => {
  assert.equal(pipelineP2PBytes({ batch: 1, tokens: 2, hidden: 4, bytesPerElement: 2, pp: 3 }), 32);
});

test("节点路径可识别 TP 与 EP 通信模块", () => {
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.self_attn.o_proj" }, { hiddenSize: 4 }, { tp: 2 }, { batch: 1, tokens: 1, bytesPerElement: 2 }), 8);
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.mlp.dispatch" }, { hiddenSize: 4, expertsPerToken: 2 }, { tp: 2, ep: 2 }, { batch: 1, tokens: 1, bytesPerElement: 2 }), 16);
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.mlp.combine" }, { hiddenSize: 4, expertsPerToken: 2 }, { tp: 2, ep: 2 }, { batch: 1, tokens: 1, bytesPerElement: 2 }), 16);
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.mlp.expert_mlp" }, { hiddenSize: 4, expertsPerToken: 2 }, { tp: 2, ep: 2 }, { batch: 1, tokens: 1, bytesPerElement: 2 }), 0);
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.mlp.experts.0.down_proj" }, { hiddenSize: 4, expertsPerToken: 2 }, { tp: 2, ep: 2 }, { batch: 1, tokens: 1, bytesPerElement: 2 }), 0);
});

test("显式通信语义不依赖算子路径命名", () => {
  const config = { hiddenSize: 4, expertsPerToken: 2 };
  const options = { batch: 1, tokens: 1, bytesPerElement: 2 };
  assert.equal(nodeCommunicationBytes(
    { id: "renamed.output", attributes: { communication_role: "tp_attention_output" } },
    config,
    { tp: 2 },
    options,
  ), 8);
  assert.equal(nodeCommunicationBytes(
    { id: "renamed.output", attributes: { communication_role: "tp_attention_output" } },
    config,
    { tp: 2, attnMode: "dp" },
    options,
  ), 0);
  assert.equal(nodeCommunicationBytes(
    { id: "renamed.route", attributes: { communication_role: "ep_dispatch" } },
    config,
    { ep: 2 },
    options,
  ), 16);
});

test("EP=1 不产生 all-to-all，DP-attention 不产生 attention TP all-reduce", () => {
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.mlp.dispatch" }, { hiddenSize: 4, expertsPerToken: 2 }, { ep: 1 }), 0);
  assert.equal(nodeCommunicationBytes({ id: "decoder.0.self_attn.o_proj" }, { hiddenSize: 4 }, { tp: 4, attnMode: "dp" }), 0);
  assert.ok(nodeCommunicationBytes({ id: "decoder.0.mlp.down_proj" }, { hiddenSize: 4 }, { tp: 4, attnMode: "dp" }) > 0);
});

test("F15 PD KV 传输量按 decode 侧 GQA 布局计算", () => {
  const result = pdKvTransferBytes({ totalKvBytes: 160, config: { kvHeads: 4 }, pdPlan: {
    prefill_plan: { tp: 1 }, decode_plan: { tp: 8, dp: 1 },
  } });
  assert.equal(result.ok, true);
  assert.equal(result.shardFactor, 4);
  assert.equal(result.perDecodeRankBytes, 40);
});

test("PD KV 传输量按 decode 侧 MLA 布局复制", () => {
  const result = pdKvTransferBytes({ totalKvBytes: 160, config: { kvLoraRank: 512, qkRopeHeadDim: 64 }, pdPlan: {
    prefill_plan: { tp: 1 }, decode_plan: { tp: 8, dp: 1 },
  } });
  assert.equal(result.ok, true);
  assert.equal(result.shardFactor, 1);
  assert.equal(result.perDecodeRankBytes, 160);
  assert.equal(result.aggregateBytes, 1280);
});

test("PD transfer includes request-scoped KDA state", () => {
  const result = pdKvTransferBytes({ totalKvBytes: 160, totalStateBytes: 80, config: { kvHeads: 4 }, pdPlan: {
    prefill_plan: { tp: 1 }, decode_plan: { tp: 4, dp: 1 },
  } });
  assert.equal(result.perDecodeRankBytes, 40);
  assert.equal(result.perDecodeRankStateBytes, 20);
  assert.equal(result.aggregateBytes, 240);
});

test("PD transfer excludes local speculative state scratch", () => {
  const result = pdKvTransferBytes({
    totalKvBytes: 160,
    totalStateBytes: 80,
    totalSpeculativeStateBytes: 40,
    config: { kvHeads: 4 },
    pdPlan: { prefill_plan: { tp: 1 }, decode_plan: { tp: 4, dp: 1 } },
  });
  assert.equal(result.perDecodeRankStateBytes, 20);
  assert.equal(result.aggregateBytes, 240);
});

test("PD 链路带宽取两侧可用链路的较小值", () => {
  const result = pdKvTransferBytes({ totalKvBytes: 10, config: { kvHeads: 1 }, pdPlan: { prefill_plan: {}, decode_plan: {} },
    prefillChip: { interconnect: { inter_node: { bandwidth: 20e9 } } },
    decodeChip: { interconnect: { inter_node: { bandwidth: 10e9 } } },
  });
  assert.equal(result.linkBandwidth, 10e9);
  assert.equal(result.linkSourceCode, "comm.bothInterNode");
});

test("PD 两侧布局不同只标记重排，不估算重排开销", () => {
  const result = pdKvTransferBytes({ totalKvBytes: 10, config: { kvHeads: 1 }, pdPlan: { prefill_plan: { tp: 1 }, decode_plan: { tp: 2 } } });
  assert.equal(result.layoutRepackRequired, true);
  assert.equal("repackBytes" in result, false);
});

test("通信汇总包含重复层节点通信和 PP 边界通信", () => {
  const result = planCommunicationBytes({ graph: toGraph({ repeat: 2, children: [{ id: "decoder.0.self_attn.o_proj" }] }), config: { hiddenSize: 4 }, plan: { tp: 2, pp: 2 }, tokens: 1, bytesPerElement: 2 });
  assert.equal(result.nodeBytes, 16);
  assert.equal(result.ppBytes, 8);
  assert.equal(result.totalBytes, 24);
});

test("通信汇总不重复计算父列表和范围子节点 repeat", () => {
  const root = { repeat: 4, children: [{ repeat: 4, children: [{ id: "decoder.0.self_attn.o_proj" }] }] };
  const result = planCommunicationBytes({ graph: toGraph(root), config: { hiddenSize: 4 }, plan: { tp: 2 }, tokens: 1, bytesPerElement: 2 });
  assert.equal(result.nodeBytes, 32);
});

test("通信汇总按 Graph IR 节点计算（root 入参已退役）", () => {
  const result = planCommunicationBytes({
    graph: {
      version: 2,
      schema_version: 2,
      root_id: "root",
      nodes: [
        { id: "root", module_id: "model", parent_id: null, order: 0, type: "model" },
        { id: "root.0", module_id: "decoder.layers.0.attention.o_proj", parent_id: "root", order: 0, type: "operator", attributes: { communication_role: "tp_attention_output" } },
      ],
      edges: [],
    },
    config: { hiddenSize: 4 },
    plan: { tp: 2 },
    tokens: 1,
    bytesPerElement: 2,
  });
  assert.equal(result.nodeBytes, 8);
});

test("N4 通信按算子功能域归属：TP all-reduce→gemm、EP all-to-all→moe，PP 不计入", () => {
  const byGroup = communicationBytesByFormulaGroup({
    graph: {
      version: 2,
      schema_version: 2,
      root_id: "root",
      nodes: [
        { id: "root", module_id: "model", parent_id: null, order: 0, type: "model" },
        { id: "root.0", module_id: "decoder.layers.0.attention.o_proj", parent_id: "root", order: 0, type: "operator", attributes: { operator_id: "linear", communication_role: "tp_attention_output" } },
        { id: "root.1", module_id: "decoder.layers.0.mlp.dispatch", parent_id: "root", order: 1, type: "operator", attributes: { operator_id: "moe_dispatch", communication_role: "ep_dispatch" } },
      ],
      edges: [],
    },
    config: { hiddenSize: 4, expertsPerToken: 2 },
    plan: { tp: 2, ep: 2, pp: 2 },
    tokens: 1,
    bytesPerElement: 2,
  });
  // gemm：o_proj all-reduce = 2·(tp-1)/tp·hidden·b = 8；moe：all-to-all = topk·hidden·b = 16
  assert.deepEqual(byGroup, { gemm: { bytes: 8, ops: 1 }, moe: { bytes: 16, ops: 1 } });
  // PP P2P（stage 边界）刻意不出现在逐 stage 归属里
  assert.equal("pipeline" in byGroup, false);
});

test("N4-α 通信汇总额外给出集合次数 totalOps（含 nodeOps 与 ppOps）", () => {
  const result = planCommunicationBytes({ graph: toGraph({ repeat: 2, children: [{ id: "decoder.0.self_attn.o_proj" }] }), config: { hiddenSize: 4 }, plan: { tp: 2, pp: 2 }, tokens: 1, bytesPerElement: 2 });
  assert.equal(result.nodeOps, 2); // 两层各一次 all-reduce
  assert.equal(result.ppOps, 1); // pp=2 → 1 个 stage 边界
  assert.equal(result.totalOps, 3);
});

// ---------------------------------------------------------------------------
// P10：AllToAll dp>1（Q4/Q6：无 EP 时 DP 切专家，DP 副本间仍需 all-to-all）与
// PD 传输时间（Q7②：bytes / min(两侧带宽)）。
// ---------------------------------------------------------------------------
test("P10：无 EP 但 dp>1 时 dispatch/combine 触发 all-to-all（DP-shards-experts）", () => {
  const node = { id: "decoder.0.mlp.dispatch" };
  const plan = { tp: 1, dp: 2, ep: 1 };
  const bytes = nodeCommunicationBytes(node, { hiddenSize: 512, expertsPerToken: 4 }, plan, { batch: 1, tokens: 8 });
  // dispatch 一次：1 × 8 tokens × topk 4 × 512 × 2B
  assert.equal(bytes, 8 * 4 * 512 * 2);
  // 单 DP 无 EP：无 all-to-all
  assert.equal(nodeCommunicationBytes(node, { hiddenSize: 512, expertsPerToken: 4 }, { tp: 1, dp: 1, ep: 1 }, { batch: 1, tokens: 8 }), 0);
});

test("P10：PD 传输时间 = per-rank bytes / 链路带宽（Q7②）", () => {
  const result = pdKvTransferBytes({
    totalKvBytes: 1000, totalStateBytes: 0, config: { kvHeads: 1, attentionHeads: 1 },
    pdPlan: { prefill_plan: { tp: 1 }, decode_plan: { tp: 1 } },
    prefillChip: { interconnect: { intra_node: { bandwidth: 500 } } },
    decodeChip: { interconnect: { intra_node: { bandwidth: 500 } } },
  });
  assert.equal(result.ok, true);
  assert.equal(result.transferSeconds, result.perDecodeRankBytes / 500);
});

// C3c（2026-09-21 H20 实证修正）：shared-expert 折叠进 all-to-all 是**显式 opt-in**
// （--enforce-shared-experts-fusion）。DeepEP/EP>1@NV 默认 fusion off →
// SGLang 默认**不**折叠（dispatch 保持 topk）；vLLM/neutral 恒不折叠。
// 证据：evidence/parallelism/deepep_shared_expert_h20.md。
test("shared-expert fusion 默认关，仅显式 enforce 时改 all-to-all 字节", () => {
  const node = { id: "decoder.0.mlp.dispatch" };
  const cfg = { hiddenSize: 4, expertsPerToken: 2, sharedExperts: 1 };
  const plan = { ep: 2 };
  const base = { batch: 1, tokens: 1, bytesPerElement: 2 };
  // neutral / vLLM：expertsPerToken=2 → 2·4·2 = 16
  assert.equal(nodeCommunicationBytes(node, cfg, plan, base), 16);
  assert.equal(nodeCommunicationBytes(node, cfg, plan, { ...base, frameworkProfile: "vllm" }), 16);
  // SGLang 默认（未 enforce）：DeepEP/EP 默认 fusion off → 不折叠 = 16
  assert.equal(nodeCommunicationBytes(node, cfg, plan, { ...base, frameworkProfile: "sglang" }), 16);
  // SGLang + 显式 enforce（options 或 plan 任一）：topk+shared=3 → 3·4·2 = 24
  assert.equal(nodeCommunicationBytes(node, cfg, plan, { ...base, frameworkProfile: "sglang", enforceSharedExpertsFusion: true }), 24);
  assert.equal(nodeCommunicationBytes(node, cfg, { ...plan, enforceSharedExpertsFusion: true }, { ...base, frameworkProfile: "sglang" }), 24);
  // enforce 但无 shared expert：仍 16
  assert.equal(nodeCommunicationBytes(node, { ...cfg, sharedExperts: 0 }, plan, { ...base, frameworkProfile: "sglang", enforceSharedExpertsFusion: true }), 16);
  // enforce 但非 SGLang：不折叠 = 16
  assert.equal(nodeCommunicationBytes(node, cfg, plan, { ...base, frameworkProfile: "vllm", enforceSharedExpertsFusion: true }), 16);
});

test("planCommunicationBytes preserves option > camel plan > snake plan > off precedence", () => {
  const graph = toGraph({ id: "model", children: [{ id: "dispatch", attributes: { communication_role: "ep_dispatch" } }] });
  const config = { hiddenSize: 4, expertsPerToken: 2, sharedExperts: 1 };
  const bytes = (plan, option, frameworkProfile = "sglang") => planCommunicationBytes({
    graph, config, plan: { ep: 2, ...plan }, frameworkProfile, enforceSharedExpertsFusion: option,
  }).totalBytes;
  assert.equal(bytes({}, undefined), 16);
  assert.equal(bytes({ enforce_shared_experts_fusion: true }), 24);
  assert.equal(bytes({ enforceSharedExpertsFusion: true }), 24);
  assert.equal(bytes({ enforceSharedExpertsFusion: true }, false), 16);
  assert.equal(bytes({ enforceSharedExpertsFusion: false, enforce_shared_experts_fusion: true }), 16);
  assert.equal(bytes({ enforceSharedExpertsFusion: true }, undefined, "vllm"), 16);
});


test("shared workload rows preserve model traffic and formula groups", () => {
  const graph = toGraph({
    id: "model",
    repeat: 2,
    children: [{
      id: "proj", type: "operator", attributes: { operator_id: "linear", communication_role: "tp_attention_output" },
    }],
  });
  const config = { hiddenSize: 4 };
  const input = { graph, config, plan: { tp: 2, pp: 2 } };
  const nodeCosts = computeNodeCosts(graph, config);
  const separate = planCommunicationBytes(input);
  assert.deepEqual(planCommunicationBytes({ ...input, nodeCosts, includeGroups: true }), {
    ...separate,
    byGroup: communicationBytesByFormulaGroup(input),
    perChunkByGroup: communicationBytesByFormulaGroup(input),
  });
  assert.equal(separate.nodeOps, 2);
  assert.equal(separate.ppOps, 1);
});

test("chunked prefill splits collectives into numChunks rounds while preserving full-forward traffic", () => {
  const graph = toGraph({
    id: "model",
    repeat: 2,
    children: [
      { id: "decoder.0.self_attn.o_proj", type: "operator", attributes: { operator_id: "linear", communication_role: "tp_attention_output" } },
      { id: "decoder.0.mlp.down_proj", type: "operator", attributes: { operator_id: "linear", communication_role: "tp_mlp_output" } },
    ],
  });
  const config = { hiddenSize: 1024 };
  const unchunked = planCommunicationBytes({
    graph, config, plan: { tp: 2, pp: 1 }, batch: 1, tokens: 2048, includeGroups: true,
  });
  const chunked = planCommunicationBytes({
    graph, config, plan: { tp: 2, pp: 1 }, batch: 1, tokens: 2048, phase: "prefill", chunked: true, chunkSize: 512, includeGroups: true,
  });
  assert.equal(chunked.numChunks, 4);
  assert.equal(chunked.chunkTokens, 512);
  assert.equal(chunked.totalBytes, unchunked.totalBytes);
  assert.equal(chunked.totalBytes, 4 * chunked.perChunkBytes);
  assert.equal(chunked.nodeBytes, 4 * chunked.perChunkNodeBytes);
  assert.equal(chunked.ppBytes, 0);
  assert.equal(chunked.perChunkOps, unchunked.totalOps);
  assert.equal(chunked.nodeOps, 4 * unchunked.nodeOps);
  assert.equal(chunked.totalOps, 4 * unchunked.totalOps);
  assert.equal(chunked.byGroup.gemm.bytes, unchunked.byGroup.gemm.bytes);
  assert.equal(chunked.byGroup.gemm.ops, 4 * unchunked.byGroup.gemm.ops);
  assert.equal(chunked.perChunkByGroup.gemm.bytes, chunked.perChunkBytes);
  assert.equal(chunked.perChunkByGroup.gemm.ops, unchunked.byGroup.gemm.ops);
});

test("chunked prefill handles non-divisible tail chunk accurately", () => {
  const graph = toGraph({
    id: "model",
    children: [
      { id: "decoder.0.self_attn.o_proj", type: "operator", attributes: { operator_id: "linear", communication_role: "tp_attention_output" } },
    ],
  });
  const config = { hiddenSize: 512 };
  const unchunked1000 = planCommunicationBytes({ graph, config, plan: { tp: 2, pp: 2 }, tokens: 1000, includeGroups: true });
  const unchunked512 = planCommunicationBytes({ graph, config, plan: { tp: 2, pp: 2 }, tokens: 512, includeGroups: true });
  const chunked = planCommunicationBytes({
    graph, config, plan: { tp: 2, pp: 2 }, tokens: 1000, phase: "prefill", chunked: true, chunkSize: 512, includeGroups: true,
  });
  assert.equal(chunked.numChunks, 2);
  assert.equal(chunked.chunkTokens, 512);
  assert.equal(chunked.totalBytes, unchunked1000.totalBytes);
  assert.equal(chunked.perChunkBytes, unchunked512.totalBytes);
  assert.equal(chunked.perChunkNodeBytes, unchunked512.nodeBytes);
  assert.equal(chunked.perChunkPpBytes, unchunked512.ppBytes);
  assert.equal(chunked.nodeOps, 2 * unchunked1000.nodeOps);
  assert.equal(chunked.ppOps, 2 * unchunked1000.ppOps);
  assert.equal(chunked.totalOps, 2 * unchunked1000.totalOps);
  assert.equal(chunked.perChunkOps, unchunked1000.totalOps);
});

test("chunked prefill edge cases: chunkSize >= tokens, decode phase, TP1, and PP>1", () => {
  const graph = toGraph({
    id: "model",
    children: [
      { id: "decoder.0.self_attn.o_proj", type: "operator", attributes: { operator_id: "linear", communication_role: "tp_attention_output" } },
    ],
  });
  const config = { hiddenSize: 512 };

  const oversizeChunk = planCommunicationBytes({
    graph, config, plan: { tp: 2, pp: 1 }, tokens: 512, phase: "prefill", chunked: true, chunkSize: 1024, includeGroups: true,
  });
  assert.equal(oversizeChunk.numChunks, 1);
  assert.equal(oversizeChunk.chunkTokens, 512);
  assert.equal(oversizeChunk.totalBytes, oversizeChunk.perChunkBytes);
  assert.equal(oversizeChunk.totalOps, oversizeChunk.perChunkOps);
  assert.deepEqual(oversizeChunk.byGroup, oversizeChunk.perChunkByGroup);

  const decode = planCommunicationBytes({
    graph, config, plan: { tp: 2, pp: 1 }, tokens: 1, phase: "decode", chunked: true, chunkSize: 512,
  });
  assert.equal(decode.numChunks, 1);
  assert.equal(decode.chunkTokens, 1);
  assert.equal(decode.totalBytes, decode.perChunkBytes);
  assert.equal(decode.totalOps, decode.perChunkOps);

  const tp1Pp3 = planCommunicationBytes({
    graph, config, plan: { tp: 1, pp: 3 }, tokens: 1024, phase: "prefill", chunked: true, chunkSize: 512,
  });
  assert.equal(tp1Pp3.numChunks, 2);
  assert.equal(tp1Pp3.nodeBytes, 0);
  assert.equal(tp1Pp3.nodeOps, 0);
  assert.equal(tp1Pp3.perChunkPpOps, 2);
  assert.equal(tp1Pp3.ppOps, 4);
  assert.equal(tp1Pp3.totalOps, 4);
});

test("EP dispatch/combine 使用节点声明载荷宽度，跳过诊断节点，且 Loop PP 统计执行序跨 stage 跳数", () => {
  const dispatchNode = {
    id: "layers.1.mlp.dispatch",
    input_shape: [-1, 1536],
    output_shape: [-1, 1536],
    attributes: { communication_role: "ep_dispatch" },
  };
  assert.equal(
    nodeCommunicationBytes(dispatchNode, { hiddenSize: 3072, expertsPerToken: 16 }, { tp: 8, ep: 8 }, { tokens: 1, batch: 1 }),
    1536 * 16 * 2,
  );
  const diagNode = {
    id: "checkpoint_gaps.o_proj",
    attributes: { communication_role: "tp_attention_output", execution_role: "diagnostic" },
  };
  assert.equal(nodeCommunicationBytes(diagNode, { hiddenSize: 3072 }, { tp: 8 }, { tokens: 1, batch: 1 }), 0);

  const loopGraph = {
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: [
      { id: "root", parent_id: null, order: 0, type: "model" },
      { id: "root.0", parent_id: "root", order: 0, type: "layer-group", repeat: 2, attributes: { physical_range: "0..1" } },
      { id: "root.1", parent_id: "root", order: 1, type: "layer-group", repeat: 2, attributes: { physical_range: "2..3" } },
      { id: "root.2", parent_id: "root", order: 2, type: "layer-group", repeat: 2, attributes: { physical_range: "0..1" } },
      { id: "root.3", parent_id: "root", order: 3, type: "layer-group", repeat: 2, attributes: { physical_range: "2..3" } },
    ],
    edges: [],
  };
  assert.equal(pipelineStageHops({ graph: loopGraph, config: { layers: 4 }, pp: 1 }), 0);
  assert.equal(pipelineStageHops({ graph: loopGraph, config: { layers: 4 }, pp: 2 }), 3);
  const comm = planCommunicationBytes({ graph: loopGraph, config: { layers: 4, hiddenSize: 128 }, plan: { tp: 1, ep: 1, dp: 1, pp: 2 }, batch: 1, tokens: 1 });
  assert.equal(comm.ppOps, 3);
  assert.equal(comm.ppBytes, 3 * 128 * 2);
});
