import assert from "node:assert/strict";
import test from "node:test";
import { classifyRoofline } from "../../cost/roofline.js";
import { buildNodeLens } from "../lens.js";

const STRUCTURE = {
  extra_config: { hidden_size: 4, num_attention_heads: 1, num_hidden_layers: 1 },
  graph: {
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "model", type: "model", parent_id: null, order: 0, input_shape: [-1, -1, 4], output_shape: [-1, -1, 4] },
      {
        id: "root.0",
        canonical_id: "model.layers.0.self_attn.o_proj",
        type: "linear",
        parent_id: "root",
        order: 0,
        dtype: "BF16",
        weight_shapes: { weight: [4, 4] },
        input_shape: [-1, -1, 4],
        output_shape: [-1, -1, 4],
        attributes: {
          operator_id: "linear",
          communication_role: "tp_attention_output",
          weightMatrices: [{ class: "tp", out: 4, in: 4, split: "input" }],
        },
      },
    ],
  },
};

const CHIP = {
  memory_bandwidth: 100,
  peak_flops: { bf16: 1000 },
  interconnect: { intra_node: { bandwidth: 100 } },
};

test("roofline 按动作向量分类 bound（M11-P0-4 迁移到 actions 形状）", () => {
  const result = classifyRoofline({
    actions: { matrix: 10, vector: 0, sfu: 0, bytes: { weights: 100, actIn: 0, actOut: 0 } },
  }, CHIP);
  assert.equal(result.bound, "memory");
});

test("节点 lens 使用校验后的逐卡并行投影", () => {
  const result = buildNodeLens(STRUCTURE, CHIP, { phase: "decode", sequence: 8, plan: { tp: 2 } });
  assert.equal(result.ok, true);
  assert.ok(result.nodes["root.0"].times.comm > 0);
  // RowParallel：weights 32/2=16，actIn 8/2=4，actOut 8 不切 → 28
  assert.equal(result.nodes["root.0"].bytesMoved, 28);
  assert.equal(buildNodeLens(STRUCTURE, CHIP, { plan: { tp: 0 } }).ok, false);
});

test("节点 lens 缺结构时返回 catalog code 而非中文句子", () => {
  const result = buildNodeLens(null, null);
  assert.equal(result.ok, false);
  assert.deepEqual(result.errors, [{ code: "lens.missingInputs" }]);
});

test("叶子 VRAM 只按声明轴切一次；父 = Σ 子每卡权重 + 自身边界", () => {
  const result = buildNodeLens(STRUCTURE, CHIP, { phase: "decode", sequence: 8, plan: { tp: 2 } });
  const leaf = result.nodes["root.0"].metrics;
  const parent = result.nodes["root"].metrics;
  // RowParallel o_proj：权重 4×4×2B / TP2 = 16；decode 输入 /TP = 4，输出完整 = 8
  assert.equal(leaf.vramBytes, 28);
  assert.notEqual(leaf.vramBytes, 16);
  // 父无声明，激活不切；子树每卡权重 16 + 父边界 8+8
  assert.equal(parent.vramBytes, 32);
});

test("buildNodeLens keeps full-forward commBytes and scales commOps by numChunks for chunked prefill", () => {
  const unchunked = buildNodeLens(STRUCTURE, CHIP, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    plan: { tp: 2 },
    commLatencySeconds: 1e-3,
  });
  const chunked = buildNodeLens(STRUCTURE, CHIP, {
    phase: "prefill",
    batch: 1,
    sequence: 2048,
    chunked: true,
    chunkSize: 512,
    plan: { tp: 2 },
    commLatencySeconds: 1e-3,
  });

  assert.equal(unchunked.ok, true);
  assert.equal(chunked.ok, true);
  assert.equal(unchunked.numChunks, 1);
  assert.equal(chunked.numChunks, 4);
  assert.equal(chunked.chunkTokens, 512);

  assert.equal(chunked.nodes["root.0"].metrics.macs, unchunked.nodes["root.0"].metrics.macs);
  assert.equal(chunked.nodes["root.0"].metrics.computeSeconds, unchunked.nodes["root.0"].metrics.computeSeconds);
  assert.equal(chunked.nodes["root.0"].metrics.memorySeconds, unchunked.nodes["root.0"].metrics.memorySeconds);

  const commDiff = chunked.nodes["root.0"].times.comm - unchunked.nodes["root.0"].times.comm;
  assert.ok(Math.abs(commDiff - 3e-3) < 1e-12);
});

test("buildNodeLens ignores chunked option during decode phase", () => {
  const decode = buildNodeLens(STRUCTURE, CHIP, {
    phase: "decode",
    batch: 1,
    sequence: 2048,
    chunked: true,
    chunkSize: 512,
    plan: { tp: 2 },
    commLatencySeconds: 1e-3,
  });
  assert.equal(decode.ok, true);
  assert.equal(decode.numChunks, 1);
  assert.equal(decode.chunkTokens, 1);
});
