import assert from "node:assert/strict";
import test from "node:test";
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

  // Full-forward compute and communication bytes stay in the exact same 2048-token scope.
  assert.equal(chunked.nodes["root.0"].metrics.macs, unchunked.nodes["root.0"].metrics.macs);
  assert.equal(chunked.nodes["root.0"].metrics.computeSeconds, unchunked.nodes["root.0"].metrics.computeSeconds);
  assert.equal(chunked.nodes["root.0"].metrics.memorySeconds, unchunked.nodes["root.0"].metrics.memorySeconds);

  // 4 chunks -> 3 extra collective rounds of 1ms = +3ms communication latency.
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
