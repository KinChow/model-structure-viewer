import assert from "node:assert/strict";
import test from "node:test";
import { loopDecoderNetwork } from "../loopDecoder.js";
import { indexShareFoldSuffix, resolveLayerIndexSource } from "../ranges.js";
import { normalizeConfig } from "../../config/normalize.js";
import { materializeStructureGraph } from "../../graph/materializeStructureGraph.js";
import { aggregateCost } from "../../../cost/aggregate.js";
import { graphWeightCapacity } from "../../../cost/memory.js";
import { planCommunicationBytes } from "../../../cost/comm.js";

function baseLoopNormalized(overrides = {}) {
  const { rawOverrides, ...normOverrides } = overrides;
  const raw = {
    model_type: "glm_moe_dsa",
    architectures: ["GlmLoopForCausalLM"],
    num_hidden_layers: 6,
    hidden_size: 256,
    intermediate_size: 512,
    moe_intermediate_size: 128,
    num_attention_heads: 4,
    num_key_value_heads: 4,
    head_dim: 64,
    qk_nope_head_dim: 48,
    qk_rope_head_dim: 16,
    v_head_dim: 64,
    q_lora_rank: 64,
    kv_lora_rank: 32,
    index_n_heads: 4,
    index_head_dim: 32,
    index_topk: 16,
    n_routed_experts: 4,
    num_experts_per_tok: 2,
    first_k_dense_replace: 1,
    vocab_size: 1024,
    loop_prelude_layers: 2,
    loop_layers: 2,
    loop_coda_layers: 2,
    loop_cycles: 2,
    loop_swa_window: 8,
    indexer_types: ["full", "shared", "full", "shared", "full", "shared"],
    ...rawOverrides,
  };
  return {
    ...normalizeConfig(raw),
    ...normOverrides,
  };
}

function toGraph(spec) {
  const toNode = (s) => ({
    id: s.id,
    name: s.name,
    type: s.kind === "operator" ? "operator" : s.type,
    repeat: s.repeat,
    attributes: s.kind === "operator" ? { class: s.name, operator_id: s.operatorId, ...s.attributes } : (s.attributes || {}),
    children: (s.children || []).map(toNode),
    input_shape: s.input_shape,
    output_shape: s.output_shape,
  });
  return materializeStructureGraph({ id: "model", name: "Model", type: "model", attributes: {}, children: [toNode(spec)] });
}

test("loopDecoderNetwork unrolls 1, 2, and 3 cycles with unique ids, single residency, and cross-cycle reuse", () => {
  for (const cycles of [1, 2, 3]) {
    const cfg = baseLoopNormalized({ loopCycles: cycles });
    const spec = loopDecoderNetwork("layers", cfg);
    const graph = toGraph(spec);
    const decoder = graph.nodes.find((n) => n.canonical_id === "layers");
    assert.equal(decoder.attributes.unique_physical_layers, 6);
    assert.equal(decoder.attributes.executed_layers, 2 + 2 * cycles + 2);
    assert.equal(decoder.attributes.loop_cycles, cycles);
    assert.equal(new Set(graph.nodes.map((n) => n.canonical_id)).size, graph.nodes.length);

    // Every cycle >= 1 layer-group shares physical weights (zero duplicate weight residency).
    const replayGroups = graph.nodes.filter((n) => n.type === "layer-group" && n.attributes.loop_cycle > 0);
    assert.equal(replayGroups.reduce((s, n) => s + (n.repeat || 1), 0), 2 * (cycles - 1));
    assert.ok(replayGroups.every((n) => n.attributes.weight_resident === false));
    assert.ok(replayGroups.every((n) => graph.nodes.some((src) => src.canonical_id === n.attributes.weight_source_path)));

    // Weight capacity must stay constant across cycles (weight-tied loop region).
    if (cycles === 1) {
      const cap1 = graphWeightCapacity(graph).elements;
      const cap2 = graphWeightCapacity(toGraph(loopDecoderNetwork("layers", baseLoopNormalized({ loopCycles: 2 })))).elements;
      // Cycle 2 adds one extra scalar loop_region_gate (hidden + 1 params), zero layer weight duplication.
      assert.equal(cap2 - cap1, cfg.hiddenSize + 1);
    }

    // Cost accounting completes with non-zero SFU on loop_region_gate and lse_merge (when cycles > 1).
    const cost = aggregateCost({ graph, config: cfg, phase: "decode", batch: 1, sequence: 16 });
    assert.equal(cost.computeComplete, true);
    const gate = cost.nodes.find((r) => r.node.id === "loop_region_gate_1_0");
    assert.equal(gate.actions.sfu, 2);
    assert.equal(gate.actions.bytes.actOut, cfg.hiddenSize * 2);
    if (cycles > 1) {
      const merge = cost.nodes.find((r) => r.node.id.endsWith(".bank_merge"));
      assert.ok(merge?.actions?.sfu > 0, "lse_merge must report positive SFU");
      assert.ok(merge?.actions?.vector > 0, "lse_merge must report positive vector ops");
      assert.ok(graph.edges.some((e) => e.relation === "kv-reuse"));
      assert.ok(graph.edges.some((e) => e.relation === "index-reuse"));
    }
  }
});

test("loopDecoderNetwork supports prelude=0, coda=0, default attention schedule, and non-index-share configs", () => {
  const cfg = baseLoopNormalized({
    rawOverrides: {
      num_hidden_layers: 4,
      loop_prelude_layers: 0,
      loop_layers: 4,
      loop_coda_layers: 0,
      loop_cycles: 2,
      loop_swa_window: 0,
      indexer_types: undefined,
    },
  });
  const spec = loopDecoderNetwork("layers", cfg);
  assert.equal(spec.attributes.executed_layers, 8);
  const graph = toGraph(spec);
  assert.equal(graph.nodes.some((n) => n.canonical_id.endsWith(".local_swa_attention")), false);
  // PP=2 across 4 physical layers executed twice: [0,1,0,1] -> 3 stage hops.
  const comm = planCommunicationBytes({ graph, config: cfg, plan: { tp: 1, ep: 1, dp: 1, pp: 2 }, batch: 1, tokens: 1, phase: "decode" });
  assert.equal(comm.ppOps, 3);
  assert.equal(comm.ppBytes, 3 * cfg.hiddenSize * 2);
});

test("loopDecoderNetwork rejects invalid loop geometry and non-integer cycle counts", () => {
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ layers: 0 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopCycles: 0 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopCycles: 1.5 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopCycles: -2 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopCycles: 65 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopPreludeLayers: -1 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({ loopCodaLayers: 1 })), RangeError);
  assert.throws(() => loopDecoderNetwork("layers", baseLoopNormalized({
    layers: 200, loopPreludeLayers: 0, loopLayers: 200, loopCodaLayers: 0, loopCycles: 25,
  })), RangeError);
});

test("loopDecoderNetwork falls back to default attention kind when no schedule is present, and range helpers resolve index sharing", () => {
  const uniformCfg = normalizeConfig({
    model_type: "llama",
    architectures: ["LlamaForCausalLM"],
    num_hidden_layers: 4,
    hidden_size: 128,
    intermediate_size: 256,
    num_attention_heads: 4,
    num_key_value_heads: 4,
    vocab_size: 512,
    loop_prelude_layers: 1,
    loop_layers: 2,
    loop_coda_layers: 1,
    loop_cycles: 2,
  });
  const spec = loopDecoderNetwork("layers", uniformCfg);
  assert.equal(spec.attributes.executed_layers, 6);

  const schedule = ["compute", "reuse", "compute", "compute"];
  assert.equal(indexShareFoldSuffix("qsa", 0, schedule, true), ":icompute:idxsource");
  assert.equal(indexShareFoldSuffix("qsa", 1, schedule, true), ":ireuse");
  assert.equal(indexShareFoldSuffix("mla", 0, schedule, true), "");

  const cfg = baseLoopNormalized();
  assert.equal(resolveLayerIndexSource(cfg, 0, { indexerSchedule: schedule, indexShare: true, loopCycle: 1 }), 0);
  assert.equal(resolveLayerIndexSource(cfg, 1, { indexerSchedule: schedule, indexShare: true, loopCycle: 1 }), 0);
  assert.equal(resolveLayerIndexSource(cfg, 1, { indexerSchedule: schedule, indexShare: false, loopCycle: 0 }), null);
});
