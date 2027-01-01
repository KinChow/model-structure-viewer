import assert from "node:assert/strict";
import test from "node:test";

import { buildLayoutProjection } from "../layoutProjection.js";
import {
  declaredClassDivisor,
  declaredWeightBytesPerCard,
  declaredWeightElements,
  expertShardDivisor,
} from "../../cost/sharding.js";

test("buildLayoutProjection covers linear vs laned top-level flow, auxiliary lanes, and descendant inheritance", () => {
  const graph = {
    version: 2,
    nodes: [
      { id: "root", type: "model" },
      { id: "root.0", type: "embedding" },
      { id: "root.1", type: "vision_encoder" },
      { id: "root.2", type: "decoder" },
      { id: "root.2.0", type: "layer" },
      { id: "root.2.0.0", type: "attention" },
      { id: "root.3", type: "mtp" },
      { id: "root.4", type: "dspark" },
    ],
  };

  const laned = buildLayoutProjection(graph, { topLevelFlow: "lanes" });
  assert.equal(laned.laneByPath.get("root.0"), "input");
  assert.equal(laned.laneByPath.get("root.1"), "input");
  assert.equal(laned.laneByPath.get("root.2"), "main");
  assert.equal(laned.laneByPath.get("root.2.0.0"), "main");
  assert.equal(laned.laneByPath.get("root.3"), "auxiliary");
  assert.equal(laned.laneByPath.get("root.4"), "auxiliary");

  const linear = buildLayoutProjection(graph, { topLevelFlow: "linear" });
  const rootChildren = linear.layoutChildrenByParent.get("root");
  assert.ok(rootChildren.indexOf("root.2") < rootChildren.indexOf("root.3"));
  assert.equal(linear.layoutParentByPath.get("root.0"), "root");
});

test("sharding helpers cover all classes, DP-attention replication rules, shared groups, and empty/zero groups", () => {
  assert.equal(declaredWeightElements(null), 0);
  assert.equal(declaredWeightElements([{ shared: true, out: 4, in: 4 }, { out: 2, in: 3 }]), 6);

  assert.equal(expertShardDivisor({ tp: 2, dp: 2, ep: 1 }).divisor, 4);
  assert.equal(expertShardDivisor({ tp: 2, dp: 2, ep: 4, moeTp: 2, moeEp: 2 }).divisor, 4);
  assert.equal(expertShardDivisor({ TP: 4, DP: 1, EP: 1 }).divisor, 4);

  assert.equal(declaredClassDivisor("vocab", { tp: 4, vocabParallel: false }), 1);
  assert.equal(declaredClassDivisor("vocab", { tp: 4, vocabParallel: true }), 4);
  assert.equal(declaredClassDivisor("replicated", { tp: 4 }), 1);
  assert.equal(declaredClassDivisor("unknown_class", { tp: 4 }), 1);

  // DP attention: attention leaf replicated, MLP leaf still divided by TP
  assert.equal(declaredClassDivisor("tp", { tp: 4, attnMode: "dp" }, { attributes: { communication_role: "tp_attention_output" } }), 1);
  assert.equal(declaredClassDivisor("tp", { tp: 4, attnMode: "dp" }, { attributes: { communication_role: "tp_mlp_output" } }), 4);
  assert.equal(declaredClassDivisor("tp", { tp: 4, attnMode: "dp" }, { id: "layers.0.self_attn.q_proj" }), 1);
  assert.equal(declaredClassDivisor("tp", { tp: 4, attnMode: "dp" }, { id: "layers.0.mlp.gate_proj" }), 4);
  assert.equal(declaredClassDivisor("tp", { tp: 4, attnMode: "dp" }, { id: "" }), 4);

  assert.deepEqual(declaredWeightBytesPerCard(100, []), { bytes: 100, axis: "replicated", divisor: 1 });
  assert.deepEqual(declaredWeightBytesPerCard(100, [{ class: "tp", out: 0, in: 4 }]), { bytes: 100, axis: "replicated", divisor: 1 });
});
