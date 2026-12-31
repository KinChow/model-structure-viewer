import assert from "node:assert/strict";
import test from "node:test";
import { materializeStructureGraph } from "../../structure/graph/materializeStructureGraph.js";
import { aggregateCost, aggregateModelMemory } from "../aggregate.js";

// P7（步骤 7）：夹具 tree root 经 materializeStructureGraph 转 Graph IR。
const toGraph = (root) => materializeStructureGraph(root);

test("无 checkpoint 和节点权重时不编造闭式容量", () => {
  const result = aggregateCost({ graph: toGraph({ children: [] }), config: { hiddenSize: 4, vocabSize: 10, tieWordEmbeddings: true }});
  assert.equal(result.memory.weightBytes, 0);
  assert.equal(result.weightSource, "empty");
});

test("权重 what-if 只在显式指定时覆盖默认字节数", () => {
  const graph = toGraph({
    id: "embed",
    attributes: { weightMatrices: [{ class: "vocab", out: 10, in: 4, count: 1, matrices: 1 }] },
    children: []
  });
  const result = aggregateCost({ graph, config: {}, weightBytesPerParameter: 1});
  assert.equal(result.memory.weightBytes, 40);
  assert.equal(result.weightSource, "what-if");
});

test("量化配置进入图声明容量并明确标记来源", () => {
  const group = { class: "tp", out: 8, in: 4, count: 1, matrices: 1 };
  const graph = toGraph({
    id: "linear",
    type: "operator",
    attributes: { operator_id: "linear", weightMatrices: [group] },
    children: []
  });
  const result = aggregateCost({
    graph,
    config: {
      quantization_config: { quant_method: "gptq", bits: 4, group_size: 128 },
      quantizationBytesPerParameter: 0.5,
      quantizationMethod: "gptq"
    }
  });
  assert.equal(result.memory.weightBytes, 8 * 4 * 0.5 + 8 * 1 * (2 + 0.5));
  assert.equal(result.weightSource, "derived-quantized");
  assert.equal(result.assumptions.weightBytesPerParameter, 0.5);
});

test("deployment recommendation memory shares the Cost accounting entry point", () => {
  const graph = toGraph({
    id: "linear",
    type: "operator",
    attributes: { operator_id: "linear", weightMatrices: [{ class: "tp", out: 8, in: 4, count: 1, matrices: 1 }] },
    children: [],
  });
  const options = { graph, config: {}, parameterCount: { BF16: 32 }, sequence: 128, frameworkProfile: "neutral" };
  const cost = aggregateCost(options);
  const memory = aggregateModelMemory(options);
  assert.deepEqual(memory.memory, cost.memory);
  assert.equal(memory.weightSource, cost.weightSource);
});

test("logical parameter total is separate from packed storage count", () => {
  const graph = toGraph({
    id: "packed",
    type: "operator",
    attributes: { weightMatrices: [{ class: "tp", out: 4, in: 4, count: 1, matrices: 1 }] },
    children: [],
  });
  const result = aggregateCost({
    graph,
    config: {},
    parameterCount: { U8: 16 },
    logicalParameterTotal: 32,
    sequence: 1,
  });
  assert.equal(result.memory.weightBytes, 16);
  const logicalOverride = aggregateCost({
    graph,
    config: {},
    parameterCount: { U8: 16 },
    logicalParameterTotal: 32,
    weightBytesPerParameter: 2,
    sequence: 1,
  });
  assert.equal(logicalOverride.memory.weightBytes, 64);
});

test("weight ledger follows the graph snapshot and keeps checkpoint and what-if precedence", () => {
  const graph = toGraph({
    id: "linear",
    type: "operator",
    attributes: { weightMatrices: [{ class: "tp", out: 8, in: 4 }] },
  });
  const weight = (options = {}) => aggregateModelMemory({ graph, ...options }).memory.weightBytes;
  assert.equal(weight(), 64);
  assert.equal(weight({ parameterCount: { U8: 16 } }), 16);
  assert.equal(weight({ parameterCount: { U8: 16 }, logicalParameterTotal: 32, weightBytesPerParameter: 4 }), 128);
  graph.nodes = graph.nodes.map((node) => ({
    ...node, weight_shapes: { weight: [8, 4] }, dtype: "F8_E4M3",
  }));
  assert.equal(weight(), 32);
  assert.equal(weight({ weightBytesPerParameter: 4 }), 0);
});

test("non-available checkpointTruthStatus ignores partial checkpoint counts and falls back to derived weights", () => {
  const graph = toGraph({
    id: "linear",
    type: "operator",
    attributes: { weightMatrices: [{ class: "tp", out: 8, in: 4, count: 1, matrices: 1 }] },
    children: [],
  });
  for (const status of ["partial", "unavailable", "unverified", "empty"]) {
    const result = aggregateCost({
      graph,
      config: {},
      parameterCount: { F16: 10 },
      logicalParameterTotal: 10,
      checkpointTruthStatus: status,
      sequence: 1,
    });
    assert.equal(result.weightSource, "node");
    assert.equal(result.memory.weightBytes, 64);
  }
});
