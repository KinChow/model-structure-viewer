import assert from "node:assert/strict";
import test from "node:test";
import { buildSkeleton } from "../skeleton.js";
import { bindTruthToGraph, skeletonTruthGraph, enrichGraphWithTruth } from "../graphTruth.js";

test("bindTruthToGraph binds checkpoint facts by canonical graph id", () => {
  const truthGraph = skeletonTruthGraph({
    id: "model",
    name: "Model",
    type: "module",
    params: 0,
    weight_shapes: {},
    children: [{
      id: "model.language_model.norm",
      name: "norm",
      type: "module",
      params: 8,
      weight_shapes: { weight: [8] },
      dtype: "BF16",
      tensor_names: ["model.language_model.norm.weight"],
      children: [],
    }],
  });
  const result = bindTruthToGraph({
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: [{ id: "root.0", canonical_id: "norm", module_id: "norm", parent_id: "root", name: "final norm", type: "operator", attributes: {} }],
    edges: [],
  }, truthGraph);
  assert.equal(result.graph.nodes[0].params, 8);
  assert.equal(result.graph.nodes[0].value_source, "checkpoint");
  assert.deepEqual(result.graph.nodes[0].tensor_names, ["model.language_model.norm.weight"]);
  assert.equal(result.diagnostics.graph_bound_tensors, 1);
});

test("bound checkpoint modules are not appended a second time as gaps", () => {
  const template = { version: 2, schema_version: 2, root_id: "root",
    nodes: [
      { id: "root", canonical_id: "root", parent_id: null, type: "model", attributes: {} },
      { id: "root.0", canonical_id: "norm", parent_id: "root", type: "operator", attributes: {} },
    ], edges: [] };
  const tensors = [
    { name: "model.language_model.norm.weight", dtype: "BF16", shape: [8] },
    { name: "model.language_model.extra.weight", dtype: "BF16", shape: [4, 8] },
  ];
  const { graph, diagnostics } = enrichGraphWithTruth(template, { tensors }, { hasBuilder: true });
  assert.equal(diagnostics.bound_tensors, 1);
  assert.deepEqual(diagnostics.template_gaps, ["model.language_model.extra"]);
  const bound = graph.nodes.filter(node => node.tensor_names?.includes(tensors[0].name));
  assert.equal(bound.length, 1, "graph layout ids must not be compared to skeleton canonical ids");
  assert.equal(graph.nodes.filter(node => node.tensor_names?.includes(tensors[1].name)).length, 1);
  assert.equal(graph.nodes.reduce((sum, node) => sum + (node.params || 0), 0), 40);
});

test("bindTruthToGraph aggregates truth_path_prefix without matching non-dot siblings", () => {
  const truthGraph = skeletonTruthGraph({
    id: "model",
    name: "Model",
    type: "module",
    params: 0,
    weight_shapes: {},
    children: [
      {
        id: "model.layers.0.mlp.experts",
        name: "experts",
        type: "module",
        params: 12,
        weight_shapes: { w1: [3, 4] },
        dtype: "BF16",
        tensor_names: ["model.layers.0.mlp.experts.w1"],
        children: [{
          id: "model.layers.0.mlp.experts.0",
          name: "0",
          type: "module",
          params: 8,
          weight_shapes: { w2: [2, 4] },
          dtype: "BF16",
          tensor_names: ["model.layers.0.mlp.experts.0.w2"],
          children: [],
        }],
      },
      {
        id: "model.layers.0.mlp.experts-extra",
        name: "experts-extra",
        type: "module",
        params: 16,
        weight_shapes: { weight: [4, 4] },
        dtype: "BF16",
        tensor_names: ["model.layers.0.mlp.experts-extra.weight"],
        children: [],
      },
      {
        id: "model.layers.0.mlp.experts_gate",
        name: "experts_gate",
        type: "module",
        params: 4,
        weight_shapes: { weight: [4] },
        dtype: "BF16",
        tensor_names: ["model.layers.0.mlp.experts_gate.weight"],
        children: [],
      },
    ],
  });
  const template = {
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: [
      {
        id: "root.0",
        canonical_id: "layers.0.mlp.experts",
        module_id: "layers.0.mlp.experts",
        parent_id: "root",
        name: "Routed Experts",
        type: "operator",
        attributes: { truth_path_prefix: "model.layers.0.mlp.experts" },
      },
      {
        id: "root.1",
        canonical_id: "layers.0.mlp.experts_gate",
        module_id: "layers.0.mlp.experts_gate",
        parent_id: "root",
        name: "Experts Gate",
        type: "operator",
        attributes: {},
      },
    ],
    edges: [],
  };
  const { graph, diagnostics } = bindTruthToGraph(template, truthGraph);
  const aggregated = graph.nodes.find((node) => node.id === "root.0");
  assert.equal(aggregated.params, 20);
  assert.equal(aggregated.attributes.truth_aggregate_count, 2);
  assert.deepEqual(aggregated.tensor_names, [
    "model.layers.0.mlp.experts.w1",
    "model.layers.0.mlp.experts.0.w2",
  ]);
  assert.equal(graph.nodes.find((node) => node.id === "root.1").params, 4);
  assert.deepEqual(diagnostics.graph_truth_gaps, ["model.layers.0.mlp.experts-extra"]);
});

test("bindTruthToGraph deduplicates folded truth_expanded nodes and marks representative descendants used", () => {
  const template = {
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "root", parent_id: null, type: "model", attributes: {} },
      {
        id: "root.0",
        canonical_id: "layers.0.mlp.experts",
        module_id: "layers.0.mlp.experts",
        parent_id: "root",
        type: "operator",
        attributes: { truth_path_prefix: "layers.0.mlp.experts" },
      },
    ],
    edges: [],
  };
  const tensors = [
    { name: "model.layers.0.mlp.experts.0.gate_proj.weight", dtype: "BF16", shape: [2, 4] },
    { name: "model.layers.0.mlp.experts.1.gate_proj.weight", dtype: "BF16", shape: [2, 4] },
    { name: "model.layers.0.mlp.experts.2.gate_proj.weight", dtype: "BF16", shape: [2, 4] },
  ];
  const { graph, diagnostics } = enrichGraphWithTruth(template, { tensors }, { hasBuilder: true });
  const experts = graph.nodes.find((node) => node.canonical_id === "layers.0.mlp.experts");
  assert.equal(experts.params, 24);
  assert.equal(experts.attributes.truth_aggregate_count, 1);
  assert.equal(experts.tensor_names.length, 3);
  assert.deepEqual(diagnostics.template_gaps, []);
  assert.equal(graph.nodes.some((node) => node.canonical_id === "checkpoint_gaps"), false);
  assert.equal(graph.nodes.reduce((sum, node) => sum + (node.params || 0), 0), 24);
});

test("bindTruthToGraph applies longest-first truthPathAliases for prefix and exact bindings", () => {
  const truthGraph = skeletonTruthGraph({
    id: "model",
    name: "Model",
    type: "module",
    params: 0,
    weight_shapes: {},
    children: [
      {
        id: "vision_tower.vision_model.encoder.layers.0.q_proj",
        name: "q_proj",
        type: "module",
        params: 16,
        weight_shapes: { weight: [4, 4] },
        dtype: "BF16",
        tensor_names: ["vision_tower.vision_model.encoder.layers.0.q_proj.weight"],
        children: [],
      },
      {
        id: "vision_tower.vision_model.pre_layrnorm",
        name: "pre_layrnorm",
        type: "module",
        params: 4,
        weight_shapes: { weight: [4] },
        dtype: "BF16",
        tensor_names: ["vision_tower.vision_model.pre_layrnorm.weight"],
        children: [],
      },
    ],
  });
  const template = {
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: [
      {
        id: "root.0",
        canonical_id: "vision_tower.layers.0",
        module_id: "vision_tower.layers.0",
        parent_id: "root",
        type: "operator",
        attributes: { truth_path_prefix: "vision_tower.layers.0" },
      },
      {
        id: "root.1",
        canonical_id: "vision_tower.pre_layrnorm",
        module_id: "vision_tower.pre_layrnorm",
        parent_id: "root",
        type: "operator",
        attributes: {},
      },
    ],
    edges: [],
  };
  const { graph, diagnostics } = bindTruthToGraph(template, truthGraph, {
    truthPathAliases: [
      { from: "vision_tower.vision_model", to: "vision_tower" },
      { from: "vision_tower.vision_model.encoder.layers", to: "vision_tower.layers" },
    ],
  });
  assert.equal(graph.nodes[0].params, 16);
  assert.equal(graph.nodes[1].params, 4);
  assert.deepEqual(diagnostics.graph_truth_gaps, []);
});
