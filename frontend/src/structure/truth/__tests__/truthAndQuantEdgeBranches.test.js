import assert from "node:assert/strict";
import test from "node:test";

import { assessCheckpointCompleteness } from "../assessCheckpointCompleteness.js";
import {
  collectCompressedTensorGroups,
  isExcludedByQuant,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
  quantizationConfigOf,
  resolveCompressedTensorGroup,
} from "../../../shared/quantization.js";
import {
  graphAncestors,
  graphCollapsiblePaths,
  graphIncidentEdges,
  graphIsDescendant,
  graphNodeAt,
  graphParentId,
  graphRoot,
  graphShallowChildren,
  graphShallowNode,
  graphShallowNodeWithChildren,
  graphSupportsForwardAnalysis,
  graphTopLevelAncestor,
  graphViewNode,
  isCheckpointSkeletonGraph,
  isIncompleteConfigGraph,
  isUnsupportedArchitectureGraph,
} from "../../graph/selectors.js";
import { fetchCheckpointTruth } from "../../../model/checkpointTruth.js";

test("assessCheckpointCompleteness: provenance, version binding, bit-packed vs scalar, conflicts, and diagnostic skips", () => {
  // No truth
  const none = assessCheckpointCompleteness({});
  assert.equal(none.evidenceKind, "none");
  assert.equal(none.capacityUsable, true);

  // Build a graph with diagnostic, non-resident, optional mtp, vision, embed, lm_head, and layer-group
  const graph = {
    root_id: "root",
    nodes: [
      { id: "root", canonical_id: "root", parent_id: null, type: "model" },
      { id: "root.diag", canonical_id: "root.diag", parent_id: "root", type: "checkpoint-gaps" },
      { id: "root.norez", canonical_id: "root.norez", parent_id: "root", type: "op", attributes: { weight_resident: false } },
      { id: "root.nocm", canonical_id: "root.nocm", parent_id: "root", type: "op", attributes: { checkpoint_module: false } },
      { id: "root.mtp", canonical_id: "mtp.layer", parent_id: "root", type: "layer" },
      {
        id: "root.embed", canonical_id: "model.embed_tokens", parent_id: "root", type: "embedding",
        value_source: "checkpoint", params: 10,
        attributes: { weightMatrices: [{ shape: [1000, 64] }] },
      },
      {
        id: "root.vision", canonical_id: "visual.patch_embed", parent_id: "root", type: "linear",
        value_source: "checkpoint", params: 64,
        attributes: { weightMatrices: [{ in: 8, out: 8, count: 1, matrices: 1 }] },
      },
      {
        id: "root.layers", canonical_id: "model.layers", parent_id: "root", type: "layer-group", repeat: 2,
        attributes: { range: "0..1" },
      },
      {
        id: "root.layers.attn", canonical_id: "model.layers.0.self_attn.q_proj", parent_id: "root.layers", type: "linear",
        value_source: "checkpoint",
        attributes: { weightMatrices: [{ in: 64, out: 64 }] },
      },
      {
        id: "root.layers.ffn", canonical_id: "model.layers.0.mlp.gate_proj", parent_id: "root.layers", type: "linear",
        value_source: "checkpoint",
        attributes: { weightMatrices: [{ in: 64, out: 128 }] },
      },
      {
        id: "root.head", canonical_id: "lm_head", parent_id: "root", type: "linear",
        value_source: "checkpoint", params: 0,
        attributes: { weightMatrices: [{ in: 64, out: 1000 }] },
      },
    ],
  };
  const normalized = { vocabSize: 1000, hiddenSize: 64, layers: 2, hasVision: true, tieWordEmbeddings: false };

  // Shape conflict on embedding (10 vs 64000) & empty lm_head (0) + unknown dtype + revision mismatch
  const conflictRes = assessCheckpointCompleteness({
    graph,
    normalized,
    truth: {
      storageBytes: 100000,
      parameterTotal: 200000,
      tensors: [
        "model.embed_tokens.weight",
        { name: "mtp.layer.weight", shape: [64, 64] },
        { name: "alias_prefix.layers.0.self_attn.q_proj.weight", shape: [64, 64] },
        { name: "alias_prefix.layers.0.mlp.gate_proj.weight", shape: [128, 64] },
        { name: "alias_prefix.layers.1.self_attn.q_proj.weight", shape: [64, 64] },
        { name: "alias_prefix.layers.1.mlp.gate_proj.weight", shape: [128, 64] },
        { name: "model.layers.99.self_attn.q_proj.weight", shape: [64, 64] },
        { name: "", shape: [-1] },
      ],
      diagnostic: { dtypeVerified: false, offsetsVerified: true },
    },
    truthPathAliases: [{ from: "alias_prefix", to: "model" }],
    truthEndpoint: "huggingface",
    configCommit: "a".repeat(40),
    truthCommit: "b".repeat(40),
  });
  assert.equal(conflictRes.provenance, "remote-safetensors");
  assert.equal(conflictRes.versionBound, false);
  assert.equal(conflictRes.structuralMatch, "conflict");
  assert.equal(conflictRes.reason, "unknown-dtype");
  assert.equal(conflictRes.capacityUsable, false);

  // Skeleton evidence with !canCheckStructure (hasBuilder=false) & non-40-char commit mismatch
  const skelNoBuilder = assessCheckpointCompleteness({
    graph,
    normalized,
    hasBuilder: false,
    truth: { skeleton: { children: [] }, storageBytes: 1000, diagnostic: { capacityUsable: false } },
    sourceKind: "inline",
    configCommit: "v1",
    truthCommit: "v2",
  });
  assert.equal(skelNoBuilder.provenance, "inline-skeleton");
  assert.equal(skelNoBuilder.structuralMatch, "not-applicable");
  assert.equal(skelNoBuilder.reason, "unverified-offsets");

  // Bit-packed GPTQ / AWQ / FP4 / compressed-tensors <8-bit / I32 parameterCount detection
  const gptqSummary = assessCheckpointCompleteness({
    graph,
    normalized: { ...normalized, quantization_config: { quant_method: "gptq", bits: 4 } },
    truth: { storageBytes: 500000, parameterTotal: 100000, parameterCount: { I32: 50000 }, method: "header-truth" },
    truthEndpoint: "built-in",
  });
  assert.equal(gptqSummary.provenance, "builtin-manifest");
  assert.equal(gptqSummary.capacityUsable, true);

  // Magnitude conflict on summary-only: storage-bytes-too-small, parameter-total-too-small, logical-parameters-incomplete
  const tinyBytes = assessCheckpointCompleteness({
    graph,
    normalized,
    truth: { storageBytes: 100, parameterTotal: 500000, method: "header-truth" },
    truthEndpoint: "built-in",
  });
  assert.equal(tinyBytes.reason, "summary-size-mismatch");

  const tinyParams = assessCheckpointCompleteness({
    graph,
    normalized,
    truth: { storageBytes: 500000, parameterTotal: 100, method: "header-truth" },
    truthEndpoint: "built-in",
  });
  assert.equal(tinyParams.reason, "summary-size-mismatch");

  const tinyLogical = assessCheckpointCompleteness({
    graph,
    normalized,
    truth: { storageBytes: 500000, parameterTotal: 500000, logicalParameterTotal: 10000, method: "header-truth" },
    truthEndpoint: "built-in",
  });
  assert.equal(tinyLogical.reason, "summary-size-mismatch");

  // Unverified summary without trusted provenance
  const unverifiedSum = assessCheckpointCompleteness({
    graph,
    normalized,
    truth: { storageBytes: 500000, parameterTotal: 500000 },
  });
  assert.equal(unverifiedSum.structuralMatch, "unverified-summary");
  assert.equal(unverifiedSum.provenance, "inline-summary");

  // Local safetensors provenance + missingGroups
  const missingGrp = assessCheckpointCompleteness({
    graph: {
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === "root.vision" ? { ...n, value_source: "config" } : n.id === "root.embed" ? { ...n, params: 64000 } : n.id === "root.head" ? { ...n, params: 64000 } : n)),
    },
    normalized,
    sourceKind: "local directory",
    truth: {
      storageBytes: 500000,
      parameterTotal: 500000,
      tensors: [{ name: "model.embed_tokens.weight", shape: [1000, 64] }],
    },
    truthDiagnostics: { strategy: "template+truth" },
  });
  assert.equal(missingGrp.provenance, "local-safetensors");
  assert.ok(missingGrp.missingGroups.includes("vision"));
  assert.equal(missingGrp.strategy, "template+truth");
});

test("quantization.js: compressed-tensors fused gate_up conflicts, packed decoding, NVFP4, scale-only E8M0, and edge inputs", () => {
  assert.equal(quantizationConfigOf({ raw: { text_config: { quantization_config: { quant_method: "fp8" } } } }).quant_method, "fp8");
  assert.equal(quantizationConfigOf(null), null);

  // Wildcard simplification edge cases: alternation |, char class [], escaped \\.*
  const altQuant = {
    quant_method: "compressed-tensors",
    ignore: [
      "re:.*(a|b).*",
      "re:.*[a-z]+\\.proj.*",
      "re:foo\\.*",
      "re:.*?lazy",
      "exact_leaf",
    ],
    config_groups: {
      g0: { targets: ["Linear"], weights: { num_bits: 4, type: "int", group_size: 128 } },
    },
  };
  assert.equal(isExcludedByQuant("x.a.y", altQuant), true);
  assert.equal(isExcludedByQuant("x.abc.proj", altQuant), true);
  assert.equal(isExcludedByQuant("exact_leaf", altQuant), true);
  assert.equal(isExcludedByQuant("xyz_other", altQuant), false);
  assert.equal(isExcludedByQuant("", altQuant), false);

  // Fused gate_up_proj: one half ignored & other matched -> conflict
  const halfIgnored = {
    quant_method: "compressed-tensors",
    ignore: ["re:.*gate_proj"],
    config_groups: { g0: { targets: ["Linear"], weights: { num_bits: 4, type: "int", group_size: 128 } } },
  };
  assert.equal(resolveCompressedTensorGroup("model.layers.0.mlp.experts.gate_up_proj", halfIgnored).status, "conflict");
  // Empty groups with ignore
  const emptyGroups = { quant_method: "compressed-tensors", ignore: ["lm_head"], config_groups: {} };
  assert.equal(resolveCompressedTensorGroup("lm_head", emptyGroups).status, "ignored");
  assert.equal(resolveCompressedTensorGroup("other", emptyGroups).status, "unmatched");
  assert.equal(collectCompressedTensorGroups(null).length, 0);

  // logicalElementsFromHeader: mixed precision returns null, unsupported method returns null, GPTQ & compressed-tensors I32/I8/U8/E8M0
  assert.equal(logicalElementsFromHeader({ parameterCount: { BF16: 100 } }, { quant_method: "unknown_scheme" }), null);
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 100 } }, { quant_method: "compressed-tensors", format: "mixed-precision" }), null);
  assert.ok(logicalElementsFromHeader({ parameterCount: { I32: 100, F16: 10, F8_E8M0: 5, U8: 2, BF16: 50 } }, { quant_method: "gptq", bits: 4 }) > 0);
  assert.ok(logicalElementsFromHeader({ parameterCount: { I8: 100, I32: 100, BF16: 10 } }, {
    quant_method: "compressed-tensors",
    config_groups: { g0: { targets: ["Linear"], weights: { num_bits: 4, type: "int", group_size: 128 } } },
  }) > 0);

  // logicalParameterSummaryFromTensors: no-quant with E8M0 scale-only tensor, GPTQ, compressed-tensors packed & custom *_packed, NVFP4
  const noQuantScale = logicalParameterSummaryFromTensors([
    { name: "w", dtype: "BF16", shape: [10, 10] },
    { name: "s", dtype: "F8_E8M0", shape: [10] },
    { name: "bad", dtype: "BF16", shape: [-1] },
  ], null);
  assert.equal(noQuantScale.total, 100);
  assert.equal(logicalParameterSummaryFromTensors([{ name: "w", dtype: "BF16", shape: [10] }], null), null);

  const gptqTensors = logicalParameterSummaryFromTensors([
    { name: "l.qweight", dtype: "I32", shape: [8, 8] },
    { name: "l.qzeros", dtype: "I32", shape: [8, 1] },
    { name: "l.g_idx", dtype: "I32", shape: [8] },
    { name: "l.scales", dtype: "F16", shape: [8, 1] },
    { name: "l.norm.weight", dtype: "BF16", shape: [8] },
  ], { quant_method: "gptq", bits: 4 });
  assert.equal(gptqTensors.total, 64 * 8 + 8);

  const ctQuant = {
    quant_method: "compressed-tensors",
    config_groups: { g0: { targets: ["Linear"], weights: { num_bits: 4, type: "int", group_size: 32 } } },
  };
  const ctTensors = logicalParameterSummaryFromTensors([
    { name: "l.weight_packed", dtype: "I32", shape: [4, 4] },
    { name: "l.weight_scale", dtype: "F16", shape: [4, 1] },
    { name: "l.weight_shape", dtype: "I64", shape: [2] },
    { name: "l.weight_zero_point", dtype: "I32", shape: [4] },
    { name: "e.w1_packed", dtype: "U8", shape: [4, 4] },
    { name: "e.w1_scale", dtype: "F8_E8M0", shape: [4] },
    { name: "e.w1_shape", dtype: "I64", shape: [2] },
    { name: "e.w1_zero_point", dtype: "U8", shape: [4] },
    { name: "norm.weight", dtype: "BF16", shape: [8] },
  ], ctQuant);
  assert.equal(ctTensors.total, 16 * 8 + 16 * 2 + 8);

  const nvfp4 = logicalParameterSummaryFromTensors([
    { name: "e.weight_packed", dtype: "U8", shape: [8, 8] },
    { name: "e.weight_scale", dtype: "F8_E4M3", shape: [8, 1] },
    { name: "e.weight_global_scale", dtype: "F32", shape: [1] },
    { name: "e.input_global_scale", dtype: "F32", shape: [1] },
  ], { quant_method: "mxfp8", moe_quant_algo: "NVFP4" });
  assert.equal(nvfp4.total, 128);
  assert.equal(logicalParameterTotalFromHeader({ parameterCount: { BF16: 100 } }, null), null);
  assert.ok(logicalParameterTotalFromHeader({ parameterCount: { I32: 100, F16: 10 } }, { quant_method: "gptq", bits: 4 }) > 0);
});

test("graph/selectors.js: edge cases for empty/missing graphs, cycles, incident edges, shallow & view helpers", () => {
  assert.equal(graphNodeAt(null, "a"), null);
  assert.equal(graphNodeAt({ nodes: [] }, ""), null);
  assert.equal(graphParentId(null, "a"), null);
  assert.deepEqual(graphAncestors(null, "a"), []);
  assert.equal(graphTopLevelAncestor(null, "a"), null);
  assert.equal(graphIsDescendant(null, "", "a"), false);
  assert.equal(graphIsDescendant(null, "a", "a"), true);
  assert.equal(graphIsDescendant({}, "a", "b"), false);
  assert.deepEqual(graphIncidentEdges(null, ""), []);
  assert.equal(graphShallowNode(null, "a"), null);
  assert.equal(graphShallowNodeWithChildren(null, "a"), null);
  assert.equal(graphViewNode(null, "a"), null);
  assert.equal(graphRoot(null), null);

  const g = {
    nodes: [
      { id: "r", parent_id: null, order: 0 },
      { id: "r.a", parent_id: "r", order: 2 },
      { id: "r.b", parent_id: "r", order: 1 },
      { id: "r.a.c", parent_id: "r.a" },
      { id: "cyc1", parent_id: "cyc2" },
      { id: "cyc2", parent_id: "cyc1" },
    ],
    edges: [
      { id: "e1", kind: "dataflow", source: "r.b", target: "r.a" },
      { id: "e2", kind: "hierarchy", source: "r", target: "r.a" },
      { id: "self", kind: "dataflow", source: "r.a", target: "r.a" },
      { id: "empty", kind: "dataflow", source: "", target: "" },
    ],
  };
  assert.equal(graphTopLevelAncestor(g, "r"), null);
  assert.equal(graphTopLevelAncestor(g, "r.a.c"), "r.a");
  assert.equal(graphTopLevelAncestor(g, "cyc1"), null);
  assert.equal(graphIsDescendant(g, "r.a.c", "r"), true);
  assert.equal(graphIsDescendant(g, "cyc1", "r"), false);
  assert.equal(graphAncestors(g, "r.a.c").length, 3);
  assert.equal(graphIncidentEdges(g, "r.a").length, 3);
  assert.equal(graphIncidentEdges(g, "r.a", { kind: "dataflow" }).length, 2);
  assert.ok(graphCollapsiblePaths(g).has("r"));
  assert.equal(graphShallowChildren(g, "r")[0].path, "r.b");
  assert.equal(graphShallowNodeWithChildren(g, "r").children.length, 2);
  assert.equal(graphViewNode(g, "r").children.length, 2);
  assert.equal(graphSupportsForwardAnalysis(g), true);
  assert.equal(isCheckpointSkeletonGraph({ root_id: "r", nodes: [{ id: "r", attributes: { structure_scope: "checkpoint-skeleton" } }] }), true);
  assert.equal(isUnsupportedArchitectureGraph({ root_id: "r", nodes: [{ id: "r", attributes: { structure_scope: "unsupported-architecture" } }] }), true);
  assert.equal(isIncompleteConfigGraph({ root_id: "r", nodes: [{ id: "r", attributes: { structure_scope: "incomplete-config" } }] }), true);
});

test("checkpointTruth.js: fetch failure, abort signal, and manual fallback error paths", async () => {
  const ac = new AbortController();
  ac.abort(new Error("aborted"));
  await assert.rejects(() => fetchCheckpointTruth({ modelId: "org/m", signal: ac.signal }));

  // Mock fetch that returns 404 for both Hub and manual fallback
  const failFetch = async () => ({
    ok: false,
    status: 404,
    headers: new Headers(),
    text: async () => "Not Found",
    json: async () => ({}),
    arrayBuffer: async () => new ArrayBuffer(0),
    clone() { return this; },
  });
  await assert.rejects(() => fetchCheckpointTruth({
    modelId: "org/missing",
    hubUrl: "https://example.invalid",
    fetchImpl: failFetch,
  }));
});
