import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  dsv4CompressedAttentionCounts,
  gatedDeltaStateCounts,
  LINEAR_ATTENTION_CHUNK,
} from "../counts.js";
import { countsForNode } from "../extractor.js";
import { FORMULAS } from "../index.js";
import { buildStructureFromArtifacts } from "../../../buildStructure.js";
import { createModelArtifacts } from "../../../../model/modelArtifacts.js";
import { normalizeConfig } from "../../../config/normalize.js";
import { computeNodeCosts } from "../../../../cost/compute.js";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../../../../cost/nodeLens.js";
import { classifyRoofline } from "../../../../cost/roofline.js";
import { PUBLIC_CHIPS } from "../../../../cost/chips/public.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../../..");

test("gatedDeltaStateCounts scales prefill & decode linearly across independent requests and chunk boundaries", () => {
  const params = {
    bytesPerElement: 2,
    keyHeads: 4,
    valueHeads: 8,
    keyDim: 64,
    valueDim: 64,
    convKernelSize: 4,
  };
  for (const phase of ["prefill", "decode"]) {
    for (const sequence of [63, 64, 65, 128, 2048]) {
      for (const batch of [1, 2, 4]) {
        const result = gatedDeltaStateCounts({ ...params, phase, sequence, batch });
        // Independent per-request enumeration: sum over B equal-length requests.
        let expectedMac = 0;
        let expectedVector = 0;
        let expectedSfu = 0;
        let expectedActIn = 0;
        let expectedActOut = 0;
        const perSeqChunks = phase === "decode" ? 1 : Math.ceil(sequence / LINEAR_ATTENTION_CHUNK);
        const perSeqTokens = phase === "decode" ? 1 : sequence;
        const stateElems = params.valueHeads * params.valueDim * params.keyDim;
        const convElems = params.keyHeads * params.keyDim * 2 + params.valueHeads * params.valueDim;
        const perSeqStateBytes = (convElems * (params.convKernelSize - 1) + stateElems) * params.bytesPerElement;
        for (let r = 0; r < batch; r += 1) {
          expectedMac += perSeqTokens * 3 * stateElems;
          expectedVector += perSeqChunks * stateElems;
          expectedSfu += perSeqChunks * params.valueHeads * 3;
          expectedActIn += perSeqChunks * perSeqStateBytes;
          expectedActOut += perSeqChunks * perSeqStateBytes;
        }
        assert.equal(result.matrix, expectedMac, `${phase} S=${sequence} B=${batch} matrix`);
        assert.equal(result.vector, expectedVector, `${phase} S=${sequence} B=${batch} vector`);
        assert.equal(result.sfu, expectedSfu, `${phase} S=${sequence} B=${batch} sfu`);
        assert.equal(result.bytes.actIn, expectedActIn, `${phase} S=${sequence} B=${batch} actIn`);
        assert.equal(result.bytes.actOut, expectedActOut, `${phase} S=${sequence} B=${batch} actOut`);
      }
    }
  }
});

test("dsv4CompressedAttentionCounts scales compressed and window KV reads linearly with batch", () => {
  const params = {
    ratio: 128,
    slidingWindow: 128,
    heads: 16,
    headDim: 128,
    valueDim: 128,
    kvHeads: 1,
    bytesPerElement: 2,
  };
  for (const phase of ["prefill", "decode"]) {
    for (const sequence of [64, 128, 2048]) {
      const b1 = dsv4CompressedAttentionCounts({ ...params, phase, sequence, batch: 1 });
      for (const batch of [2, 4]) {
        const bn = dsv4CompressedAttentionCounts({ ...params, phase, sequence, batch });
        assert.equal(bn.matrix, b1.matrix * batch, `${phase} S=${sequence} B=${batch} matrix`);
        assert.equal(bn.bytes.kvRead, b1.bytes.kvRead * batch, `${phase} S=${sequence} B=${batch} kvRead`);
        assert.equal(bn.bytes.actIn, b1.bytes.actIn * batch, `${phase} S=${sequence} B=${batch} actIn`);
        assert.equal(bn.bytes.actOut, b1.bytes.actOut * batch, `${phase} S=${sequence} B=${batch} actOut`);
        assert.ok(bn.bytes.actIn >= bn.bytes.kvRead, "actIn includes kvRead");
      }
    }
  }
});

test("countsForNode dispatches linear_attention and linear_attention_gate with exact numerical expectations", () => {
  const env = {
    config: {
      hiddenSize: 64,
      linearKeyHeads: 2,
      linearValueHeads: 4,
      linearKeyDim: 8,
      linearValueDim: 8,
      linearConvKernelSize: 3,
    },
    options: { phase: "prefill", batch: 2, sequence: 4 },
  };
  // 1) linear_attention short_conv branch
  const conv = countsForNode(
    { id: "block.short_conv", type: "operator", attributes: { operator_id: "linear_attention" } },
    env,
  );
  assert.equal(conv.matrix, 8 * 64 * 3);
  assert.equal(conv.bytes.actIn, 8 * 64 * 2);

  // 2) linear_attention state update branch (generic outer product: keyHeads * valueHeads * keyDim * valueDim)
  const state = countsForNode(
    { id: "block.state_update", type: "operator", attributes: { operator_id: "linear_attention" } },
    env,
  );
  assert.equal(state.matrix, 8 * 2 * 4 * 8 * 8);
  // B=2, S=4 -> 2 chunks of 64 -> steps=2
  assert.equal(state.vector, 2 * 4 * 8 * 8);
  assert.equal(state.sfu, 2 * 4 * 3);

  // 3) linear_attention_gate head_wise and default hidden fallback
  const gateHead = countsForNode(
    {
      id: "layers.0.linear_attn.output_gate",
      type: "operator",
      output_shape: [-1, -1, 32],
      attributes: { operator_id: "linear_attention_gate", gate_granularity: "head_wise", gate_width: 4 },
    },
    env,
  );
  assert.equal(gateHead.matrix, 0);
  assert.equal(gateHead.vector, 8 * 32);
  assert.equal(gateHead.sfu, 8 * 4 * 2);

  const gateHidden = countsForNode(
    {
      id: "layers.0.linear_attn.output_gate",
      type: "operator",
      output_shape: [-1, -1, 64],
      attributes: { operator_id: "linear_attention_gate" },
    },
    env,
  );
  assert.equal(gateHidden.vector, 8 * 64);
  assert.equal(gateHidden.sfu, 8 * 64 * 2);

  // Verify all FORMULAS entries expose both fromNode and counts.
  const keys = Object.keys(FORMULAS);
  assert.ok(keys.length >= 62);
  for (const key of keys) {
    assert.equal(typeof FORMULAS[key].counts, "function", `${key} missing counts`);
    assert.equal(typeof FORMULAS[key].fromNode, "function", `${key} missing fromNode`);
  }
});

test("TF32 computeDtype survives nodeCostPerCard, aggregateNodeCosts, and nodeLens classification", () => {
  const config = JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, "models/baidu/ERNIE-5.5-Flash-Preview/config.json"), "utf8"),
  );
  const truth = JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, "models/baidu/ERNIE-5.5-Flash-Preview/header-truth.json"), "utf8"),
  );
  const structure = buildStructureFromArtifacts(createModelArtifacts({ config, checkpointTruth: truth }));
  const normalized = normalizeConfig(config);
  const machine = PUBLIC_CHIPS[0]; // A100 with tf32 peak_flops
  const nodeCosts = computeNodeCosts(structure.graph, normalized, { phase: "prefill", batch: 8, sequence: 2048 });
  const tf32Row = nodeCosts.find((row) => row.actions?.computeDtype === "tf32" && row.actions.matrix > 0);
  assert.ok(tf32Row, "ERNIE should have a TF32 mHC operator");

  const prepared = prepareNodeLensRows(structure, {
    phase: "prefill",
    batch: 8,
    sequence: 2048,
    config: normalized,
    plan: { tp: 1, pp: 1, ep: 1, dp: 1 },
    nodeCosts,
  });
  assert.equal(prepared.ok, true);
  const lens = classifyNodeLensForChip(prepared, machine);
  assert.equal(lens.ok, true);

  const expected = classifyRoofline(
    { actions: { ...tf32Row.actions, matrixTf32: tf32Row.actions.matrix } },
    machine,
  );
  const actual = lens.nodes[tf32Row.path];
  assert.ok(Math.abs(actual.times.matrix - expected.times.matrix) < 1e-12,
    `Expected TF32 matrix time ${expected.times.matrix}, got ${actual.times.matrix}`);
  // Also check parent / root preserved TF32 sub-bucket <= total matrix.
  const rootRow = prepared.rows[0];
  assert.ok(rootRow.actions.computeDtypes.tf32 > 0);
  assert.ok(rootRow.actions.computeDtypes.tf32 <= rootRow.actions.matrix);
});
