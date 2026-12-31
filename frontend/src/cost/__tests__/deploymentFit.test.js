import assert from "node:assert/strict";
import test from "node:test";
import { evaluateDeploymentFit, projectPlan } from "../parallel.js";
import { materializeStructureGraph } from "../../structure/graph/materializeStructureGraph.js";

const toGraph = (root) => materializeStructureGraph(root);

function makeSampleGraph(weightElements = 100) {
  return toGraph({
    id: "model",
    children: [{
      id: "layers.0.q_proj",
      dtype: "BF16",
      weight_shapes: { weight: [weightElements, 1] },
      attributes: { weightMatrices: [{ class: "tp", out: weightElements, in: 1 }] },
      children: [],
    }],
  });
}

test("PD repro: Prefill TP2 on 1 GPU fails topology while Decode TP1 on 1 GPU fits regardless of active phase", () => {
  const graph = makeSampleGraph(100);
  const common = {
    mode: "pd",
    graph,
    weightBytes: 200,
    kvBytes: 40,
    config: { layers: 1, kvHeads: 4 },
    plans: {
      prefill: { tp: 2, pp: 1, ep: 1, dp: 1 },
      decode: { tp: 1, pp: 1, ep: 1, dp: 1 },
    },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 1,
    capacityBytes: 1000,
  };

  const prefillActive = evaluateDeploymentFit({ ...common, phase: "prefill" });
  const decodeActive = evaluateDeploymentFit({ ...common, phase: "decode" });

  for (const verdict of [prefillActive, decodeActive]) {
    assert.equal(verdict.mode, "pd");
    assert.equal(verdict.prefill.planValid, true);
    assert.equal(verdict.prefill.requiredGpus, 2);
    assert.equal(verdict.prefill.availableGpus, 1);
    assert.equal(verdict.prefill.memoryFit, true);
    assert.equal(verdict.prefill.topologyFit, false);
    assert.equal(verdict.prefill.deploymentFit, false);
    assert.deepEqual(verdict.prefill.reasons, ["insufficient-gpus"]);

    assert.equal(verdict.decode.planValid, true);
    assert.equal(verdict.decode.requiredGpus, 1);
    assert.equal(verdict.decode.availableGpus, 1);
    assert.equal(verdict.decode.memoryFit, true);
    assert.equal(verdict.decode.topologyFit, true);
    assert.equal(verdict.decode.deploymentFit, true);
    assert.deepEqual(verdict.decode.reasons, []);

    assert.equal(verdict.overall.deploymentFit, false);
    assert.equal(verdict.overall.topologyFit, false);
    assert.equal(verdict.overall.memoryFit, true);
    assert.equal(verdict.overall.planValid, true);
    assert.deepEqual(verdict.overall.reasons, ["insufficient-gpus"]);
  }

  assert.equal(prefillActive.active.deploymentFit, false);
  assert.equal(decodeActive.active.deploymentFit, true);
});

test("PD reversed case: Prefill fits and Decode fails topology", () => {
  const graph = makeSampleGraph(100);
  const verdict = evaluateDeploymentFit({
    mode: "pd",
    phase: "prefill",
    graph,
    weightBytes: 200,
    kvBytes: 40,
    config: { layers: 1, kvHeads: 4 },
    plans: {
      prefill: { tp: 1, pp: 1, dp: 1 },
      decode: { tp: 4, pp: 1, dp: 1 },
    },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 2,
    capacityBytes: 1000,
  });

  assert.equal(verdict.prefill.deploymentFit, true);
  assert.equal(verdict.decode.deploymentFit, false);
  assert.equal(verdict.decode.topologyFit, false);
  assert.deepEqual(verdict.decode.reasons, ["insufficient-gpus"]);
  assert.equal(verdict.overall.deploymentFit, false);
});

test("PD both sides OOM reports insufficient-memory", () => {
  const graph = makeSampleGraph(500);
  const verdict = evaluateDeploymentFit({
    mode: "pd",
    graph,
    weightBytes: 1000,
    kvBytes: 200,
    config: { layers: 1, kvHeads: 4 },
    plans: { prefill: { tp: 1 }, decode: { tp: 1 } },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 1,
    capacityBytes: 500,
  });

  assert.equal(verdict.prefill.topologyFit, true);
  assert.equal(verdict.prefill.memoryFit, false);
  assert.equal(verdict.prefill.deploymentFit, false);
  assert.deepEqual(verdict.prefill.reasons, ["insufficient-memory"]);
  assert.equal(verdict.decode.memoryFit, false);
  assert.equal(verdict.decode.deploymentFit, false);
  assert.equal(verdict.overall.deploymentFit, false);
  assert.deepEqual(verdict.overall.reasons, ["insufficient-memory"]);
});

test("unknown capacity: deploymentFit is null when topology fits, and false when topology fails", () => {
  const graph = makeSampleGraph(100);
  const base = {
    mode: "centralized",
    graph,
    weightBytes: 200,
    kvBytes: 40,
    config: { layers: 1, kvHeads: 4 },
    nodes: 1,
    gpusPerNode: 1,
    capacityBytes: 0,
  };

  const topoOk = evaluateDeploymentFit({ ...base, plan: { tp: 1 } });
  assert.equal(topoOk.planValid, true);
  assert.equal(topoOk.topologyFit, true);
  assert.equal(topoOk.memoryFit, null);
  assert.equal(topoOk.deploymentFit, null);
  assert.deepEqual(topoOk.reasons, ["unknown-capacity"]);

  const topoFail = evaluateDeploymentFit({ ...base, plan: { tp: 2 } });
  assert.equal(topoFail.planValid, true);
  assert.equal(topoFail.topologyFit, false);
  assert.equal(topoFail.memoryFit, null);
  assert.equal(topoFail.deploymentFit, false);
  assert.deepEqual(topoFail.reasons, ["insufficient-gpus", "unknown-capacity"]);

  const pdMixed = evaluateDeploymentFit({
    mode: "pd",
    graph,
    weightBytes: 200,
    config: { layers: 1, kvHeads: 4 },
    plans: { prefill: { tp: 1 }, decode: { tp: 1 } },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 1,
    prefillCapacityBytes: 1000,
    decodeCapacityBytes: 0,
  });
  assert.equal(pdMixed.prefill.deploymentFit, true);
  assert.equal(pdMixed.decode.deploymentFit, null);
  assert.equal(pdMixed.overall.deploymentFit, null);
});

test("invalid plan returns planValid=false, memoryFit=null, deploymentFit=false", () => {
  const graph = makeSampleGraph(100);
  const invalidCentral = evaluateDeploymentFit({
    mode: "centralized",
    graph,
    weightBytes: 200,
    config: { layers: 1, experts: 2 },
    plan: { tp: 1, ep: 4 },
    nodes: 1,
    gpusPerNode: 4,
    capacityBytes: 1000,
  });
  assert.equal(invalidCentral.planValid, false);
  assert.equal(invalidCentral.memoryFit, null);
  assert.equal(invalidCentral.topologyFit, true);
  assert.equal(invalidCentral.deploymentFit, false);
  assert.deepEqual(invalidCentral.reasons, ["invalid-plan"]);

  // One PD side invalid should still evaluate the other valid side independently.
  const pdPartialInvalid = evaluateDeploymentFit({
    mode: "pd",
    graph,
    weightBytes: 200,
    config: { layers: 1, experts: 2 },
    plans: { prefill: { tp: 1, ep: 4 }, decode: { tp: 1, ep: 1 } },
    nodes: { prefill: 1, decode: 1 },
    gpusPerNode: 1,
    capacityBytes: 1000,
  });
  assert.equal(pdPartialInvalid.prefill.planValid, false);
  assert.equal(pdPartialInvalid.prefill.deploymentFit, false);
  assert.equal(pdPartialInvalid.decode.planValid, true);
  assert.equal(pdPartialInvalid.decode.memoryFit, true);
  assert.equal(pdPartialInvalid.decode.deploymentFit, true);
  assert.equal(pdPartialInvalid.overall.deploymentFit, false);
});

test("centralized mode covers fit, OOM, and topology failure from precomputed projection", () => {
  const graph = makeSampleGraph(100);
  const projection = projectPlan({
    graph,
    weightBytes: 200,
    kvBytes: 40,
    config: { layers: 1, kvHeads: 4 },
    plan: { tp: 2, pp: 1, dp: 1 },
  });

  const fit = evaluateDeploymentFit({
    mode: "centralized",
    projection,
    plan: { tp: 2, pp: 1, dp: 1 },
    nodes: 1,
    gpusPerNode: 2,
    capacityBytes: 500,
  });
  assert.equal(fit.deploymentFit, true);
  assert.deepEqual(fit.reasons, []);

  const oom = evaluateDeploymentFit({
    mode: "centralized",
    projection,
    plan: { tp: 2, pp: 1, dp: 1 },
    nodes: 1,
    gpusPerNode: 2,
    capacityBytes: 100,
  });
  assert.equal(oom.deploymentFit, false);
  assert.equal(oom.memoryFit, false);
  assert.equal(oom.topologyFit, true);
  assert.deepEqual(oom.reasons, ["insufficient-memory"]);

  const badTopo = evaluateDeploymentFit({
    mode: "centralized",
    projection,
    plan: { tp: 2, pp: 1, dp: 1 },
    nodes: 1,
    gpusPerNode: 1,
    capacityBytes: 500,
  });
  assert.equal(badTopo.deploymentFit, false);
  assert.equal(badTopo.memoryFit, true);
  assert.equal(badTopo.topologyFit, false);
  assert.deepEqual(badTopo.reasons, ["insufficient-gpus"]);
});
