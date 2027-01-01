import assert from "node:assert/strict";
import test from "node:test";
import { CHECKPOINT_TRUTH_STATUS as status, createModelArtifacts, statusForTruth } from "../modelArtifacts.js";

test("no lookup, failed lookup and empty checkpoint have distinct statuses", () => {
  assert.equal(createModelArtifacts({ config: {} }).checkpointTruthStatus, status.NOT_REQUESTED);
  assert.equal(statusForTruth(null), status.UNAVAILABLE);
  assert.equal(statusForTruth({ tensors: [] }), status.EMPTY);
});

test("offline artifacts retain source metadata and accept each supported evidence form", () => {
  const sourceRef = { version: "v1" };
  for (const checkpointTruth of [{ tensors: [{}] }, { skeleton: {} }, { parameterTotal: 8 }]) {
    const artifact = createModelArtifacts({ config: {}, checkpointTruth, revision: "v1", sourceRef });
    assert.equal(artifact.checkpointTruthStatus, status.AVAILABLE);
    assert.equal(artifact.checkpointTruth, checkpointTruth);
    assert.equal(artifact.configRevision, "v1");
    assert.equal(artifact.sourceRef, sourceRef);
  }
});

test("incomplete evidence cannot become authoritative through a nonempty tensor list", () => {
  for (const state of [status.PARTIAL, status.UNVERIFIED, status.UNAVAILABLE]) {
    const diagnostic = { reason: "missing-shard" };
    const checkpointTruth = { tensors: [{}], status: state, diagnostic };
    const artifact = createModelArtifacts({ config: {}, checkpointTruth });
    assert.equal(artifact.checkpointTruthStatus, state);
    assert.equal(artifact.checkpointTruth, null);
    assert.equal(artifact.checkpointTruthDiagnostic, diagnostic);
  }
});

test("invalid inputs raise a structured issue without a translation runtime", () => {
  for (const config of [null, [], "invalid"]) {
    assert.throws(() => createModelArtifacts({ config }), { issue: { code: "model.invalidConfig" } });
  }
});
