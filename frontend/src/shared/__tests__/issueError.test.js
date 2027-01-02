import assert from "node:assert/strict";
import test from "node:test";
import { issueError } from "../issueError.js";

test("issue errors preserve their code and optional parameters for later translation", () => {
  const failure = issueError("http.status", { status: 503 });
  assert.ok(failure instanceof Error);
  assert.equal(failure.message, "http.status");
  assert.deepEqual(failure.issue, { code: "http.status", params: { status: 503 } });
  assert.deepEqual(issueError("model.invalidConfig").issue, { code: "model.invalidConfig" });
});
