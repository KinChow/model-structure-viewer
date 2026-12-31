import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { useBuiltinModels } from "../useBuiltinModels.js";

test("useBuiltinModels loads valid catalog, distinguishes empty catalog, and surfaces parse/HTTP errors", async (t) => {
  let responder = async () => new Response(JSON.stringify({
    models: [{ model_id: "org/a", config_path: "org/a/config.json" }],
  }), { status: 200 });
  t.mock.method(globalThis, "fetch", async (...args) => responder(...args));

  const hook = mountHook(() => useBuiltinModels());
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(hook.result().models.length, 1);
  assert.equal(hook.result().models[0].modelId, "org/a");
  assert.equal(hook.result().error, null);
  assert.equal(hook.result().loading, false);

  // Valid empty catalog clears models with no error
  responder = async () => new Response(JSON.stringify({ models: [] }), { status: 200 });
  await hook.result().refresh();
  assert.deepEqual(hook.result().models, []);
  assert.equal(hook.result().error, null);

  // HTTP 200 HTML error page surfaces parse error instead of silent empty catalog
  responder = async () => new Response("<html>oops</html>", { status: 200 });
  await hook.result().refresh();
  assert.deepEqual(hook.result().models, []);
  assert.equal(hook.result().error?.code, "http.invalidJson");

  // Recovery clears previous error
  responder = async () => new Response(JSON.stringify({
    models: [{ model_id: "org/b", config_path: "org/b/config.json" }],
  }), { status: 200 });
  await hook.result().refresh();
  assert.equal(hook.result().models.length, 1);
  assert.equal(hook.result().error, null);

  hook.unmount();
});

test("useBuiltinModels ignores stale out-of-order refresh responses and late errors, and aborts on unmount", async (t) => {
  const pending = [];
  t.mock.method(globalThis, "fetch", (_url, opts = {}) => new Promise((resolve, reject) => {
    pending.push({ resolve, reject, signal: opts.signal });
  }));

  const hook = mountHook(() => useBuiltinModels());
  assert.equal(pending.length, 1);
  const initialReq = pending[0];

  // Trigger a second refresh before the first resolves: first must be aborted
  const p1 = hook.result().refresh();
  assert.equal(pending.length, 2);
  assert.equal(initialReq.signal.aborted, true);
  const firstRefreshReq = pending[1];

  const p2 = hook.result().refresh();
  assert.equal(pending.length, 3);
  assert.equal(firstRefreshReq.signal.aborted, true);
  const secondRefreshReq = pending[2];

  // Resolve the newest request first
  secondRefreshReq.resolve(new Response(JSON.stringify({
    models: [{ model_id: "org/new", config_path: "org/new/config.json" }],
  }), { status: 200 }));
  await p2;
  assert.deepEqual(hook.result().models.map((m) => m.modelId), ["org/new"]);
  assert.equal(hook.result().loading, false);
  assert.equal(hook.result().error, null);

  // Late resolution of an older request must NOT overwrite the newer list
  firstRefreshReq.resolve(new Response(JSON.stringify({
    models: [{ model_id: "org/old", config_path: "org/old/config.json" }],
  }), { status: 200 }));
  await p1;
  assert.deepEqual(hook.result().models.map((m) => m.modelId), ["org/new"]);
  assert.equal(hook.result().error, null);

  // Late rejection of an older request must NOT clobber newer state or set error
  initialReq.reject(new Error("stale network failure"));
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.deepEqual(hook.result().models.map((m) => m.modelId), ["org/new"]);
  assert.equal(hook.result().error, null);

  // Unmounting while a request is in flight aborts it and ignores late resolution
  const p3 = hook.result().refresh();
  const inFlightOnUnmount = pending[3];
  hook.unmount();
  assert.equal(inFlightOnUnmount.signal.aborted, true);
  inFlightOnUnmount.resolve(new Response(JSON.stringify({
    models: [{ model_id: "org/after-unmount", config_path: "org/after-unmount/config.json" }],
  }), { status: 200 }));
  await p3;
});
