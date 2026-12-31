import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { useHfSearch } from "../useHfSearch.js";

test("useHfSearch executes search, ignores blank queries, and captures errors", async (t) => {
  let responder = async () => new Response(JSON.stringify([
    { id: "org/model-1", pipeline_tag: "text-generation", tags: ["llm"], downloads: 100, likes: 5 },
  ]), { status: 200 });
  t.mock.method(globalThis, "fetch", async (...args) => responder(...args));

  const hook = mountHook(() => useHfSearch("  Qwen  "));
  assert.equal(hook.result().query, "  Qwen  ");
  assert.deepEqual(hook.result().results, []);

  await hook.result().search();
  assert.equal(hook.result().loading, false);
  assert.equal(hook.result().error, "");
  assert.equal(hook.result().results.length, 1);
  assert.equal(hook.result().results[0].model_id, "org/model-1");

  // Blank query does not trigger a network request
  let fetchCalled = false;
  responder = async () => {
    fetchCalled = true;
    return new Response("[]", { status: 200 });
  };
  hook.result().setQuery("   ");
  await hook.result().search();
  assert.equal(fetchCalled, false);

  // Network/HTTP error populates error state and resets loading
  hook.result().setQuery("DeepSeek");
  responder = async () => new Response("error", { status: 503 });
  await hook.result().search();
  assert.equal(hook.result().loading, false);
  assert.equal(hook.result().error?.code, "model.searchFailed");

  hook.unmount();
});
