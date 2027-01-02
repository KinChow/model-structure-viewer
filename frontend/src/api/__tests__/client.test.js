import assert from "node:assert/strict";
import test from "node:test";
import {
  fetchBuiltinCatalogApi,
  fetchBuiltinConfigApi,
  fetchBuiltinSkeletonTruthApi,
  fetchBuiltinSourceRefApi,
  requestJson,
} from "../client.js";

test("requestJson parses valid JSON and throws structured errors for HTTP, empty, and non-JSON responses", async (t) => {
  t.mock.method(globalThis, "fetch", async (path) => {
    if (path === "/ok") return new Response(JSON.stringify({ hello: "world" }), { status: 200 });
    if (path === "/html") return new Response("<html>oops</html>", { status: 200 });
    if (path === "/empty") return new Response("   ", { status: 200 });
    if (path === "/http-detail") return new Response(JSON.stringify({ detail: "not allowed" }), { status: 403 });
    if (path === "/http-obj-detail") return new Response(JSON.stringify({ detail: { reason: "bad" } }), { status: 422 });
    if (path === "/http-plain") return new Response("Server Error", { status: 500 });
    if (path === "/read-fail") {
      return { ok: true, status: 200, text: async () => { throw new Error("stream dropped"); } };
    }
    if (path === "/http-read-fail") {
      return { ok: false, status: 502, text: async () => { throw new Error("broken"); } };
    }
    return new Response("not found", { status: 404 });
  });

  assert.deepEqual(await requestJson("/ok"), { hello: "world" });

  await assert.rejects(
    () => requestJson("/html"),
    (err) => err.kind === "parse" && err.status === 200 && err.path === "/html" && err.issue?.code === "http.invalidJson",
  );
  await assert.rejects(
    () => requestJson("/empty"),
    (err) => err.kind === "parse" && err.issue?.code === "http.invalidJson",
  );
  await assert.rejects(
    () => requestJson("/read-fail"),
    (err) => err.kind === "parse" && err.issue?.code === "http.invalidJson",
  );
  await assert.rejects(
    () => requestJson("/http-detail"),
    (err) => err.kind === "http" && err.status === 403 && err.issue?.code === "http.detail" && err.issue.params.detail === "not allowed",
  );
  await assert.rejects(
    () => requestJson("/http-obj-detail"),
    (err) => err.kind === "http" && err.status === 422 && err.issue?.params?.detail === '{"reason":"bad"}',
  );
  await assert.rejects(
    () => requestJson("/http-plain"),
    (err) => err.kind === "http" && err.status === 500 && err.issue?.code === "http.status",
  );
  await assert.rejects(
    () => requestJson("/http-read-fail"),
    (err) => err.kind === "http" && err.status === 502 && err.issue?.code === "http.status",
  );
});

test("fetchBuiltinCatalogApi distinguishes valid empty catalog from HTML parse error, schema error, and HTTP failure", async (t) => {
  let responder;
  t.mock.method(globalThis, "fetch", async (...args) => responder(...args));

  // Valid empty catalog succeeds
  responder = async () => new Response(JSON.stringify({ models: [] }), { status: 200 });
  assert.deepEqual(await fetchBuiltinCatalogApi(), { models: [] });

  // HTTP 200 HTML page (e.g. SPA fallback) throws parse error instead of returning empty list
  responder = async () => new Response("<html>oops</html>", { status: 200 });
  await assert.rejects(
    () => fetchBuiltinCatalogApi(),
    (err) => err.kind === "parse" && err.issue?.code === "http.invalidJson",
  );

  // Valid JSON but wrong schema throws invalid-catalog error
  for (const invalid of [null, [], {}, { models: "not-array" }]) {
    responder = async () => new Response(JSON.stringify(invalid), { status: 200 });
    await assert.rejects(
      () => fetchBuiltinCatalogApi(),
      (err) => err.kind === "invalid-catalog" && err.issue?.code === "model.invalidCatalog",
    );
  }

  // HTTP 500 throws HTTP error
  responder = async () => new Response("fail", { status: 500 });
  await assert.rejects(
    () => fetchBuiltinCatalogApi(),
    (err) => err.kind === "http" && err.status === 500,
  );
});

test("fetchBuiltinConfigApi, fetchBuiltinSkeletonTruthApi, and fetchBuiltinSourceRefApi handle catalog lookup, sidecars, and missing entries", async (t) => {
  const catalog = {
    models: [
      {
        model_id: "org/demo",
        config_path: "org/demo/config.json",
        revision: "rev-1",
      },
      {
        model_id: "org/header-only",
        config_path: "org/header-only/config.json",
      },
    ],
  };

  t.mock.method(globalThis, "fetch", async (url) => {
    const target = String(url);
    if (target.endsWith("models/catalog.json")) {
      return new Response(JSON.stringify(catalog), { status: 200 });
    }
    if (target.endsWith("models/org/demo/config.json")) {
      return new Response(JSON.stringify({ model_type: "qwen3" }), { status: 200 });
    }
    if (target.endsWith("models/org/demo/skeleton-truth.json")) {
      return new Response(JSON.stringify({ skeleton: { name: "root" } }), { status: 200 });
    }
    if (target.endsWith("models/org/demo/source-ref.json")) {
      return new Response(JSON.stringify({ modules: [] }), { status: 200 });
    }
    if (target.endsWith("models/org/header-only/skeleton-truth.json")) {
      return new Response("<html>404 fallback</html>", { status: 200 });
    }
    if (target.endsWith("models/org/header-only/header-truth.json")) {
      return new Response(JSON.stringify({ parameterTotal: 42 }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  });

  const cfg = await fetchBuiltinConfigApi({ modelId: "org/demo" });
  assert.equal(cfg.model_id, "org/demo");
  assert.equal(cfg.revision, "rev-1");
  assert.deepEqual(cfg.config, { model_type: "qwen3" });

  await assert.rejects(
    () => fetchBuiltinConfigApi({ modelId: "org/missing" }),
    /Built-in model not found/,
  );

  const skeleton = await fetchBuiltinSkeletonTruthApi({ modelId: "org/demo" });
  assert.deepEqual(skeleton, { skeleton: { name: "root" } });

  // HTML SPA fallback on skeleton-truth.json falls through cleanly to header-truth.json
  const headerFallback = await fetchBuiltinSkeletonTruthApi({ modelId: "org/header-only" });
  assert.deepEqual(headerFallback, { parameterTotal: 42 });

  assert.equal(await fetchBuiltinSkeletonTruthApi({ modelId: "org/missing" }), null);
  assert.deepEqual(await fetchBuiltinSourceRefApi({ modelId: "org/demo" }), { modules: [] });
  assert.equal(await fetchBuiltinSourceRefApi({ modelId: "org/header-only" }), null);
  assert.equal(await fetchBuiltinSourceRefApi({ modelId: "" }), null);
});
