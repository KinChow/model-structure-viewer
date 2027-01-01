import assert from "node:assert/strict";
import test from "node:test";

import {
  readLocalSafetensorsHeaders,
  readSafetensorsHeaders,
  resolveLocalConfigContext,
} from "../safetensorsReader.js";

test("safetensorsReader covers local folder context edge cases, multiple configs, non-standard single files, and range errors", async () => {
  // Multiple config.json at same top depth -> explicit error
  const dupCfg = resolveLocalConfigContext([
    { name: "config.json", webkitRelativePath: "dir/config.json" },
    { name: "config.json", webkitRelativePath: "dir2/config.json" },
  ]);
  assert.match(dupCfg.error, /Multiple config\.json/);

  // No config.json, fallback to index.json directory
  const byIdx = resolveLocalConfigContext([
    { name: "model.safetensors.index.json", webkitRelativePath: "m/model.safetensors.index.json" },
  ]);
  assert.equal(byIdx.configDir, "m/");

  // No config/index, single common top-level folder
  const byFolder = resolveLocalConfigContext([
    { name: "model.safetensors", webkitRelativePath: "pkg/model.safetensors" },
  ]);
  assert.equal(byFolder.configDir, "pkg/");

  // Empty file list -> null
  assert.equal(await readLocalSafetensorsHeaders([]), null);

  // Explicit baseDir with no safetensors -> null
  assert.equal(await readLocalSafetensorsHeaders([new File(["{}"], "config.json")], { baseDir: "" }), null);

  // Multiple unindexed safetensors files -> ambiguous-shards; duplicate name -> duplicate-shards
  const multiUnindexed = await readLocalSafetensorsHeaders([
    new File([new Uint8Array(16)], "a.safetensors"),
    new File([new Uint8Array(16)], "b.safetensors"),
  ]);
  assert.equal(multiUnindexed.status, "unavailable");
  assert.equal(multiUnindexed.diagnostic.reason, "ambiguous-shards");

  const dupUnindexed = await readLocalSafetensorsHeaders([
    new File([new Uint8Array(16)], "model.safetensors"),
    new File([new Uint8Array(16)], "model.safetensors"),
  ]);
  assert.equal(dupUnindexed.status, "unavailable");
  assert.equal(dupUnindexed.diagnostic.reason, "duplicate-shards");

  // Non-canonical single safetensors file without index -> ambiguous-shards
  const nonCanonical = await readLocalSafetensorsHeaders([
    new File([new Uint8Array(16)], "shard-001.safetensors"),
  ]);
  assert.equal(nonCanonical.status, "unavailable");
  assert.equal(nonCanonical.diagnostic.reason, "ambiguous-shards");

  // Duplicate model.safetensors.index.json -> duplicate-index
  const dupIdx = await readLocalSafetensorsHeaders([
    new File(["{}"], "model.safetensors.index.json"),
    new File(["{}"], "model.safetensors.index.json"),
  ]);
  assert.equal(dupIdx.status, "unavailable");
  assert.equal(dupIdx.diagnostic.reason, "duplicate-index");

  // Corrupt local shard header (header length = 0, unsafe > MAX_SAFE_INTEGER, truncated JSON)
  const zeroLen = new Uint8Array(8);
  const zeroRes = await readLocalSafetensorsHeaders([new File([zeroLen], "model.safetensors")]);
  assert.equal(zeroRes.status, "unavailable");
  assert.equal(zeroRes.diagnostic.reason, "corrupt-shard-header");

  const hugeLen = new Uint8Array(8).fill(0xff);
  const hugeRes = await readLocalSafetensorsHeaders([new File([hugeLen], "model.safetensors")]);
  assert.equal(hugeRes.status, "unavailable");

  const truncHeader = new Uint8Array(12);
  new DataView(truncHeader.buffer).setBigUint64(0, 100n, true);
  const truncRes = await readLocalSafetensorsHeaders([new File([truncHeader], "model.safetensors")]);
  assert.equal(truncRes.status, "unavailable");

  // Remote readSafetensorsHeaders: body-less Response (arrayBuffer path) & truncated stream path & HTTP error
  await assert.rejects(
    () => readSafetensorsHeaders({
      modelId: "org/m",
      fetchImpl: async (url) => {
        if (String(url).endsWith("index.json")) return new Response(null, { status: 404 });
        return new Response(null, { status: 500 });
      },
    }),
    /HTTP 500/,
  );

  // Body-less mock response (uses res.arrayBuffer() branch) with truncated buffer
  await assert.rejects(
    () => readSafetensorsHeaders({
      modelId: "org/m",
      fetchImpl: async (url) => {
        if (String(url).endsWith("index.json")) return new Response(null, { status: 404 });
        return {
          ok: true,
          status: 206,
          body: null,
          headers: new Headers({ "content-range": "bytes 0-7/100" }),
          async arrayBuffer() { return new Uint8Array(2).buffer; },
        };
      },
    }),
    /truncated/,
  );

  // Stream ending prematurely (done before length bytes)
  await assert.rejects(
    () => readSafetensorsHeaders({
      modelId: "org/m",
      fetchImpl: async (url) => {
        if (String(url).endsWith("index.json")) return new Response(null, { status: 404 });
        return new Response(new Uint8Array(3), { status: 206 });
      },
    }),
    /truncated/,
  );
});
