// Run from frontend after vite build. Cold tab per model, warm round-trip
// comparisons. Heap samples only include the main JS isolate, not GPU memory.
import { chromium, expect } from "@playwright/test";
import { preview } from "vite";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import assert from "node:assert/strict";

const output = process.argv[2] ?? "../build/renderer-audit";
mkdirSync(output, { recursive: true });
const models = ["tencent/Hy4.1-flash-INT4", "zai-org/GLM-5.4", "moonshotai/Kimi-K3.1-Pro", "inclusionAI/Ling-3.3-flash"];
const server = await preview({ preview: { host: "127.0.0.1", port: 4391 } });
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch();
const records = [];
try {
  for (const model of models) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: "zh-CN" });
    const cdp = await page.context().newCDPSession(page);
    const errors = [];
    page.setDefaultTimeout(60000);
    page.on("pageerror", e => errors.push(String(e)));
    await page.route("**/*", r => {
      const target = new URL(r.request().url());
      if (target.origin === new URL(url).origin && !target.pathname.startsWith("/api/")) return r.continue();
      errors.push(target.href);
      return r.abort();
    });
    const click = name => page.getByRole("button", { name, exact: true }).click();
    const ready = async selector => {
      await (typeof selector === "string" ? page.locator(selector) : selector).first().waitFor();
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    };
    const record = async (renderer, cycle, start) => {
      const elapsedMs = Math.round(performance.now() - start);
      await cdp.send("HeapProfiler.collectGarbage");
      const { usedSize } = await cdp.send("Runtime.getHeapUsage");
      const { nodes } = await cdp.send("Memory.getDOMCounters");
      records.push({ model, renderer, cycle, elapsedMs, usedSize, nodes });
      if (cycle === 0) await page.screenshot({ path: join(output, model.split("/")[1] + "-" + renderer + ".png") });
      console.log(records.at(-1));
    };
    await page.goto(url);
    await page.getByLabel("model id").fill(model);
    await click("打开模型");
    const flow = '.react-flow-diagram[data-layout-ready="true"]';
    await ready(flow);
    await expect(page.locator(".detail-model-id")).toHaveText(model);
    for (let cycle = 0; cycle < 3; cycle++) {
      const start = performance.now();
      await click("Model Explorer β");
      await ready(page.frameLocator('.explorer-host[data-ready="true"] iframe').locator("canvas"));
      await record("Explorer", cycle, start);
      const back = performance.now();
      await click("React Flow");
      await ready(flow);
      assert.equal(page.frames().length, 1);
      await record("ReactFlow", cycle, back);
    }
    assert.deepEqual(errors, []);
    await page.close();
    writeFileSync(join(output, "measurements.json"), JSON.stringify(records, null, 2));
  }
} finally {
  await browser.close();
  server.httpServer.close();
}
