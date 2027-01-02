// From frontend: node audit/ui.mjs [vite-url]. Use a local Vite dev server so
// Chromium can identify original component module URLs. No production hooks.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { parse } from "@babel/parser";
import { chromium, expect } from "@playwright/test";
import { createServer } from "vite";

const server = process.argv[2] ? null : await createServer({ server: { host: "127.0.0.1", port: 4299 } });
await server?.listen();
const url = process.argv[2] || server.resolvedUrls.local[0];
const browser = await chromium.launch();
const errors = [];
const report = {};
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: "zh-CN" });
  page.on("pageerror", err => errors.push(err.message));
  await page.route("**/*", route => {
    const target = new URL(route.request().url());
    if (target.origin === new URL(url).origin && !target.pathname.startsWith("/api/")) return route.continue();
    errors.push(target.href);
    return route.abort();
  });
  const button = name => page.getByRole("button", { name, exact: true });
  const click = name => button(name).click();
  const flow = page.locator('.react-flow-diagram[data-layout-ready="true"]');
  page.setDefaultTimeout(45000);
  // Deliberately hold the first catalog response. A typed built-in ID must
  // never be dispatched as a remote request while classification is pending.
  let release;
  const catalogReady = new Promise(resolve => { release = resolve; });
  await page.route("**/models/catalog.json", async route => {
    await catalogReady;
    await route.fallback();
  });
  await page.coverage.startJSCoverage({ resetOnNavigation: false });
  await page.goto(url);
  await page.getByLabel("model id").fill("MiniMaxAI/MiniMax-M3");
  await expect(button("打开模型")).toBeDisabled();
  release();
  await click("打开模型");
  await flow.waitFor();
  await page.locator(".detail-cost-toggle > button").click();
  await click("展开配置");
  await expect(page.locator(".cost-config-grid").first()).toBeVisible();
  await page.locator(".detail-cost-toggle > button").click();
  for (const label of ["导出", "原始配置"]) {
    await click(label);
    await expect(page.locator(".export-panel textarea")).toBeVisible();
    await click(label);
  }
  await click("模型树");
  await page.locator(".model-tree button").filter({hasText:"Vision Tower"}).first().click();
  await click("模型树");
  await expect(page.locator(".detail-breadcrumb .current")).toHaveText("Vision Tower");
  assert.equal(page.frames().length, 1);
  await page.getByRole("button", { name: /Model Structure Viewer v/ }).click();
  await page.getByLabel("model id").fill("Qwen/Qwen3.5-122B-A10B");
  await click("打开模型");
  await flow.waitFor();
  // Verify desktop first-screen canvas intersection >= 70% at 1440x1000 and 1366x768.
  for (const [width, height] of [[1440, 1000], [1366, 768], [1440, 1000]]) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(150);
    const box = await flow.boundingBox();
    const clipped = Math.min(height, box.y + box.height) - Math.max(0, box.y);
    assert.ok(clipped / height >= 0.7, `Desktop ${width}x${height} canvas ratio ${(clipped / height * 100).toFixed(2)}% < 70%`);
  }
  await page.locator(".detail-cost-toggle > button").click();
  await click("展开配置");
  const machine = page.locator('.cost-summary [data-section="machine"]');
  await machine.locator(".cost-gpu-field select").first().selectOption("nvidia-a100-80gb-sxm");
  const parallel = page.locator('.cost-summary [data-section="parallelism"]');
  const field = name => parallel.locator("label").filter({ hasText: new RegExp("^" + name) }).locator("input").first();
  for (const [input, value] of [
    [machine.locator(".cost-config-grid > label > input").last(), "1"],
    [field("TP"), "1"], [field("EP"), "8"],
  ]) {
    await input.fill(value);
    await input.blur();
    await expect(input).toHaveValue(value);
  }
  await expect(parallel.locator("output")).toHaveText("1");
  await expect(page.locator(".detail-answer-bar")).toContainText("不适配");
  await expect(page.locator(".cost-metrics")).toContainText("Max context -");
  await expect(page.locator('[data-plan-infeasible="true"]')).toBeVisible();
  await expect(page.locator(".cost-stages")).toHaveAttribute("data-hypothetical", "true");
  await field("EP").fill("1");
  await field("EP").blur();
  // BF16 template with 125,086,351,088 resident parameters, one rank.
  await expect(page.locator(".cvb-legend .cvb-weights").locator("..")).toContainText("232.99 GiB");
  await expect(page.locator(".detail-answer-bar")).toContainText("不适配");
  await expect(page.locator(".cost-metrics")).toContainText("Max context 0");
  await expect(page.locator(".cost-stages")).toHaveAttribute("data-hypothetical", "false");
  // TP8 on 1 GPU: logically valid plan, topology insufficient -> Max context - & hypothetical stages.
  await field("TP").fill("8");
  await field("TP").blur();
  await expect(page.locator(".detail-answer-bar")).toContainText("不适配");
  await expect(page.locator(".cost-metrics")).toContainText("Max context -");
  await expect(page.locator('[data-plan-infeasible="true"]')).toBeVisible();
  await expect(page.locator(".cost-stages")).toHaveAttribute("data-hypothetical", "true");
  await page.evaluate(() => import("/audit/fallbacks.jsx").then(() => true));
  await expect(page.locator("#component-probe")).toContainText("Generate a model structure");
  await expect(page.locator("#component-probe")).toContainText("[1,3]");
  await expect(page.locator("#component-probe")).toContainText("groups");
  const entries = await page.coverage.stopJSCoverage();
  const misses = [];
  let jsxFunctionsTotal = 0;
  let jsxFunctionsHit = 0;
  let jsxBytesTotal = 0;
  let jsxBytesHit = 0;
  for (const file of readdirSync("src", { recursive: true }).filter(f => f.endsWith(".jsx"))) {
    const modules = entries.filter(e => new URL(e.url).pathname === "/src/" + file);
    const hits = new Set(modules.flatMap(m => m.functions.filter(f => f.ranges[0].count > 0).map(f => f.functionName)));
    let fileBytesTotal = 0;
    let fileBytesHit = 0;
    for (const mod of modules) {
      const fns = mod.functions.filter(f => f.functionName && !f.functionName.startsWith("$Refresh"));
      jsxFunctionsTotal += fns.length;
      jsxFunctionsHit += fns.filter(f => f.ranges.some(r => r.count > 0)).length;
      const len = mod.source?.length || 0;
      if (len > 0) {
        const mask = new Uint8Array(len);
        for (const fn of mod.functions) {
          for (const range of fn.ranges) {
            const start = Math.max(0, range.startOffset);
            const end = Math.min(len, range.endOffset);
            mask.fill(range.count > 0 ? 1 : 0, start, end);
          }
        }
        let hit = 0;
        for (let i = 0; i < len; i += 1) hit += mask[i];
        fileBytesTotal += len;
        fileBytesHit += hit;
      }
    }
    jsxBytesTotal += fileBytesTotal;
    jsxBytesHit += fileBytesHit;
    const body = parse(readFileSync("src/" + file, "utf8"), { sourceType: "module", plugins: ["jsx"] }).program.body;
    const names = body.filter(n => n.type.startsWith("Export") && n.declaration).map(n => {
      const d = n.declaration;
      return d.id?.name ?? d.name ?? d.arguments?.[0]?.name;
    });
    if (!modules.length) misses.push(file);
    for (const name of names) if (!hits.has(name)) misses.push(file + "#" + name);
    report[file] = {
      names,
      executed: names.filter(n => hits.has(n)),
      byteCoveragePct: fileBytesTotal ? +((100 * fileBytesHit) / fileBytesTotal).toFixed(1) : 100,
    };
  }
  const jsxFunctionCoveragePct = jsxFunctionsTotal ? +((100 * jsxFunctionsHit) / jsxFunctionsTotal).toFixed(2) : 100;
  const jsxByteCoveragePct = jsxBytesTotal ? +((100 * jsxBytesHit) / jsxBytesTotal).toFixed(2) : 100;
  const minJsxByteCoverage = Number(process.env.MSV_MIN_JSX_BYTES ?? 60);
  console.log(JSON.stringify({
    summary: {
      jsxFiles: Object.keys(report).length,
      jsxFunctionsHit,
      jsxFunctionsTotal,
      jsxFunctionCoveragePct,
      jsxBytesHit,
      jsxBytesTotal,
      jsxByteCoveragePct,
      minJsxByteCoverage,
    },
    report,
    misses,
    errors,
  }, null, 2));
  assert.deepEqual(errors, []);
  assert.deepEqual(misses, []);
  assert.ok(
    jsxByteCoveragePct >= minJsxByteCoverage,
    `JSX byte coverage ${jsxByteCoveragePct}% < ${minJsxByteCoverage}%`,
  );
} finally {
  await browser.close();
  await server?.close();
}
