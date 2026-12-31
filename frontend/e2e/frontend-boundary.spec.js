import { test, expect } from "./fixtures.js";
import { readFileSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

const forbiddenUi = /Backend unavailable|后端不可用|Verify with Transformers|用 Transformers 校验|Backend Local Models|后端本地模型|Model root|模型根目录|Save settings|保存设置|Open path|打开路径/;
const catalog = JSON.parse(readFileSync(new URL("../../models/catalog.json", import.meta.url), "utf8")).models;

for (const language of ["zh", "en"]) {
  test(`纯前端入口与模型选项 (${language})`, async ({ page }) => {
    const english = language === "en";
    await page.addInitScript((locale) => localStorage.setItem("msv-language", locale), language);
    await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
    await page.goto("/");
    await expect(page.locator("body")).not.toContainText(forbiddenUi);
    await page.getByRole("button", { name: english ? "Open local model directory" : "打开本地模型目录", exact: true }).click();
    await expect(page.getByRole("button", { name: english ? "Choose folder" : "打开文件夹", exact: true })).toBeVisible();
    await expect(page.getByLabel("local model path")).toHaveCount(0);
    await page.getByRole("button", { name: english ? "Enter / choose model" : "输入 / 选择模型", exact: true }).click();
    await page.getByLabel("model id").fill("deepseek-ai/DeepSeek-V3.1");
    await page.getByRole("button", { name: english ? "Open model" : "打开模型", exact: true }).click();
    await expect(page.locator(".detail-page")).toBeVisible();
    await expect(page.locator(".diagnostics-meta").first()).toContainText(english ? "tensors" : "张量");
    await expect(page.locator("body")).not.toContainText(forbiddenUi);
    await page.getByRole("button", { name: english ? "Model options" : "模型选项", exact: true }).click();
    const options = page.getByRole("dialog", { name: english ? "Model options" : "模型选项", exact: true });
    await expect(options).toBeVisible();
    await options.getByLabel("Revision", { exact: true }).fill("test-revision");
    await expect(options.getByLabel("Revision", { exact: true })).toBeFocused();
    await expect(options.getByLabel(english ? "Hugging Face search" : "Hugging Face 搜索", { exact: true })).toBeVisible();
    await expect(options.locator(".compact-list button")).toHaveCount(catalog.length);
    await expect(options).not.toContainText(forbiddenUi);
    await options.getByRole("button", { name: english ? "Close" : "关闭", exact: true }).click();
    await expect(options).toBeHidden();
    await page.screenshot({ path: test.info().outputPath(`frontend-${language}.png`), fullPage: true });
  });
}

const remoteConfig = { model_type: "qwen3", architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 1, hidden_size: 64, num_attention_heads: 4, num_key_value_heads: 2, intermediate_size: 128, vocab_size: 256 };

test("量化 checkpoint 参数摘要区分逻辑参数与 packed storage", async ({ page }) => {
  await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
  for (const [model, logical, storage, preview] of [
    ["Qwen/Qwen3.5-27B-GPTQ-Int4", "27.78 G params", "12.96 G", "27.8B params"],
    ["moonshotai/Kimi-K2.5", "1.03 T params", "170.74 G", "1026.9B params"],
  ]) {
    await page.goto("/");
    await page.getByLabel("model id").fill(model);
    await page.getByRole("button", { name: "打开模型", exact: true }).click();
    await expect(page.locator(".detail-page")).toBeVisible();
    const diagnostics = page.locator(".diagnostics-panel");
    await expect(diagnostics).toContainText(logical);
    await expect(diagnostics).toContainText(`packed storage 单元 ${storage}`);
    await expect(page.locator(".summary-disclosure")).toContainText(preview);
  }
});

for (const language of ["zh", "en"]) {
  test(`远程读取与搜索直连，失败不回退 (${language})`, async ({ page }) => {
    const english = language === "en";
    const openLabel = english ? "Open model" : "打开模型";
    const optionsLabel = english ? "Model options" : "模型选项";
    const searchLabel = english ? "Hugging Face search" : "Hugging Face 搜索";
    const remoteRequests = [];
    await page.addInitScript((locale) => localStorage.setItem("msv-language", locale), language);
    await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => {
      const url = new URL(route.request().url());
      remoteRequests.push(url.href);
      if (url.pathname.endsWith("/config.json") && url.pathname.includes("/org/remote/")) return route.fulfill({ json: remoteConfig });
      if (url.origin === "https://huggingface.co" && url.pathname === "/api/models" && url.searchParams.get("search") === "remote") {
        return route.fulfill({ json: [
          { id: "org/remote", pipeline_tag: "text-generation" },
          { id: "org/missing", pipeline_tag: "text-generation" },
        ] });
      }
      if (url.pathname.endsWith("/config.json")) return route.fulfill({ status: 404, json: { error: "not found" } });
      return route.abort();
    });
    await page.goto("/");
    await page.getByLabel("model id").fill("org/missing");
    await page.getByRole("button", { name: openLabel, exact: true }).click();
    await expect(page.getByRole("alert")).toContainText("org/missing");
    await expect(page.getByRole("alert")).toContainText("modelscope");
    await page.getByLabel("model id").fill("org/remote");
    await page.getByRole("button", { name: openLabel, exact: true }).click();
    await expect(page.locator(".detail-page")).toBeVisible();
    await expect(page.locator(".detail-model-id")).toHaveText("org/remote");
    await expect(page.locator(".react-flow__node").first()).toBeVisible();
    await page.getByRole("button", { name: optionsLabel, exact: true }).click();
    const options = page.getByRole("dialog", { name: optionsLabel, exact: true });
    await options.getByLabel(searchLabel, { exact: true }).fill("remote");
    await options.getByRole("button", { name: english ? "Search" : "搜索", exact: true }).click();
    await expect(options.getByRole("button", { name: "org/remote text-generation" })).toBeVisible();
    await options.getByRole("button", { name: "org/remote text-generation" }).click();
    await expect(options).toBeHidden();
    await expect(page.locator(".detail-page")).toBeVisible();
    await page.getByRole("button", { name: optionsLabel, exact: true }).click();
    await options.getByRole("button", { name: "org/missing text-generation" }).click();
    await expect(page.locator(".detail-error")).toContainText("org/missing");
    await expect(page.locator(".detail-model-id")).toHaveText("org/remote");
    await expect(page.locator(".detail-answer-bar")).toBeVisible();
    await page.getByRole("button", { name: optionsLabel, exact: true }).click();
    await options.getByLabel(searchLabel, { exact: true }).fill("failed-search");
    await options.getByRole("button", { name: english ? "Search" : "搜索", exact: true }).click();
    await expect(page.locator(".detail-error")).toContainText(english ? "Hugging Face search failed" : "Hugging Face 搜索失败");
    expect(remoteRequests.some((url) => url.includes("/org/missing/"))).toBe(true);
    expect(remoteRequests.some((url) => url.includes("/api/models?"))).toBe(true);
  });

  test(`旧本地路径链接提示重新选择目录 (${language})`, async ({ page }) => {
    await page.addInitScript((locale) => localStorage.setItem("msv-language", locale), language);
    await page.goto("/?source=local&config_path=%2Fold%2Fmodel");
    await expect(page.getByRole("alert")).toContainText(language === "en" ? "choose the model folder again" : "重新选择文件夹");
    await expect(page.getByLabel("model id")).toBeVisible();
    await expect(page.locator("body")).not.toContainText(forbiddenUi);
  });
}

for (const language of ["zh", "en"]) {
  test(`浏览器目录读取、取消、错误及导出 (${language})`, async ({ page }, testInfo) => {
    test.setTimeout(60_000);
    const english = language === "en";
    await page.addInitScript((locale) => localStorage.setItem("msv-language", locale), language);
    await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
    const makeDirectory = async (name, files) => {
      const dir = testInfo.outputPath("folders", name);
      await mkdir(dir, { recursive: true });
      for (const [file, content] of Object.entries(files)) await writeFile(path.join(dir, file), content);
      return dir;
    };
    const choose = async (dir) => {
      const pending = page.waitForEvent("filechooser");
      await page.getByRole("button", { name: english ? "Choose folder" : "打开文件夹", exact: true }).click();
      await (await pending).setFiles(dir);
    };
    await page.goto("/");
    await page.getByRole("button", { name: english ? "Open local model directory" : "打开本地模型目录", exact: true }).click();
    const input = page.locator('input[type="file"]');
    // 标准取消事件与空 FileList 都不能触发构建或报错；不用模拟系统文件对话框的按键。
    await input.dispatchEvent("cancel");
    expect(await input.evaluate((element) => element.files.length)).toBe(0);
    await input.dispatchEvent("change");
    await expect(page.locator(".entry-loading")).toHaveCount(0);
    await expect(page.getByRole("alert")).toHaveCount(0);
    const missing = await makeDirectory("missing", { "tokenizer_config.json": "{}" });
    await choose(missing);
    await expect(page.getByRole("alert")).toContainText(english ? "No config.json" : "没有找到 config.json");
    const invalid = await makeDirectory("invalid", { "config.json": "{" });
    await choose(invalid);
    await expect(page.getByRole("alert")).toContainText(english ? "Unable to read config.json" : "无法读取所选文件夹中的 config.json");
    const array = await makeDirectory("array", { "config.json": "[]" });
    await choose(array);
    await expect(page.getByRole("alert")).toContainText(english ? "JSON object" : "JSON 对象");
    const json = JSON.stringify(remoteConfig);
    const configOnly = await makeDirectory("config-only", { "config.json": json });
    await choose(configOnly);
    await expect(page.locator(".detail-page")).toBeVisible();
    await expect(page.locator(".react-flow__node").first()).toBeVisible();
    await expect(page.locator("body")).not.toContainText(forbiddenUi);
    await page.getByRole("button", { name: /Model Structure Viewer v/ }).click();
    await page.getByRole("button", { name: english ? "Open local model directory" : "打开本地模型目录", exact: true }).click();
    const header = Buffer.from(JSON.stringify({ "model.embed_tokens.weight": { dtype: "BF16", shape: [256, 64], data_offsets: [0, 32768] } }));
    const prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(header.length));
    const withHeader = await makeDirectory("with-header", {
      "config.json": json,
      "model.safetensors": Buffer.concat([prefix, header, Buffer.alloc(32768)]),
    });
    await choose(withHeader);
    await expect(page.locator(".detail-page")).toBeVisible();
    await expect(page.locator(".diagnostics-meta")).toContainText(english ? "tensors" : "张量");
    await page.locator(".detail-aux-actions").getByRole("button", { name: english ? "Export" : "导出", exact: true }).click();
    const panel = page.locator(".export-panel");
    for (const format of ["json", "mermaid", "dot"]) {
      await panel.locator("select").selectOption(format);
      await expect(panel.locator("textarea")).not.toHaveValue("");
      const text = await panel.locator("textarea").inputValue();
      if (format === "json") {
        const exported = JSON.parse(text);
        expect(exported.summary.parameters_total).toBe(16384);
        expect(exported.source.checkpoint_truth).toBe("available");
        expect(exported.graph.nodes.length).toBeGreaterThan(0);
      } else expect(text).toContain(format === "dot" ? "digraph" : "flowchart");
    }
    await page.screenshot({ path: testInfo.outputPath(`local-export-${language}.png`), fullPage: true });
  });
}

test("内置目录返回 HTML 响应时显示错误提示而非静默空列表", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("msv-language", "zh"));
  await page.route(/models\/catalog\.json$/, (route) => route.fulfill({
    status: 200,
    contentType: "text/html",
    body: "<html><body>oops</body></html>",
  }));
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("JSON");
});

test("双画布芯片对比在分块预填充与通信延迟下同芯片零瓶颈翻转", async ({ page }) => {
  test.setTimeout(90_000);
  await page.addInitScript(() => localStorage.setItem("msv-language", "zh"));
  await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
  await page.goto("/");
  await page.getByLabel("model id").fill("Qwen/Qwen3.5-0.8B");
  await page.getByRole("button", { name: "打开模型", exact: true }).click();
  await expect(page.locator(".detail-page")).toBeVisible({ timeout: 30_000 });

  await page.locator(".detail-cost-toggle > button").click();
  const cost = page.locator(".cost-summary");
  await cost.getByRole("button", { name: "展开配置", exact: true }).click();

  // Set TP=2, enable chunked prefill with chunkSize=512, and set comm latency α=10 µs
  const tpInput = cost.getByLabel("TP", { exact: true });
  await tpInput.fill("2");
  await tpInput.press("Enter");

  const chunkedCheckbox = cost.getByLabel("Chunked Prefill", { exact: true });
  if (!(await chunkedCheckbox.isChecked())) await chunkedCheckbox.check();
  const chunkSizeInput = cost.getByLabel("Prefill chunk size", { exact: true });
  await chunkSizeInput.fill("512");
  await chunkSizeInput.press("Enter");

  await cost.locator('[data-section="assumptions"] > .cost-config-section-toggle').click();
  const latencyInput = cost.getByLabel(/通信固定延迟/);
  await latencyInput.fill("10");
  await latencyInput.press("Enter");

  // Open analysis comparison section and compare against the exact same chip (A100 80GB SXM)
  const analysisToggle = cost.locator('[data-section="analysis"] > .cost-config-section-toggle');
  if (await analysisToggle.getAttribute("aria-expanded") === "false") {
    await analysisToggle.click();
  }
  await cost.locator('[data-section="analysis"]').getByRole("button", { name: "芯片", exact: true }).click();
  const primaryChipValue = await cost.locator("select").first().inputValue();
  await cost.locator('[data-section="analysis"] select').first().selectOption(primaryChipValue);

  await expect(page.locator(".diagram-compare")).toBeVisible();
  await expect(page.locator(".lens-flips")).toContainText("当前条件下没有瓶颈类型翻转");
});

test("内置目录并发刷新乱序返回时旧响应不覆盖新列表", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("msv-language", "zh"));
  await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
  await page.goto("/");
  await page.getByLabel("model id").fill("Qwen/Qwen3.5-0.8B");
  await page.getByRole("button", { name: "打开模型", exact: true }).click();
  await expect(page.locator(".detail-page")).toBeVisible({ timeout: 30_000 });

  await page.getByRole("button", { name: "模型选项", exact: true }).click();
  const options = page.getByRole("dialog", { name: "模型选项", exact: true });
  await expect(options).toBeVisible();

  const waiters = [];
  await page.route(/models\/catalog\.json$/, (route) => {
    waiters.push(route);
  });

  const refreshBtn = options.getByRole("button", { name: "刷新", exact: true });
  await refreshBtn.click();
  await expect.poll(() => waiters.length).toBe(1);
  await refreshBtn.click();
  await expect.poll(() => waiters.length).toBe(2);

  // Fulfill the newer second request first
  await waiters[1].fulfill({
    json: { models: [{ model_id: "org/new", config_path: "org/new/config.json" }] },
  });
  await expect(options.locator(".compact-list strong")).toHaveText(["org/new"]);

  // Late fulfillment of the older first request must NOT overwrite org/new
  try {
    await waiters[0].fulfill({
      json: { models: [{ model_id: "org/old", config_path: "org/old/config.json" }] },
    });
  } catch {
    // Aborted request cannot be fulfilled in some browser timings; either way list stays org/new.
  }
  await expect(options.locator(".compact-list strong")).toHaveText(["org/new"]);
});

test("原始配置面板、结构搜索命中与无命中及节点详情切换", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("msv-language", "zh"));
  await page.route(/https:\/\/(?:www\.)?(?:huggingface\.co|modelscope\.cn)\//, (route) => route.abort());
  await page.goto("/");
  await page.getByLabel("model id").fill("Qwen/Qwen3.5-0.8B");
  await page.getByRole("button", { name: "打开模型", exact: true }).click();
  await expect(page.locator(".detail-page")).toBeVisible({ timeout: 30_000 });

  // Raw config tab renders JSON and toggles off cleanly
  const rawBtn = page.locator(".detail-aux-actions").getByRole("button", { name: "原始配置", exact: true });
  await rawBtn.click();
  await expect(page.locator(".detail-aux-panel .export-panel textarea")).toHaveValue(/qwen3_5/);
  await rawBtn.click();
  await expect(page.locator(".detail-aux-panel")).toHaveCount(0);

  // StructureSearchBox: no-match state, clear, keyboard/click hit selection opens NodeDetailPanel
  const searchInput = page.locator('.search-box input[role="combobox"]');
  await searchInput.fill("nonexistent_operator_xyz_999");
  await expect(page.locator(".search-box .hit-count")).toContainText("0 个匹配");
  await page.locator(".search-box .clear").click();
  await expect(searchInput).toHaveValue("");

  await searchInput.fill("embed");
  await expect(page.locator('.search-results button[role="option"]').first()).toBeVisible();
  await searchInput.press("ArrowDown");
  await page.locator('.search-results button[role="option"]').first().click();
  await expect(page.locator(".detail-inspector-slot .truth-section").first()).toBeVisible();
});
