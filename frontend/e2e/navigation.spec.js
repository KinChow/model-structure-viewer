import { test, expect, waitForLayout } from "./fixtures.js";

test.beforeEach(async ({page}) => {
  await page.goto("/");
  const id = "MiniMaxAI/MiniMax-M3";
  await expect(page.locator('datalist#builtin-models option[value="'+id+'"]')).toHaveCount(1);
  await page.getByLabel("model id").fill(id);
  await page.getByRole("button",{name:"打开模型",exact:true}).click();
  await waitForLayout(page);
});

test("跨模块搜索使详情与画布重新一致并支持历史跳转", async ({page}) => {
  async function select(query) {
    const input = page.locator(".search-box input");
    await input.fill(query);
    await page.locator('.search-results button[role="option"]').first().click();
    await input.fill("");
    await waitForLayout(page);
  }
  await select("Decoder Layers");
  await page.getByRole("button",{name:"打开模块详情"}).click();
  await expect(page.getByRole("button",{name:"退出模块详情"})).toBeVisible();
  await select("vision Conv3D patch embedding");
  await expect(page.locator('.react-flow__node[data-id="root.1.0"]')).toHaveCount(1);
  await expect(page.getByRole("button",{name:"退出模块详情"})).toHaveCount(0);
  await page.getByRole("button",{name:"后退",exact:true}).click();
  await expect(page.locator(".detail-breadcrumb .current")).toHaveText("Text Decoder Layers");
  await page.getByRole("button",{name:"前进",exact:true}).click();
  await expect(page.locator(".detail-breadcrumb .current")).toHaveText("vision Conv3D patch embedding");
  await page.getByRole("button",{name:"模型树"}).click();
  await expect(page.locator(".model-tree")).toContainText("Vision Tower");
});

test("Model Explorer loads bundled graph and restores React Flow", async ({page}, info) => {
  test.skip(info.project.name !== "desktop-chrome", "Desktop WebGL");
  await page.getByRole("button",{name:"Model Explorer β"}).click();
  await expect(page.locator(".explorer-host")).toHaveAttribute("data-ready","true",{timeout:18000});
  await expect(page.frameLocator(".explorer-host iframe").locator("model-explorer-visualizer canvas").first()).toBeVisible();
  await page.getByRole("button",{name:"React Flow",exact:true}).click();
  await waitForLayout(page);
  await expect(page.locator(".explorer-host iframe")).toHaveCount(0);
  expect(page.frames()).toHaveLength(1);
});

test("returning to catalog preserves loaded models without reloading the page", async ({page}) => {
  const start = await page.evaluate(() => performance.timeOrigin);
  await page.getByRole("button",{name:/Model Structure Viewer v/}).click();
  await expect(page.locator("datalist#builtin-models option").first()).toBeAttached();
  expect(await page.evaluate(() => performance.timeOrigin)).toEqual(start);
});
