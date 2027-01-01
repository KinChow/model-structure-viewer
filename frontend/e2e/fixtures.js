import { test as base, expect } from "@playwright/test";

// ref: https://playwright.dev/docs/network — 同时记录和拦截产品源 /api 请求。
// Hugging Face 自身的 /api/models 属于公开模型源，不是 MSV 后端。
export const test = base.extend({
  frontendBoundary: [async ({ context, baseURL }, use) => {
    const apiRequests = [];
    const errors = [];
    const isBackendRequest = (url) => {
      const target = new URL(url);
      return target.origin === new URL(baseURL).origin && /^\/api(?:\/|$)/.test(target.pathname);
    };
    context.on("request", (request) => {
      if (isBackendRequest(request.url())) apiRequests.push(request.url());
    });
    context.on("page", (page) => page.on("pageerror", (error) => errors.push(error.message)));
    await context.route(isBackendRequest, (route) => route.abort());
    await use();
    expect(apiRequests, "产品前端不得访问 MSV 后端").toEqual([]);
    expect(errors, "浏览器不得出现未捕获异常").toEqual([]);
  }, { auto: true }],
});

export { expect };

// ELK layout is published asynchronously after the visible expand/collapse
// action.  Waiting on the actual readiness marker avoids asserting against
// the previous graph during slow CI runs.
export async function waitForLayout(page, timeout = 60_000) {
  await expect(page.locator(".react-flow-diagram"))
    .toHaveAttribute("data-layout-ready", "true", { timeout });
}

// Search and select by the published graph path so tests can inspect a node
// or its edges even when it starts outside the canvas viewport.
export async function focusDiagramNode(page, node) {
  const search = page.locator(".search-box input");
  await search.fill(node.name);
  const path = `${node.id} · ${node.type}`;
  await page.getByRole("option").filter({ has: page.getByText(path, { exact: true }) }).click();
  await search.fill("");
  await waitForLayout(page);
  await expect(page.locator(`.react-flow__node[data-id="${node.id}"], .react-flow__node[data-id="frame-${node.id}"]`)).toHaveCount(1);
}

export async function expectDiagramEdge(page, graph, edge) {
  expect(edge).toBeTruthy();
  const route = page.locator(`.react-flow__edge[data-id="${edge.id}"] path.react-flow__edge-path`);
  // Virtualized edges may only be mounted while the initial viewport is moving.
  // Anchor to the target before checking its SVG geometry on large graphs.
  if (graph.nodes.length >= 600 || !(await route.count())) {
    await focusDiagramNode(page, graph.nodes.find((node) => node.id === edge.target));
  }
  await expect(route).toHaveAttribute("d", /^M/);
}
