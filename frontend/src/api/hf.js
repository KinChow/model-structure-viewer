import { issueError } from "../shared/issueError.js";

// 前端直连模型源公开 API（静态部署形态下不依赖后端）。
// 所有函数都接受可注入的 fetchImpl，便于测试与后续支持带 token 的 fetch 包装。
//
// endpoint：huggingface（默认）/ modelscope（国内可达镜像，resolve 路径带 /models 前缀，
// 默认 revision 为 master）。ModelScope 的 CORS 与 Range(206) 支持已于 2026-09-04 实测确认。
export const HF_ENDPOINTS = {
  huggingface: { hubUrl: "https://huggingface.co", defaultRevision: "main", resolvePrefix: "" },
  modelscope: { hubUrl: "https://www.modelscope.cn", defaultRevision: "master", resolvePrefix: "/models" },
};

export function resolveEndpoint(endpoint = "huggingface") {
  return HF_ENDPOINTS[endpoint] || HF_ENDPOINTS.huggingface;
}

/** ModelScope 把空 revision / HF 风格的 `main` 收成该端点默认 ref。 */
export function revisionForEndpoint(endpoint, revision) {
  const { defaultRevision } = resolveEndpoint(endpoint);
  return endpoint === "modelscope" && (!revision || revision === "main")
    ? defaultRevision
    : revision || defaultRevision;
}

/** Normalize either a hub repo id or a supported hub URL to `org/name`. */
export function normalizeModelId(value, endpoint = "huggingface") {
  const raw = String(value || "").trim();
  if (!raw) throw new Error("model id is required");
  let candidate = raw;
  try {
    const parsed = new URL(raw);
    const { hubUrl } = resolveEndpoint(endpoint);
    const allowedOrigins = endpoint === "modelscope"
      ? new Set([hubUrl, "https://modelscope.cn"])
      : new Set([hubUrl]);
    if (!allowedOrigins.has(parsed.origin)) throw new Error(`model URL does not belong to ${endpoint}`);
    candidate = parsed.pathname;
    if (endpoint === "modelscope") candidate = candidate.replace(/^\/models\//, "/");
  } catch (error) {
    if (/^https?:\/\//i.test(raw)) throw error;
  }
  const parts = candidate.replace(/^\/+|\/+$/g, "").split("/").filter(Boolean);
  if (parts.length < 2 || parts[0] === "." || parts[0] === ".." || parts[1] === "." || parts[1] === "..") {
    throw new Error("model id must be in org/name format");
  }
  return parts.slice(0, 2).join("/");
}

export async function fetchHfConfigDirect({
  modelId,
  revision,
  endpoint = "huggingface",
  fetchImpl = fetch,
  onCommit,
  signal,
}) {
  const { hubUrl, defaultRevision, resolvePrefix } = resolveEndpoint(endpoint);
  const rev = revision || defaultRevision;
  const normalizedModelId = normalizeModelId(modelId, endpoint);
  const url = `${hubUrl}${resolvePrefix}/${normalizedModelId}/resolve/${encodeURIComponent(rev)}/config.json`;
  const res = await fetchImpl(url, { signal });
  if (!res.ok) throw new Error(`model config HTTP ${res.status}`);
  onCommit?.(res.headers?.get("x-repo-commit"));
  return res.json();
}

// 直接使用 Hub 公开搜索 API；ModelScope 无公开搜索 API。
// ref: https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch — 显式处理非 2xx 和网络失败。
export async function searchHfDirect(query, limit = 10, endpoint = "huggingface", fetchImpl = fetch) {
  if (endpoint !== "huggingface") {
    throw new Error(`search is not supported on endpoint: ${endpoint}`);
  }
  const url = `${HF_ENDPOINTS.huggingface.hubUrl}/api/models?search=${encodeURIComponent(query)}&limit=${limit}`;
  let items;
  try {
    const res = await fetchImpl(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    items = await res.json();
  } catch (error) {
    throw issueError("model.searchFailed", { detail: error.message });
  }
  return (Array.isArray(items) ? items : []).map((m) => ({
    model_id: m.id,
    pipeline_tag: m.pipeline_tag ?? null,
    tags: Array.isArray(m.tags) ? m.tags : [],
    downloads: m.downloads ?? null,
    likes: m.likes ?? null,
  }));
}
