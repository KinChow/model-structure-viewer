// Pure SVG theme palettes, XML escaping, and orthogonal/Bezier edge geometry helpers.

export const SVG_LIGHT_PALETTE = {
  background: "#f8fbfd",
  headerFill: "#edf3f8",
  headerStroke: "#d0dce7",
  headerText: "#34495b",
  text: "#17202c",
  muted: "#526172",
  badgeBorder: "rgba(124,135,152,0.35)",
  badgeFill: "rgba(124,135,152,0.08)",
  badgeText: "#66788b",
  repeatBorder: "rgba(50,120,183,0.35)",
  repeatFill: "rgba(50,120,183,0.1)",
  repeatText: "#245d86",
  formulaBorder: "rgba(208,138,58,0.45)",
  formulaFill: "rgba(244,171,82,0.09)",
  formulaText: "#a9621d",
  groupStroke: "rgba(82,110,136,0.85)",
  groupHeaderFill: "rgba(103,137,171,0.14)",
  groupHeaderStroke: "rgba(103,137,171,0.34)",
  groupText: "#536b80",
  groupClassText: "#718096",
  groupDepthFills: [
    "rgba(255,255,255,0.72)",
    "rgba(103,137,171,0.15)",
    "rgba(103,137,171,0.12)",
    "rgba(103,137,171,0.055)",
  ],
  nodeColors: {
    model: { fill: "#f1f3f6", stroke: "#7c8798" },
    embedding: { fill: "#e9edff", stroke: "#4e63c8" },
    attention: { fill: "#fbeaf0", stroke: "#c6537e" },
    mlp: { fill: "#e5f3f1", stroke: "#2e8f84" },
    moe: { fill: "#eee9ff", stroke: "#9a86d9" },
    projector: { fill: "#e7f5f4", stroke: "#6bb4aa" },
    output: { fill: "#eef1f5", stroke: "#8593a6" },
    vision: { fill: "#eaf2ff", stroke: "#7ca7dc" },
    layer: { fill: "#f5f7fa", stroke: "#9ca8b6" },
  },
  bounds: {
    compute: { fill: "#f8e4c5", text: "#8b5613", stroke: "#d97706" },
    memory: { fill: "#d9edf8", text: "#1e6488", stroke: "#3178b7" },
    comm: { fill: "#f4d8dc", text: "#8b2938", stroke: "#c6537e" },
    unknown: { fill: "none", text: "#8a94a3", stroke: "#8a94a3" },
  },
};

export const SVG_DARK_PALETTE = {
  background: "#0f151e",
  headerFill: "#151e29",
  headerStroke: "#2a3545",
  headerText: "#dce5ee",
  text: "#edf2f7",
  muted: "#9eacbb",
  badgeBorder: "rgba(147,160,178,0.35)",
  badgeFill: "rgba(147,160,178,0.1)",
  badgeText: "#9ba8b8",
  repeatBorder: "rgba(108,166,215,0.4)",
  repeatFill: "rgba(108,166,215,0.14)",
  repeatText: "#a9c9e7",
  formulaBorder: "rgba(244,171,82,0.45)",
  formulaFill: "rgba(244,171,82,0.1)",
  formulaText: "#f4ab52",
  groupStroke: "rgba(166,181,198,0.8)",
  groupHeaderFill: "rgba(147,160,178,0.12)",
  groupHeaderStroke: "rgba(147,160,178,0.4)",
  groupText: "#d0d9e3",
  groupClassText: "#9eacbb",
  groupDepthFills: [
    "rgba(38,51,66,0.78)",
    "rgba(38,51,66,0.68)",
    "rgba(38,51,66,0.56)",
    "rgba(22,29,40,0.4)",
  ],
  nodeColors: {
    model: { fill: "#20262f", stroke: "#93a0b2" },
    embedding: { fill: "#202641", stroke: "#8194e8" },
    attention: { fill: "#38232d", stroke: "#e27ea2" },
    mlp: { fill: "#19312f", stroke: "#4fb3a7" },
    moe: { fill: "#29233a", stroke: "#9a86d9" },
    projector: { fill: "#1d302f", stroke: "#6fb4aa" },
    output: { fill: "#242a33", stroke: "#8593a6" },
    vision: { fill: "#1d2939", stroke: "#7ca7dc" },
    layer: { fill: "#1a222b", stroke: "#9ca8b6" },
  },
  bounds: {
    compute: { fill: "#4a3519", text: "#f4ab52", stroke: "#f4ab52" },
    memory: { fill: "#183546", text: "#74bfe3", stroke: "#4ea8de" },
    comm: { fill: "#462027", text: "#e58895", stroke: "#e27ea2" },
    unknown: { fill: "none", text: "#8a94a3", stroke: "#8a94a3" },
  },
};

export const SVG_LENS_COLORS = {
  vram: { color: "#d9a35f", fill: "rgba(244,171,82,0.1)" },
  compute: { color: "#d984a3", fill: "rgba(198,83,126,0.1)" },
  memory: { color: "#63b9ae", fill: "rgba(46,143,132,0.1)" },
};

export const SVG_EDGE_STYLE_BY_TYPE = {
  "kv-projection": { stroke: "#6f8cff", dasharray: "7 5", opacity: 0.95, marker: "msv-arrow-kv" },
  "index-reuse": { stroke: "#8a6fe8", dasharray: "4 4", opacity: 0.95, marker: "msv-arrow-index" },
  "module-order": { stroke: "#b9966e", dasharray: "6 5", opacity: 0.75, marker: "msv-arrow-inferred" },
  "shape-match": { stroke: "#b9966e", dasharray: "2 6", opacity: 0.7, marker: "msv-arrow-inferred" },
  declared: { stroke: "#d08a3a", dasharray: "", opacity: 1, marker: "msv-arrow-dataflow" },
};

/** Escape XML text and attribute values safely. */
export function escapeXml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function fmtSvgNumber(value) {
  if (!Number.isFinite(value)) return "0";
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? "0" : String(rounded);
}

/** Build an SVG path string with rounded orthogonal corners from waypoints. */
export function roundedOrthoPath(points, radius = 6) {
  if (!points || points.length < 2) return "";
  if (points.length === 2) {
    return `M ${fmtSvgNumber(points[0].x)} ${fmtSvgNumber(points[0].y)} L ${fmtSvgNumber(points[1].x)} ${fmtSvgNumber(points[1].y)}`;
  }
  let d = `M ${fmtSvgNumber(points[0].x)} ${fmtSvgNumber(points[0].y)}`;
  for (let i = 1; i < points.length - 1; i += 1) {
    const p = points[i - 1];
    const c = points[i];
    const n = points[i + 1];
    const v1x = c.x - p.x;
    const v1y = c.y - p.y;
    const v2x = n.x - c.x;
    const v2y = n.y - c.y;
    const l1 = Math.hypot(v1x, v1y) || 1;
    const l2 = Math.hypot(v2x, v2y) || 1;
    const r = Math.min(radius, l1 / 2, l2 / 2);
    const ax = c.x - (v1x / l1) * r;
    const ay = c.y - (v1y / l1) * r;
    const bx = c.x + (v2x / l2) * r;
    const by = c.y + (v2y / l2) * r;
    d += ` L ${fmtSvgNumber(ax)} ${fmtSvgNumber(ay)} Q ${fmtSvgNumber(c.x)} ${fmtSvgNumber(c.y)} ${fmtSvgNumber(bx)} ${fmtSvgNumber(by)}`;
  }
  const last = points[points.length - 1];
  d += ` L ${fmtSvgNumber(last.x)} ${fmtSvgNumber(last.y)}`;
  return d;
}

export function truncateSvgText(text, maxWidthPx, approxCharWidth = 6.6) {
  const str = String(text ?? "");
  if (!str) return "";
  const maxChars = Math.max(4, Math.floor(maxWidthPx / approxCharWidth));
  if (str.length <= maxChars) return str;
  return `${str.slice(0, Math.max(1, maxChars - 1))}…`;
}

export function resolvePortAnchor(box, side) {
  if (!box || !Number.isFinite(box.x) || !Number.isFinite(box.y)) return null;
  const w = Number.isFinite(box.width) ? box.width : 0;
  const h = Number.isFinite(box.height) ? box.height : 0;
  if ((box.depth || 0) > 1) {
    return side === "out"
      ? { x: box.x + w / 2, y: box.y + h }
      : { x: box.x + w / 2, y: box.y };
  }
  const y = box.edgeAnchorOffset != null ? box.y + box.edgeAnchorOffset : box.y + h / 2;
  return side === "out" ? { x: box.x + w, y } : { x: box.x, y };
}

export function buildFallbackBezier(sourcePt, targetPt, vertical) {
  if (vertical) {
    const dy = Math.max(24, Math.abs(targetPt.y - sourcePt.y) * 0.45);
    const c1 = { x: sourcePt.x, y: sourcePt.y + dy };
    const c2 = { x: targetPt.x, y: targetPt.y - dy };
    return {
      d: `M ${fmtSvgNumber(sourcePt.x)} ${fmtSvgNumber(sourcePt.y)} C ${fmtSvgNumber(c1.x)} ${fmtSvgNumber(c1.y)} ${fmtSvgNumber(c2.x)} ${fmtSvgNumber(c2.y)} ${fmtSvgNumber(targetPt.x)} ${fmtSvgNumber(targetPt.y)}`,
      points: [sourcePt, c1, c2, targetPt],
    };
  }
  const dx = Math.max(24, Math.abs(targetPt.x - sourcePt.x) * 0.45);
  const c1 = { x: sourcePt.x + dx, y: sourcePt.y };
  const c2 = { x: targetPt.x - dx, y: targetPt.y };
  return {
    d: `M ${fmtSvgNumber(sourcePt.x)} ${fmtSvgNumber(sourcePt.y)} C ${fmtSvgNumber(c1.x)} ${fmtSvgNumber(c1.y)} ${fmtSvgNumber(c2.x)} ${fmtSvgNumber(c2.y)} ${fmtSvgNumber(targetPt.x)} ${fmtSvgNumber(targetPt.y)}`,
    points: [sourcePt, c1, c2, targetPt],
  };
}
