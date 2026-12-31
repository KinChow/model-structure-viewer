import { edgePresentation } from "./edgeStyle.js";
import { nodeBadges } from "./nodeBadges.js";
import { formatBytes, formatMetric } from "../formatters.js";
import { t } from "../i18n/format.js";

const LIGHT_PALETTE = {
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

const DARK_PALETTE = {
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

const LENS_COLORS = {
  vram: { color: "#d9a35f", fill: "rgba(244,171,82,0.1)" },
  compute: { color: "#d984a3", fill: "rgba(198,83,126,0.1)" },
  memory: { color: "#63b9ae", fill: "rgba(46,143,132,0.1)" },
};

const EDGE_STYLE_BY_TYPE = {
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

function fmtNum(value) {
  if (!Number.isFinite(value)) return "0";
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? "0" : String(rounded);
}

/** Build an SVG path string with rounded orthogonal corners from waypoints. */
export function roundedOrthoPath(points, radius = 6) {
  if (!points || points.length < 2) return "";
  if (points.length === 2) {
    return `M ${fmtNum(points[0].x)} ${fmtNum(points[0].y)} L ${fmtNum(points[1].x)} ${fmtNum(points[1].y)}`;
  }
  let d = `M ${fmtNum(points[0].x)} ${fmtNum(points[0].y)}`;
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
    d += ` L ${fmtNum(ax)} ${fmtNum(ay)} Q ${fmtNum(c.x)} ${fmtNum(c.y)} ${fmtNum(bx)} ${fmtNum(by)}`;
  }
  const last = points[points.length - 1];
  d += ` L ${fmtNum(last.x)} ${fmtNum(last.y)}`;
  return d;
}

function truncateText(text, maxWidthPx, approxCharWidth = 6.6) {
  const str = String(text ?? "");
  if (!str) return "";
  const maxChars = Math.max(4, Math.floor(maxWidthPx / approxCharWidth));
  if (str.length <= maxChars) return str;
  return `${str.slice(0, Math.max(1, maxChars - 1))}…`;
}

function toSet(value) {
  if (value instanceof Set) return value;
  if (Array.isArray(value)) return new Set(value);
  return null;
}

function resolvePortAnchor(box, side) {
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

function buildFallbackBezier(sourcePt, targetPt, vertical) {
  if (vertical) {
    const dy = Math.max(24, Math.abs(targetPt.y - sourcePt.y) * 0.45);
    const c1 = { x: sourcePt.x, y: sourcePt.y + dy };
    const c2 = { x: targetPt.x, y: targetPt.y - dy };
    return {
      d: `M ${fmtNum(sourcePt.x)} ${fmtNum(sourcePt.y)} C ${fmtNum(c1.x)} ${fmtNum(c1.y)} ${fmtNum(c2.x)} ${fmtNum(c2.y)} ${fmtNum(targetPt.x)} ${fmtNum(targetPt.y)}`,
      points: [sourcePt, c1, c2, targetPt],
    };
  }
  const dx = Math.max(24, Math.abs(targetPt.x - sourcePt.x) * 0.45);
  const c1 = { x: sourcePt.x + dx, y: sourcePt.y };
  const c2 = { x: targetPt.x - dx, y: targetPt.y };
  return {
    d: `M ${fmtNum(sourcePt.x)} ${fmtNum(sourcePt.y)} C ${fmtNum(c1.x)} ${fmtNum(c1.y)} ${fmtNum(c2.x)} ${fmtNum(c2.y)} ${fmtNum(targetPt.x)} ${fmtNum(targetPt.y)}`,
    points: [sourcePt, c1, c2, targetPt],
  };
}

function nodeHeightOf(node) {
  if (!node) return 0;
  return node.isCollapsible && node.isExpanded ? 28 : (Number.isFinite(node.height) ? node.height : 64);
}

function renderMarkerDefs() {
  const markers = [
    ["msv-arrow-dataflow", "#d08a3a"],
    ["msv-arrow-inferred", "#b9966e"],
    ["msv-arrow-kv", "#6f8cff"],
    ["msv-arrow-index", "#8a6fe8"],
    ["msv-arrow-related", "#f4ab52"],
  ];
  return `<defs>${markers.map(([id, color]) =>
    `<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${color}" /></marker>`,
  ).join("")}</defs>`;
}

function renderPillRow(items, startX, startY, maxWidth, fontSize = 9.5) {
  if (!items.length) return "";
  const parts = [];
  let cursorX = startX;
  const maxX = startX + maxWidth;
  for (const item of items) {
    const label = String(item.text || "");
    if (!label) continue;
    const pillWidth = Math.min(maxWidth, Math.ceil(label.length * (fontSize * 0.62) + 10));
    if (cursorX > startX && cursorX + pillWidth > maxX) break;
    const dash = item.dashed ? ' stroke-dasharray="3 2"' : "";
    parts.push(
      `<g transform="translate(${fmtNum(cursorX)}, ${fmtNum(startY)})">`
      + `<rect x="0" y="0" width="${fmtNum(pillWidth)}" height="15" rx="4" fill="${item.fill}" stroke="${item.stroke}" stroke-width="1"${dash} />`
      + `<text x="5" y="10.8" fill="${item.color}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="${fontSize}" font-weight="${item.bold ? "700" : "500"}">${escapeXml(truncateText(label, pillWidth - 8, fontSize * 0.6))}</text>`
      + `</g>`,
    );
    cursorX += pillWidth + 4;
  }
  return parts.join("");
}

/**
 * Render a complete layout graph (nodes, container frames, routed edges, and
 * optional cost-lens overlays) to a standalone XML-valid SVG string.
 */
export function renderLayoutGraphToSvg(layoutGraph, options = {}) {
  if (!layoutGraph || typeof layoutGraph !== "object") return null;
  const rawNodes = Array.isArray(layoutGraph.nodes) ? layoutGraph.nodes : [];
  const rawFrames = Array.isArray(layoutGraph.containerFrames) ? layoutGraph.containerFrames : [];
  const rawEdges = Array.isArray(layoutGraph.edges) ? layoutGraph.edges : [];
  if (rawNodes.length === 0 && rawFrames.length === 0) return null;

  const theme = options.theme === "dark" ? "dark" : "light";
  const palette = theme === "dark" ? DARK_PALETTE : LIGHT_PALETTE;
  const language = options.language === "en" ? "en" : "zh";
  const english = language === "en";
  const padding = Number.isFinite(options.padding) ? options.padding : 28;
  const nodeLens = options.nodeLens || null;
  const activeLenses = toSet(options.activeLenses)
    || (nodeLens ? new Set(["vram", "compute", "memory"]) : new Set());
  const lensEnabled = activeLenses.size > 0;
  const comparisonPaths = toSet(options.comparisonPaths);
  const matchedPaths = toSet(options.matchedPaths);
  const searchActive = Boolean(options.searchActive);
  const selectedPath = options.selectedPath || null;
  const titleText = options.title || options.scenarioLabel || "";
  const scenarioLabel = options.scenarioLabel || "";

  const frameById = new Map();
  for (const frame of rawFrames) {
    const id = frame?.id ?? frame?.path;
    if (id) frameById.set(id, frame);
  }
  const nodeByPath = new Map();
  for (const node of rawNodes) {
    const path = node?.path ?? node?.id;
    if (path) nodeByPath.set(path, node);
  }
  const modelNodes = rawNodes.filter((node) => {
    const path = node?.path ?? node?.id;
    return path && !frameById.has(path);
  });

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const expandPoint = (x, y) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  };
  const expandBox = (x, y, w, h) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    expandPoint(x, y);
    expandPoint(x + (Number.isFinite(w) ? w : 0), y + (Number.isFinite(h) ? h : 0));
  };

  for (const frame of rawFrames) expandBox(frame.x, frame.y, frame.width, frame.height);
  for (const node of modelNodes) expandBox(node.x, node.y, node.width, nodeHeightOf(node));

  const renderedEdges = [];
  for (const edge of rawEdges) {
    if (edge?.kind !== "dataflow") continue;
    const sourceNode = nodeByPath.get(edge.source);
    const sourceBox = frameById.get(edge.source) || (sourceNode ? { ...sourceNode, height: nodeHeightOf(sourceNode) } : null);
    const targetNode = nodeByPath.get(edge.target);
    const targetBox = frameById.get(edge.target) || (targetNode ? { ...targetNode, height: nodeHeightOf(targetNode) } : null);

    let d = "";
    let points = null;
    if (Array.isArray(edge.routePoints) && edge.routePoints.length >= 2) {
      points = edge.routePoints;
      d = roundedOrthoPath(points, 6);
    } else {
      const sourcePt = resolvePortAnchor(sourceBox, "out");
      const targetPt = resolvePortAnchor(targetBox, "in");
      if (sourcePt && targetPt) {
        if (Array.isArray(edge.bendPoints)) {
          points = [sourcePt, ...edge.bendPoints, targetPt];
          d = roundedOrthoPath(points, 6);
        } else {
          const vertical = ((sourceBox?.depth || 0) > 1);
          const bezier = buildFallbackBezier(sourcePt, targetPt, vertical);
          d = bezier.d;
          points = bezier.points;
        }
      }
    }
    if (!d) continue;
    for (const pt of points || []) expandPoint(pt.x, pt.y);
    renderedEdges.push({ edge, sourceNode, d });
  }

  if (minX === Infinity) {
    if (Number.isFinite(layoutGraph.width) && Number.isFinite(layoutGraph.height)) {
      minX = 0;
      minY = 0;
      maxX = layoutGraph.width;
      maxY = layoutGraph.height;
    } else {
      return null;
    }
  }

  const headerHeight = scenarioLabel ? 36 : 0;
  const vbX = minX - padding;
  const vbY = minY - padding - headerHeight;
  const vbWidth = Math.max(1, (maxX - minX) + padding * 2);
  const vbHeight = Math.max(1, (maxY - minY) + padding * 2 + headerHeight);

  const chunks = [];
  chunks.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmtNum(vbWidth)}" height="${fmtNum(vbHeight)}" viewBox="${fmtNum(vbX)} ${fmtNum(vbY)} ${fmtNum(vbWidth)} ${fmtNum(vbHeight)}">`,
  );
  if (titleText) chunks.push(`<title>${escapeXml(titleText)}</title>`);
  chunks.push(renderMarkerDefs());
  chunks.push(
    `<rect x="${fmtNum(vbX)}" y="${fmtNum(vbY)}" width="${fmtNum(vbWidth)}" height="${fmtNum(vbHeight)}" fill="${palette.background}" />`,
  );

  if (scenarioLabel) {
    chunks.push(
      `<g class="svg-scenario-header">`
      + `<rect x="${fmtNum(vbX)}" y="${fmtNum(vbY)}" width="${fmtNum(vbWidth)}" height="${headerHeight}" fill="${palette.headerFill}" stroke="${palette.headerStroke}" stroke-width="1" />`
      + `<text x="${fmtNum(vbX + padding)}" y="${fmtNum(vbY + 23)}" fill="${palette.headerText}" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="700">${escapeXml(scenarioLabel)}</text>`
      + `</g>`,
    );
  }

  const sortedFrames = [...rawFrames].sort((a, b) => (a.depth || 0) - (b.depth || 0));
  if (sortedFrames.length > 0) {
    chunks.push(`<g class="svg-group-frames">`);
    for (const frame of sortedFrames) {
      const frameId = frame.id ?? frame.path;
      const x = Number.isFinite(frame.x) ? frame.x : 0;
      const y = Number.isFinite(frame.y) ? frame.y : 0;
      const width = Number.isFinite(frame.width) ? frame.width : 0;
      const height = Number.isFinite(frame.height) ? frame.height : 0;
      const depth = Math.min(frame.depth || 0, 4);
      const fill = palette.groupDepthFills[Math.min(depth, palette.groupDepthFills.length - 1)];
      const isSelected = selectedPath === frameId;
      const stroke = isSelected ? "#f4ab52" : palette.groupStroke;
      const label = frame.label || nodeByPath.get(frameId)?.displayName || frameId;
      const classLabel = frame.classLabel ? ` · ${frame.classLabel}` : "";
      chunks.push(
        `<g class="rf-group-frame depth-${depth}" data-id="${escapeXml(frameId)}" transform="translate(${fmtNum(x)}, ${fmtNum(y)})">`
        + `<title>${escapeXml(`${label}${classLabel}`)}</title>`
        + `<rect x="0" y="0" width="${fmtNum(width)}" height="${fmtNum(height)}" rx="12" ry="12" fill="${fill}" stroke="${stroke}" stroke-width="2" />`
        + `<rect x="0" y="0" width="${fmtNum(width)}" height="${fmtNum(Math.min(25, height))}" rx="10" ry="10" fill="${palette.groupHeaderFill}" stroke="${palette.groupHeaderStroke}" stroke-width="1" />`
        + `<text class="rf-group-title" x="12" y="16.5" fill="${palette.groupText}" font-family="system-ui, -apple-system, sans-serif" font-size="11" font-weight="700">${escapeXml(truncateText(`${label}${classLabel}`, Math.max(40, width - 24), 6.5))}</text>`
        + `</g>`,
      );
    }
    chunks.push(`</g>`);
  }

  if (renderedEdges.length > 0) {
    chunks.push(`<g class="svg-edges">`);
    for (const { edge, sourceNode, d } of renderedEdges) {
      const presentation = edgePresentation(edge, sourceNode, { english });
      const styleKey = edge.relation && EDGE_STYLE_BY_TYPE[edge.relation]
        ? edge.relation
        : (EDGE_STYLE_BY_TYPE[presentation.evidence] ? presentation.evidence : "declared");
      const edgeStyle = EDGE_STYLE_BY_TYPE[styleKey];
      const classes = `rf-edge ${edge.kind || "dataflow"}${edge.relation ? ` ${edge.relation}` : ""}${presentation.className || ""}`;
      const dashAttr = edgeStyle.dasharray ? ` stroke-dasharray="${edgeStyle.dasharray}"` : "";
      const opacityAttr = edgeStyle.opacity < 1 ? ` opacity="${edgeStyle.opacity}"` : "";
      chunks.push(
        `<path class="${escapeXml(classes)}" data-edge-id="${escapeXml(edge.id)}" data-evidence="${escapeXml(presentation.evidence)}" d="${d}" fill="none" stroke="${edgeStyle.stroke}" stroke-width="${fmtNum(presentation.width)}"${dashAttr}${opacityAttr} marker-end="url(#${edgeStyle.marker})">`
        + (presentation.hint ? `<title>${escapeXml(presentation.hint)}</title>` : "")
        + `</path>`,
      );
    }
    chunks.push(`</g>`);
  }

  if (modelNodes.length > 0) {
    chunks.push(`<g class="svg-nodes">`);
    for (const node of modelNodes) {
      const nodePath = node.path ?? node.id;
      const x = Number.isFinite(node.x) ? node.x : 0;
      const y = Number.isFinite(node.y) ? node.y : 0;
      const width = Number.isFinite(node.width) ? node.width : 220;
      const isOpenGroup = Boolean(node.isCollapsible && node.isExpanded);
      const height = nodeHeightOf(node);
      const typeClass = node.typeClass || "model";
      const colors = palette.nodeColors[typeClass] || palette.nodeColors.model;

      const lensEntry = lensEnabled ? nodeLens?.[nodePath] : null;
      const bound = lensEnabled ? (lensEntry?.bound || null) : null;
      const boundStyle = bound ? (palette.bounds[bound] || palette.bounds.unknown) : null;

      const isSelected = selectedPath === nodePath;
      const isComparisonChange = comparisonPaths && comparisonPaths.size > 0 && comparisonPaths.has(nodePath);
      const isComparisonStable = comparisonPaths && comparisonPaths.size > 0 && !comparisonPaths.has(nodePath);
      const isDimmed = (searchActive && !(matchedPaths?.has(nodePath))) || isComparisonStable;

      let stroke = colors.stroke;
      let strokeWidth = isOpenGroup ? 2 : 1.5;
      if (boundStyle && bound !== "unknown") stroke = boundStyle.stroke;
      if (isComparisonChange) {
        stroke = "#b96b16";
        strokeWidth = 3;
      }
      if (isSelected) {
        stroke = "#f4ab52";
        strokeWidth = 2.5;
      }

      const displayTitle = node.displayName || node.fullName || node.node?.name || nodePath;
      const fullTitle = node.fullName || displayTitle;
      const innerWidth = Math.max(40, width - 20);

      const badges = nodeBadges(node.node || node, language, node.childCount).map((badge) => ({
        text: badge.text,
        fill: badge.kind === "repeat" ? palette.repeatFill : palette.badgeFill,
        stroke: badge.kind === "repeat" ? palette.repeatBorder : palette.badgeBorder,
        color: badge.kind === "repeat" ? palette.repeatText : palette.badgeText,
        bold: badge.kind === "repeat",
      }));
      if (node.node?.attributes?.range) {
        badges.push({
          text: String(node.node.attributes.range),
          fill: "none",
          stroke: "none",
          color: palette.badgeText,
        });
      }
      if (node.node?.attributes?.operator_id) {
        badges.push({
          text: String(node.node.attributes.operator_id),
          fill: palette.formulaFill,
          stroke: palette.formulaBorder,
          color: palette.formulaText,
        });
      }
      if (lensEnabled && (activeLenses.has("compute") || activeLenses.has("memory")) && bound) {
        if (bound !== "unknown") {
          badges.push({
            text: bound.toUpperCase(),
            fill: boundStyle.fill,
            stroke: boundStyle.stroke,
            color: boundStyle.text,
            bold: true,
          });
        } else {
          badges.push({
            text: t(language, "diagram.boundUnknownShort"),
            fill: "none",
            stroke: palette.bounds.unknown.stroke,
            color: palette.bounds.unknown.text,
            dashed: true,
          });
        }
      }

      const metrics = lensEnabled ? (lensEntry?.metrics || {}) : {};
      const lensPills = [];
      if (lensEnabled) {
        for (const [id, label, val, isBytes] of [
          activeLenses.has("compute") && ["compute", "C", metrics.macsPerToken, false],
          activeLenses.has("memory") && ["memory", "M", metrics.memoryBytes, true],
          activeLenses.has("vram") && ["vram", "V", metrics.vramBytes, true],
        ].filter(Boolean)) {
          const text = val == null
            ? `${label} -`
            : `${label} ${isBytes ? formatBytes(val, { includeKib: true }) : formatMetric(val)}`;
          const lc = LENS_COLORS[id];
          lensPills.push({ text, fill: lc.fill, stroke: lc.color, color: lc.color });
        }
      }

      const classes = [
        "rf-model-node",
        typeClass,
        isSelected ? "selected" : "",
        isComparisonChange ? "comparison-change" : "",
        isComparisonStable ? "comparison-stable" : "",
        isDimmed ? "dimmed" : "",
        isOpenGroup ? "open-group" : "closed-group",
      ].filter(Boolean).join(" ");

      const boundAttr = lensEnabled ? ` data-bound="${escapeXml(bound || "unknown")}"` : "";
      const opacityAttr = isDimmed ? ` opacity="0.3"` : "";
      const accentStripe = boundStyle && bound !== "unknown"
        ? `<rect x="1.5" y="6" width="3.5" height="${fmtNum(Math.max(4, height - 12))}" rx="1.75" fill="${boundStyle.stroke}" />`
        : "";

      const contentParts = [
        `<title>${escapeXml(fullTitle)}</title>`,
        `<rect x="0" y="0" width="${fmtNum(width)}" height="${fmtNum(height)}" rx="10" ry="10" fill="${colors.fill}" stroke="${stroke}" stroke-width="${fmtNum(strokeWidth)}" />`,
        accentStripe,
        `<text class="rf-node-title" x="10" y="20" fill="${palette.text}" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="700">${escapeXml(truncateText(displayTitle, innerWidth, 7))}</text>`,
      ];

      let cursorY = 26;
      if (badges.length > 0 && height >= 46) {
        contentParts.push(renderPillRow(badges, 10, cursorY, innerWidth, 9.5));
        cursorY += 18;
      }
      if (!isOpenGroup && Array.isArray(node.metaLines)) {
        for (const line of node.metaLines) {
          if (cursorY + 12 > height - (lensPills.length > 0 ? 20 : 4)) break;
          contentParts.push(
            `<text class="rf-node-meta" x="10" y="${fmtNum(cursorY + 9)}" fill="${palette.muted}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">${escapeXml(truncateText(line, innerWidth, 6))}</text>`,
          );
          cursorY += 13;
        }
      }
      if (!isOpenGroup && lensPills.length > 0 && height >= 54) {
        const lensY = Math.max(cursorY, height - 22);
        contentParts.push(`<g class="diagram-lens-values">${renderPillRow(lensPills, 10, lensY, innerWidth, 9.5)}</g>`);
      }

      chunks.push(
        `<g class="${escapeXml(classes)}" data-id="${escapeXml(nodePath)}"${boundAttr}${opacityAttr} transform="translate(${fmtNum(x)}, ${fmtNum(y)})">`
        + contentParts.join("")
        + `</g>`,
      );
    }
    chunks.push(`</g>`);
  }

  chunks.push(`</svg>`);
  return chunks.join("\n");
}
