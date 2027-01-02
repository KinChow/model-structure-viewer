// Standalone XML-valid SVG serializer for laid-out React Flow / ELK diagrams.
// Theme palettes and pure path/anchor geometry live in ./svgGeometry.js.
import { edgePresentation } from "./edgeStyle.js";
import { nodeBadges } from "./nodeBadges.js";
import { formatBytes, formatMetric } from "../formatters.js";
import { t } from "../i18n/format.js";
import {
  SVG_DARK_PALETTE,
  SVG_EDGE_STYLE_BY_TYPE,
  SVG_LENS_COLORS,
  SVG_LIGHT_PALETTE,
  buildFallbackBezier,
  escapeXml,
  fmtSvgNumber as fmtNum,
  resolvePortAnchor,
  roundedOrthoPath,
  truncateSvgText as truncateText,
} from "./svgGeometry.js";

export { escapeXml, roundedOrthoPath };

function toSet(value) {
  if (value instanceof Set) return value;
  if (Array.isArray(value)) return new Set(value);
  return null;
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

function collectSvgEdges(rawEdges, nodeByPath, frameById, expandPoint) {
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
  return renderedEdges;
}

function renderSvgFrames(rawFrames, nodeByPath, palette, selectedPath) {
  const sortedFrames = [...rawFrames].sort((a, b) => (a.depth || 0) - (b.depth || 0));
  if (sortedFrames.length === 0) return [];
  const chunks = [`<g class="svg-group-frames">`];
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
  return chunks;
}

function renderSvgEdges(renderedEdges, english) {
  if (renderedEdges.length === 0) return [];
  const chunks = [`<g class="svg-edges">`];
  for (const { edge, sourceNode, d } of renderedEdges) {
    const presentation = edgePresentation(edge, sourceNode, { english });
    const styleKey = edge.relation && SVG_EDGE_STYLE_BY_TYPE[edge.relation]
      ? edge.relation
      : (SVG_EDGE_STYLE_BY_TYPE[presentation.evidence] ? presentation.evidence : "declared");
    const edgeStyle = SVG_EDGE_STYLE_BY_TYPE[styleKey];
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
  return chunks;
}

function renderSvgNode(node, {
  palette,
  language,
  lensEnabled,
  nodeLens,
  activeLenses,
  comparisonPaths,
  matchedPaths,
  searchActive,
  selectedPath,
}) {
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
    badges.push({ text: String(node.node.attributes.range), fill: "none", stroke: "none", color: palette.badgeText });
  }
  if (node.node?.attributes?.operator_id) {
    badges.push({ text: String(node.node.attributes.operator_id), fill: palette.formulaFill, stroke: palette.formulaBorder, color: palette.formulaText });
  }
  if (lensEnabled && (activeLenses.has("compute") || activeLenses.has("memory")) && bound) {
    if (bound !== "unknown") {
      badges.push({ text: bound.toUpperCase(), fill: boundStyle.fill, stroke: boundStyle.stroke, color: boundStyle.text, bold: true });
    } else {
      badges.push({ text: t(language, "diagram.boundUnknownShort"), fill: "none", stroke: palette.bounds.unknown.stroke, color: palette.bounds.unknown.text, dashed: true });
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
      const lc = SVG_LENS_COLORS[id];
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

  return `<g class="${escapeXml(classes)}" data-id="${escapeXml(nodePath)}"${boundAttr}${opacityAttr} transform="translate(${fmtNum(x)}, ${fmtNum(y)})">`
    + contentParts.join("")
    + `</g>`;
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
  const palette = theme === "dark" ? SVG_DARK_PALETTE : SVG_LIGHT_PALETTE;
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
  const renderedEdges = collectSvgEdges(rawEdges, nodeByPath, frameById, expandPoint);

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

  const chunks = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${fmtNum(vbWidth)}" height="${fmtNum(vbHeight)}" viewBox="${fmtNum(vbX)} ${fmtNum(vbY)} ${fmtNum(vbWidth)} ${fmtNum(vbHeight)}">`,
    ...(titleText ? [`<title>${escapeXml(titleText)}</title>`] : []),
    renderMarkerDefs(),
    `<rect x="${fmtNum(vbX)}" y="${fmtNum(vbY)}" width="${fmtNum(vbWidth)}" height="${fmtNum(vbHeight)}" fill="${palette.background}" />`,
    ...(scenarioLabel ? [
      `<g class="svg-scenario-header">`
      + `<rect x="${fmtNum(vbX)}" y="${fmtNum(vbY)}" width="${fmtNum(vbWidth)}" height="${headerHeight}" fill="${palette.headerFill}" stroke="${palette.headerStroke}" stroke-width="1" />`
      + `<text x="${fmtNum(vbX + padding)}" y="${fmtNum(vbY + 23)}" fill="${palette.headerText}" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="700">${escapeXml(scenarioLabel)}</text>`
      + `</g>`,
    ] : []),
    ...renderSvgFrames(rawFrames, nodeByPath, palette, selectedPath),
    ...renderSvgEdges(renderedEdges, english),
  ];

  if (modelNodes.length > 0) {
    const nodeOpts = { palette, language, lensEnabled, nodeLens, activeLenses, comparisonPaths, matchedPaths, searchActive, selectedPath };
    chunks.push(`<g class="svg-nodes">`);
    for (const node of modelNodes) chunks.push(renderSvgNode(node, nodeOpts));
    chunks.push(`</g>`);
  }

  chunks.push(`</svg>`);
  return chunks.join("\n");
}
