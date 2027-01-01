// compute.js —— 成本主链（W5-1 切换）：查 FORMULAS counts 注册表（§3.1）。
// 旧 nodeMacs 分派链已删除；公式唯一来源是 structure/operators/formulas/（含 20 处
// legacy 镜像同步删除）。芯片参数不得进入本文件（§3.4，ERT 分离见 W5-2）。
import { countsForNode } from "../structure/operators/formulas/extractor.js";
import { graphParentId } from "../structure/graph/selectors.js";
import { graphWeightLedger, stateBytesForNode } from "./memory.js";
import { addActions, addNullable, unknownActions } from "./nullable.js";
import { walkStructure } from "./traverse.js";
function counterFor(config, options) {
  const visionTokens = (options.visionTokens ?? config?.visionTokens) || 1;
  const visionOptions = { ...options, vision: true, visionTokens };
  const visionConfig = options.visionTokens != null && config
    ? {
      ...config, visionTokens: options.visionTokens,
      visionPatchTokens: config.visionTokens && config.visionPatchTokens
        ? options.visionTokens * config.visionPatchTokens / config.visionTokens
        : config.visionPatchTokens,
    }
    : config;
  const stateOptions = { config, frameworkProfile: options.frameworkProfile };
  return (node) => {
    const attrs = node?.attributes;
    const vision = attrs?.modality === "vision";
    const execution = vision ? visionOptions : options;
    return countsForNode(node, {
      config: vision ? visionConfig : config,
      options: attrs?.state_elements != null
        ? { ...execution, stateBytesPerSequence: stateBytesForNode(attrs, 2, stateOptions) }
        : execution,
      path: node?.id || "",
      bytesPerElement: 2,
    });
  };
}

/** 节点矩阵 MACs；未实现算子返回 null（由 aggregate 的 unknown 链路接管）。 */
export function nodeMacs(node, config, options = {}) {
  return counterFor(config, options)(node)?.matrix ?? null;
}

function scaleActions(counts, multiplier) {
  const scale = (value) => (value == null ? null : value * multiplier);
  const matrix = scale(counts.matrix);
  const computeDtypes = counts.computeDtype
    ? { [counts.computeDtype]: matrix }
    : {};
  return {
    matrix,
    vector: scale(counts.vector),
    sfu: scale(counts.sfu),
    computeDtype: counts.computeDtype,
    computeDtypes,
    bytes: {
      weights: scale(counts.bytes.weights),
      actIn: scale(counts.bytes.actIn),
      actOut: scale(counts.bytes.actOut),
      kvRead: scale(counts.bytes.kvRead),
      indexRead: scale(counts.bytes.indexRead),
    },
  };
}

export function computeNodeCosts(graph, config, options = {}) {
  const rows = [];
  const count = counterFor(config, options);
  const weights = graphWeightLedger(graph);
  // A billed compound owns its execution. Still visit its children for
  // resident weights, communication and the inspector's per-node rows.
  walkStructure(graph, ({ node, path, parentId, multiplier, weightResident, diagnostic, parentContext: covered = false }) => {
    if (diagnostic) {
      rows.push({
        path, parentId, node, multiplier: 0, compute_macs: 0, macs_source: "diagnostic",
        actions: null,
        weightBytes: 0,
        estimate_status: "estimated",
      });
      return true;
    }
    const leaf = node.children.length === 0;
    const compound = !leaf && node.attributes.operator_id && node.attributes.billing_mode !== "children";
    const counts = !multiplier || covered || !(leaf || compound) ? null : count(node);
    const ownsExecution = !covered && (leaf || Boolean(counts));
    const macs = ownsExecution ? (counts?.matrix ?? null) : 0;
    const compute = multiplier === 0 ? 0 : macs == null ? null : macs * multiplier;
    const source = multiplier === 0 ? "not-compute" : covered || (!leaf && !ownsExecution) ? "aggregate"
      : !counts ? "unknown" : !leaf || counts.matrix > 0 ? "formula" : "not-compute";
    const rowActions = multiplier === 0 && leaf
      ? scaleActions({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 } }, 0)
      : ownsExecution
        ? (counts ? scaleActions(counts, multiplier) : unknownActions())
        : null;
    rows.push({
      path, parentId, node, multiplier, compute_macs: compute, macs_source: source,
      actions: rowActions,
      weightBytes: (weights.byPath.get(path) ?? 0) * weightResident,
      estimate_status: compute == null ? "unknown" : "estimated",
    });
    return covered || (!leaf && ownsExecution);
  });
  return rows;
}

function resolveParentKey(row, graph) {
  if (row.parentId !== undefined) return row.parentId;
  if (graph?.nodes) return graphParentId(graph, row.path);
  const dot = String(row.path || "").lastIndexOf(".");
  return dot > 0 ? row.path.slice(0, dot) : null;
}

/**
 * 为节点 Lens 计算包含自身的子树汇总。汇总值与 compute_macs 分离，
 * 后者仍表示执行叶子的成本并用于模型总量，避免父卡展示子树成本时重复计费。
 * 按 parent_id（图拓扑关系）后序汇总，不依赖运行时 ID 的点号格式。
 */
export function aggregateNodeCosts(rows = [], graph = null) {
  const aggregates = new Map(rows.map((row) => [row.path, {
    ...row,
    aggregate_macs: row.compute_macs,
    aggregate_weightBytes: row.weightBytes === undefined ? 0 : row.weightBytes,
    // M11-P0-4：子树 actions 汇总——父节点（actions=null）从子节点累加，
    // 使 lens 的父卡也能拿到 vector/sfu 计数（此前只有叶子有 actions）。
    aggregate_actions: row.actions ?? null,
    unknown_compute_paths: row.compute_macs == null ? [row.path] : [],
  }]));
  const parentByPath = new Map();
  for (const row of rows) {
    parentByPath.set(row.path, resolveParentKey(row, graph));
  }
  const depthCache = new Map();
  function depthOf(id) {
    if (depthCache.has(id)) return depthCache.get(id);
    const seen = new Set([id]);
    let depth = 0;
    let cursor = parentByPath.get(id);
    while (cursor != null && aggregates.has(cursor) && !seen.has(cursor)) {
      if (depthCache.has(cursor)) {
        depth += 1 + depthCache.get(cursor);
        break;
      }
      seen.add(cursor);
      depth += 1;
      cursor = parentByPath.get(cursor);
    }
    depthCache.set(id, depth);
    return depth;
  }
  const byDepth = [];
  for (const row of rows) {
    const depth = depthOf(row.path);
    (byDepth[depth] ??= []).push(row);
  }
  for (let depth = byDepth.length - 1; depth >= 1; depth -= 1) {
    for (const row of byDepth[depth] || []) {
      const parentPath = parentByPath.get(row.path);
      const parent = parentPath != null ? aggregates.get(parentPath) : null;
      if (!parent) continue;
      const current = aggregates.get(row.path);
      parent.aggregate_macs = addNullable(parent.aggregate_macs, current.aggregate_macs);
      parent.aggregate_weightBytes = addNullable(parent.aggregate_weightBytes, current.aggregate_weightBytes);
      parent.aggregate_actions = addActions(parent.aggregate_actions, current.aggregate_actions);
      if (current.unknown_compute_paths.length > 0) {
        parent.unknown_compute_paths.push(...current.unknown_compute_paths);
      }
    }
  }
  return rows.map((row) => aggregates.get(row.path));
}
