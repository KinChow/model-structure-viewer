// compute.js —— 成本主链（W5-1 切换）：查 FORMULAS counts 注册表（§3.1）。
// 旧 nodeMacs 分派链已删除；公式唯一来源是 structure/operators/formulas/（含 20 处
// legacy 镜像同步删除）。芯片参数不得进入本文件（§3.4，ERT 分离见 W5-2）。
import { countsForNode } from "../structure/operators/formulas/extractor.js";
import { graphWeightLedger, stateBytesForNode } from "./memory.js";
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
  return {
    matrix: scale(counts.matrix),
    vector: scale(counts.vector),
    sfu: scale(counts.sfu),
    computeDtype: counts.computeDtype,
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
  walkStructure(graph, ({ node, path, multiplier, weightResident, diagnostic, parentContext: covered = false }) => {
    if (diagnostic) {
      rows.push({
        path, node, multiplier: 0, compute_macs: 0, macs_source: "diagnostic",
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
    rows.push({
      path, node, multiplier, compute_macs: compute, macs_source: source,
      actions: multiplier === 0 && leaf
        ? scaleActions({ matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 } }, 0)
        : ownsExecution && counts ? scaleActions(counts, multiplier) : null,
      weightBytes: (weights.byPath.get(path) ?? 0) * weightResident,
      estimate_status: compute == null ? "unknown" : "estimated",
    });
    return covered || (!leaf && ownsExecution);
  });
  return rows;
}

function addNullable(left, right) {
  if (left == null || right == null) return null;
  return left + right;
}

/** 子树动作向量汇总：任一分量未知 → 整体未知（与 addNullable 同纪律）。 */
function addActions(left, right) {
  if (left == null) return right;
  if (right == null) return left;
  return {
    matrix: addNullable(left.matrix, right.matrix),
    vector: addNullable(left.vector, right.vector),
    sfu: addNullable(left.sfu, right.sfu),
    bytes: {
      weights: addNullable(left.bytes?.weights, right.bytes?.weights),
      actIn: addNullable(left.bytes?.actIn, right.bytes?.actIn),
      actOut: addNullable(left.bytes?.actOut, right.bytes?.actOut),
      kvRead: addNullable(left.bytes?.kvRead, right.bytes?.kvRead),
      indexRead: addNullable(left.bytes?.indexRead, right.bytes?.indexRead),
    },
  };
}

/**
 * 为节点 Lens 计算包含自身的子树汇总。汇总值与 compute_macs 分离，
 * 后者仍表示执行叶子的成本并用于模型总量，避免父卡展示子树成本时重复计费。
 */
export function aggregateNodeCosts(rows = []) {
  const aggregates = new Map(rows.map((row) => [row.path, {
    ...row,
    aggregate_macs: row.compute_macs,
    aggregate_weightBytes: row.weightBytes === undefined ? 0 : row.weightBytes,
    // M11-P0-4：子树 actions 汇总——父节点（actions=null）从子节点累加，
    // 使 lens 的父卡也能拿到 vector/sfu 计数（此前只有叶子有 actions）。
    aggregate_actions: row.actions ?? null,
  }]));
  const byDepth = [];
  for (const row of rows) {
    const depth = row.path.split(".").length;
    (byDepth[depth] ??= []).push(row);
  }
  for (let depth = byDepth.length - 1; depth > 1; depth -= 1) {
    for (const row of byDepth[depth] || []) {
      const parentPath = row.path.slice(0, row.path.lastIndexOf("."));
      const parent = aggregates.get(parentPath);
      if (!parent) continue;
      const current = aggregates.get(row.path);
      parent.aggregate_macs = addNullable(parent.aggregate_macs, current.aggregate_macs);
      parent.aggregate_weightBytes = addNullable(parent.aggregate_weightBytes, current.aggregate_weightBytes);
      parent.aggregate_actions = addActions(parent.aggregate_actions, current.aggregate_actions);
    }
  }
  return rows.map((row) => aggregates.get(row.path));
}
