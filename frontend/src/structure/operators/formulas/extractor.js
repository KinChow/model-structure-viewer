// extractor.js —— node → counts 统一执行入口（docs/details/cost_counts.md）。
// FROM_NODE 提取器在 formulas/fromNode.js 定义，并由 formulas/index.js 在创建
// 注册表时同步接线，消除任何模块导入顺序依赖。

import { embedGatherCounts } from "./counts.js";
import { FORMULAS } from "./index.js";
import {
  LAYER_INDEX_RE,
  ROUTED_EXPERT_RE,
  VISION_PATH_RE,
  expertFractionFor,
  isVisionPath,
  layerIndexOf,
  staticWidth,
  tokensFor,
} from "./fromNode.js";

export {
  LAYER_INDEX_RE,
  ROUTED_EXPERT_RE,
  VISION_PATH_RE,
  expertFractionFor,
  isVisionPath,
  layerIndexOf,
  tokensFor,
};

/**
 * 计算单个算子节点的动作向量。
 * 分派 = FORMULAS[operator_id].fromNode 抽 ctx，.counts(ctx) 计价（flop_registry）。
 * @returns 动作向量；matrix 无法确定时返回 null（调用方计入 unknownComputePaths）。
 */
export function countsForNode(node, env = {}) {
  const { config, options = {}, path = "", bytesPerElement = 2 } = env;
  const operatorId = String(node?.attributes?.operator_id || "").toLowerCase();
  const type = String(node?.type || "").toLowerCase();
  if (type === "checkpoint-gaps" || node?.attributes?.execution_role === "diagnostic") {
    return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  }
  const kind = String(node?.attributes?.attention_kind || "").toLowerCase();
  const vision = node?.attributes?.modality === "vision";
  const phase = options.phase ?? "prefill";
  // Default workload: one image is encoded at prefill; subsequent autoregressive
  // decode steps consume the language KV/state, not fresh pixels. This applies to
  // the tower, internal merger and external projector alike. Capacity remains
  // resident in the separate weight ledger; do not charge execution weights
  // again in decode. A streaming workload with new frames needs an explicit
  // per-step image schedule before it can be estimated.
  if (vision && phase === "decode") {
    return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  }
  const activationMinSeq = Number(node?.attributes?.activation_min_sequence);
  if (!vision && Number.isFinite(activationMinSeq) && activationMinSeq > 0) {
    const prefixTokens = options.prefix ?? options.prefixTokens ?? null;
    const effectiveSeq = prefixTokens != null
      ? prefixTokens + (phase === "decode" ? 1 : (options.sequence ?? 1))
      : (options.sequence ?? 1);
    if (effectiveSeq < activationMinSeq) {
      return { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
    }
  }
  const tokens = tokensFor({
    batch: options.batch ?? 1,
    sequence: options.sequence ?? 1,
    phase,
    vision,
    visionTokens: node?.attributes?.vision_token_source === "patch_tokens"
      ? config?.visionPatchTokens || config?.visionTokens || 1
      : config?.visionTokens || 1,
  });

  // type=attention 是 nn.Module 容器（§2.4：不该挂融合 counts）。打分核在
  // sdpa / sparse / swa / compressed 叶上，走 FORMULAS[operator_id]。
  if (type === "attention") return null;

  // M11 bytes 补齐：embedding gather 是真实访存（每 token 读一行权重、写一行
  // hidden），但它是无 operatorId 的结构节点。gather 无 MACs，matrix 恒 0。
  if (type === "embedding") {
    const hidden = staticWidth(node?.output_shape) || config?.hiddenSize || 0;
    return embedGatherCounts({ tokens, hidden, bytesPerElement });
  }

  // 旧 isLinear 等价：无 operatorId 但 weight_shapes 含 ≥2 维形状的节点按 linear 计
  // （checkpoint 绑定叶的常见形态）；embed 排除以结构化路径判断（§3.2）。
  const isLinearNode = operatorId === "linear"
    || (!operatorId && Object.values(node?.weight_shapes || {}).some((shape) => Array.isArray(shape) && shape.length >= 2)
      && !/(^|\.)(patch_)?embed/.test(String(node?.id || path)));
  const effectiveOperatorId = isLinearNode ? "linear" : operatorId;

  const entry = FORMULAS[effectiveOperatorId];
  const fromNode = entry?.fromNode;
  if (!fromNode) {
    return effectiveOperatorId
      ? null
      : { matrix: 0, vector: 0, sfu: 0, bytes: { weights: 0, actIn: 0, actOut: 0 } };
  }
  const ctx = fromNode({ node, config, options, path, bytesPerElement, operatorId: effectiveOperatorId, kind, vision, phase, tokens });
  if (ctx == null) return null;
  return typeof entry.counts === "function" ? entry.counts(ctx) : null;
}
