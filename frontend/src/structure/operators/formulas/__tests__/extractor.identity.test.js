// T4：整模型 matrix 量级。无 header 时期望侧 walk 图声明（graphWeightCapacity），
// 不走 config 闭式。N_eff = 图声明元素 − embedding − 无 MAC 的 norm 权重
// − MTP（repeat=0）+ (tie ? embedding : 0)；MoE routed 的 k/E 已在 counts 侧。
// 注意力 scores/context 无对应权重元素，按 scoredPairs 另加。
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromConfig } from "../../../buildStructure.js";
import { countsForNode, isVisionPath, ROUTED_EXPERT_RE } from "../extractor.js";
import { childRepeatMultiplier, walkStructure } from "../../../../cost/traverse.js";
import { declaredElementsForHeader, graphWeightCapacity } from "../../../../cost/memory.js";
import { normalizeConfig } from "../../../config/normalize.js";
import { graphRoot } from "../../../graph/selectors.js";
import { attentionScheduleOf } from "../../../layers/schedule.js";
import { scoredPairs, dsv4VisibleKeys } from "../counts.js";
import { logicalParameterTotalFromHeader, quantizationConfigOf } from "../../../../cost/quantBytes.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../../../..");
const T = 128;

// 校准状态（2026-09-08 二次收敛）：score 项 2× 双计修复 + normsTerm 修层后，
// 全部 21 个 MoE 行 |ratio-1| <= 1.7%，MiniMax-M2.7 / GLM-4.7 精确闭合。
// dense 字段组合由 T4b 合成变体覆盖（GQA/tied/headDim 推导/MoE+shared，全部精确闭合）。
// 残差归因：V4 打分项按 compress_ratio 分层后，C4 期望侧与叶同用 min(T, index_topk)
// 因果三角；SWA 走窗口夹紧三角，C128 走 T·visible 矩形。T4 剥 embedding/norm
// 是因为 gather/norm 无 MAC；访存与 SFU 不在本账本。
// W5（2026-09-09）验收收口：容差从 0.02 收到 **0.005**，REGISTERED **清空**。
// 归零路径（每一条都有实测证据，不是放宽容差）：
// - GLM-5.3-Flash 1.0904 → 0.999x：ops 模板 glm5_next KDA 两处宽度错（低秩
//   decay、out_proj 输入宽）+ derivedWeights 的 DSA 分支 model_type 白名单漏
//   glm5_next（11 个 DSA 层退回泛化 GQA，单层多算 1.449e8）。
// - Kimi-K3 1.0437 → 0.9994：latent MoE 的 down/up 投影是每层一份、全 token
//   激活，期望侧此前把它并进 routedN 一起乘 k/E，少算 (1-k/E) 份。
// - MiniMax-M3 1.0279 → 0.9995：块稀疏 selected 未夹到可见长度（S=128 而
//   17 块 x 128 = 2176），打分对数虚高。
// - V4-Flash-Vision-Exp / Kimi-K2 系：原登记值等于或宽于默认容差，实测均在
//   0.5% 内，属无效登记，一并移除。
// 残留 0.2%-0.5% 的行不把 embedding/norm 乘进 matrix；那两条走 bytes+SFU 身份。
// DSV4 打分项：SWA = dsv4VisibleKeys + scoredPairs；C4 = min(T, topk) + scoredPairs
// （对齐叶 dsv4_sparse_mla）；C128 = T·visible 矩形（dsv4CompressedAttentionCounts）。
const TOLERANCE = 0.005;
const REGISTERED = {};

// T4 期望侧构建器（M8-V2 抽取共享）：文本域 = 非视觉参数 × T + 打分式层注意力 matmul；
// 视觉域 = 视觉参数 × 视觉 token 数 + 视觉块注意力 matmul。
function declaredElementsByDomain(graph) {
  let text = 0;
  let vision = 0;
  let visionTower = 0;
  let visionDownsample = 0;
  let embedding = 0;
  let mtp = 0;
  let norm = 0;
  let routed = 0;
  walkStructure(graph, ({ node, multiplier }) => {
    if (multiplier === 0) return;
    const declaration = node?.attributes?.weightMatrices;
    if (!Array.isArray(declaration) || declaration.length === 0) return;
    let n = 0;
    for (const group of declaration) {
      if (group.shared) continue;
      n += (group.count ?? 1) * (group.matrices ?? 1) * (group.out || 0) * (group.in || 0);
    }
    if (n <= 0) return;
    const id = String(node?.id || "");
    const op = String(node?.attributes?.operator_id || node?.type || "");
    const elements = n * multiplier;
    if (/(^|\.)embed(_tokens)?$/.test(id) || node?.type === "embedding") embedding += elements;
    else if (isVisionPath(id) || node?.attributes?.modality === "vision") {
      // Learned visual position tables are read and added, never multiplied
      // by a dense matrix. Their capacity belongs to the weight ledger, not
      // to the expected MAC coefficient.
      if (op === "vision_position") return;
      vision += elements;
      if (node?.attributes?.vision_token_source === "patch_tokens") visionTower += elements;
      if (op === "vision_downsample") visionDownsample += elements;
    }
    else if (/(^|\.)mtp(\.|$)/.test(id)) mtp += elements;
    else if (/norm/.test(op) || /norm/.test(id)) norm += elements;
    else if (ROUTED_EXPERT_RE.test(id) || op === "fused_moe_mlp") routed += elements;
    else text += elements;
  });
  return { text, vision, visionTower, visionDownsample, embedding, mtp, norm, routed };
}

function extraMatmulWithoutWeights(normalized, T) {
  const densePairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: T });
  const heads = normalized.attentionHeads || 0;
  const dim = normalized.headDim || 0;
  const vDim = normalized.valueHeadDim || dim;
  const schedule = attentionScheduleOf(normalized);
  const layers = normalized.layers || 0;
  let score = 0;
  let state = 0;
  const kd = normalized.linearKeyDim || dim;
  const vh = normalized.linearValueHeads || heads;
  const vd = normalized.linearValueDim || dim;
  const ratios = normalized.compressRatios || [];
  for (let i = 0; i < layers; i++) {
    const kind = schedule?.[i] || "gqa";
    if (kind === "linear") {
      state += T * 3 * vh * vd * kd;
      continue;
    }
    let pairs = densePairs;
    if (kind === "dsv4") {
      const ratio = ratios[i] ?? 0;
      if (ratio === 4) {
        // 叶 dsv4_sparse_mla：selected = min(T, index_topk)，因果三角。
        // 窗口混合读只进 bytes，不进 matrix（与 sparseLeafAttentionCounts 一致）。
        const selected = Math.min(T, normalized.dsaIndexTopk || T);
        pairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: selected });
      } else if (ratio > 4) {
        const keys = dsv4VisibleKeys({ sequence: T, phase: "prefill", ratio, slidingWindow: normalized.slidingWindow });
        score += heads * T * keys * (dim + vDim);
        continue;
      } else {
        const keys = dsv4VisibleKeys({ sequence: T, phase: "prefill", ratio, slidingWindow: normalized.slidingWindow });
        pairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: keys });
      }
    } else if (kind === "qsa") {
      const selected = Math.min(T, normalized.qsaIndexerBudget || normalized.dsaIndexTopk || T);
      pairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: selected });
    } else if (kind === "sparse") {
      const selectedBlocks = (normalized.sparseTopkBlocks || 0) + (normalized.sparseInitBlock || 0) + (normalized.sparseLocalBlock || 0);
      const selected = Math.min(T, selectedBlocks * (normalized.sparseBlockSize || 1));
      pairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: selected });
    }
    const isMlaKind = (kind === "mla" || kind === "qsa") && (normalized.kvLoraRank || 0) > 0;
    const isHybridMla = kind === "qsa" && (normalized.hybridMlaKvLoraRank || 0) > 0;
    const mlaDim = isHybridMla && normalized.hybridMlaQkNopeHeadDim && normalized.hybridMlaQkRopeHeadDim
      ? normalized.hybridMlaQkNopeHeadDim + normalized.hybridMlaQkRopeHeadDim
      : isMlaKind && normalized.qkNopeHeadDim && normalized.qkRopeHeadDim
        ? normalized.qkNopeHeadDim + normalized.qkRopeHeadDim
        : dim;
    const layerVDim = isHybridMla && normalized.hybridMlaVHeadDim ? normalized.hybridMlaVHeadDim : vDim;
    const layerType = String(normalized.textConfig?.layer_types?.[i] || normalized.raw?.layer_types?.[i] || "").toLowerCase();
    const isSliding = kind === "mla" && layerType.includes("sliding");
    const layerHeads = isHybridMla && normalized.hybridMlaHeads
      ? normalized.hybridMlaHeads
      : isSliding && normalized.swaAttentionHeads ? normalized.swaAttentionHeads : heads;
    if (isSliding && normalized.slidingWindow > 0) {
      pairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: Math.min(T, normalized.slidingWindow) });
    }
    score += layerHeads * pairs * (mlaDim + layerVDim);
  }
  const loopCycles = normalized.loopCycles || 1;
  const loopLayers = normalized.loopLayers || 0;
  if (loopCycles > 1 && loopLayers > 0) {
    const replayPasses = loopCycles - 1;
    const selectedGlobal = Math.min(T, normalized.dsaIndexTopk || T);
    const globalPairs = scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: selectedGlobal });
    const swaWindow = normalized.loopSwaWindow || 0;
    const localPairs = swaWindow > 0
      ? scoredPairs({ phase: "prefill", queryTokens: T, keyTokens: Math.min(T, swaWindow) })
      : 0;
    score += replayPasses * loopLayers * heads * (globalPairs + localPairs) * (dim + vDim);
  }
  return score + state;
}

function textExpectedSide(graph, normalized, T) {
  const parts = declaredElementsByDomain(graph);
  const kOverE = normalized.experts && normalized.expertsPerToken
    ? normalized.expertsPerToken / normalized.experts
    : 1;
  const nEff = parts.text + parts.routed * kOverE + (normalized.tieWordEmbeddings ? parts.embedding : 0);
  return { textMatrix: nEff * T + extraMatmulWithoutWeights(normalized, T), nEff };
}

function visionExpectedSide(graph, normalized, V) {
  const parts = declaredElementsByDomain(graph);
  const blocks = normalized.visionLayers || 0;
  const heads = normalized.visionAttentionHeads || 0;
  const dim = normalized.visionHeadDim || 0;
  const hasPatchTokenTower = graph.nodes.some(node =>
    node.attributes?.vision_token_source === "patch_tokens");
  const towerTokens = hasPatchTokenTower ? (normalized.visionPatchTokens || V) : V;
  const towerPairs = scoredPairs({
    phase: "prefill", queryTokens: towerTokens, keyTokens: towerTokens, causal: false,
  });
  // A GLM-5.3-Flash vision downsample stores a 2x2 Conv2d kernel.  Its
  // parameter declaration contains merge_size² input positions, but the
  // forward emits one token per spatial merge, so its MACs are weighted by
  // V / merge_size² rather than by V like ordinary token-wise projections.
  const mergeSize = Math.max(normalized.visionMergeSize || 1, 1);
  const downsampleCorrection = parts.visionDownsample * towerTokens
    * (1 - 1 / (mergeSize * mergeSize));
  return parts.visionTower * towerTokens
    - downsampleCorrection
    + (parts.vision - parts.visionTower) * V
    + blocks * heads * towerPairs * 2 * dim;
}

test("T4 整模型恒等式：全模板容差断言（超差仅限已登记建模边界）", async () => {
  const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models/catalog.json"), "utf8"));
  const rows = [];
  let unknownTotal = 0;

  for (const entry of catalog.models) {
    if (entry.structure_mode === "checkpoint-skeleton") continue;
    const config = JSON.parse(await fs.readFile(path.join(repoRoot, "models", entry.config_path), "utf8"));
    const normalized = normalizeConfig(config);
    const structure = buildStructureFromConfig(config, { modelId: entry.model_id, source: "identity-test" });
    const V = normalized.visionTokens || 0;

    let totalMatrix = 0;
    let unknown = 0;
    // P7（步骤 7）：手写树栈遍历换成 graphRoot 图视图（root_id 契约字段）——
    // 节点 id / repeat / children 语义不变。
    const stack = [{ node: graphRoot(structure.graph), multiplier: 1 }];
    while (stack.length > 0) {
      const { node, multiplier } = stack.pop();
      const children = node?.children || [];
      if (children.length > 0) {
        const repeatHandled = children.some((child) => Number.isFinite(child?.repeat));
        const childMultiplier = childRepeatMultiplier(node, multiplier, { repeatHandled });
        for (const child of children) stack.push({ node: child, multiplier: childMultiplier });
        continue;
      }
      // 双 token 域（M8-V2）：vision 域叶子用视觉 token 数，文本域用 sequence
      const inVision = isVisionPath(node?.id);
      const fresh = countsForNode(node, {
        config: normalized,
        options: inVision
          ? { batch: 1, sequence: V, phase: "prefill", vision: true, visionTokens: V }
          : { batch: 1, sequence: T, phase: "prefill" },
        path: node?.id || "",
        bytesPerElement: 2,
      });
      if (node?.type === "embedding") continue; // 查表无 MAC；bytes 缺口登记于 §10
      if (fresh == null || fresh.matrix == null) { unknown += 1; continue; }
      totalMatrix += fresh.matrix * multiplier;
    }
    unknownTotal += unknown;

    const { textMatrix } = textExpectedSide(structure.graph, normalized, T);
    const visionMatrix = normalized.hasVision && V > 0 ? visionExpectedSide(structure.graph, normalized, V) : 0;
    const expected = textMatrix + visionMatrix;
    const ratio = expected > 0 ? totalMatrix / expected : null;
    rows.push({ model: entry.model_id, totalMatrix, expected, ratio, unknown, moe: Boolean(normalized.experts), isVision: normalized.hasVision });
  }

  for (const r of rows) {
    console.error(`${r.model.padEnd(38)} ratio=${r.ratio == null ? "n/a" : r.ratio.toFixed(4)} matrix=${r.totalMatrix.toExponential(3)} unknown=${r.unknown}`);
  }
  console.error(`unknown 叶子总数: ${unknownTotal}`);
  assert.ok(rows.length >= 50, "模型覆盖不足（应含 vision 域）");
  // M8-V2 收官：全部模型断言（vision 行用 REGISTERED 覆盖已知结构缺口）
  const bad = rows.filter((r) => r.ratio == null || Math.abs(r.ratio - 1) > (REGISTERED[r.model] ?? TOLERANCE));
  if (bad.length > 0) console.error("超容差:\n" + bad.map((r) => `${r.model}: ratio=${r.ratio == null ? "n/a" : r.ratio.toFixed(4)}`).join("\n"));
  assert.deepEqual(bad.map((r) => r.model), [], "恒等式超差须先归因：要么修 counts/图声明，要么登记为建模边界并写入 REGISTERED");
});

// S3：模板图声明逻辑元素对 header-truth.json 中的逻辑元素。
// 期望侧是外部 oracle（@huggingface/hub parseSafetensorsMetadata 一次性产物），
// 不是 counts 实现。Kimi-K3 使用 skeleton-truth.json。
// 未量化：header.parameterTotal 即逻辑 Σnumel。
// 量化：parameterCount 按 dtype 解包（GPTQ I32×8 扣 qzeros、NVFP4 I8×2、
// 跳过 scale 桶），再打 out×in；packing numel 不当逻辑参数量。
// 图侧：config MTP 不是实例。sidecar mtp_tensor_count>0 才计入投机头
//（vLLM load_weights 扫 checkpoint key；缺席 = 空声明）。
const HEADER_SKIP = new Set(["moonshotai/Kimi-K3"]);
const HEADER_TOLERANCE = 0.02;
const HEADER_REGISTERED = {};

function isQuantizedConfig(config) {
  return Boolean(quantizationConfigOf(config));
}

test("S3 模板图声明对 header 逻辑元素", async () => {
  const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models/catalog.json"), "utf8"));
  const rows = [];
  for (const entry of catalog.models) {
    if (entry.structure_mode === "checkpoint-skeleton" || HEADER_SKIP.has(entry.model_id)) continue;
    const modelDir = path.join(repoRoot, "models", path.dirname(entry.config_path));
    const skeletonSidecar = path.join(modelDir, "skeleton-truth.json");
    const headerSidecar = path.join(modelDir, "header-truth.json");
    let header;
    try {
      header = JSON.parse(await fs.readFile(skeletonSidecar, "utf8"));
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      header = JSON.parse(await fs.readFile(headerSidecar, "utf8"));
    }
    assert.ok(Number.isFinite(header.parameterTotal) && header.parameterTotal > 0, entry.model_id);
    const config = JSON.parse(await fs.readFile(path.join(repoRoot, "models", entry.config_path), "utf8"));
    const structure = buildStructureFromConfig(config, { modelId: entry.model_id, source: "header-truth-identity" });
    const quantized = isQuantizedConfig(config);
    const expected = quantized
      ? logicalParameterTotalFromHeader(header, quantizationConfigOf(config))
      : header.parameterTotal;
    const { declared, includeMtp } = declaredElementsForHeader(structure.graph, header);
    const ratio = expected > 0 ? declared / expected : null;
    rows.push({
      model: entry.model_id,
      quantized,
      graph: declared,
      header: expected,
      packing: header.parameterTotal,
      includeMtp,
      ratio,
    });
  }
  for (const r of rows) {
    console.error(`${r.model.padEnd(38)} ${r.quantized ? "quant" : "bf16 "} ${r.includeMtp ? "mtp " : "stem"} logical=${r.header == null ? "n/a" : r.header.toExponential(3)} packing=${r.packing.toExponential(3)} graph=${r.graph.toExponential(3)} ratio=${r.ratio == null ? "n/a" : r.ratio.toFixed(4)}`);
  }
  assert.ok(rows.length > 0);

  const bad = rows.filter((r) => {
    const slack = HEADER_REGISTERED[r.model] ?? HEADER_TOLERANCE;
    return r.ratio == null || Math.abs(r.ratio - 1) > slack;
  });
  if (bad.length > 0) {
    console.error("S3 超容差:\n" + bad.map((r) => `${r.model}: ratio=${r.ratio == null ? "n/a" : r.ratio.toFixed(4)} graph=${r.graph} logical=${r.header}`).join("\n"));
  }
  assert.deepEqual(bad.map((r) => r.model), [], "图声明元素与 header 逻辑元素超差：先查声明漏计 / 解包因子 / tied embedding；MTP 空声明应被 header 否决");
});

// T4b：合成配置精确对账。目录内无纯 dense 模型（见 T4 注），dense 字段组合
// 由合成变体覆盖：GQA、tied embeddings、headDim 推导、MoE+shared。
  // 恒等式仍是独立 oracle：期望侧 walk 图声明，不读 counts 实现。
function syntheticIdentity(name, config, { tie = false, moe = false } = {}) {
  const normalized = normalizeConfig(config);
  const T = 64;
  const structure = buildStructureFromConfig(config, { modelId: name, source: "identity-test" });
  let totalMatrix = 0;
  let unknown = 0;
  // P7（步骤 7）：同上，栈遍历起点换成 graphRoot 图视图。
  const stack = [{ node: graphRoot(structure.graph), multiplier: 1 }];
  while (stack.length > 0) {
    const { node, multiplier } = stack.pop();
    const children = node?.children || [];
    if (children.length > 0) {
      const childMultiplier = childRepeatMultiplier(node, multiplier);
      for (const child of children) stack.push({ node: child, multiplier: childMultiplier });
      continue;
    }
    const fresh = countsForNode(node, { config: normalized, options: { batch: 1, sequence: T, phase: "prefill" }, path: node?.id || "", bytesPerElement: 2 });
    if (node?.type === "embedding") continue; // 查表无 MAC
    if (fresh == null || fresh.matrix == null) { unknown += 1; continue; }
    totalMatrix += fresh.matrix * multiplier;
  }
  const parts = declaredElementsByDomain(structure.graph);
  const kOverE = normalized.experts && normalized.expertsPerToken
    ? normalized.expertsPerToken / normalized.experts
    : 1;
  let nEff = parts.text + parts.routed * kOverE + (tie ? parts.embedding : 0);
  const expected = nEff * T + extraMatmulWithoutWeights(normalized, T);
  const ratio = totalMatrix / expected;
  console.error(`${name}: counts=${totalMatrix} expected=${expected} ratio=${ratio.toFixed(4)} unknown=${unknown}`);
  assert.equal(unknown, 0, `${name} 不应有 unknown 叶子`);
  assert.ok(Math.abs(ratio - 1) < 0.02, `${name} 恒等式失败: ratio=${ratio.toFixed(4)}`);
}

test("T4b 合成 dense 恒等式：GQA untied 基线", () => {
  syntheticIdentity("synthetic-dense-gqa", {
    model_type: "qwen3", architectures: ["Qwen3ForCausalLM"],
    hidden_size: 256, num_hidden_layers: 4, num_attention_heads: 8,
    num_key_value_heads: 4, head_dim: 32, intermediate_size: 512,
    vocab_size: 1000, tie_word_embeddings: false,
  });
});

test("T4b 合成 dense 恒等式：tied embeddings", () => {
  // tie 后 lm_head 与 embedding 共享权重；图声明 lm_head 标 shared 不计入容量，
  // 但 lm_head matmul 真实发生 → 期望侧加回 embeddingTerm
  syntheticIdentity("synthetic-dense-tied", {
    model_type: "qwen3", architectures: ["Qwen3ForCausalLM"],
    hidden_size: 256, num_hidden_layers: 4, num_attention_heads: 8,
    num_key_value_heads: 4, head_dim: 32, intermediate_size: 512,
    vocab_size: 1000, tie_word_embeddings: true,
  }, { tie: true });
});

test("T4b 合成 dense 恒等式：headDim 由 hidden/heads 推导", () => {
  // 无 head_dim 字段：真实 dense 模型常见形态（llama 系），headDim=256/8=32。
  // 步骤 2 后 llama 无精确别名（不伪造结构），fixture 用已适配的 qwen3 等价
  // 表达同一意图——headDim 推导是 config 级判据，与家族名无关。
  syntheticIdentity("synthetic-dense-derived-dim", {
    model_type: "qwen3", architectures: ["Qwen3ForCausalLM"],
    hidden_size: 256, num_hidden_layers: 4, num_attention_heads: 8,
    num_key_value_heads: 2, intermediate_size: 512,
    vocab_size: 1000, tie_word_embeddings: false,
  });
});

test("bytes+SFU 身份：embedding gather 行拷贝、RMSNorm 有 sfu 与 weight bytes、matrix 均为 0", () => {
  const config = {
    model_type: "qwen3", architectures: ["Qwen3ForCausalLM"],
    hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4,
    num_key_value_heads: 4, head_dim: 16, intermediate_size: 128,
    vocab_size: 256, tie_word_embeddings: true, rms_norm_eps: 1e-6,
  };
  const normalized = normalizeConfig(config);
  const structure = buildStructureFromConfig(config, { modelId: "synthetic-bytes-sfu", source: "identity-test" });
  const B = 2;
  let embedBytes = 0;
  let embedMatrix = 0;
  let normSfu = 0;
  let normWeightBytes = 0;
  let normMatrix = 0;
  const stack = [{ node: graphRoot(structure.graph), multiplier: 1 }];
  while (stack.length > 0) {
    const { node, multiplier } = stack.pop();
    const children = node?.children || [];
    if (children.length > 0) {
      const repeatHandled = children.some((child) => Number.isFinite(child?.repeat));
      const childMultiplier = childRepeatMultiplier(node, multiplier, { repeatHandled });
      for (const child of children) stack.push({ node: child, multiplier: childMultiplier });
      continue;
    }
    const fresh = countsForNode(node, {
      config: normalized,
      options: { batch: 1, sequence: T, phase: "prefill" },
      path: node?.id || "",
      bytesPerElement: B,
    });
    if (!fresh) continue;
    const id = String(node?.id || "");
    const op = String(node?.attributes?.operator_id || node?.type || "");
    if (node?.type === "embedding" || /(^|\.)embed(_tokens)?$/.test(id)) {
      embedMatrix += (fresh.matrix || 0) * multiplier;
      embedBytes += ((fresh.bytes?.actIn || 0) + (fresh.bytes?.actOut || 0)) * multiplier;
    }
    if (/norm/.test(op) || /norm/.test(id)) {
      normMatrix += (fresh.matrix || 0) * multiplier;
      normSfu += (fresh.sfu || 0) * multiplier;
      normWeightBytes += (fresh.bytes?.weights || 0) * multiplier;
    }
  }
  const hidden = normalized.hiddenSize;
  assert.equal(embedMatrix, 0);
  assert.equal(embedBytes, 2 * T * hidden * B);
  assert.equal(normMatrix, 0);
  assert.ok(normSfu > 0, "RMSNorm 必须计 rsqrt SFU");
  assert.ok(normWeightBytes > 0, "RMSNorm 必须计 scale 权重流量");
});

test("T4b 合成 MoE 恒等式：routed k/E 缩放 + shared expert", () => {
  // MoE 小配置：routed 每 token 只算 k/E，shared expert 每 token 全算，
  // sharedI 无显式字段 → normalize 回退 moeI（与 R1/GLM-5.x 收敛结论一致）
  syntheticIdentity("synthetic-moe-shared-tied", {
    model_type: "qwen3_moe", architectures: ["Qwen3MoeForCausalLM"],
    hidden_size: 128, num_hidden_layers: 2, num_attention_heads: 4,
    num_key_value_heads: 2, head_dim: 32, moe_intermediate_size: 64,
    num_experts: 8, num_experts_per_token: 2, num_shared_experts: 1,
    intermediate_size: 128, vocab_size: 500, tie_word_embeddings: true,
  }, { tie: true, moe: true });
});
