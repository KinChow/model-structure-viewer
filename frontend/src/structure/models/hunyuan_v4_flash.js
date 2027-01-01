// 对标 tencent/Hy4.1-flash & tencent/Hy4.1-flash-INT4（HYV4FlashForConditionalGeneration）
// - 42 主干层 = 12 稀疏压缩索引 Gated MLA（32 头）+ 30 滑窗 Gated MLA（64 头，window=512）
// - Engram 配置 1-based [2,12,22,32] 在本架构入口转为 0-based [1,11,21,31]，保留 DeepSeek 零基规则
// - 4-stream iHC（hc_mult=4）+ Latent MoE（512 专家，16 激活，routed_expert_hidden_size=1536）
// - 独立 27 层 ViT（vit）+ perceive 投影器（hunyuan_v4_vision.js）
// - 独立 5 层 DFly 草稿分支（hunyuan_v4_dfly.js）
import { networkSpecWithDraft } from "./common.js";
import { hyVisionTowerModule } from "./hunyuan_v4_vision.js";
import { dflyDraftModule } from "./hunyuan_v4_dfly.js";
import { multimodalEntry } from "../layers/multimodalEntry.js";
import { decoderStackNetwork } from "../layers/decoderStack.js";
import { embeddingModule } from "../layers/embedding.js";
import { lmHeadModule } from "../layers/outputHead.js";
import { rmsNormModule } from "../layers/norm.js";
import { hfLayersAttr } from "../archs/index.js";

/**
 * Convert Hy4.1's 1-based `engram_layer_ids` ([2,12,22,32]) into 0-based
 * physical layer indices ([1,11,21,31]) and compute exact per-layer hash-table
 * row counts from `engram_layer_head_vocab_sizes`. Isolated to this builder so
 * DeepSeek V4.1 keeps its 0-based convention.
 */
export function normalizeHyEngram(normalized) {
  const rawIds = Array.isArray(normalized.engramLayerIds) ? normalized.engramLayerIds : [];
  const headVocabs = normalized.engramLayerHeadVocabSizes || {};
  const zeroBasedIds = [];
  const numEmbeddings = [];
  for (const cfgId of rawIds) {
    const idx = Number(cfgId);
    if (!Number.isFinite(idx) || idx < 1) continue;
    zeroBasedIds.push(idx - 1);
    const groups = headVocabs[String(idx)];
    const rows = Array.isArray(groups)
      ? groups.flat(2).reduce((sum, v) => sum + (Number.isFinite(Number(v)) ? Number(v) : 0), 0)
      : 0;
    numEmbeddings.push(rows);
  }
  return {
    ...normalized,
    engramLayerIds: zeroBasedIds,
    engramNumEmbeddings: numEmbeddings,
    latentMoeUseNorm: false,
  };
}

export function assembleHunyuanV4Flash(resolved, normalized) {
  const hyNorm = normalizeHyEngram(normalized);
  const draft = dflyDraftModule(hyNorm);
  const decoder = decoderStackNetwork(hfLayersAttr(hyNorm), hyNorm);
  const tail = [
    ...(draft ? [draft] : []),
    rmsNormModule("norm", "final norm", hyNorm),
    lmHeadModule("lm_head", hyNorm),
  ];
  if (hyNorm.hasVision) {
    const entry = multimodalEntry(hyNorm, { vision: hyVisionTowerModule(hyNorm) });
    const children = [...entry.children, decoder, ...tail];
    return networkSpecWithDraft(
      "model",
      resolved.architecture || hyNorm.modelType || "Model",
      resolved.architecture,
      children,
      draft,
      {},
      entry,
    );
  }
  const children = [embeddingModule("embed_tokens", hyNorm), decoder, ...tail];
  return networkSpecWithDraft(
    "model",
    resolved.architecture || hyNorm.modelType || "Model",
    resolved.architecture,
    children,
    draft,
  );
}
