// 对标 vLLM/Transformers GlmLoopForConditionalGeneration（GLM-5.4 默认版 / BF16 / FP8）
// 78 物理主干层（26 prelude + 28 loop × 2 cycles + 24 coda = 106 次主干执行）+ 24 层视觉塔 + 尾部 MTP。
import { networkSpecWithDraft } from "./common.js";
import { deepSeekMtpChild } from "./deepseek_mtp.js";
import { loopDecoderNetwork } from "../layers/loopDecoder.js";
import { embeddingModule } from "../layers/embedding.js";
import { rmsNormModule } from "../layers/norm.js";
import { lmHeadModule } from "../layers/outputHead.js";
import { multimodalEntry } from "../layers/multimodalEntry.js";
import { hfLayersAttr } from "../archs/index.js";

export function assembleGlmLoop(resolved, normalized) {
  const draft = deepSeekMtpChild(normalized);
  const decoder = loopDecoderNetwork(hfLayersAttr(normalized), normalized);
  const tail = [
    ...(draft ? [draft] : []),
    rmsNormModule("norm", "final norm", normalized),
    lmHeadModule("lm_head", normalized),
  ];
  if (normalized.hasVision) {
    const entry = multimodalEntry(normalized);
    const children = [...entry.children, decoder, ...tail];
    return networkSpecWithDraft(
      "model",
      resolved.architecture || normalized.modelType || "Model",
      resolved.architecture,
      children,
      draft,
      {},
      entry,
    );
  }
  const children = [embeddingModule("embed_tokens", normalized), decoder, ...tail];
  return networkSpecWithDraft(
    "model",
    resolved.architecture || normalized.modelType || "Model",
    resolved.architecture,
    children,
    draft,
  );
}
