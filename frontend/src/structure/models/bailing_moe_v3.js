// 对标 inclusionAI/Ling-3.3-flash（BailingMoeV3VLForConditionalGeneration）
// 72 层主干（63 KDA + 9 CSA 加权压缩索引 MLA，前 4 dense + 后 68 MoE）+ 27 层 Qwen3-ViT + 外部 linear_proj。
import { assembleDecoderModel } from "./common.js";
import { deepSeekMtpChild } from "./deepseek_mtp.js";

export function assembleBailingMoeV3(resolved, normalized) {
  return assembleDecoderModel(resolved, normalized, { draft: deepSeekMtpChild(normalized) });
}
