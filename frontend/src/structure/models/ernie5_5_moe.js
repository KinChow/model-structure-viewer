// 对标 baidu/vLLM-ERNIE (Ernie5_5_MoeForCausalLM)：
// 43 层主干 = 37 层 HCA (compress_ratios=128) + 6 层 MLA-DSA (compress_ratios=-2，
// 零基层号 [7, 14, 21, 28, 35, 42])，mHC (4 streams)，Layer 0 稠密 SiTU + Layers 1..42
// Latent MoE SiTU，及 DSpark/ECHO 3 层草稿头（model.mtp.*）。
import { textDecoderNetwork } from "./common.js";
import { v4Draft } from "./deepseek_v4.js";

export function assembleErnie55Moe(resolved, normalized) {
  const draft = v4Draft(normalized);
  return textDecoderNetwork(resolved, normalized, { draft });
}
