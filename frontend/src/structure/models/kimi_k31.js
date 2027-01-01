// 对标 moonshotai/Kimi-K3.1-Pro（MoonViT + 69 KDA + 24 Gated DSA + AttnRes + Latent MoE + SiTU）
import { assembleDecoderModel } from "./common.js";
import { deepSeekMtpChild } from "./deepseek_mtp.js";

export function assembleKimiK31(resolved, normalized) {
  return assembleDecoderModel(resolved, normalized, { draft: deepSeekMtpChild(normalized) });
}
