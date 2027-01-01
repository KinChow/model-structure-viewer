# 模型台账参考（Models Reference）

> 内置模型的机器台账和阅读说明。
> 机器段由 `node scripts/gen-model-reference.mjs` 生成，经 `npm --prefix frontend
> run docs:check` 逐字节守护；带锚注解的人工视图（结构类台账 16 类/22 部件、
> 按 canonical 分组的模型列表、模型专项说明）住在
> [`details/models.md`](details/models.md)，两处分工：本页是「账」，details 是「读」。

## 人工段：怎么读这张表

- `architectures[0]` 是运行时 `resolveArchitecture` 的查找键（vLLM `_MODELS`）；
  更细的**结构类**（16 类，判据全部取 config 结构性字段）与代表模型见
  details/models.md 的「结构类台账（W1）」。
- 模板条目的参数量来自 `graphWeightCapacity(graph).elements`，读取图上的 `weightMatrices`。
  检查点骨架条目使用固定版本的逻辑参数账本。
- `证据库` 对应 `models/<org>/<id>/`。`manifest` 表示该目录带 `evidence-manifest.json`
  （L1 config / L2 modeling / L3 index 摘要），取证入口与纪律见
  [`MAINTENANCE.md`](MAINTENANCE.md) 变更纪律 3b 与
  [`details/identity_calibration.md`](details/identity_calibration.md)。
- 表由脚本生成意味着：新增/删除模型只需进 catalog（`npm --prefix frontend run catalog`），
  台账随后由 `docs:check` 强制同步，不设第二份手写清单。
- 口径权威链：本表 `architectures[0]` 列来自 catalog + 运行时实跑（与 `verify:models` 同源）。若与
  details/models.md 的人工分组出现出入，以本表为准并回改人工段（照 operators_reference.md 的权威链惯例）。

<!-- BEGIN GENERATED: models -->

> **本节由 `node scripts/gen-model-reference.mjs` 生成，请勿手改。**
> 数据来自 `models/catalog.json` 和前端结构构建入口。组网模板的参数量来自图声明，
> 检查点骨架的参数量来自固定版本的 safetensors header 逻辑参数账本。该模式提供
> 模块路径、权重形状和 dtype，前向图和运行时成本分析需要独立的组网模板。
> `manifest` 表示模型目录含有 `evidence-manifest.json`。
> `release_time` 取 catalog ISO 串的日期段，完整时刻见 `models/catalog.json`。

## 模型台账（75 个内置模型，按 model_id 码元序）

| 模型 ID | family（model_type） | architectures[0] | 参数量级 | 证据库 | release_time |
|---|---|---|---|---|---|
| `MiniMaxAI/MiniMax-M2.7` | `minimax_m2` | `MiniMaxM2ForCausalLM` | 243,439,702,528（243.4B） | 有 | 2026-04-09 |
| `MiniMaxAI/MiniMax-M3` | `minimax_m3_vl` | `MiniMaxM3SparseForConditionalGeneration` | 436,990,109,184（437.0B） | manifest | 2026-06-02 |
| `MiniMaxAI/MiniMax-M3-MXFP8` | `minimax_m3_vl` | `MiniMaxM3SparseForConditionalGeneration` | 436,990,109,184（437.0B） | 有 | 2026-06-02 |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `minimax_m3_vl` | `MiniMaxM3SparseForConditionalGeneration` | 427,051,937,408（427.1B） | 有 | 2026-10-17 |
| `Qwen/Qwen3.5-0.8B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 873,438,784（873.4M） | 有 | 2026-03-01 |
| `Qwen/Qwen3.5-0.8B-Base` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 873,438,784（873.4M） | 有 | 2026-03-01 |
| `Qwen/Qwen3.5-122B-A10B` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 125,086,346,480（125.1B） | 有 | 2026-02-24 |
| `Qwen/Qwen3.5-122B-A10B-FP8` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 125,086,346,480（125.1B） | 有 | 2026-02-25 |
| `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 125,086,346,480（125.1B） | 有 | 2026-03-03 |
| `Qwen/Qwen3.5-27B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-02-24 |
| `Qwen/Qwen3.5-27B-FP8` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-02-25 |
| `Qwen/Qwen3.5-27B-GPTQ-Int4` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-03-03 |
| `Qwen/Qwen3.5-2B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 2,274,069,824（2.3B） | 有 | 2026-03-01 |
| `Qwen/Qwen3.5-2B-Base` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 2,274,069,824（2.3B） | 有 | 2026-03-01 |
| `Qwen/Qwen3.5-35B-A3B` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-02-24 |
| `Qwen/Qwen3.5-35B-A3B-Base` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-02-24 |
| `Qwen/Qwen3.5-35B-A3B-FP8` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-02-25 |
| `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-03-03 |
| `Qwen/Qwen3.5-397B-A17B` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 403,397,679,088（403.4B） | 有 | 2026-02-16 |
| `Qwen/Qwen3.5-397B-A17B-FP8` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 403,397,679,088（403.4B） | 有 | 2026-02-18 |
| `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 403,397,679,088（403.4B） | 有 | 2026-03-03 |
| `Qwen/Qwen3.5-4B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 4,659,865,088（4.7B） | 有 | 2026-02-27 |
| `Qwen/Qwen3.5-4B-Base` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 4,659,865,088（4.7B） | 有 | 2026-02-27 |
| `Qwen/Qwen3.5-9B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 9,653,104,368（9.7B） | 有 | 2026-02-27 |
| `Qwen/Qwen3.5-9B-Base` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 9,653,104,368（9.7B） | 有 | 2026-02-27 |
| `Qwen/Qwen3.6-27B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-04-22 |
| `Qwen/Qwen3.6-27B-FP8` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-04-22 |
| `Qwen/Qwen3.6-35B-A3B` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-04-16 |
| `Qwen/Qwen3.6-35B-A3B-FP8` | `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | 35,951,738,736（36.0B） | 有 | 2026-04-16 |
| `Qwen/Qwen3.8-2.4T-A95B` | `qwen3_5_moe_text` | `Qwen3_5MoeForCausalLM` | 2,446,181,963,648（2.45T） | 有 | 2026-08-08 |
| `Qwen/Qwen3.8-2.4T-A95B-FP8` | `qwen3_5_moe_text` | `Qwen3_5MoeForCausalLM` | 2,446,181,963,648（2.45T） | 有 | 2026-08-08 |
| `Qwen/Qwen3.8-27B` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-08-12 |
| `Qwen/Qwen3.8-27B-FP8` | `qwen3_5` | `Qwen3_5ForConditionalGeneration` | 27,781,427,952（27.8B） | 有 | 2026-08-13 |
| `Qwen/Qwen3.8-Flash-Next` | `qwen4_exp` | `Qwen4ExpForConditionalGeneration` | 179,999,855,984（180.0B） | manifest | 2026-08-24 |
| `Qwen/Qwen3.8-Flash-Next-FP8` | `qwen4_exp` | `Qwen4ExpForConditionalGeneration` | 179,999,855,984（180.0B） | 有 | 2026-08-24 |
| `Qwen/Qwen4-35B-A3B` | `qwen4_moe` | `Qwen4MoeForConditionalGeneration` | 56,823,177,840（56.8B） | 有 | 2026-12-03 |
| `Qwen/Qwen4-35B-A3B-FP8` | `qwen4_moe` | `Qwen4MoeForConditionalGeneration` | 56,823,177,840（56.8B） | 有 | 2026-12-03 |
| `baidu/ERNIE-5.5-Flash-Preview` | `ernie5_5_moe` | `Ernie5_5_MoeForCausalLM` | 299,558,976,185（299.6B） | 有 | 2026-11-23 |
| `baidu/ERNIE-5.5-Flash-Preview-BF16` | `ernie5_5_moe` | `Ernie5_5_MoeForCausalLM` | 299,558,976,185（299.6B） | 有 | 2026-11-23 |
| `baidu/ERNIE-5.5-Flash-Preview-FP8` | `ernie5_5_moe` | `Ernie5_5_MoeForCausalLM` | 299,558,976,185（299.6B） | 有 | 2026-11-23 |
| `deepseek-ai/DeepSeek-R1` | `deepseek_v3` | `DeepseekV3ForCausalLM` | 684,489,845,504（684.5B） | 有 | 2025-01-20 |
| `deepseek-ai/DeepSeek-V3.1` | `deepseek_v3` | `DeepseekV3ForCausalLM` | 684,489,845,504（684.5B） | 有 | 2025-08-21 |
| `deepseek-ai/DeepSeek-V3.2` | `deepseek_v32` | `DeepseekV32ForCausalLM` | 685,355,329,792（685.4B） | 有 | 2025-12-01 |
| `deepseek-ai/DeepSeek-V4-Flash` | `deepseek_v4` | `DeepseekV4ForCausalLM` | 291,468,608,973（291.5B） | manifest | 2026-04-22 |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | `deepseek_v4` | `DeepseekV4ForCausalLM` | 304,174,880,185（304.2B） | 有 | 2026-07-31 |
| `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` | `deepseek_v4` | `DeepseekV4ForCausalLM` | 304,641,267,897（304.6B） | 有 | 2026-08-31 |
| `deepseek-ai/DeepSeek-V4-Pro` | `deepseek_v4` | `DeepseekV4ForCausalLM` | 1,599,755,654,553（1.60T） | 有 | 2026-04-22 |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | `deepseek_v4` | `DeepseekV4ForCausalLM` | 1,650,487,237,637（1.65T） | 有 | 2026-08-13 |
| `deepseek-ai/DeepSeek-V4.1-Flash` | `deepseek_v41` | `DeepseekV41ForCausalLM` | 763,234,117,335（763.2B） | 有 | 2026-09-10 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `deepseek_v41` | `DeepseekV41ForCausalLM` | 763,234,117,335（763.2B） | 有 | 2026-10-17 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `deepseek_v41` | `DeepseekV41ForCausalLM` | 763,234,117,335（763.2B） | 有 | 2026-12-12 |
| `inclusionAI/Ling-3.3-flash` | `bailing_moe_v3_vl` | `BailingMoeV3VLForConditionalGeneration` | 564,465,283,888（564.5B） | 有 | 2026-12-24 |
| `moonshotai/Kimi-K2-Base` | `kimi_k2` | `DeepseekV3ForCausalLM` | 1,026,408,232,448（1.03T） | 有 | 2025-07-10 |
| `moonshotai/Kimi-K2-Instruct` | `kimi_k2` | `DeepseekV3ForCausalLM` | 1,026,408,232,448（1.03T） | 有 | 2025-07-11 |
| `moonshotai/Kimi-K2-Instruct-0905` | `kimi_k2` | `DeepseekV3ForCausalLM` | 1,026,408,232,448（1.03T） | 有 | 2025-09-04 |
| `moonshotai/Kimi-K2-Thinking` | `kimi_k2` | `DeepseekV3ForCausalLM` | 1,026,408,232,448（1.03T） | 有 | 2025-11-04 |
| `moonshotai/Kimi-K2.5` | `kimi_k25` | `KimiK25ForConditionalGeneration` | 1,026,879,040,128（1.03T） | 有 | 2026-01-25 |
| `moonshotai/Kimi-K2.6` | `kimi_k25` | `KimiK25ForConditionalGeneration` | 1,026,879,040,128（1.03T） | 有 | 2026-04-17 |
| `moonshotai/Kimi-K2.7-Code` | `kimi_k25` | `KimiK25ForConditionalGeneration` | 1,026,879,040,128（1.03T） | 有 | 2026-06-12 |
| `moonshotai/Kimi-K3` | `kimi_k3` | `KimiK3ForConditionalGeneration` | 2,779,931,834,976（2.78T） | manifest | 2026-07-27 |
| `moonshotai/Kimi-K3.1-Pro` | `kimi_k31` | `KimiK31ForConditionalGeneration` | 2,780,110,361,184（2.78T） | 有 | 2026-11-02 |
| `tencent/Hy4.1-flash` | `hy_v4_flash` | `HYV4FlashForConditionalGeneration` | 220,272,798,285（220.3B） | 有 | 2026-12-22 |
| `tencent/Hy4.1-flash-INT4` | `hy_v4_flash` | `HYV4FlashForConditionalGeneration` | 220,643,994,189（220.6B） | 有 | 2026-12-22 |
| `zai-org/GLM-4.7` | `glm4_moe` | `Glm4MoeForCausalLM` | 358,337,791,296（358.3B） | 有 | 2025-12-22 |
| `zai-org/GLM-5` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,767,304,448（755.8B） | 有 | 2026-02-11 |
| `zai-org/GLM-5.1` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,767,304,448（755.8B） | 有 | 2026-04-03 |
| `zai-org/GLM-5.2` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,233,105,920（755.2B） | 有 | 2026-06-16 |
| `zai-org/GLM-5.2-FP8` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,233,105,920（755.2B） | 有 | 2026-06-16 |
| `zai-org/GLM-5.3` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,233,105,920（755.2B） | 有 | 2026-08-25 |
| `zai-org/GLM-5.3-BF16` | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | 755,233,105,920（755.2B） | 有 | 2026-08-25 |
| `zai-org/GLM-5.3-Flash` | `glm5_next` | `Glm5NextForConditionalGeneration` | 321,316,733,790（321.3B） | manifest | 2026-08-25 |
| `zai-org/GLM-5.3-Flash-BF16` | `glm5_next` | `Glm5NextForConditionalGeneration` | 321,316,733,790（321.3B） | 有 | 2026-08-25 |
| `zai-org/GLM-5.4` | `glm_loop` | `GlmLoopForConditionalGeneration` | 753,985,860,610（754.0B） | 有 | 2026-12-01 |
| `zai-org/GLM-5.4-BF16` | `glm_loop` | `GlmLoopForConditionalGeneration` | 753,985,860,610（754.0B） | 有 | 2026-12-01 |
| `zai-org/GLM-5.4-FP8` | `glm_loop` | `GlmLoopForConditionalGeneration` | 753,985,860,610（754.0B） | 有 | 2026-12-01 |

## 按 architectures[0] 汇总（生成物）

- `Qwen3_5ForConditionalGeneration`：15 个
- `Qwen3_5MoeForConditionalGeneration`：12 个
- `DeepseekV3ForCausalLM`：6 个
- `GlmMoeDsaForCausalLM`：6 个
- `DeepseekV4ForCausalLM`：5 个
- `DeepseekV41ForCausalLM`：3 个
- `Ernie5_5_MoeForCausalLM`：3 个
- `GlmLoopForConditionalGeneration`：3 个
- `KimiK25ForConditionalGeneration`：3 个
- `MiniMaxM3SparseForConditionalGeneration`：3 个
- `Glm5NextForConditionalGeneration`：2 个
- `HYV4FlashForConditionalGeneration`：2 个
- `Qwen3_5MoeForCausalLM`：2 个
- `Qwen4ExpForConditionalGeneration`：2 个
- `Qwen4MoeForConditionalGeneration`：2 个
- `BailingMoeV3VLForConditionalGeneration`：1 个
- `DeepseekV32ForCausalLM`：1 个
- `Glm4MoeForCausalLM`：1 个
- `KimiK31ForConditionalGeneration`：1 个
- `KimiK3ForConditionalGeneration`：1 个
- `MiniMaxM2ForCausalLM`：1 个

证据库 manifest（evidence-manifest.json）覆盖：**5 / 75**

<!-- END GENERATED: models -->
