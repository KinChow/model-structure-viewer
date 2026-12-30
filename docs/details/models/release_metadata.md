# 内置模型发布时间来源

## 2026-12-30 快照

新增九个条目的 `release_time` 使用 Hugging Face Hub 模型 API 的 `createdAt`。
目录中的 `revision` 与配置文件及 safetensors header 证据使用同一个提交。

| 模型 | 仓库创建时间（UTC） | 固定版本 API |
|---|---|---|
| DeepSeek-V4.1-Flash-1017 | 2026-10-17T02:40:38.000Z | [Hub 快照](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/revision/08c8657f02291e11b6f6b63e0e16014f8e748518) |
| DeepSeek-V4.1-Flash-1214 | 2026-12-12T15:40:56.000Z | [Hub 快照](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/1589ebaad349c28fa53ee02584ff0b48c1728522) |
| GLM-5.4 | 2026-12-01T12:44:53.000Z | [Hub 快照](https://huggingface.co/api/models/zai-org/GLM-5.4/revision/e123c583d8cea643b7fec941d9b4b925a4ca4c2b) |
| GLM-5.4-BF16 | 2026-12-01T12:45:26.000Z | [Hub 快照](https://huggingface.co/api/models/zai-org/GLM-5.4-BF16/revision/a546af7b525aac32187222e5fcff6a67ed960a08) |
| GLM-5.4-FP8 | 2026-12-01T12:44:34.000Z | [Hub 快照](https://huggingface.co/api/models/zai-org/GLM-5.4-FP8/revision/8821d1de13c36c09d7eb89c3b5c95dc6d24599cd) |
| Kimi-K3.1-Pro | 2026-11-02T04:13:51.000Z | [Hub 快照](https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro/revision/c51ef0766d2cef8b78c972f97710245f9866c939) |
| MiniMax-M3.1-Flash | 2026-10-17T06:37:50.000Z | [Hub 快照](https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash/revision/ce7f4df87d2e05262f5775f373dac4772f134041) |
| Qwen4-35B-A3B | 2026-12-03T02:45:46.000Z | [Hub 快照](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/c93e56b88723044caa5fb44d752795e41f7a0cc8) |
| Qwen4-35B-A3B-FP8 | 2026-12-03T02:46:44.000Z | [Hub 快照](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B-FP8/revision/96ea0a8503cae69ab63ba4710bce595e50d2998e) |

GLM-5.4 三个版本和 Kimi-K3.1-Pro 提供从固定版本检查点提取的结构骨架。
骨架覆盖含权重模块路径、张量形状和 dtype。前向数据流与推理成本需要另行建模。

使用 `node scripts/fetch-header-truth.mjs --model=<org>/<id> --overwrite` 可从同一提交重建检查点证据。
该命令只读取分片的 header 范围，并核对索引中的张量清单。

## 2026-09 快照

`release_time` 查询时间为 2026-09-06（Asia/Shanghai）。

2026-09-22 补录：`deepseek-ai/DeepSeek-V4.1-Flash` 使用 Hugging Face Hub
镜像 API 的 `createdAt = 2026-09-10T02:17:58.000Z`，快照 revision
`dba1be0a40aa45a94ad051997016db3960a90277`。这是新增条目的来源例外，
其余既有条目保留下面的来源，不重写历史快照。

- `Qwen/*`、`deepseek-ai/*`、`moonshotai/*`：使用 ModelScope 官方模型 API 对应条目的 `Data.CreatedTime`。
- `MiniMaxAI/*`、`zai-org/*`：ModelScope 对应仓库返回 404，因此使用 Hugging Face 镜像 API 对应条目的 `createdAt`。
- 没有使用 `LastUpdatedTime` 或 `lastModified`，因为它们表示仓库更新时间，不是仓库创建时间。

查询接口模板：

- `https://www.modelscope.cn/api/v1/models/{model_id}`
- `https://hf-mirror.com/api/models/{model_id}`

`catalog.json` 中的时间统一保存为 ISO 8601 UTC 字符串。这里的 `release_time` 是公开模型仓库的创建时间代理值，不等同于论文、官方公告或模型首次对外发布的精确时间。

catalog 生成脚本和单元测试要求全部内置条目具有合法 UTC 时间。
页面只读取构建时快照，Provider 沿用既有排序和日期格式化逻辑，不运行时查询 Hub。
