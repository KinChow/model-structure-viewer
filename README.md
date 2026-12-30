# Model Structure Viewer

这是一个模型结构查看与理论成本分析工具。它读取 `config.json`，并可通过 safetensors header 获取逐张量 dtype、shape 和参数量，生成结构图、层列表、显存分解与瓶颈分析。

版本和重要变更见 [`CHANGELOG.md`](CHANGELOG.md)。

工具不下载权重数据区，也不跑推理。在线模型只读取配置、模型 API 和 safetensors header。网页端是纯前端产品，无需 Python 或 API 服务，直接在浏览器中完成组网：

```text
config.json + checkpoint header -> registry/trie -> truth merge -> Graph IR v2 -> cost lens/UI/export
```

Python CLI/API 仅用于开发、取证和 Transformers 验证，不是网页运行依赖。产品前端不探测或调用 MSV 后端，也不提供服务端设置或校验按钮；Graph IR 是唯一产品结构载荷。
仓库内置模型配置可以直接作为静态资源使用，适合部署到 GitHub Pages 这类静态站点。

## 项目边界

这个后端定位是本地开发和模型结构验证工具，不是面向公网或多租户的生产服务。它会读取本地模型目录，并在 transformers 结构验证时使用 `trust_remote_code=True` 加载本地模型代码，因此默认运行方式应是 `127.0.0.1` 或可信内网调试环境。

如果要把后端暴露给不可信用户，需要先重新设计这些边界：

- 限制 `config_path` 只能位于允许的模型根目录下。
- 为 remote code 增加显式信任开关或沙箱。
- 移除或隔离进程级 settings 状态。
- 为 CORS、鉴权、请求大小、超时和日志脱敏补充生产约束。

## 路径

- 开发仓库：`/Users/zhouzijian01/Desktop/workspace/code/kinchow/model-structure-viewer`
- 仓库内置配置：`./models`
- 默认模型目录：`/Users/zhouzijian01/Desktop/workspace/models`
- 本地模型布局：`/Users/zhouzijian01/Desktop/workspace/models/<org>/<model>/config.json`
- MiniMax-M3 示例：`/Users/zhouzijian01/Desktop/workspace/models/MiniMaxAI/MiniMax-M3/config.json`

## 安装

仅使用网页：安装 Node.js 后运行 `npm --prefix frontend install`，无需 Python。以下完整环境用于开发和验证：

```bash
cd /Users/zhouzijian01/Desktop/workspace/code/kinchow/model-structure-viewer
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
cd frontend && npm install
```

开发提交另装 `.[dev]` 并执行 `pre-commit install`，见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 版本与变更记录

项目使用 Semantic Versioning（SemVer）：

- `MAJOR`：不兼容的 API、命令行或缓存格式变更。
- `MINOR`：向后兼容的新功能、模型适配、界面改进或诊断能力。
- `PATCH`：向后兼容的修复、文档更新和测试调整。

发布前更新 `src/model_structure_viewer/__init__.py` 和 `frontend/package.json` 两个版本源，运行 `npm install --package-lock-only` 同步前端 lockfile，并将 `CHANGELOG.md` 的 `[Unreleased]` 内容归档到带日期的版本节。版本发布应使用 `vX.Y.Z` Git tag。

## 命令行

```bash
# 列出本地 config.json
.venv/bin/msv --root /Users/zhouzijian01/Desktop/workspace/models list

# 列出仓库内置配置
.venv/bin/msv --root ./models list

# 搜索 Hugging Face
.venv/bin/msv --endpoint https://huggingface.co search MiniMax-M3

# 通过仓库内置 config 查看结构
.venv/bin/msv inspect --model MiniMaxAI/MiniMax-M3 --source builtin --format json

# 通过 Hugging Face model id 查看结构，并把配置元数据缓存到 MODEL_ROOT
.venv/bin/msv inspect --model MiniMaxAI/MiniMax-M3 --source hf --format json

# 优先用仓库内置配置，再用本地缓存，本地没有再访问 Hugging Face
.venv/bin/msv inspect --model MiniMaxAI/MiniMax-M3 --source auto --cache-policy prefer-local --format mermaid

# 直接查看一个 config 文件
.venv/bin/msv inspect --config tests/fixtures/minimax_m3/config.json --format dot

# 验证 transformers 是否能构造 meta 模型；失败会直接返回错误
.venv/bin/msv --root ./models --offline verify --model Qwen/Qwen3.5-0.8B --source local --cache-policy offline
```

## 网页

启动前端：

```bash
bash scripts/dev-frontend.sh
```

打开 `http://localhost:5173`，无需启动 API。等价命令是 `cd frontend && npm run dev`；开发服务器也不代理 `/api/*`。

### 页面使用

1. 输入 Hugging Face/ModelScope 模型 ID，选择内置模型，或通过浏览器选择本地模型文件夹；“模型选项”保留 Revision、内置模型列表和 HF 直连搜索。
2. 顶部“理论成本估算”调整 Prefill/Decode、B、T、权重/KV dtype 假设以及 TP/PP/EP/DP、MoE TP/MoE EP、词表并行（world size 由前三者派生只读）；结果只用于定性分析，不是仿真或性能预测。
3. Architecture 的 Lens 可切换芯片、阶段、TP、EP、Attention 模式和三个效率因子。
4. “芯片”对比固定并行方案，只改变芯片；“方案”对比固定芯片，只改变 TP/EP/Attention，发生瓶颈翻转的节点会单独突出。
5. 公式按钮、Architecture 节点、搜索和 Inspector 共享节点路径，点击后可联动查看详情。

内置公开芯片为 A100、H100 和 L40S，均附 NVIDIA 官方来源。其他芯片可通过页面“添加芯片”临时录入，或复制 `frontend/src/cost/chips/chips.local.example.json` 为 `frontend/public/chips.local.json` 进行本地覆盖；仓库不会保存非公开规格。

## 开发验证 API

以下接口仅供开发工具调用，产品前端不调用它们。需要验证服务时启动：

```bash
.venv/bin/msv --root ./models serve --port 8000
```

- `GET /api/models`
- `GET /api/local/config?model_id=MiniMaxAI/MiniMax-M3`
- `GET /api/hf/search?q=MiniMax-M3`
- `GET /api/hf/config?model_id=MiniMaxAI/MiniMax-M3&revision=main`
- `POST /api/structure`
- `POST /api/verify`
- `GET /api/settings`
- `POST /api/settings`

`POST /api/settings` 是本地单用户开发便利接口，会修改当前后端进程内的默认设置。结构生成和验证请求仍应把 `model_root`、`hf_endpoint`、`offline`、`cache_policy` 等参数显式放进请求体，避免依赖隐式全局状态。多用户服务不要直接复用这个 settings 接口。

## 数据来源

- `local`：仅 CLI/API 读取 `$MODEL_ROOT/<org>/<model>/config.json`；网页中的旧 local 链接提示重新选择文件夹，不访问磁盘路径接口。
- `builtin`：读取仓库内置 `models/<org>/<model>/config.json`；网页静态部署时不需要后端，CLI/API 会从仓库内置目录读取
- `hf`：网页优先直连 Hugging Face 获取 `config.json` 与 checkpoint header；Hugging Face 失败后按优先级切到 ModelScope，配置读取失败则报模型源错误；仅 header 不可用时保留 config-only 结构
- `auto`：CLI/API 兼容模式，优先读 `builtin`，再读本地缓存，最后才走 Hugging Face；网页入口使用明确的端点选择器，旧 `auto` 来源只按 builtin → hf 解析，不经过本地服务。
- `config`：网页读取浏览器选定文件夹内的 `config.json`，可同时读取 safetensors header，不上传本地文件。

网页模型入口接受 `org/model`，也接受对应的 Hugging Face / ModelScope 模型 URL；系统会先归一化为仓库 ID，再拼接 resolve 地址。

仓库内置的前端静态模型资产包括 `config.json`、`catalog.json` 和可选的 `header-truth.json`、`skeleton-truth.json`、`source-ref.json`。已有 sidecar 优先，否则按 HF → ModelScope 读取 header；自定义 `configuration_*.py`、`modeling_*.py` 和 `tokenization_*.py` 只保留给可信后端的 Transformers 验证路径，不进入 Pages 静态资源。

下面这些权重或模型文件不会被这个工具缓存：

```text
.safetensors
.bin
.gguf
.pt
.onnx
```

网页端会优先从静态 `/models/catalog.json` 和 `/models/<org>/<model>/config.json` 读取内置配置。`hf` 与 Hugging Face 搜索优先从浏览器直连公开端点；`local`、设置保存、后端 fallback 和 transformers 验证才依赖 API。`/api/structure` 仍然保留，主要用于命令行、兼容旧调用和后端诊断。

新模型适配时，后端验证优先使用 `msv verify` 或 `/api/verify`。它只检查 transformers meta-device 构造是否成功，不会在失败时生成一份看似可用的 config 结构。

前后端都维护导出逻辑是刻意保留的：前端导出服务静态部署和页面交互，后端导出用于 CLI/API 以及对前端导出结果做对照验证。不要把这类重复简单视为冗余；如果修改导出格式，应同时更新两边测试，必要时增加 golden 对照样例。

## 已验证支持模型

当前目录包含 69 个内置模型，其中 65 个使用组网模板。GLM-5.4、GLM-5.4-BF16、GLM-5.4-FP8 和 Kimi-K3.1-Pro 使用固定版本的检查点骨架，展示模块路径、权重形状及 dtype。完整的支持方式见 [模型台账](docs/models_reference.md)。

- 前端内置模型验证覆盖组网模板和检查点骨架，产物为模型摘要和 Graph IR。
- 页面验收使用 `npm --prefix frontend run test:e2e`，覆盖桌面和移动 Chrome 的模型入口、图协议、成本交互及多模态节点。前向图和运行时成本分析适用于具备组网模板的模型。

### Qwen

- `Qwen/Qwen4-35B-A3B`
- `Qwen/Qwen4-35B-A3B-FP8`
- `Qwen/Qwen3.8-2.4T-A95B`
- `Qwen/Qwen3.8-2.4T-A95B-FP8`
- `Qwen/Qwen3.8-27B`
- `Qwen/Qwen3.8-27B-FP8`
- `Qwen/Qwen3.8-Flash-Next`
- `Qwen/Qwen3.8-Flash-Next-FP8`
- `Qwen/Qwen3.5-0.8B`
- `Qwen/Qwen3.5-0.8B-Base`
- `Qwen/Qwen3.5-2B`
- `Qwen/Qwen3.5-2B-Base`
- `Qwen/Qwen3.5-4B`
- `Qwen/Qwen3.5-4B-Base`
- `Qwen/Qwen3.5-9B`
- `Qwen/Qwen3.5-9B-Base`
- `Qwen/Qwen3.5-27B`
- `Qwen/Qwen3.5-27B-FP8`
- `Qwen/Qwen3.5-27B-GPTQ-Int4`
- `Qwen/Qwen3.5-35B-A3B`
- `Qwen/Qwen3.5-35B-A3B-Base`
- `Qwen/Qwen3.5-35B-A3B-FP8`
- `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`
- `Qwen/Qwen3.5-122B-A10B`
- `Qwen/Qwen3.5-122B-A10B-FP8`
- `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4`
- `Qwen/Qwen3.5-397B-A17B`
- `Qwen/Qwen3.5-397B-A17B-FP8`
- `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4`
- `Qwen/Qwen3.6-27B`
- `Qwen/Qwen3.6-27B-FP8`
- `Qwen/Qwen3.6-35B-A3B`
- `Qwen/Qwen3.6-35B-A3B-FP8`

### DeepSeek

- `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- `deepseek-ai/DeepSeek-V4.1-Flash`
- `deepseek-ai/DeepSeek-V4-Flash-0731`
- `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
- `deepseek-ai/DeepSeek-V4-Pro-0813`
- `deepseek-ai/DeepSeek-R1`
- `deepseek-ai/DeepSeek-V3.1`
- `deepseek-ai/DeepSeek-V3.2`
- `deepseek-ai/DeepSeek-V4-Flash`
- `deepseek-ai/DeepSeek-V4-Pro`

### GLM

- `zai-org/GLM-5.4`（检查点骨架）
- `zai-org/GLM-5.4-BF16`（检查点骨架）
- `zai-org/GLM-5.4-FP8`（检查点骨架）
- `zai-org/GLM-5.2-FP8`
- `zai-org/GLM-5.3`
- `zai-org/GLM-5.3-BF16`
- `zai-org/GLM-5.3-Flash`
- `zai-org/GLM-5.3-Flash-BF16`
- `zai-org/GLM-4.7`
- `zai-org/GLM-5`
- `zai-org/GLM-5.1`
- `zai-org/GLM-5.2`

### Kimi

- `moonshotai/Kimi-K3.1-Pro`（检查点骨架）
- `moonshotai/Kimi-K3`
- `moonshotai/Kimi-K2-Base`
- `moonshotai/Kimi-K2-Instruct`
- `moonshotai/Kimi-K2-Instruct-0905`
- `moonshotai/Kimi-K2-Thinking`
- `moonshotai/Kimi-K2.5`
- `moonshotai/Kimi-K2.6`
- `moonshotai/Kimi-K2.7-Code`

### MiniMax

- `MiniMaxAI/MiniMax-M3.1-Flash`
- `MiniMaxAI/MiniMax-M2.7`
- `MiniMaxAI/MiniMax-M3`
- `MiniMaxAI/MiniMax-M3-MXFP8`

## 静态部署

前端构建会先生成 `models/catalog.json`，再将目录、模型配置和可用的证据 JSON 复制到 `frontend/dist/models`。

```bash
cd frontend
npm run build
```

部署 `frontend/dist` 到 GitHub Pages 后，`builtin`、`config`、`hf` 和 Hugging Face 搜索可以在没有后端的情况下工作。`local`、后端设置保存、代理 fallback 和 transformers 验证仍需要 API 服务。

仓库的 `.github/workflows/deploy-pages.yml` 使用 GitHub Pages 官方 actions，部署前执行后端单测、前端单测、内置模型验证、Playwright 页面验收和生产构建。

如果站点部署在子路径，例如 `https://kinchow.github.io/model-structure-viewer/`，需要设置 Vite base：

```bash
cd frontend
npm run build -- --base /model-structure-viewer/
```

## 错误

API 错误统一返回 `{"detail": "<message>"}`。常见状态码如下：

- `400 Bad Request`（`ConfigError`）：请求不合法，比如缺少 `model_id`、`source` 不支持、config JSON 格式错误，或者离线请求却需要访问 Hugging Face。
- `404 Not Found`（`NotFoundError`）：`MODEL_ROOT` 下没有对应模型目录或 `config.json`。
- `502 Bad Gateway`（`RemoteError`）：Hugging Face 访问失败，比如 HTTP 错误、网络错误或返回内容不是 JSON。
- `500 Internal Server Error`：其他没有单独映射的 `ViewerError`。

## 结构状态

每个 `ModelStructure` 的 `summary` 都会带上结构数字和诊断字段。它们用来说明当前结构是怎么生成的。

- `summary.strategy`：结构生成策略。
  - `frontend-architecture-template`：前端根据 config、registry 和模型 builder 生成结构，适合静态部署和手动验证。
  - `skeleton-truth`：无匹配模板时，直接用 checkpoint header 的张量路径构造含参模块树。
  - `template+truth`：模板提供无参算子、执行顺序和公式，checkpoint header 提供参数真值。
  - `meta-introspect`：后端成功通过 `nn.Module` 做了结构检查。
  - `repaired-meta-introspect`：后端先遇到 transformers 兼容问题，套用很窄的修复策略后构建成功。
- `source.diagnostics`：更细的机器可读诊断信息，比如 `failure_kind`、`repair_strategy`、worker 超时和退出码。
- 后端结构接口不再提供 config 兜底结构。transformers 或 remote code 不支持时，`/api/structure` 和 `msv inspect` 会直接报错，避免把不可靠的结构展示成正确结果。

## Transformers 验证

`msv verify` 和 `POST /api/verify` 是后端验证入口。它们只认 transformers meta-device 构造成功：

- 成功：返回 `ok=true`、`status=passed`。
- 失败：返回 `ok=false`、`status=failed`，并带上 `error` 和 `diagnostics.failure_kind`。
- 失败时不生成 config-derived 结构，因此可以作为“transformers 是否支持这个模型结构”的判断依据。
- 如果失败原因只是本机没有 FlashAttention2，验证会把 attention backend 临时切到 `sdpa` 后重试。这个过程只影响结构验证，不改 `config.json`。
- 对个别官方 remote code 和当前 transformers API 的差异，验证会做很窄的运行时兼容，例如 MiniMax-M2.7 的 `rope_parameters`、Kimi-K2.5/Kimi-K2.6 的旧 `tie_weights` 签名。
- 默认 worker 超时是 90 秒。特别慢的 remote code 可以用 `MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS` 临时调大。

示例：

```bash
curl -s http://127.0.0.1:8000/api/verify \
  -H 'Content-Type: application/json' \
  -d '{"source":"local","model_id":"Qwen/Qwen3.5-0.8B","cache_policy":"offline","offline":true}'
```

## 测试

完整系统测试流程见 [`docs/testing_release.md`](docs/testing_release.md)。常用快速命令如下：

```bash
.venv/bin/pytest -q
npm --prefix frontend test
npm --prefix frontend run verify:models
npm --prefix frontend run build
```

页面级验证使用 Playwright 启动隔离的 Vite 服务和 Chrome：

```bash
npm --prefix frontend run test:e2e
```

`npm --prefix frontend run verify:page` 是同一套验收的兼容别名；CI 使用 `test:e2e`。

## 文档

- [`docs/README.md`](docs/README.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/implementation_plan.md`](docs/implementation_plan.md)
- [`docs/ui_interaction.md`](docs/ui_interaction.md)
- [`docs/testing_release.md`](docs/testing_release.md)
- [`docs/details/models.md`](docs/details/models.md)
- [`docs/details/modules.md`](docs/details/modules.md)
- `CHANGELOG.md`
- `models/README.md`
