# Changelog

Model Structure Viewer 的重要变更记录。

本文件遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

项目按语义化版本管理：

- `MAJOR`：API、命令行或缓存格式有不兼容变化。
- `MINOR`：向后兼容的新功能、模型适配、界面改进或诊断能力。
- `PATCH`：向后兼容的修复、文档更新和测试调整。

## [Unreleased]

### 新增

- 内置目录新增 9 个固定版本。DeepSeek V4.1 Flash 更新版、Qwen4 及 MiniMax M3.1 Flash 使用结构模板，GLM 5.4 与 Kimi K3.1 Pro 提供检查点结构视图。

- 设计文档 [`docs/design.md`](docs/design.md)：补 `architecture.md` 不覆盖的"机制"视角——核心模块职责清单、四条数据流管线（组网 / 成本 / 可视化 / 后端验证）、Graph IR v2 数据模型、关键设计决策与反例、已知边界与风险。
- 交互版系统架构图 [`docs/diagrams/system-architecture.html`](docs/diagrams/system-architecture.html)：自包含单文件，含系统总览、组网管线、成本管线、后端与验证、Graph 协议五个视图，节点可点击查看职责与源码位置。无构建依赖，浏览器直接打开。

### 修复

- Graph v2 往返测试复用离线制品构造函数，后端 CI 可在未安装前端 npm 包的环境中校验全部内置模型，并保留 Node 的错误输出。
- 配置与 checkpoint 分别记录来源和版本，跨镜像回退使用锁定 commit。无法核对时保留配置推导和诊断。
- Python 压缩按子树参数形状识别重复层。发布 wheel 携带对账规则，并从安装后的包运行 CLI 冒烟检查。

### 变更

- Graph 查询复用节点索引，展开路径按父节点一次收集。成本面板、节点和对比视图共享当前负载计算。
- 切换模型时取消旧请求，checkpoint header 逐分片归并，布局队列仅保留最新的待处理请求。
- 按算子机制拆分组网工厂，保留现有导出与 Graph v2。

## [0.3.0] - 2026-09-23

### 新增

- 前端 i18n：ICU catalog（`frontend/src/i18n/{en,zh}.json` + `intl-messageformat`）。引擎只发 `{code, params}`（对标 LSP Diagnostic.code），UI `t()` / `formatIssue()`。覆盖结构状态、成本字段、plan/chip 校验、PD `linkSource`、HTTP/芯片加载错误、lens 缺输入。en/zh 键集相等；en 无汉字。
- 增加 pre-commit（`.pre-commit-config.yaml`）：仓库卫生 + `check_principles.sh`。五重 oracle 不进 hook。
- 增加 `scripts/dev-frontend.sh`，从仓库根启动 Vite 前端。
- 并行与权重分片协议定稿（步骤 1）：`details/parallel_protocol.md` 为协议唯一住址——逻辑轴定义、约束等式（专家域闭合 moe_ep×moe_tp=ep×tp）、九项裁决、三类成本口径。
- 声明覆盖率护栏与全量覆盖（步骤 3）：P2 棘轮（缺声明带权叶，只许下降）13166→0；norm/linear/router/lm_head/MLA/KDA/conv1d/mHC/HC/PLE/embedding 全部声明；锚 1 升级 dtype-aware（param_dtype 引用 paramDtypes）。
- 后端 Transformers evidence 对账（步骤 6）：/api/verify 与 CLI verify --graph 返回 per-module evidence 与 only_transformers/only_msv/mismatch 三分类，区分构造通过与结构一致。
- 通信成本扩展（步骤 9）：interNode 开关、PD 传输时间、per-stage HBM roofline、AllToAll dp>1、KV keep-ratio、overlap 静态上限标注（overlapUpperBound）。

### 变更

- 页面移除后端状态、Transformers 校验和服务端配置；模型选项保留 Revision、内置模型和 HF 直连搜索。
- 本地目录精确匹配 config.json；覆盖取消、错误、header 与导出，并为全部浏览器回归增加同源 API 零请求断言。
- DSpark / MTP 节点徽标：`repeat===0` 是计费旗标（不计前向，仍驻留显存），不再渲染 `×0`；子模块数走 ICU plural。draft 说明改 `note_code: draft.residentOnly`。
- 导出面板：选择格式即自动生成内容（DetailWorkspace effect 负责 run），手动「Export」按钮改为「复制」；搜索行「导出 / 原始配置」按钮与搜索框、格式下拉在字号 / 高度 / 配色 / 中英文上统一。浏览器回归随之改为选格式即断言自动产物、品牌版本号跟随 `package.json`。
- 文档把已闭合项从「缺口 / 未排期」改成触发池；`layoutGraph` 只接受 `structure.graph`，删除裸树 / `structure.root` 兼容入口。Graph 是唯一结构载荷。
- 落地后续终态首批实现：A17 `topk` 写出 `(values, indices)`（`actOut = T·k·(b+4)`）；`FORMULAS[id].group` 抄 SGLang 有对位的组，`ple` 暂不归组，护栏缺/非法=0；embedding/RMSNorm 增加 bytes+SFU 身份测试（不改 T4）；resolver 共享键 `repo_id+revision+cache_dir`；`details/models.md` 模型清单改由 `gen-model-reference.mjs` 生成。
- 终态收口：`operators_reference` 按 `FORMULAS.group` 聚合；跨端契约 [`docs/details/models/source_contract.json`](docs/details/models/source_contract.json) 锁来源类型 / auto fallback / revision 默认 / 错误分类 / Graph 协议字段；前后端测试对这份 JSON。
- `models/` 按 `architectures[0]` 拆文件（对标 vLLM `models/<arch>`）。MTP/DSpark 写在该架构文件里（`deepseek_v4.js`、`qwen3_5.js`、`qwen4_exp.js`）；SharedHead 留在 `deepseek_mtp.js` 给 GLM-5 Next 引用。删 `layers/mtp.js` 共享 dispatcher。
- T4 C4 期望侧对齐叶 `dsv4_sparse_mla`：`min(T, index_topk)` 因果三角；窗口混合读只进 bytes。
- Task #41：normalize 瘦到字段别名。删 `indexer*` 兼容字段；DSA/QSA 分族是唯一入口。`sharedExperts` / `sharedExpertGate` 看 `shared_expert_intermediate_size`（vLLM qwen3_moe / Qwen4Exp），不再用 `model_type` 子串——Flash-Next 因此补上 shared expert 分支。MHC 看 `mhc`/`hc_mult`；缺 `mhc_post_mult_value` 时开了 MHC 用 vLLM 默认 2.0。vision gated MLP 看 `hidden_act`。`StructureNodeBase` 抽出共用字段；解析入口收成 `model_structure_viewer.resolve`。
- 删 extractor 容器 `*Macs`（`attentionCoreMacs` 的 T² 等）。`type=attention` 按 §2.4 返回 null，打分只走叶 `FORMULAS[operator_id]`。
- PLE ngram 表改为 `type=embedding` 子叶（照抄 `Qwen4ExpTextNGramEmbedding` 的 `nn.Embedding` + 素数 pad）。S3 Flash-Next 29% 登记项删除。
- S3：catalog 58/59 入库 `header-truth.json`（Kimi-K3 跳过）。图声明逻辑元素对 header 逻辑元素；量化按 dtype 解包；MTP 是否计入扫 header 张量名（`mtp.{i}` / 越界 `layers.{n}`，对标 vLLM load_weights）。登记：V4-Flash / Vision-Exp / Pro 旧仓 MTP 层数不全。
- `fromNode` 只抽 ctx：`countsForNode` = `FORMULAS[id].fromNode(env)` → `.counts(ctx)`。scores/context、SDPA bytes、稀疏叶、SWA/C128、causal conv、KDA state、embed gather 的动作向量升到 `counts.js`。`type=attention` 容器计费保留。
- 结构对账补 params：meta `named_parameters().numel` ↔ 前端 `weightMatrices` 声明元素（catalog 无 `params` 时也能比；tied `shared` 组跳过）。
- FlopCounterMode 矩阵抽查：独立 Linear / BMM / 深度可分 Conv1d 夹具，msv MAC × 2 == torch FLOPs。不对 catalog 整模型跑 forward。
- 删 `derivedWeights.js` config 闭式。身份测试期望侧 walk 图声明（T4 / 锚 1）；台账参数量级走 `graphWeightCapacity`，与 UI 同口径。无 header 不是死循环——闭式不是 header 的替身。
- 删 `config/plan.js`：组网逐层调度搬到 `layers/schedule.js`（读 HF `layer_types` / `first_k_dense_replace` / `compress_ratios`），cost 零 import。
- 共享 layer 不再按 `modelType ===` 分派。DSA vs QSA 用 `kvLoraRank`；fused QKV / sigmoid router / hash MoE / latent MoE / vision merger MLP 写进 `ARCH_RECIPES`。§8.1 家族名 10→8。
- 删 `formula_id`：公式索引读 `operator_id`（flop_registry / vLLM 一个 id）。
- Registry 键改为 `config.architectures[0]`（对标 vLLM `_TEXT_GENERATION_MODELS` / SGLang `_ModelRegistry.models`）。删除自制 `gqa-decoder` 九宫格、`ARCHITECTURE_ALIASES`、`ARCHITECTURE_CATALOG`、`withVision`。视觉塔是该建模函数内部的可选子模块。
- 删除角色表（`roles.js` / `SUFFIX_ROLES` / 节点 `role`）。checkpoint 按模块路径绑定：剥 HF 根包装 `model.` / `language_model.` 后相等匹配。
- 图节点 id 改为 HF `_modules` 名：文本栈 `layers`（MiniMax-M3 文本塔 `language_model`），视觉塔 `visual` / `vision_tower`。不再用自制 `decoder` / `text_decoder`。
- 目录对齐：`structure/layers/` 共享模块、`structure/models/` 按 `architectures[0]` 组网、`structure/operators/` = formulas + ops 工厂。删除 `model_executor/`（msv 不执行模型）。
- 配方旗标（`linearAttentionMode` / `normMode` / `sharedExpertsAreFused` / `visionInternalMerger` / `attentionOutputGate`）组网直接读 `ARCH_RECIPES` 的 `recipe*`。逐层调度读 HF 字段（`layer_types` / `first_k_dense_replace` / `compress_ratios`），不经产品对象。
- Graph IR 仍是 module/layer 树的数据结构；summary 只留 `architecture`（HF 类名），不再写 `canonical_architecture`。
- 删 `hfModulePrefix` / `hfModuleClass`：不再从 `architectures[0]` 剥任务后缀再拼 `FooAttention`。配方写 HF 全名，没写用词干。DeepSeek-V4 MoE 写 `DeepseekV4SparseMoeBlock`。vLLM/SGLang 每个模型文件手写 class，没有构词器。
- `scripts/bind-source-ref.mjs`：`--verify` 只把 Transformers 构造失败当失败；`structurally_consistent` 只报告。walk 折叠更新走 `GraphDraft.replace_node`。
- AutoConfig：catalog `auto_map` 同时有 AutoConfig 和 AutoModel 时走 remote config（DeepSeek-V3 / Kimi-K2 的 `rope_theta` 与 Hub modeling 配对）；只有 AutoConfig 且 `model_type` 已在 transformers `CONFIG_MAPPING` 时用库内实现（MiniMax-M3 那份 `from ...modeling_rope_utils` 不再当 remote code）。`AutoModel.from_config` 仍信任 remote。
- introspect walk 对 `ModuleList`/`Sequential` 只展开连续同构子模块的第一个代表，其余记 `repeat`（DeepSeek-V3 remote 256 专家不再先建 7 万节点）。同构判定含直接子模块类名，`first_k_dense_replace` 的 dense MLP 与 MoE 层会拆开。`GraphDraft.add_dataflow` 改为 O(1) 索引。不改上游 modeling。
- Decoder 注意力路径段照抄 transformers / vLLM / SGLang 属性名：默认 `self_attn`；Qwen3.5 / Qwen4Exp 的 GDN 层用 `linear_attn`。去掉把 `linear_attn` 改写成 `self_attn` 的绑定别名。Qwen4Exp linear 类名改为 `Qwen4ExpTextGatedDeltaNet`。
- Qwen3.5 混合注意力 class 按 transformers 拆分：linear 层 `Qwen3_5GatedDeltaNet`、full 层 `Qwen3_5Attention`。RMSNorm 容器 class 走架构前缀（`Qwen3_5RMSNorm`），不再写死 `GemmaRMSNorm`。
- 模块 `attributes.class` 改为 transformers 架构类名：从 `architectures[0]` 剥 `ForCausalLM`/`ForConditionalGeneration` 得到前缀，再拼 `Attention`/`DecoderLayer`/`MLP`/`MoE`。删除自研 `GQAAttention`/`DecoderStack`/`RoutedMoE`。算法身份仍在 `attention_kind`。同类型后缀差异（`MoE`/`SparseMoeBlock`、`TextAttention`）登记在 `ARCH_RECIPES`。
- Transformers 校验失败分三类文案：后端不可达（需 `msv serve`）、worker 超时/崩溃、构造失败；未对账不是失败。
- `source_ref` 采集照抄 modelmap annotate：`inspect.getsourcefile` + 包根前缀匹配；产物 `models/<org>/<id>/source-ref.json`；前端按对账路径绑定，版本不一致去掉 `#L`，inspect 失败留空。
- 删除权重分片与量化枚举回退（步骤 3 收口）：weightMatrices 是权重归属唯一入口，无声明带权叶 = unknown；router 分片轴修正为 replicated（vLLM GateLinear extends ReplicatedLinear）。
- fused shared expert 判定单源化（步骤 5）：删 normalize 的 model_type 子串第二判定源，归 archs 配方；原"双组声明"假设经 checkpoint 取证作废。
- 并行计划 schema 单源（步骤 4）：cost/parallelPlan.js；协议校验执法（专家域闭合/整除/moe_tp=tp）；UI 第四消费者（MoE TP/EP、词表并行、world_size 只读）。
- 未知架构统一 `unsupported`（执行路线步骤 2）：删除 `generic-decoder` 字段推断兜底与 `generic-config` 分支，alias 精确表未命中的架构以空网络走完管线并枚举支持项；诊断 code 改名 `unsupported-architecture`，`models/generic.js` 删除。
- 后端 introspection 改为通过 `GraphDraft` 直接生成 Graph IR v2，`StructureNode` 只作为兼容投影和旧调用入口。
- 前端搜索、节点选择、祖先展开、面包屑和顶层模块列表优先从 Graph IR 稳定路径读取，新增 graph selector 单测。
- `ModelStructure` 统一校验 graph/root 互相投影：Graph IR 为规范载荷，root-only 旧调用仍可用，graph-only 载荷自动生成 root 兼容视图。
- 成本汇总、通信、并行投影和节点 lens 的生产入口改为 graph-only；root 仅保留给旧测试和兼容调用。
- Architecture 布局从 Graph IR 节点直接构造临时画布视图，不再调用 legacy `projectGraphToTree`。
- Materializer 的模型摘要直接读取 Graph IR root fact，避免为非兼容字段重复投影树。
- 详情面包屑优先从 Graph IR parent links 构造，root 仅作为旧数据 fallback。
- `/api/structure` 现在默认返回 Graph IR v2，不再序列化 root；显式 legacy `ModelStructure` 调用仍可获得投影 root。
- App 搜索/选择/展开以及详情摘要/面包屑已切换为 Graph IR-only，root fallback 仅保留在导出、布局兼容和旧测试边界。
- 节点 lens 移除 root fallback，测试和生产入口统一使用 Graph IR。
- MiniMax M2/M3 的 GQA、稀疏 attention dataflow 改为 builder 声明边，移除对应 materializer display-name inference。
- Qwen3.5/3.6 的 linear/full attention dataflow 改为 builder 声明边，覆盖不同规模和配置变体。
- DeepSeek V3.2、GLM DSA/Flash 和 Qwen4Exp 的 QSA dataflow 改为 builder 声明边。
- DeepSeek V4 Flash/Pro DSV4 attention dataflow 改为按 compressor 变体声明边。
- Kimi K3、GLM5 Flash、Qwen4Exp linear attention dataflow 改为按 qkvz/非 qkvz 变体声明边。
- Graph materializer 改为 declaration-only，不再在生产路径按 display name 推断 semantic edges；ELK 将 declared edges 作为显式语义流布局。

### 移除

- 删除产品代码的 `/api/*` 请求与 Vite 后端代理；旧 auto 走内置→远程，旧 local 提示浏览器重新选择目录。Python CLI/API 兼容保留。
- 删死接口 `POST /api/export`（前端本地 `exporters.js`，CLI `msv inspect --format`）。清真死代码：`scorePairsLegacy` / `graphPaths` / `product` / `StructureDiagram.jsx` 壳、`ModelSourceResolver.ensure_remote_code`、`reset_package_roots`、`flatten_source_refs`、`semantics.family`、`NoopRuntimePatch`、空操作 `exclude={"root"}`、自研 `sourceCacheKey`。动作向量合计接通 `kvRead`/`indexRead` 与 `computeDtypes.tf32→matrixTf32`（Accelergy action 名不丢）；同步 layout 返回 containerFrames。
- 删生产零调用的 `compare_structure_summary`。

### 修复

- 修复详情页标题版本号与入口不一致、DSV4 Flash Vision Tower 不可展开，以及 graph-only 结构进入 layout 时的层级/边连接问题；补齐 DSV4 Flash Vision attention 连通性回归。

### 验证

- 本阶段验证：后端 `148 passed`，前端 `195 passed`，内置模型 `59/59`，生产构建通过，Playwright 桌面/移动 `6/6` 通过。

### 说明

- 未做（触发池，见 `docs/implementation_plan.md`）：算子 `explanation` 双语、chrome 三元收 catalog、芯片 `notes` 翻译、`collectDiagnostics` 中文 catalog。
- 后续终态写入 [`docs/implementation_plan.md`](docs/implementation_plan.md)（2026-09-14）：产品图保持折叠（`repeat`，不展开全层）；四本账并行（容量 / GEMM / vector+sfu / bytes）互不塞入；`FORMULAS[id].group` 抄 SGLang `kernels/ops/` 有对位的组，不自造 `residual_mixing`，ple 暂不归组；topk 终态写出 `(values, indices)`；embedding/RMSNorm 走 bytes+SFU 身份，不进 T4 matrix；resolver 共享键 `repo_id+revision+cache_dir`，运行时不合并；`details/models.md` 只生成清单。明确不做：59 个 checkpoint 文件、产品图展开、对账 DSL、Kimi-K3 dump、整模型 FlopCounter。
- Kimi-K3 不做 `dump-source-ref` / `verify --graph`：Hub modeling 在 import 时拉 `fla.modules` / `fla.ops.kda`（Triton）；transformers 无 `kimi_k3` 入库实现；不 hook Triton / 不 stub fla。结构模板继续用 catalog modeling 作二等证据。

## [0.2.0] - 2026-09-06

### 新增

- 前端可直连 Hugging Face / ModelScope 获取公开配置与 safetensors header；无模板模型可直接用 checkpoint trie 生成含参模块树。
- 新增权重、KV、激活、运行时和通信缓冲显存分解，以及 Prefill/Decode 的逐模块 MACs 与三类 roofline bound。
- 新增 TP/PP/EP/DP given-plan 投影、逐 stage fit、最大上下文、通信量和 PD 分离分析。
- 新增互斥的芯片对比与方案对比模式，只突出 bound 翻转节点；公式、Architecture 和 Layers 使用同一路径双向联动。
- 公开芯片目录增加 A100、H100、L40S 官方规格及字段级来源；保留 `chips.local.json` 与会话手动录入入口。
- 内部结构 IR 升级为 `version: 2`；GitHub Pages 官方工作流增加前端单测和 59 模型验证闸门。
- 新增测试 Skill 文档，固定单测、后端 transformers/API 验证和浏览器页面验证流程。
- 建立基于 Keep a Changelog 和 Semantic Versioning 的版本管理流程。
- Layers 卡片和详情面板增加输入/输出维度，使用 `batch`、`sequence`、`hidden size` 这类完整名字，避免缩写看不懂。
- 前端结构生成器增加统一的 shape 推导，覆盖 embedding、decoder、attention、MLP、MoE、norm、lm head、vision tower 和 projector。
- 页面级验证增加 readable shape 检查，确认 Layers 展开后能看到输入/输出维度。
- 前端增加状态诊断，可以区分前端组网、后端 meta introspection 和修复后的 meta introspection。
- 前端可以从粘贴的 config JSON 生成结构，结果里包含模块、算子和公式信息。
- 新增 `frontend/src/structure` 结构目录，拆分为 config 归一化、registry、模型构建、layers、ops、formulas、IR、materializers、diagnostics 和 catalog。
- 新增仓库内置模型配置目录 `models/`，方便直接用 `--root ./models` 启动和验证，也能用于静态部署。
- 新增 `models/catalog.json` 和前端 `builtin` 来源，GitHub Pages 这类静态站点也可以直接读取内置配置并在前端组网。
- 新增内置模型验证脚本 `npm run verify:models`，用于检查 catalog 中的配置能否完成前端组网。
- 新增页面级验证脚本 `npm run verify:page`，通过 Chrome 打开静态页面，逐个模型验证 `builtin` 生成链路。
- 新增 `/api/local/config`，网页端可以直接读取本地 `config.json`，不必先调用后端模型 introspection。
- 新增后端 transformers 验证入口：`msv verify` 和 `POST /api/verify`。它们只检查 meta-device 下 `AutoModel.from_config` 是否成功，不使用 config fallback。
- Transformers 验证遇到本机缺少 FlashAttention2 时，会临时切到 `sdpa` 重新做结构验证，并在 diagnostics 中记录 `attention_backend_retry`。
- Transformers 验证增加 MiniMax-M2.7 `rope_parameters` 兼容、Kimi-K2.5/Kimi-K2.6 `is_torch_fx_available` 和 `tie_weights` 签名兼容。
- 后端结构接口复用同一套 transformers 兼容逻辑，避免 `msv verify` 通过但 `/api/structure` 失败。
- 新增中文架构说明：`docs/frontend_structure_architecture.md`。
- 前端支持 JSON、Mermaid 和 DOT 导出，config-only 场景不再依赖 `/api/export`。
- 增加前端单测，覆盖架构图默认 fit/center 和结构状态文案。

### 修复

- 修复 MLA KV 被误算为两份 latent、GQA/DP-attention KV 切分、PP fold 重复倍数和首尾 stage 平均摊薄问题。
- 修复 EP all-to-all 被多个节点重复归因、专家路径未按 EP 投影，以及 TP/EP 方案对比仍使用未切分节点成本的问题。
- 修复 checkpoint 真值参与前端构建时仍显示 `Frontend template` 的状态错误。
- 移动端页头不再粘性遮挡 Architecture 控件。
- 补齐 config 归一化里的 `head_dim`、`intermediate_size`、`moe_intermediate_size` 和 `vocab_size`，让维度展示能带上具体数值。
- 对相同结构请求增加进程内缓存，减少重复的后端 introspection 开销。
- 移除后端 config 兜底结构。`/api/structure` 和 `msv inspect` 现在只返回 transformers introspection 的真实结果；不支持的模型会直接报错。
- Architecture 图默认居中并适配窗口，缩放按钮仍然基于 fit 后的视图工作。
- Layers 支持折叠重复 pattern，例如 `A x3 + B + A x3 + B` 可以合成一个 pattern group，同时不隐藏尾部不完整结构。
- 调整 loading 和诊断文案，生成中显示 `Generating...`，结构来源和修复策略用状态标签展示。
- 后端 worker 会屏蔽第三方 transformers 代码写到 stdout/stderr 的日志，避免 `msv inspect --format json` 输出被污染。
- 后端默认 worker 超时调到 90 秒，避免 Kimi-K2.5 这类多次 transformers 兼容重试的结构检查被过早杀掉。
- Hugging Face tree 查询是元数据补全的 best-effort 探测，网络失败时不再向 CLI stderr 打 warning。

### 已知问题

- 后端结构接口依赖 transformers 和本地 remote code。新模型如果还没有被 transformers 支持，会返回明确错误；静态页面的 `builtin` 和 `config` 来源仍然走前端组网。
- 页面验证脚本 `npm --prefix frontend run verify:page` 仍需适配现版 React Flow 页面选择器，当前未将其作为发布闸门。
- 国产芯片公开规格目录按当前计划暂缓；非公开或未完整公开的数据仍通过本地配置或手动录入，不在仓库中填估算值。

### 验证

- 前端单测：`npm --prefix frontend test`，172 个用例通过；F3–F17 中要求测试的公式均有对应用例。
- 前端内置模型结构验证：`npm --prefix frontend run verify:models`，59/59 通过。
- 前端构建：`npm --prefix frontend run build` 通过。
- 浏览器手动验证：SmolLM2-135M checkpoint 节点账本与模型参数均为 134,515,008；Qwen 低互联 Decode TP1→TP8 出现 2 个 `memory→comm` 翻转；后端 local/settings 路径通过。
- 后端单测：`.venv/bin/pytest -q`，130 个用例通过。

## [0.1.0] - 2026-07-04

### 新增

- 支持从本地模型目录和 Hugging Face model id 查看模型结构。
- 提供 FastAPI 服务，包含本地模型列表、Hugging Face 查询、结构生成、导出和设置接口。
- 提供 React 网页端，包含数据来源选择、本地缓存抽屉、summary 标签、Architecture、Layers、Export 和 Raw Config 标签页。
- 使用 `$MODEL_ROOT/<org>/<model>/config.json` 作为本地模型缓存布局。
- Hugging Face 只缓存 `config.json`、`README.md`、`configuration_*.py`、`modeling_*.py` 和 `tokenization_*.py`，不会缓存权重。
- 支持 meta-device 模型 introspection，并提供 config-only fallback 诊断。
- 针对部分 remote-code/config 兼容问题加入修复逻辑，包括 DeepSeek import 兼容和 MiniMax-M3 config 适配。
- 支持 JSON、Mermaid 和 DOT 导出。
- 增加测试，覆盖 resolver、API 结构响应、修复策略、折叠逻辑、fallback 构造和导出。

### 说明

- 这个工具用于从模型配置和元数据查看结构。它不下载权重，也不运行推理。

[Unreleased]: https://github.com/KinChow/model-structure-viewer/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/KinChow/model-structure-viewer/releases/tag/v0.3.0
[0.2.0]: https://github.com/KinChow/model-structure-viewer/releases/tag/v0.2.0
[0.1.0]: https://github.com/KinChow/model-structure-viewer/releases/tag/v0.1.0
