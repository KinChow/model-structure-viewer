# 设计文档：核心模块与数据流

## 文档定位

本文回答"MSV 这台机器是怎么运转的"：每个模块负责什么、数据在模块之间怎么流动、哪些对象是被
承认的事实载荷。

| 文档 | 回答的问题 |
|---|---|
| [`architecture.md`](architecture.md) | 边界与协议：谁在用 MSV，前后端怎么切，共享什么契约 |
| **本文 `design.md`** | **机制：模块职责、调用顺序、数据流管线、关键设计决策** |
| [`details/modules.md`](details/modules.md) | 实现细节：单个 builder / layer / operator / 公式 / IR 与诊断 |
| [`principles.md`](principles.md) | 强制约束，优先级高于本文 |

三者不做内容合并：本文描述结构，细节文档描述清单，原则文档描述红线。

阅读顺序建议：先看本文第 2 节拿到全局骨架，再按需要跳到对应子系统的数据流小节。

---

## 1. 设计总览

MSV 由**一个产品运行时**（浏览器）和**一条旁路工具链**（Python CLI/API）组成。两者各自能产出
同一份 Graph Protocol v2，但**互不依赖、不共享运行时对象**——网页从不把后端当作运行时依赖。

```mermaid
flowchart TB
  subgraph PRODUCT["产品运行时 · 浏览器（无后端依赖）"]
    direction TB
    SOURCE["① 制品层<br/>ModelArtifacts<br/>config + 可选 truth/source-ref"]
    PIPE["② 组网管线<br/>structure/**<br/>config → registry → models → IR → materialize"]
    GRAPH["③ 事实载荷<br/>Graph IR v2"]
    CONSUME["④ 消费层<br/>selectors · cost · diagram · export"]
    SOURCE --> PIPE --> GRAPH --> CONSUME
  end

  subgraph SIDE["旁路工具链 · Python CLI/API（开发、取证、Transformers 验证）"]
    direction TB
    RESOLVE["resolve/**<br/>来源解析 + 本地快照"]
    INTRO["structure/**<br/>meta-device introspection"]
    VERIFY["verification/**<br/>evidence + 对账"]
    RESOLVE --> INTRO
    RESOLVE --> VERIFY
  end

  HUBS["公开 Hub · 浏览器 File API · 内置 models/"]
  HUBS --> SOURCE
  HUBS --> RESOLVE
  VERIFY -. "msv_graph 上行" .-> GRAPH
```

三条硬边界，贯穿全文：

1. **网页不请求 `/api/*`。** Vite 开发服务器也不代理。Transformers 验证、服务端设置、结构生成
   都不在产品路径上。
2. **Graph IR v2 是唯一产品结构载荷。** builder network、瞬态 StructureNode 树、Frontend
   Builder IR v3、layout projection 都只是构建期或视图层中间态。
3. **后端 Graph 不是网页的第二个事实源。** 后端产出的 Graph 供 CLI/取证/ `/api/verify` 对账，
   不回写前端产品 Graph。

---

## 2. 核心模块清单

### 2.1 前端产品运行时

根目录 `frontend/src/`，按"入口 → 编排 → 制品 → 组网 → 事实 → 消费"分层。ES 模块层面无环
（Tarjan 验证为 0），层间依赖方向严格自上而下。

| 层 | 模块 | 职责 |
|---|---|---|
| 入口 | `App.jsx` | viewer 根状态容器：`selectedNodePath`、`searchTerm`、`layersExpandedPaths`、`zoom`、`chips`、`theme`、`frameworkProfile` |
| 入口 | `components/ModelEntry.jsx` | 模型来源入口：Hub ID / 内置模型 / 浏览器本地文件夹 |
| 编排 | `hooks/useStructure.js` | 唯一异步编排：加载制品 → 组网；用 `requestRef` 做请求去抖，并发只保留最后一次 |
| 编排 | `components/DetailWorkspace.jsx` | **真正的一致性 hub**：INSPECTOR / 图 / 成本面板的状态地址都在这里 |
| 制品 | `model/modelArtifacts.js` | 纯数据构造和权重证据状态判定，离线建图与网页共用 |
| 来源适配 | `model/loadModelArtifacts.js` | 选择来源、加载数据、处理超时与回退 |
| 事实 | `structure/**` | 组网管线，见 §3 |
| 消费 | `graph/selectors.js` | 按 `parent_id/order` 重建树形视图（临时投影，不是独立载荷） |
| 消费 | `cost/**` | 理论成本引擎，见 §4 |
| 消费 | `diagram/**` | 布局与渲染，见 §5 |
| 消费 | `exporters.js` | json / mermaid / dot 导出 |
| 基础 | `i18n/` | ICU catalog，引擎只发 `{code, params}`，UI 负责渲染（对标 LSP Diagnostic.code） |

### 2.2 `structure/` 组网子系统

组网是本项目的核心。`structure/` 内部 13 个子目录不是串行的流水线阶段，而是**四层协作**：

```text
数据层   archs/               家族配方（写不出 config 字段判据的知识）
        config/              异构 config → 扁平字段视图
查表层   registry/            architectures[0] → 是否支持
组网层   models/  layers/  operators/    装配器 → 模块块 → 算子叶 + 公式
固化层   ir/  materializers/  graph/  truth/  source_ref/  diagnostics/
```

| 目录 | 一句话职责 | 关键导出 |
|---|---|---|
| `archs/` | 登记"config 里读不出来"的家族事实：HF 类名、Vision 塔形态、checkpoint 路径别名 | `ARCH_RECIPES`、`archRecipe()`、`checkpointPathAliases()`、`recipeStateKind()` |
| `config/` | 把异构 HF config 归一成约 130 个字段的扁平视图 | `normalizeConfig()`、`LAYER_KEYS`、`tensorDims()`、`visionDimensions()` |
| `registry/` | `config.architectures[0]` 原字符串查表，**无子串匹配** | `resolveArchitecture()`、`hasModelArchitecture()` |
| `models/` | 每个架构的顶层装配器：decoder 主干 + MTP 投机头 + 多模态分支 | `MODELS`（17 键）、`buildNetwork()`、13 个 `assembleXxx.js` |
| `layers/` | 可复用模块级构建块：embedding / attn / mlp / moe / norm / vision / projector / 残差 / 混合 | `decoderStackNetwork()`、`attentionModule()`、`moeModule()`、`visionTowerModule()`、`layerScheduleOf()` |
| `operators/` | 算子叶声明 + 算力/访存公式库。**不参与组网**，供 `cost/` 消费 | `operatorSpec()`、`FORMULAS`、`countsForNode()` |
| `ir/` | Frontend Builder IR v3 的唯一构造点 | `createStructureIr()` |
| `materializers/` | IR v3 → `{summary, source, graph, extra_config}` 的物化出口 | `materializeModelStructure()`、`structureNodeFromSpec()` |
| `graph/` | spec 树 → Graph IR v2（节点扁平化 + 边推导）+ 图查询 | `materializeStructureGraph()`、`materializeDeclaredEdges()`、`graphChildren()` |
| `truth/` | safetensors 真值 → trie → 折叠模块树 → 绑回图 + gap 追加 | `buildTrie()`、`buildSkeleton()`、`enrichGraphWithTruth()`、`canonicalModulePath()` |
| `source_ref/` | 把 catalog 的 `source-ref.json`（类定义 `file:line`）绑到节点 | `bindSourceRefToGraph()`、`displaySourceRef()` |
| `diagnostics/` | 组网期诊断：不支持架构、缺层数、算子计数 | `collectDiagnostics()` |
| `catalog/` | 内置模型清单、静态资源路径、展示排序 | `staticAssetPath()`、`modelConfigPath()`、`sortModelsBy*` |

**registry 不是 trie。** 它是 `MODELS[architectures[0]]` 的平表查询（17 个架构键，其中 4 个
复用其他装配器，实际装配器 13 个）。真正的 trie 在 `truth/skeleton.js`，服务于 safetensors 的
张量 key。这两个容易混淆，务必区分。

### 2.3 Python 旁路工具链

根目录 `src/model_structure_viewer/`。这是**独立的第二条组网实现**（transformers meta-device
实例化 + 遍历 `nn.Module` 树），与前端模板组网不共享任何代码。

| 模块 | 职责 |
|---|---|
| `api.py` / `cli.py` | 两个接入点，都下沉到 `service.py`（service 独立存在是为了让 CLI 不必 import FastAPI app） |
| `service.py` | 业务编排：进程内 LRU 缓存 + **子进程 spawn** + 请求级 settings 注入 |
| `resolve/` | 来源解析：`auto` 三级瀑布（builtin → 本地快照 → HF）、`prefer-local/refresh/offline` 三种缓存策略、remote code 白名单下载 |
| `structure/` | meta-device introspection → 后端 Graph v2；`fold.py` 是折叠规则唯一来源；`semantics.py` 类型规则表 |
| `structure/repair/` | 窄修复策略：只对**已核实的具体第三方不兼容**打补丁，策略必须 `matches()` 收窄到具体家族 + 具体错误串 |
| `verification/` | `msv verify`：meta 构造 → per-module evidence → 与前端 Graph 三分类对账 |
| `schemas.py` | 全部 Pydantic 契约，`StructureGraph` 即 Graph Protocol v2 的后端定义 |
| `exporters.py` | 后端导出，与前端导出刻意并存（前端服务静态部署，后端做 golden 对照） |

---

## 3. 数据流一：结构组网

### 3.1 全景

```mermaid
flowchart TB
  A["ModelArtifacts<br/>config / truth / sourceRef / endpoints"] --> B["buildStructureFromConfig"]
  B --> C["① normalizeConfig<br/>config/normalize.js"]
  C --> D["② applyFrameworkProfile<br/>+ checkpointMtpTensorCount"]
  D --> E["③ resolveArchitecture<br/>registry/ 查表"]
  E --> F["④ buildNetwork<br/>models/ → layers/ → operators/<br/>产出 networkSpec 树"]
  F --> G["⑤ createStructureIr<br/>Frontend Builder IR v3"]
  G --> H["⑥ structureNodeFromSpec<br/>瞬态 StructureNode 树"]
  H --> I["⑦ materializeStructureGraph<br/>扁平化 + 边推导 → Graph IR v2"]
  I --> J["⑧ enrichGraphWithTruth<br/>safetensors 真值绑定 + gap 追加"]
  J --> K["⑨ bindSourceRefToGraph<br/>源码坐标绑定"]
  K --> L["ModelStructure<br/>summary / source / graph / extra_config"]
```

每一步的具体责任：

| 步 | 位置 | 做什么 | 关键细节 |
|---|---|---|---|
| ① | `config/normalize.js:117` | 异构 config → 约 130 字段扁平视图 | `hasVision`、`layers`、`textConfig` 等派生字段在此定型 |
| ② | `buildStructure.js:26-37` | 补 SSM/住留 dtype | **仅在 config 未声明时**写入，不改 config 已给的值 |
| ②' | `buildStructure.js:16-21` | 抑制幻影 MTP | 用 truth 的张量数反推 `checkpointMtpTensorCount` |
| ③ | `registry/resolveArchitecture.js:11` | 架构别名 → 支持的装配器 | 命中得 `architecture-alias`，否则 `unsupported` |
| ④ | `models/index.js:59` | 装配器递归展开成 networkSpec | 装配器 → `layers/*` → `operators/ops` 协作产出 |
| ⑤ | `ir/createStructureIr.js:3` | 装进 IR v3 信封 | 含 `diagnostics`（resolution / operator_count / warnings / unsupported） |
| ⑥ | `materializers/modelStructure.js:13` | spec → 瞬态树 | 根 `type:"model"`；算子把 `operatorId` 塞进 `attributes` |
| ⑦ | `graph/materializeStructureGraph.js:21` | 树 → 扁平 Graph v2 | 见 §3.2 的边推导优先级 |
| ⑧ | `truth/graphTruth.js:305` | 真值 + gap | 决定 `summary.strategy`，见 §3.3 |
| ⑨ | `source_ref/bindSourceRef.js:115` | 绑 `file:line` | 未命中静默跳过，诊断挂 `source.diagnostics.source_ref` |

未命中装配器时 `buildNetwork` 返回**空** networkSpec，**不编造结构**（对标 vLLM
`_raise_for_unsupported`）。这与后端的取舍一致：宁可报错，也不给一份看起来能用的结构。

### 3.2 边的推导优先级

Graph 的边不是全靠 builder 显式声明，而是三级推导（`graph/materializeStructureGraph.js`）：

| 优先级 | `evidence` | 来源 |
|---|---|---|
| 1 | `declared` | `attributes.dataflow_edges` 显式声明 |
| 2 | `shape-match` | 同父兄弟间 `input_shape` / `output_shape` 全等推断 |
| 3 | `module-order` | 兄弟顺序兜底；若该父节点已有声明边则**不再补** |

这解释了为什么不能把所有边都说成"builder 声明的边"。消费者如需判断边可信度，读 `evidence`
字段。

### 3.3 truth 绑定与 `summary.strategy`

safetensors 真值走 trie 折叠后绑回图（`truth/skeleton.js`）：

1. `splitTensorName()` 去掉最后一段参数名，余下即 nn.Module 路径；
2. `buildTrie()` 按 `.` 切分插入 `Map` trie；
3. `convertNode()` 中 `segmentFoldsCleanly()` 判定 `0..n-1` 连续数字段 → 折叠成
   `type:"list", repeat:n`（同构性由 `sameSubtree()` 校验）；
4. 两端都用 `canonicalModulePath()` 剥 `model.` / `language_model.`，再套
   `checkpointPathAliases()`（如 MTP 尾层 `layers.N.*` → `mtp.*`）；
5. 未用上的真值节点作为 `checkpoint_gaps` 子树挂到根，**保证权重恒等式闭合**。

`summary.strategy` 的六个取值因此而来：

| strategy | 含义 |
|---|---|
| `frontend-architecture-template` | 仅模板，无 checkpoint 真值 |
| `template+truth` / `template+truth-file` | 模板给结构，checkpoint 给参数真值 |
| `skeleton-truth` / `skeleton-truth-file` | 无匹配模板，直接用张量路径造模块树 |
| `template+header-truth` | 只有 header 摘要，无逐张量表 |
| `no-truth` | 无真值 |
| （后端）`meta-introspect` / `repaired-meta-introspect` | transformers meta 构造成功 / 修复后成功 |

### 3.4 入口：`ModelArtifacts`

`model/modelArtifacts.js` 的 `createModelArtifacts` 接收已经读入的数据。
它与 `structure/buildStructure.js` 可以在只安装 Node 的环境中运行。联网客户端、浏览器文件读取和
翻译组件留在调用方。原有加载模块保留构造函数和状态常量的导出，兼容现有调用方。

主要字段包括 `config`、`modelId`、`revision`、`source`、
`checkpointTruth`、`checkpointTruthStatus`、`checkpointTruthError`、`configEndpoint`、
`checkpointTruthEndpoint`、`sourceRef`。

`checkpointTruthStatus` 支持 `available`、`partial`、`empty`、`unavailable`、`unverified`
和 `not-requested`。构造函数仅在 `available` 时保留可用于建图的权重证据。未请求与请求失败
分别记为 `not-requested` 和 `unavailable`。当加载器显式设置 `deferredTruth` 时，
`hooks/useStructure.js` 先展示当前结构，再异步补充证据。

来源填充差异：

| 来源 | config 读取 | truth 读取 | sourceRef |
|---|---|---|---|
| `builtin` | 静态 `/models/<org>/<model>/config.json` | sidecar `skeleton-truth.json` / `header-truth.json` 优先，否则 HF → ModelScope | 有 |
| `hf` | 浏览器直连 huggingface → modelscope | 同上，10s 超时逐个 endpoint | 无 |
| `config`（含本地目录） | 浏览器 File API 选文件夹 | `readLocalSafetensorsHeaders` 读本地 header | 无 |

`local` 作为**网页来源**已被废弃。`loadModelArtifacts.js` 对 `source === "local"`
直接抛错引导重新选择目录。本地目录实际走 `source: "config"`。

---

## 4. 数据流二：理论成本估算

成本引擎**只存在于前端**，后端没有成本逻辑。所有数字性质是"理论估算"，不是性能仿真，更不能
当作 TTFT/TPOT/吞吐等服务指标。

### 4.1 两条链路

```mermaid
flowchart TB
  G["Graph IR v2"] --> W["walkStructure<br/>cost/traverse.js<br/>唯一遍历器"]
  W --> M1["模型级 aggregateCost"]
  W --> M2["节点级 buildNodeLens"]

  M1 --> A1["aggregateModelMemory<br/>→ buildCostAccounting<br/>显存账本唯一事实源"]
  M1 --> A2["computeNodeCosts → countsForNode<br/>逐节点 MACs / 动作向量"]
  A1 --> A3["projectPlan<br/>TP/PP/EP/DP 单卡投影"]
  A2 --> A4["classifyRoofline<br/>五路时间取 max = 下界"]
  A3 --> A5["CostSummary 面板"]
  A4 --> A5

  M2 --> B1["nodeCostPerCard 逐行 own 值<br/>（禁止对已切片二次投影）"]
  B1 --> B2["aggregateNodeCosts 自底向上累加"]
  B2 --> B3["classifyRoofline 逐节点"]
  B3 --> B4["图上 C/M/V 徽标 + Inspector"]
```

| 链路 | 入口 | 位置 | 被谁调用 | 产出 |
|---|---|---|---|---|
| 模型级 | `aggregateCost` | `cost/aggregate.js:80` | `CostSummary.jsx` | 阶段显存、通信量、roofline bound、逐 stage 分解 |
| 节点级 | `buildNodeLens` | **`diagram/lens.js:10`** | `DetailWorkspace.jsx`、`ArchitectureTab.jsx` | `path → { roofline, metrics }` |

> **易错点**：`buildNodeLens` 在 `diagram/` 而不是 `cost/`。它是 diagram → cost 的**唯一**
> 反向依赖（连同 7 个 cost import）。说"成本都在 cost/ 里"是不准确的。

### 4.2 显存账本

唯一入口 `buildCostAccounting`（`cost/memory.js:435`），返回三个所有权桶
`main / draft / shared`，每桶含：

```text
weightBytes + bufferBytes + kvBytes + stateBytes + speculativeStateBytes = vramBytes
```

`pools` 做逻辑 cache 池去重，`buffers` 是 `buffer_elements × 4B int32`，`evidence` 记录
`formulaSources` / `profileRules` 和 **`unknownFields`**——后者是关键诚实性设计：默认承认
`runtimeWorkspace`、`allocatorPadding`、`backendCacheLayout` 三项未知，条件性追加
`dsparkBackendPackingAndPageHeadroom`、`compressedStateAndBackendWindowAllocation`、
`speculativeStateScratch`。UI 把这些显示为披露项，而不是藏着。

`memoryBreakdown`（`:481`）只是扁平投影再挂 `accounting`，**绝不引入第二套公式**。

并行与量化的参与方式：

- **TP**：`kvBytesPerCard` 按 MLA→1、attention-DP→1、否则 `min(tp, kvHeads)` 切片；
  `stateBytesPerCard` ÷ tp。
- **EP/DP**：`sharding.js` 组合语义——启用 EP 时专家域按 `epSize × moeTp`，未启用时按
  `moeTp × dp`；始终满足 `moe_ep × moe_tp = ep × tp` 闭合约束
  （协议唯一住址 [`details/parallel_protocol.md`](details/parallel_protocol.md)）。
- **PP**：`projectNodePlan` 按 layer span 把权重归属 stage（embedding→stage 0，lm_head /
  final_norm→stage `pp-1`）。
- **量化**：`quantizedMatrixBytes` 遍历图，只对**有 `weightMatrices` 声明**的组按
  fp8/mxfp8/gptq/compressed-tensors 精确算字节；未声明的叶子保守留在 bf16 基桶，不猜测。
  结果体现在 `weightSource: "derived-quantized"`。

### 4.3 Roofline 与"下界"的确切含义

`classifyRoofline`（`cost/roofline.js:59`）把"动作向量 × 芯片费率"算成五路理论时间：

| 路 | 数量 | 费率 |
|---|---|---|
| matrix | `actions.matrix` | `matrixPerSecond` |
| vector | `actions.vector` | `vectorPerSecond` |
| sfu | `actions.sfu` | `sfuPerSecond` |
| memory | `weights + actIn + actOut`（**故意排除 kvRead/indexRead** 防重复计） | `bytesPerSecond` |
| comm | Hockney `α·steps + n/β` | intra / inter link |

五路**取 max 而非求和**，这是"overlap 静态上限"的闭式不等式：真实耗时 ≥ 任一单路且 ≤ 各路
之和，取 max 即保守下界口径。它不建模 stream 调度、kernel tiling 和网络拥塞。

口径边界要写清楚：**当 `commLatencySeconds === 0`（默认）时才是纯下界**；一旦在面板打开 α，
comm 就变成"含固定开销的估计"，不再是纯下界。`CostSummary.jsx` 对此有明确披露文案。

`bound` 可分类的条件同样严格：算力侧 matrix/vector/sfu **三者全不为 null** 才可能分类，
任一缺失则 `bound = "unknown"` 并把缺失项进 `missing[]` 上报 UI。宁可说不知道，也不给错答案。

### 4.4 通信估算的覆盖范围

`cost/comm.js` 覆盖四类，并明确不建模 overlap / 调度 / 拥塞：

- **TP ring all-reduce**：由 `communication_role` 声明或路径命中 `o_proj|down_proj` 触发；
  attention-DP 模式下 attention 分支归零。
- **EP all-to-all**：role `ep_dispatch|ep_combine` 或路径命中。**无 EP 但 DP > 1 时仍触发**，
  因为 DP 会切专家。
- **PP P2P**：`(pp-1) × batch × tokens × hidden × B`，属 stage 边界成本，不进逐域归属。
- **PD KV 传输**：`perDecodeRankBytes × decodeRanks + state`，含 `transferSeconds` 与
  `layoutRepackRequired`。

shared expert fusion 只在 SGLang 且**显式**开启 `enforceSharedExpertsFusion` 时才计入，默认关
（有 H20 实测依据）。

---

## 5. 数据流三：可视化与交互

```mermaid
flowchart TB
  G["Graph IR v2"] --> P["buildLayoutProjection<br/>虚拟 lane / 虚拟根<br/>不修改 IR 节点"]
  P --> E["layoutGraphWithElkOnly<br/>单一 ELK compound graph<br/>ORTHOGONAL 路由 + Worker 异步"]
  E --> R["ReactFlowStructureDiagram<br/>nodeDataCacheRef 按 path 缓存"]
  G --> S["selectors<br/>树形 / 面包屑 / 搜索"]
  G --> L["buildNodeLens → 节点徽标"]
  R --> U["画布交互"]
  S --> U
  L --> U
```

### 5.1 layout projection 是视图投影层，不是数据结构

`diagram/layoutProjection.js` 文件头写得很直白：

> Graph IR remains the source of truth; virtual nodes must never be consumed by cost,
> checkpoint, export, or structure APIs.

`buildLayoutProjection` 只产出：

- `virtualNodes`：`__layout_root__` + 三条 lane `__layout_root__.input | main | auxiliary`
- `parentByPath` / `layoutChildrenByParent` / `laneByPath` / `nodeByPath`

`laneFor()` 按类型关键字路由——MTP / DSpark / draft → `auxiliary`；embedding / vision /
projector / merger / encoder / fusion → `input`；其余 → `main`。子节点保留 IR 层级，只由顶层
祖先继承 lane。`laneByPath` 明确标注为**诊断元数据**，不写回节点。唯一消费者是
`elkOnlyLayout.js`；导出层 `exporters.js` 从不引用它。

这条隔离很重要：一旦虚拟节点混入 IR，导出、成本和 checkpoint 对账会全线失真。

### 5.2 node path 是全局联动键

共享键就是 Graph IR 的 `node.id` 路径字符串（如 `root.layers.0.self_attn`），由 `walkStructure`
统一产出。四处汇流：

| 入口 | 位置 | → `onSelectNode(path)` |
|---|---|---|
| 结构搜索 | `StructureSearchBox.jsx:67` | 同时展开 Inspector |
| 公式按钮 | `ArchitectureTab.jsx:169, 380` | `data-node-path` + `onMouseEnter → setFormulaHoveredPath` |
| 图上节点 | `ReactFlowStructureDiagram.jsx:434` | 折叠节点自动 expand |
| Inspector 面包屑 | `NodeDetailPanel.jsx:128` | 逐段回跳；子模块 `.${index}` 下钻 |

hover 的三路合并是联动的关键：

```text
ArchitectureTab.jsx:212  sharedHoveredPath = formulaHoveredPath ?? diagramHoveredPath
ReactFlowStructureDiagram.jsx:265  activeRelationPath = externalHoveredPath ?? hoveredPath ?? selectedPath
                              ↓ :271  relatedDataflowEdgeIds(graph.edges, activeRelationPath)
```

因此**悬停公式按钮会点亮图上对应节点及其局部 dataflow 子图**，反之亦然——两边共用同一个 path
字符串和同一个 `hover.js` 关系判定（同路径 / 祖先 / 后代 + dataflow 边闭包传播）。

### 5.3 对比模式

`compare.js resolveComparisonScenario` 保证**单变量**：CHIP 模式锁定 plan 只换芯片，PLAN 模式
锁定芯片只换 TP/EP/Attention。这样 bound 翻转才能归因到单一变量。`boundFlips()` 算出翻转节点
集合传给两个画布差分着色，画布间通过 `scrollSync.group` 做视口同步。

---

## 6. 数据流四：后端工具链

```mermaid
flowchart TB
  CLI["msv CLI"] --> SVC["service.py<br/>编排 + LRU 缓存"]
  API["FastAPI"] --> SVC
  SVC --> SPAWN["subprocess spawn<br/>为什么：隔离 trust_remote_code"]
  SPAWN --> RES["resolve/<br/>auto 三级瀑布 / remote code 白名单"]
  RES --> INT["structure/introspect.py<br/>meta-device 构造"]
  INT -. 失败 .-> REP["repair/ 窄修复策略"]
  REP -. 重试一次 .-> INT
  INT --> BG["后端 Graph v2"]
  BG --> EXP["inspect / json|mermaid|dot"]

  VER["api/verify ← msv_graph"] --> TV["verification/transformers_verify"]
  TV --> EV["per-module evidence<br/>class / params / weight_shapes / dtype / source_ref"]
  EV --> DF["compare_structure.diff_module_evidence"]
  DF --> TRI["三分类 + triage 四分桶"]
  TRI --> OUT["only_transformers / only_msv / mismatches"]
```

### 6.1 为什么结构 API 要用子进程

`service.py:311` 用 `get_context("spawn").Process(...)`，强制 spawn 而非 fork。核心原因是后端要
执行**第三方 `trust_remote_code` 模型代码**，子进程提供三重隔离：

1. **超时硬杀**——第三方代码死循环或极慢不会拖垮服务，超时记为 `worker_timeout`；
2. **崩溃可识别**——段错误 / abort（`exitcode < 0`）记为 `worker_killed`，不会让 API 进程陪葬；
3. **副作用自然消失**——repair 的 RuntimePatch 会 monkey-patch `transformers.modeling_utils`
   等全局符号，进程退出即还原，不污染长驻服务。

逃生舱：`MSV_DISABLE_STRUCTURE_WORKER=1` 切回同进程直调；超时由
`MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS` 控制，默认 90s。

### 6.2 repair 为什么"窄"

三条硬约束直接写在代码里：

- 策略必须 `matches()` 收窄到**具体家族 + 具体错误串**，不做泛化兜底；
- `runner.try_repair` 若策略自身抛异常，**返回 None 保留原始错误**，不掩盖问题；
- 修复失败也必须以 `MetaRecoveryError` 抛出，**不降级产出"看似可用"的结构**。

当前只注册 2 条策略：`deepseek_import_compat`（给 `is_torch_fx_available` 注入 no-op shim）、
`minimax_config_adapter`（补 `rope_parameters` / `temporal_patch_size` 等）。另有并列的 runtime
compat 层处理 `attention_backend_sdpa`、`kimi_tie_weights_compat`、`kimi_remote_code_compat`。

### 6.3 前后端怎么对账

前端把自身 Graph 通过 `msv_graph` 上行给 `/api/verify`，后端产出 per-module evidence 后做三
分类对比。**这里有个刻意的设计**：前后端各持一套 canonical path resolver，**不共享代码**，
一致性靠 `tests/fixtures/canonical_path_contract.json` 的样例锁定。

evidence 的字段取舍也很讲究：

- **不带 I/O shape**——meta 构造不跑 forward，填了只能是 None 壳，等于伪造数值；
- **不带 tensor_names**——体积大头，对账不消费；
- **带 `repeat`**——例外，缺了会把 group 误读成单实例。

`structurally_consistent` 是**三态**：未上行 `msv_graph` 时是 `None`（未知）而非 `False`。
`status` 契约保持不变：构造通过 `passed` ≠ 结构一致。

---

## 7. 共享协议：Graph IR v2

```text
ModelStructure
├── summary    结构数字与诊断（strategy / diagnostics）
├── source     来源与 endpoint 元数据
├── graph   ★ 唯一产品结构载荷
│   ├── version = 2
│   ├── schema_version = 2
│   ├── root_id = "root"
│   ├── nodes[]
│   │   └── { id(=tree path), canonical_id, module_id, parent_id, order, name, type,
│   │         repeat, attributes, source_fields, confidence, params, weight_shapes,
│   │         dtype, input_shape, output_shape, value_source, tensor_names, source_ref }
│   └── edges[]
│       └── { id, source, target, source/target_canonical_id, kind, evidence,
│             relation, label }
└── extra_config
```

### 7.1 三个版本号不要混

| 版本 | 位置 | 作用域 | 升版需同步 |
|---|---|---|---|
| **Frontend Builder IR v3** | `ir/createStructureIr.js` | 只描述前端构建过程，**不是 API 或 Graph 版本** | 前端内部 |
| **Graph Protocol v2** | `version=2` / `schema_version=2` | 产品事实载荷 | 前端 `materializeStructureGraph.js` + 后端 `schemas.py` + `details/models/source_contract.json` **三处同步** |
| **Layout projection v1** | `diagram/layoutProjection.js` | 视图层虚拟 lane / frame / route | 视图内部，不进 IR |

三者语义独立，不做字段合并。常见的误读是把 IR v3 的 `version: 3` 当成产品协议比 v2 新。

### 7.2 树形视图是临时重建，不是事实载荷

树形 Layers、Inspector 和 breadcrumb 视图由 `graph/selectors.js` 按 `parent_id/order`
**临时重建**，它们不是独立事实载荷。`root` 字段不属于共享协议，旧消费者迁移到 graph 后应删除
（`scripts/check_principles.sh` 里有 P0 legacy root 活引用基线 0 的护栏）。

---

## 8. 关键设计决策

记录"为什么这么做"，避免后来者当成历史包袱删掉。

| 决策 | 理由 | 反例（不要改成） |
|---|---|---|
| 网页不依赖后端 | 可静态部署到 GitHub Pages；使用者零安装门槛 | 加"服务端校验"按钮 / 后端状态探测 |
| 前后端各留一套组网实现 | 前端要能在浏览器跑；后端是对照组，不是同一份代码的两个端口 | 试图统一到一套实现 |
| 前后端各留一套导出 | 前端服务静态部署与页面交互，后端做 golden 对照 | 以"重复代码"为由删掉一边 |
| 前后端不共享 canonical path resolver | 共享会让对账失去独立性（自己验证自己） | 抽出一个共享模块 |
| 成本只在前端 | 网页要有实时交互；后端无成本逻辑是刻意的 | 把成本搬到 API |
| 未知就报 `unknown` | 带权叶无 `weightMatrices` 声明 → 返回 `axis:"unknown"` 而非猜测；roofline 缺费率 → `bound:"unknown"` | 用启发式填默认值 |
| truth 缺口显式挂 `checkpoint_gaps` | 保证权重恒等式闭合，缺口可见 | 静默丢弃未匹配的真值节点 |
| 虚拟节点禁止消费 | 一旦混入 IR，导出/成本/对账全线失真 | 把 lane 信息写回节点 |
| 组网未命中就报错 | 宁可报错也不给看起来能用的结构 | config 兜底结构（已在 0.3.0 移除） |
| 五路时间取 max | 保守下界的闭式不等式，且 Overlaps 上限可被同时证明 | 求和假装精准 |

---

## 9. 已知边界与风险

以下是在本次分析中识别出的项，按影响面排序。它们不是 bugs，但改动相关模块前需要知道。

| # | 位置 | 问题 | 影响 |
|---|---|---|---|
| 1 | `components/CostSummary.jsx:227` | `plan` 未 memo | vLLM + MoE 场景下潜在重渲染循环 |
| 2 | `structure/operators/formulas/extractor.js:729` | 模块加载时反向写 `FORMULAS[id].fromNode` | 隐式初始化顺序依赖，重构时易踩 |
| 3 | `structure/materializers/modelStructure.js:11` → `cost/quantBytes.js:23` → `structure/truth/graphTruth.js` | 包级双向环 | 靠"只 import 纯函数"维持，加同步调用即崩 |
| 4 | `resolve/remote_code.py` + `structure/introspect.py:51` | `trust_remote_code=True` 默认开启，仅文件名白名单 | 边界见 README"项目边界"小节，勿公网暴露 |
| 5 | `build/` | setuptools 残留副本（40 个 .py），git 已忽略 | 可删；搜索时会污染结果 |
| 6 | `pyproject.toml` | 缺 package-data | wheel 不含 `verification/fixtures/`，对账规则静默失效 |

安全边界重申：后端是**本地开发 / 取证工具**，不是面向公网或多租户的生产服务。要暴露给不可信
用户，必须先做 `config_path` 根目录限制、remote code 显式信任开关或沙箱、移除进程级 settings
状态、补齐 CORS/鉴权/请求大小/超时/日志脱敏。

---

## 10. 相关文档

- 边界、协议与部署：[`architecture.md`](architecture.md)
- 强制约束：[`principles.md`](principles.md)（优先级最高）
- 模块、公式、IR 明细：[`details/modules.md`](details/modules.md)
- 成本口径：[`details/cost_counts.md`](details/cost_counts.md)、[`details/memory_estimation_theory.md`](details/memory_estimation_theory.md)
- 并行与分片协议：[`details/parallel_protocol.md`](details/parallel_protocol.md)
- UI 行为：[`ui_interaction.md`](ui_interaction.md)
- 来源解析：[`details/models/source_resolution.md`](details/models/source_resolution.md)
- 测试与发布：[`testing_release.md`](testing_release.md)
