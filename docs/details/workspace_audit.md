# 模型工作区与计量回归

## 浏览与定位

在架构工具栏打开「模型树」，展开分支并选中节点。树顶部列出已选节点的直接数据流输入和输出，可以逐跳查看。使用左右箭头回到之前的选择。历史按图隔离，最多保留 100 次选择。模块聚焦状态下，跨模块选择会先退出当前范围。返回目录会取消之前的模型请求，并复用已加载的目录。

默认画布使用 React Flow 和 ELK。对比模式使用共享布局。桌面端成本配置收起时，单画布最小高度为 70vh 且至少 420px。工具栏、诊断和成本行仍占空间，短视口可滚动或进入「专注画布」。

单画布可切换到 **Model Explorer β**。图适配器通过 Graph v2 原始 ID 关联 Inspector，层次由 parent_id 产生，输入连线仅采用 dataflow。VRAM、MAC 和通信时间可作为节点附加数据。Google 组件的分组、展开层次和缩放独立管理，回到 React Flow 后重新布局。双图对比、模块聚焦及 MSV 的 SVG 导出使用 React Flow。选择 β 不会将模型发往外部服务。

切换到 β 时会创建独立的同源 iframe。切回默认画布会移除整个文档，释放组件注册的全局监听器与 Worker，重新打开需要再次初始化。生产包复测会检查切回后没有残留子框架。

浏览器按需加载 `ai-edge-model-explorer-visualizer` 0.2.0。Vite 对此版本关闭后端扩展发现，保留原始源码包。升级时检查 `offlineExplorer` 的替换目标，运行浏览器网络约束和生产包切换测试。静态服务器应允许本地脚本和 blob Worker，设备需支持 WebGL。

## 成本解释

- EP 和专家 TP 使用同一流水阶段内的可用 rank。校验硬件部署时，专家切分度应整除该阶段 TP × DP。纯分片函数仍可分析假设性方案。
- 容量按驻留权重计，Roofline 按动作实际读取的矩阵计。节点以图声明比例分配 checkpoint 总量，保持总量一致。缺逐矩阵元数据时，分卡与节点明细为估算。转换精度时使用未量化图的相对分布。
- 不均匀专家分片以最重卡作容量裁决。未归属权重形成保守的不确定区间，边界内不给出确定 Fit。缺少目标精度所需逻辑量时，相应的节点权重、显存、最大上下文与访存时间保持未知。
- safetensors 校验覆盖已知类型的字节长度、非空区间重叠、可取得的数据区边界和可比的索引总量。不下载 tensor 主体。远端不提供完整长度时，不能验证文件尾部。
- `verify:models` 的权重对账和 MAC 一致性采用单卡 Decode、Batch 1、序列 2048。其他工作负载由专门的回归用例检查。

## 审计与性能复测

在仓库根目录使用装有项目测试依赖和 coverage 的 Python 环境运行后端门禁。

```sh
python -m coverage run --branch --source=src/model_structure_viewer -m pytest -p scripts.audit_interfaces -q
python scripts/check_python_coverage.py
```

在 frontend 目录运行下列命令。

```sh
npm ci
npx playwright install chromium
npm run test:coverage
npm run verify:models
node audit/ui.mjs
npm run test:e2e -- --retries=0
npm run build
node audit/renderers.mjs
```

JS 门禁按定义位置、名称和 V8 调用次数检查具名导出函数声明。JSX 审计单独记录 Chromium 中导出组件和辅助函数的执行，main.jsx 为应用入口。正常工作区没有直接入口的回退状态由 audit/fallbacks.jsx 隔离挂载。Python 的 pytest 插件仅在带覆盖率的全量命令中启用，要求应用路由有 2xx 记录、CLI 命令函数体有执行记录。执行覆盖不等于所有参数、异常和分支都验证过。

生产包复测通过本地预览服务依次打开 Hy、GLM、Kimi 和 Ling。每个模型各切换三轮，保存截图、到渲染器就绪后两个动画帧的时间、主动 GC 后主线程 JS 堆和 DOM 计数。首轮包含加载和预热，后两轮用于观察重复打开。两种渲染器的层次粒度不同，数据不代表 GPU 推理速度，也不能直接推导 GPU 显存或内存泄漏。
