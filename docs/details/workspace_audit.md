# 模型工作区与计量回归

## 浏览与定位

在架构工具栏打开「模型树」，展开分支并选中节点。树顶部列出已选节点的直接数据流输入和输出，可以逐跳查看。使用左右箭头回到之前的选择。历史按图隔离，最多保留 100 次选择。模块聚焦状态下，跨模块选择会先退出当前范围。返回目录会取消之前的模型请求，并复用已加载的目录。

默认画布统一使用 React Flow 和 ELK。对比模式使用共享布局。桌面端成本配置收起时，单画布最小高度为 70vh 且至少 420px。工具栏、诊断和成本行仍占空间，短视口可滚动或进入「专注画布」。

Model Explorer 已从正式产品与发布包中剥离（`frontend/package.json` 与 `dist/` 零依赖、零注入脚本、零 iframe），仅保留在仓库根目录 `tools/me-compare/` 下作为独立开发对照环境，用于发现并驱动 React Flow + ELK 的图身份、分组、边证据与路由修正。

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
node ../scripts/check-release-isolation.mjs
node audit/ui.mjs
npm run test:e2e -- --retries=0
npm run build
node ../tools/me-compare/compare-parity.mjs
```

JS 门禁按定义位置、名称和 V8 调用次数检查具名导出函数声明。JSX 审计单独记录 Chromium 中导出组件和辅助函数的执行，main.jsx 为应用入口。正常工作区没有直接入口的回退状态由 audit/fallbacks.jsx 隔离挂载。Python 的 pytest 插件仅在带覆盖率的全量命令中启用，要求应用路由有 2xx 记录、CLI 命令函数体有执行记录。执行覆盖不等于所有参数、异常和分支都验证过。
