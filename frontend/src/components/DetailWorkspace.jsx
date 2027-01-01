import { navigate, focusForSelection } from "../diagram/state/navigation.js";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import frontendPackage from "../../package.json";
import SummaryChips from "./SummaryChips";
import StructureSearchBox from "./StructureSearchBox";
import ArchitectureTab from "./ArchitectureTab";
import CostSummary from "./CostSummary";
import DiagnosticsPanel from "./DiagnosticsPanel";
import ExportTab from "./ExportTab";
import RawConfigTab from "./RawConfigTab";
import NodeDetailPanel from "./NodeDetailPanel";
import { isCheckpointOnly, structureStatus } from "../diagnostics";
import { graphWeightCapacity } from "../cost/memory.js";
import { COMPARISON_MODE } from "../diagram/compare.js";
import { classifyNodeLensForChip, prepareNodeLensRows } from "../diagram/lens.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_LOADS } from "../cost/defaults.js";
import { useWorkspaceCost } from "../hooks/useWorkspaceCost.js";
import { useDeploymentDefaults } from "../hooks/useDeploymentDefaults.js";
import { useWorkspaceViewState } from "../hooks/useWorkspaceViewState.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { graphNodeAt, graphShallowChildren, graphViewNode } from "../structure/graph/selectors.js";
import { formatBytes } from "../formatters.js";
import {
  buildDeploymentSummaryText,
  buildModelSummaryRows,
  buildNodeLensOptions,
  buildWorkspaceFitView,
} from "./workspaceViewModel.js";

function breadcrumbForPath(graph, path) {
  if (!graph?.nodes || !path) return [];
  const items = [];
  let current = graphNodeAt(graph, path);
  while (current) {
    items.unshift({ path: current.id, name: current.name });
    current = current.parent_id ? graphNodeAt(graph, current.parent_id) : null;
  }
  return items;
}

function parameterTotalForStructure(structure) {
  const reported = structure?.summary?.parameters_total;
  if (reported != null) return { value: reported, derived: false };
  if (!structure?.graph) return { value: null, derived: false };
  const derived = graphWeightCapacity(structure.graph).elements;
  return { value: derived > 0 ? derived : null, derived: derived > 0 };
}

function ModelSummaryPanel({ structure, sourceLabel, language, onSelectPath, parameterTotal }) {
  const summary = structure?.summary || {};
  const status = structureStatus(structure, language);
  const english = language === "en";
  const rows = buildModelSummaryRows({ summary, sourceLabel, status, parameterTotal, language });
  const topLevel = structure?.graph?.nodes
    ? graphShallowChildren(structure.graph, structure.graph.root_id || "root")
    : [];

  return (
    <div className="model-inspector-summary">
      <span className="inspector-kicker">{english ? "MODEL SUMMARY" : "模型摘要"}</span>
      <h2>{summary.model_family || summary.model_type || "Model"}</h2>
      <dl className="model-summary-grid">
        {rows.map(([label, value]) => (
          <span key={label}>
            <dt>{label}</dt>
            <dd>{value ?? "-"}</dd>
          </span>
        ))}
      </dl>
      <p className="model-summary-status" title={status.detail}>{status.detail}</p>
      <section className="summary-module-section">
        <h3>{english ? "Top-level modules" : "顶层模块"}</h3>
        <div className="summary-module-list">
          {topLevel.map((node, index) => (
            <button
              type="button"
              key={node.path || node.id}
              onClick={() => onSelectPath?.(structure?.graph?.nodes ? node.path : `root.${index}`)}
            >
              <span className="summary-module-kind">{node.type}</span>
              <strong>{node.name}</strong>
              {node.repeat > 1 && <b>×{node.repeat}</b>}
              <span className="summary-module-arrow">→</span>
            </button>
          ))}
        </div>
      </section>
      <p>
        {english
          ? "Select a module or structure node to inspect details."
          : "选择模块或结构节点查看详情。"}
      </p>
      <div className="inspector-rule" />
    </div>
  );
}

function DetailHeader({
  structure,
  language,
  onLanguageChange,
  onThemeChange,
  theme,
  onBack,
  onSettings,
}) {
  const id = structure?.source?.model_id
    || structure?.summary?.model_family
    || structure?.summary?.model_type
    || "model";
  const english = language === "en";
  const themeAction = theme === "dark"
    ? (english ? "Switch to light theme" : "切换到浅色主题")
    : (english ? "Switch to dark theme" : "切换到深色主题");

  return (
    <header className="detail-header">
      <button className="detail-brand" type="button" onClick={onBack}>
        Model Structure Viewer <span className="detail-version">v{frontendPackage.version}</span>
      </button>
      <div className="detail-model-id" title={id}>{id}</div>
      <div className="detail-header-actions">
        <button
          type="button"
          data-testid="language-toggle"
          onClick={() => onLanguageChange(english ? "zh" : "en")}
        >
          {english ? "EN / 中" : "中 / EN"}
        </button>
        <button
          type="button"
          title={themeAction}
          aria-label={themeAction}
          onClick={onThemeChange}
        >
          {theme === "dark" ? (english ? "Dark" : "深色") : (english ? "Light" : "浅色")}
        </button>
        <button type="button" onClick={onSettings}>
          {english ? "Model options" : "模型选项"}
        </button>
      </div>
    </header>
  );
}

const WORKSPACE_LABELS = {
  en: {
    export: "Export",
    raw: "Raw config",
    cost: "Cost & placement",
    unknown: "unknown",
    centralized: "Centralized",
    view: "View",
    vStructure: "Structure",
    vPlanning: "Capacity",
    vPerf: "Performance",
    vCustom: "Custom",
    panels: "Panels",
    pCost: "Cost",
    pInspector: "Details",
    pDiagnostics: "Diagnostics",
    abFit: "Fit",
    abMem: "Total VRAM",
    abBound: "Bound",
    abGpu: "GPUs",
  },
  zh: {
    export: "导出",
    raw: "原始配置",
    cost: "成本与部署",
    unknown: "未知",
    centralized: "集中式",
    view: "视图",
    vStructure: "结构浏览",
    vPlanning: "容量规划",
    vPerf: "性能分析",
    vCustom: "自定义",
    panels: "面板",
    pCost: "成本",
    pInspector: "详情",
    pDiagnostics: "诊断",
    abFit: "装得下",
    abMem: "总显存",
    abBound: "瓶颈",
    abGpu: "需要 GPU",
  },
};

export default function DetailWorkspace({
  structure,
  frameworkProfile = "neutral",
  sourceLabel,
  language,
  theme,
  onLanguageChange,
  onThemeChange,
  onBack,
  onSettings,
  selectedNodePath,
  onSelectNode: selectPath,
  onCloseNode,
  searchTerm,
  onSearchChange,
  matchResults,
  matchedPaths,
  expandedGroups,
  zoom,
  fitNonce,
  onFit,
  chips,
  onAddChip,
  onToggleLayerPath,
  onExpandAllLayers,
  onCollapseAllLayers,
  exporter,
  loading = false,
  loadingPhase = "reading",
}) {
  const {
    auxView,
    setAuxView,
    focusPath,
    setFocusPath,
    costOpen,
    setCostOpen,
    inspectorCollapsed,
    setInspectorCollapsed,
    activeLenses,
    setActiveLenses,
    showInspector,
    setShowInspector,
    showDiagnostics,
    setShowDiagnostics,
    viewPreset,
    applyViewPreset,
    markViewCustom,
  } = useWorkspaceViewState({ structure });

  const auxPanelRef = useRef(null);
  useEffect(() => {
    if (!auxView) return;
    const node = auxPanelRef.current;
    if (!node) return;
    const reduceMotion = typeof window !== "undefined"
      && window.matchMedia
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    node.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
  }, [auxView]);

  // 人因优化：打开「导出」面板 / 切换格式 / 结构变化时自动生成内容，
  // 不再要求先手动点一次按钮。
  useEffect(() => {
    if (auxView === "export" && structure) exporter.run(structure);
  }, [auxView, structure, exporter.format]);

  const checkpointOnly = isCheckpointOnly(structure);
  const costStructure = checkpointOnly ? null : structure;
  const [activePhase, setActivePhase] = useState("prefill");
  const [activeMode, setActiveMode] = useState("centralized");
  const [activeMachineId, setActiveMachineId] = useState(chips?.[0]?.id || "");
  const activeChip = chips.find((chip) => chip.id === activeMachineId) || chips[0];
  const {
    plans: activePlans,
    setPlans: setActivePlans,
    nodes: activeNodes,
    setNodes: setActiveNodes,
    gpusPerNode: activeGpusPerNode,
    setGpusPerNode: setActiveGpusPerNode,
    recommendation: deploymentRecommendation,
    manual: deploymentManual,
    reset: resetDeployment,
  } = useDeploymentDefaults({ structure: costStructure, chip: activeChip, frameworkProfile });

  const [activeLoads, setActiveLoads] = useState(DEFAULT_LOADS);
  const [comparisonMode, setComparisonMode] = useState(COMPARISON_MODE.OFF);
  const [compareChipId, setCompareChipId] = useState(chips?.[1]?.id || chips?.[0]?.id || "");
  const [comparePlan, setComparePlan] = useState(DEFAULT_COMPARE_PLAN);
  const [efficiency, setEfficiency] = useState(DEFAULT_EFFICIENCY);
  const lensPhase = activeMode === "pd" ? activePhase : "prefill";

  const analysis = useWorkspaceCost({
    structure: costStructure,
    machine: activeChip,
    phase: lensPhase,
    mode: activeMode,
    plans: activePlans,
    loads: activeLoads,
    nodes: activeNodes,
    gpusPerNode: activeGpusPerNode,
    frameworkProfile,
    efficiency,
    visible: costOpen,
  });

  const {
    cost,
    config,
    nodeCosts,
    plan,
    load,
    deploymentFit,
    roofline,
    requiredGpus,
    totalGpus,
    assumptions,
  } = analysis;

  const { costFitStatus, fitLabel, fitClass } = buildWorkspaceFitView({
    cost,
    activeChip,
    deploymentFit,
    roofline,
    requiredGpus,
    totalGpus,
    activeMode,
    language,
  });

  const { nodeLensOptions, nodeLensResult } = usePrimaryLens({
    structure, checkpointOnly, load, plan, efficiency, frameworkProfile, assumptions,
    config, nodeCosts, lensPhase, activeChip,
  });
  const nodeLens = nodeLensResult?.nodes;

  const t = language === "en" ? WORKSPACE_LABELS.en : WORKSPACE_LABELS.zh;
  const rawJson = auxView === "raw" && structure?.extra_config
    ? JSON.stringify(structure.extra_config, null, 2)
    : "";
  const graph = structure?.graph;
  const selectedPath = selectedNodePath || null;
  const [history, setHistory] = useState({ paths: [], index: -1 });
  useEffect(() => setHistory({ paths: [], index: -1 }), [graph]);
  const onSelectNode = useCallback((path) => {
    setFocusPath(previous => focusForSelection(graph, previous, path));
    setHistory(previous => navigate(previous, { path }));
    selectPath(path);
  }, [graph, selectPath, setFocusPath]);
  const toggleGroup = useCallback((path) => {
    setHistory(previous => navigate(previous, { path }));
    onToggleLayerPath(path);
  }, [onToggleLayerPath]);
  function moveHistory(step) {
    const next = navigate(history, { step });
    if (next === history) return;
    setHistory(next);
    onSelectNode(next.paths[next.index]);
  }
  const selectedData = useMemo(
    () => (selectedPath ? graphViewNode(graph, selectedPath) : null),
    [graph, selectedPath],
  );
  const parameterTotal = useMemo(() => parameterTotalForStructure(structure), [structure]);
  const breadcrumbs = useMemo(() => breadcrumbForPath(graph, selectedPath), [graph, selectedPath]);
  const activeMachineName = chips?.find((chip) => chip.id === activeMachineId)?.name || "GPU";
  const deploymentSummary = buildDeploymentSummaryText({
    activeMode,
    activeMachineName,
    activeNodes,
    activePhase,
    activeGpusPerNode,
    requiredGpus,
    lensPhase,
    language,
  });

  const selectSearchResult = (path) => {
    setInspectorCollapsed(false);
    onSelectNode(path);
  };

  const presetItems = [
    ["structure", t.vStructure],
    ["planning", t.vPlanning],
    ["perf", t.vPerf],
    ["custom", t.vCustom],
  ];
  const panelToggles = [
    ["cost", t.pCost, costOpen, () => { setCostOpen((value) => !value); markViewCustom(); }],
    ["inspector", t.pInspector, showInspector, () => { setShowInspector((value) => !value); markViewCustom(); }],
    ["diagnostics", t.pDiagnostics, showDiagnostics, () => { setShowDiagnostics((value) => !value); markViewCustom(); }],
  ];

  const loadingLabels = {
    reading: language === "en" ? "Reading model files" : "读取模型配置",
    building: language === "en" ? "Building model structure" : "构建模型结构",
    metadata: language === "en" ? "Checking weight metadata" : "检查权重元数据",
  };
  const loadingText = loadingLabels[loadingPhase]
    || (language === "en" ? "Opening model..." : "正在打开模型...");

  return (
    <main className={`detail-page theme-${theme}${auxView ? " has-aux" : ""}`}>
      <DetailHeader
        structure={structure}
        sourceLabel={sourceLabel}
        language={language}
        onLanguageChange={onLanguageChange}
        onThemeChange={onThemeChange}
        theme={theme}
        onBack={onBack}
        onSettings={onSettings}
      />

      <section className="detail-summary">
        <SummaryChips structure={structure} sourceLabel={sourceLabel} language={language} />
      </section>

      {(showDiagnostics || checkpointOnly) && (
        <DiagnosticsPanel structure={structure} language={language} />
      )}

      <section className={`detail-layout${showInspector ? "" : " inspector-hidden"}`}>
        <div className={`detail-main${!checkpointOnly && costOpen ? " cost-open" : ""}`}>
          <div className="detail-search-row">
            <StructureSearchBox
              value={searchTerm}
              onChange={onSearchChange}
              hitCount={matchedPaths.size}
              results={matchResults}
              onSelect={selectSearchResult}
              language={language}
            />
            <div className="detail-aux-actions">
              <button
                type="button"
                className={auxView === "export" ? "active" : ""}
                onClick={() => setAuxView(auxView === "export" ? null : "export")}
              >
                {t.export}
              </button>
              <button
                type="button"
                className={auxView === "raw" ? "active" : ""}
                onClick={() => setAuxView(auxView === "raw" ? null : "raw")}
              >
                {t.raw}
              </button>
            </div>
          </div>

          {!checkpointOnly && (
            <div className="detail-view-presets" role="group" aria-label={t.view}>
              <span className="detail-view-label">{t.view}</span>
              {presetItems.map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={viewPreset === id ? "active" : ""}
                  aria-pressed={viewPreset === id}
                  onClick={() => applyViewPreset(id)}
                >
                  {label}
                </button>
              ))}
              {viewPreset === "custom" ? (
                <span className="detail-view-panels" role="group" aria-label={t.panels}>
                  <span className="detail-view-panels-label">{t.panels}</span>
                  {panelToggles.map(([id, label, on, toggle]) => (
                    <button
                      key={id}
                      type="button"
                      className={on ? "active" : ""}
                      aria-pressed={on}
                      onClick={toggle}
                    >
                      {label}
                    </button>
                  ))}
                </span>
              ) : null}
            </div>
          )}

          {costFitStatus && (
            <div className="detail-answer-bar" aria-label={t.answer || "summary"}>
              <span className="ab-item">
                <i>{t.abFit}</i>
                <b className={`detail-fit-status ${fitClass}`}>{fitLabel || t.unknown}</b>
              </span>
              <span className="ab-item">
                <i>{t.abMem}</i>
                <b>
                  {formatBytes(costFitStatus.totalVram)}
                  {costFitStatus.capacity ? ` / ${formatBytes(costFitStatus.capacity)}` : ""}
                </b>
              </span>
              <span className="ab-item">
                <i>{t.abBound}</i>
                <b>
                  {costFitStatus.boundCategoryLabel || costFitStatus.boundLabel || t.unknown}
                </b>
              </span>
              {costFitStatus.requiredGpus != null && (
                <span className="ab-item">
                  <i>{t.abGpu}</i>
                  <b>
                    {costFitStatus.requiredGpus}
                    {costFitStatus.totalGpus != null ? ` / ${costFitStatus.totalGpus}` : ""}
                  </b>
                </span>
              )}
            </div>
          )}

          {!checkpointOnly && (
            <div className="detail-cost-toggle">
              <button
                type="button"
                onClick={() => {
                  setCostOpen((value) => !value);
                  markViewCustom();
                }}
                aria-expanded={costOpen}
                aria-controls="detail-cost-panel"
              >
                <span>{t.cost}</span>
                <span className="detail-cost-summary">
                  {activeMode === "pd"
                    ? deploymentSummary
                    : `${t.centralized} · ${deploymentSummary}`}
                </span>
                {fitLabel && <span className={`detail-fit-status ${fitClass}`}>{fitLabel}</span>}
                <span>{costOpen ? "−" : "+"}</span>
              </button>
            </div>
          )}

          {!checkpointOnly && (
            <div
              id="detail-cost-panel"
              className={`detail-cost-panel${costOpen ? "" : " is-collapsed"}`}
              aria-hidden={!costOpen}
            >
              <CostSummary
                structure={structure}
                frameworkProfile={frameworkProfile}
                deploymentRecommendation={deploymentRecommendation}
                deploymentManual={deploymentManual}
                onResetDeployment={resetDeployment}
                chips={chips}
                onAddChip={onAddChip}
                language={language}
                analysis={analysis}
                visible={costOpen}
                lenses={activeLenses}
                onLensesChange={(next) => {
                  setActiveLenses(next);
                  markViewCustom();
                }}
                phase={lensPhase}
                onPhaseChange={setActivePhase}
                mode={activeMode}
                onModeChange={setActiveMode}
                plans={activePlans}
                onPlansChange={setActivePlans}
                nodes={activeNodes}
                onNodesChange={setActiveNodes}
                gpusPerNode={activeGpusPerNode}
                onGpusPerNodeChange={setActiveGpusPerNode}
                machineId={activeMachineId}
                onMachineIdChange={setActiveMachineId}
                loads={activeLoads}
                onLoadsChange={setActiveLoads}
                comparisonMode={comparisonMode}
                onComparisonModeChange={setComparisonMode}
                compareChipId={compareChipId}
                onCompareChipIdChange={setCompareChipId}
                comparePlan={comparePlan}
                onComparePlanChange={setComparePlan}
                efficiency={efficiency}
                onEfficiencyChange={setEfficiency}
              />
            </div>
          )}

          <ArchitectureTab
            structure={structure}
            frameworkProfile={frameworkProfile}
            language={language}
            chips={chips}
            onAddChip={onAddChip}
            compactControls
            costAvailable={!checkpointOnly}
            diagram={{
              zoom,
              fitNonce,
              onFit,
              selectedPath,
              matchedPaths,
              expandedGroups,
              searchActive: Boolean(searchTerm.trim()),
              onSelectNode,
              back: history.index > 0 ? () => moveHistory(-1) : null,
              forward: history.index + 1 < history.paths.length ? () => moveHistory(1) : null,
              onToggleGroup: toggleGroup,
              onExpandAllGroups: onExpandAllLayers,
              onCollapseAllGroups: () => {
                setFocusPath(null);
                onCollapseAllLayers();
              },
              focusPath,
              onFocusPathChange: setFocusPath,
            }}
            cost={{
              activeLenses: checkpointOnly ? new Set() : activeLenses,
              activePhase: lensPhase,
              onPhaseChange: setActivePhase,
              activeMode,
              activePlans,
              onPlanChange: setActivePlans,
              activeNodes,
              gpusPerNode: activeGpusPerNode,
              activeMachineId,
              onMachineChange: setActiveMachineId,
              activeLoads,
              assumptions,
              nodeLensOptions,
              nodeLensResult,
              config,
              nodeCosts,
              comparisonMode: checkpointOnly ? COMPARISON_MODE.OFF : comparisonMode,
              onComparisonModeChange: setComparisonMode,
              compareChipId,
              onCompareChipIdChange: setCompareChipId,
              comparePlan,
              onComparePlanChange: setComparePlan,
              efficiency,
              onEfficiencyChange: setEfficiency,
            }}
          />

          {auxView === "export" && (
            <div className="detail-aux-panel" ref={auxPanelRef}>
              <ExportTab
                format={exporter.format}
                onFormatChange={exporter.setFormat}
                text={exporter.text}
                language={language}
              />
            </div>
          )}

          {auxView === "raw" && (
            <div className="detail-aux-panel" ref={auxPanelRef}>
              <RawConfigTab rawJson={rawJson} language={language} />
            </div>
          )}
        </div>

        {showInspector && (
          <div className="detail-inspector-slot">
            {selectedData ? (
              <NodeDetailPanel
                node={selectedData}
                path={selectedPath}
                breadcrumbs={breadcrumbs}
                totalParameters={parameterTotal.value}
                costLens={nodeLens?.[selectedPath]}
                activeLenses={activeLenses}
                language={language}
                collapsed={inspectorCollapsed}
                onToggleCollapsed={() => setInspectorCollapsed((value) => !value)}
                onSelectPath={(path) => {
                  setInspectorCollapsed(false);
                  onSelectNode(path);
                }}
                onClose={() => {
                  setInspectorCollapsed(false);
                  onCloseNode();
                }}
              />
            ) : (
              <ModelSummaryPanel
                structure={structure}
                sourceLabel={sourceLabel}
                language={language}
                parameterTotal={parameterTotal}
                onSelectPath={(path) => {
                  setInspectorCollapsed(false);
                  onSelectNode(path);
                }}
              />
            )}
          </div>
        )}
      </section>

      {loading && (
        <div className="detail-loading-overlay" role="status" aria-live="polite">
          <span className="detail-loading-dot" />
          <span>{loadingText}</span>
          <i aria-hidden="true">...</i>
        </div>
      )}
    </main>
  );
}

function usePrimaryLens({ structure, checkpointOnly, load, plan, efficiency, frameworkProfile, assumptions, config, nodeCosts, lensPhase, activeChip }) {
  const nodeLensOptions = useMemo(
    () => buildNodeLensOptions({
      load,
      plan,
      efficiency,
      frameworkProfile,
      assumptions,
      config,
      nodeCosts,
      phase: lensPhase,
    }),
    [
      load.batch,
      load.sequence,
      load.chunked,
      load.chunkSize,
      plan,
      efficiency,
      frameworkProfile,
      assumptions?.interNode,
      assumptions?.interNodeBandwidth,
      assumptions?.commLatencyUs,
      config,
      nodeCosts,
      lensPhase,
    ],
  );

  // 主图拆成「芯片无关的单卡投影」与「芯片/链路分类」两级缓存：
  // 切换芯片、效率、跨节点带宽或通信延迟（且并行计划未变）时复用投影，不重跑 prepareNodeLensRows。
  const primaryPreparedRows = useMemo(
    () => (checkpointOnly ? null : prepareNodeLensRows(structure, {
      phase: lensPhase,
      batch: load.batch,
      sequence: load.sequence,
      chunked: Boolean(load.chunked),
      chunkSize: load.chunkSize,
      plan,
      frameworkProfile,
      config,
      nodeCosts,
    })),
    [
      checkpointOnly,
      structure,
      lensPhase,
      load.batch,
      load.sequence,
      load.chunked,
      load.chunkSize,
      plan,
      frameworkProfile,
      config,
      nodeCosts,
    ],
  );

  const nodeLensResult = useMemo(
    () => (checkpointOnly ? null : classifyNodeLensForChip(primaryPreparedRows, activeChip, {
      efficiency,
      interNode: nodeLensOptions.interNode,
      interNodeBandwidth: nodeLensOptions.interNodeBandwidth,
      commLatencySeconds: nodeLensOptions.commLatencySeconds,
    })),
    [
      checkpointOnly,
      primaryPreparedRows,
      activeChip,
      efficiency,
      nodeLensOptions.interNode,
      nodeLensOptions.interNodeBandwidth,
      nodeLensOptions.commLatencySeconds,
    ],
  );
  return { nodeLensOptions, nodeLensResult };
}
