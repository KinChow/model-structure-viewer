import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import {
  createNavigationState,
  modelIdentityForStructure,
  navigationReducer,
} from "../diagram/state/navigation.js";
import SummaryChips from "./SummaryChips";
import StructureSearchBox from "./StructureSearchBox";
import ArchitectureTab from "./ArchitectureTab";
import CostSummary from "./CostSummary";
import DiagnosticsPanel from "./DiagnosticsPanel";
import ExportTab from "./ExportTab";
import RawConfigTab from "./RawConfigTab";
import NodeDetailPanel from "./NodeDetailPanel";
import { DetailHeader, ModelSummaryPanel, WorkspaceAnswerBar } from "./WorkspaceChrome.jsx";
import { canAnalyzeForward } from "../diagnostics";
import { graphWeightCapacity } from "../cost/memory.js";
import { COMPARISON_MODE } from "../diagram/compare.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_LOADS } from "../cost/defaults.js";
import { useWorkspaceCost } from "../hooks/useWorkspaceCost.js";
import { usePrimaryLens } from "../hooks/usePrimaryLens.js";
import { useDeploymentDefaults } from "../hooks/useDeploymentDefaults.js";
import { useWorkspaceViewState } from "../hooks/useWorkspaceViewState.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { graphAncestors, graphNodeAt, graphShallowNodeWithChildren } from "../structure/graph/selectors.js";
import {
  buildDeploymentSummaryText,
  buildWorkspaceFitView,
} from "./workspaceViewModel.js";

function breadcrumbForPath(graph, path) {
  return graphAncestors(graph, path).map((node) => ({ path: node.id, name: node.name }));
}

function parameterTotalForStructure(structure) {
  const reported = structure?.summary?.parameters_total;
  if (reported != null) return { value: reported, derived: false };
  if (!structure?.graph) return { value: null, derived: false };
  const derived = graphWeightCapacity(structure.graph).elements;
  return { value: derived > 0 ? derived : null, derived: derived > 0 };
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
    abCardMem: "Peak VRAM / GPU",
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
    abCardMem: "单卡峰值显存",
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

  const graph = structure?.graph;
  const modelIdentity = modelIdentityForStructure(structure);
  const [navState, dispatchNav] = useReducer(
    navigationReducer,
    modelIdentity,
    createNavigationState,
  );
  useEffect(() => {
    dispatchNav({ type: "REPLACE_GRAPH", graph, modelIdentity });
    if (selectedNodePath && graph?.nodes && !graphNodeAt(graph, selectedNodePath)) {
      selectPath(null);
    }
  }, [graph, modelIdentity]);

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

  useEffect(() => {
    if (auxView === "export" && structure) exporter.run(structure);
  }, [auxView, structure, exporter.format]);

  const forwardSupported = canAnalyzeForward(structure);
  const costStructure = forwardSupported ? structure : null;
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
    projected,
    peakCardVram,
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
    projected,
    peakCardVram,
    requiredGpus,
    totalGpus,
    activeMode,
    language,
  });

  const { nodeLensOptions, nodeLensResult } = usePrimaryLens({
    structure, checkpointOnly: !forwardSupported, load, plan, efficiency, frameworkProfile, assumptions,
    config, nodeCosts, lensPhase, activeChip, availableGpus: totalGpus,
  });
  const nodeLens = nodeLensResult?.nodes;

  const t = language === "en" ? WORKSPACE_LABELS.en : WORKSPACE_LABELS.zh;
  const rawJson = auxView === "raw" && structure?.extra_config
    ? JSON.stringify(structure.extra_config, null, 2)
    : "";
  const selectedPath = selectedNodePath || null;
  const { focusPath, history } = navState;
  const setFocusPath = useCallback((path) => {
    dispatchNav({ type: "FOCUS_MODULE", path });
  }, []);
  const onSelectNode = useCallback((path) => {
    dispatchNav({ type: "SELECT_NODE", graph, path });
    selectPath(path);
  }, [graph, selectPath]);
  const toggleGroup = useCallback((path) => {
    dispatchNav({ type: "TOGGLE_GROUP", path });
    onToggleLayerPath(path);
  }, [onToggleLayerPath]);
  const moveHistory = useCallback((step) => {
    const nextIndex = history.index + step;
    if (nextIndex < 0 || nextIndex >= history.paths.length) return;
    const targetPath = history.paths[nextIndex];
    dispatchNav({ type: "RESTORE_HISTORY", graph, step });
    selectPath(targetPath);
  }, [graph, history, selectPath]);

  const selectedData = useMemo(
    () => (selectedPath ? graphShallowNodeWithChildren(graph, selectedPath) : null),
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

  const hasErrorDiagnostics = Boolean(
    structure?.source?.diagnostics?.unsupported?.length > 0
    || structure?.source?.diagnostics?.warnings?.length > 0
    || structure?.source?.checkpoint_truth === "unavailable"
    || structure?.source?.checkpoint_truth === "partial"
    || structure?.source?.checkpoint_truth === "empty",
  );
  const showTopDiagnostics = !forwardSupported || (showDiagnostics && hasErrorDiagnostics);
  const showBottomDiagnostics = forwardSupported && showDiagnostics && !hasErrorDiagnostics;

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

      {showTopDiagnostics && (
        <DiagnosticsPanel structure={structure} language={language} />
      )}

      <section className={`detail-layout${showInspector ? "" : " inspector-hidden"}`}>
        <div className={`detail-main${forwardSupported && costOpen ? " cost-open" : ""}`}>
          <div className="detail-controls-bar">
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

            {forwardSupported && (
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
          </div>

          {(costFitStatus || forwardSupported) && (
            <div className="detail-status-strip">
              <WorkspaceAnswerBar
                costFitStatus={costFitStatus}
                fitLabel={fitLabel}
                fitClass={fitClass}
                labels={t}
              />

              {forwardSupported && (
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
            </div>
          )}

          {forwardSupported && (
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
            costAvailable={forwardSupported}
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
                dispatchNav({ type: "SELECT_NODE", path: null });
                onCollapseAllLayers();
              },
              focusPath,
              onFocusPathChange: setFocusPath,
            }}
            cost={{
              activeLenses: forwardSupported ? activeLenses : new Set(),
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
              comparisonMode: forwardSupported ? comparisonMode : COMPARISON_MODE.OFF,
              onComparisonModeChange: setComparisonMode,
              compareChipId,
              onCompareChipIdChange: setCompareChipId,
              comparePlan,
              onComparePlanChange: setComparePlan,
              efficiency,
              onEfficiencyChange: setEfficiency,
            }}
          />

          {showBottomDiagnostics && (
            <DiagnosticsPanel structure={structure} language={language} />
          )}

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
                  dispatchNav({ type: "SELECT_NODE", path: null });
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
