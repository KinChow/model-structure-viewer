import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import {
  createNavigationState,
  modelIdentityForStructure,
  navigationReducer,
} from "../diagram/state/navigation.js";
import SummaryChips from "./SummaryChips";
import ArchitectureTab from "./ArchitectureTab";
import CostSummary from "./CostSummary";
import DiagnosticsPanel from "./DiagnosticsPanel";
import ExportTab from "./ExportTab";
import RawConfigTab from "./RawConfigTab";
import NodeDetailPanel from "./NodeDetailPanel";
import { DetailHeader, ModelSummaryPanel, WorkspaceAnswerBar, WorkspaceControlsBar } from "./WorkspaceChrome.jsx";
import { canAnalyzeForward } from "../diagnostics";
import { graphWeightCapacity } from "../cost/memory.js";
import { computeMatches } from "../diagram/match";
import { COMPARISON_MODE } from "../diagram/compare.js";
import { useWorkspaceViewState } from "../hooks/useWorkspaceViewState.js";
import { useWorkspaceDeployment } from "../hooks/useWorkspaceDeployment.js";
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
    export: "Export", raw: "Raw config", cost: "Cost & placement", unknown: "unknown",
    centralized: "Centralized", view: "View", vStructure: "Structure", vPlanning: "Capacity",
    vPerf: "Performance", vCustom: "Custom", panels: "Panels", pCost: "Cost",
    pInspector: "Details", pDiagnostics: "Diagnostics", abFit: "Fit",
    abCardMem: "Peak VRAM / GPU", abMem: "Total VRAM", abBound: "Bound", abGpu: "GPUs",
  },
  zh: {
    export: "导出", raw: "原始配置", cost: "成本与部署", unknown: "未知",
    centralized: "集中式", view: "视图", vStructure: "结构浏览", vPlanning: "容量规划",
    vPerf: "性能分析", vCustom: "自定义", panels: "面板", pCost: "成本",
    pInspector: "详情", pDiagnostics: "诊断", abFit: "装得下",
    abCardMem: "单卡峰值显存", abMem: "总显存", abBound: "瓶颈", abGpu: "需要 GPU",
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
  drawerOpen = false,
  onCloseDrawer,
  zoom,
  fitNonce,
  onFit,
  chips,
  onAddChip,
  exporter,
  loading = false,
  loadingPhase = "reading",
}) {
  const view = useWorkspaceViewState();
  const graph = structure?.graph;
  const modelIdentity = modelIdentityForStructure(structure);
  const [navState, dispatchNav] = useReducer(
    navigationReducer,
    { modelIdentity, rootId: graph?.root_id || "root" },
    ({ modelIdentity: id, rootId }) => createNavigationState(id, rootId),
  );
  const [searchTerm, setSearchTerm] = useState("");
  const prevModelIdentityRef = useRef(modelIdentity);

  useEffect(() => {
    dispatchNav({ type: "REPLACE_GRAPH", graph, modelIdentity });
    if (prevModelIdentityRef.current !== modelIdentity) {
      prevModelIdentityRef.current = modelIdentity;
      setSearchTerm("");
    }
  }, [graph, modelIdentity]);

  useEffect(() => {
    if (drawerOpen) dispatchNav({ type: "SELECT_NODE", path: null });
  }, [drawerOpen]);

  const auxPanelRef = useRef(null);
  useEffect(() => {
    if (!view.auxView) return;
    const node = auxPanelRef.current;
    if (!node) return;
    const reduceMotion = typeof window !== "undefined"
      && window.matchMedia
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    node.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
  }, [view.auxView]);

  useEffect(() => {
    if (view.auxView === "export" && structure) exporter.run(structure);
  }, [view.auxView, structure, exporter.format]);

  const matchedPaths = useMemo(() => computeMatches(graph, searchTerm), [graph, searchTerm]);
  const matchResults = useMemo(
    () => [...matchedPaths].map((path) => {
      const node = graphNodeAt(graph, path);
      return { path, name: node?.name || path, type: node?.type || "node" };
    }),
    [matchedPaths, graph],
  );

  const forwardSupported = canAnalyzeForward(structure);
  const deploy = useWorkspaceDeployment({
    structure,
    forwardSupported,
    chips,
    frameworkProfile,
    costOpen: view.costOpen,
  });
  const { analysis, nodeLensOptions, nodeLensResult, primaryPreparedRows, nodeLens } = deploy;

  const { costFitStatus, fitLabel, fitClass } = buildWorkspaceFitView({
    cost: analysis.cost,
    activeChip: deploy.activeChip,
    deploymentFit: analysis.deploymentFit,
    roofline: analysis.roofline,
    projected: analysis.projected,
    peakCardVram: analysis.peakCardVram,
    requiredGpus: analysis.requiredGpus,
    totalGpus: analysis.totalGpus,
    activeMode: deploy.activeMode,
    language,
  });

  const t = language === "en" ? WORKSPACE_LABELS.en : WORKSPACE_LABELS.zh;
  const rawJson = view.auxView === "raw" && structure?.extra_config
    ? JSON.stringify(structure.extra_config, null, 2)
    : "";
  const { selectedPath, focusPath, history, expandedGroups } = navState;
  const setFocusPath = useCallback((path) => dispatchNav({ type: "FOCUS_MODULE", path }), []);
  const onSelectNode = useCallback((path) => {
    dispatchNav({ type: "SELECT_NODE", graph, path });
    onCloseDrawer?.();
  }, [graph, onCloseDrawer]);
  const toggleGroup = useCallback((path) => dispatchNav({ type: "TOGGLE_GROUP", path }), []);
  const expandAllGroups = useCallback(() => dispatchNav({ type: "EXPAND_ALL", graph }), [graph]);
  const collapseAllGroups = useCallback(() => dispatchNav({ type: "COLLAPSE_ALL", graph }), [graph]);
  const moveHistory = useCallback((step) => dispatchNav({ type: "RESTORE_HISTORY", graph, step }), [graph]);

  const selectedData = useMemo(
    () => (selectedPath ? graphShallowNodeWithChildren(graph, selectedPath) : null),
    [graph, selectedPath],
  );
  const parameterTotal = useMemo(() => parameterTotalForStructure(structure), [structure]);
  const breadcrumbs = useMemo(() => breadcrumbForPath(graph, selectedPath), [graph, selectedPath]);
  const activeMachineName = chips?.find((chip) => chip.id === deploy.activeMachineId)?.name || "GPU";
  const deploymentSummary = buildDeploymentSummaryText({
    activeMode: deploy.activeMode,
    activeMachineName,
    activeNodes: deploy.activeNodes,
    activePhase: deploy.activePhase,
    activeGpusPerNode: deploy.activeGpusPerNode,
    requiredGpus: analysis.requiredGpus,
    lensPhase: deploy.lensPhase,
    language,
  });

  const selectSearchResult = (path) => {
    view.setInspectorCollapsed(false);
    onSelectNode(path);
  };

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
  const showTopDiagnostics = !forwardSupported || (view.showDiagnostics && hasErrorDiagnostics);
  const showBottomDiagnostics = forwardSupported && view.showDiagnostics && !hasErrorDiagnostics;

  return (
    <main className={`detail-page theme-${theme}${view.auxView ? " has-aux" : ""}`}>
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

      {showTopDiagnostics && <DiagnosticsPanel structure={structure} language={language} />}

      <section className={`detail-layout${view.showInspector ? "" : " inspector-hidden"}`}>
        <div className={`detail-main${forwardSupported && view.costOpen ? " cost-open" : ""}`}>
          <WorkspaceControlsBar
            searchTerm={searchTerm}
            onSearchChange={setSearchTerm}
            matchedCount={matchedPaths.size}
            matchResults={matchResults}
            onSelectSearchResult={selectSearchResult}
            language={language}
            forwardSupported={forwardSupported}
            view={view}
            labels={t}
          />

          {(costFitStatus || forwardSupported) && (
            <div className="detail-status-strip">
              <WorkspaceAnswerBar costFitStatus={costFitStatus} fitLabel={fitLabel} fitClass={fitClass} labels={t} />
              {forwardSupported && (
                <div className="detail-cost-toggle">
                  <button
                    type="button"
                    onClick={() => { view.setCostOpen((v) => !v); view.markViewCustom(); }}
                    aria-expanded={view.costOpen}
                    aria-controls="detail-cost-panel"
                  >
                    <span>{t.cost}</span>
                    <span className="detail-cost-summary">
                      {deploy.activeMode === "pd" ? deploymentSummary : `${t.centralized} · ${deploymentSummary}`}
                    </span>
                    {fitLabel && <span className={`detail-fit-status ${fitClass}`}>{fitLabel}</span>}
                    <span>{view.costOpen ? "−" : "+"}</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {forwardSupported && (
            <div id="detail-cost-panel" className={`detail-cost-panel${view.costOpen ? "" : " is-collapsed"}`} aria-hidden={!view.costOpen}>
              <CostSummary
                structure={structure}
                frameworkProfile={frameworkProfile}
                deploymentRecommendation={deploy.deploymentRecommendation}
                deploymentManual={deploy.deploymentManual}
                onResetDeployment={deploy.resetDeployment}
                chips={chips}
                onAddChip={onAddChip}
                language={language}
                analysis={analysis}
                visible={view.costOpen}
                lenses={view.activeLenses}
                onLensesChange={(next) => { view.setActiveLenses(next); view.markViewCustom(); }}
                phase={deploy.lensPhase}
                onPhaseChange={deploy.setActivePhase}
                mode={deploy.activeMode}
                onModeChange={deploy.setActiveMode}
                plans={deploy.activePlans}
                onPlansChange={deploy.setActivePlans}
                nodes={deploy.activeNodes}
                onNodesChange={deploy.setActiveNodes}
                gpusPerNode={deploy.activeGpusPerNode}
                onGpusPerNodeChange={deploy.setActiveGpusPerNode}
                machineId={deploy.activeMachineId}
                onMachineIdChange={deploy.setActiveMachineId}
                loads={deploy.activeLoads}
                onLoadsChange={deploy.setActiveLoads}
                comparisonMode={deploy.comparisonMode}
                onComparisonModeChange={deploy.setComparisonMode}
                compareChipId={deploy.compareChipId}
                onCompareChipIdChange={deploy.setCompareChipId}
                comparePlan={deploy.comparePlan}
                onComparePlanChange={deploy.setComparePlan}
                efficiency={deploy.efficiency}
                onEfficiencyChange={deploy.setEfficiency}
              />
            </div>
          )}

          <ArchitectureTab
            structure={structure}
            frameworkProfile={frameworkProfile}
            language={language}
            chips={chips}
            costAvailable={forwardSupported}
            diagram={{
              zoom, fitNonce, onFit, selectedPath, matchedPaths, expandedGroups,
              searchActive: Boolean(searchTerm.trim()), onSelectNode,
              back: history.index > 0 ? () => moveHistory(-1) : null,
              forward: history.index + 1 < history.paths.length ? () => moveHistory(1) : null,
              onToggleGroup: toggleGroup, onExpandAllGroups: expandAllGroups,
              onCollapseAllGroups: collapseAllGroups, focusPath, onFocusPathChange: setFocusPath,
            }}
            cost={{
              activeLenses: forwardSupported ? view.activeLenses : new Set(),
              activePhase: deploy.lensPhase,
              activeMode: deploy.activeMode,
              activePlans: deploy.activePlans,
              activeNodes: deploy.activeNodes,
              gpusPerNode: deploy.activeGpusPerNode,
              activeMachineId: deploy.activeMachineId,
              activeLoads: deploy.activeLoads,
              assumptions: analysis.assumptions,
              nodeLensOptions,
              nodeLensResult,
              primaryPreparedRows,
              config: analysis.config,
              nodeCosts: analysis.nodeCosts,
              comparisonMode: forwardSupported ? deploy.comparisonMode : COMPARISON_MODE.OFF,
              compareChipId: deploy.compareChipId,
              comparePlan: deploy.comparePlan,
              efficiency: deploy.efficiency,
            }}
          />

          {showBottomDiagnostics && <DiagnosticsPanel structure={structure} language={language} />}

          {view.auxView === "export" && (
            <div className="detail-aux-panel" ref={auxPanelRef}>
              <ExportTab format={exporter.format} onFormatChange={exporter.setFormat} text={exporter.text} language={language} />
            </div>
          )}

          {view.auxView === "raw" && (
            <div className="detail-aux-panel" ref={auxPanelRef}>
              <RawConfigTab rawJson={rawJson} language={language} />
            </div>
          )}
        </div>

        {view.showInspector && (
          <div className="detail-inspector-slot">
            {selectedData ? (
              <NodeDetailPanel
                node={selectedData}
                path={selectedPath}
                breadcrumbs={breadcrumbs}
                totalParameters={parameterTotal.value}
                costLens={nodeLens?.[selectedPath]}
                activeLenses={view.activeLenses}
                language={language}
                collapsed={view.inspectorCollapsed}
                onToggleCollapsed={() => view.setInspectorCollapsed((v) => !v)}
                onSelectPath={(path) => { view.setInspectorCollapsed(false); onSelectNode(path); }}
                onClose={() => { view.setInspectorCollapsed(false); dispatchNav({ type: "SELECT_NODE", path: null }); }}
              />
            ) : (
              <ModelSummaryPanel
                structure={structure}
                sourceLabel={sourceLabel}
                language={language}
                parameterTotal={parameterTotal}
                onSelectPath={(path) => { view.setInspectorCollapsed(false); onSelectNode(path); }}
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
