import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ModelTree from "../diagram/ModelTree";
import StructureDiagram from "../diagram/ReactFlowStructureDiagram";
import { isLayoutGraphReady, useSharedDiagramLayout } from "../diagram/useSharedDiagramLayout.js";
import EmptyState from "./EmptyState";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { collectFormulaLinks } from "../diagram/formulaLinks.js";
import { boundFlips, COMPARISON_MODE, resolveComparisonScenario } from "../diagram/compare.js";
import { buildNodeLens, classifyNodeLensForChip } from "../diagram/lens.js";
import { buildCompareNodeLensOptions, buildNodeLensOptions, buildScenarioPaneLabel } from "./workspaceViewModel.js";
import { getChipCoverage } from "../cost/chips/coverage.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_PLAN } from "../cost/defaults.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { formatIssues, t } from "../i18n/format.js";
import { focusTopLevelPath } from "../diagram/focusGraph.js";
import { renderLayoutGraphToSvg } from "../diagram/exportSvg.js";
import DiagramFooterMeta from "./diagram/DiagramFooterMeta.jsx";

function downloadSvg(structure, layoutGraph, options = {}) {
  if (!structure || !layoutGraph) return "empty";
  try {
    const source = renderLayoutGraphToSvg(layoutGraph, options);
    if (!source) return "empty";
    const blob = new Blob([source], { type: "image/svg+xml" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const suffix = options.filenameSuffix || "";
    link.href = url;
    link.download = `${structure?.summary?.model_family || "model"}-structure${suffix}.svg`;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
    // Delay blob URL revocation so large SVGs finish flushing on slow disks/CI runners.
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    return "ok";
  } catch {
    return "error";
  }
}

function DiagramPane({ label, syncId, onExportSvg, exportLabel, exportDisabled, ...diagramProps }) {
  return (
    <div className="diagram-compare-pane">
      <div
        className="diagram-compare-label"
        style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}
      >
        <span>{label}</span>
        {onExportSvg && (
          <button
            type="button"
            className="diagram-pane-export"
            title={exportLabel}
            aria-label={exportLabel}
            onClick={onExportSvg}
            disabled={exportDisabled}
            style={{ flex: "0 0 auto", padding: "2px 7px", fontSize: "11px" }}
          >
            SVG
          </button>
        )}
      </div>
      <StructureDiagram
        {...diagramProps}
        scrollSyncId={syncId}
        showGroupToggle={false}
        enableKeyboardShortcuts={syncId !== "compare"}
      />
    </div>
  );
}

function ArchitectureTab({
  structure,
  frameworkProfile = "neutral",
  language = "zh",
  chips = PUBLIC_CHIPS,
  costAvailable = true,
  diagram = {},
  cost = {},
}) {
  const {
    zoom,
    fitNonce,
    onFit,
    selectedPath,
    matchedPaths,
    expandedGroups,
    searchActive,
    onSelectNode,
    onToggleGroup,
    onExpandAllGroups,
    onCollapseAllGroups,
    focusPath,
    onFocusPathChange,
  } = diagram;
  const {
    activeLenses = new Set(["vram"]),
    activePhase,
    activeMode = "centralized",
    activePlans,
    activeNodes,
    gpusPerNode = 1,
    activeMachineId,
    activeLoads,
    assumptions,
    nodeLensOptions,
    nodeLensResult,
    primaryPreparedRows,
    config,
    nodeCosts,
    comparisonMode: controlledComparisonMode,
    compareChipId: controlledCompareChipId,
    comparePlan: controlledComparePlan,
    efficiency: controlledEfficiency,
  } = cost;
  const hitCount = matchedPaths?.size;
  const english = language === "en";
  const phase = activePhase ?? "prefill";
  const chipId = activeMachineId ?? "";
  const comparisonMode = controlledComparisonMode ?? COMPARISON_MODE.OFF;
  const compareChipId = controlledCompareChipId ?? chips[1]?.id ?? chips[0]?.id ?? "";
  const comparePlan = controlledComparePlan || DEFAULT_COMPARE_PLAN;
  const efficiency = controlledEfficiency || DEFAULT_EFFICIENCY;
  const [formulaHoveredPath, setFormulaHoveredPath] = useState(null);
  const [diagramHoveredPath, setDiagramHoveredPath] = useState(null);
  const [formulaOpen, setFormulaOpen] = useState(false);
  const scrollSync = useMemo(() => ({ group: new Map() }), []);
  const [treeOpen, setTreeOpen] = useState(false);
  const [canvasFocus, setCanvasFocus] = useState(false);
  const exitCanvasFocus = useCallback(() => setCanvasFocus(false), []);
  const [exportStatus, setExportStatus] = useState(null);
  const exportTimer = useRef(null);

  useEffect(() => () => { if (exportTimer.current) clearTimeout(exportTimer.current); }, []);
  useEffect(() => {
    if (!canvasFocus) return undefined;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { document.body.style.overflow = previousOverflow; };
  }, [canvasFocus]);

  const plan = activePlans?.[phase] || DEFAULT_PLAN;
  const formulaLinks = useMemo(() => collectFormulaLinks(structure?.graph), [structure]);
  const chip = costAvailable ? (chips.find((entry) => entry.id === chipId) || chips[0]) : null;
  const candidateChip = chips.find((entry) => entry.id === compareChipId) || chips[1] || chips[0];
  const primaryScenario = useMemo(() => ({ chip, plan }), [chip, plan]);
  const load = activeLoads?.[phase] || { batch: 1, sequence: 2048 };
  const candidateScenario = useMemo(
    () => ({ chip: candidateChip, plan: comparePlan }),
    [candidateChip, comparePlan],
  );
  const compareScenario = useMemo(
    () => resolveComparisonScenario(comparisonMode, primaryScenario, candidateScenario),
    [comparisonMode, primaryScenario, candidateScenario],
  );
  const coverage = useMemo(() => getChipCoverage(chip, "bf16"), [chip]);
  const compareCoverage = useMemo(
    () => (compareScenario?.chip ? getChipCoverage(compareScenario.chip, "bf16") : null),
    [compareScenario],
  );
  const availableGpus = Math.max(0, activeNodes?.[activeMode === "pd" ? phase : "centralized"] ?? 1)
    * Math.max(0, gpusPerNode);
  const effectiveBaseLensOptions = useMemo(
    () => nodeLensOptions ?? buildNodeLensOptions({
      load,
      plan,
      efficiency,
      frameworkProfile,
      assumptions,
      config,
      nodeCosts,
      phase,
      availableGpus,
    }),
    [nodeLensOptions, load, plan, efficiency, frameworkProfile, assumptions, config, nodeCosts, phase, availableGpus],
  );
  const compareLensResult = useMemo(() => {
    if (!compareScenario) return null;
    // Chip comparison shares identical model/plan/load: reuse primaryPreparedRows
    // directly to skip duplicate per-card projection, aggregation, and comm walks.
    if (comparisonMode === COMPARISON_MODE.CHIP && primaryPreparedRows?.ok) {
      return classifyNodeLensForChip(primaryPreparedRows, compareScenario.chip, {
        efficiency,
        interNode: effectiveBaseLensOptions.interNode,
        interNodeBandwidth: effectiveBaseLensOptions.interNodeBandwidth,
        commLatencySeconds: effectiveBaseLensOptions.commLatencySeconds,
      });
    }
    return buildNodeLens(
      structure,
      compareScenario.chip,
      buildCompareNodeLensOptions(effectiveBaseLensOptions, compareScenario, {
        basePlan: plan,
        baseLensResult: nodeLensResult,
      }),
    );
  }, [structure, comparisonMode, primaryPreparedRows, compareScenario, efficiency, effectiveBaseLensOptions, plan, nodeLensResult]);
  const nodeLens = nodeLensResult?.nodes;
  const compareNodeLens = compareLensResult?.nodes || {};
  const flips = useMemo(
    () => (compareLensResult?.ok ? boundFlips(nodeLens, compareNodeLens) : []),
    [nodeLens, compareNodeLens, compareLensResult?.ok],
  );
  const flipPaths = useMemo(() => new Set(flips.map((flip) => flip.path)), [flips]);
  const sharedHoveredPath = formulaHoveredPath ?? diagramHoveredPath;
  const activeFormulaPath = sharedHoveredPath ?? selectedPath;
  const ui = diagramLabels(language);

  const primaryLabel = buildScenarioPaneLabel(ui.base, primaryScenario, { language, lensResult: nodeLensResult });
  const compareActive = Boolean(compareScenario && compareLensResult?.ok);
  const sharedLayout = useSharedDiagramLayout({ structure, expandedGroups, focusPath });
  const layoutReady = isLayoutGraphReady(sharedLayout);
  const compareLabel = compareActive
    ? buildScenarioPaneLabel(
      comparisonMode === COMPARISON_MODE.CHIP ? ui.chipComparison : ui.planComparison,
      compareScenario,
      { language, lensResult: compareLensResult },
    )
    : "";

  const exportPaneSvg = ({ paneNodeLens, label, filenameSuffix = "" }) => {
    if (!isLayoutGraphReady(sharedLayout)) {
      setExportStatus("empty");
      if (exportTimer.current) clearTimeout(exportTimer.current);
      exportTimer.current = setTimeout(() => setExportStatus(null), 2600);
      return;
    }
    const theme = typeof document !== "undefined" && document.querySelector(".detail-page.theme-dark")
      ? "dark"
      : "light";
    const status = downloadSvg(structure, sharedLayout.graph, {
      title: structure?.summary?.model_family || structure?.summary?.model_type || "model",
      scenarioLabel: label,
      theme,
      language,
      nodeLens: paneNodeLens,
      activeLenses,
      comparisonPaths: compareActive ? flipPaths : undefined,
      selectedPath,
      matchedPaths,
      searchActive,
      filenameSuffix,
    });
    setExportStatus(status);
    if (exportTimer.current) clearTimeout(exportTimer.current);
    exportTimer.current = setTimeout(() => setExportStatus(null), 2600);
  };
  const runExport = () => exportPaneSvg({
    paneNodeLens: nodeLens,
    label: compareActive ? primaryLabel : undefined,
    filenameSuffix: "",
  });
  const diagramProps = {
    structure,
    sharedLayout,
    zoom,
    fitNonce,
    selectedPath,
    matchedPaths,
    expandedGroups,
    externalHoveredPath: sharedHoveredPath,
    searchActive,
    onSelectNode,
    onFit,
    activeLenses,
    focusMode: canvasFocus,
    onExitFocus: exitCanvasFocus,
    scrollSync,
    language,
    focusPath,
    onFocusPathChange,
  };

  return (
    <section className={`diagram-panel${canvasFocus ? " canvas-focus" : ""}`}>
      <div className="panel-toolbar">
        <h2>
          {ui.architecture}
          {searchActive && (
            <span className="hit-count inline"> · {english ? `${hitCount} match${hitCount === 1 ? "" : "es"}` : `${hitCount} 个匹配`}</span>
          )}
        </h2>
        <div className="toolbar-actions">
          <button type="button" aria-label={english ? "Back" : "后退"} disabled={!diagram.back} onClick={diagram.back}>←</button>
          <button type="button" aria-label={english ? "Forward" : "前进"} disabled={!diagram.forward} onClick={diagram.forward}>→</button>
          <button type="button" aria-expanded={treeOpen} onClick={() => setTreeOpen(!treeOpen)}>{english ? "Model tree" : "模型树"}</button>
          <button type="button" onClick={() => setCanvasFocus((value) => !value)}>{canvasFocus ? ui.exitFocus : ui.focus}</button>
          {(focusPath || focusTopLevelPath(selectedPath, structure?.graph)) && (
            <button type="button" onClick={() => onFocusPathChange?.(focusPath ? null : focusTopLevelPath(selectedPath, structure?.graph))}>
              {focusPath ? ui.closeModule : ui.openModule}
            </button>
          )}
          <button type="button" onClick={onExpandAllGroups}>{ui.expandAll}</button>
          <button type="button" onClick={onCollapseAllGroups}>{ui.collapseAll}</button>
          <button type="button" title={ui.exportSvg} aria-label={ui.exportSvg} onClick={runExport} disabled={!layoutReady}>
            {ui.exportSvg}
          </button>
          {exportStatus && <span className="export-status" role="status" aria-live="polite">{exportStatus === "ok" ? ui.exportOk : exportStatus === "empty" ? ui.exportEmpty : ui.exportFail}</span>}
        </div>
      </div>
      {structure && nodeLensResult && !nodeLensResult.ok && <div className="cost-plan-error">{t(language, "coverage.baseInvalid", { errors: formatIssues(language, nodeLensResult.errors) })}</div>}
      {structure && compareLensResult && !compareLensResult.ok && <div className="cost-plan-error">{t(language, "coverage.compareInvalid", { errors: formatIssues(language, compareLensResult.errors) })}</div>}
      {compareScenario && compareLensResult?.ok && <div className={`lens-flips${flips.length === 0 ? " empty" : ""}`}>{flips.length > 0 ? <>{english ? "Bound flips: " : "瓶颈类型翻转："}{flips.length} {english ? "nodes" : "个节点"}（{flips.slice(0, 4).map((flip) => `${flip.primary}→${flip.secondary}`).join(english ? ", " : "、")}{flips.length > 4 ? "…" : ""}）</> : (english ? "No bound flips under the current conditions" : "当前条件下没有瓶颈类型翻转")}</div>}
      {treeOpen && structure && <ModelTree graph={structure.graph} selected={selectedPath} onSelect={onSelectNode} english={english} />}
      {structure ? (compareActive ? <div className="diagram-compare">
        <DiagramPane
          label={primaryLabel}
          syncId="primary"
          exportLabel={`${ui.exportSvg} (${ui.base})`}
          exportDisabled={!layoutReady}
          onExportSvg={() => exportPaneSvg({
            paneNodeLens: nodeLens,
            label: primaryLabel,
            filenameSuffix: "-primary",
          })}
          {...diagramProps}
          nodeLens={nodeLens}
          comparisonPaths={flipPaths}
          onHoverPathChange={setDiagramHoveredPath}
        />
        <DiagramPane
          label={compareLabel}
          syncId="compare"
          exportLabel={`${ui.exportSvg} (${comparisonMode === COMPARISON_MODE.CHIP ? ui.chipComparison : ui.planComparison})`}
          exportDisabled={!layoutReady}
          onExportSvg={() => exportPaneSvg({
            paneNodeLens: compareNodeLens,
            label: compareLabel,
            filenameSuffix: "-compare",
          })}
          {...diagramProps}
          nodeLens={compareNodeLens}
          comparisonPaths={flipPaths}
          onHoverPathChange={setDiagramHoveredPath}
        />
      </div> : <StructureDiagram
          {...diagramProps}
          nodeLens={nodeLens}
          onHoverPathChange={setDiagramHoveredPath}
          onToggleGroup={onToggleGroup}
          showGroupToggle
        />)
      : (
        <EmptyState />
      )}
      <DiagramFooterMeta
        language={language}
        english={english}
        costAvailable={costAvailable}
        activeMode={activeMode}
        phase={phase}
        chip={chip}
        activeNodes={activeNodes}
        gpusPerNode={gpusPerNode}
        plan={plan}
        activeLenses={activeLenses}
        formulaLinks={formulaLinks}
        formulaOpen={formulaOpen}
        onToggleFormulaOpen={() => setFormulaOpen((value) => !value)}
        activeFormulaPath={activeFormulaPath}
        onHoverFormulaPath={setFormulaHoveredPath}
        onSelectNode={onSelectNode}
        coverage={coverage}
        comparisonMode={comparisonMode}
        compareScenario={compareScenario}
        compareCoverage={compareCoverage}
      />
    </section>
  );
}

export default ArchitectureTab;

function diagramLabels(language) {
  return language === "en" ? {
    architecture: "Architecture",
    focus: "Focus canvas",
    exitFocus: "Exit focus",
    exportSvg: "SVG",
    exportOk: "SVG exported",
    exportEmpty: "Nothing to export",
    exportFail: "Export failed",
    expandAll: "Expand all",
    collapseAll: "Collapse all",
    openModule: "Open module detail",
    closeModule: "Close module detail",
    base: "Base",
    chipComparison: "Chip comparison",
    planComparison: "Plan comparison",
  } : {
    architecture: "架构",
    focus: "专注画布",
    exitFocus: "退出专注",
    exportSvg: "SVG",
    exportOk: "已导出 SVG",
    exportEmpty: "无可导出内容",
    exportFail: "导出失败",
    expandAll: "展开全部",
    collapseAll: "收起全部",
    openModule: "打开模块详情",
    closeModule: "退出模块详情",
    base: "基准",
    chipComparison: "芯片对比",
    planComparison: "方案对比",
  };
}
