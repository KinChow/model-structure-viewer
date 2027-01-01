import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ModelTree from "../diagram/ModelTree";
import ExplorerPane from "../diagram/renderers/ExplorerPane";
import StructureDiagram from "../diagram/ReactFlowStructureDiagram";
import { useSharedDiagramLayout } from "../diagram/useSharedDiagramLayout.js";
import EmptyState from "./EmptyState";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { collectFormulaLinks } from "../diagram/formulaLinks.js";
import { boundFlips, COMPARISON_MODE, resolveComparisonScenario } from "../diagram/compare.js";
import { buildNodeLens } from "../diagram/lens.js";
import { buildCompareNodeLensOptions, buildNodeLensOptions } from "./workspaceViewModel.js";
import ManualChipForm from "./ManualChipForm.jsx";
import { getChipCoverage } from "../cost/chips/coverage.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_PLAN } from "../cost/defaults.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { etaDisclosureModel } from "../cost/ui.js";
import { formatIssue, formatIssues, issueKey, t } from "../i18n/format.js";
import { formulaExplanation } from "../i18n/formulaExplanations.js";
import { focusTopLevelPath } from "../diagram/focusGraph.js";
import { renderLayoutGraphToSvg } from "../diagram/exportSvg.js";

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
    // 下载是异步写盘。此前在下一帧（~16ms）就 revoke blob URL，在慢速/高负载环境
    // （如 2 核 CI runner 导出 K3 这种 10MB+ 的 SVG）里浏览器可能还没读完数据源，
    // 导致下载永不完成——E2E 的 download.saveAs 会一直卡到用例超时。延后回收消除竞态；
    // blob 读完后短暂的 URL 泄漏可接受，切模型/刷新即释放。
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    return "ok";
  } catch {
    return "error";
  }
}

function chipLinkText(chip, language = "zh") {
  const bandwidth = chip?.interconnect?.intra_node?.bandwidth;
  return Number.isFinite(bandwidth) ? `${bandwidth / 1e9} GB/s` : language === "en" ? "link unknown" : "链路未知";
}

function chipOptionText(chip) {
  return `${chip.name}${chip.confidence === "local" ? " (local)" : ""}`;
}

function scenarioLabel(prefix, scenario, language = "zh") {
  if (!scenario) return prefix;
  const { chip, plan } = scenario;
  return `${prefix} · ${chip?.name || (language === "en" ? "unknown GPU" : "未知芯片")} · TP ${plan.tp} / EP ${plan.ep} / Attention ${String(plan.attnMode).toUpperCase()} · ${chipLinkText(chip, language)}`;
}

function coverageWarningText(warning, language) {
  return formatIssue(language, warning);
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
  onAddChip,
  compactControls = false,
  costAvailable = true,
  // M10-E：props 收敛——diagram 聚合画布/分组联动透传，cost 聚合部署与对比分析的状态及 setter。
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
    onPhaseChange,
    activeMode = "centralized",
    activePlans,
    onPlanChange,
    activeNodes,
    gpusPerNode = 1,
    activeMachineId,
    onMachineChange,
    activeLoads,
    assumptions,
    nodeLensOptions,
    nodeLensResult,
    config,
    nodeCosts,
    comparisonMode: controlledComparisonMode,
    onComparisonModeChange,
    compareChipId: controlledCompareChipId,
    onCompareChipIdChange,
    comparePlan: controlledComparePlan,
    onComparePlanChange,
    efficiency: controlledEfficiency,
    onEfficiencyChange,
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
  const advancedOpen = !compactControls;
  const [treeOpen, setTreeOpen] = useState(false);
  const [explorerOpen, setExplorerOpen] = useState(false);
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
  const changePhase = (next) => onPhaseChange?.(next);
  const plan = activePlans?.[phase] || DEFAULT_PLAN;
  const updatePlan = (next) => onPlanChange?.({ ...(activePlans || {}), [phase]: next });
  const changeChip = (next) => onMachineChange?.(next);
  const changeComparisonMode = (next) => onComparisonModeChange?.(next);
  const changeCompareChip = (next) => onCompareChipIdChange?.(next);
  const changeComparePlan = (next) => onComparePlanChange?.(next);
  const changeEfficiency = (next) => onEfficiencyChange?.(next);
  const formulaLinks = useMemo(() => collectFormulaLinks(structure?.graph), [structure]);
  const chip = costAvailable ? (chips.find((entry) => entry.id === chipId) || chips[0]) : null;
  const candidateChip = chips.find((entry) => entry.id === compareChipId) || chips[1] || chips[0];
  const primaryScenario = useMemo(
    () => ({ chip, plan }),
    [chip, plan],
  );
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
    () => compareScenario?.chip ? getChipCoverage(compareScenario.chip, "bf16") : null,
    [compareScenario],
  );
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
    }),
    [nodeLensOptions, load, plan, efficiency, frameworkProfile, assumptions, config, nodeCosts, phase],
  );
  const compareLensResult = useMemo(
    () => compareScenario
      ? buildNodeLens(
        structure,
        compareScenario.chip,
        buildCompareNodeLensOptions(effectiveBaseLensOptions, compareScenario, {
          basePlan: plan,
          baseLensResult: nodeLensResult,
        }),
      )
      : null,
    [structure, compareScenario, effectiveBaseLensOptions, plan, nodeLensResult],
  );
  // M10-E：基准 lens 派生上移至 DetailWorkspace（与其输入 state 同址），经 cost.nodeLensResult 传入，
  // 消除原先「useMemo 计算 → effect 回写父组件 state」的双份状态。
  const nodeLens = nodeLensResult?.nodes;
  const compareNodeLens = compareLensResult?.nodes || {};
  const flips = useMemo(
    () => compareLensResult?.ok ? boundFlips(nodeLens, compareNodeLens) : [],
    [nodeLens, compareNodeLens, compareLensResult?.ok],
  );
  const flipPaths = useMemo(() => new Set(flips.map((flip) => flip.path)), [flips]);
  const sharedHoveredPath = formulaHoveredPath ?? diagramHoveredPath;
  const activeFormulaPath = sharedHoveredPath ?? selectedPath;
  const ui = diagramLabels(language);
  // M11-P1-3：η 披露——vector/SFU 路固定 1.0，滑块不作用于它（见 ui.js 注释）
  const etaNote = etaDisclosureModel({ english });

  const primaryLabel = scenarioLabel(ui.base, primaryScenario, language);
  const compareActive = Boolean(compareScenario && compareLensResult?.ok);
  const showingExplorer = explorerOpen && !compareActive;
  const sharedLayout = useSharedDiagramLayout({ structure: showingExplorer ? null : structure, expandedGroups, focusPath });
  const compareLabel = compareActive
    ? scenarioLabel(comparisonMode === COMPARISON_MODE.CHIP ? ui.chipComparison : ui.planComparison, compareScenario, language)
    : "";
  const exportPaneSvg = ({ paneNodeLens, label, filenameSuffix = "" }) => {
    const theme = typeof document !== "undefined" && document.querySelector(".detail-page.theme-dark")
      ? "dark"
      : "light";
    const status = downloadSvg(structure, sharedLayout?.graph, {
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
          {!compareActive && <button type="button" aria-pressed={explorerOpen} onClick={() => setExplorerOpen(!explorerOpen)}>{explorerOpen ? "React Flow" : "Model Explorer β"}</button>}
          <button type="button" onClick={() => setCanvasFocus((value) => !value)}>{canvasFocus ? ui.exitFocus : ui.focus}</button>
          {!showingExplorer && (focusPath || focusTopLevelPath(selectedPath)) && <button type="button" onClick={() => onFocusPathChange?.(focusPath ? null : focusTopLevelPath(selectedPath))}>{focusPath ? ui.closeModule : ui.openModule}</button>}
          {costAvailable && advancedOpen && <div className="toolbar-analysis" aria-label={ui.analysis}>
          {!compactControls && <label className="lens-control">GPU<select value={chip?.id || ""} onChange={(event) => changeChip(event.target.value)}>{chips.map((entry) => <option key={entry.id} value={entry.id}>{chipOptionText(entry)}</option>)}</select></label>}
          {!compactControls && <>
            {activeMode === "pd" && <label className="lens-control">{ui.phase}<select value={phase} onChange={(event) => changePhase(event.target.value)}><option value="prefill">Prefill</option><option value="decode">Decode</option></select></label>}
            <label className="lens-control">TP<input type="number" min="1" value={plan.tp} onChange={(event) => updatePlan({ ...plan, tp: Math.max(1, Number(event.target.value) || 1) })} /></label>
            <label className="lens-control">EP<input type="number" min="1" value={plan.ep} onChange={(event) => updatePlan({ ...plan, ep: Math.max(1, Number(event.target.value) || 1) })} /></label>
            <label className="lens-control">{ui.attention}<select value={plan.attnMode} onChange={(event) => updatePlan({ ...plan, attnMode: event.target.value })}><option value="tp">TP</option><option value="dp">DP</option></select></label>
          </>}
          <div className="lens-mode-switch" role="group" aria-label={ui.compare}>
            <span>{ui.compare}</span>
            {[
              [COMPARISON_MODE.OFF, ui.off],
              [COMPARISON_MODE.CHIP, ui.chip],
              [COMPARISON_MODE.PLAN, ui.plan],
            ].map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                className={comparisonMode === mode ? "active" : ""}
                aria-pressed={comparisonMode === mode}
                onClick={() => {
                  changeComparisonMode(mode);
                  setDiagramHoveredPath(null);
                }}
              >
                {label}
              </button>
            ))}
          </div>
          {comparisonMode === COMPARISON_MODE.CHIP && <label className="lens-control">{ui.compareChip}<select value={candidateChip?.id || ""} onChange={(event) => changeCompareChip(event.target.value)}>{chips.map((entry) => <option key={entry.id} value={entry.id}>{chipOptionText(entry)}</option>)}</select></label>}
          {comparisonMode === COMPARISON_MODE.PLAN && <label className="lens-control">{ui.compareTp}<input type="number" min="1" value={comparePlan.tp} onChange={(event) => changeComparePlan({ ...comparePlan, tp: Math.max(1, Number(event.target.value) || 1) })} /></label>}
          {comparisonMode === COMPARISON_MODE.PLAN && <label className="lens-control">{ui.compareEp}<input type="number" min="1" value={comparePlan.ep} onChange={(event) => changeComparePlan({ ...comparePlan, ep: Math.max(1, Number(event.target.value) || 1) })} /></label>}
          {comparisonMode === COMPARISON_MODE.PLAN && <label className="lens-control">{ui.compareAttention}<select value={comparePlan.attnMode} onChange={(event) => changeComparePlan({ ...comparePlan, attnMode: event.target.value })}><option value="tp">TP</option><option value="dp">DP</option></select></label>}
          <label className="lens-control">{ui.flops}<input type="number" min="0.1" max="1" step="0.05" value={efficiency.flops} onChange={(event) => changeEfficiency({ ...efficiency, flops: Math.min(1, Math.max(0.1, Number(event.target.value) || 0.7)) })} /></label>
          <label className="lens-control">{ui.hbm}<input type="number" min="0.1" max="1" step="0.05" value={efficiency.hbm} onChange={(event) => changeEfficiency({ ...efficiency, hbm: Math.min(1, Math.max(0.1, Number(event.target.value) || 0.9)) })} /></label>
          <label className="lens-control">{ui.comm}<input type="number" min="0.1" max="1" step="0.05" value={efficiency.intra_node_comm} onChange={(event) => changeEfficiency({ ...efficiency, intra_node_comm: Math.min(1, Math.max(0.1, Number(event.target.value) || 0.8)) })} /></label>
          <span className="lens-eta-note" title={etaNote.detail}>{etaNote.short}</span>
          {!compactControls && <ManualChipForm language={language} onAdd={(entry) => { onAddChip?.(entry); changeChip(entry.id); }} />}
          </div>}
          {compactControls && !showingExplorer && <>
            <button type="button" onClick={onExpandAllGroups}>{ui.expandAll}</button>
            <button type="button" onClick={onCollapseAllGroups}>{ui.collapseAll}</button>
          </>}
          <button type="button" title={ui.exportSvg} aria-label={ui.exportSvg} onClick={runExport} disabled={!sharedLayout?.graph}>
            {ui.exportSvg}
          </button>
          {exportStatus && <span className="export-status" role="status" aria-live="polite">{exportStatus === "ok" ? ui.exportOk : exportStatus === "empty" ? ui.exportEmpty : ui.exportFail}</span>}
        </div>
      </div>
      {costAvailable && <div className="diagram-lens-status" aria-label="Active Cost Lens">
        <span className="lens-status-mode">{activeMode === "pd" ? "PD" : english ? "Centralized" : "集中式"}</span>
        <span>{chip?.name || "Unknown GPU"}</span>
        {activeMode === "pd" && <span>{phase}</span>}
        <span>{activeNodes?.[activeMode === "pd" ? phase : "centralized"] || 1} {activeNodes?.[activeMode === "pd" ? phase : "centralized"] === 1 ? (english ? "node" : "节点") : (english ? "nodes" : "节点")} × {gpusPerNode} GPU</span>
        <span>TP{plan.tp} / PP{plan.pp || 1} / EP{plan.ep} / DP{plan.dp || 1}</span>
        <span>{english ? "Cost Lens" : "成本 Lens"}: {["compute", "memory", "vram"].filter((id) => activeLenses.has(id)).map((id) => id === "vram" ? "VRAM" : id === "memory" ? (english ? "Memory traffic" : "访存流量") : "Compute").join(" · ") || "None"}</span>
      </div>}
      <div className="diagram-legend" aria-label={language === "en" ? "Node and edge legend" : "节点与连线图例"}>{[["model", language === "en" ? "Container" : "容器"], ["embedding", "Embedding"], ["attention", "Attention"], ["mlp", "MLP / MoE"], ["output", language === "en" ? "Output" : "输出"]].map(([kind, label]) => <span key={kind}><i className={`legend-dot ${kind}`} />{label}</span>)}<span><i className="legend-frame structure" />{language === "en" ? "Structure containers" : "结构容器"}</span><span><i className="legend-line dataflow" />{language === "en" ? "Data flow" : "数据流"}</span><span><i className="legend-line selected-path" />{language === "en" ? "Selected path" : "选中路径"}</span><span><i className="legend-dot selected-node" />{language === "en" ? "Path nodes" : "路径节点"}</span></div>
      {formulaLinks.length > 0 && <div className={`formula-strip${formulaOpen ? " is-open" : ""}`} aria-label={language === "en" ? "Formula index" : "公式索引"}>
        <button type="button" className="formula-strip-toggle" aria-expanded={formulaOpen} aria-controls="formula-index-items" onClick={() => setFormulaOpen((value) => !value)}>
          <span className="formula-strip-label">{language === "en" ? "Formula index" : "公式索引"}</span>
          <span className="formula-strip-count">{formulaLinks.length}</span>
          {activeFormulaPath && <span className="formula-strip-active">{formulaLinks.find((link) => link.path === activeFormulaPath)?.formulaId || "linked"}</span>}
          <span className="formula-strip-chevron" aria-hidden="true">{formulaOpen ? "−" : "+"}</span>
        </button>
        <div id="formula-index-items" className="formula-strip-links" hidden={!formulaOpen}>{formulaLinks.map((link) => <button key={link.path} data-node-path={link.path} className={activeFormulaPath === link.path ? "active" : ""} aria-pressed={activeFormulaPath === link.path} title={language === "en" ? formulaExplanation(link.formulaId, link.formulaId) : (link.explanation || link.formulaId)} onMouseEnter={() => setFormulaHoveredPath(link.path)} onMouseLeave={() => setFormulaHoveredPath(null)} onClick={() => onSelectNode?.(link.path)}>{link.formulaId}</button>)}</div>
      </div>}
      {/* M11-P1-1：coverage 行移出 compactControls 条件——compact 态此前永不渲染，
          芯片缺项与"跨节点偏乐观"警告全部丢失（DetailWorkspace 恒传 compactControls）。 */}
      {chip && <div className="lens-coverage"><b>{chip.name}</b>{coverage.missing.length > 0 && <span>{t(language, "coverage.missing")}{coverage.missing.join(english ? ", " : "、")}</span>}{coverage.warnings.map((warning, index) => <span key={issueKey(warning, index)}>{coverageWarningText(warning, language)}</span>)}{chip.source?.startsWith("http") && <a href={chip.source} target="_blank" rel="noreferrer">{t(language, "coverage.specSource")}</a>}{(english ? chip.notes_en : chip.notes)?.filter(Boolean).map((note, index) => <span key={`chip-note-${index}`} className="lens-note">{note}</span>)}{comparisonMode === COMPARISON_MODE.CHIP && compareScenario?.chip && compareCoverage && <><b>{compareScenario.chip.name}</b>{compareCoverage.missing.length > 0 && <span>{t(language, "coverage.missing")}{compareCoverage.missing.join(english ? ", " : "、")}</span>}{compareCoverage.warnings.map((warning, index) => <span key={`${compareScenario.chip.id}-${issueKey(warning, index)}`}>{coverageWarningText(warning, language)}</span>)}{compareScenario.chip.source?.startsWith("http") && <a href={compareScenario.chip.source} target="_blank" rel="noreferrer">{t(language, "coverage.specSource")}</a>}{(english ? compareScenario.chip.notes_en : compareScenario.chip.notes)?.filter(Boolean).map((note, index) => <span key={`cmp-note-${index}`} className="lens-note">{note}</span>)}</>}</div>}
      {structure && nodeLensResult && !nodeLensResult.ok && <div className="cost-plan-error">{t(language, "coverage.baseInvalid", { errors: formatIssues(language, nodeLensResult.errors) })}</div>}
      {structure && compareLensResult && !compareLensResult.ok && <div className="cost-plan-error">{t(language, "coverage.compareInvalid", { errors: formatIssues(language, compareLensResult.errors) })}</div>}
      {compareScenario && compareLensResult?.ok && <div className={`lens-flips${flips.length === 0 ? " empty" : ""}`}>{flips.length > 0 ? <>{english ? "Bound flips: " : "瓶颈类型翻转："}{flips.length} {english ? "nodes" : "个节点"}（{flips.slice(0, 4).map((flip) => `${flip.primary}→${flip.secondary}`).join(english ? ", " : "、")}{flips.length > 4 ? "…" : ""}）</> : (english ? "No bound flips under the current conditions" : "当前条件下没有瓶颈类型翻转")}</div>}
      {treeOpen && structure && <ModelTree graph={structure.graph} selected={selectedPath} onSelect={onSelectNode} english={english} />}
      {structure ? (compareActive ? <div className="diagram-compare">
        <DiagramPane
          label={primaryLabel}
          syncId="primary"
          exportLabel={`${ui.exportSvg} (${ui.base})`}
          exportDisabled={!sharedLayout?.graph}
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
          exportDisabled={!sharedLayout?.graph}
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
      </div> : explorerOpen ? <ExplorerPane graph={structure.graph} selectedPath={selectedPath}
          onSelectNode={onSelectNode} nodeLens={nodeLens} language={language}/> : <StructureDiagram
          {...diagramProps}
          nodeLens={nodeLens}
          onHoverPathChange={setDiagramHoveredPath}
          onToggleGroup={onToggleGroup}
          showGroupToggle
        />)
      : (
        <EmptyState />
      )}
    </section>
  );
}

export default ArchitectureTab;

function diagramLabels(language) {
  return language === "en" ? {
    architecture: "Architecture",
    analysis: "Analysis",
    hideAnalysis: "Hide analysis",
    focus: "Focus canvas",
    exitFocus: "Exit focus",
    phase: "Phase",
    attention: "Attention",
    compare: "Compare",
    off: "Off",
    chip: "Chip",
    plan: "Plan",
    compareChip: "Compare GPU",
    compareTp: "Compare TP",
    compareEp: "Compare EP",
    compareAttention: "Compare Attention",
    flops: "eta FLOPs",
    hbm: "eta HBM",
    comm: "eta Comm",
    zoomOut: "Zoom out",
    fit: "Fit",
    zoomIn: "Zoom in",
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
    edges: "Edges",
  } : {
    architecture: "架构",
    analysis: "分析配置",
    hideAnalysis: "收起分析",
    focus: "专注画布",
    exitFocus: "退出专注",
    phase: "阶段",
    attention: "Attention",
    compare: "对比",
    off: "关闭",
    chip: "芯片",
    plan: "方案",
    compareChip: "对比芯片",
    compareTp: "对比 TP",
    compareEp: "对比 EP",
    compareAttention: "对比 Attention",
    flops: "ηF",
    hbm: "ηHBM",
    comm: "ηComm",
    zoomOut: "缩小",
    fit: "适应画布",
    zoomIn: "放大",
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
