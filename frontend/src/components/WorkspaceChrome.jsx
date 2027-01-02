import frontendPackage from "../../package.json";
import { structureStatus } from "../diagnostics";
import { graphShallowChildren } from "../structure/graph/selectors.js";
import { formatBytes } from "../formatters.js";
import { buildModelSummaryRows } from "./workspaceViewModel.js";
import StructureSearchBox from "./StructureSearchBox";

export function ModelSummaryPanel({ structure, sourceLabel, language, onSelectPath, parameterTotal }) {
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

export function DetailHeader({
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

export function WorkspaceAnswerBar({ costFitStatus, fitLabel, fitClass, labels }) {
  if (!costFitStatus) return null;
  const hasPeakCard = costFitStatus.peakCardVram != null;
  const displayCardVram = hasPeakCard ? costFitStatus.peakCardVram : costFitStatus.totalVram;
  const showSeparateTotal = hasPeakCard
    && costFitStatus.totalVram != null
    && Math.abs(costFitStatus.totalVram - costFitStatus.peakCardVram) > 1;
  return (
    <div className="detail-answer-bar" aria-label={labels.answer || "summary"}>
      <span className="ab-item">
        <i>{labels.abFit}</i>
        <b className={`detail-fit-status ${fitClass}`}>{fitLabel || labels.unknown}</b>
      </span>
      <span className="ab-item">
        <i>{hasPeakCard ? (labels.abCardMem || labels.abMem) : labels.abMem}</i>
        <b>
          {formatBytes(displayCardVram)}
          {costFitStatus.capacity ? ` / ${formatBytes(costFitStatus.capacity)}` : ""}
        </b>
      </span>
      {showSeparateTotal && (
        <span className="ab-item">
          <i>{labels.abMem}</i>
          <b>{formatBytes(costFitStatus.totalVram)}</b>
        </span>
      )}
      <span className="ab-item">
        <i>{labels.abBound}</i>
        <b>
          {costFitStatus.boundCategoryLabel || costFitStatus.boundLabel || labels.unknown}
        </b>
      </span>
      {costFitStatus.requiredGpus != null && (
        <span className="ab-item">
          <i>{labels.abGpu}</i>
          <b>
            {costFitStatus.requiredGpus}
            {costFitStatus.totalGpus != null ? ` / ${costFitStatus.totalGpus}` : ""}
          </b>
        </span>
      )}
    </div>
  );
}

export function WorkspaceControlsBar({
  searchTerm,
  onSearchChange,
  matchedCount,
  matchResults,
  onSelectSearchResult,
  language,
  forwardSupported,
  view,
  labels,
}) {
  const presetItems = [
    ["structure", labels.vStructure],
    ["planning", labels.vPlanning],
    ["perf", labels.vPerf],
    ["custom", labels.vCustom],
  ];
  const panelToggles = [
    ["cost", labels.pCost, view.costOpen, () => { view.setCostOpen((v) => !v); view.markViewCustom(); }],
    ["inspector", labels.pInspector, view.showInspector, () => { view.setShowInspector((v) => !v); view.markViewCustom(); }],
    ["diagnostics", labels.pDiagnostics, view.showDiagnostics, () => { view.setShowDiagnostics((v) => !v); view.markViewCustom(); }],
  ];
  return (
    <div className="detail-controls-bar">
      <div className="detail-search-row">
        <StructureSearchBox
          value={searchTerm}
          onChange={onSearchChange}
          hitCount={matchedCount}
          results={matchResults}
          onSelect={onSelectSearchResult}
          language={language}
        />
        <div className="detail-aux-actions">
          <button
            type="button"
            className={view.auxView === "export" ? "active" : ""}
            onClick={() => view.setAuxView(view.auxView === "export" ? null : "export")}
          >
            {labels.export}
          </button>
          <button
            type="button"
            className={view.auxView === "raw" ? "active" : ""}
            onClick={() => view.setAuxView(view.auxView === "raw" ? null : "raw")}
          >
            {labels.raw}
          </button>
        </div>
      </div>

      {forwardSupported && (
        <div className="detail-view-presets" role="group" aria-label={labels.view}>
          <span className="detail-view-label">{labels.view}</span>
          {presetItems.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={view.viewPreset === id ? "active" : ""}
              aria-pressed={view.viewPreset === id}
              onClick={() => view.applyViewPreset(id)}
            >
              {label}
            </button>
          ))}
          {view.viewPreset === "custom" ? (
            <span className="detail-view-panels" role="group" aria-label={labels.panels}>
              <span className="detail-view-panels-label">{labels.panels}</span>
              {panelToggles.map(([id, label, on, toggle]) => (
                <button key={id} type="button" className={on ? "active" : ""} aria-pressed={on} onClick={toggle}>
                  {label}
                </button>
              ))}
            </span>
          ) : null}
        </div>
      )}
    </div>
  );
}
