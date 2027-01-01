import { COMPARISON_MODE } from "../../diagram/compare.js";
import { formatIssue, issueKey, t } from "../../i18n/format.js";
import { formulaExplanation } from "../../i18n/formulaExplanations.js";

/**
 * Compact diagram footer: active cost lens status bar, node/edge legend,
 * collapsible formula index strip, and hardware spec coverage notes.
 */
export default function DiagramFooterMeta({
  language,
  english,
  costAvailable,
  activeMode,
  phase,
  chip,
  activeNodes,
  gpusPerNode,
  plan,
  activeLenses,
  formulaLinks,
  formulaOpen,
  onToggleFormulaOpen,
  activeFormulaPath,
  onHoverFormulaPath,
  onSelectNode,
  coverage,
  comparisonMode,
  compareScenario,
  compareCoverage,
}) {
  const nodeCount = activeNodes?.[activeMode === "pd" ? phase : "centralized"] || 1;
  return (
    <div className="diagram-footer-meta">
      {costAvailable && (
        <div className="diagram-lens-status" aria-label="Active Cost Lens">
          <span className="lens-status-mode">{activeMode === "pd" ? "PD" : english ? "Centralized" : "集中式"}</span>
          <span>{chip?.name || "Unknown GPU"}</span>
          {activeMode === "pd" && <span>{phase}</span>}
          <span>
            {nodeCount} {nodeCount === 1 ? (english ? "node" : "节点") : (english ? "nodes" : "节点")} × {gpusPerNode} GPU
          </span>
          <span>TP{plan.tp} / PP{plan.pp || 1} / EP{plan.ep} / DP{plan.dp || 1}</span>
          <span>
            {english ? "Cost Lens" : "成本 Lens"}:{" "}
            {["compute", "memory", "vram"]
              .filter((id) => activeLenses.has(id))
              .map((id) => (id === "vram" ? "VRAM" : id === "memory" ? (english ? "Memory traffic" : "访存流量") : "Compute"))
              .join(" · ") || "None"}
          </span>
        </div>
      )}

      <div className="diagram-legend" aria-label={english ? "Node and edge legend" : "节点与连线图例"}>
        {[
          ["model", english ? "Container" : "容器"],
          ["embedding", "Embedding"],
          ["attention", "Attention"],
          ["mlp", "MLP / MoE"],
          ["output", english ? "Output" : "输出"],
        ].map(([kind, label]) => (
          <span key={kind}><i className={`legend-dot ${kind}`} />{label}</span>
        ))}
        <span><i className="legend-frame structure" />{english ? "Structure containers" : "结构容器"}</span>
        <span><i className="legend-line dataflow" />{english ? "Data flow" : "数据流"}</span>
        <span><i className="legend-line selected-path" />{english ? "Selected path" : "选中路径"}</span>
        <span><i className="legend-dot selected-node" />{english ? "Path nodes" : "路径节点"}</span>
      </div>

      {formulaLinks.length > 0 && (
        <div className={`formula-strip${formulaOpen ? " is-open" : ""}`} aria-label={english ? "Formula index" : "公式索引"}>
          <button
            type="button"
            className="formula-strip-toggle"
            aria-expanded={formulaOpen}
            aria-controls="formula-index-items"
            onClick={onToggleFormulaOpen}
          >
            <span className="formula-strip-label">{english ? "Formula index" : "公式索引"}</span>
            <span className="formula-strip-count">{formulaLinks.length}</span>
            {activeFormulaPath && (
              <span className="formula-strip-active">
                {formulaLinks.find((link) => link.path === activeFormulaPath)?.formulaId || "linked"}
              </span>
            )}
            <span className="formula-strip-chevron" aria-hidden="true">{formulaOpen ? "−" : "+"}</span>
          </button>
          <div id="formula-index-items" className="formula-strip-links" hidden={!formulaOpen}>
            {formulaLinks.map((link) => (
              <button
                key={link.path}
                data-node-path={link.path}
                className={activeFormulaPath === link.path ? "active" : ""}
                aria-pressed={activeFormulaPath === link.path}
                title={english ? formulaExplanation(link.formulaId, link.formulaId) : (link.explanation || link.formulaId)}
                onMouseEnter={() => onHoverFormulaPath?.(link.path)}
                onMouseLeave={() => onHoverFormulaPath?.(null)}
                onClick={() => onSelectNode?.(link.path)}
              >
                {link.formulaId}
              </button>
            ))}
          </div>
        </div>
      )}

      {chip && (
        <div className="lens-coverage">
          <b>{chip.name}</b>
          {coverage.missing.length > 0 && (
            <span>{t(language, "coverage.missing")}{coverage.missing.join(english ? ", " : "、")}</span>
          )}
          {coverage.warnings.map((warning, index) => (
            <span key={issueKey(warning, index)}>{formatIssue(language, warning)}</span>
          ))}
          {chip.source?.startsWith("http") && (
            <a href={chip.source} target="_blank" rel="noreferrer">{t(language, "coverage.specSource")}</a>
          )}
          {(english ? chip.notes_en : chip.notes)?.filter(Boolean).map((note, index) => (
            <span key={`chip-note-${index}`} className="lens-note">{note}</span>
          ))}
          {comparisonMode === COMPARISON_MODE.CHIP && compareScenario?.chip && compareCoverage && (
            <>
              <b>{compareScenario.chip.name}</b>
              {compareCoverage.missing.length > 0 && (
                <span>{t(language, "coverage.missing")}{compareCoverage.missing.join(english ? ", " : "、")}</span>
              )}
              {compareCoverage.warnings.map((warning, index) => (
                <span key={`${compareScenario.chip.id}-${issueKey(warning, index)}`}>
                  {formatIssue(language, warning)}
                </span>
              ))}
              {compareScenario.chip.source?.startsWith("http") && (
                <a href={compareScenario.chip.source} target="_blank" rel="noreferrer">
                  {t(language, "coverage.specSource")}
                </a>
              )}
              {(english ? compareScenario.chip.notes_en : compareScenario.chip.notes)?.filter(Boolean).map((note, index) => (
                <span key={`cmp-note-${index}`} className="lens-note">{note}</span>
              ))}
            </>
          )}
        </div>
      )}
    </div>
  );
}
