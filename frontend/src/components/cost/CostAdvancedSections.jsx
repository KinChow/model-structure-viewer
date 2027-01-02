// Workload/mode, comparison/efficiency, and cost-assumption sections for CostConfigPanel.
import NumberInput from "../NumberInput.jsx";
import { t } from "../../i18n/format.js";

export function ModeSection({
  mode,
  changeMode,
  text,
  phase,
  changePhase,
  load,
  updateLoad,
  language,
  structure,
  nodes,
  updateNodes,
}) {
  return (
    <>
      <div className="cost-section-heading">
        <div className="cost-segmented">
          <button
            type="button"
            className={mode === "centralized" ? "active" : ""}
            aria-pressed={mode === "centralized"}
            onClick={() => changeMode("centralized")}
          >
            {text.centralized}
          </button>
          <button
            type="button"
            className={mode === "pd" ? "active" : ""}
            aria-pressed={mode === "pd"}
            onClick={() => changeMode("pd")}
          >
            {text.pd}
          </button>
        </div>
      </div>

      {mode === "pd" && (
        <div className="cost-phase-switch">
          <button
            type="button"
            className={phase === "prefill" ? "active" : ""}
            aria-pressed={phase === "prefill"}
            onClick={() => changePhase("prefill")}
          >
            Prefill
          </button>
          <button
            type="button"
            className={phase === "decode" ? "active" : ""}
            aria-pressed={phase === "decode"}
            onClick={() => changePhase("decode")}
          >
            Decode
          </button>
        </div>
      )}

      <div className="cost-config-grid">
        <label>
          {phase === "prefill" ? text.input : text.context}
          <NumberInput
            min={1}
            fallback={1}
            value={load.sequence}
            onCommit={(value) => updateLoad("sequence", value)}
          />
        </label>
        <label>
          {t(language, "cost.batchSize")}
          <NumberInput
            min={1}
            fallback={1}
            value={load.batch}
            onCommit={(value) => updateLoad("batch", value)}
          />
        </label>
        {structure?.summary?.vision_layers != null && (
          <label>
            {t(language, "cost.visualTokens")}
            <NumberInput
              min={1}
              fallback={1024}
              value={load.visionTokens ?? 1024}
              onCommit={(value) => updateLoad("visionTokens", value)}
            />
          </label>
        )}
        {mode === "pd" && (
          <label>
            {t(language, "cost.nodesPerPhase", { phase })}
            <NumberInput
              min={1}
              fallback={1}
              value={nodes[phase]}
              onCommit={(value) => updateNodes({ ...nodes, [phase]: value })}
            />
          </label>
        )}
        {phase === "prefill" && (
          <label className="cost-check">
            <input
              type="checkbox"
              checked={load.chunked}
              onChange={(event) => updateLoad("chunked", event.target.checked)}
            />{" "}
            Chunked Prefill
          </label>
        )}
        {phase === "prefill" && load.chunked && (
          <label>
            Prefill chunk size
            <NumberInput
              min={1}
              fallback={8192}
              value={load.chunkSize}
              onCommit={(value) => updateLoad("chunkSize", value)}
            />
          </label>
        )}
      </div>

      {mode === "pd" && <p className="cost-config-note">{text.independent}</p>}
    </>
  );
}

export function AnalysisSection({
  text,
  comparisonMode,
  onComparisonModeChange,
  compareChipId,
  onCompareChipIdChange,
  chips,
  comparePlan,
  onComparePlanChange,
  efficiency,
  onEfficiencyChange,
  etaNote,
}) {
  return (
    <>
      <div className="cost-section-heading">
        <span className="cost-config-label">{text.compare}</span>
        <div className="cost-segmented">
          <button
            type="button"
            className={comparisonMode === "off" ? "active" : ""}
            aria-pressed={comparisonMode === "off"}
            onClick={() => onComparisonModeChange?.("off")}
          >
            {text.off}
          </button>
          <button
            type="button"
            className={comparisonMode === "chip" ? "active" : ""}
            aria-pressed={comparisonMode === "chip"}
            onClick={() => onComparisonModeChange?.("chip")}
          >
            {text.chipCompare}
          </button>
          <button
            type="button"
            className={comparisonMode === "plan" ? "active" : ""}
            aria-pressed={comparisonMode === "plan"}
            onClick={() => onComparisonModeChange?.("plan")}
          >
            {text.planCompare}
          </button>
        </div>
      </div>

      {comparisonMode === "chip" && (
        <label className="cost-config-control">
          {text.compareGpu}
          <select
            value={compareChipId}
            onChange={(event) => onCompareChipIdChange?.(event.target.value)}
          >
            {chips.map((chip) => (
              <option key={chip.id} value={chip.id}>{chip.name}</option>
            ))}
          </select>
        </label>
      )}

      {comparisonMode === "plan" && (
        <div className="cost-plan-fields">
          <label>
            {text.compareTp}
            <NumberInput
              min={1}
              fallback={1}
              value={comparePlan.tp}
              onCommit={(value) => onComparePlanChange?.({ ...comparePlan, tp: value })}
            />
          </label>
          <label>
            {text.compareEp}
            <NumberInput
              min={1}
              fallback={1}
              value={comparePlan.ep}
              onCommit={(value) => onComparePlanChange?.({ ...comparePlan, ep: value })}
            />
          </label>
          <label>
            {text.compareAttention}
            <select
              value={comparePlan.attnMode}
              onChange={(event) => onComparePlanChange?.({ ...comparePlan, attnMode: event.target.value })}
            >
              <option value="tp">TP</option>
              <option value="dp">DP</option>
            </select>
          </label>
        </div>
      )}

      <div className="cost-plan-fields">
        <label>
          {text.etaFlops}
          <NumberInput
            min={0.1}
            max={1}
            step="0.05"
            fallback={0.7}
            value={efficiency.flops}
            onCommit={(value) => onEfficiencyChange?.({ ...efficiency, flops: value })}
          />
        </label>
        <label>
          {text.etaHbm}
          <NumberInput
            min={0.1}
            max={1}
            step="0.05"
            fallback={0.9}
            value={efficiency.hbm}
            onCommit={(value) => onEfficiencyChange?.({ ...efficiency, hbm: value })}
          />
        </label>
        <label>
          {text.etaComm}
          <NumberInput
            min={0.1}
            max={1}
            step="0.05"
            fallback={0.8}
            value={efficiency.intra_node_comm}
            onCommit={(value) => onEfficiencyChange?.({ ...efficiency, intra_node_comm: value })}
          />
        </label>
        <span className="cost-eta-note" title={etaNote.detail}>
          {etaNote.short}
        </span>
      </div>
    </>
  );
}

export function AssumptionsSection({
  language,
  kvElementBytes,
  setKvElementBytes,
  interNode,
  setInterNode,
  interNodeBandwidth,
  setInterNodeBandwidth,
  weightMode,
  setWeightMode,
  frameworkProfile,
  speculativeDraftTokens,
  setSpeculativeDraftTokens,
  speculativeMaxRequests,
  setSpeculativeMaxRequests,
  commLatencyUs,
  setCommLatencyUs,
}) {
  return (
    <>
      <div className="cost-config-grid">
        <label title={t(language, "cost.kvBytesPerElementHelp")}>
          {t(language, "cost.defaultKvBytesPerElement")}
          <select
            value={kvElementBytes}
            onChange={(event) => setKvElementBytes(Number(event.target.value))}
          >
            <option value="2">2</option>
            <option value="1">1</option>
            <option value="0.5">0.5</option>
          </select>
        </label>
        <label className="cost-check">
          <input
            type="checkbox"
            checked={interNode}
            onChange={(event) => setInterNode(event.target.checked)}
          />{" "}
          {t(language, "cost.interNodeLink")}
        </label>
        {interNode && (
          <label title={t(language, "cost.interNodeBandwidthHelp")}>
            {t(language, "cost.interNodeBandwidth")}
            <NumberInput
              min={0}
              fallback={0}
              value={interNodeBandwidth}
              onCommit={setInterNodeBandwidth}
            />
          </label>
        )}
        <label title={t(language, "cost.commLatencyHelp")}>
          {t(language, "cost.commLatency")}
          <NumberInput
            min={0}
            fallback={0}
            value={commLatencyUs}
            onCommit={setCommLatencyUs}
          />
        </label>
        <label>
          {t(language, "cost.weightWhatIf")}
          <select value={weightMode} onChange={(event) => setWeightMode(event.target.value)}>
            <option value="actual">actual / derived</option>
            <option value="2">BF16 / FP16</option>
            <option value="1">FP8 / INT8</option>
            <option value="0.5">INT4</option>
          </select>
        </label>
        {frameworkProfile === "sglang" && (
          <>
            <label title={t(language, "cost.speculativeHelp")}>
              {t(language, "cost.speculativeDraftTokens")}
              <NumberInput
                min={0}
                fallback={0}
                value={speculativeDraftTokens}
                onCommit={setSpeculativeDraftTokens}
              />
            </label>
            <label title={t(language, "cost.speculativeHelp")}>
              {t(language, "cost.speculativeMaxRequests")}
              <NumberInput
                min={0}
                fallback={0}
                value={speculativeMaxRequests}
                onCommit={setSpeculativeMaxRequests}
              />
            </label>
          </>
        )}
      </div>
      <p className="cost-config-note">{t(language, "cost.kvBytesPerElementHelp")}</p>
      {frameworkProfile === "sglang" && (
        <p className="cost-config-note">{t(language, "cost.speculativeHelp")}</p>
      )}
    </>
  );
}
