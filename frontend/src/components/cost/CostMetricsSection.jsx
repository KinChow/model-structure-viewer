import { maxContextForStages } from "../../cost/parallel.js";
import { formatBytes, formatMacs, formatSeconds } from "../../formatters.js";
import { t } from "../../i18n/format.js";
import { deploymentClass, deploymentFitLabel } from "./costHelpers.js";
import CostVramCard from "./CostVramCard.jsx";
import CostStagesCard from "./CostStagesCard.jsx";

const UNKNOWN_FIELD_LABELS = {
  runtimeWorkspace: ["runtime workspace", "运行时 workspace"],
  allocatorPadding: ["allocator alignment", "分配器对齐"],
  backendCacheLayout: ["backend cache layout", "backend cache layout"],
  dsparkBackendPackingAndPageHeadroom: ["DSpark page packing/reserve", "DSpark 页打包/保留槽"],
  compressedStateAndBackendWindowAllocation: [
    "compressed-state/window allocation",
    "压缩状态/窗口分配",
  ],
  speculativeStateScratch: ["speculative state scratch", "投机状态 scratch"],
};

function fitText(value, language = "zh") {
  if (value == null) return t(language, "cost.unknown");
  return value ? t(language, "cost.yes") : t(language, "cost.no");
}

function unknownFieldLabel(field, english) {
  const labels = UNKNOWN_FIELD_LABELS[field];
  if (labels) return labels[english ? 0 : 1];
  if (field.startsWith("pool:")) return english ? `${field} allocation` : `${field} 分配`;
  return field;
}

/**
 * Metrics, VRAM stacked bar, memory & KV ownership breakdowns, Roofline bars,
 * stage tables, PD transfer summary, confidence badges, and assumptions notes.
 */
export default function CostMetricsSection({
  structure,
  language,
  english,
  text,
  mode,
  phase,
  load,
  cost,
  accounting,
  available,
  activeFit,
  maxContext,
  projected,
  communication,
  roofline,
  pd,
  deploymentFit,
  stageRates,
  summary,
  domainBreakdown,
  stageRoofline,
}) {
  const planExecutable = activeFit?.planValid !== false && activeFit?.topologyFit !== false;
  const planMaxContext = !planExecutable
    ? null
    : maxContext !== undefined
      ? maxContext
      : (projected?.ok
        ? maxContextForStages(projected.stages, { capacityBytes: available, sequence: load.sequence, plan: projected.plan, topologyFit: activeFit?.topologyFit })
        : null);

  const rTimes = roofline?.times || {};
  const rCompute = Number.isFinite(rTimes.matrix) ? rTimes.matrix : null;
  const rMem = Number.isFinite(rTimes.memory) ? rTimes.memory : null;
  const rComm = Number.isFinite(rTimes.comm) ? rTimes.comm : null;
  const rMax = Math.max(rCompute || 0, rMem || 0, rComm || 0) || 1;
  const isBoundRow = (key) => (
    key === "compute"
      ? ["matrix", "vector", "sfu"].includes(roofline?.bound)
      : roofline?.bound === key
  );

  const chunkedNote = phase === "prefill" && load.chunked
    ? `${text.chunkedSummary(
      load.sequence,
      communication?.chunkTokens ?? Math.min(load.sequence, load.chunkSize),
      communication?.numChunks ?? 1,
      formatBytes(communication?.perChunkBytes),
    )} `
    : "";
  const weightNote = cost.weightSource === "derived-quantized"
    ? t(language, "cost.weightsEstimate", {
      bytes: cost.assumptions.weightBytesPerParameter,
      quantization: cost.assumptions.quantization,
    })
    : "";
  const unknownLabel = t(language, "cost.na");
  const rooflineTimes = summary.times
    .map((entry) => `${entry.label} ${entry.known ? formatSeconds(entry.seconds) : unknownLabel}`)
    .join(" · ");
  const boundLabel = t(language, "cost.lowerBound");
  const missingSep = english ? ", " : "、";
  const missingNote = t(language, "cost.missingNote", {
    fields: summary.missingLabels.join(missingSep),
  });
  const unknownComputeNote = ` ${t(language, "cost.unknownCompute", { count: summary.unknownComputeCount })}`;
  const unknownFields = accounting.evidence.unknownFields
    .map((field) => unknownFieldLabel(field, english));
  const unknownFieldsText = unknownFields.join(missingSep);

  const { memoryBreakdownRows, kvOwners, rooflineRows, pdTransferSecondsText } =
    metricRows({ cost, language, english, rCompute, rMem, rComm, pd });

  return (
    <>
      <CostVramCard
        cost={cost}
        accounting={accounting}
        available={available}
        projected={projected}
        language={language}
        english={english}
        memoryBreakdownRows={memoryBreakdownRows}
        kvOwners={kvOwners}
      />

      <div className="cost-metrics">
        <span>
          {t(language, "cost.totalVram")} <b>{formatBytes(cost.memory.totalBytes)}</b>
        </span>
        <span>
          {t(language, "cost.deploymentFit")}{" "}
          <b className={deploymentClass(activeFit.deploymentFit)}>
            {deploymentFitLabel(activeFit.deploymentFit, language)}
          </b>
        </span>
        <span>
          {text.fitCard}{" "}
          <b className={deploymentClass(activeFit.memoryFit)}>
            {fitText(activeFit.memoryFit, language)}
          </b>
        </span>
        <span>
          {t(language, "cost.maxContext")}{" "}
          <b>{planMaxContext == null ? "-" : planMaxContext.toLocaleString()}</b>
        </span>
        <span>
          {t(language, "cost.macsPerToken")} <b>{formatMacs(cost.macsPerToken)}</b>
        </span>
        <span>
          {t(language, "cost.macsPerForward")} <b>{formatMacs(cost.totalMacs)}</b>
        </span>
        {summary.macsSources.length > 0 && (
          <span className="cost-macs-sources" title={t(language, "cost.macsOriginTitle")}>
            {t(language, "cost.macsOrigin")}{" "}
            <b>{summary.macsSources.map((entry) => `${entry.label} ${entry.count}`).join(" · ")}</b>
          </span>
        )}
        {summary.valueSourceCounts && (
          <span className="cost-value-source" title={summary.valueSourceCounts.title}>
            {t(language, "cost.weightOrigin")} <b>{summary.valueSourceCounts.text}</b>
          </span>
        )}
        <span>
          {t(language, "cost.flopsPerForward")} <b>{formatMacs(cost.totalFlops)}</b>
        </span>
        <span data-bound={roofline?.bound || "unknown"}>
          Roofline <b>{summary.boundLabel}</b>
        </span>
        <span>
          {t(language, "cost.communication")} <b>{formatBytes(communication?.totalBytes)}</b>
          {communication?.numChunks > 1 ? (
            <small className="cost-chunk-comm">
              {" · "}
              {t(language, "cost.perChunkComm", {
                bytes: formatBytes(communication.perChunkBytes),
                chunks: communication.numChunks,
              })}
            </small>
          ) : null}
        </span>
        {summary.unknownComputeCount > 0 && (
          <span className="cost-coverage-warn">
            {t(language, "cost.costNotCovered")} <b>{summary.unknownComputeCount}</b>
          </span>
        )}
        <span className="cost-weight-source">
          <b className={cost.weightSource === "checkpoint" ? "fit" : ""}>
            {summary.weightSourceLabel}
          </b>
        </span>
      </div>

      {roofline && (rCompute != null || rMem != null || rComm != null) && (
        <div
          className="cost-roofline-bars"
          aria-label={english ? "Roofline time breakdown" : "Roofline 时间分解"}
        >
          {rooflineRows.map(([key, label, tval]) => (
            <div key={key} className={`crb-row${isBoundRow(key) ? " bound" : ""}`}>
              <span className="crb-lab">{label}</span>
              <span className="crb-bar">
                <span
                  className={`crb-fill crb-${key}`}
                  style={{ width: `${tval == null ? 0 : (tval / rMax) * 100}%` }}
                />
              </span>
              <span className="crb-val">{tval == null ? "-" : formatSeconds(tval)}</span>
            </div>
          ))}
        </div>
      )}

      <CostStagesCard
        language={language}
        english={english}
        text={text}
        mode={mode}
        activeFit={activeFit}
        planExecutable={planExecutable}
        projected={projected}
        stageRates={stageRates}
        domainBreakdown={domainBreakdown}
        stageRoofline={stageRoofline}
        pd={pd}
        pdTransferSecondsText={pdTransferSecondsText}
        deploymentFit={deploymentFit}
      />

      <div
        className="cost-confidence"
        data-confidence-runtime={accounting.evidence.unknownFields.length > 0 ? "unknown" : "not-validated"}
      >
        <span>
          <b>{english ? "Confidence" : "可信度"}</b>{" "}
          {cost.computeComplete
            ? (english ? "formula-complete" : "公式完整")
            : (english ? "formula-gaps" : "公式有缺项")}
        </span>
        <span>
          {cost.weightSource === "checkpoint" || structure.summary?.strategy?.includes("truth")
            ? (english ? "checkpoint-backed" : "checkpoint 支撑")
            : (english ? "config/graph-derived" : "config/图推导")}
        </span>
        <span>
          {accounting.evidence.unknownFields.length > 0
            ? (english ? "runtime-unknown" : "runtime-unknown")
            : (english ? "runtime not validated" : "runtime 未验证")}
        </span>
      </div>

      <div className="cost-assumptions">
        <span>
          {accounting.framework === "neutral"
            ? "neutral · config-faithful"
            : `${accounting.framework} · runtime profile`}
          {". "}
        </span>
        <span title={accounting.evidence.unknownFields.join(", ")}>
          {unknownFieldsText ? `${english ? "Unknown: " : "未知项："}${unknownFieldsText}。 ` : ""}
        </span>
        {chunkedNote}
        {weightNote}
        {text.theoretical}{" "}
        {roofline && t(language, "cost.rooflineTimes", { bound: boundLabel, times: rooflineTimes })}
        {roofline && roofline.bound === "unknown" && summary.missingCount > 0 && missingNote}
        {summary.unknownComputeCount > 0 && unknownComputeNote}
      </div>
    </>
  );
}

function metricRows({ cost, language, english, rCompute, rMem, rComm, pd }) {
  const memoryBreakdownRows = [
    [t(language, "cost.weights"), cost.memory.weightBytes],
    [t(language, "cost.buffers"), cost.memory.bufferBytes || 0],
    [t(language, "cost.kv"), cost.memory.kvBytes],
    [t(language, "cost.kdaState"), cost.memory.stateBytes],
    ...(cost.memory.speculativeStateBytes > 0
      ? [[t(language, "cost.speculativeScratch"), cost.memory.speculativeStateBytes]]
      : []),
  ];

  const kvOwners = [
    ["main", english ? "Main KV" : "主模型 KV"],
    ["draft", english ? "Draft KV" : "草稿 KV"],
    ["shared", english ? "Shared KV" : "共享 KV"],
    ["total", english ? "Total KV" : "总 KV"],
  ];

  const rooflineRows = [
    ["compute", english ? "Compute" : "算力", rCompute],
    ["memory", english ? "Memory" : "访存", rMem],
    ["comm", english ? "Comm" : "通信", rComm],
  ];

  const pdTransferSecondsText = pd?.transferSeconds != null
    ? ` · ≈${pd.transferSeconds >= 1
      ? `${pd.transferSeconds.toFixed(2)} s`
      : `${(pd.transferSeconds * 1000).toFixed(1)} ms`}`
    : "";
  return { memoryBreakdownRows, kvOwners, rooflineRows, pdTransferSecondsText };
}
