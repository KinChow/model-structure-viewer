import { maxContextForStages } from "../../cost/parallel.js";
import { formatBytes, formatMacs, formatRate, formatSeconds } from "../../formatters.js";
import { t } from "../../i18n/format.js";
import { deploymentClass, deploymentFitLabel, pdPhaseVerdict } from "./costHelpers.js";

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
  const draftWeight = accounting?.draft.weightBytes || 0;
  const draftKvBytes = cost?.memory.draftKvBytes || 0;
  const planMaxContext = projected?.ok
    ? maxContextForStages(projected.stages, { capacityBytes: available, sequence: load.sequence })
    : null;
  const vramScale = Math.max(cost.memory.totalBytes || 0, available || 0) * 1.02 || 1;
  const vpct = (bytes) => `${Math.max(0, ((bytes || 0) / vramScale) * 100)}%`;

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
      {(draftWeight > 0 || draftKvBytes > 0) && (
        <div className="cost-breakdown cost-rollup">
          {[
            [t(language, "cost.mainModel"), accounting.main.vramBytes],
            [t(language, "cost.draftModel"), accounting.draft.vramBytes],
            [english ? "Shared pools" : "共享池", accounting.shared.vramBytes],
            [t(language, "cost.grandTotal"), accounting.total.vramBytes],
          ].map(([label, value]) => (
            <span key={label} data-bytes={value}>
              <b>{label}</b>
              {formatBytes(value)}
            </span>
          ))}
        </div>
      )}

      <div className="cost-vram-bar">
        <div className={`cvb-track${(cost.memory.totalBytes || 0) > available && available > 0 ? " over" : ""}`}>
          <span className="cvb-seg cvb-weights" style={{ width: vpct(cost.memory.weightBytes) }} />
          <span className="cvb-seg cvb-kv" style={{ width: vpct(cost.memory.kvBytes) }} />
          <span className="cvb-seg cvb-state" style={{ width: vpct(cost.memory.stateBytes) }} />
          <span className="cvb-seg cvb-buffers" style={{ width: vpct(cost.memory.bufferBytes || 0) }} />
          {available > 0 && (
            <span
              className="cvb-cap"
              style={{ left: `${Math.min(100, (available / vramScale) * 100)}%` }}
            />
          )}
        </div>
        <div className="cvb-legend">
          <span>
            <i className="cvb-dot cvb-weights" />
            {t(language, "cost.weights")} {formatBytes(cost.memory.weightBytes)}
          </span>
          <span>
            <i className="cvb-dot cvb-kv" />
            {t(language, "cost.kv")} {formatBytes(cost.memory.kvBytes)}
          </span>
          <span>
            <i className="cvb-dot cvb-buffers" />
            {english ? "Runtime/act" : "运行时/激活"}{" "}
            {formatBytes((cost.memory.bufferBytes || 0) + (cost.memory.stateBytes || 0))}
          </span>
          {available > 0 && (
            <span className="cvb-cap-legend">
              ▏ {english ? "Card" : "单卡容量"} {formatBytes(available)}
            </span>
          )}
        </div>
      </div>

      <div className="cost-breakdown">
        {memoryBreakdownRows.map(([label, value]) => (
          <span key={label} data-bytes={value}>
            <b>{label}</b>
            {formatBytes(value)}
          </span>
        ))}
      </div>

      <div className="cost-breakdown cost-kv-ownership">
        {kvOwners.map(([owner, label]) => (
          <span key={owner} data-owner={owner} data-bytes={accounting[owner].kvBytes}>
            <b>{label}</b>
            {formatBytes(accounting[owner].kvBytes)}
          </span>
        ))}
      </div>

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

      {projected?.ok && (
        <div className="cost-stages">
          {stageRates && projected.stages.map((stage) => (
            <span key={stage.stage}>
              {t(language, "cost.stageLine", {
                stage: stage.stage,
                weights: formatBytes(stage.weightBytes),
                kv: formatBytes(stage.kvBytes),
                state: formatBytes(stage.stateBytes || 0),
                scratch: stage.speculativeStateBytes > 0
                  ? ` · ${t(language, "cost.speculativeScratch")} ${formatBytes(stage.speculativeStateBytes)}`
                  : "",
                hbm: formatSeconds(stage.totalBytes / stageRates.bytesPerSecond),
              })}
            </span>
          ))}
        </div>
      )}

      {domainBreakdown.length > 0 && (
        <div className="cost-domain-breakdown" aria-label={t(language, "cost.byDomain")}>
          <span className="cost-domain-label">{t(language, "cost.byDomain")}</span>
          {domainBreakdown.map((entry) => (
            <span key={entry.group} className="cost-domain-item" data-group={entry.group}>
              {t(language, `cost.domain.${entry.group}`)}{" "}
              <b>{(entry.pct * 100).toFixed(entry.pct >= 0.1 ? 0 : 1)}%</b>
            </span>
          ))}
        </div>
      )}

      {stageRoofline.length > 0 && (
        <div
          className="cost-stage-roofline"
          aria-label={t(language, "cost.stageRoofline")}
          title={t(language, "cost.stageRooflineHelp")}
        >
          <span className="cost-domain-label">{t(language, "cost.stageRoofline")}</span>
          {stageRoofline.map((entry) => (
            <span key={entry.group} className="cost-domain-item" data-group={entry.group}>
              {t(language, `cost.domain.${entry.group}`)}{" "}
              <b>
                {entry.seconds != null ? formatSeconds(entry.seconds) : t(language, "cost.unknown")}
              </b>
              {entry.bound !== "unknown" ? ` · ${entry.bound}` : ""}
            </span>
          ))}
        </div>
      )}

      {mode === "pd" && pd?.ok && (
        <div className="pd-summary-modern">
          <b>{t(language, "cost.pdTransfer")}</b>
          <span>
            {formatBytes(pd.aggregateBytes)} total ·{" "}
            {formatBytes(pd.perDecodeRankBytes + (pd.perDecodeRankStateBytes || 0))} / Decode rank
          </span>
          <span>
            {t(language, pd.linkSourceCode)}
            {pd.linkBandwidth ? ` · ${formatRate(pd.linkBandwidth)}` : ""}
            {pdTransferSecondsText}
          </span>
          <span>
            Prefill {t(language, "cost.deploymentFit")}{" "}
            <b className={deploymentClass(deploymentFit?.prefill?.deploymentFit)}>
              {pdPhaseVerdict(deploymentFit?.prefill, text, language)}
            </b>
            {" · Decode "}
            {t(language, "cost.deploymentFit")}{" "}
            <b className={deploymentClass(deploymentFit?.decode?.deploymentFit)}>
              {pdPhaseVerdict(deploymentFit?.decode, text, language)}
            </b>
          </span>
        </div>
      )}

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
