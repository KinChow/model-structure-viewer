import { divNullable } from "../../cost/nullable.js";
import { formatBytes, formatRate, formatSeconds } from "../../formatters.js";
import { formatIssues, t } from "../../i18n/format.js";
import { deploymentClass, pdPhaseVerdict } from "./costHelpers.js";

/**
 * Per-stage VRAM/HBM breakdown (with hypothetical sharding notice when not executable),
 * MACs by domain, per-stage roofline, and PD transfer summary.
 */
export default function CostStagesCard({
  language,
  english,
  text,
  mode,
  activeFit,
  planExecutable,
  projected,
  stageRates,
  domainBreakdown,
  stageRoofline,
  pd,
  pdTransferSecondsText,
  deploymentFit,
}) {
  return (
    <>
      {projected?.ok && !planExecutable && (
        <div className="cost-plan-error" role="status" data-plan-infeasible="true">
          {activeFit?.planValid === false
            ? t(language, "cost.planInfeasibleNotice", {
              errors: formatIssues(language, activeFit?.errors?.length ? activeFit.errors : [{ code: "cost.planInvalid" }]),
            })
            : t(language, "cost.topologyInfeasibleNotice", {
              available: activeFit?.availableGpus ?? 0,
              required: activeFit?.requiredGpus ?? 0,
            })}
        </div>
      )}

      {projected?.ok && (
        <div
          className={`cost-stages${!planExecutable ? " is-hypothetical" : ""}`}
          data-hypothetical={!planExecutable ? "true" : "false"}
        >
          {!planExecutable && (
            <span className="cost-stages-hypothetical-badge">
              {t(language, "cost.hypotheticalStages")}
            </span>
          )}
          {stageRates && projected.stages.map((stage) => (
            <span
              key={stage.stage}
              title={english
                ? "HBM time is a lower bound to scan this stage's full resident memory (distinct from single-forward bytes moved)."
                : "HBM 时间为扫描该阶段全部驻留字节的带宽下界（区别于单次前向读取字节）。"}
            >
              {t(language, "cost.stageLine", {
                stage: stage.stage,
                weights: stage.weightWorstBytes != null && stage.weightWorstBytes !== stage.weightBytes
                  ? `${formatBytes(stage.weightBytes)} (${english ? "avg" : "均"} / ${english ? "peak" : "最重卡"} ${formatBytes(stage.weightWorstBytes)})`
                  : formatBytes(stage.weightBytes),
                kv: formatBytes(stage.kvBytes),
                state: formatBytes(stage.stateBytes),
                scratch: stage.speculativeStateBytes > 0
                  ? ` · ${t(language, "cost.speculativeScratch")} ${formatBytes(stage.speculativeStateBytes)}`
                  : "",
                hbm: (() => {
                  const scanSeconds = divNullable(stage.totalBytes, stageRates.bytesPerSecond);
                  return scanSeconds == null ? t(language, "cost.unknown") : formatSeconds(scanSeconds);
                })(),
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
            {formatBytes(
              pd.peakDecodeRankTotalBytes
              ?? (pd.perDecodeRankBytes == null ? null : pd.perDecodeRankBytes + (pd.perDecodeRankStateBytes || 0)),
            )}{" "}
            {t(language, "cost.pdPeakRank")}
            {pd.stages?.length > 1 && pd.bottleneckStage != null
              ? ` (${t(language, "cost.pdBottleneckStage", { stage: pd.bottleneckStage })})`
              : ""}
            {" · "}
            {t(language, "cost.pdRanks", { count: pd.decodeRanks })}
            {pd.layoutRepackRequired ? ` · ${t(language, "cost.pdRepackRequired")}` : ""}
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
    </>
  );
}
