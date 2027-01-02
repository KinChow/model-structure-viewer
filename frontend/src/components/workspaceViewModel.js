import { t as translate } from "../i18n/format.js";
import { peakCardVramForStages } from "../cost/parallel.js";
import { buildAnalysisScenario, deriveComparisonScenario } from "../cost/scenario.js";

function phaseFitText(value, labels) {
  if (value == null) return labels.unknown;
  return value ? labels.fit : labels.notFit;
}

/**
 * Derive workspace-level deployment fit status, display label, and CSS class
 * from cost, active chip, deployment fit verdict, and roofline results.
 */
export function buildWorkspaceFitView({
  cost,
  activeChip,
  deploymentFit,
  roofline,
  projected,
  peakCardVram,
  requiredGpus,
  totalGpus,
  activeMode,
  language = "zh",
}) {
  const labels = language === "en"
    ? { fit: "fit", notFit: "not fit", unknown: "unknown" }
    : { fit: "已适配", notFit: "不适配", unknown: "未知" };

  if (!cost || cost.forwardSupported === false || !cost.memory || !activeChip || !deploymentFit) {
    return {
      costFitStatus: null,
      fitLabel: null,
      fitClass: "unknown",
    };
  }

  const overallFit = deploymentFit.overall?.deploymentFit;
  const phaseFits = activeMode === "pd"
    ? {
        prefill: deploymentFit.prefill?.deploymentFit ?? null,
        decode: deploymentFit.decode?.deploymentFit ?? null,
      }
    : null;

  const resolvedPeakCardVram = peakCardVram !== undefined
    ? peakCardVram
    : (projected?.ok ? peakCardVramForStages(projected.stages) : null);

  const costFitStatus = {
    fit: overallFit === true,
    known: overallFit != null,
    phaseFits,
    peakCardVram: resolvedPeakCardVram,
    totalVram: cost.memory.totalBytes,
    capacity: activeChip.memory_bytes,
    boundCategoryLabel: translate(language, `cost.boundCategory.${roofline?.bound || "unknown"}`),
    requiredGpus,
    totalGpus,
  };

  let fitLabel;
  let fitClass;
  if (activeMode === "pd" && phaseFits) {
    fitLabel = `P ${phaseFitText(phaseFits.prefill, labels)} · D ${phaseFitText(phaseFits.decode, labels)}`;
    if (phaseFits.prefill === false || phaseFits.decode === false) fitClass = "no-fit";
    else if (phaseFits.prefill === true && phaseFits.decode === true) fitClass = "fit";
    else fitClass = "unknown";
  } else {
    fitLabel = costFitStatus.known ? (costFitStatus.fit ? labels.fit : labels.notFit) : labels.unknown;
    fitClass = costFitStatus.fit ? "fit" : costFitStatus.known ? "no-fit" : "unknown";
  }

  return { costFitStatus, fitLabel, fitClass };
}

/**
 * Format the deployment summary text shown in the cost toggle bar.
 */
export function buildDeploymentSummaryText({
  activeMode,
  activeMachineName,
  activeNodes,
  activePhase,
  activeGpusPerNode,
  requiredGpus,
  lensPhase,
  language = "zh",
}) {
  const machineName = activeMachineName || "GPU";
  if (activeMode === "pd") {
    const prefillNodes = activeNodes?.prefill || 1;
    const decodeNodes = activeNodes?.decode || 1;
    const effectivePhase = lensPhase || activePhase || "prefill";
    return `PD · ${machineName} · P ${prefillNodes}×${activeGpusPerNode} GPU · `
      + `D ${decodeNodes}×${activeGpusPerNode} GPU · ${effectivePhase}`;
  }
  const activeNodeCount = activeNodes?.[activeMode === "pd" ? activePhase : "centralized"] || 1;
  const usingText = language === "en" ? "using" : "使用";
  return `${machineName} · ${activeNodeCount}×${activeGpusPerNode} GPU · ${usingText} ${requiredGpus} GPU`;
}

/**
 * Build the options object passed into buildNodeLens, normalizing UI units
 * (GB/s -> bytes/s, microseconds -> seconds) and chunked flags.
 */
export function buildNodeLensOptions(params = {}) {
  return buildAnalysisScenario(params);
}

/**
 * Derive compare-pane buildNodeLens options from the shared primary options so
 * both canvases always evaluate under identical workload and link assumptions.
 */
export function buildCompareNodeLensOptions(baseOptions, compareScenario, { basePlan, baseLensResult } = {}) {
  return deriveComparisonScenario(baseOptions, {
    plan: compareScenario?.plan,
    basePlan,
    baseLensResult,
  });
}

/**
 * Format a diagram pane / exported SVG scenario label with chip, parallelism,
 * intra-node bandwidth, and explicit hypothetical/infeasible GPU notice.
 */
export function buildScenarioPaneLabel(prefix, scenario, { language = "zh", lensResult = null } = {}) {
  if (!scenario) return prefix;
  const { chip, plan } = scenario;
  const bandwidth = chip?.interconnect?.intra_node?.bandwidth;
  const linkText = Number.isFinite(bandwidth)
    ? `${bandwidth / 1e9} GB/s`
    : (language === "en" ? "link unknown" : "链路未知");
  const base = `${prefix} · ${chip?.name || (language === "en" ? "unknown GPU" : "未知芯片")} · TP ${plan.tp} / EP ${plan.ep} / Attention ${String(plan.attnMode).toUpperCase()} · ${linkText}`;
  if (lensResult?.ok && lensResult.planExecutable === false) {
    const req = lensResult.requiredGpus;
    const avail = lensResult.availableGpus;
    const note = language === "en"
      ? (lensResult.topologyFit === false && req != null && avail != null
        ? `Hypothetical: needs ${req} GPUs (${avail} available)`
        : "Hypothetical: not executable")
      : (lensResult.topologyFit === false && req != null && avail != null
        ? `假设参考：需 ${req} 卡（当前 ${avail} 卡）`
        : "假设参考：不可执行");
    return `${base} · ${note}`;
  }
  return base;
}

/**
 * Build the definition-list rows displayed in ModelSummaryPanel.
 */
export function buildModelSummaryRows({
  summary = {},
  sourceLabel,
  status,
  parameterTotal,
  language = "zh",
}) {
  const english = language === "en";
  const paramValue = parameterTotal?.value != null
    ? `${(parameterTotal.value / 1e9).toFixed(2)}B${parameterTotal.derived ? " · derived" : ""}`
    : "-";

  return [
    [english ? "Architecture" : "架构", summary.architecture],
    [
      english ? "Gallery profile" : "图库对照",
      summary.gallery_alignment?.attention_mix || summary.gallery_alignment?.decoder_type,
    ],
    [english ? "Parameters" : "参数量", paramValue],
    [english ? "Layers" : "层数", summary.text_layers],
    ["Hidden Size", summary.hidden_size],
    ["Experts", summary.num_local_experts ?? summary.n_routed_experts],
    ["Context", summary.max_position_embeddings],
    [english ? "Source" : "来源", sourceLabel],
    [english ? "Status" : "状态", status?.label],
  ];
}
