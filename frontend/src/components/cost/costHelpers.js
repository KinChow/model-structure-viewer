import { t } from "../../i18n/format.js";

export function buildCostText(language) {
  return {
    estimate: t(language, "cost.estimate"),
    disclaimer: t(language, "cost.disclaimer"),
    expand: t(language, "cost.expand"),
    collapse: t(language, "cost.collapse"),
    machine: t(language, "cost.machine"),
    gpu: t(language, "cost.gpu"),
    gpuNode: t(language, "cost.gpuNode"),
    unknownFlops: t(language, "cost.unknownFlops"),
    mode: t(language, "cost.mode"),
    centralized: t(language, "cost.centralized"),
    pd: t(language, "cost.pd"),
    node: t(language, "cost.node"),
    nodes: t(language, "cost.nodes"),
    fit: t(language, "cost.fit"),
    fitCard: t(language, "cost.fitCard"),
    needsGpus: (count) => t(language, "cost.needsGpus", { count }),
    memoryNoFit: t(language, "cost.memoryNoFit"),
    planValid: t(language, "cost.planValid"),
    planInvalid: t(language, "cost.planInvalid"),
    input: t(language, "cost.input"),
    context: t(language, "cost.context"),
    independent: t(language, "cost.independent"),
    theoretical: t(language, "cost.theoretical"),
    chunkedSummary: (total, peak, chunks, perChunk) => t(language, "cost.chunkedSummary", {
      total,
      peak,
      chunks,
      perChunk,
    }),
    analysis: t(language, "cost.analysis"),
    compare: t(language, "cost.compare"),
    off: t(language, "cost.off"),
    chipCompare: t(language, "cost.chipCompare"),
    planCompare: t(language, "cost.planCompare"),
    compareGpu: t(language, "cost.compareGpu"),
    compareTp: t(language, "cost.compareTp"),
    compareEp: t(language, "cost.compareEp"),
    compareAttention: t(language, "cost.compareAttention"),
    etaFlops: "ηF",
    etaHbm: "ηHBM",
    etaComm: "ηComm",
  };
}

export function resolveActiveFit({
  deploymentFit,
  planInvalid,
  requiredGpus,
  totalGpus,
  planFitsMemory,
  planFitsTopology,
}) {
  return deploymentFit?.active ?? {
    planValid: !planInvalid,
    requiredGpus,
    availableGpus: totalGpus,
    memoryFit: planFitsMemory ?? null,
    topologyFit: planFitsTopology,
    deploymentFit: !planInvalid && planFitsTopology ? (planFitsMemory ?? null) : false,
    reasons: [],
  };
}

export function statusForPhaseFit(phaseFit, text, language) {
  if (!phaseFit) return t(language, "cost.unknown");
  if (!phaseFit.planValid) return text.planInvalid;
  if (!phaseFit.topologyFit) return text.needsGpus(phaseFit.requiredGpus);
  if (phaseFit.memoryFit === false) return text.memoryNoFit;
  if (phaseFit.memoryFit == null) return t(language, "cost.unknown");
  return text.planValid;
}

export function deploymentFitLabel(value, language) {
  if (value == null) return t(language, "cost.unknown");
  return value ? t(language, "cost.fitDeployed") : t(language, "cost.notFit");
}

export function deploymentClass(value) {
  return value === true ? "fit" : value === false ? "no-fit" : "unknown";
}

export function pdPhaseVerdict(phaseFit, text, language) {
  if (!phaseFit) return t(language, "cost.unknown");
  const label = deploymentFitLabel(phaseFit.deploymentFit, language);
  if (phaseFit.deploymentFit === false) {
    return `${label} (${statusForPhaseFit(phaseFit, text, language)})`;
  }
  return label;
}
