import { useMemo, useState } from "react";
import { bytesPerDtype } from "../cost/memory.js";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import { DEFAULT_COMPARE_PLAN, DEFAULT_LOADS, DEFAULT_NODES, DEFAULT_PLAN } from "../cost/defaults.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { chipRates } from "../cost/chips/rates.js";
import { costByFormulaGroup, costSummaryModel, etaDisclosureModel } from "../cost/ui.js";
import { buildCostText, resolveActiveFit } from "./cost/costHelpers.js";
import CostDeploymentBanner from "./cost/CostDeploymentBanner.jsx";
import CostConfigPanel from "./cost/CostConfigPanel.jsx";
import CostMetricsSection from "./cost/CostMetricsSection.jsx";

export default function CostSummary({
  structure,
  chips = PUBLIC_CHIPS,
  onAddChip,
  language = "zh",
  analysis,
  visible,
  lenses: controlledLenses,
  onLensesChange,
  phase: controlledPhase,
  onPhaseChange,
  mode: controlledMode,
  onModeChange,
  plans: controlledPlans,
  onPlansChange,
  nodes: controlledNodes,
  onNodesChange,
  gpusPerNode: controlledGpusPerNode,
  onGpusPerNodeChange,
  machineId: controlledMachineId,
  onMachineIdChange,
  loads: controlledLoads,
  onLoadsChange,
  comparisonMode = "off",
  onComparisonModeChange,
  compareChipId = "",
  onCompareChipIdChange,
  comparePlan = DEFAULT_COMPARE_PLAN,
  onComparePlanChange,
  efficiency = DEFAULT_EFFICIENCY,
  onEfficiencyChange,
  frameworkProfile = "neutral",
  deploymentRecommendation,
  deploymentManual = false,
  onResetDeployment,
}) {
  const english = language === "en";
  const text = buildCostText(language);

  // 集中式只有一个部署工作点；即使用户刚从 PD 的 Decode 切回来，
  // 这里也回到 Prefill，避免 Chunk Prefill 控件被错误隐藏。
  const mode = controlledMode ?? "centralized";
  const phase = mode === "centralized" ? "prefill" : (controlledPhase ?? "prefill");
  const lenses = controlledLenses || new Set(["vram"]);
  const machineId = controlledMachineId ?? chips[0]?.id ?? "";
  const nodes = controlledNodes || DEFAULT_NODES;
  const gpusPerNode = controlledGpusPerNode ?? 8;
  const loads = controlledLoads || DEFAULT_LOADS;
  const plans = controlledPlans || { prefill: DEFAULT_PLAN, decode: DEFAULT_PLAN };

  const [expanded, setExpanded] = useState(false);
  const [openConfigSections, setOpenConfigSections] = useState({
    machine: true,
    mode: true,
    parallelism: true,
    analysis: true,
    assumptions: false,
  });

  const toggleConfigSection = (section) => {
    setOpenConfigSections((current) => ({ ...current, [section]: !current[section] }));
  };

  const {
    config,
    plan,
    load,
    cost,
    projected,
    communication,
    roofline,
    pd,
    deploymentFit,
    stageRoofline,
    currentNodes,
    requiredGpus,
    totalGpus,
    planFitsTopology,
    planInvalid,
    planFitsMemory,
    maxContext,
    assumptions,
  } = analysis;

  const hasSubByteKv = useMemo(
    () => visible && structure?.graph?.nodes.some((node) => {
      const dtype = node.attributes?.cache_kv_dtype;
      return dtype && bytesPerDtype(dtype, 2) < 1;
    }),
    [visible, structure?.graph],
  );

  const machine = chips.find((chip) => chip.id === machineId) || chips[0];
  const stageRates = useMemo(
    () => (visible && machine ? chipRates(machine, { dtype: "bf16", efficiency }) : null),
    [visible, machine, efficiency],
  );
  const summary = useMemo(
    () => (visible ? costSummaryModel(cost, roofline, { english }) : null),
    [visible, cost, roofline, english],
  );
  const domainBreakdown = useMemo(
    () => (visible ? costByFormulaGroup(cost) : []),
    [visible, cost],
  );

  if (!visible || !cost || !machine) return null;

  const accounting = cost.memory.accounting;
  const available = machine.memory_bytes || 0;
  const etaNote = etaDisclosureModel({ english });
  const activeFit = resolveActiveFit({
    deploymentFit,
    planInvalid,
    requiredGpus,
    totalGpus,
    planFitsMemory,
    planFitsTopology,
  });

  const updateLoad = (key, value) => onLoadsChange?.({ ...loads, [phase]: { ...loads[phase], [key]: value } });
  const toggleLens = (name) => {
    const next = new Set(lenses);
    if (name === "none") next.clear();
    else if (next.has(name)) next.delete(name);
    else next.add(name);
    onLensesChange?.(next);
  };

  return (
    <section
      className="cost-summary cost-summary-modern"
      aria-label={text.estimate}
      data-framework={accounting.framework}
    >
      <div className="cost-summary-header">
        <div>
          <b>{text.estimate}</b>
          <span className="cost-disclaimer">{text.disclaimer}</span>
        </div>
        <button
          className="cost-expand-button"
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? text.collapse : text.expand}
        </button>
      </div>

      <CostDeploymentBanner
        language={language}
        english={english}
        text={text}
        lenses={lenses}
        onToggleLens={toggleLens}
        machine={machine}
        currentNodes={currentNodes}
        totalGpus={totalGpus}
        requiredGpus={requiredGpus}
        activeFit={activeFit}
        mode={mode}
        nodes={nodes}
        gpusPerNode={gpusPerNode}
        plans={plans}
        deploymentFit={deploymentFit}
        projected={projected}
        pd={pd}
        hasSubByteKv={hasSubByteKv}
      />

      {expanded && (
        <CostConfigPanel
          openConfigSections={openConfigSections}
          onToggleSection={toggleConfigSection}
          language={language}
          english={english}
          text={text}
          structure={structure}
          machine={machine}
          changeMachine={(next) => onMachineIdChange?.(next)}
          chips={chips}
          onAddChip={onAddChip}
          mode={mode}
          changeMode={(next) => onModeChange?.(next)}
          phase={phase}
          changePhase={(next) => onPhaseChange?.(next)}
          load={load}
          updateLoad={updateLoad}
          nodes={nodes}
          updateNodes={(next) => onNodesChange?.(next)}
          gpusPerNode={gpusPerNode}
          updateGpusPerNode={(next) => onGpusPerNodeChange?.(next)}
          plans={plans}
          updatePlan={(next) => onPlansChange?.(next)}
          plan={plan}
          currentNodes={currentNodes}
          requiredGpus={requiredGpus}
          totalGpus={totalGpus}
          frameworkProfile={frameworkProfile}
          config={config}
          deploymentRecommendation={deploymentRecommendation}
          deploymentManual={deploymentManual}
          onResetDeployment={onResetDeployment}
          comparisonMode={comparisonMode}
          onComparisonModeChange={onComparisonModeChange}
          compareChipId={compareChipId}
          onCompareChipIdChange={onCompareChipIdChange}
          comparePlan={comparePlan}
          onComparePlanChange={onComparePlanChange}
          efficiency={efficiency}
          onEfficiencyChange={onEfficiencyChange}
          etaNote={etaNote}
          assumptions={assumptions}
        />
      )}

      <CostMetricsSection
        structure={structure}
        language={language}
        english={english}
        text={text}
        mode={mode}
        phase={phase}
        load={load}
        cost={cost}
        accounting={accounting}
        available={available}
        activeFit={activeFit}
        maxContext={maxContext}
        projected={projected}
        communication={communication}
        roofline={roofline}
        pd={pd}
        deploymentFit={deploymentFit}
        stageRates={stageRates}
        summary={summary}
        domainBreakdown={domainBreakdown}
        stageRoofline={stageRoofline}
      />
    </section>
  );
}
