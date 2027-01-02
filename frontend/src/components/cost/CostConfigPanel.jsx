import { t } from "../../i18n/format.js";
import { ConfigSection, MachineSection, PlanFields, TopologyGrid } from "./CostConfigSections.jsx";
import { AnalysisSection, AssumptionsSection, ModeSection } from "./CostAdvancedSections.jsx";

/**
 * Collapsible configuration drawer inside CostSummary: machine, mode/load,
 * parallelism & topology grid, comparison/efficiency, and cost assumptions.
 */
export default function CostConfigPanel({
  openConfigSections,
  onToggleSection,
  language,
  english,
  text,
  structure,
  machine,
  changeMachine,
  chips,
  onAddChip,
  mode,
  changeMode,
  phase,
  changePhase,
  load,
  updateLoad,
  nodes,
  updateNodes,
  gpusPerNode,
  updateGpusPerNode,
  plans,
  updatePlan,
  plan,
  currentNodes,
  requiredGpus,
  totalGpus,
  frameworkProfile,
  config,
  deploymentRecommendation,
  deploymentManual,
  onResetDeployment,
  comparisonMode,
  onComparisonModeChange,
  compareChipId,
  onCompareChipIdChange,
  comparePlan,
  onComparePlanChange,
  efficiency,
  onEfficiencyChange,
  etaNote,
  assumptions,
}) {
  const defaultNoteKey = deploymentRecommendation?.fit == null
    ? "cost.parallelDefaultUnknown"
    : deploymentRecommendation.fit === false
      ? "cost.parallelDefaultNoFit"
      : "cost.parallelDefault";
  const parallelismSummary = `TP${plans[phase].tp} · PP${plans[phase].pp ?? 1} · `
    + `EP${plans[phase].ep} · DP${plans[phase].dp ?? 1}`;
  const analysisSummary = `${comparisonMode === "off"
    ? text.off
    : comparisonMode === "chip"
      ? text.chipCompare
      : text.planCompare} · ηF ${efficiency.flops}`;
  const assumptionsSummary = `KV ${assumptions.kvElementBytes} B/elem`
    + `${assumptions.interNode ? " · inter-node" : ""}`;
  const fusionChecked = (
    plans[phase].enforceSharedExpertsFusion
    ?? plans[phase].enforce_shared_experts_fusion
    ?? false
  ) === true;

  return (
    <div className="cost-config-modern">
      <ConfigSection
        id="machine"
        open={openConfigSections.machine}
        onToggle={() => onToggleSection("machine")}
        summary={`${machine?.name || "GPU"} · ${gpusPerNode} GPU/node`}
        title={text.machine}
      >
        <MachineSection
          text={text}
          machine={machine}
          changeMachine={changeMachine}
          chips={chips}
          language={language}
          onAddChip={onAddChip}
          mode={mode}
          nodes={nodes}
          updateNodes={updateNodes}
          gpusPerNode={gpusPerNode}
          updateGpusPerNode={updateGpusPerNode}
        />
      </ConfigSection>

      <ConfigSection
        id="mode"
        open={openConfigSections.mode}
        onToggle={() => onToggleSection("mode")}
        summary={`${mode === "pd" ? "PD" : text.centralized} · seq ${load.sequence} · batch ${load.batch}`}
        title={text.mode}
      >
        <ModeSection
          mode={mode}
          changeMode={changeMode}
          text={text}
          phase={phase}
          changePhase={changePhase}
          load={load}
          updateLoad={updateLoad}
          language={language}
          structure={structure}
          nodes={nodes}
          updateNodes={updateNodes}
        />
      </ConfigSection>

      <ConfigSection
        id="parallelism"
        open={openConfigSections.parallelism}
        onToggle={() => onToggleSection("parallelism")}
        summary={parallelismSummary}
        title={`${t(language, "cost.parallelism")}${mode === "pd" ? ` · ${phase}` : ""}`}
      >
        {deploymentRecommendation && (
          <div
            className="cost-default-deployment"
            data-mode={deploymentManual ? "manual" : "auto"}
            data-cards={deploymentRecommendation.cards}
            data-fit={String(deploymentRecommendation.fit)}
          >
            <p className="cost-config-note" data-testid="parallel-default-note">
              {t(language, defaultNoteKey, { cards: deploymentRecommendation.cards })}
            </p>
            <p className="cost-config-note">{t(language, "cost.parallelDefaultBasis")}</p>
            <p className="cost-config-note">
              {t(language, deploymentManual ? "cost.parallelManual" : "cost.parallelAuto")}
            </p>
            {deploymentManual && onResetDeployment && (
              <button type="button" onClick={onResetDeployment}>
                {t(language, "cost.restoreDefault")}
              </button>
            )}
          </div>
        )}
        <PlanFields
          plan={plans[phase]}
          english={english}
          onChange={(next) => updatePlan({ ...plans, [phase]: next })}
        />
        <TopologyGrid
          nodes={currentNodes}
          gpusPerNode={gpusPerNode}
          tp={plan.tp}
          required={requiredGpus}
          total={totalGpus}
          english={english}
        />
        {frameworkProfile === "sglang" && config.sharedExperts > 0 && (
          <label className="cost-check">
            <input
              type="checkbox"
              checked={fusionChecked}
              onChange={(event) => updatePlan({
                ...plans,
                [phase]: { ...plans[phase], enforceSharedExpertsFusion: event.target.checked },
              })}
            />
            {english ? "Shared-expert fusion (opt-in)" : "共享专家融合（显式启用）"}
          </label>
        )}
      </ConfigSection>

      <ConfigSection
        id="analysis"
        open={openConfigSections.analysis}
        onToggle={() => onToggleSection("analysis")}
        summary={analysisSummary}
        title={text.analysis}
      >
        <AnalysisSection
          text={text}
          comparisonMode={comparisonMode}
          onComparisonModeChange={onComparisonModeChange}
          compareChipId={compareChipId}
          onCompareChipIdChange={onCompareChipIdChange}
          chips={chips}
          comparePlan={comparePlan}
          onComparePlanChange={onComparePlanChange}
          efficiency={efficiency}
          onEfficiencyChange={onEfficiencyChange}
          etaNote={etaNote}
        />
      </ConfigSection>

      <ConfigSection
        id="assumptions"
        open={openConfigSections.assumptions}
        onToggle={() => onToggleSection("assumptions")}
        summary={assumptionsSummary}
        title={t(language, "cost.assumptions")}
      >
        <AssumptionsSection
          language={language}
          frameworkProfile={frameworkProfile}
          {...assumptions}
        />
      </ConfigSection>
    </div>
  );
}
