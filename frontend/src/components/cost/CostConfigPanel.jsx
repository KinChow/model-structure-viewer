import ManualChipForm from "../ManualChipForm.jsx";
import NumberInput from "../NumberInput.jsx";
import { formatBytes, formatMacs } from "../../formatters.js";
import { t } from "../../i18n/format.js";

const FLOPS_ORDER = ["fp32", "fp16", "bf16", "fp8", "int8"];

function formatPeakFlops(peakFlops, unknownLabel) {
  const values = FLOPS_ORDER
    .filter((dtype) => Number.isFinite(peakFlops?.[dtype]) && peakFlops[dtype] > 0)
    .map((dtype) => `${dtype.toUpperCase()} ${formatMacs(peakFlops[dtype])}`);
  return values.join(" · ") || unknownLabel;
}

function formatHardware(hardware, sfuOps) {
  if (!hardware) return "";
  const values = [
    hardware.architecture,
    hardware.memory_type,
    Number.isFinite(hardware.sm_count) ? `${hardware.sm_count} SM` : null,
    Number.isFinite(hardware.cuda_cores) ? `${hardware.cuda_cores.toLocaleString("en-US")} CUDA` : null,
    Number.isFinite(hardware.tensor_cores) ? `${hardware.tensor_cores.toLocaleString("en-US")} Tensor` : null,
    Number.isFinite(sfuOps) ? `SFU ${formatMacs(sfuOps)}` : null,
    Number.isFinite(hardware.tdp_watts) ? `TDP ${hardware.tdp_watts}W` : null,
  ].filter(Boolean);
  return values.join(" · ");
}

function ConfigSection({ id, title, summary, open, onToggle, children }) {
  return (
    <section className={`cost-config-section${open ? " is-open" : ""}`} data-section={id}>
      <button
        type="button"
        className="cost-config-section-toggle"
        aria-expanded={open}
        onClick={onToggle}
      >
        <span className="cost-config-section-title">{title}</span>
        {!open && summary ? <span className="cost-config-section-summary">{summary}</span> : null}
        <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      <div className="cost-config-section-body" hidden={!open}>
        {children}
      </div>
    </section>
  );
}

function TopologyGrid({ nodes, gpusPerNode, tp, required, total, english }) {
  if (!(nodes > 0) || !(gpusPerNode > 0)) return null;
  const over = required > total;
  if (total > 64 || nodes > 8 || gpusPerNode > 16) {
    return (
      <div className={`cost-topo compact${over ? " over" : ""}`}>
        <span>
          {english ? "Topology" : "拓扑"}: {nodes} × {gpusPerNode} GPU = {total} ·{" "}
          {english ? `using ${required}` : `用 ${required} 卡`}
        </span>
        {over && (
          <span className="topo-warn-inline">
            {english ? "needs more GPUs" : "卡数不足"}
          </span>
        )}
      </div>
    );
  }

  const rows = [];
  let idx = 0;
  for (let n = 0; n < nodes; n += 1) {
    const cells = [];
    for (let g = 0; g < gpusPerNode; g += 1) {
      const used = idx < required;
      const grp = used ? Math.floor(idx / Math.max(tp, 1)) % 2 : 0;
      cells.push(
        <span key={g} className={`topo-gpu${used ? ` used tp${grp}` : ""}`}>
          {used ? idx : "·"}
        </span>,
      );
      idx += 1;
    }
    rows.push(
      <div key={n} className="topo-node">
        <span className="topo-nlab">N{n}</span>
        <span className="topo-gpus">{cells}</span>
      </div>,
    );
  }

  return (
    <div className={`cost-topo${over ? " over" : ""}`}>
      <div className="topo-cap">
        <span>{english ? "Topology (node × GPU)" : "拓扑映射（节点 × 卡）"}</span>
        <span>{english ? `using ${required} / ${total}` : `用 ${required} / ${total} 卡`}</span>
      </div>
      <div className="topo-nodes">{rows}</div>
      {over && (
        <div className="topo-warn">
          {english
            ? "Plan needs more GPUs than the topology provides — raise nodes/GPU-per-node or lower TP×PP×DP."
            : "并行所需卡数超过当前拓扑：增加节点/单节点 GPU，或降低 TP×PP×DP。"}
        </div>
      )}
    </div>
  );
}

function PlanFields({ plan, onChange, english }) {
  const setField = (key, value) => onChange({ ...plan, [key]: value });
  // P6（协议 Q9）：moe_tp/moe_ep/vocab_parallel 进 UI —— 协议层早已支持并有
  // 校验，但没有用户入口（sharding_matrix §四"一处不落即死功能"的第四处）。
  // world_size 是派生量（tp×pp×dp），只读显示。
  // 数字输入采用 draft + commit-on-blur：编辑期可清空/中间态，失焦或回车再夹到最小值 1。
  const worldSize = (plan.tp ?? 1) * (plan.pp ?? 1) * (plan.dp ?? 1);
  const worldSizeTitle = english
    ? "Total distributed processes (ranks): TP × PP × DP. EP is not multiplied again."
    : "分布式进程总数（ranks）：TP × PP × DP；EP 不重复相乘。";

  return (
    <div className="cost-plan-fields">
      <label>
        TP
        <NumberInput min={1} fallback={1} value={plan.tp} onCommit={(value) => setField("tp", value)} />
      </label>
      <label>
        PP
        <NumberInput min={1} fallback={1} value={plan.pp} onCommit={(value) => setField("pp", value)} />
      </label>
      <label>
        EP
        <NumberInput min={1} fallback={1} value={plan.ep} onCommit={(value) => setField("ep", value)} />
      </label>
      <label>
        DP
        <NumberInput min={1} fallback={1} value={plan.dp} onCommit={(value) => setField("dp", value)} />
      </label>
      <label>
        MoE TP
        <NumberInput
          min={1}
          allowEmpty
          value={plan.moe_tp}
          placeholder={String(plan.tp ?? 1)}
          onCommit={(value) => setField("moe_tp", value)}
        />
      </label>
      <label>
        MoE EP
        <NumberInput
          min={1}
          allowEmpty
          value={plan.moe_ep}
          placeholder={String(plan.ep ?? 1)}
          onCommit={(value) => setField("moe_ep", value)}
        />
      </label>
      <label>
        {english ? "Attention parallelism" : "Attention 并行方式"}
        <select
          value={plan.attnMode}
          onChange={(event) => onChange({ ...plan, attnMode: event.target.value })}
        >
          <option value="tp">TP</option>
          <option value="dp">DP</option>
        </select>
      </label>
      <label className="cost-check cost-vocab-field">
        {english ? "Vocab parallel" : "词表并行"}
        <input
          type="checkbox"
          checked={plan.vocab_parallel !== false}
          onChange={(event) => onChange({ ...plan, vocab_parallel: event.target.checked })}
        />
      </label>
      <label className="world-size-field" title={worldSizeTitle}>
        <span>World size</span>
        <output>{worldSize}</output>
        <small>TP × PP × DP</small>
      </label>
    </div>
  );
}

function MachineSection({
  text,
  machine,
  changeMachine,
  chips,
  language,
  onAddChip,
  mode,
  nodes,
  updateNodes,
  gpusPerNode,
  updateGpusPerNode,
}) {
  const hardwareLine = formatHardware(machine.hardware, machine.sfu_ops);

  return (
    <div className="cost-config-grid">
      <label className="cost-gpu-field">
        {text.gpu}
        <span className="cost-gpu-select-row">
          <select value={machine.id} onChange={(event) => changeMachine(event.target.value)}>
            {chips.map((chip) => (
              <option key={chip.id} value={chip.id}>{chip.name}</option>
            ))}
          </select>
          <ManualChipForm
            language={language}
            onAdd={(chip) => {
              onAddChip?.(chip);
              changeMachine(chip.id);
            }}
          />
        </span>
      </label>
      {mode === "centralized" && (
        <label>
          {t(language, "cost.nodesLabel")}
          <NumberInput
            min={1}
            fallback={1}
            value={nodes.centralized}
            onCommit={(value) => updateNodes({ ...nodes, centralized: value })}
          />
        </label>
      )}
      <label>
        {text.gpuNode}
        <NumberInput
          min={1}
          fallback={1}
          value={gpusPerNode}
          onCommit={(value) => updateGpusPerNode(value)}
        />
      </label>
      <div className="cost-machine-spec">
        {formatBytes(machine.memory_bytes)} / card · {formatBytes(machine.memory_bandwidth)} HBM ·{" "}
        {formatPeakFlops(machine.peak_flops, text.unknownFlops)}
        {hardwareLine && (
          <>
            <br />
            {hardwareLine}
          </>
        )}
      </div>
    </div>
  );
}

function ModeSection({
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

function AnalysisSection({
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

function AssumptionsSection({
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
