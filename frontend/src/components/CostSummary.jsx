import { useMemo, useState } from "react";
import { bytesPerDtype } from "../cost/memory.js";
import { maxContextForStages } from "../cost/parallel.js";
import { PUBLIC_CHIPS } from "../cost/chips/public.js";
import ManualChipForm from "./ManualChipForm.jsx";
import NumberInput from "./NumberInput.jsx";
import { DEFAULT_COMPARE_PLAN, DEFAULT_LOADS, DEFAULT_NODES, DEFAULT_PLAN } from "../cost/defaults.js";
import { DEFAULT_EFFICIENCY } from "../cost/efficiency.js";
import { chipRates } from "../cost/chips/rates.js";
import { formatBytes, formatMacs, formatRate, formatSeconds } from "../formatters.js";
import { costByFormulaGroup, costSummaryModel, etaDisclosureModel } from "../cost/ui.js";
import { formatIssues, t } from "../i18n/format.js";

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

function fitText(value, language = "zh") {
  return value == null ? t(language, "cost.unknown") : value ? t(language, "cost.yes") : t(language, "cost.no");
}

function ConfigSection({ id, title, summary, open, onToggle, children }) {
  return (
    <section className={`cost-config-section${open ? " is-open" : ""}`} data-section={id}>
      <button type="button" className="cost-config-section-toggle" aria-expanded={open} onClick={onToggle}>
        <span className="cost-config-section-title">{title}</span>
        {!open && summary ? <span className="cost-config-section-summary">{summary}</span> : null}
        <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      <div className="cost-config-section-body" hidden={!open}>{children}</div>
    </section>
  );
}

function TopologyGrid({ nodes, gpusPerNode, tp, required, total, english }) {
  if (!(nodes > 0) || !(gpusPerNode > 0)) return null;
  const over = required > total;
  if (total > 64 || nodes > 8 || gpusPerNode > 16) {
    return <div className={`cost-topo compact${over ? " over" : ""}`}><span>{english ? "Topology" : "拓扑"}: {nodes} × {gpusPerNode} GPU = {total} · {english ? `using ${required}` : `用 ${required} 卡`}</span>{over && <span className="topo-warn-inline">{english ? "needs more GPUs" : "卡数不足"}</span>}</div>;
  }
  const rows = [];
  let idx = 0;
  for (let n = 0; n < nodes; n += 1) {
    const cells = [];
    for (let g = 0; g < gpusPerNode; g += 1) {
      const used = idx < required;
      const grp = used ? Math.floor(idx / Math.max(tp, 1)) % 2 : 0;
      cells.push(<span key={g} className={`topo-gpu${used ? ` used tp${grp}` : ""}`}>{used ? idx : "·"}</span>);
      idx += 1;
    }
    rows.push(<div key={n} className="topo-node"><span className="topo-nlab">N{n}</span><span className="topo-gpus">{cells}</span></div>);
  }
  return <div className={`cost-topo${over ? " over" : ""}`}><div className="topo-cap"><span>{english ? "Topology (node × GPU)" : "拓扑映射（节点 × 卡）"}</span><span>{english ? `using ${required} / ${total}` : `用 ${required} / ${total} 卡`}</span></div><div className="topo-nodes">{rows}</div>{over && <div className="topo-warn">{english ? "Plan needs more GPUs than the topology provides — raise nodes/GPU-per-node or lower TP×PP×DP." : "并行所需卡数超过当前拓扑：增加节点/单节点 GPU，或降低 TP×PP×DP。"}</div>}</div>;
}

const UNKNOWN_FIELD_LABELS = {
  runtimeWorkspace: ["runtime workspace", "运行时 workspace"],
  allocatorPadding: ["allocator alignment", "分配器对齐"],
  backendCacheLayout: ["backend cache layout", "backend cache layout"],
  dsparkBackendPackingAndPageHeadroom: ["DSpark page packing/reserve", "DSpark 页打包/保留槽"],
  compressedStateAndBackendWindowAllocation: ["compressed-state/window allocation", "压缩状态/窗口分配"],
  speculativeStateScratch: ["speculative state scratch", "投机状态 scratch"],
};

function unknownFieldLabel(field, english) {
  const labels = UNKNOWN_FIELD_LABELS[field];
  if (labels) return labels[english ? 0 : 1];
  if (field.startsWith("pool:")) return english ? `${field} allocation` : `${field} 分配`;
  return field;
}

function PlanFields({ plan, onChange, english }) {
  const setField = (key, value) => onChange({ ...plan, [key]: value });
  // P6（协议 Q9）：moe_tp/moe_ep/vocab_parallel 进 UI —— 协议层早已支持并有
  // 校验，但没有用户入口（sharding_matrix §四"一处不落即死功能"的第四处）。
  // world_size 是派生量（tp×pp×dp），只读显示。
  // 数字输入采用 draft + commit-on-blur：编辑期可清空/中间态，失焦或回车再夹到最小值 1。
  const worldSize = (plan.tp ?? 1) * (plan.pp ?? 1) * (plan.dp ?? 1);
  return <div className="cost-plan-fields">
    <label>TP<NumberInput min={1} fallback={1} value={plan.tp} onCommit={(value) => setField("tp", value)} /></label>
    <label>PP<NumberInput min={1} fallback={1} value={plan.pp} onCommit={(value) => setField("pp", value)} /></label>
    <label>EP<NumberInput min={1} fallback={1} value={plan.ep} onCommit={(value) => setField("ep", value)} /></label>
    <label>DP<NumberInput min={1} fallback={1} value={plan.dp} onCommit={(value) => setField("dp", value)} /></label>
    <label>MoE TP<NumberInput min={1} allowEmpty value={plan.moe_tp} placeholder={String(plan.tp ?? 1)} onCommit={(value) => setField("moe_tp", value)} /></label>
    <label>MoE EP<NumberInput min={1} allowEmpty value={plan.moe_ep} placeholder={String(plan.ep ?? 1)} onCommit={(value) => setField("moe_ep", value)} /></label>
    <label>{english ? "Attention parallelism" : "Attention 并行方式"}<select value={plan.attnMode} onChange={(event) => onChange({ ...plan, attnMode: event.target.value })}><option value="tp">TP</option><option value="dp">DP</option></select></label>
    <label className="cost-check cost-vocab-field">{english ? "Vocab parallel" : "词表并行"}<input type="checkbox" checked={plan.vocab_parallel !== false} onChange={(event) => onChange({ ...plan, vocab_parallel: event.target.checked })} /></label>
    <label className="world-size-field" title={english ? "Total distributed processes (ranks): TP × PP × DP. EP is not multiplied again." : "分布式进程总数（ranks）：TP × PP × DP；EP 不重复相乘。"}><span>World size</span><output>{worldSize}</output><small>TP × PP × DP</small></label>
  </div>;
}

function MachineSection({ text, machine, changeMachine, chips, language, onAddChip, mode, nodes, updateNodes, gpusPerNode, updateGpusPerNode }) {
  return (<><div className="cost-config-grid"><label className="cost-gpu-field">{text.gpu}<span className="cost-gpu-select-row"><select value={machine.id} onChange={(event) => changeMachine(event.target.value)}>{chips.map((chip) => <option key={chip.id} value={chip.id}>{chip.name}</option>)}</select><ManualChipForm language={language} onAdd={(chip) => { onAddChip?.(chip); changeMachine(chip.id); }} /></span></label>{mode === "centralized" && <label>{t(language, "cost.nodesLabel")}<NumberInput min={1} fallback={1} value={nodes.centralized} onCommit={(value) => updateNodes({ ...nodes, centralized: value })} /></label>}<label>{text.gpuNode}<NumberInput min={1} fallback={1} value={gpusPerNode} onCommit={(value) => updateGpusPerNode(value)} /></label><div className="cost-machine-spec">{formatBytes(machine.memory_bytes)} / card · {formatBytes(machine.memory_bandwidth)} HBM · {formatPeakFlops(machine.peak_flops, text.unknownFlops)}{formatHardware(machine.hardware, machine.sfu_ops) && <><br />{formatHardware(machine.hardware, machine.sfu_ops)}</>}</div></div></>);
}

function ModeSection({ mode, changeMode, text, phase, changePhase, load, updateLoad, language, structure, nodes, updateNodes }) {
  return (<><div className="cost-section-heading"><div className="cost-segmented"><button type="button" className={mode === "centralized" ? "active" : ""} aria-pressed={mode === "centralized"} onClick={() => changeMode("centralized")}>{text.centralized}</button><button type="button" className={mode === "pd" ? "active" : ""} aria-pressed={mode === "pd"} onClick={() => changeMode("pd")}>{text.pd}</button></div></div>{mode === "pd" && <div className="cost-phase-switch"><button type="button" className={phase === "prefill" ? "active" : ""} aria-pressed={phase === "prefill"} onClick={() => changePhase("prefill")}>Prefill</button><button type="button" className={phase === "decode" ? "active" : ""} aria-pressed={phase === "decode"} onClick={() => changePhase("decode")}>Decode</button></div>}<div className="cost-config-grid"><label>{phase === "prefill" ? text.input : text.context}<NumberInput min={1} fallback={1} value={load.sequence} onCommit={(value) => updateLoad("sequence", value)} /></label><label>{t(language, "cost.batchSize")}<NumberInput min={1} fallback={1} value={load.batch} onCommit={(value) => updateLoad("batch", value)} /></label>{structure?.summary?.vision_layers != null && <label>{t(language, "cost.visualTokens")}<NumberInput min={1} fallback={1024} value={load.visionTokens ?? 1024} onCommit={(value) => updateLoad("visionTokens", value)} /></label>}{mode === "pd" && <label>{t(language, "cost.nodesPerPhase", { phase })}<NumberInput min={1} fallback={1} value={nodes[phase]} onCommit={(value) => updateNodes({ ...nodes, [phase]: value })} /></label>}{phase === "prefill" && <label className="cost-check"><input type="checkbox" checked={load.chunked} onChange={(event) => updateLoad("chunked", event.target.checked)} /> Chunked Prefill</label>}{phase === "prefill" && load.chunked && <label>Prefill chunk size<NumberInput min={1} fallback={8192} value={load.chunkSize} onCommit={(value) => updateLoad("chunkSize", value)} /></label>}</div>{mode === "pd" && <p className="cost-config-note">{text.independent}</p>}</>);
}

function AnalysisSection({ text, comparisonMode, onComparisonModeChange, compareChipId, onCompareChipIdChange, chips, comparePlan, onComparePlanChange, efficiency, onEfficiencyChange, etaNote }) {
  return (<><div className="cost-section-heading"><span className="cost-config-label">{text.compare}</span><div className="cost-segmented"><button type="button" className={comparisonMode === "off" ? "active" : ""} aria-pressed={comparisonMode === "off"} onClick={() => onComparisonModeChange?.("off")}>{text.off}</button><button type="button" className={comparisonMode === "chip" ? "active" : ""} aria-pressed={comparisonMode === "chip"} onClick={() => onComparisonModeChange?.("chip")}>{text.chipCompare}</button><button type="button" className={comparisonMode === "plan" ? "active" : ""} aria-pressed={comparisonMode === "plan"} onClick={() => onComparisonModeChange?.("plan")}>{text.planCompare}</button></div></div>{comparisonMode === "chip" && <label className="cost-config-control">{text.compareGpu}<select value={compareChipId} onChange={(event) => onCompareChipIdChange?.(event.target.value)}>{chips.map((chip) => <option key={chip.id} value={chip.id}>{chip.name}</option>)}</select></label>}{comparisonMode === "plan" && <div className="cost-plan-fields"><label>{text.compareTp}<NumberInput min={1} fallback={1} value={comparePlan.tp} onCommit={(value) => onComparePlanChange?.({ ...comparePlan, tp: value })} /></label><label>{text.compareEp}<NumberInput min={1} fallback={1} value={comparePlan.ep} onCommit={(value) => onComparePlanChange?.({ ...comparePlan, ep: value })} /></label><label>{text.compareAttention}<select value={comparePlan.attnMode} onChange={(event) => onComparePlanChange?.({ ...comparePlan, attnMode: event.target.value })}><option value="tp">TP</option><option value="dp">DP</option></select></label></div>}<div className="cost-plan-fields"><label>{text.etaFlops}<NumberInput min={0.1} max={1} step="0.05" fallback={0.7} value={efficiency.flops} onCommit={(value) => onEfficiencyChange?.({ ...efficiency, flops: value })} /></label><label>{text.etaHbm}<NumberInput min={0.1} max={1} step="0.05" fallback={0.9} value={efficiency.hbm} onCommit={(value) => onEfficiencyChange?.({ ...efficiency, hbm: value })} /></label><label>{text.etaComm}<NumberInput min={0.1} max={1} step="0.05" fallback={0.8} value={efficiency.intra_node_comm} onCommit={(value) => onEfficiencyChange?.({ ...efficiency, intra_node_comm: value })} /></label><span className="cost-eta-note" title={etaNote.detail}>{etaNote.short}</span></div></>);
}

function AssumptionsSection({ language, kvElementBytes, setKvElementBytes, interNode, setInterNode, interNodeBandwidth, setInterNodeBandwidth, weightMode, setWeightMode, frameworkProfile, speculativeDraftTokens, setSpeculativeDraftTokens, speculativeMaxRequests, setSpeculativeMaxRequests, commLatencyUs, setCommLatencyUs }) {
  return (<><div className="cost-config-grid"><label title={t(language, "cost.kvBytesPerElementHelp")}>{t(language, "cost.defaultKvBytesPerElement")}<select value={kvElementBytes} onChange={(event) => setKvElementBytes(Number(event.target.value))}><option value="2">2</option><option value="1">1</option><option value="0.5">0.5</option></select></label><label className="cost-check"><input type="checkbox" checked={interNode} onChange={(event) => setInterNode(event.target.checked)} /> {t(language, "cost.interNodeLink")}</label>{interNode && <label title={t(language, "cost.interNodeBandwidthHelp")}>{t(language, "cost.interNodeBandwidth")}<NumberInput min={0} fallback={0} value={interNodeBandwidth} onCommit={setInterNodeBandwidth} /></label>}<label title={t(language, "cost.commLatencyHelp")}>{t(language, "cost.commLatency")}<NumberInput min={0} fallback={0} value={commLatencyUs} onCommit={setCommLatencyUs} /></label><label>{t(language, "cost.weightWhatIf")}<select value={weightMode} onChange={(event) => setWeightMode(event.target.value)}><option value="actual">actual / derived</option><option value="2">BF16 / FP16</option><option value="1">FP8 / INT8</option><option value="0.5">INT4</option></select></label>{frameworkProfile === "sglang" && <><label title={t(language, "cost.speculativeHelp")}>{t(language, "cost.speculativeDraftTokens")}<NumberInput min={0} fallback={0} value={speculativeDraftTokens} onCommit={setSpeculativeDraftTokens} /></label><label title={t(language, "cost.speculativeHelp")}>{t(language, "cost.speculativeMaxRequests")}<NumberInput min={0} fallback={0} value={speculativeMaxRequests} onCommit={setSpeculativeMaxRequests} /></label></>}</div><p className="cost-config-note">{t(language, "cost.kvBytesPerElementHelp")}</p>{frameworkProfile === "sglang" && <p className="cost-config-note">{t(language, "cost.speculativeHelp")}</p>}</>);
}

export default function CostSummary({ structure, chips = PUBLIC_CHIPS, onAddChip, language = "zh", analysis, visible, lenses: controlledLenses, onLensesChange, phase: controlledPhase, onPhaseChange, mode: controlledMode, onModeChange, plans: controlledPlans, onPlansChange, nodes: controlledNodes, onNodesChange, gpusPerNode: controlledGpusPerNode, onGpusPerNodeChange, machineId: controlledMachineId, onMachineIdChange, loads: controlledLoads, onLoadsChange, comparisonMode = "off", onComparisonModeChange, compareChipId = "", onCompareChipIdChange, comparePlan = DEFAULT_COMPARE_PLAN, onComparePlanChange, efficiency = DEFAULT_EFFICIENCY, onEfficiencyChange, frameworkProfile = "neutral", deploymentRecommendation, deploymentManual = false, onResetDeployment }) {
  const english = language === "en";
  const text = {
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
    chunkedSummary: (total, peak, chunks, perChunk) => t(language, "cost.chunkedSummary", { total, peak, chunks, perChunk }),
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
  // 集中式只有一个部署工作点；即使用户刚从 PD 的 Decode 切回来，
  // 这里也回到 Prefill，避免 Chunk Prefill 控件被错误隐藏。
  const phase = (controlledMode ?? "centralized") === "centralized" ? "prefill" : (controlledPhase ?? "prefill");
  const mode = controlledMode ?? "centralized";
  const changePhase = (next) => onPhaseChange?.(next);
  const changeMode = (next) => onModeChange?.(next);
  const lenses = controlledLenses || new Set(["vram"]);
  const machineId = controlledMachineId ?? chips[0]?.id ?? "";
  const changeMachine = (next) => onMachineIdChange?.(next);
  const nodes = controlledNodes || DEFAULT_NODES;
  const updateNodes = (next) => onNodesChange?.(next);
  const gpusPerNode = controlledGpusPerNode ?? 8;
  const updateGpusPerNode = (next) => onGpusPerNodeChange?.(next);
  const loads = controlledLoads || DEFAULT_LOADS;
  const updateLoads = (next) => onLoadsChange?.(next);
  const plans = controlledPlans || { prefill: DEFAULT_PLAN, decode: DEFAULT_PLAN };
  const updatePlan = (next) => onPlansChange?.(next);
  const [expanded, setExpanded] = useState(false);
  const [openConfigSections, setOpenConfigSections] = useState({
    machine: true,
    mode: true,
    parallelism: true,
    analysis: true,
    assumptions: false,
  });
  const toggleConfigSection = (section) => setOpenConfigSections((current) => ({ ...current, [section]: !current[section] }));
  const {
    config, plan, load, cost, projected, communication, roofline, pd, deploymentFit, stageRoofline,
    currentNodes, requiredGpus, totalGpus, planFitsTopology, planInvalid, planFitsMemory, assumptions,
  } = analysis;
  const hasSubByteKv = useMemo(
    () => visible && structure?.graph?.nodes.some((node) => {
      const dtype = node.attributes?.cache_kv_dtype;
      return dtype && bytesPerDtype(dtype, 2) < 1;
    }),
    [visible, structure?.graph],
  );
  const machine = chips.find((chip) => chip.id === machineId) || chips[0];
  const accounting = cost?.memory.accounting;
  const draftWeight = accounting?.draft.weightBytes || 0;
  const draftKvBytes = cost?.memory.draftKvBytes || 0;
  const available = machine?.memory_bytes || 0;
  const stageRates = useMemo(() => visible && machine ? chipRates(machine, { dtype: "bf16", efficiency }) : null, [visible, machine, efficiency]);
  const summary = useMemo(() => visible ? costSummaryModel(cost, roofline, { english }) : null, [visible, cost, roofline, english]);
  const domainBreakdown = useMemo(() => visible ? costByFormulaGroup(cost) : [], [visible, cost]);
  if (!visible || !cost || !machine) return null;
  const etaNote = etaDisclosureModel({ english });
  const activeFit = deploymentFit?.active ?? {
    planValid: !planInvalid,
    requiredGpus,
    availableGpus: totalGpus,
    memoryFit: planFitsMemory ?? null,
    topologyFit: planFitsTopology,
    deploymentFit: !planInvalid && planFitsTopology ? (planFitsMemory ?? null) : false,
    reasons: [],
  };
  const statusForPhaseFit = (phaseFit) => {
    if (!phaseFit) return t(language, "cost.unknown");
    if (!phaseFit.planValid) return text.planInvalid;
    if (!phaseFit.topologyFit) return text.needsGpus(phaseFit.requiredGpus);
    if (phaseFit.memoryFit === false) return text.memoryNoFit;
    if (phaseFit.memoryFit == null) return t(language, "cost.unknown");
    return text.planValid;
  };
  const deploymentFitLabel = (value) => (
    value == null ? t(language, "cost.unknown")
      : value ? t(language, "cost.fitDeployed")
      : t(language, "cost.notFit")
  );
  const deploymentClass = (value) => (value === true ? "fit" : value === false ? "no-fit" : "unknown");
  const pdPhaseVerdict = (phaseFit) => {
    if (!phaseFit) return t(language, "cost.unknown");
    const label = deploymentFitLabel(phaseFit.deploymentFit);
    if (phaseFit.deploymentFit === false) {
      return `${label} (${statusForPhaseFit(phaseFit)})`;
    }
    return label;
  };
  const planStatus = statusForPhaseFit(activeFit);
  const planMaxContext = projected?.ok ? maxContextForStages(projected.stages, { capacityBytes: available, sequence: load.sequence }) : null;
  const vramScale = Math.max(cost.memory.totalBytes || 0, available || 0) * 1.02 || 1;
  const vpct = (b) => `${Math.max(0, ((b || 0) / vramScale) * 100)}%`;
  const rTimes = roofline?.times || {};
  const rCompute = Number.isFinite(rTimes.matrix) ? rTimes.matrix : null;
  const rMem = Number.isFinite(rTimes.memory) ? rTimes.memory : null;
  const rComm = Number.isFinite(rTimes.comm) ? rTimes.comm : null;
  const rMax = Math.max(rCompute || 0, rMem || 0, rComm || 0) || 1;
  const rHi = (key) => (key === "compute" ? ["matrix", "vector", "sfu"].includes(roofline?.bound) : roofline?.bound === key);
  const updateLoad = (key, value) => updateLoads({ ...loads, [phase]: { ...loads[phase], [key]: value } });
  const toggleLens = (name) => {
    const next = new Set(lenses);
    if (name === "none") next.clear();
    else next.has(name) ? next.delete(name) : next.add(name);
    onLensesChange?.(next);
  };
  const chunkedNote = phase === 'prefill' && load.chunked
    ? `${text.chunkedSummary(
      load.sequence,
      communication?.chunkTokens ?? Math.min(load.sequence, load.chunkSize),
      communication?.numChunks ?? 1,
      formatBytes(communication?.perChunkBytes),
    )} `
    : '';
  const weightNote = cost.weightSource === 'derived-quantized'
    ? t(language, "cost.weightsEstimate", {
      bytes: cost.assumptions.weightBytesPerParameter,
      quantization: cost.assumptions.quantization,
    })
    : '';
  const unknownLabel = t(language, "cost.na");
  const rooflineTimes = summary.times.map(
    (entry) => `${entry.label} ${entry.known ? formatSeconds(entry.seconds) : unknownLabel}`,
  ).join(" · ");
  const boundLabel = t(language, "cost.lowerBound");
  const missingSep = english ? ", " : "、";
  const missingNote = t(language, "cost.missingNote", { fields: summary.missingLabels.join(missingSep) });
  const unknownComputeNote = ` ${t(language, "cost.unknownCompute", { count: summary.unknownComputeCount })}`;
  const unknownFields = accounting.evidence.unknownFields
    .map((field) => unknownFieldLabel(field, english));
  const unknownFieldsText = unknownFields.join(missingSep);
  return <section className="cost-summary cost-summary-modern" aria-label={text.estimate} data-framework={accounting.framework}>
    <div className="cost-summary-header"><div><b>{text.estimate}</b><span className="cost-disclaimer">{text.disclaimer}</span></div><button className="cost-expand-button" type="button" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>{expanded ? text.collapse : text.expand}</button></div>
    <div className="cost-lens-row"><span>Cost Lens</span>{[["none", "None", "", ""], ["compute", "Compute", "FLOPs · roofline compute-bound", "算力 FLOPs · roofline 计算瓶颈"], ["memory", "Memory traffic", "Bytes moved · roofline memory-bound", "访存流量（搬运字节）· roofline 访存瓶颈"], ["vram", "VRAM", "Memory footprint · includes weights + KV cache + state", "显存占用 · 含权重 + KV 缓存 + 状态"]].map(([id, label, tEn, tZh]) => <button type="button" key={id} title={id === "none" ? undefined : (english ? tEn : tZh)} className={(id === "none" ? lenses.size === 0 : lenses.has(id)) ? "active" : ""} aria-pressed={id === "none" ? lenses.size === 0 : lenses.has(id)} onClick={() => toggleLens(id)}>{label}</button>)}</div>
    <div className="cost-machine-summary"><span><b>{machine.name}</b> · {currentNodes} {currentNodes === 1 ? text.node : text.nodes} · {totalGpus} GPU</span><span>{t(language, "cost.usedGpus", { count: requiredGpus })}</span><span>{formatBytes(machine.memory_bytes)} / card</span><span className={deploymentClass(activeFit.deploymentFit)}>{planStatus}</span></div>
    {mode === "pd" && <div className="pd-deployment-summary"><span><b>Prefill</b> · {nodes.prefill} {nodes.prefill === 1 ? text.node : text.nodes} × {gpusPerNode} GPU · TP{plans.prefill.tp} / PP{plans.prefill.pp} / EP{plans.prefill.ep} / DP{plans.prefill.dp} · {t(language, "cost.deploymentFit")} <b className={deploymentClass(deploymentFit?.prefill?.deploymentFit)}>{pdPhaseVerdict(deploymentFit?.prefill)}</b></span><span><b>Decode</b> · {nodes.decode} {nodes.decode === 1 ? text.node : text.nodes} × {gpusPerNode} GPU · TP{plans.decode.tp} / PP{plans.decode.pp} / EP{plans.decode.ep} / DP{plans.decode.dp} · {t(language, "cost.deploymentFit")} <b className={deploymentClass(deploymentFit?.decode?.deploymentFit)}>{pdPhaseVerdict(deploymentFit?.decode)}</b></span></div>}
    {expanded && <div className="cost-config-modern">
      <ConfigSection id="machine" open={openConfigSections.machine} onToggle={() => toggleConfigSection("machine")} summary={`${machine?.name || "GPU"} · ${gpusPerNode} GPU/node`} title={text.machine}><MachineSection text={text} machine={machine} changeMachine={changeMachine} chips={chips} language={language} onAddChip={onAddChip} mode={mode} nodes={nodes} updateNodes={updateNodes} gpusPerNode={gpusPerNode} updateGpusPerNode={updateGpusPerNode} /></ConfigSection>
      <ConfigSection id="mode" open={openConfigSections.mode} onToggle={() => toggleConfigSection("mode")} summary={`${mode === "pd" ? "PD" : text.centralized} · seq ${load.sequence} · batch ${load.batch}`} title={text.mode}><ModeSection mode={mode} changeMode={changeMode} text={text} phase={phase} changePhase={changePhase} load={load} updateLoad={updateLoad} language={language} structure={structure} nodes={nodes} updateNodes={updateNodes} /></ConfigSection>
      <ConfigSection id="parallelism" open={openConfigSections.parallelism} onToggle={() => toggleConfigSection("parallelism")} summary={`TP${plans[phase].tp} · PP${plans[phase].pp ?? 1} · EP${plans[phase].ep} · DP${plans[phase].dp ?? 1}`} title={`${t(language, "cost.parallelism")}${mode === "pd" ? ` · ${phase}` : ""}`}>{deploymentRecommendation && <div className="cost-default-deployment" data-mode={deploymentManual ? "manual" : "auto"} data-cards={deploymentRecommendation.cards} data-fit={String(deploymentRecommendation.fit)}>
        <p className="cost-config-note" data-testid="parallel-default-note">{t(language, deploymentRecommendation.fit == null ? "cost.parallelDefaultUnknown" : deploymentRecommendation.fit === false ? "cost.parallelDefaultNoFit" : "cost.parallelDefault", { cards: deploymentRecommendation.cards })}</p>
        <p className="cost-config-note">{t(language, "cost.parallelDefaultBasis")}</p>
        <p className="cost-config-note">{t(language, deploymentManual ? "cost.parallelManual" : "cost.parallelAuto")}</p>
        {deploymentManual && onResetDeployment && <button type="button" onClick={onResetDeployment}>{t(language, "cost.restoreDefault")}</button>}
      </div>}<PlanFields plan={plans[phase]} english={english} onChange={(next) => updatePlan({ ...plans, [phase]: next })} /><TopologyGrid nodes={currentNodes} gpusPerNode={gpusPerNode} tp={plan.tp} required={requiredGpus} total={totalGpus} english={english} />{frameworkProfile === "sglang" && config.sharedExperts > 0 && <label className="cost-check"><input type="checkbox" checked={(plans[phase].enforceSharedExpertsFusion ?? plans[phase].enforce_shared_experts_fusion ?? false) === true} onChange={(event) => updatePlan({ ...plans, [phase]: { ...plans[phase], enforceSharedExpertsFusion: event.target.checked } })} />{english ? "Shared-expert fusion (opt-in)" : "共享专家融合（显式启用）"}</label>}</ConfigSection>
      <ConfigSection id="analysis" open={openConfigSections.analysis} onToggle={() => toggleConfigSection("analysis")} summary={`${comparisonMode === "off" ? text.off : comparisonMode === "chip" ? text.chipCompare : text.planCompare} · ηF ${efficiency.flops}`} title={text.analysis}><AnalysisSection text={text} comparisonMode={comparisonMode} onComparisonModeChange={onComparisonModeChange} compareChipId={compareChipId} onCompareChipIdChange={onCompareChipIdChange} chips={chips} comparePlan={comparePlan} onComparePlanChange={onComparePlanChange} efficiency={efficiency} onEfficiencyChange={onEfficiencyChange} etaNote={etaNote} /></ConfigSection>
      <ConfigSection id="assumptions" open={openConfigSections.assumptions} onToggle={() => toggleConfigSection("assumptions")} summary={`KV ${assumptions.kvElementBytes} B/elem${assumptions.interNode ? " · inter-node" : ""}`} title={t(language, "cost.assumptions")}><AssumptionsSection language={language} frameworkProfile={frameworkProfile} {...assumptions} /></ConfigSection>
    </div>}
    {projected && !projected.ok && <div className="cost-plan-error">{t(language, "cost.planInvalidProjection", { errors: formatIssues(language, projected.errors) })}</div>}
    {mode === "pd" && pd && !pd.ok && <div className="cost-plan-error">{t(language, "cost.pdPlanInvalid", { errors: formatIssues(language, pd.errors) })}</div>}
    {hasSubByteKv && (
      <div className="cost-note" role="note">{language === "en"
        ? "Compressed KV follows explicit FP4 graph declarations. Backend packing, page padding and runtime pool headroom are not inferred from GPU measurements."
        : "压缩 KV 遵循图中显式 FP4 声明；backend packing、页对齐和运行时池余量不使用 GPU 实测值推算。"}</div>
    )}
    {(draftWeight > 0 || draftKvBytes > 0) && <div className="cost-breakdown cost-rollup">{[[t(language, "cost.mainModel"), accounting.main.vramBytes], [t(language, "cost.draftModel"), accounting.draft.vramBytes], [english ? "Shared pools" : "共享池", accounting.shared.vramBytes], [t(language, "cost.grandTotal"), accounting.total.vramBytes]].map(([label, value]) => <span key={label} data-bytes={value}><b>{label}</b>{formatBytes(value)}</span>)}</div>}
    <div className="cost-vram-bar"><div className={`cvb-track${(cost.memory.totalBytes || 0) > available && available > 0 ? " over" : ""}`}><span className="cvb-seg cvb-weights" style={{ width: vpct(cost.memory.weightBytes) }} /><span className="cvb-seg cvb-kv" style={{ width: vpct(cost.memory.kvBytes) }} /><span className="cvb-seg cvb-state" style={{ width: vpct(cost.memory.stateBytes) }} /><span className="cvb-seg cvb-buffers" style={{ width: vpct(cost.memory.bufferBytes || 0) }} />{available > 0 && <span className="cvb-cap" style={{ left: `${Math.min(100, (available / vramScale) * 100)}%` }} />}</div><div className="cvb-legend"><span><i className="cvb-dot cvb-weights" />{t(language, "cost.weights")} {formatBytes(cost.memory.weightBytes)}</span><span><i className="cvb-dot cvb-kv" />{t(language, "cost.kv")} {formatBytes(cost.memory.kvBytes)}</span><span><i className="cvb-dot cvb-buffers" />{english ? "Runtime/act" : "运行时/激活"} {formatBytes((cost.memory.bufferBytes || 0) + (cost.memory.stateBytes || 0))}</span>{available > 0 && <span className="cvb-cap-legend">▏ {english ? "Card" : "单卡容量"} {formatBytes(available)}</span>}</div></div>
    <div className="cost-breakdown">{[[t(language, "cost.weights"), cost.memory.weightBytes], [t(language, "cost.buffers"), cost.memory.bufferBytes || 0], [t(language, "cost.kv"), cost.memory.kvBytes], [t(language, "cost.kdaState"), cost.memory.stateBytes], ...(cost.memory.speculativeStateBytes > 0 ? [[t(language, "cost.speculativeScratch"), cost.memory.speculativeStateBytes]] : [])].map(([label, value]) => <span key={label} data-bytes={value}><b>{label}</b>{formatBytes(value)}</span>)}</div>
    <div className="cost-breakdown cost-kv-ownership">{[["main", english ? "Main KV" : "主模型 KV"], ["draft", english ? "Draft KV" : "草稿 KV"], ["shared", english ? "Shared KV" : "共享 KV"], ["total", english ? "Total KV" : "总 KV"]].map(([owner, label]) => <span key={owner} data-owner={owner} data-bytes={accounting[owner].kvBytes}><b>{label}</b>{formatBytes(accounting[owner].kvBytes)}</span>)}</div>
    <div className="cost-metrics"><span>{t(language, "cost.totalVram")} <b>{formatBytes(cost.memory.totalBytes)}</b></span><span>{t(language, "cost.deploymentFit")} <b className={deploymentClass(activeFit.deploymentFit)}>{deploymentFitLabel(activeFit.deploymentFit)}</b></span><span>{text.fitCard} <b className={deploymentClass(activeFit.memoryFit)}>{fitText(activeFit.memoryFit, language)}</b></span><span>{t(language, "cost.maxContext")} <b>{planMaxContext == null ? "-" : planMaxContext.toLocaleString()}</b></span><span>{t(language, "cost.macsPerToken")} <b>{formatMacs(cost.macsPerToken)}</b></span><span>{t(language, "cost.macsPerForward")} <b>{formatMacs(cost.totalMacs)}</b></span>{summary.macsSources.length > 0 && <span className="cost-macs-sources" title={t(language, "cost.macsOriginTitle")}>{t(language, "cost.macsOrigin")} <b>{summary.macsSources.map((entry) => `${entry.label} ${entry.count}`).join(" · ")}</b></span>}{summary.valueSourceCounts && <span className="cost-value-source" title={summary.valueSourceCounts.title}>{t(language, "cost.weightOrigin")} <b>{summary.valueSourceCounts.text}</b></span>}<span>{t(language, "cost.flopsPerForward")} <b>{formatMacs(cost.totalFlops)}</b></span><span data-bound={roofline?.bound || "unknown"}>Roofline <b>{summary.boundLabel}</b></span><span>{t(language, "cost.communication")} <b>{formatBytes(communication?.totalBytes)}</b>{communication?.numChunks > 1 ? <small className="cost-chunk-comm"> · {t(language, "cost.perChunkComm", { bytes: formatBytes(communication.perChunkBytes), chunks: communication.numChunks })}</small> : null}</span>{summary.unknownComputeCount > 0 && <span className="cost-coverage-warn">{t(language, "cost.costNotCovered")} <b>{summary.unknownComputeCount}</b></span>}<span className="cost-weight-source"><b className={cost.weightSource === "checkpoint" ? "fit" : ""}>{summary.weightSourceLabel}</b></span></div>{roofline && (rCompute != null || rMem != null || rComm != null) && <div className="cost-roofline-bars" aria-label={english ? "Roofline time breakdown" : "Roofline 时间分解"}>{[["compute", english ? "Compute" : "算力", rCompute], ["memory", english ? "Memory" : "访存", rMem], ["comm", english ? "Comm" : "通信", rComm]].map(([key, label, tval]) => <div key={key} className={`crb-row${rHi(key) ? " bound" : ""}`}><span className="crb-lab">{label}</span><span className="crb-bar"><span className={`crb-fill crb-${key}`} style={{ width: `${tval == null ? 0 : (tval / rMax) * 100}%` }} /></span><span className="crb-val">{tval == null ? "-" : formatSeconds(tval)}</span></div>)}</div>}
    {projected?.ok && <div className="cost-stages">{stageRates && projected.stages.map((stage) => <span key={stage.stage}>{t(language, "cost.stageLine", { stage: stage.stage, weights: formatBytes(stage.weightBytes), kv: formatBytes(stage.kvBytes), state: formatBytes(stage.stateBytes || 0), scratch: stage.speculativeStateBytes > 0 ? ` · ${t(language, "cost.speculativeScratch")} ${formatBytes(stage.speculativeStateBytes)}` : "", hbm: formatSeconds(stage.totalBytes / stageRates.bytesPerSecond) })}</span>)}</div>}
    {domainBreakdown.length > 0 && <div className="cost-domain-breakdown" aria-label={t(language, "cost.byDomain")}><span className="cost-domain-label">{t(language, "cost.byDomain")}</span>{domainBreakdown.map((entry) => <span key={entry.group} className="cost-domain-item" data-group={entry.group}>{t(language, `cost.domain.${entry.group}`)} <b>{(entry.pct * 100).toFixed(entry.pct >= 0.1 ? 0 : 1)}%</b></span>)}</div>}
    {stageRoofline.length > 0 && <div className="cost-stage-roofline" aria-label={t(language, "cost.stageRoofline")} title={t(language, "cost.stageRooflineHelp")}><span className="cost-domain-label">{t(language, "cost.stageRoofline")}</span>{stageRoofline.map((entry) => <span key={entry.group} className="cost-domain-item" data-group={entry.group}>{t(language, `cost.domain.${entry.group}`)} <b>{entry.seconds != null ? formatSeconds(entry.seconds) : t(language, "cost.unknown")}</b>{entry.bound !== "unknown" ? ` · ${entry.bound}` : ""}</span>)}</div>}
    {mode === "pd" && pd?.ok && <div className="pd-summary-modern"><b>{t(language, "cost.pdTransfer")}</b><span>{formatBytes(pd.aggregateBytes)} total · {formatBytes(pd.perDecodeRankBytes + (pd.perDecodeRankStateBytes || 0))} / Decode rank</span><span>{t(language, pd.linkSourceCode)}{pd.linkBandwidth ? ` · ${formatRate(pd.linkBandwidth)}` : ""}{pd.transferSeconds != null ? ` · ≈${pd.transferSeconds >= 1 ? pd.transferSeconds.toFixed(2) + " s" : (pd.transferSeconds * 1000).toFixed(1) + " ms"}` : ""}</span><span>Prefill {t(language, "cost.deploymentFit")} <b className={deploymentClass(deploymentFit?.prefill?.deploymentFit)}>{pdPhaseVerdict(deploymentFit?.prefill)}</b> · Decode {t(language, "cost.deploymentFit")} <b className={deploymentClass(deploymentFit?.decode?.deploymentFit)}>{pdPhaseVerdict(deploymentFit?.decode)}</b></span></div>}
    <div className="cost-confidence" data-confidence-runtime={accounting.evidence.unknownFields.length > 0 ? "unknown" : "not-validated"}>
        <span><b>{english ? "Confidence" : "可信度"}</b> {cost.computeComplete ? (english ? "formula-complete" : "公式完整") : (english ? "formula-gaps" : "公式有缺项")}</span>
        <span>{cost.weightSource === "checkpoint" || structure.summary?.strategy?.includes("truth") ? (english ? "checkpoint-backed" : "checkpoint 支撑") : (english ? "config/graph-derived" : "config/图推导")}</span>
        <span>{accounting.evidence.unknownFields.length > 0 ? (english ? "runtime-unknown" : "runtime-unknown") : (english ? "runtime not validated" : "runtime 未验证")}</span>
    </div>
    <div className="cost-assumptions">
        <span>{accounting.framework === "neutral" ? "neutral · config-faithful" : `${accounting.framework} · runtime profile`}. </span>
        <span title={accounting.evidence.unknownFields.join(", ")}>{unknownFieldsText
          ? `${english ? "Unknown: " : "未知项："}${unknownFieldsText}。 `
          : ""}</span>
        {chunkedNote}
        {weightNote}
        {text.theoretical}
        {' '}
        {roofline && t(language, "cost.rooflineTimes", { bound: boundLabel, times: rooflineTimes })}
        {roofline && roofline.bound === 'unknown' && summary.missingCount > 0 && missingNote}
        {summary.unknownComputeCount > 0 && unknownComputeNote}
    </div>
  </section>;
}
