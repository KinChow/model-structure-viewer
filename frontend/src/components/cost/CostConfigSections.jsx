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

export function ConfigSection({ id, title, summary, open, onToggle, children }) {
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

export function TopologyGrid({ nodes, gpusPerNode, tp, required, total, english }) {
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

export function PlanFields({ plan, onChange, english }) {
  const setField = (key, value) => onChange({ ...plan, [key]: value });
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

export function MachineSection({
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
