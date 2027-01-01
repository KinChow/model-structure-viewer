import { formatBytes } from "../../formatters.js";
import { formatIssues, t } from "../../i18n/format.js";
import { deploymentClass, pdPhaseVerdict, statusForPhaseFit } from "./costHelpers.js";

const LENS_ITEMS = [
  ["none", "None", "", ""],
  ["compute", "Compute", "FLOPs · roofline compute-bound", "算力 FLOPs · roofline 计算瓶颈"],
  [
    "memory",
    "Memory traffic",
    "Boundary activation read/write · roofline memory-bound includes weight reads",
    "边界激活读写 · roofline 访存瓶颈含权重读取",
  ],
  [
    "vram",
    "VRAM",
    "Per-card node footprint · subtree weights (peak PP stage) + boundary activations",
    "节点单卡占用 · 子树权重（最重阶段）+ 边界激活",
  ],
];

function PdPhaseSummary({ label, nodeCount, gpusPerNode, plan, phaseFit, text, language }) {
  return (
    <span>
      <b>{label}</b>
      {" · "}
      {nodeCount} {nodeCount === 1 ? text.node : text.nodes} × {gpusPerNode} GPU
      {" · "}
      TP{plan.tp} / PP{plan.pp} / EP{plan.ep} / DP{plan.dp}
      {" · "}
      {t(language, "cost.deploymentFit")}{" "}
      <b className={deploymentClass(phaseFit?.deploymentFit)}>
        {pdPhaseVerdict(phaseFit, text, language)}
      </b>
    </span>
  );
}

/**
 * Top deployment banner inside CostSummary: lens selector row, machine summary,
 * PD phase summary, invalid plan alerts, and sub-byte KV fallback note.
 */
export default function CostDeploymentBanner({
  language,
  english,
  text,
  lenses,
  onToggleLens,
  machine,
  currentNodes,
  totalGpus,
  requiredGpus,
  activeFit,
  mode,
  nodes,
  gpusPerNode,
  plans,
  deploymentFit,
  projected,
  pd,
  hasSubByteKv,
}) {
  const planStatus = statusForPhaseFit(activeFit, text, language);

  return (
    <>
      <div className="cost-lens-row">
        <span>Cost Lens</span>
        {LENS_ITEMS.map(([id, label, titleEn, titleZh]) => {
          const active = id === "none" ? lenses.size === 0 : lenses.has(id);
          return (
            <button
              type="button"
              key={id}
              title={id === "none" ? undefined : (english ? titleEn : titleZh)}
              className={active ? "active" : ""}
              aria-pressed={active}
              onClick={() => onToggleLens(id)}
            >
              {label}
            </button>
          );
        })}
      </div>

      <div className="cost-machine-summary">
        <span>
          <b>{machine.name}</b> · {currentNodes} {currentNodes === 1 ? text.node : text.nodes} · {totalGpus} GPU
        </span>
        <span>{t(language, "cost.usedGpus", { count: requiredGpus })}</span>
        <span>{formatBytes(machine.memory_bytes)} / card</span>
        <span className={deploymentClass(activeFit.deploymentFit)}>{planStatus}</span>
      </div>

      {mode === "pd" && (
        <div className="pd-deployment-summary">
          <PdPhaseSummary
            label="Prefill"
            nodeCount={nodes.prefill}
            gpusPerNode={gpusPerNode}
            plan={plans.prefill}
            phaseFit={deploymentFit?.prefill}
            text={text}
            language={language}
          />
          <PdPhaseSummary
            label="Decode"
            nodeCount={nodes.decode}
            gpusPerNode={gpusPerNode}
            plan={plans.decode}
            phaseFit={deploymentFit?.decode}
            text={text}
            language={language}
          />
        </div>
      )}

      {projected && !projected.ok && (
        <div className="cost-plan-error">
          {t(language, "cost.planInvalidProjection", { errors: formatIssues(language, projected.errors) })}
        </div>
      )}

      {mode === "pd" && pd && !pd.ok && (
        <div className="cost-plan-error">
          {t(language, "cost.pdPlanInvalid", { errors: formatIssues(language, pd.errors) })}
        </div>
      )}

      {hasSubByteKv && (
        <div className="cost-note" role="note">
          {english
            ? "Compressed KV follows explicit FP4 graph declarations. Backend packing, "
              + "page padding and runtime pool headroom are not inferred from GPU measurements."
            : "压缩 KV 遵循图中显式 FP4 声明；backend packing、页对齐和运行时池余量不使用 GPU 实测值推算。"}
        </div>
      )}
    </>
  );
}
