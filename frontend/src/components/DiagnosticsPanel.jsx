import { checkpointTruthModel, diagnosticsModel } from "../cost/ui.js";
import { isCheckpointOnly } from "../diagnostics.js";
import { formatQuantity } from "../formatters.js";
import { t } from "../i18n/format.js";

// 诊断码 → i18n catalog 键（{code, params} 渲染；缺键回退英文 message）。
const DIAG_KEY = {
  "missing-layer-count": "diag.missingLayerCount",
  "missing-required-config": "diag.missingRequiredConfig",
  "invalid-config-dimension": "diag.invalidConfigDimension",
  "layer-conservation-mismatch": "diag.layerConservationMismatch",
  "unsupported-architecture": "diag.unsupportedArchitecture",
  "checkpoint-unknown-dtype": "diag.checkpointUnknownDtype",
  "checkpoint-shape-conflict": "diag.checkpointShapeConflict",
  "checkpoint-unverified-offsets": "diag.checkpointUnverifiedOffsets",
  "checkpoint-revision-mismatch": "diag.checkpointRevisionMismatch",
  "checkpoint-unverified-summary": "diag.checkpointUnverifiedSummary",
  "checkpoint-incomplete-for-capacity": "diag.checkpointIncompleteForCapacity",
};

function diagText(entry, language) {
  const key = entry?.code && DIAG_KEY[entry.code];
  return key ? t(language, key, entry.params) : entry?.message;
}

/** 前端结构诊断：展示配置、checkpoint 元数据与成本覆盖，不调用开发验证服务。 */
export default function DiagnosticsPanel({ structure, language = "zh" }) {
  const english = language === "en";
  const diagnostics = structure?.source?.diagnostics || null;
  const model = diagnostics ? diagnosticsModel(diagnostics, { english }) : null;
  const truth = checkpointTruthModel(structure?.source, { english });
  const isPartialTruth = structure?.source?.checkpoint_truth === "partial";
  const truthShow = truth.show || isPartialTruth;
  const truthTone = isPartialTruth ? "error" : truth.tone;
  const truthHeadline = isPartialTruth ? t(language, "diagnostics.checkpointPartial") : truth.headline;
  const boundTensors = diagnostics?.graph_bound_tensors ?? diagnostics?.bound_tensors ?? 0;
  const sourceRef = diagnostics?.source_ref || null;
  const sourceRefTotal = sourceRef
    ? (sourceRef.bound || 0) + (sourceRef.unmatched || 0) + (sourceRef.intentional_aggregate || 0)
    : 0;
  const sourceRefSummary = sourceRef && sourceRefTotal > 0
    ? (english
      ? `Graph source refs: ${sourceRef.bound}/${sourceRefTotal} nodes bound · ${sourceRef.unmatched || 0} unmatched · ${sourceRef.generated_operator || 0} generated operators · ${sourceRef.intentional_aggregate || 0} aggregate containers intentionally unbound`
      : `图节点源码引用：${sourceRef.bound}/${sourceRefTotal} 个节点已绑定 · ${sourceRef.unmatched || 0} 个未匹配 · ${sourceRef.generated_operator || 0} 个生成算子 · ${sourceRef.intentional_aggregate || 0} 个聚合容器按设计不绑定`)
    : null;
  const storageSuffix = Number.isFinite(diagnostics?.storage_parameter_total)
    ? (english
      ? ` · packed storage elements ${formatQuantity(diagnostics.storage_parameter_total)}`
      : ` · packed storage 单元 ${formatQuantity(diagnostics.storage_parameter_total)}`)
    : "";
  const tensorSummary = diagnostics?.total_tensors == null
    ? null
    : boundTensors > 0
      ? (english ? `Bound ${boundTensors} / ${diagnostics.total_tensors} tensors` : `已绑定 ${boundTensors} / ${diagnostics.total_tensors} 张量`)
      : (english ? `Aggregate header truth: ${diagnostics.total_tensors} tensors` : `聚合 header 真值：${diagnostics.total_tensors} 张量`);
  const checkpointOnly = isCheckpointOnly(structure);
  const hasDiagnostics = Boolean(model && (model.banner || model.gapCount || model.ambiguousCount || model.unsupportedCount || model.warningCount || truthShow));
  if (!hasDiagnostics && !truthShow && !tensorSummary && !sourceRefSummary) return null;

  return <section className="diagnostics-panel" aria-label={english ? "Diagnostics" : "诊断"}>
    {!checkpointOnly && model?.unsupportedCount > 0 && <div className="diagnostics-banner diagnostics-banner-error" data-unsupported="1">{english ? "Unsupported structure" : "不支持的结构"}：{model.unsupported.map((entry) => diagText(entry, language)).join(" ")}</div>}
    {truthShow && <div className={`diagnostics-banner${truthTone === "error" ? " diagnostics-banner-error" : " diagnostics-banner-warn"}`} data-truth-source="1">{truthHeadline}{truth.error && <span> · {truth.error}</span>}{truth.meta && <span> · {truth.meta}</span>}</div>}
    {model?.banner && <div className={`diagnostics-banner${model.banner.skeleton ? " diagnostics-banner-warn" : ""}`}>{model.banner.text}</div>}
    {model?.warningCount > 0 && <details className="diagnostics-group diagnostics-group-warn"><summary>{english ? `Structure warnings (${model.warningCount})` : `结构告警（${model.warningCount}）`}</summary><ul>{model.warnings.map((entry, index) => <li key={`${entry.code}:${entry.field || index}`}>{entry.code}: {diagText(entry, language)}</li>)}</ul></details>}
    {model?.gapCount > 0 && <details className="diagnostics-group"><summary>{english ? `Checkpoint modules not declared by template (${model.gapCount})` : `checkpoint 有而模板未声明的模块（${model.gapCount}）`}</summary><ul>{model.gaps.slice(0, 50).map((gap) => <li key={gap}>{gap}</li>)}</ul>{model.gaps.length > 50 && <p className="diagnostics-more">{english ? `…and ${model.gaps.length - 50} more` : `…另有 ${model.gaps.length - 50} 项`}</p>}</details>}
    {model?.ambiguousCount > 0 && <details className="diagnostics-group diagnostics-group-error"><summary>{english ? `Ambiguous truth bindings (${model.ambiguousCount})` : `真值绑定歧义（${model.ambiguousCount}）——绑定已放弃，需检查映射表`}</summary><ul>{model.ambiguous.slice(0, 50).map((entry, index) => <li key={`${entry.template}.${index}`}>{entry.template} ⇐ {entry.candidates?.join(", ")}</li>)}</ul></details>}
    {tensorSummary && <p className="diagnostics-meta">{tensorSummary}{Number.isFinite(diagnostics.parameter_total) ? ` · ${formatQuantity(diagnostics.parameter_total)} params` : ""}{storageSuffix}</p>}
    {sourceRefSummary && <p className="diagnostics-meta" data-source-ref-summary="1">{sourceRefSummary}</p>}
  </section>;
}
