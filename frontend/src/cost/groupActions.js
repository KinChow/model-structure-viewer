// Pure formula-group cost aggregation (no i18n / UI dependency).
import { FORMULAS } from "../structure/operators/formulas/index.js";
import { addNullable, extractComputeDtypes, mergeComputeDtypes } from "./nullable.js";

/**
 * Group leaf compute_macs by FORMULAS.group (gemm/attention/moe/layernorm/...),
 * sorted descending by MACs. Returns [] if compute is incomplete.
 */
export function costByFormulaGroup(cost) {
  if (!cost?.computeComplete) return [];
  const rows = cost?.nodes || [];
  const byGroup = new Map();
  let total = 0;
  for (const row of rows) {
    const macs = row?.compute_macs;
    if (!(macs > 0)) continue;
    const operatorId = String(row?.node?.attributes?.operator_id || "").toLowerCase();
    const group = FORMULAS[operatorId]?.group || "other";
    byGroup.set(group, (byGroup.get(group) || 0) + macs);
    total += macs;
  }
  return [...byGroup.entries()]
    .map(([group, macs]) => ({ group, macs, pct: total > 0 ? macs / total : 0 }))
    .sort((left, right) => right.macs - left.macs);
}

/**
 * Aggregate full leaf action vectors (matrix/vector/sfu/bytes/computeDtypes)
 * by FORMULAS.group with strict null propagation (unknown never becomes 0).
 */
export function actionsByFormulaGroup(cost) {
  if (!cost?.computeComplete) return [];
  const rows = cost?.nodes || [];
  const byGroup = new Map();
  const empty = () => ({
    matrix: 0,
    vector: 0,
    sfu: 0,
    bytes: { weights: 0, actIn: 0, actOut: 0, kvRead: 0, indexRead: 0 },
    computeDtypes: {},
    commBytes: 0,
  });
  for (const row of rows) {
    const a = row?.actions;
    if (!a) continue;
    const operatorId = String(row?.node?.attributes?.operator_id || "").toLowerCase();
    const group = FORMULAS[operatorId]?.group || "other";
    const acc = byGroup.get(group) || empty();
    acc.matrix = addNullable(acc.matrix, a.matrix);
    acc.vector = addNullable(acc.vector, a.vector);
    acc.sfu = addNullable(acc.sfu, a.sfu);
    acc.bytes.weights = addNullable(acc.bytes.weights, a.bytes?.weights);
    acc.bytes.actIn = addNullable(acc.bytes.actIn, a.bytes?.actIn);
    acc.bytes.actOut = addNullable(acc.bytes.actOut, a.bytes?.actOut);
    acc.bytes.kvRead = addNullable(
      acc.bytes.kvRead,
      a.bytes && Object.hasOwn(a.bytes, "kvRead") ? a.bytes.kvRead : 0,
    );
    acc.bytes.indexRead = addNullable(
      acc.bytes.indexRead,
      a.bytes && Object.hasOwn(a.bytes, "indexRead") ? a.bytes.indexRead : 0,
    );
    acc.computeDtypes = mergeComputeDtypes(acc.computeDtypes, extractComputeDtypes(a));
    byGroup.set(group, acc);
  }
  return [...byGroup.entries()]
    .map(([group, actions]) => ({ group, actions }))
    .sort((left, right) => (right.actions.matrix ?? -1) - (left.actions.matrix ?? -1));
}
