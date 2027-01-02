// Formula registry & action-vector unit consistency contract.
// Verifies 1-to-1 alignment between FORMULAS, FROM_NODE, FORMULA_GROUPS,
// required metadata fields, and non-negative finite action units.
import { FORMULAS, FORMULA_GROUPS, UNGROUPED_FORMULAS } from "./index.js";
import { FROM_NODE } from "./fromNode.js";

function isNonNegativeFiniteOrNull(value) {
  return value === null || (typeof value === "number" && Number.isFinite(value) && value >= 0);
}

/** Validate that a formula action-count result adheres to the unit contract. */
export function validateActionCounts(counts) {
  if (counts === null) return { ok: true, errors: [] };
  const errors = [];
  if (!counts || typeof counts !== "object") {
    return { ok: false, errors: ["counts must be an object or null"] };
  }
  for (const field of ["matrix", "vector", "sfu"]) {
    if (!isNonNegativeFiniteOrNull(counts[field])) {
      errors.push(`invalid ${field}: ${counts[field]}`);
    }
  }
  if (!counts.bytes || typeof counts.bytes !== "object") {
    errors.push("missing bytes object");
  } else {
    for (const field of ["weights", "actIn", "actOut"]) {
      if (!isNonNegativeFiniteOrNull(counts.bytes[field])) {
        errors.push(`invalid bytes.${field}: ${counts.bytes[field]}`);
      }
    }
    for (const optional of ["kvRead", "indexRead"]) {
      if (Object.hasOwn(counts.bytes, optional) && !isNonNegativeFiniteOrNull(counts.bytes[optional])) {
        errors.push(`invalid bytes.${optional}: ${counts.bytes[optional]}`);
      }
    }
  }
  return { ok: errors.length === 0, errors };
}

/** Validate structural & wiring consistency across FORMULAS, FROM_NODE, and FORMULA_GROUPS. */
export function validateFormulaRegistry() {
  const errors = [];
  const formulaIds = Object.keys(FORMULAS);
  const fromNodeIds = Object.keys(FROM_NODE);
  const allowedGroups = new Set(Object.keys(FORMULA_GROUPS));

  for (const id of formulaIds) {
    const entry = FORMULAS[id];
    if (!entry.title || typeof entry.title !== "string") errors.push(`${id}: missing title`);
    if (!entry.formula || typeof entry.formula !== "string") errors.push(`${id}: missing formula`);
    if (!entry.explanation || typeof entry.explanation !== "string") errors.push(`${id}: missing explanation`);
    if (!Array.isArray(entry.inputs) || entry.inputs.length === 0) errors.push(`${id}: missing inputs`);
    if (!Array.isArray(entry.outputs) || entry.outputs.length === 0) errors.push(`${id}: missing outputs`);
    if (typeof entry.counts !== "function") errors.push(`${id}: missing counts function`);
    if (typeof entry.fromNode !== "function") errors.push(`${id}: missing fromNode function`);
    if (!UNGROUPED_FORMULAS.has(id) && !allowedGroups.has(entry.group)) {
      errors.push(`${id}: invalid or missing group (${entry.group})`);
    }
  }
  for (const id of fromNodeIds) {
    if (!Object.hasOwn(FORMULAS, id)) {
      errors.push(`orphan FROM_NODE extractor without FORMULAS entry: ${id}`);
    }
  }
  return {
    ok: errors.length === 0,
    totalFormulas: formulaIds.length,
    errors,
  };
}
