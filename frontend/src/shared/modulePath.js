// Only strip HF named_modules root wrappers (model. / language_model.).
// Mirrors transformers PreTrainedModel attaching the backbone at self.model.
const PATH_WRAPPERS = new Set(["model", "language_model"]);

/** Shared regex matching canonical decoder layer indices across structure and cost layers. */
export const LAYER_INDEX_RE = /(?:^|\.)(?:layers|language_model|decoder)\.(\d+)(?:\.|$)/;

export function canonicalModulePath(value) {
  const parts = String(value || "").split(".").filter(Boolean);
  while (parts.length > 0 && PATH_WRAPPERS.has(parts[0])) parts.shift();
  return parts.join(".");
}
