// Shared config normalization primitives (numeric parsing, head-dim derivation, key lists).

export const LAYER_KEYS = ["num_hidden_layers", "num_layers", "n_layer", "n_layers"];
export const HIDDEN_KEYS = ["hidden_size", "dim", "d_model"];

/** Return the first finite numeric value (or numeric string) among `keys` on `config`. */
export function firstNumber(config, keys) {
  for (const key of keys) {
    const value = config?.[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return undefined;
}

/** Derive head dimension from hidden size and attention head count when both are positive. */
export function derivedHeadDim(hiddenSize, attentionHeads) {
  if (!hiddenSize || !attentionHeads) return undefined;
  return hiddenSize / attentionHeads;
}
