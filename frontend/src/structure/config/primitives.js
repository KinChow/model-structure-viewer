// Shared config normalization & validation primitives (single source of truth
// for field alias lists, numeric parsing, and head-dim derivation).

export const LAYER_KEYS = ["num_hidden_layers", "num_layers", "n_layer", "n_layers"];
export const HIDDEN_KEYS = ["hidden_size", "dim", "d_model"];
export const HEAD_KEYS = ["num_attention_heads", "n_heads", "attention_heads"];
export const KV_HEAD_KEYS = ["num_key_value_heads", "n_kv_heads", "kv_heads"];
export const HEAD_DIM_KEYS = ["head_dim", "attention_head_dim"];
export const INTERMEDIATE_KEYS = ["intermediate_size", "ffn_hidden_size"];
export const MOE_INTERMEDIATE_KEYS = ["moe_intermediate_size", "expert_intermediate_size"];
export const EXPERT_KEYS = ["num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"];
export const EXPERTS_PER_TOKEN_KEYS = ["num_experts_per_tok", "num_experts_per_token", "moe_top_k"];
export const LINEAR_KEY_HEADS_KEYS = ["linear_num_key_heads", "linear_key_heads"];
export const LINEAR_VALUE_HEADS_KEYS = ["linear_num_value_heads", "linear_value_heads"];
export const LINEAR_KEY_DIM_KEYS = ["linear_key_head_dim", "linear_head_dim"];
export const LINEAR_VALUE_DIM_KEYS = ["linear_value_head_dim", "linear_head_dim"];
export const VISION_LAYER_KEYS = [...LAYER_KEYS, "depth", "vt_num_hidden_layers"];
export const VISION_HIDDEN_KEYS = [...HIDDEN_KEYS, "vt_hidden_size"];
export const VISION_HEAD_KEYS = ["num_heads", "num_attention_heads", "vt_num_attention_heads"];
export const VISION_INTERMEDIATE_KEYS = ["intermediate_size", "vt_intermediate_size"];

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

/** Parse a boolean config flag strictly so string "false" is never treated as truthy. */
export function strictBoolean(value, fallback = false) {
  if (typeof value === "boolean") return value;
  if (typeof value === "string") {
    const lower = value.trim().toLowerCase();
    if (lower === "true") return true;
    if (lower === "false") return false;
  }
  return fallback;
}
