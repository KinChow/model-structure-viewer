// Pure checkpoint tensor key predicates shared by structure/ and model/.
// No network, filesystem, or UI dependencies.

/** Filter non-tensor keys (safetensors metadata / bitsandbytes quantization state). */
export function isTensorKey(name) {
  if (name.startsWith("__")) return false;
  if (name.startsWith("bitsandbytes__")) return false;
  return true;
}

const MTP_NAME = /(^|\.)(?:mtp|dfly_layers)(\.|$)/;
const LAYER_INDEX = /(^|\.)layers\.(\d+)(?:\.|$)/;

/**
 * Count actual MTP tensors present in checkpoint headers.
 * - `mtp.{i}.` / `dfly_layers.{i}.` prefixes
 * - out-of-range `layers.{n}` where n >= num_hidden_layers
 */
export function mtpTensorCount(tensors, { hiddenLayers } = {}) {
  const layers = Number.isFinite(hiddenLayers) && hiddenLayers > 0 ? hiddenLayers : null;
  let count = 0;
  for (const tensor of tensors || []) {
    const name = String(tensor?.name || tensor || "");
    if (MTP_NAME.test(name)) {
      count += 1;
      continue;
    }
    if (layers == null) continue;
    const match = name.match(LAYER_INDEX);
    if (match && Number(match[2]) >= layers) count += 1;
  }
  return count;
}
