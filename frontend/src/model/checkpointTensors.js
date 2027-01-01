/** 过滤非张量 key（safetensors 元数据 / bitsandbytes 量化状态）。 */
export function isTensorKey(name) {
  if (name.startsWith("__")) return false;
  if (name.startsWith("bitsandbytes__")) return false;
  return true;
}

const MTP_NAME = /(^|\.)(?:mtp|dfly_layers)(\.|$)/;
const LAYER_INDEX = /(^|\.)layers\.(\d+)(?:\.|$)/;

/**
 * checkpoint 里实际有多少 MTP 张量。对标 vLLM load_weights：
 * 扫 safetensors header 的 name，不看 config.use_mtp。
 * - `mtp.{i}.`（V4 / MiniMax / Qwen）
 * - `layers.{n}` 且 n ≥ num_hidden_layers（V3 把 MTP 编进越界层号）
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
