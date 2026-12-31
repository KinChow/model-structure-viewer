import { operatorSpec } from "../../operators/ops/index.js";
import { shapeFlow } from "../../operators/shapes.js";
import { recipeFlag } from "../../archs/index.js";

/** Shared readable shape descriptions for vision tower sub-modules. */
export function visionShapeStrings(d) {
  return {
    visual: `[batch, visual tokens, vision hidden size=${d.hidden}]`,
    qkv: `[batch, visual tokens, fused qkv=${3 * d.qkvHiddenSize}]`,
    q: `[batch, visual tokens, vision heads=${d.heads}, head dimension=${d.headDim}]`,
    scores: `[batch, vision heads=${d.heads}, query visual tokens, key visual tokens]`,
    context: `[batch, visual tokens, vision heads=${d.heads}, head dimension=${d.headDim}]`,
    intermediate: `[batch, visual tokens, vision intermediate=${d.intermediate}]`,
  };
}

/** Build an operator spec factory scoped to a vision encoder block prefix. */
export function blockOpFactory(blockId) {
  return (suffix, name, kind, input, output, attributes = {}) =>
    operatorSpec(`${blockId}.${suffix}`, name, kind, {
      ...shapeFlow(input[0], output[0]),
      modality: "vision",
      vision_token_source: "patch_tokens",
      ...attributes,
    }, { input: input[1], output: output[1] });
}

/** Shared SDPA attention attributes for vision encoder blocks. */
export function visionPackedSdpaOptions(normalized) {
  const packed = recipeFlag(normalized, "visionPackedAttention");
  const attentionSequenceSource = packed ? "grid_thw" : undefined;
  return {
    scores: {
      attention_kind: "vision",
      packed_variable_length: packed,
      attention_sequence_source: attentionSequenceSource,
    },
    context: {
      attention_kind: "vision",
      packed_variable_length: packed,
      attention_sequence_source: attentionSequenceSource,
    },
    modality: "vision",
    attention_mask_kind: "bidirectional",
    vision_token_source: "patch_tokens",
  };
}
