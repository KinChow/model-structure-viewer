// Vision tower and perceive projector for HYV4FlashForConditionalGeneration.
import { moduleSpec, withShapeDims } from "../layers/base.js";
import { foldedLayerName } from "../layers/foldedLayerName.js";
import { operatorSpec, sdpaAttentionModule, weightMatrixDecl } from "../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../operators/shapes.js";
import { visionDimensions } from "../config/visionDims.js";

export function hyVisionTowerModule(normalized) {
  const id = "vit";
  const d = visionDimensions(normalized);
  const hidden = d.hidden;
  const heads = d.heads;
  const headDim = d.headDim;
  const intermediate = d.intermediate;
  const layers = normalized.visionLayers || 0;
  const textHidden = normalized.hiddenSize || 0;
  const mergeSize = d.mergeSize || 2;
  const mergedWidth = hidden * mergeSize * mergeSize;
  const visual = `[batch, visual tokens, vision hidden=${hidden}]`;
  const q = `[batch, visual tokens, vision heads=${heads}, head dim=${headDim}]`;
  const scores = `[batch, vision heads=${heads}, visual tokens, visual tokens]`;
  const context = q;
  const inter = `[batch, visual tokens, vision intermediate=${intermediate}]`;
  const visualShape = [-1, -1, hidden];
  const headShape = [-1, -1, heads, headDim];
  const blockId = `${id}.layers.0`;
  const op = (suffix, name, opId, inPair, outPair, attrs = {}) => operatorSpec(
    `${blockId}.${suffix}`,
    name,
    opId,
    { ...shapeFlow(inPair[0], outPair[0]), modality: "vision", vision_token_source: "patch_tokens", ...attrs },
    { input: inPair[1], output: outPair[1] },
  );
  const blockChildren = [
    op("block_input", "vision block input", "identity", [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("input_layernorm", "vision input LayerNorm", "rmsnorm", [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("self_attn.q_proj", "vision Q projection", "linear", [visual, visualShape], [q, headShape], { bias: true }),
    op("self_attn.k_proj", "vision K projection", "linear", [visual, visualShape], [q, headShape], { bias: true }),
    op("self_attn.v_proj", "vision V projection", "linear", [visual, visualShape], [q, headShape], { bias: true }),
    op("self_attn.rope", "vision 2D RoPE", "rope", [q, headShape], [q, headShape], { checkpoint_module: false, position_encoding: "rope_2d" }),
    sdpaAttentionModule(blockId, {
      attentionQuery: q, attentionKey: q, attentionValue: q,
      attentionScores: scores, attentionProbabilities: scores, attentionContext: context,
    }, {
      attentionQuery: headShape, attentionKey: headShape, attentionValue: headShape,
      attentionScores: d.scores, attentionProbabilities: d.scores, attentionContext: headShape,
    }, { modality: "vision", attention_mask_kind: "bidirectional", vision_token_source: "patch_tokens" }),
    op("self_attn.o_proj", "vision output projection", "linear", [context, headShape], [visual, visualShape], { bias: true }),
    op("residual_attn", "vision attention residual add", "residual_add", [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("post_attention_layernorm", "vision post-attention LayerNorm", "rmsnorm", [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("mlp.dense_h_to_4h", "vision MLP up projection", "linear", [visual, visualShape], [inter, [-1, -1, intermediate]], { bias: true }),
    op("mlp.act", "vision MLP GELU", "vision_activation", [inter, [-1, -1, intermediate]], [inter, [-1, -1, intermediate]]),
    op("mlp.dense_4h_to_h", "vision MLP down projection", "linear", [inter, [-1, -1, intermediate]], [visual, visualShape], { bias: true }),
    op("residual_mlp", "vision MLP residual add", "residual_add", [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
  ];
  const block = withShapeDims(moduleSpec(
    blockId,
    foldedLayerName(0, layers - 1, "Vision Layer"),
    "vision-block-group",
    {
      class: "HYV4VisionLayer",
      modality: "vision",
      range: `0..${layers - 1}`,
      dataflow_edges: [
        ["block_input", "input_layernorm"],
        ["input_layernorm", "self_attn.q_proj"], ["input_layernorm", "self_attn.k_proj"], ["input_layernorm", "self_attn.v_proj"],
        ["self_attn.q_proj", "self_attn.rope"], ["self_attn.k_proj", "self_attn.rope"],
        ["self_attn.rope", "sdpa"], ["self_attn.v_proj", "sdpa"],
        ["sdpa", "self_attn.o_proj"], ["self_attn.o_proj", "residual_attn"], ["block_input", "residual_attn"],
        ["residual_attn", "post_attention_layernorm"], ["post_attention_layernorm", "mlp.dense_h_to_4h"],
        ["mlp.dense_h_to_4h", "mlp.act"], ["mlp.act", "mlp.dense_4h_to_h"],
        ["mlp.dense_4h_to_h", "residual_mlp"], ["residual_attn", "residual_mlp"],
      ],
    },
    blockChildren,
    layers,
  ), visualShape, visualShape);
  const patch = operatorSpec(`${id}.embeddings.patch_embedding`, "vision Conv2D patch embedding", "linear", {
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
    modality: "vision",
    vision_token_source: "patch_tokens",
    semantic_role: "patch_embedding",
    bias: true,
    weightMatrices: [
      weightMatrixDecl("replicated", { shape: [hidden, (d.channels || 3) * (d.patchSize || 16) * (d.patchSize || 16)] }),
      weightMatrixDecl("replicated", { shape: [hidden], quantizable: false }),
    ],
  }, { input: [-1, -1, (d.channels || 3) * (d.patchSize || 16) * (d.patchSize || 16)], output: visualShape });
  const posCount = (normalized.visionConfig?.max_vit_seq_len || 16384) + 1;
  const pos = operatorSpec(`${id}.embeddings.position_embedding`, "vision learned position embedding", "vision_position", {
    ...shapeFlow(visual, visual),
    modality: "vision",
    vision_token_source: "patch_tokens",
    position_encoding: "learned_absolute",
    weightMatrices: [weightMatrixDecl("replicated", { shape: [posCount, hidden], quantizable: false })],
    position_weight_elements: posCount * hidden,
  }, { input: visualShape, output: visualShape });
  const perceive = moduleSpec(`${id}.perceive`, "Vision Perceive Projector", "vision-merger", {
    class: "HYV4PerceiveAdapter",
    modality: "vision",
    dataflow_edges: [["norm", "proj.0"], ["proj.0", "act"], ["act", "proj.2"]],
  }, [
    operatorSpec(`${id}.perceive.norm`, "perceive RMSNorm", "rmsnorm", {
      ...shapeFlow(visual, visual), modality: "vision", vision_stage: "merger",
    }, { input: visualShape, output: visualShape }),
    operatorSpec(`${id}.perceive.proj.0`, "perceive 2x2 downsample projection", "linear", {
      ...shapeFlow(visual, `[batch, merged visual tokens, width=${mergedWidth}]`),
      modality: "vision", vision_stage: "merger", bias: true, merge_size: mergeSize,
    }, { input: [-1, -1, mergedWidth], output: [-1, -1, mergedWidth] }),
    operatorSpec(`${id}.perceive.act`, "perceive GELU", "vision_activation", {
      ...shapeFlow(`[batch, merged visual tokens, width=${mergedWidth}]`, `[batch, merged visual tokens, width=${mergedWidth}]`),
      modality: "vision", vision_stage: "merger",
    }, { input: [-1, -1, mergedWidth], output: [-1, -1, mergedWidth] }),
    operatorSpec(`${id}.perceive.proj.2`, "perceive text projection", "linear", {
      ...shapeFlow(`[batch, merged visual tokens, width=${mergedWidth}]`, `[batch, merged visual tokens, hidden=${textHidden}]`),
      modality: "vision", vision_stage: "merger", bias: true,
    }, { input: [-1, -1, mergedWidth], output: [-1, -1, textHidden] }),
  ]);
  return withShapeDims(moduleSpec(
    id,
    "Vision Tower",
    "vision-encoder",
    {
      class: "HYV4VisionModel",
      modality: "vision",
      num_hidden_layers: layers,
      num_attention_heads: heads,
      hidden_size: hidden,
      dataflow_edges: [
        ["embeddings.patch_embedding", "embeddings.position_embedding"],
        ["embeddings.position_embedding", "layers.0"],
        ["layers.0", "perceive"],
      ],
      ...shapeFlow(tensorShapes(normalized).visionInput, `[batch, merged visual tokens, hidden=${textHidden}]`),
    },
    [patch, pos, block, perceive],
    layers,
  ), [-1, -1, -1, -1, -1], [-1, -1, textHidden]);
}
