import { moduleSpec, withShapeDims } from "../base.js";
import { operatorSpec, sdpaAttentionModule } from "../../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../../operators/shapes.js";
import { visionDimensions } from "../../config/visionDims.js";
import { hfNamedClass, hfVisionAttr, recipeFlag, recipeValue } from "../../archs/index.js";
import { foldedLayerName } from "../foldedLayerName.js";
import { blockOpFactory, visionPackedSdpaOptions, visionShapeStrings } from "./common.js";

// Visual tower using visual.blocks.*, attn.qkv/proj, mlp.linear_fc1/2, and a
// learned pos_embed; distinct from the older visual.0 fused-QKV recipe.
export function blocksVisionTowerModule(normalized) {
  const id = hfVisionAttr(normalized);
  const d = visionDimensions(normalized);
  const { visual, qkv, q, scores, context, intermediate } = visionShapeStrings(d);
  const blockId = `${id}.blocks.0`;
  const visualShape = [-1, -1, d.hidden];
  const headShape = [-1, -1, d.heads, d.headDim];
  const op = blockOpFactory(blockId);
  const children = [
    op("block_input", "vision block input", "identity", [visual, visualShape],
      [visual, visualShape], { checkpoint_module: false }),
    op("norm1", "vision attention LayerNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("attn.qkv", "vision fused QKV projection", "linear",
      [visual, visualShape], [qkv, [-1, -1, 3 * d.qkvHiddenSize]],
      { bias: true, semantic_role: "vision_q_k_v_projection" }),
    op("attn.qkv_split", "vision QKV split", "attention_qkv_split",
      [qkv, [-1, -1, 3 * d.qkvHiddenSize]], [`${q}, ${q}, ${q}`, headShape], {
        checkpoint_module: false,
        split_sizes: [d.qkvHiddenSize, d.qkvHiddenSize, d.qkvHiddenSize],
      }),
    op("attn.qkv_reshape", "reshape vision QKV into heads", "identity",
      [`${q}, ${q}, ${q}`, headShape], [`${q}, ${q}, ${q}`, headShape],
      { checkpoint_module: false, view_transform: "reshape_heads" }),
    op("attn.rope", "vision rotary position embedding", "rope",
      [q, headShape], [q, headShape], {
        checkpoint_module: false, position_encoding: "rope_3d",
        semantic_role: "vision_query_key_rotation",
      }),
    sdpaAttentionModule(blockId, {
      attentionQuery: q, attentionKey: q, attentionValue: q,
      attentionScores: scores, attentionProbabilities: scores, attentionContext: context,
    }, {
      attentionQuery: d.q, attentionKey: d.q, attentionValue: d.q,
      attentionScores: d.scores, attentionProbabilities: d.scores, attentionContext: d.context,
    }, visionPackedSdpaOptions(normalized)),
    op("attn.context_merge", "merge vision attention heads", "identity",
      [context, d.context], [visual, visualShape],
      { checkpoint_module: false, view_transform: "transpose_reshape" }),
    op("attn.proj", "vision output projection", "linear",
      [visual, visualShape], [visual, visualShape],
      { bias: true, semantic_role: "vision_attention_output_projection" }),
    op("residual_attn", "vision attention residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("norm2", "vision MLP LayerNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("mlp.linear_fc1", "vision feed-forward projection", "linear",
      [visual, visualShape], [intermediate, [-1, -1, d.intermediate]], { bias: true }),
    op("mlp.act_fn", "vision GELU activation", "vision_activation",
      [intermediate, [-1, -1, d.intermediate]], [intermediate, [-1, -1, d.intermediate]]),
    op("mlp.linear_fc2", "vision feed-forward output projection", "linear",
      [intermediate, [-1, -1, d.intermediate]], [visual, visualShape], { bias: true }),
    op("residual_mlp", "vision MLP residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
  ];
  const block = withShapeDims(moduleSpec(blockId,
    foldedLayerName(0, normalized.visionLayers - 1, "Vision Block"),
    "vision-block-group", {
      class: hfNamedClass(normalized, "visionBlockClass", "VisionBlock"),
      modality: "vision", range: `0..${normalized.visionLayers - 1}`,
      dataflow_edges: [
        ["block_input", "norm1"], ["norm1", "attn.qkv"], ["attn.qkv", "attn.qkv_split"],
        ["attn.qkv_split", "attn.qkv_reshape"], ["attn.qkv_reshape", "attn.rope"],
        ["attn.qkv_reshape", "sdpa"], ["attn.rope", "sdpa"],
        ["sdpa", "attn.context_merge"], ["attn.context_merge", "attn.proj"],
        ["attn.proj", "residual_attn"], ["block_input", "residual_attn"],
        ["residual_attn", "norm2"], ["norm2", "mlp.linear_fc1"],
        ["mlp.linear_fc1", "mlp.act_fn"], ["mlp.act_fn", "mlp.linear_fc2"],
        ["mlp.linear_fc2", "residual_mlp"], ["residual_attn", "residual_mlp"],
      ],
      dataflow_edge_relations: [
        { from: "attn.qkv_reshape", to: "attn.rope", label: "Q, K" },
        { from: "attn.qkv_reshape", to: "sdpa", label: "V (unrotated)" },
        { from: "block_input", to: "residual_attn", label: "residual input" },
        { from: "residual_attn", to: "residual_mlp", label: "residual input" },
      ],
    }, children, normalized.visionLayers), visualShape, visualShape);
  const patch = operatorSpec(`${id}.patch_embed.proj`, "vision Conv3D patch embedding", "linear", {
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
    modality: "vision", vision_token_source: "patch_tokens",
    semantic_role: "patch_embedding", bias: true,
  }, { input: d.patchInput, output: d.visual });
  const positionCount = normalized.visionPositionCount || 0;
  const position = operatorSpec(`${id}.pos_embed`, "vision learned position embedding", "vision_position", {
    ...shapeFlow(visual, visual), modality: "vision", vision_token_source: "patch_tokens",
    position_encoding: "learned_absolute",
    interpolation: recipeValue(normalized, "visionPositionInterpolation"),
    interpolation_align_corners: recipeFlag(normalized, "visionPositionAlignCorners"),
    position_grid_source: recipeFlag(normalized, "visionPackedAttention") ? "grid_thw" : undefined,
    weightMatrices: positionCount > 0
      ? [{ class: "replicated", shape: [positionCount, d.hidden],
        out: positionCount, in: d.hidden, quantizable: false }]
      : undefined,
    position_weight_elements: positionCount * d.hidden || undefined,
  }, { input: d.visual, output: d.visual });
  const rotary = operatorSpec(`${id}.rotary_pos_emb`, "vision rotary position provider", "identity", {
    ...shapeFlow(visual, visual), modality: "vision", vision_token_source: "patch_tokens",
    checkpoint_module: false, position_encoding: "rope_3d", position_provider: true,
  }, { input: d.visual, output: d.visual });
  const mergerId = `${id}.merger`;
  const mergedWidth = d.mergedWidth;
  const mergedShape = `[batch, merged visual tokens, merged width=${mergedWidth}]`;
  const mergedVisual = `[batch, merged visual tokens, vision output=${normalized.visionOutputSize || d.hidden}]`;
  const disableMergerProj = Boolean(normalized.visionConfig?.disable_merger_proj);
  const mergerChildren = [
    operatorSpec(`${mergerId}.norm`, "vision merger LayerNorm", "rmsnorm", {
      ...shapeFlow(visual, visual), modality: "vision", vision_stage: "merger",
      affine_bias: true,
      norm_stage: recipeFlag(normalized, "visionMergerPostshuffleNorm") ? "post_shuffle" : "pre_shuffle",
    }, { input: d.visual, output: d.visual }),
    operatorSpec(`${mergerId}.patch_merge`, "vision patch merge", "vision_merge", {
      ...shapeFlow(visual, mergedShape), modality: "vision", vision_stage: "merger",
      checkpoint_module: false, merge_size: d.mergeSize,
    }, { input: d.visual, output: [-1, -1, mergedWidth] }),
    ...(!disableMergerProj ? [
      operatorSpec(`${mergerId}.linear_fc1`, "vision merger projection", "linear", {
        ...shapeFlow(mergedShape, mergedShape), modality: "vision", vision_stage: "merger", bias: true,
      }, { input: [-1, -1, mergedWidth], output: [-1, -1, mergedWidth] }),
      operatorSpec(`${mergerId}.act_fn`, "vision merger GELU", "vision_activation", {
        ...shapeFlow(mergedShape, mergedShape), modality: "vision", vision_stage: "merger",
      }, { input: [-1, -1, mergedWidth], output: [-1, -1, mergedWidth] }),
      operatorSpec(`${mergerId}.linear_fc2`, "vision merger output projection", "linear", {
        ...shapeFlow(mergedShape, mergedVisual), modality: "vision", vision_stage: "merger", bias: true,
      }, { input: [-1, -1, mergedWidth], output: [-1, -1, normalized.visionOutputSize || d.hidden] }),
    ] : []),
  ];
  const genericMerger = moduleSpec(mergerId, "Vision Merger", "vision-merger", {
    class: hfNamedClass(normalized, "patchMergerClass", "VisionPatchMerger"),
    modality: "vision",
    dataflow_edges: disableMergerProj
      ? [["norm", "patch_merge"]]
      : [
          ["norm", "patch_merge"], ["patch_merge", "linear_fc1"],
          ["linear_fc1", "act_fn"], ["act_fn", "linear_fc2"],
        ],
  }, mergerChildren, undefined);
  const towerChildren = [patch, position, rotary, block, genericMerger];
  return withShapeDims(moduleSpec(id, "Vision Tower", "vision-encoder", {
    class: hfNamedClass(normalized, "visionModelClass", "VisionModel"),
    modality: "vision", num_hidden_layers: normalized.visionLayers,
    num_attention_heads: d.heads, hidden_size: d.hidden,
    dataflow_edges: [
      ["patch_embed.proj", "pos_embed"], ["pos_embed", "blocks.0"],
      ["rotary_pos_emb", "blocks.0"], ["blocks.0", "merger"],
    ],
    dataflow_edge_relations: [
      { from: "rotary_pos_emb", to: "blocks.0",
        relation: "index-control", label: "3D rotary frequencies" },
    ],
    ...shapeFlow(tensorShapes(normalized).visionInput, `[batch, merged visual tokens, vision output=${normalized.visionOutputSize || d.hidden}]`),
  }, towerChildren, normalized.visionLayers),
    [-1, -1, -1, -1, -1], d.mergedVisual);
}
