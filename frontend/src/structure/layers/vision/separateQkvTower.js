import { moduleSpec, withShapeDims } from "../base.js";
import { operatorSpec, sdpaAttentionModule } from "../../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../../operators/shapes.js";
import { visionDimensions } from "../../config/visionDims.js";
import { hfNamedClass, hfVisionAttr } from "../../archs/index.js";
import { foldedLayerName } from "../foldedLayerName.js";
import { blockOpFactory, visionPackedSdpaOptions, visionShapeStrings } from "./common.js";

// CLIP-style vision tower with Conv3d patch embedding, a tower-level LayerNorm,
// separate q/k/v projections, axial 3D RoPE, and LayerNorm pre-norm residual blocks.
// Keep exact checkpoint paths here instead of guessing whether attention is fused.
export function separateQkvVisionTowerModule(normalized) {
  const id = hfVisionAttr(normalized);
  const d = visionDimensions(normalized);
  const { visual, q, scores, context, intermediate } = visionShapeStrings(d);
  const blockId = `${id}.layers.0`;
  const visualShape = [-1, -1, d.hidden];
  const headShape = [-1, -1, d.heads, d.headDim];
  const op = blockOpFactory(blockId);
  const children = [
    op("layers_input", "vision encoder layer input", "identity", [visual, visualShape],
      [visual, visualShape], { checkpoint_module: false }),
    op("layer_norm1", "vision attention LayerNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("self_attn.q_proj", "vision query projection", "linear", [visual, visualShape],
      [visualShape, visualShape], { bias: true, semantic_role: "vision_query_projection" }),
    op("self_attn.k_proj", "vision key projection", "linear", [visual, visualShape],
      [visualShape, visualShape], { bias: true, semantic_role: "vision_key_projection" }),
    op("self_attn.v_proj", "vision value projection", "linear", [visual, visualShape],
      [visualShape, visualShape], { bias: true, semantic_role: "vision_value_projection" }),
    op("self_attn.q_reshape", "reshape query into heads", "identity", [visual, visualShape],
      [q, headShape], { checkpoint_module: false, view_transform: "reshape_heads" }),
    op("self_attn.k_reshape", "reshape key into heads", "identity", [visual, visualShape],
      [q, headShape], { checkpoint_module: false, view_transform: "reshape_heads" }),
    op("self_attn.v_reshape", "reshape value into heads", "identity", [visual, visualShape],
      [q, headShape], { checkpoint_module: false, view_transform: "reshape_heads" }),
    op("self_attn.rope", "vision axial 3D rotary position embedding", "rope",
      [q, headShape], [q, headShape], {
        checkpoint_module: false, position_encoding: "rope_axial_3d",
        partial_rotary_factor: 1, semantic_role: "vision_query_key_rotation",
      }),
    sdpaAttentionModule(`${blockId}.self_attn`, {
      attentionQuery: q, attentionKey: q, attentionValue: q,
      attentionScores: scores, attentionProbabilities: scores, attentionContext: context,
    }, {
      attentionQuery: d.q, attentionKey: d.q, attentionValue: d.q,
      attentionScores: d.scores, attentionProbabilities: d.scores, attentionContext: d.context,
    }, visionPackedSdpaOptions(normalized)),
    op("self_attn.context_merge", "merge vision attention heads", "identity",
      [context, d.context], [visual, visualShape], {
        checkpoint_module: false, view_transform: "transpose_reshape",
      }),
    op("self_attn.out_proj", "vision output projection", "linear",
      [visual, visualShape], [visual, visualShape], { bias: true, semantic_role: "vision_attention_output_projection" }),
    op("layer_norm2", "vision MLP LayerNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape], { affine_bias: true }),
    op("mlp.fc1", "vision feed-forward projection", "linear",
      [visual, visualShape], [intermediate, [-1, -1, d.intermediate]], { bias: true }),
    op("mlp.activation", "vision GELU activation", "vision_activation",
      [intermediate, [-1, -1, d.intermediate]], [intermediate, [-1, -1, d.intermediate]]),
    op("mlp.fc2", "vision feed-forward output projection", "linear",
      [intermediate, [-1, -1, d.intermediate]], [visual, visualShape], { bias: true }),
    op("residual_attn", "vision attention residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("residual_mlp", "vision MLP residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
  ];
  const block = withShapeDims(moduleSpec(blockId,
    foldedLayerName(0, normalized.visionLayers - 1, "Vision Encoder Layer"),
    "vision-block-group", {
      class: hfNamedClass(normalized, "visionBlockClass", "VisionEncoderLayer"),
      modality: "vision", range: `0..${normalized.visionLayers - 1}`,
      dataflow_edges: [
        ["layers_input", "layer_norm1"],
        ["layer_norm1", "self_attn.q_proj"], ["layer_norm1", "self_attn.k_proj"],
        ["layer_norm1", "self_attn.v_proj"],
        ["self_attn.q_proj", "self_attn.q_reshape"], ["self_attn.k_proj", "self_attn.k_reshape"],
        ["self_attn.v_proj", "self_attn.v_reshape"],
        ["self_attn.q_reshape", "self_attn.rope"], ["self_attn.k_reshape", "self_attn.rope"],
        ["self_attn.v_reshape", "self_attn.sdpa"], ["self_attn.rope", "self_attn.sdpa"],
        ["self_attn.sdpa", "self_attn.context_merge"],
        ["self_attn.context_merge", "self_attn.out_proj"],
        ["self_attn.out_proj", "residual_attn"], ["layers_input", "residual_attn"],
        ["residual_attn", "layer_norm2"], ["layer_norm2", "mlp.fc1"],
        ["mlp.fc1", "mlp.activation"], ["mlp.activation", "mlp.fc2"],
        ["mlp.fc2", "residual_mlp"], ["residual_attn", "residual_mlp"],
      ],
      dataflow_edge_relations: [
        { from: "self_attn.q_reshape", to: "self_attn.rope", label: "Q" },
        { from: "self_attn.k_reshape", to: "self_attn.rope", label: "K" },
        { from: "self_attn.v_reshape", to: "self_attn.sdpa", label: "V (unrotated)" },
        { from: "layers_input", to: "residual_attn", label: "residual input" },
        { from: "residual_attn", to: "residual_mlp", label: "residual input" },
      ],
    }, children, normalized.visionLayers), visualShape, visualShape);
  const patch = operatorSpec(`${id}.embeddings.proj`, "vision Conv3D patch embedding", "linear", {
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
    modality: "vision", vision_token_source: "patch_tokens",
    semantic_role: "patch_embedding", bias: false,
  }, { input: d.patchInput, output: d.visual });
  const preNorm = operatorSpec(`${id}.pre_layrnorm`, "vision tower LayerNorm", "rmsnorm", {
    ...shapeFlow(visual, visual), modality: "vision",
    vision_token_source: "patch_tokens", affine_bias: true,
  }, { input: d.visual, output: d.visual });
  // This object produces the position angles; the per-layer rope leaf owns
  // the actual Q/K rotation. Billing both as "rope" would double the work.
  const rotary = operatorSpec(`${id}.rotary_emb`, "vision axial position angles", "identity", {
    ...shapeFlow(visual, visual), modality: "vision",
    vision_token_source: "patch_tokens", checkpoint_module: false,
    position_encoding: "rope_axial_3d", semantic_role: "vision_position_provider",
    position_provider: true,
  }, { input: d.visual, output: d.visual });
  return withShapeDims(moduleSpec(id, "Vision Tower", "vision-encoder", {
    class: hfNamedClass(normalized, "visionModelClass", "VisionModel"),
    modality: "vision", num_hidden_layers: normalized.visionLayers,
    num_attention_heads: d.heads, hidden_size: d.hidden,
    dataflow_edges: [
      ["embeddings.proj", "pre_layrnorm"],
      ["pre_layrnorm", "layers.0"],
      ["rotary_emb", "layers.0"],
    ],
    dataflow_edge_relations: [
      { from: "rotary_emb", to: "layers.0",
        relation: "index-control", label: "axial position angles" },
    ],
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
  }, [patch, preNorm, rotary, block], normalized.visionLayers),
    [-1, -1, -1, -1, -1], d.visual);
}
