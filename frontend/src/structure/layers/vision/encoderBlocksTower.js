import { moduleSpec, withShapeDims } from "../base.js";
import { operatorSpec, sdpaAttentionModule } from "../../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../../operators/shapes.js";
import { visionDimensions } from "../../config/visionDims.js";
import { hfNamedClass, hfVisionAttr } from "../../archs/index.js";
import { foldedLayerName } from "../foldedLayerName.js";
import { blockOpFactory, visionPackedSdpaOptions, visionShapeStrings } from "./common.js";

// 3D visual tower whose checkpoint uses patch_embed.proj + learnable
// divided-fixed position weights, encoder.blocks, wqkv/wo, RMSNorm blocks,
// and encoder.final_layernorm.
export function encoderBlocksVitTowerModule(normalized) {
  const id = hfVisionAttr(normalized);
  const d = visionDimensions(normalized);
  const { visual, qkv, q, scores, context, intermediate } = visionShapeStrings(d);
  const attentionMerged = `[batch, visual tokens, attention width=${d.qkvHiddenSize}]`;
  const blockId = `${id}.encoder.blocks.0`;
  const visualShape = [-1, -1, d.hidden];
  const qShape = [-1, -1, d.heads, d.headDim];
  const op = blockOpFactory(blockId);
  const children = [
    op("block_input", "vision encoder block input", "identity",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("norm0", "vision attention RMSNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape]),
    op("wqkv", "vision fused QKV projection", "linear",
      [visual, visualShape], [qkv, [-1, -1, 3 * d.qkvHiddenSize]],
      { bias: false, semantic_role: "vision_q_k_v_projection" }),
    op("qkv_split", "vision QKV split", "attention_qkv_split",
      [qkv, [-1, -1, 3 * d.qkvHiddenSize]],
      [`${q}, ${q}, ${q}`, qShape], {
        checkpoint_module: false,
        split_sizes: [d.qkvHiddenSize, d.qkvHiddenSize, d.qkvHiddenSize],
      }),
    op("qkv_reshape", "reshape vision QKV into heads", "identity",
      [`${q}, ${q}, ${q}`, qShape], [`${q}, ${q}, ${q}`, qShape],
      { checkpoint_module: false, view_transform: "reshape_heads" }),
    op("rope", "vision 2D rotary position embedding", "rope",
      [q, qShape], [q, qShape], {
        checkpoint_module: false, position_encoding: "rope_2d",
        semantic_role: "vision_query_key_rotation",
      }),
    sdpaAttentionModule(blockId, {
      attentionQuery: q, attentionKey: q, attentionValue: q,
      attentionScores: scores, attentionProbabilities: scores, attentionContext: context,
    }, {
      attentionQuery: d.q, attentionKey: d.q, attentionValue: d.q,
      attentionScores: d.scores, attentionProbabilities: d.scores, attentionContext: d.context,
    }, visionPackedSdpaOptions(normalized)),
    op("context_merge", "merge vision attention heads", "identity",
      [context, d.context], [attentionMerged, [-1, -1, d.qkvHiddenSize]],
      { checkpoint_module: false, view_transform: "transpose_reshape" }),
    op("wo", "vision output projection", "linear",
      [attentionMerged, [-1, -1, d.qkvHiddenSize]], [visual, visualShape],
      { bias: false, semantic_role: "vision_attention_output_projection" }),
    op("residual_attn", "vision attention residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
    op("norm1", "vision MLP RMSNorm", "rmsnorm",
      [visual, visualShape], [visual, visualShape]),
    op("mlp.fc0", "vision feed-forward projection", "linear",
      [visual, visualShape], [intermediate, [-1, -1, d.intermediate]], { bias: false }),
    op("mlp.activation", "vision GELU activation", "vision_activation",
      [intermediate, [-1, -1, d.intermediate]], [intermediate, [-1, -1, d.intermediate]]),
    op("mlp.fc1", "vision feed-forward output projection", "linear",
      [intermediate, [-1, -1, d.intermediate]], [visual, visualShape], { bias: false }),
    op("residual_mlp", "vision MLP residual add", "residual_add",
      [visual, visualShape], [visual, visualShape], { checkpoint_module: false }),
  ];
  const block = withShapeDims(moduleSpec(blockId,
    foldedLayerName(0, normalized.visionLayers - 1, "Vision Encoder Block"),
    "vision-block-group", {
      class: hfNamedClass(normalized, "visionBlockClass", "VisionEncoderLayer"),
      modality: "vision", range: `0..${normalized.visionLayers - 1}`,
      dataflow_edges: [
        ["block_input", "norm0"], ["norm0", "wqkv"], ["wqkv", "qkv_split"],
        ["qkv_split", "qkv_reshape"], ["qkv_reshape", "rope"],
        ["qkv_reshape", "sdpa"], ["rope", "sdpa"], ["sdpa", "context_merge"],
        ["context_merge", "wo"], ["wo", "residual_attn"],
        ["block_input", "residual_attn"], ["residual_attn", "norm1"],
        ["norm1", "mlp.fc0"], ["mlp.fc0", "mlp.activation"],
        ["mlp.activation", "mlp.fc1"], ["mlp.fc1", "residual_mlp"],
        ["residual_attn", "residual_mlp"],
      ],
      dataflow_edge_relations: [
        { from: "qkv_reshape", to: "rope", label: "Q, K" },
        { from: "qkv_reshape", to: "sdpa", label: "V (unrotated)" },
        { from: "block_input", to: "residual_attn", label: "residual input" },
        { from: "residual_attn", to: "residual_mlp", label: "residual input" },
      ],
    }, children, normalized.visionLayers), visualShape, visualShape);
  const patch = operatorSpec(`${id}.patch_embed.proj`, "vision Conv2D patch embedding", "linear", {
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
    modality: "vision", vision_token_source: "patch_tokens",
    semantic_role: "patch_embedding", bias: false,
  }, { input: d.patchInput, output: d.visual });
  const positionElements = (normalized.visionPositionHeight || 0)
    * (normalized.visionPositionWidth || 0) * d.hidden;
  const position = operatorSpec(`${id}.patch_embed.pos_emb`, "vision learnable 2D position embedding", "vision_position", {
    ...shapeFlow(visual, visual), modality: "vision", vision_token_source: "patch_tokens",
    position_encoding: "learnable_2d_divided_fixed",
    weightMatrices: positionElements > 0
      ? [{ class: "replicated", shape: [normalized.visionPositionHeight, normalized.visionPositionWidth, d.hidden],
        out: normalized.visionPositionHeight, in: normalized.visionPositionWidth * d.hidden,
        quantizable: false }]
      : undefined,
    position_weight_elements: positionElements || undefined,
  }, { input: d.visual, output: d.visual });
  const rope = operatorSpec(`${id}.encoder.rope_2d`, "vision shared 2D rotary position provider", "identity", {
    ...shapeFlow(visual, visual), modality: "vision", vision_token_source: "patch_tokens",
    checkpoint_module: false, position_encoding: "rope_2d", position_provider: true,
  }, { input: d.visual, output: d.visual });
  const finalNorm = operatorSpec(`${id}.encoder.final_layernorm`, "vision final RMSNorm", "rmsnorm", {
    ...shapeFlow(visual, visual), modality: "vision", vision_token_source: "patch_tokens",
  }, { input: d.visual, output: d.visual });
  return withShapeDims(moduleSpec(id, "Vision Tower", "vision-encoder", {
    class: hfNamedClass(normalized, "visionModelClass", "VisionModel"),
    modality: "vision", num_hidden_layers: normalized.visionLayers,
    num_attention_heads: d.heads, hidden_size: d.hidden,
    dataflow_edges: [
      ["patch_embed.proj", "patch_embed.pos_emb"], ["patch_embed.pos_emb", "encoder.blocks.0"],
      ["encoder.rope_2d", "encoder.blocks.0"], ["encoder.blocks.0", "encoder.final_layernorm"],
    ],
    dataflow_edge_relations: [
      { from: "encoder.rope_2d", to: "encoder.blocks.0",
        relation: "index-control", label: "shared 2D rotary frequencies" },
    ],
    ...shapeFlow(tensorShapes(normalized).visionInput, visual),
  }, [patch, position, rope, block, finalNorm], normalized.visionLayers),
    [-1, -1, -1, -1, -1], d.visual);
}
