// 对标 vLLM models/qwen4_exp：主干 + nvidia/mtp.py
import { rmsNormModule } from "../layers/norm.js";
import { hyperConnectionModule } from "../layers/hybrid.js";
import { operatorSpec, weightMatrixDecl } from "../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../operators/shapes.js";
import { tensorDims } from "../config/dims.js";
import { moduleSpec, withShapeDims } from "../layers/base.js";
import { hfNamedClass } from "../archs/index.js";
import { multimodalDecoderNetwork, textDecoderNetwork } from "./common.js";
import { draftBilling, mtpBlock, mtpModuleCount } from "./deepseek_mtp.js";

function fcEmbeddingFcHidden(id, normalized) {
  const shapes = tensorShapes(normalized);
  const dims = tensorDims(normalized);
  const hidden = normalized.hiddenSize || 0;
  const streams = normalized.hyperConnectionCount || 1;
  const groupedHidden = `[batch, sequence, hc_count x hidden size=${hidden * streams}]`;
  return [
    rmsNormModule(`${id}.pre_fc_norm_embedding`, "pre-fc embedding norm", normalized),
    withShapeDims(moduleSpec(`${id}.pre_fc_norm_hidden`, "pre-fc grouped hidden norm", "normalization", {
      class: hfNamedClass(normalized, "rmsNormClass", "RMSNorm", "RMSNorm"),
      ...shapeFlow(groupedHidden, groupedHidden),
    }, [
      operatorSpec(`${id}.pre_fc_norm_hidden.rmsnorm`, "Gemma RMSNorm", "gemma_rmsnorm", shapeFlow(groupedHidden, groupedHidden), {
        input: [-1, -1, hidden * streams],
        output: [-1, -1, hidden * streams],
      }),
    ]), [-1, -1, hidden * streams], [-1, -1, hidden * streams]),
    operatorSpec(`${id}.fc_embedding`, "embedding projection", "linear", {
      ...shapeFlow(shapes.hidden, shapes.hidden),
      implementation: ["vLLM.Qwen4ExpMultiTokenPredictor.fc_embedding"],
    }, { input: dims.hidden, output: dims.hidden }),
    operatorSpec(`${id}.fc_hidden`, "hidden projection", "linear", {
      ...shapeFlow(groupedHidden, groupedHidden),
      linear_application_groups: streams,
      weightMatrices: [weightMatrixDecl("tp", { shape: [hidden, hidden], split: "output" })],
      implementation: ["vLLM.Qwen4ExpMultiTokenPredictor.fc_hidden"],
    }, { input: [-1, -1, streams * hidden], output: [-1, -1, streams * hidden] }),
  ];
}

function qwen4MultiTokenPredictor(id, normalized, layerPath) {
  const shapes = tensorShapes(normalized);
  const dims = tensorDims(normalized);
  const count = mtpModuleCount(normalized);
  const layerKind = normalized.experts ? "moe" : "dense";
  return withShapeDims(moduleSpec(
    id,
    "MTP",
    "mtp",
    {
      class: "Qwen4ExpMultiTokenPredictor",
      modules: count,
      ...draftBilling(),
      hidden_input_endpoint: `${id}.pre_fc_norm_hidden`,
      embedding_input_endpoint: `${id}.pre_fc_norm_embedding`,
      implementation: ["vLLM.models.qwen4_exp.nvidia.mtp.Qwen4ExpMultiTokenPredictor"],
      dataflow_edges: [
        ["pre_fc_norm_embedding", "fc_embedding"],
        ["pre_fc_norm_hidden", "fc_hidden"],
        ["fc_embedding", "embedding_expand"],
        ["embedding_expand", "input_add"],
        ["fc_hidden", "input_add"],
        ["input_add", layerPath],
        [layerPath, "hyper_connection_mixer"],
      ],
      ...shapeFlow(shapes.hidden, shapes.hidden),
    },
    [
      ...fcEmbeddingFcHidden(id, normalized),
      operatorSpec(`${id}.embedding_expand`, "broadcast embedding to residual branches", "identity", {
        checkpoint_module: false, semantic_role: "gr_expand", activation_materialization: "unknown",
        formula: "E_i = fc_embedding(E), i=1..nr",
      }, { input: dims.hidden, output: [-1, -1, normalized.hiddenSize * normalized.hyperConnectionCount] }),
      operatorSpec(`${id}.input_add`, "MTP wide input sum", "residual_add", {
        checkpoint_module: false, formula: "R_i = fc_hidden(norm(R)_i) + fc_embedding(norm(E))",
      }, { input: [-1, -1, normalized.hiddenSize * normalized.hyperConnectionCount],
        output: [-1, -1, normalized.hiddenSize * normalized.hyperConnectionCount] }),
      mtpBlock(`${id}.${layerPath}`, normalized, {
        layerKind,
        attentionKind: "qsa",
        layerIndex: normalized.layers || 0,
        disablePle: true,
      }),
      hyperConnectionModule(`${id}.hyper_connection_mixer`, normalized, "final"),
    ],
    0,
  ), dims.hidden, dims.hidden);
}

function assembleQwen4Network(resolved, normalized, draftLayerPath) {
  const draft = mtpModuleCount(normalized)
    ? qwen4MultiTokenPredictor("mtp", normalized, draftLayerPath) : null;
  const opts = { draft };
  return normalized.hasVision
    ? multimodalDecoderNetwork(resolved, normalized, opts)
    : textDecoderNetwork(resolved, normalized, opts);
}

export function assembleQwen4Exp(resolved, normalized) {
  return assembleQwen4Network(resolved, normalized, "layer");
}

export function assembleQwen4Moe(resolved, normalized) {
  // The production checkpoint stores the draft decoder under mtp.layers.0.
  return assembleQwen4Network(resolved, normalized, "layers.0");
}
