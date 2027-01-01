// DFly speculative draft branch for HYV4FlashForConditionalGeneration.
import { draftBilling } from "./deepseek_mtp.js";
import { moduleSpec, withShapeDims } from "../layers/base.js";
import { decoderLayerModule } from "../layers/decoderLayer.js";
import { rmsNormModule } from "../layers/norm.js";
import { foldedLayerName } from "../layers/foldedLayerName.js";
import { operatorSpec, weightMatrixDecl } from "../operators/ops/index.js";
import { shapeFlow, tensorShapes } from "../operators/shapes.js";
import { tensorDims } from "../config/dims.js";

export function dflyDraftModule(normalized) {
  if (normalized.checkpointMtpTensorCount === 0) return null;
  const numLayers = normalized.dflyNumHiddenLayers || 0;
  if (!(numLayers > 0)) return null;
  const shapes = tensorShapes(normalized);
  const dims = tensorDims(normalized);
  const hidden = normalized.hiddenSize || 0;
  const vocab = normalized.vocabSize || 0;
  const lcInter = normalized.dflyLogitCorrectionIntermediateSize || hidden;
  const lcRank = normalized.dflyLogitCorrectionRank || 128;
  const dflyNorm = {
    ...normalized,
    intermediateSize: normalized.dflyIntermediateSize || normalized.intermediateSize,
    multiHyperConnection: false,
    engramLayerIds: [],
    mlaUseOutputGate: true,
    slidingWindow: undefined,
  };
  const layer0 = decoderLayerModule("dfly_layers.0", dflyNorm, {
    layerKind: "dense",
    attentionKind: "mla",
    layerIndex: 0,
  });
  layer0.name = foldedLayerName(0, numLayers - 1, "DFly Layer");
  layer0.type = "layer-group";
  layer0.repeat = numLayers;
  layer0.attributes = {
    ...layer0.attributes,
    range: `0..${numLayers - 1}`,
    draft_branch: "dfly",
  };
  const fusion = moduleSpec("dfly_layers.mtp_fusion", "DFly MTP Fusion", "module", {
    class: "DFlyMtpFusion",
    dataflow_edges: [["enorm", "eh_proj"], ["hnorm", "eh_proj"]],
  }, [
    rmsNormModule("dfly_layers.mtp_fusion.enorm", "embedding norm", normalized),
    rmsNormModule("dfly_layers.mtp_fusion.hnorm", "hidden norm", normalized),
    operatorSpec("dfly_layers.mtp_fusion.eh_proj", "DFly fusion projection", "linear", {
      ...shapeFlow(`[batch, sequence, 2 x hidden=${2 * hidden}]`, shapes.hidden),
    }, { input: [-1, -1, 2 * hidden], output: dims.hidden }),
  ]);
  const logitCorrection = moduleSpec("dfly_layers.logit_correction", "DFly Logit Correction", "module", {
    class: "DFlyLogitCorrection",
    dataflow_edges: [
      ["embed_norm", "gate_proj"], ["hidden_norm", "gate_proj"],
      ["embed_norm", "up_proj"], ["hidden_norm", "up_proj"],
      ["gate_proj", "swiglu"], ["up_proj", "swiglu"],
      ["swiglu", "down_proj"], ["down_proj", "out_proj"],
    ],
  }, [
    rmsNormModule("dfly_layers.logit_correction.embed_norm", "embed norm", normalized),
    rmsNormModule("dfly_layers.logit_correction.hidden_norm", "hidden norm", normalized),
    operatorSpec("dfly_layers.logit_correction.gate_proj", "LC gate projection", "linear", {
      ...shapeFlow(`[batch, sequence, 2 x hidden=${2 * hidden}]`, `[batch, sequence, ${lcInter}]`),
    }, { input: [-1, -1, 2 * hidden], output: [-1, -1, lcInter] }),
    operatorSpec("dfly_layers.logit_correction.up_proj", "LC up projection", "linear", {
      ...shapeFlow(`[batch, sequence, 2 x hidden=${2 * hidden}]`, `[batch, sequence, ${lcInter}]`),
    }, { input: [-1, -1, 2 * hidden], output: [-1, -1, lcInter] }),
    operatorSpec("dfly_layers.logit_correction.swiglu", "LC SwiGLU", "swiglu", {
      ...shapeFlow(`[batch, sequence, ${lcInter}]`, `[batch, sequence, ${lcInter}]`),
    }, { input: [-1, -1, lcInter], output: [-1, -1, lcInter] }),
    operatorSpec("dfly_layers.logit_correction.down_proj", "LC low-rank down projection", "linear", {
      ...shapeFlow(`[batch, sequence, ${lcInter}]`, `[batch, sequence, rank=${lcRank}]`),
    }, { input: [-1, -1, lcInter], output: [-1, -1, lcRank] }),
    operatorSpec("dfly_layers.logit_correction.out_proj", "LC vocab projection", "linear", {
      ...shapeFlow(`[batch, sequence, rank=${lcRank}]`, shapes.logits),
    }, { input: [-1, -1, lcRank], output: dims.logits }),
  ]);
  const confidenceHead = operatorSpec("dfly_layers.confidence_head.proj", "DFly confidence head", "linear", {
    ...shapeFlow(`[batch, sequence, hidden+rank=${hidden + lcRank}]`, "[batch, sequence, 1]"),
    bias: true,
    weightMatrices: [
      weightMatrixDecl("replicated", { shape: [1, hidden + lcRank], quantizable: false }),
      weightMatrixDecl("replicated", { shape: [1], quantizable: false }),
    ],
  }, { input: [-1, -1, hidden + lcRank], output: [-1, -1, 1] });
  const ownLmHead = normalized.dflyHasOwnLmHead
    ? [operatorSpec("dfly_layers.lm_head", "DFly private LM head", "linear", {
        ...shapeFlow(shapes.hidden, shapes.logits),
        class: "ParallelLMHead",
        vocab_size: vocab,
        weightMatrices: [weightMatrixDecl("vocab", { shape: [vocab, hidden] })],
      }, { input: dims.hidden, output: dims.logits })]
    : [];
  const children = [
    fusion,
    layer0,
    rmsNormModule("dfly_layers.final_norm", "DFly final norm", normalized),
    logitCorrection,
    confidenceHead,
    ...ownLmHead,
  ];
  const edges = [
    ["mtp_fusion", "0"],
    ["0", "final_norm"],
    ["final_norm", "logit_correction"],
    ["final_norm", "confidence_head.proj"],
    ...(ownLmHead.length ? [["final_norm", "lm_head"]] : []),
  ];
  return withShapeDims(moduleSpec(
    "dfly_layers",
    `DFly Speculative Draft (${numLayers} layers)`,
    "mtp",
    {
      class: "HYV4DFlyDraftModel",
      modules: numLayers,
      draft_kind: "dfly",
      has_own_lm_head: Boolean(normalized.dflyHasOwnLmHead),
      ...draftBilling(),
      ...(!normalized.dflyHasOwnLmHead ? { output_reference: "lm_head", weight_sharing: "lm_head" } : {}),
      hidden_input_endpoint: "dfly_layers.mtp_fusion.hnorm",
      embedding_input_endpoint: "dfly_layers.mtp_fusion.enorm",
      dataflow_edges: edges,
      ...shapeFlow(shapes.hidden, shapes.logits),
    },
    children,
    0,
  ), dims.hidden, dims.logits);
}
