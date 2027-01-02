import assert from "node:assert/strict";
import test from "node:test";

import { swigluBlocksVisionTowerModule } from "../layers/vision/swigluBlocksTower.js";
import { genericVisionTowerModule } from "../layers/vision/genericTower.js";
import { encoderBlocksVitTowerModule } from "../layers/vision/encoderBlocksTower.js";
import { projectorModule } from "../layers/projector.js";
import { hyVisionTowerModule } from "../models/hunyuan_v4_vision.js";
import { dflyDraftModule } from "../models/hunyuan_v4_dfly.js";
import { assembleHunyuanV4Flash } from "../models/hunyuan_v4_flash.js";
import { assembleGlmLoop } from "../models/glm_loop.js";
import { assembleQwen4Exp } from "../models/qwen4_exp.js";
import { multimodalDecoderNetwork, textDecoderNetwork } from "../models/common.js";
import { deepSeekMtpChild } from "../models/deepseek_mtp.js";
import { linearAttentionOperatorSpecs } from "../operators/ops/linearAttention.js";
import { normalizeAttentionFields } from "../config/normalizeAttention.js";
import { firstNumber } from "../config/primitives.js";
import { decoderStackNetwork } from "../layers/decoderStack.js";
import { loopDecoderNetwork } from "../layers/loopDecoder.js";

test("vision towers, projector, and hunyuan/glm/qwen4/mtp model builders fallback branches", () => {
  const baseVis = {
    hiddenSize: 128,
    visionLayers: 2,
    visionHiddenSize: 64,
    visionHeads: 4,
    visionIntermediateSize: 128,
    visionMergeSize: 2,
    visionPatchSize: 14,
  };
  assert.ok(swigluBlocksVisionTowerModule(baseVis));
  assert.ok(genericVisionTowerModule({ ...baseVis, visionInternalMerger: false }));
  assert.ok(genericVisionTowerModule({ ...baseVis, visionLayers: 0, visionInternalMerger: true, visionRope2d: false }));
  assert.ok(encoderBlocksVitTowerModule(baseVis));
  assert.ok(projectorModule({ hiddenSize: 128, visionHiddenSize: 64, visionOutputSize: 64 }));
  assert.ok(projectorModule(null));

  assert.ok(hyVisionTowerModule({}));
  assert.equal(dflyDraftModule({}), null);
  assert.ok(dflyDraftModule({ dflyNumHiddenLayers: 1 }));
  assert.ok(assembleHunyuanV4Flash({}, { layers: 2, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100 }));
  assert.ok(assembleHunyuanV4Flash({}, { layers: 2, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100, hasVision: true, visionLayers: 1, visionHiddenSize: 32, visionHeads: 2, visionIntermediateSize: 64 }));

  assert.ok(assembleGlmLoop({}, { layers: 2, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100 }));
  assert.ok(assembleGlmLoop({}, { layers: 2, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100, hasVision: true, visionLayers: 1, visionHiddenSize: 32, visionHeads: 2, visionIntermediateSize: 64 }));

  assert.ok(assembleQwen4Exp({}, { layers: 2, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100, mtpModules: 1 }));
  assert.ok(textDecoderNetwork({}, { layers: 1, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100 }));
  assert.ok(multimodalDecoderNetwork({}, { layers: 1, hiddenSize: 64, attentionHeads: 2, kvHeads: 2, headDim: 32, intermediateSize: 128, vocabSize: 100, hasVision: true, visionLayers: 1, visionHiddenSize: 32, visionHeads: 2, visionIntermediateSize: 64 }));

  assert.ok(deepSeekMtpChild({ mtpModules: 1 }));
  assert.ok(deepSeekMtpChild({ mtpModules: 1, kvLoraRank: 32, experts: 4, hiddenSize: 64, layers: 2 }));
});

test("linearAttention, normalizeAttention, decoderStack, and loopDecoder fallback branches", () => {
  assert.ok(linearAttentionOperatorSpecs("la", { hiddenSize: 64 }).length > 0);
  const cfg = {
    dsa_config: { index_topk: 64 },
    kv_source_layer_ids: [0, "2"],
    index_source_layer_ids: [1],
    sparse_attention_config: { sparse_disable_index_value: [0, 1] },
  };
  const pick = (keys) => firstNumber(cfg, keys);
  const pickSparse = (keys) => firstNumber(cfg.sparse_attention_config, keys);
  const attnCfg = normalizeAttentionFields(cfg, cfg, { pick, pickSparse, firstNumber, headDim: 64 });
  assert.deepEqual(attnCfg.kvSourceLayerIds, [0, 2]);
  assert.deepEqual(attnCfg.sparseDisableIndexValue, [false, true]);

  const ds = decoderStackNetwork("layers", {
    layers: 2,
    hiddenSize: 64,
    attentionHeads: 2,
    kvHeads: 2,
    headDim: 32,
    intermediateSize: 128,
    attentionSchedule: [null, "gqa"],
    kvSourceLayerIds: [0],
    compressRatios: [4, 4],
  });
  assert.ok(ds.children.length > 0);

  const ld = loopDecoderNetwork("layers", {
    layers: 2,
    hiddenSize: 64,
    attentionHeads: 2,
    kvHeads: 2,
    headDim: 32,
    intermediateSize: 128,
    loopLayerCount: 1,
    loopStartLayer: 0,
    loopCount: 2,
    attentionSchedule: [null, "gqa"],
  });
  assert.ok(ld.children.length > 0);
});
