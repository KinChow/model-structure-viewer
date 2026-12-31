import assert from "node:assert/strict";
import test from "node:test";
import { canonicalModulePath } from "../modulePath.js";
import {
  quantizationConfigOf,
  logicalElementsFromHeader,
  logicalParameterSummaryFromTensors,
  logicalParameterTotalFromHeader,
} from "../quantization.js";

test("canonicalModulePath strips only root model/language_model wrappers", () => {
  assert.equal(canonicalModulePath("model.language_model.layers.0.self_attn.q_proj"), "layers.0.self_attn.q_proj");
  assert.equal(canonicalModulePath("language_model.norm"), "norm");
  assert.equal(canonicalModulePath("model.visual.patch_embed"), "visual.patch_embed");
  assert.equal(canonicalModulePath("embed_tokens"), "embed_tokens");
});

test("shared quantization helpers read nested config and decode logical parameter counts", () => {
  const quant = { quant_method: "gptq", bits: 4, group_size: 128 };
  assert.equal(quantizationConfigOf({ raw: { text_config: { quantization_config: quant } } }), quant);
  const summary = logicalParameterSummaryFromTensors([
    { name: "model.layers.0.qweight", dtype: "I32", shape: [4, 8] },
    { name: "model.layers.0.scales", dtype: "F16", shape: [4, 1] },
  ], quant);
  assert.deepEqual(summary, { total: 256, logicalParameterCount: { GPTQ: 256 } });
  assert.equal(logicalElementsFromHeader({ parameterCount: { I32: 32, F16: 4 } }, quant), 252);
  assert.equal(logicalParameterTotalFromHeader({ parameterTotal: 100, logicalParameterTotal: 256 }, quant), 256);
});
