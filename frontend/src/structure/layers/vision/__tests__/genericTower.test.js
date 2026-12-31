import assert from "node:assert/strict";
import test from "node:test";
import { genericVisionTowerModule } from "../genericTower.js";
import { visionTowerModule } from "../../vision.js";

function makeVisionNormalized(overrides = {}) {
  return {
    architecture: "CustomVisionVlm",
    visionLayers: 4,
    visionHiddenSize: 1024,
    visionOutputSize: 2048,
    visionTokens: 256,
    visionConfig: {
      hidden_size: 1024,
      intermediate_size: 4096,
      num_attention_heads: 16,
      patch_size: 14,
      temporal_patch_size: 2,
      spatial_merge_size: 2,
      hidden_act: "gelu",
    },
    ...overrides,
  };
}

test("genericVisionTowerModule builds standard MLP vision tower with folded VisionLayer", () => {
  const tower = genericVisionTowerModule(makeVisionNormalized());
  assert.equal(tower.type, "vision-encoder");
  assert.equal(tower.repeat, 4);
  const layer = tower.children.find((child) => child.type === "vision-block-group");
  assert.ok(layer);
  assert.equal(layer.repeat, 4);
  assert.equal(layer.attributes.range, "0..3");
  assert.ok(layer.children.some((c) => c.id.endsWith(".fc1")));
  assert.ok(layer.children.some((c) => c.id.endsWith(".fc2")));
  assert.equal(layer.children.some((c) => c.id.endsWith(".rope")), false);
});

test("genericVisionTowerModule supports gated SwiGLU MLP and 0-layer edge case via visionTowerModule fallback", () => {
  const gated = visionTowerModule(makeVisionNormalized({
    visionMlpGated: true,
    visionConfig: {
      hidden_size: 1024,
      intermediate_size: 2816,
      num_attention_heads: 16,
      patch_size: 14,
      hidden_act: "silu",
    },
  }));
  const layer = gated.children.find((child) => child.type === "vision-block-group");
  assert.ok(layer.children.some((c) => c.id.endsWith(".gate_proj")));
  assert.ok(layer.children.some((c) => c.id.endsWith(".up_proj")));
  assert.ok(layer.children.some((c) => c.id.endsWith(".down_proj")));

  const zeroLayers = genericVisionTowerModule(makeVisionNormalized({ visionLayers: 0 }));
  assert.equal(zeroLayers.children.some((child) => child.type === "vision-block-group"), false);
});
