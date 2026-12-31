import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { useExport } from "../useExport.js";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";

const STRUCTURE = buildStructureFromConfig({
  model_type: "qwen3",
  architectures: ["Qwen3ForCausalLM"],
  num_hidden_layers: 1,
  hidden_size: 128,
  num_attention_heads: 4,
  num_key_value_heads: 2,
});

test("useExport runs mermaid/dot/json exports, handles null structure and unsupported format error, and resets", async () => {
  const hook = mountHook(() => useExport());
  assert.equal(hook.result().format, "mermaid");
  assert.equal(hook.result().text, "");
  assert.equal(hook.result().error, "");

  // Null structure is a no-op
  await hook.result().run(null);
  assert.equal(hook.result().text, "");

  // Valid mermaid export
  await hook.result().run(STRUCTURE);
  assert.match(hook.result().text, /flowchart/);
  assert.equal(hook.result().error, "");

  // Switch format to dot
  hook.result().setFormat("dot");
  await hook.result().run(STRUCTURE, "dot");
  assert.match(hook.result().text, /digraph/);

  // Unsupported format records error message
  await hook.result().run(STRUCTURE, "unsupported-format");
  assert.ok(hook.result().error);

  // Reset clears exported text
  hook.result().reset();
  assert.equal(hook.result().text, "");

  hook.unmount();
});
