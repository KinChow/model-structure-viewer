// 框架预设 → 线性 recurrent(ssm) state dtype 默认（vLLM≠SGLang 分叉可切换）。
// 铁律：config 显式声明恒胜；neutral 不改任何东西（向后兼容）。
import assert from "node:assert/strict";
import test from "node:test";
import { applyFrameworkProfile, FRAMEWORK_PROFILES, withFrameworkProfile } from "../buildStructure.js";

test("vLLM 预设：config 未声明 ssm dtype → 默认 bf16", () => {
  const n = {};
  applyFrameworkProfile(n, "vllm");
  assert.equal(n.mambaSsmDtype, "bfloat16");
});

test("SGLang 预设：config 未声明 → 默认 fp32", () => {
  const n = {};
  applyFrameworkProfile(n, "sglang");
  assert.equal(n.mambaSsmDtype, "float32");
});

test("neutral 预设：不改（保持 config 或缺省）", () => {
  const n = {};
  applyFrameworkProfile(n, "neutral");
  assert.equal(n.mambaSsmDtype, undefined);
});

test("config 显式声明恒胜（预设不覆盖）", () => {
  const n = { mambaSsmDtype: "float32" };
  applyFrameworkProfile(n, "vllm");
  assert.equal(n.mambaSsmDtype, "float32");
});

test("FRAMEWORK_PROFILES 取值集合", () => {
  assert.deepEqual(FRAMEWORK_PROFILES, ["neutral", "sglang", "vllm"]);
});

test("vLLM KDA 默认 FP32，架构分类由 recipe registry 提供", () => {
  for (const architecture of ["KimiK3ForConditionalGeneration", "Glm5NextForConditionalGeneration"]) {
    const config = { architecture };
    applyFrameworkProfile(config, "vllm");
    assert.equal(config.mambaSsmDtype, "float32", architecture);
  }
});

test("withFrameworkProfile returns a new normalized object without mutating caller input", () => {
  const input = Object.freeze({ architecture: "Qwen3_5ForConditionalGeneration" });
  const vllm = withFrameworkProfile(input, "vllm");
  assert.equal(vllm.mambaSsmDtype, "bfloat16");
  assert.equal(input.mambaSsmDtype, undefined);

  const neutral = withFrameworkProfile(input, "neutral");
  assert.equal(neutral, input);
});
