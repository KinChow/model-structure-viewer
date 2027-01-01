// Pure framework profile constants and SSM dtype helper shared by structure/ and root.
export const FRAMEWORK_PROFILES = ["neutral", "sglang", "vllm"];

export function frameworkProfileOf(profile) {
  return FRAMEWORK_PROFILES.includes(profile) ? profile : "neutral";
}

export function ssmDtypeForFramework(profile, { kind = "gdn", modelDtype = "bfloat16" } = {}) {
  if (frameworkProfileOf(profile) === "neutral") return null;
  // vLLM MambaStateDtypeCalculator: GDN auto follows model dtype, KDA auto is FP32.
  return profile === "vllm" && kind !== "kda" ? modelDtype : "float32";
}
