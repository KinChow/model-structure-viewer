import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { normalizeConfig } from "../config/normalize.js";
import { resolveArchitecture } from "../registry/resolveArchitecture.js";
import { buildNetwork } from "../models/index.js";
import { createStructureIr } from "../ir/createStructureIr.js";
import { materializeModelStructure } from "../materializers/modelStructure.js";
import { graphRoot } from "../graph/selectors.js";
import { formulaForOperator } from "../operators/formulas/index.js";
import { MODELS } from "../models/index.js";

const treeView = (structure) => graphRoot(structure.graph);
import { attentionScheduleOf, indexerScheduleOf, layerScheduleOf } from "../layers/schedule.js";
import { recipeLinearAttentionMode, recipeNormMode } from "../archs/index.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

test("normalizes common config fields before architecture resolution", () => {
  const normalized = normalizeConfig({
    model_type: "deepseek_v3",
    architectures: ["DeepseekV3ForCausalLM"],
    num_hidden_layers: 4,
    hidden_size: 7168,
    num_attention_heads: 128,
    intermediate_size: 18432,
    vocab_size: 129280,
    n_routed_experts: 256,
    num_experts_per_tok: 8,
  });

  assert.equal(normalized.layers, 4);
  assert.equal(normalized.hiddenSize, 7168);
  assert.equal(normalized.attentionHeads, 128);
  assert.equal(normalized.headDim, 56);
  assert.equal(normalized.intermediateSize, 18432);
  assert.equal(normalized.vocabSize, 129280);
  assert.equal(normalized.experts, 256);
  assert.equal(normalized.expertsPerToken, 8);
});

test("resolves architecture by config architecture before field inference", () => {
  const normalized = normalizeConfig({
    model_type: "deepseek_v3",
    architectures: ["DeepseekV3ForCausalLM"],
    num_hidden_layers: 4,
  });

  const resolved = resolveArchitecture(normalized, { modelId: "deepseek-ai/DeepSeek-V3.1" });

  assert.equal(resolved.architecture, "DeepseekV3ForCausalLM");
  assert.equal(resolved.resolution, "architecture-alias");
});

test("resolves known vendor aliases without string inference", () => {
  const cases = [
    "DeepseekV32ForCausalLM",
    "Glm4MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "KimiK25ForConditionalGeneration",
    "MiniMaxM2ForCausalLM",
    "KimiK3ForConditionalGeneration",
    "Glm5NextForConditionalGeneration",
  ];

  for (const architecture of cases) {
    const resolved = resolveArchitecture(
      normalizeConfig({
        architectures: [architecture],
        num_hidden_layers: 2,
      }),
    );
    assert.equal(resolved.architecture, architecture);
    assert.equal(resolved.resolution, "architecture-alias");
    assert.ok(MODELS[architecture], architecture);
  }
});

test("module class uses recipe full names or stems, not algorithm labels", () => {
  const qwen = normalizeConfig({
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 2,
    hidden_size: 1024,
    num_attention_heads: 8,
    num_key_value_heads: 2,
  });
  const qwenNet = buildNetwork(resolveArchitecture(qwen), qwen);
  const qwenLayer = qwenNet.children.find((node) => node.id === "layers").children[0];
  const qwenAttn = qwenLayer.children.find((node) => node.type === "attention");
  assert.equal(qwenAttn.attributes.class, "Attention");
  assert.equal(qwenAttn.attributes.attention_kind, "gqa");
  assert.equal(qwenLayer.attributes.class, "DecoderLayer");
  assert.equal(qwenNet.children.find((node) => node.id === "layers").attributes.class, "Model");

  const m3 = normalizeConfig({
    model_type: "minimax_m3",
    architectures: ["MiniMaxM3SparseForConditionalGeneration"],
    text_config: { num_hidden_layers: 2, hidden_size: 4096, num_attention_heads: 32, num_local_experts: 8 },
  });
  const m3Net = buildNetwork(resolveArchitecture(m3), m3);
  const m3Layer = m3Net.children.find((node) => node.id === "language_model.layers" || node.id === "language_model" || node.id === "layers").children[0];
  assert.equal(m3Layer.attributes.class, "MiniMaxM3VLDecoderLayer");
  assert.equal(m3Layer.children.find((node) => node.type === "attention").attributes.class, "MiniMaxM3VLAttention");
  assert.equal(m3Layer.children.find((node) => node.type === "moe").attributes.class, "MiniMaxM3VLSparseMoeBlock");
  assert.equal(m3Layer.children.find((node) => node.id.endsWith("input_layernorm"))?.attributes.class, "MiniMaxM3VLRMSNorm");

  const qwen35 = normalizeConfig(JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-0.8B/config.json"), "utf8")));
  const qwen35Net = buildNetwork(resolveArchitecture(qwen35), qwen35);
  const qwen35Layers = qwen35Net.children.find((node) => node.id === "layers").children;
  const linearAttn = qwen35Layers[0].children.find((node) => node.type === "attention");
  const fullAttn = qwen35Layers.find((node) => node.children.some((child) => child.attributes?.attention_kind === "qwen35_full"))
    ?.children.find((node) => node.type === "attention");
  assert.ok(linearAttn.id.endsWith(".linear_attn"), `Qwen GDN attr should be linear_attn, got ${linearAttn.id}`);
  assert.ok(fullAttn.id.endsWith(".self_attn"), `Qwen full attr should be self_attn, got ${fullAttn.id}`);
  assert.equal(linearAttn.attributes.class, "Qwen3_5GatedDeltaNet");
  assert.equal(linearAttn.attributes.attention_kind, "linear");
  assert.equal(fullAttn.attributes.class, "Qwen3_5Attention");
  assert.equal(fullAttn.attributes.attention_kind, "qwen35_full");
  assert.equal(qwen35Layers[0].children.find((node) => node.id.endsWith("input_layernorm"))?.attributes.class, "Qwen3_5RMSNorm");
  assert.equal(qwen35Net.children.find((node) => node.id === "layers").attributes.class, "Qwen3_5TextModel");
});

test("selects dedicated model builders by canonical architecture", () => {
  const normalized = normalizeConfig({
    model_type: "minimax_m3",
    architectures: ["MiniMaxM3SparseForConditionalGeneration"],
    text_config: {
      num_hidden_layers: 3,
      hidden_size: 4096,
      num_attention_heads: 32,
      num_local_experts: 64,
    },
    vision_config: {
      num_hidden_layers: 2,
      hidden_size: 1152,
    },
  });
  const resolved = resolveArchitecture(normalized, { modelId: "MiniMaxAI/MiniMax-M3" });
  const network = buildNetwork(resolved, normalized);

  assert.deepEqual(network.children.slice(0, 8).map(child => child.id),
    ["image_input", "vision_tower", "multi_modal_projector", "patch_merge_mlp",
      "text_input", "embed_tokens", "multimodal_fusion", "language_model.layers"]);
  assert.equal(network.children.find(child => child.id === "language_model.layers").attributes.class, "MiniMaxM3VLTextModel");
});

test("builds Qwen multimodal models with vision tower and projector", () => {
  const normalized = normalizeConfig({
    architectures: ["Qwen4ExpForConditionalGeneration"],
    model_type: "qwen4_exp",
    text_config: {
      model_type: "qwen4_exp_text",
      num_hidden_layers: 2,
      hidden_size: 2560,
      num_attention_heads: 24,
      num_key_value_heads: 2,
      head_dim: 256,
      num_experts: 512,
      num_experts_per_tok: 10,
      moe_intermediate_size: 640,
      vocab_size: 248320,
    },
    vision_config: {
      model_type: "qwen4_exp",
      depth: 27,
      hidden_size: 1152,
      out_hidden_size: 2560,
    },
  });
  const resolved = resolveArchitecture(normalized, { modelId: "Qwen/Qwen3.8-Flash-Next" });
  const network = buildNetwork(resolved, normalized);
  const structure = materializeModelStructure(createStructureIr({ network, normalized, resolved }));

  assert.equal(resolved.architecture, "Qwen4ExpForConditionalGeneration");
  assert.deepEqual(network.children.map((child) => child.id),
    ["image_input", "visual", "text_input", "embed_tokens", "multimodal_fusion", "layers", "norm", "lm_head"]);
  assert.equal(treeView(structure).children.find(child => child.id === "visual").attributes.output_shape, "[batch, merged visual tokens, vision output=2560]");
  assert.equal(treeView(structure).children.some((node) => node.id === "projector"), false);
  assert.equal(structure.summary.vision_layers, 27);
  assert.equal(structure.summary.vision_output_size, 2560);
  assert.equal(MODELS[resolved.architecture] != null, true);
});

test("maps real Qwen, Kimi, and DeepSeek vision configs to multimodal networks", () => {
  const cases = [
    ["Qwen/Qwen3.6-27B", "Qwen3_5ForConditionalGeneration", false],
    ["moonshotai/Kimi-K2.5", "KimiK25ForConditionalGeneration", true],
    // 扁平 vision 配置（顶层 vision_*）同样有投影器：视觉塔输出 1024 与文本
    // hidden 4096 不同宽，必然有一层视觉→文本投影。此前判成「无投影器」，
    // 结构树整层缺失，权重字节恒等式差 1024×4096（2026-09-09 逐层归因）。
    ["deepseek-ai/DeepSeek-V4-Flash-Vision-Exp", "DeepseekV4ForCausalLM", true],
  ];
  for (const [modelId, architecture, hasProjector] of cases) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, `models/${modelId}/config.json`), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId });
    const network = buildNetwork(resolved, normalized);

    assert.equal(normalized.hasVision, true, modelId);
    assert.equal(resolved.architecture, architecture, modelId);
    assert.equal(network.children.some((node) => ["visual", "vision_tower", "vision"].includes(node.id)), true, modelId);
    assert.equal(network.children.some((node) => node.type === "projector"), hasProjector, modelId);
    assert.equal(network.children.find((node) => ["visual", "vision_tower", "vision"].includes(node.id)).children.length > 0, true, modelId);
    if (modelId.startsWith("Qwen/")) {
      assert.equal(network.children.find((node) => ["visual", "vision_tower"].includes(node.id)).children.some((node) => node.name === "Vision Merger"), true, modelId);
    }
  }
});

test("keeps unsupported architecture diagnostics in the IR", () => {
  const normalized = normalizeConfig({
    model_type: "qwen3",
    num_hidden_layers: 2,
    hidden_size: 2048,
    num_attention_heads: 16,
  });
  const resolved = resolveArchitecture(normalized, { modelId: "Qwen/Qwen3.5-0.8B" });
  const network = buildNetwork(resolved, normalized);
  const ir = createStructureIr({ network, normalized, resolved });

  // 步骤 2 语义变更：config 没有 architectures 时**不再**走任何兜底——
  // 原来先猜家族子串（W5 删），再按 layers/hidden/heads 建通用 decoder
  // （field-inference，本次删）。两者都属于伪造结构；现在统一 unsupported：
  // 空网络走完管线，诊断枚举支持项。
  assert.equal(ir.resolved.resolution, "unsupported");
  assert.equal(ir.diagnostics.resolution, "unsupported");
  assert.equal(ir.diagnostics.unsupported.length, 1);
  assert.equal(ir.diagnostics.unsupported[0].code, "unsupported-architecture");
  assert.deepEqual(ir.diagnostics.warnings, []);
});

test("builds network modules and materializes operator formulas", () => {
  const normalized = normalizeConfig({
    model_type: "deepseek_v3",
    architectures: ["DeepseekV3ForCausalLM"],
    num_hidden_layers: 4,
    hidden_size: 7168,
    num_attention_heads: 128,
    num_key_value_heads: 128,
    first_k_dense_replace: 1,
    n_routed_experts: 256,
    num_experts_per_tok: 8,
  });
  const resolved = resolveArchitecture(normalized, { modelId: "deepseek-ai/DeepSeek-V3.1" });
  const network = buildNetwork(resolved, normalized);
  const ir = createStructureIr({
    network,
    normalized,
    resolved,
    options: {
      modelId: "deepseek-ai/DeepSeek-V3.1",
      source: "pasted",
    },
  });
  const structure = materializeModelStructure(ir);

  assert.equal(network.kind, "network");
  assert.equal(ir.version, 3);
  assert.equal(structure.graph.version, 2);
  assert.equal(structure.graph.schema_version, 2);
  const proto = JSON.parse(fs.readFileSync(path.join(repoRoot, "docs/details/models/source_contract.json"), "utf8")).graph_protocol;
  for (const field of proto.graph_fields) assert.ok(field in structure.graph, `graph missing ${field}`);
  const node = structure.graph.nodes[0];
  for (const field of [...proto.node_base_fields, ...proto.graph_node_extra]) {
    assert.ok(field in node, `graph node missing protocol field ${field}`);
  }
  const edge = structure.graph.edges[0];
  for (const field of proto.edge_fields) assert.ok(field in edge, `graph edge missing ${field}`);
  assert.ok(structure.graph.nodes.length > 0);
  assert.ok(structure.graph.edges.some((edge) => edge.evidence === "declared"));
  assert.equal(ir.diagnostics.operator_count > 0, true);
  assert.equal(network.children[1].id, "layers");
  assert.equal(structure.summary.architecture, "DeepseekV3ForCausalLM");
  assert.equal(structure.source.diagnostics.operator_count, ir.diagnostics.operator_count);
  assert.equal(treeView(structure).children[1].children[0].attributes.range, "0..0");
  assert.equal(treeView(structure).children[1].children[1].attributes.range, "1..3");

  const attention = treeView(structure).children[1].children[1].children.find((node) => node.type === "attention");
  const sdpa = attention.children.find((node) => node.attributes.operator_id === "sdpa_attention");
  const softmax = sdpa.children.find((node) => node.attributes.operator_id === "softmax");
  assert.equal(softmax.attributes.formula, formulaForOperator("softmax").formula);
});

test("adds readable tensor shapes to modules and operators", () => {
  const normalized = normalizeConfig({
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 2,
    hidden_size: 1024,
    num_attention_heads: 8,
    num_key_value_heads: 2,
    head_dim: 256,
    intermediate_size: 3584,
    vocab_size: 248320,
  });
  const resolved = resolveArchitecture(normalized, { modelId: "Qwen/Qwen3-4B" });
  const network = buildNetwork(resolved, normalized);
  const structure = materializeModelStructure(createStructureIr({ network, normalized, resolved }));

  const embedding = treeView(structure).children.find((node) => node.type === "embedding");
  assert.equal(embedding.attributes.input_shape, "[batch, sequence]");
  assert.equal(embedding.attributes.output_shape, "[batch, sequence, hidden size=1024]");

  const decoder = treeView(structure).children.find((node) => node.name === "Decoder Layers");
  const layer = decoder.children[0];
  const attention = layer.children.find((node) => node.type === "attention");
  const qProjection = attention.children.find((node) => node.name === "q projection");

  assert.equal(layer.attributes.input_shape, "[batch, sequence, hidden size=1024]");
  assert.equal(attention.attributes.query_shape, "[batch, sequence, attention heads=8, head dimension=256]");
  assert.equal(attention.attributes.key_shape, "[batch, sequence, key value heads=2, head dimension=256]");
  assert.equal(qProjection.attributes.output_shape, "[batch, sequence, attention heads=8, head dimension=256]");
  const rope = attention.children.find((node) => node.name === "rotary position embedding");
  assert.equal(rope.attributes.input_shape, "[batch, sequence, attention heads=8, head dimension=256], [batch, sequence, key value heads=2, head dimension=256]");
  assert.equal(rope.attributes.position_shape, "[batch, sequence]");
  const sdpa = attention.children.find((node) => node.attributes?.operator_id === "sdpa_attention");
  assert.ok(sdpa, "GQA 必须有可折叠 SDPA 核");
  const scores = sdpa.children.find((node) => node.name === "attention scores");
  assert.equal(scores.attributes.input_shape, "[batch, sequence, attention heads=8, head dimension=256], [batch, sequence, key value heads=2, head dimension=256]");
  assert.equal(scores.attributes.output_shape, "[batch, attention heads, query sequence, key sequence]");
  assert.equal(scores.attributes.formula, "S = Q K^T / sqrt(d)");
  assert.deepEqual(scores.attributes.inputs, ["Q", "K"]);
  const weighted = sdpa.children.find((node) => node.name === "weighted value");
  assert.equal(weighted.attributes.input_shape, "[batch, attention heads, query sequence, key sequence], [batch, sequence, key value heads=2, value head dimension=256]");
  assert.equal(weighted.attributes.output_shape, "[batch, sequence, attention heads=8, value head dimension=256]");
  assert.equal(weighted.attributes.formula, "O = P V");
  assert.deepEqual(weighted.attributes.inputs, ["probabilities", "V"]);
  assert.deepEqual(layer.attributes.dataflow_edges.filter((edge) => edge[1] === "attn_residual_add"), [
    ["self_attn", "attn_residual_add"],
    ["layer_in", "attn_residual_add"],
  ]);
});

test("multi-input MLP and MoE operators expose complete shape flows", () => {
  const denseNormalized = normalizeConfig({
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 1,
    hidden_size: 1024,
    num_attention_heads: 8,
    num_key_value_heads: 2,
    head_dim: 128,
    intermediate_size: 4096,
    vocab_size: 32000,
  });
  const denseResolved = resolveArchitecture(denseNormalized, { modelId: "Qwen/Qwen3-1B" });
  const denseNetwork = buildNetwork(denseResolved, denseNormalized);
  const denseStructure = materializeModelStructure(createStructureIr({ network: denseNetwork, normalized: denseNormalized, resolved: denseResolved }));
  const denseLayer = treeView(denseStructure).children.find((node) => node.name === "Decoder Layers").children[0];
  const mlp = denseLayer.children.find((node) => node.type === "mlp");
  const swiglu = mlp.children.find((node) => node.name === "SwiGLU activation");
  assert.match(swiglu.attributes.input_shape, /^\[.*\], \[.*\]$/);
  assert.ok(swiglu.attributes.output_shape);

  const moeNormalized = normalizeConfig({
    model_type: "qwen3_moe",
    architectures: ["Qwen3MoeForCausalLM"],
    num_hidden_layers: 1,
    hidden_size: 1024,
    num_attention_heads: 8,
    num_key_value_heads: 2,
    head_dim: 128,
    intermediate_size: 4096,
    moe_intermediate_size: 2048,
    n_routed_experts: 16,
    num_experts_per_tok: 2,
    vocab_size: 32000,
  });
  const moeResolved = resolveArchitecture(moeNormalized, { modelId: "Qwen/Qwen3-MoE" });
  const moeNetwork = buildNetwork(moeResolved, moeNormalized);
  const moeStructure = materializeModelStructure(createStructureIr({ network: moeNetwork, normalized: moeNormalized, resolved: moeResolved }));
  const moeLayer = treeView(moeStructure).children.find((node) => node.name === "Decoder Layers").children[0];
  const moe = moeLayer.children.find((node) => node.type === "moe");
  assert.ok(moe.id.endsWith(".mlp"), `Qwen3 MoE HF attr is mlp, got ${moe.id}`);
  const dispatch = moe.children.find((node) => node.name === "expert dispatch");
  const combine = moe.children.find((node) => node.name === "expert combine");
  assert.match(dispatch.attributes.input_shape, /^\[.*\], \[.*\]$/);
  assert.match(combine.attributes.input_shape, /^\[.*\], \[.*\]$/);
  assert.ok(dispatch.attributes.output_shape);
  assert.ok(combine.attributes.output_shape);
});

test("maps GLM-5.3-Flash KDA, DSA, and mHC to the published layer layout", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/zai-org/GLM-5.3-Flash/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(normalized.headDim, 256);
  assert.equal((attentionScheduleOf(normalized) || []).filter((kind) => kind === "linear").length, 34);
  assert.equal((attentionScheduleOf(normalized) || []).filter((kind) => kind === "qsa").length, 11);
  assert.equal(normalized.mhcNumResidualStreams, 4);
  assert.equal(normalized.mhcSinkhornIterations, 20);
  assert.equal(normalized.linearLowerBound, -5);

  const resolved = resolveArchitecture(normalized, { modelId: "zai-org/GLM-5.3-Flash" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const firstLayer = decoder.children[0];
  const firstAttention = firstLayer.children.find((node) => node.type === "attention");
  assert.equal(firstLayer.children[0].name, "mHC attention pre");
  // W4：每层新增两处 residual add 叶（attention 后 / FFN 后），位置断言改按名字
  // 查找，避免再被结构增删打中。
  assert.ok(firstLayer.children.some((node) => node.name === "mHC fused post + FFN pre"));
  assert.deepEqual(
    firstLayer.children.filter((node) => node.attributes?.operator_id === "residual_add").map((node) => node.attributes.residual_of),
    ["attention", "feed-forward"],
  );
  assert.ok(firstLayer.children.every((node) => !["input layernorm", "post attention layernorm"].includes(node.name)));
  assert.deepEqual(firstAttention.children.map((node) => node.name), [
    "QKV projection",
    // W3.5：glm5_next 的 decay 与 kimi_k3 同为低秩（融合 qkvbfg_a 含 f_a，
    // 独立叶只有 f_b: head_dim→qkv_dim），叶名随之从全宽 decay 改为 f_b。
    // W6：beta 也在融合 qkvbfg_a 里（无独立叶），输出门是低秩 → 多一片 g_b
    //（vLLM glm5next/nvidia/kda.py:179-254；此前 beta 双计）。
    "decay low-rank projection",
    "output gate low-rank projection",
    "qkv causal short convolution",
    "KDA recurrent state",
    "gated RMSNorm",
    "output projection",
  ]);
  const stateUpdate = firstAttention.children.find((node) => node.name === "KDA recurrent state");
  assert.equal(stateUpdate.attributes.operator_id, "gated_delta_attention");
  assert.equal(stateUpdate.attributes.safe_gate, true);
  assert.equal(stateUpdate.attributes.gate_lower_bound, -5);
  const glmProjection = firstAttention.children.find((node) => node.name === "QKV projection");
  assert.equal(glmProjection.output_shape[2], 24896);
  assert.equal(glmProjection.attributes.fused_projection_width, 24896);

  const qsaLayer = decoder.children.find((node) => node.attributes.range === "3..3");
  // 2026-09-08 证据改判：GLM-5.3-Flash 主注意力是 MLA + DSA（非逐头 QSA）
  assert.equal(qsaLayer.children.find((node) => node.type === "attention").attributes.attention_kind, "dsa_sparse_mla");
  const lastLayer = decoder.children.at(-1);
  assert.equal(lastLayer.children.at(-2).name, "mHC final post");
  assert.equal(lastLayer.children.at(-1).name, "mHC contract");
});

test("keeps Kimi-K3 KDA semantics canonical while retaining its model-specific implementations", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/moonshotai/Kimi-K3/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(recipeLinearAttentionMode(normalized), "kimi_k3");
  assert.equal(normalized.sharedExpertIntermediateSize, 6144);
  assert.equal(normalized.routedExpertHiddenSize, 3584);
  assert.equal(normalized.visionTokens, 1024);
  const resolved = resolveArchitecture(normalized, { modelId: "moonshotai/Kimi-K3" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const kdaLayer = decoder.children[0];
  const denseFfn = kdaLayer.children.find((node) => node.type === "mlp" || node.type === "moe");
  assert.ok(denseFfn.id.endsWith(".mlp"), `Kimi-K3 dense HF attr is mlp, got ${denseFfn.id}`);
  const attention = kdaLayer.children.find((node) => node.type === "attention");
  // beta 没有独立叶：K3 的融合投影 in_proj_qkvgfab = [q,k,v,g,f_a,b]
  // （vLLM kimi_k3/amd/kda.py:110-127），b 就在里面；输出门是全秩 g，也在里面，
  // 所以既没有 beta 叶也没有 g_b 叶。2026-09-09 权重字节逐层归因抓出双计。
  assert.deepEqual(attention.children.map((node) => node.name), [
    "QKV projection",
    "decay low-rank projection",
    "qkv causal short convolution",
    "KDA recurrent state",
    "gated RMSNorm",
    "output projection",
  ]);
  const kimiProjection = attention.children.find((node) => node.name === "QKV projection");
  assert.equal(kimiProjection.output_shape[2], 49376);
  assert.equal(kimiProjection.attributes.fused_projection_width, 49376);
  assert.deepEqual(attention.children[0].attributes.implementation, {
    input_projection: "in_proj_qkvgfab",
    beta_projection: "b_proj",
    decay_projection: ["f_a_proj", "f_b_proj"],
    short_convolution: "conv1d",
    output_gate: "in_proj_qkvgfab.g",
  });
  const moeLayer = decoder.children.find((node) => node.attributes.range === "1..1");
  const moe = moeLayer.children.find((node) => node.type === "moe");
  assert.ok(moe.id.endsWith(".block_sparse_moe"), `Kimi-K3 MoE HF attr is block_sparse_moe, got ${moe.id}`);
  assert.ok(moe.children.some((node) => node.name === "routed expert latent down projection"));
  assert.ok(moe.children.some((node) => node.name === "routed expert latent up projection"));
  const shared = moe.children.find((node) => node.id.endsWith(".shared_experts"));
  assert.equal(shared.attributes.intermediate_size, 6144);
  const layerZeroResidual = kdaLayer.children.find((node) => node.id.endsWith(".attn_res_pre"));
  assert.equal(layerZeroResidual.attributes.execution_skipped, true);
  assert.equal(kdaLayer.attributes.block_write, true);
  assert.equal(kdaLayer.attributes.snapshot_count_in, 0);
  const layerOne = decoder.children.find((node) => node.attributes.range === "1..1");
  const layerOneResidual = layerOne.children.find((node) => node.id.endsWith(".attn_res_pre"));
  assert.equal(layerOne.attributes.block_write, false);
  assert.equal(layerOne.attributes.snapshot_count_in, 1);
  assert.equal(layerOneResidual.attributes.candidate_states, 2);
  assert.equal(treeView(structure).children.find((node) => node.id === "output_attn_residual").attributes.candidate_states, 9);
});

test("maps DeepSeek V4 compression variants and hash MoE without duplicating framework kernels", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/deepseek-ai/DeepSeek-V4-Flash/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.deepEqual((attentionScheduleOf(normalized) || []).every((kind) => kind === "dsv4"), true);
  assert.deepEqual(normalized.compressRatios.slice(0, 4), [0, 0, 4, 128]);
  assert.equal(normalized.numHashLayers, 3);
  assert.equal(normalized.dsaIndexHeadDim, 128);
  assert.equal(normalized.multiHyperConnection, true);
  assert.equal(normalized.mhcNumResidualStreams, 4);

  const resolved = resolveArchitecture(normalized, { modelId: "deepseek-ai/DeepSeek-V4-Flash" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const hashLayer = decoder.children[0];
  const hashAttention = hashLayer.children.find((node) => node.type === "attention");
  const hashMoe = hashLayer.children.find((node) => node.type === "moe");
  assert.equal(hashAttention.attributes.attention_kind, "dsv4");
  assert.equal(hashAttention.attributes.compress_ratio, 0);
  assert.equal(hashAttention.children.find((node) => node.name === "sliding-window MQA").attributes.operator_id, "dsv4_swa_attention");
  assert.ok(hashMoe.children.some((node) => node.attributes.operator_id === "dsv4_hash_route"));
  assert.equal(hashMoe.children.some((node) => node.name === "top-k expert routing"), false);
  assert.ok(hashMoe.children.some((node) => node.name === "shared expert branch add"));

  const sparseLayer = decoder.children.find((node) => node.attributes.range === "2..2");
  const sparseAttention = sparseLayer.children.find((node) => node.type === "attention");
  assert.equal(sparseAttention.attributes.compress_ratio, 4);
  const sparseCompressor = sparseAttention.children.find((node) => node.name === "compressed KV/state compressor");
  const sparseIndexer = sparseCompressor.children.find((node) => node.name === "DeepSeek V4 C4 sparse indexer");
  assert.equal(sparseIndexer.attributes.implementation[0], "transformers.DeepseekV4Indexer");
  assert.equal(sparseIndexer.attributes.operator_id, "dsv4_indexer");
  assert.equal(sparseAttention.children.find((node) => node.name === "C4 sparse MLA attention").attributes.operator_id, "dsv4_sparse_mla");

  const compressedLayer = decoder.children.find((node) => node.attributes.range === "3..3");
  const compressedAttention = compressedLayer.children.find((node) => node.type === "attention");
  assert.equal(compressedAttention.attributes.compress_ratio, 128);
  assert.equal(compressedAttention.children.find((node) => node.name === "compressed MLA attention").attributes.operator_id, "dsv4_compressed_attention");
  assert.equal(compressedLayer.children.find((node) => node.type === "moe").children.some((node) => node.name === "top-k expert routing"), true);
  const mtp = treeView(structure).children.find((node) => node.id === "mtp");
  assert.equal(mtp.name, "MTP");
  assert.equal(mtp.attributes.modules, 1);
  assert.equal(mtp.attributes.class, "DeepSeekV4MultiTokenPredictorLayer");
  assert.ok(mtp.children.some((node) => node.id === "mtp.e_proj"));
  assert.ok(mtp.children.some((node) => node.id === "mtp.h_proj"));
  assert.ok(mtp.children.some((node) => node.id === "mtp.hc_head"));
});

test("maps DeepSeek V4 DSpark as an independent draft, not MTP-3", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/deepseek-ai/DeepSeek-V4-Flash-0731/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.deepEqual(normalized.dsparkTargetLayerIds, [40, 41, 42]);
  assert.equal(normalized.dsparkBlockSize, 5);
  assert.equal(normalized.dsparkMarkovRank, 256);
  assert.equal(normalized.mtpModules, 1);
  const resolved = resolveArchitecture(normalized, { modelId: "deepseek-ai/DeepSeek-V4-Flash-0731" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const root = treeView(structure);
  const draft = root.children.find((node) => node.id === "mtp");
  assert.equal(draft.name, "DSpark");
  assert.equal(draft.attributes.class, "DSparkDeepseekV4Model");
  assert.equal(draft.type, "dspark");
  assert.equal(draft.attributes.modules, 1);
  assert.equal(draft.attributes.stages, 3);
  assert.deepEqual(draft.attributes.dspark_target_layer_ids, [40, 41, 42]);
  assert.ok(draft.children.some((node) => node.id === "mtp.main_proj"));
  assert.ok(draft.children.some((node) => node.id === "mtp.0"));
  assert.ok(draft.children.some((node) => node.id === "mtp.1"));
  assert.ok(draft.children.some((node) => node.id === "mtp.2"));
  assert.ok(draft.children.some((node) => node.id === "mtp.markov_head"));
  assert.ok(draft.children.some((node) => node.id === "mtp.confidence_head"));
  const stage0 = draft.children.find((node) => node.id === "mtp.0");
  const attn = stage0.children.find((node) => node.type === "attention");
  assert.equal(attn.attributes.compress_ratio, 0);
  assert.ok(attn.children.some((node) => node.attributes.operator_id === "dsv4_swa_attention"));
  const decoder = root.children.find((node) => node.id === "layers");
  assert.equal(decoder.attributes.num_hidden_layers, 43);
});

test("maps Qwen4Exp GDN, QSA, PLE, and delayed HyperConnection boundaries", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.8-Flash-Next/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(recipeLinearAttentionMode(normalized), "qwen4_exp");
  assert.deepEqual((attentionScheduleOf(normalized) || []).reduce((counts, kind) => {
    counts[kind] = (counts[kind] || 0) + 1;
    return counts;
  }, {}), { linear: 36, qsa: 12 });
  assert.equal(normalized.hyperConnectionCount, 4);
  assert.equal(normalized.hyperConnectionLowrank, 320);
  assert.deepEqual(normalized.pleLayerIds, [2]);
  // Qwen4Exp checkpoint 只给 shared_expert_intermediate_size，不给 n_shared_experts。
  // vLLM / modeling_qwen4_exp：intermediate_size > 0 ⇒ 1 个 shared expert + gate。
  assert.equal(normalized.sharedExperts, 1);
  assert.equal(normalized.sharedExpertGate, true);

  const resolved = resolveArchitecture(normalized, { modelId: "Qwen/Qwen3.8-Flash-Next" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const firstLayer = decoder.children[0];
  // GR Eq(30–34): read contracts, scalar-gated write preserves all branches.
  assert.deepEqual(firstLayer.children.map((node) => node.name), [
    "wide residual input",
    "Gated Residual read",
    "LINEAR Attention",
    "Gated Residual write",
    "Gated Residual read",
    "Routed MoE",
    "Gated Residual write",
  ]);
  const linear = firstLayer.children.find((node) => node.type === "attention");
  assert.ok(linear.id.endsWith(".linear_attn"), `Qwen4Exp GDN attr should be linear_attn, got ${linear.id}`);
  assert.equal(linear.attributes.class, "Qwen4ExpTextGatedDeltaNet");
  assert.equal(linear.children.length, 8);
  assert.equal(linear.children.find((node) => node.name === "qkvz split").attributes.operator_id, "qwen_qkvz_split");
  assert.equal(linear.children.find((node) => node.name === "output projection").attributes.communication_role, "tp_attention_output");
  assert.equal(linear.children.find((node) => node.name === "KDA recurrent state").attributes.decay_activation, "softplus");
  const firstMoe = firstLayer.children.find((node) => node.type === "moe");
  assert.ok(firstMoe.children.some((node) => node.id.endsWith(".shared_experts")));
  assert.ok(firstMoe.children.some((node) => node.name === "Shared Expert Gate"));
  assert.ok(firstMoe.children.some((node) => node.name === "shared expert branch add"));
  const pleLayer = decoder.children.find((node) => node.attributes.range === "1..1");
  assert.equal(pleLayer.children.find(node => node.type === "ple").name, "PLE");
  const qsaLayer = decoder.children.find((node) => node.attributes.range === "3..3");
  const qsaAttn = qsaLayer.children.find((node) => node.type === "attention");
  assert.equal(qsaAttn.attributes.attention_kind, "qsa");
  assert.ok(qsaAttn.id.endsWith(".self_attn"), `Qwen4Exp QSA slot should be self_attn, got ${qsaAttn.id}`);
  assert.equal(qsaAttn.attributes.class, "Qwen4ExpTextAttention");
  assert.equal(treeView(structure).children.find((node) => node.id === "hyper_connection_mixer").name, "Gated Residual final read");
  const ple = pleLayer.children.find((node) => node.type === "ple");
  assert.equal(ple.attributes.ngram_size, 3);
  assert.equal(ple.attributes.heads_per_ngram, 8);
  assert.equal(ple.attributes.conv_dilation, 3);
  const ngramWrap = ple.children[0];
  const ngram = ngramWrap.children[0];
  assert.equal(ngramWrap.type, "ngram-embedding");
  assert.equal(ngramWrap.attributes.class, "Qwen4ExpTextNGramEmbedding");
  assert.equal(ngram.type, "embedding");
  assert.equal(ngram.attributes.class, "Embedding");
  assert.equal(ngram.attributes.vocab_size, 320001536);
  assert.equal(ngram.attributes.hidden_size, 160);
  assert.equal(ngram.attributes.weightMatrices[0].class, "replicated");
  assert.equal(ngram.attributes.weightMatrices[0].out * ngram.attributes.weightMatrices[0].in, 51200245760);
  assert.equal(ple.children[1].attributes.operator_id, "ple");
  const mtp = treeView(structure).children.find((node) => node.id === "mtp");
  assert.equal(mtp.attributes.class, "Qwen4ExpMultiTokenPredictor");
  assert.ok(mtp.children.some((node) => node.id === "mtp.fc_embedding"));
  assert.ok(mtp.children.some((node) => node.id === "mtp.fc_hidden"));
  assert.ok(mtp.children.some((node) => node.id === "mtp.hyper_connection_mixer"));
  const mtpAttn = mtp.children.find((node) => node.id === "mtp.layer")?.children.find((node) => node.type === "attention");
  assert.equal(mtpAttn?.attributes.attention_kind, "qsa");
});

test("maps Qwen3.5/3.6/3.8 GDN, full attention gate, and shared expert semantics", () => {
  const denseConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-27B/config.json"), "utf8"));
  const denseNormalized = normalizeConfig(denseConfig);
  assert.equal(recipeLinearAttentionMode(denseNormalized), "qwen3_5");
  assert.equal(recipeNormMode(denseNormalized), "gemma_rmsnorm");
  assert.equal(denseNormalized.partialRotaryFactor, 0.25);
  assert.deepEqual((attentionScheduleOf(denseNormalized) || []).reduce((counts, kind) => {
    counts[kind] = (counts[kind] || 0) + 1;
    return counts;
  }, {}), { linear: 48, qwen35_full: 16 });

  const denseResolved = resolveArchitecture(denseNormalized, { modelId: "Qwen/Qwen3.5-27B" });
  const denseStructure = materializeModelStructure(createStructureIr({
    network: buildNetwork(denseResolved, denseNormalized),
    normalized: denseNormalized,
    resolved: denseResolved,
  }));
  const denseDecoder = treeView(denseStructure).children.find((node) => node.id === "layers");
  const linear = denseDecoder.children[0].children.find((node) => node.type === "attention");
  assert.deepEqual(linear.children.map((node) => node.name), [
    "QKV projection",
    "qkvz split",
    "beta projection",
    "forget/decay gate projection",
    "qkv causal short convolution",
    "KDA recurrent state",
    "gated RMSNorm",
    "output projection",
  ]);
  assert.equal(linear.children.find((node) => node.name === "qkvz split").attributes.operator_id, "qwen_qkvz_split");
  const full = denseDecoder.children.find((node) => node.attributes.range === "3..3").children.find((node) => node.type === "attention");
  assert.equal(full.name, "Qwen3.5 Full Attention");
  assert.equal(full.attributes.attention_kind, "qwen35_full");
  assert.equal(full.children.find((node) => node.name === "rotary position embedding").attributes.partial_rotary_factor, 0.25);
  assert.equal(full.children.find((node) => node.name === "Q attention Gemma RMSNorm").attributes.operator_id, "gemma_rmsnorm");
  assert.equal(full.children.find((node) => node.name === "attention output gate").attributes.operator_id, "attention_output_gate");
  const denseMtp = treeView(denseStructure).children.find((node) => node.id === "mtp");
  assert.equal(denseMtp.attributes.class, "Qwen3_5MultiTokenPredictor");
  assert.ok(denseMtp.children.some((node) => node.id === "mtp.fc"));
  const denseMtpAttn = denseMtp.children.find((node) => node.id === "mtp.layer")?.children.find((node) => node.type === "attention");
  assert.equal(denseMtpAttn?.attributes.attention_kind, "qwen35_full");

  const moeConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/Qwen/Qwen3.5-35B-A3B/config.json"), "utf8"));
  const moeNormalized = normalizeConfig(moeConfig);
  assert.equal(moeNormalized.sharedExperts, 1);
  assert.equal(moeNormalized.sharedExpertGate, true);
  const moeResolved = resolveArchitecture(moeNormalized, { modelId: "Qwen/Qwen3.5-35B-A3B" });
  const moeStructure = materializeModelStructure(createStructureIr({
    network: buildNetwork(moeResolved, moeNormalized),
    normalized: moeNormalized,
    resolved: moeResolved,
  }));
  const moe = treeView(moeStructure).children.find((node) => node.id === "layers").children[0].children.find((node) => node.type === "moe");
  assert.ok(moe.children.some((node) => node.id.endsWith(".shared_experts")));
  assert.ok(moe.children.some((node) => node.name === "Shared Expert Gate"));
  assert.ok(moe.children.some((node) => node.name === "shared expert branch add"));
});

test("maps DeepSeek V3.2 and GLM DSA latent/indexer paths with top-k reuse schedule", () => {
  const deepseekConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/deepseek-ai/DeepSeek-V3.2/config.json"), "utf8"));
  const deepseekNormalized = normalizeConfig(deepseekConfig);
  assert.equal((attentionScheduleOf(deepseekNormalized) || []).length, 61);
  assert.equal((attentionScheduleOf(deepseekNormalized) || []).every((kind) => kind === "qsa"), true);
  assert.equal((indexerScheduleOf(deepseekNormalized) || []).every((kind) => kind === "compute"), true);
  const deepseekResolved = resolveArchitecture(deepseekNormalized, { modelId: "deepseek-ai/DeepSeek-V3.2" });
  const deepseekStructure = materializeModelStructure(createStructureIr({
    network: buildNetwork(deepseekResolved, deepseekNormalized),
    normalized: deepseekNormalized,
    resolved: deepseekResolved,
  }));
  const deepseekAttention = treeView(deepseekStructure).children.find((node) => node.id === "layers").children[0].children.find((node) => node.type === "attention");
  assert.deepEqual(deepseekAttention.children.map((node) => node.name), [
    "query down projection",
    "query latent RMSNorm",
    "query up projection",
    "KV compression projection",
    "KV latent and rope split",
    "KV latent RMSNorm",
    "KV expansion projection",
    "rotary position embedding",
    "indexer query projection",
    "indexer key projection",
    "indexer head-weight projection",
    "indexer key LayerNorm",
    "DSA indexer",
    "DSA sparse MLA attention",
    "output projection",
  ]);
  assert.equal(deepseekAttention.children.find((node) => node.name === "DSA indexer").attributes.indexer_mode, "compute");
  assert.equal(deepseekAttention.children.find((node) => node.name === "KV latent and rope split").attributes.operator_id, "mla_kv_split");

  const glmConfig = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/zai-org/GLM-5.2/config.json"), "utf8"));
  const glmNormalized = normalizeConfig(glmConfig);
  assert.deepEqual((indexerScheduleOf(glmNormalized) || []).slice(0, 8), ["compute", "compute", "compute", "reuse", "reuse", "reuse", "compute", "reuse"]);
  const glmResolved = resolveArchitecture(glmNormalized, { modelId: "zai-org/GLM-5.2" });
  const glmStructure = materializeModelStructure(createStructureIr({
    network: buildNetwork(glmResolved, glmNormalized),
    normalized: glmNormalized,
    resolved: glmResolved,
  }));
  const glmDecoder = treeView(glmStructure).children.find((node) => node.id === "layers");
  assert.deepEqual(glmDecoder.children.slice(0, 4).map((node) => node.attributes.range), ["0..1", "2..2", "3..5", "6..6"]);
  assert.equal(glmDecoder.children[2].children.find((node) => node.type === "attention").children.find((node) => node.name === "shared top-k index reference").attributes.indexer_mode, "reuse");
});

test("maps MiniMax M3 dense/sparse attention and sigmoid-routed shared MoE", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/MiniMaxAI/MiniMax-M3/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.deepEqual((attentionScheduleOf(normalized) || []).reduce((counts, kind) => {
    counts[kind] = (counts[kind] || 0) + 1;
    return counts;
  }, {}), { gqa: 3, sparse: 57 });
  assert.deepEqual((layerScheduleOf(normalized) || []).reduce((counts, kind) => {
    counts[kind] = (counts[kind] || 0) + 1;
    return counts;
  }, {}), { dense: 3, moe: 57 });
  assert.equal(recipeNormMode(normalized), "gemma_rmsnorm");
  assert.equal(normalized.sparseIndexHeads, 4);
  assert.equal(normalized.sparseIndexDim, 128);
  assert.equal(normalized.sparseTopkBlocks, 16);
  assert.equal(normalized.sparseBlockSize, 128);
  assert.equal(normalized.sharedExperts, 1);
  assert.equal(normalized.sharedExpertIntermediateSize, 3072);

  const resolved = resolveArchitecture(normalized, { modelId: "MiniMaxAI/MiniMax-M3" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "language_model.layers" || node.id === "language_model" || node.id === "layers");
  assert.equal(decoder.children[0].attributes.range, "0..2");
  assert.equal(decoder.children[1].attributes.range, "3..59");
  const sparseLayer = decoder.children[1];
  const attention = sparseLayer.children.find((node) => node.type === "attention");
  assert.deepEqual(attention.children.map((node) => node.name), [
    "fused QKV + index projection",
    "main/index QKV split",
    "Q Gemma RMSNorm",
    "K Gemma RMSNorm",
    "partial rotary position embedding",
    "index Q Gemma RMSNorm",
    "index K Gemma RMSNorm",
    "index partial rotary position embedding",
    "MiniMax M3 block indexer",
    "MiniMax M3 block-sparse GQA",
    "output projection",
  ]);
  assert.equal(attention.children.find((node) => node.name === "MiniMax M3 block indexer").attributes.disable_index_value, true);
  const moe = sparseLayer.children.find((node) => node.type === "moe");
  assert.ok(moe.id.endsWith(".mlp"), `MiniMax-M3 MoE HF attr is mlp, got ${moe.id}`);
  assert.equal(moe.children.find((node) => node.name === "router logits").attributes.scoring_func, "sigmoid");
  assert.equal(moe.children.find((node) => node.name === "expert MLP").attributes.activation, "swigluoai_uninterleave");
  assert.ok(moe.children.some((node) => node.name === "shared expert branch add"));
});

test("maps MiniMax M2 separate QKV, QK norms, and partial RoPE", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/MiniMaxAI/MiniMax-M2.7/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(normalized.modelType, "minimax_m2");
  assert.equal(normalized.rotaryDim, 64);
  assert.equal(normalized.qkNormType, "per_layer");
  const resolved = resolveArchitecture(normalized, { modelId: "MiniMaxAI/MiniMax-M2.7" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const attention = decoder.children[0].children.find((node) => node.type === "attention");
  assert.deepEqual(attention.children.map((node) => node.name), [
    "q projection",
    "k projection",
    "v projection",
    "Q RMSNorm",
    "K RMSNorm",
    "partial rotary position embedding",
    "SDPA attention",
    "output projection",
  ]);
  assert.equal(attention.children.find((node) => node.name === "q projection").attributes.weightMatrices[0].shape[0], 48 * 128);
  const moe = decoder.children[0].children.find((node) => node.type === "moe");
  assert.ok(moe.id.endsWith(".block_sparse_moe"), `MiniMax-M2 HF attr is block_sparse_moe, got ${moe.id}`);
  assert.equal(moe.children.find((node) => node.name === "router logits").attributes.scoring_func, "sigmoid");
});

test("maps Kimi K2 family MLA latent norms and shared expert branch", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/moonshotai/Kimi-K2-Base/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(normalized.qLoraRank, 1536);
  assert.equal(normalized.kvLoraRank, 512);
  assert.equal(normalized.sharedExperts, 1);
  assert.equal(normalized.sharedExpertIntermediateSize, 2048);
  const resolved = resolveArchitecture(normalized, { modelId: "moonshotai/Kimi-K2-Base" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const mlaLayer = decoder.children.find((node) => node.children?.some((child) => child.type === "attention" && child.attributes.attention_kind === "mla"));
  const attention = mlaLayer.children.find((node) => node.type === "attention");
  assert.deepEqual(attention.children.slice(0, 8).map((node) => node.name), [
    "query down projection",
    "query latent RMSNorm",
    "query up projection",
    "KV compression projection",
    "KV latent and rope split",
    "KV latent RMSNorm",
    "KV expansion projection",
    "rotary position embedding",
  ]);
  assert.ok(attention.children.some((node) => node.id.endsWith(".q_a_layernorm")));
  assert.ok(attention.children.some((node) => node.id.endsWith(".kv_a_layernorm")));
  assert.ok(attention.children.some((node) => node.id.endsWith(".kv_a_proj_with_mqa")));
  const moeLayer = decoder.children.find((node) => node.children?.some((child) => child.type === "moe"));
  const moe = moeLayer.children.find((node) => node.type === "moe");
  assert.ok(moe.children.some((node) => node.name === "shared expert branch add"));
});

test("DeepSeek V3 MLA canonical IDs follow published module attributes", () => {
  for (const modelId of ["deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-V3.1"]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models", modelId, "config.json")));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const prefix = structure.graph.nodes.find(node => node.canonical_id === "layers.0.self_attn");
    const children = structure.graph.nodes.filter(node => node.parent_id === prefix.id);
    assert.ok(children.some(node => node.canonical_id === "layers.0.self_attn.q_a_layernorm"), modelId);
    assert.ok(children.some(node => node.canonical_id === "layers.0.self_attn.kv_a_layernorm"), modelId);
    assert.ok(children.some(node => node.canonical_id === "layers.0.self_attn.kv_a_proj_with_mqa"), modelId);
    assert.equal(children.some(node => node.canonical_id.endsWith(".q_a_norm")), false, modelId);
  }
});

test("maps GLM4.7 separate QKV, QK norm, partial RoPE, and shared MoE", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/zai-org/GLM-4.7/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  assert.equal(normalized.modelType, "glm4_moe");
  assert.equal(normalized.attentionBias, true);
  assert.equal(normalized.useQkNorm, true);
  assert.equal(normalized.partialRotaryFactor, 0.5);
  assert.equal(normalized.sharedExperts, 1);
  assert.equal(normalized.sharedExpertIntermediateSize, 1536);
  const resolved = resolveArchitecture(normalized, { modelId: "zai-org/GLM-4.7" });
  const structure = materializeModelStructure(createStructureIr({
    network: buildNetwork(resolved, normalized),
    normalized,
    resolved,
  }));
  const decoder = treeView(structure).children.find((node) => node.id === "layers");
  const attention = decoder.children[0].children.find((node) => node.type === "attention");
  assert.equal(attention.children[0].name, "q projection");
  assert.equal(attention.children[1].name, "k projection");
  assert.equal(attention.children[2].name, "v projection");
  assert.equal(attention.children.find((node) => node.name === "Q RMSNorm").attributes.operator_id, "rmsnorm");
  assert.equal(attention.children.find((node) => node.name === "partial rotary position embedding").attributes.partial_rotary_factor, 0.5);
  const moeLayer = decoder.children.find((node) => node.children?.some((child) => child.type === "moe"));
  const moe = moeLayer.children.find((node) => node.type === "moe");
  assert.equal(moe.children.find((node) => node.name === "router logits").attributes.scoring_func, "sigmoid");
  assert.ok(moe.children.some((node) => node.name === "shared expert branch add"));
});

test("MiniMax M2/M3 attention edges are builder-declared", () => {
  for (const modelPath of ["models/MiniMaxAI/MiniMax-M2.7/config.json", "models/MiniMaxAI/MiniMax-M3/config.json", "models/zai-org/GLM-4.7/config.json"]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, modelPath), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId: modelPath });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const attentionIds = new Set(structure.graph.nodes.filter((node) => node.type === "attention").map((node) => node.id));
    const semanticAttentionEdges = structure.graph.edges.filter((edge) => edge.evidence === "semantic-flow" && [...attentionIds].some((id) => edge.source.startsWith(`${id}.`)));
    assert.equal(semanticAttentionEdges.length, 0, modelPath);
    assert.ok(structure.graph.edges.some((edge) => edge.evidence === "declared"), modelPath);
  }
});

test("Qwen3.5/3.6 linear and full attention edges are builder-declared", () => {
  for (const modelPath of ["models/Qwen/Qwen3.5-0.8B/config.json", "models/Qwen/Qwen3.6-27B/config.json"]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, modelPath), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId: modelPath });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const attentionIds = new Set(structure.graph.nodes.filter((node) => node.type === "attention").map((node) => node.id));
    assert.equal(structure.graph.edges.filter((edge) => edge.evidence === "semantic-flow" && [...attentionIds].some((id) => edge.source.startsWith(`${id}.`))).length, 0, modelPath);
  }
});

test("QSA variants use builder-declared graph edges", () => {
  for (const modelPath of [
    "models/deepseek-ai/DeepSeek-V3.2/config.json",
    "models/zai-org/GLM-5.3/config.json",
    "models/zai-org/GLM-5.3-Flash/config.json",
    "models/Qwen/Qwen3.8-Flash-Next/config.json",
  ]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, modelPath), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId: modelPath });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const qsaIds = new Set(structure.graph.nodes.filter((node) => node.type === "attention" && node.attributes.attention_kind === "qsa").map((node) => node.id));
    assert.equal(structure.graph.edges.filter((edge) => edge.evidence === "semantic-flow" && [...qsaIds].some((id) => edge.source.startsWith(`${id}.`))).length, 0, modelPath);
  }
});

test("DeepSeek V4 DSV4 attention edges are builder-declared", () => {
  for (const modelPath of ["models/deepseek-ai/DeepSeek-V4-Flash/config.json", "models/deepseek-ai/DeepSeek-V4-Pro/config.json"]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, modelPath), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId: modelPath });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const dsv4Ids = new Set(structure.graph.nodes.filter((node) => node.type === "attention" && node.attributes.attention_kind === "dsv4").map((node) => node.id));
    assert.equal(structure.graph.edges.filter((edge) => edge.evidence === "semantic-flow" && [...dsv4Ids].some((id) => edge.source.startsWith(`${id}.`))).length, 0, modelPath);
  }
});

test("DeepSeek V4 Flash Vision DSV4 graph connects every attention node", () => {
  const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "models/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/config.json"), "utf8"));
  const normalized = normalizeConfig(config);
  const resolved = resolveArchitecture(normalized, { modelId: "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp" });
  const structure = materializeModelStructure(createStructureIr({ network: buildNetwork(resolved, normalized), normalized, resolved }));
  const attention = structure.graph.nodes.find((node) => node.type === "attention" && node.attributes.attention_kind === "dsv4");
  const children = structure.graph.nodes.filter((node) => node.parent_id === attention.id);
  const edges = structure.graph.edges.filter((edge) => edge.source.startsWith(`${attention.id}.`) && edge.target.startsWith(`${attention.id}.`));
  assert.equal(children.length, 10);
  assert.equal(edges.length, 10);
  assert.ok(children.every((node) => edges.some((edge) => edge.source === node.id || edge.target === node.id)));
});

test("Kimi K3, GLM5 Flash, and Qwen4Exp linear edges are builder-declared", () => {
  for (const modelPath of [
    "models/moonshotai/Kimi-K3/config.json",
    "models/zai-org/GLM-5.3-Flash/config.json",
    "models/Qwen/Qwen3.8-Flash-Next/config.json",
  ]) {
    const config = JSON.parse(fs.readFileSync(path.join(repoRoot, modelPath), "utf8"));
    const normalized = normalizeConfig(config);
    const resolved = resolveArchitecture(normalized, { modelId: modelPath });
    const structure = materializeModelStructure(createStructureIr({
      network: buildNetwork(resolved, normalized),
      normalized,
      resolved,
    }));
    const linearIds = new Set(structure.graph.nodes.filter((node) => node.type === "attention" && node.attributes.attention_kind === "linear").map((node) => node.id));
    assert.equal(structure.graph.edges.filter((edge) => edge.evidence === "semantic-flow" && [...linearIds].some((id) => edge.source.startsWith(`${id}.`))).length, 0, modelPath);
  }
});
