import assert from "node:assert/strict";
import test from "node:test";
import React from "react";
import { buildStructureForPayload, useStructure } from "../useStructure.js";
import { graphRoot } from "../../structure/graph/selectors.js";
import { loadModelArtifacts } from "../../model/loadModelArtifacts.js";
function findNode(structure, canonicalId) {
  return structure.graph.nodes.find(node => (node.canonical_id || node.id) === canonicalId) || null;
}

test("a pinned built-in config rejects a sidecar from a different commit", async () => {
  const revision = "a".repeat(40);
  const otherRevision = "b".repeat(40);
  const artifacts = await loadModelArtifacts({ source: "builtin", model_id: "org/example" }, {
    fetchBuiltinConfig: async () => ({ config: {}, revision }),
    fetchBuiltinSkeletonTruth: async () => ({ revision: otherRevision, parameterTotal: 123 }),
    fetchBuiltinSourceRef: async () => null,
    deferCheckpointTruth: true,
  });
  assert.equal(artifacts.configCommit, revision);
  assert.equal(artifacts.checkpointTruth, null);
  assert.equal(artifacts.checkpointTruthCommit, null);
  assert.ok(artifacts.deferredTruth);
});

test("buildStructureForPayload handles pasted config in the frontend without API", async () => {
  const payload = {
    source: "config",
    config_json: {
      model_type: "deepseek_v3",
      architectures: ["DeepseekV3ForCausalLM"],
      num_hidden_layers: 2,
      hidden_size: 7168,
      num_attention_heads: 128,
      n_routed_experts: 256
    }
  };
  const structure = await buildStructureForPayload(payload);
  assert.equal(structure.summary.strategy, "frontend-architecture-template");
  assert.equal(structure.summary.architecture, "DeepseekV3ForCausalLM");
});
test("buildStructureForPayload keeps local safetensors truth for a picked directory", async () => {
  const structure = await buildStructureForPayload({
    source: "config",
    source_label: "local directory",
    checkpoint_truth: {
      parameterTotal: 12345,
      parameterCount: {
        BF16: 12345
      },
      tensors: []
    },
    config_json: {
      model_type: "qwen3",
      architectures: ["Qwen3ForCausalLM"],
      num_hidden_layers: 2,
      hidden_size: 1024,
      num_attention_heads: 16
    }
  });
  assert.equal(structure.source.kind, "local directory");
  assert.equal(structure.summary.parameters_total, 12345);
  assert.deepEqual(structure.summary.parameters_by_dtype, {
    BF16: 12345
  });
});
test("buildStructureForPayload reads built-in config without backend API", async () => {
  const structure = await buildStructureForPayload({
    source: "builtin",
    model_id: "Qwen/Qwen3.5-0.8B",
    revision: "main"
  }, {
    fetchHfConfig: async () => {
      throw new Error("HF API should not be called");
    },
    fetchBuiltinConfig: async ({
      modelId
    }) => ({
      model_id: modelId,
      source: {
        kind: "built-in config"
      },
      config: {
        model_type: "qwen3_5",
        architectures: ["Qwen3_5ForConditionalGeneration"],
        num_hidden_layers: 2,
        hidden_size: 1024,
        num_attention_heads: 16
      }
    }),
    fetchTruth: async () => null
  });
  assert.equal(structure.source.kind, "built-in config");
  assert.equal(structure.summary.architecture, "Qwen3_5ForConditionalGeneration");
});
test("built-in model enriches its config with remote safetensors truth", async () => {
  let truthRequest = null;
  const structure = await buildStructureForPayload({
    source: "builtin",
    model_id: "Qwen/Qwen3.5-0.8B",
    endpoint: "huggingface",
    revision: "main"
  }, {
    fetchHfConfig: async () => {
      throw new Error("HF config should not be called");
    },
    fetchBuiltinConfig: async ({
      modelId
    }) => ({
      model_id: modelId,
      source: {
        kind: "built-in config"
      },
      config: {
        model_type: "qwen3",
        architectures: ["Qwen3ForCausalLM"],
        num_hidden_layers: 1,
        hidden_size: 1024,
        num_attention_heads: 16,
        num_key_value_heads: 8
      }
    }),
    fetchTruth: async request => {
      truthRequest = request;
      return {
        tensors: [{
          name: "model.embed_tokens.weight",
          dtype: "BF16",
          shape: [32000, 1024]
        }],
        parameterCount: {
          BF16: 32000 * 1024
        },
        parameterTotal: 32000 * 1024
      };
    }
  });
  const { signal, ...checkpointRequest } = truthRequest;
  assert.equal(signal.aborted, false);
  assert.deepEqual(checkpointRequest, {
    modelId: "Qwen/Qwen3.5-0.8B",
    revision: "main",
    hubUrl: "https://huggingface.co",
    resolvePrefix: ""
  });
  assert.equal(structure.source.kind, "built-in config");
  assert.equal(structure.source.checkpoint_truth, "available");
  assert.equal(structure.summary.strategy, "template+truth");
  assert.equal(structure.summary.parameters_total, 32000 * 1024);
});
test("built-in header-truth sidecar supplies parameterTotal without remote tensors", async () => {
  let remoteTruthCalls = 0;
  const structure = await buildStructureForPayload({
    source: "builtin",
    model_id: "Qwen/Qwen3.5-0.8B",
    endpoint: "huggingface",
    revision: "main"
  }, {
    fetchHfConfig: async () => {
      throw new Error("HF config should not be called");
    },
    fetchBuiltinConfig: async ({
      modelId
    }) => ({
      model_id: modelId,
      source: {
        kind: "built-in config"
      },
      config: {
        model_type: "qwen3",
        architectures: ["Qwen3ForCausalLM"],
        num_hidden_layers: 1,
        hidden_size: 1024,
        num_attention_heads: 16,
        num_key_value_heads: 8
      }
    }),
    fetchTruth: async () => {
      remoteTruthCalls += 1;
      throw new Error("remote header should not be fetched when sidecar exists");
    },
    fetchBuiltinSkeletonTruth: async () => ({
      generated: "safetensors header (fetch-header-truth)",
      method: "hub",
      tensor_count: 9,
      parameterTotal: 123456789,
      parameterCount: {
        BF16: 123456789
      }
    })
  });
  assert.equal(remoteTruthCalls, 0);
  // source 是对象（`{kind, ...}`），展示层只取 kind 字符串——不得出现 "[object Object] + header-truth"
  assert.equal(structure.source.kind, 'built-in config + header-truth');
  assert.equal(structure.source.checkpoint_truth, "available");
  assert.equal(structure.summary.strategy, "template+header-truth");
  assert.equal(structure.summary.parameters_total, 123456789);
  assert.deepEqual(structure.summary.parameters_by_dtype, {
    BF16: 123456789
  });
});
test("built-in config returns before deferred safetensors truth and updates in background", async () => {
  let resolveTruth;
  let truthRequests = 0;
  let backgroundStructure = null;
  let resolveBackgroundUpdate;
  const backgroundUpdate = new Promise(resolve => {
    resolveBackgroundUpdate = resolve;
  });
  const truthPromise = new Promise(resolve => {
    resolveTruth = resolve;
  });
  const structure = await buildStructureForPayload({
    source: "builtin",
    model_id: "Qwen/Qwen3.5-0.8B",
    endpoint: "huggingface",
    revision: "main"
  }, {
    fetchHfConfig: async () => {
      throw new Error("HF config should not be called");
    },
    fetchBuiltinConfig: async ({
      modelId
    }) => ({
      model_id: modelId,
      source: {
        kind: "built-in config"
      },
      config: {
        model_type: "qwen3",
        architectures: ["Qwen3ForCausalLM"],
        num_hidden_layers: 1,
        hidden_size: 1024,
        num_attention_heads: 16
      }
    }),
    fetchTruth: async () => {
      truthRequests += 1;
      return truthPromise;
    },
    onBackgroundUpdate: updated => {
      backgroundStructure = updated;
      resolveBackgroundUpdate();
    }
  });
  assert.equal(truthRequests, 1);
  assert.equal(structure.source.kind, 'built-in config');
  assert.equal(structure.source.checkpoint_truth, "not-requested");
  assert.equal(backgroundStructure, null);
  resolveTruth({
    tensors: [{
      name: "model.embed_tokens.weight",
      dtype: "BF16",
      shape: [32000, 1024]
    }],
    parameterCount: {
      BF16: 32000 * 1024
    },
    parameterTotal: 32000 * 1024
  });
  await backgroundUpdate;
  assert.equal(backgroundStructure?.source.checkpoint_truth, "available");
  assert.equal(backgroundStructure?.summary.parameters_total, 32000 * 1024);
});
test("buildStructureForPayload reads HF config then builds in frontend", async () => {
  const structure = await buildStructureForPayload({
    source: "hf",
    model_id: "moonshotai/Kimi-K2.7-Code",
    revision: "main"
  }, {
    fetchHfConfig: async () => ({
      model_type: "kimi_k2",
      architectures: ["DeepseekV3ForCausalLM"],
      num_hidden_layers: 4,
      hidden_size: 4096,
      num_attention_heads: 32,
      n_routed_experts: 64
    }),
    fetchBuiltinConfig: async () => null,
    fetchTruth: async () => null
  });
  assert.equal(structure.source.kind, "hf config (huggingface)");
  assert.equal(structure.summary.architecture, "DeepseekV3ForCausalLM");
});
test("HF config failure falls back to ModelScope directly", async () => {
  const configRequests = [];
  const structure = await buildStructureForPayload({
    source: "hf",
    model_id: "org/example",
    revision: "main",
    endpoint: "huggingface"
  }, {
    fetchHfConfig: async ({
      endpoint
    }) => {
      configRequests.push(endpoint);
      if (endpoint === "huggingface") throw new Error("HF unavailable");
      return {
        model_type: "qwen3",
        architectures: ["Qwen3ForCausalLM"],
        num_hidden_layers: 1,
        hidden_size: 1024,
        num_attention_heads: 16,
        num_key_value_heads: 8
      };
    },
    fetchBuiltinConfig: async () => {
      throw new Error("built-in config should not be called");
    },
    fetchTruth: async ({
      hubUrl,
      revision
    }) => ({
      tensors: [{
        name: "model.embed_tokens.weight",
        dtype: "BF16",
        shape: [32000, 1024]
      }],
      parameterCount: {
        BF16: 32000 * 1024
      },
      parameterTotal: 32000 * 1024,
      method: `${hubUrl}:${revision}`
    })
  });
  assert.deepEqual(configRequests, ["huggingface", "modelscope"]);
  assert.equal(structure.source.kind, "hf config (modelscope)");
  assert.equal(structure.source.config_endpoint, "modelscope");
  assert.equal(structure.source.checkpoint_truth_endpoint, "modelscope");
  assert.equal(structure.summary.strategy, "template+truth");
});
test("checkpoint mirror requires a pinned config commit and preserves separate revisions", async () => {
  const commit = "1234567890abcdef1234567890abcdef12345678";
  for (const configCommit of [null, commit]) {
    const truthRevisions = [];
    const structure = await buildStructureForPayload({
      source: "hf", model_id: "org/example", revision: "main",
    }, {
      fetchHfConfig: async ({ onCommit }) => {
        onCommit(configCommit);
        return {
          model_type: "qwen3",
          architectures: ["Qwen3ForCausalLM"],
          num_hidden_layers: 1,
          hidden_size: 1024,
          num_attention_heads: 16,
        };
      },
      fetchTruth: async ({ hubUrl, revision }) => {
        truthRevisions.push(revision);
        if (hubUrl.includes("huggingface")) throw new Error("HF checkpoint unavailable");
        return { parameterTotal: 123 };
      },
    });
    assert.equal(structure.source.revision, "main");
    assert.equal(structure.source.config_revision, "main");
    assert.equal(structure.source.config_commit, configCommit);
    assert.equal(structure.source.checkpoint_truth_endpoint, configCommit ? "modelscope" : "huggingface");
    assert.equal(structure.source.checkpoint_truth_revision, configCommit || "main");
    assert.equal(structure.source.checkpoint_truth_commit, configCommit);
    assert.equal(structure.source.checkpoint_truth, configCommit ? "available" : "unverified");
    assert.equal(structure.summary.parameters_total, configCommit ? 123 : null);
    assert.deepEqual(truthRevisions, configCommit ? [commit, commit] : ["main"]);
  }
});

test("buildStructureForPayload enriches HF tree with checkpoint truth when available", async () => {
  const structure = await buildStructureForPayload({
    source: "hf",
    model_id: "Qwen/Qwen3-0.6B",
    revision: "main"
  }, {
    fetchHfConfig: async () => ({
      model_type: "qwen3",
      architectures: ["Qwen3ForCausalLM"],
      num_hidden_layers: 2,
      hidden_size: 1024,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      vocab_size: 151936
    }),
    fetchBuiltinConfig: async () => null,
    fetchTruth: async () => ({
      tensors: [{
        name: "model.embed_tokens.weight",
        dtype: "BF16",
        shape: [151936, 1024]
      }, {
        name: "model.layers.0.self_attn.q_proj.weight",
        dtype: "BF16",
        shape: [1024, 1024]
      }, {
        name: "model.layers.0.mlp.gate_proj.weight",
        dtype: "BF16",
        shape: [4096, 1024]
      }, {
        name: "model.layers.1.self_attn.q_proj.weight",
        dtype: "BF16",
        shape: [1024, 1024]
      }, {
        name: "model.layers.1.mlp.gate_proj.weight",
        dtype: "BF16",
        shape: [4096, 1024]
      }, {
        name: "model.norm.weight",
        dtype: "BF16",
        shape: [1024]
      }],
      parameterCount: {
        BF16: 151936 * 1024 + 1024 * 1024 * 2 + 4096 * 1024 * 2 + 1024
      },
      parameterTotal: 151936 * 1024 + 1024 * 1024 * 2 + 4096 * 1024 * 2 + 1024
    })
  });
  assert.equal(structure.summary.parameters_total, 151936 * 1024 + 1024 * 1024 * 2 + 4096 * 1024 * 2 + 1024);
  assert.equal(structure.summary.strategy, "template+truth");
  assert.equal(structure.source.strategy, "template+truth");

  // 模板算子 q_proj 绑定到 trie 层 0 的真值
  const qProj = findNode(structure, "layers.0.self_attn.q_proj");
  assert.equal(qProj.params, 1024 * 1024);
  assert.equal(qProj.value_source, "checkpoint");
  assert.deepEqual(qProj.weight_shapes.weight, [1024, 1024]);
  assert.equal(qProj.dtype, "BF16");
  // 无模板对应物（rope）不绑定（图 schema：未知扩展字段为 null，不是 undefined）
  const rope = findNode(structure, "layers.0.self_attn.rope");
  assert.equal(rope.params, null);
});
test("无模板 HF 架构把 checkpoint trie 报告为骨架真值", async () => {
  const structure = await buildStructureForPayload({
    source: "hf",
    model_id: "HuggingFaceTB/SmolLM2-135M",
    revision: "main"
  }, {
    fetchHfConfig: async () => ({
      model_type: "llama",
      architectures: ["LlamaForCausalLM"],
      num_hidden_layers: 1,
      hidden_size: 576,
      num_attention_heads: 9
    }),
    fetchBuiltinConfig: async () => null,
    fetchTruth: async () => ({
      tensors: [{
        name: "model.layers.0.self_attn.q_proj.weight",
        dtype: "BF16",
        shape: [576, 576]
      }],
      parameterCount: {
        BF16: 576 * 576
      },
      parameterTotal: 576 * 576
    })
  });
  assert.equal(structure.summary.strategy, "skeleton-truth");
  assert.equal(structure.source.strategy, "skeleton-truth");
  assert.equal(graphRoot(structure.graph).children[0].value_source, "checkpoint");
});
const remoteConfig = {
  model_type: "qwen3",
  architectures: ["Qwen3ForCausalLM"],
  num_hidden_layers: 1,
  hidden_size: 64,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  intermediate_size: 128,
  vocab_size: 256
};
test("legacy auto resolves builtin then remote without local or structure APIs", async () => {
  const calls = [];
  const structure = await buildStructureForPayload({
    source: "auto",
    model_id: "org/remote"
  }, {
    fetchBuiltinConfig: async () => {
      calls.push("builtin");
      throw new Error("not in catalog");
    },
    fetchHfConfig: async () => {
      calls.push("hf");
      return remoteConfig;
    },
    fetchTruth: async () => null
  });
  assert.deepEqual(calls, ["builtin", "hf"]);
  assert.equal(structure.summary.architecture, "Qwen3ForCausalLM");
});
test("legacy local and invalid sources fail before any network access", async t => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (...args) => {
    calls.push(args);
    throw new Error("unexpected fetch");
  });
  for (const payload of [{
    source: "local",
    model_id: "org/model"
  }, {
    source: "local",
    config_path: "/saved/path"
  }]) {
    await assert.rejects(buildStructureForPayload(payload), error => error.issue.code === "model.localDirectoryRequired");
  }
  await assert.rejects(buildStructureForPayload({
    source: "other"
  }), error => error.issue.code === "model.invalidSource");
  for (const value of [null, [], 3, "invalid"]) {
    await assert.rejects(buildStructureForPayload({
      source: "config",
      config_json: value
    }), error => error.issue.code === "model.invalidConfig");
  }
  assert.deepEqual(calls, []);
});
test("all remote failures report model and endpoints without server fallback", async () => {
  const calls = [];
  await assert.rejects(buildStructureForPayload({
    source: "hf",
    model_id: "org/missing"
  }, {
    fetchHfConfig: async ({
      endpoint
    }) => {
      calls.push(endpoint);
      throw new Error("HTTP 404");
    }
  }), error => {
    assert.equal(error.issue.code, "model.remoteConfigFailed");
    assert.equal(error.issue.params.modelId, "org/missing");
    assert.match(error.issue.params.detail, /huggingface: HTTP 404; modelscope: HTTP 404/);
    return true;
  });
  assert.deepEqual(calls, ["huggingface", "modelscope"]);
});


test("aborting a config request stops fallback and prevents a stale build", async () => {
  const controller = new AbortController();
  const endpoints = [];
  let fetchSignal;
  const result = buildStructureForPayload({ source: "hf", model_id: "org/example" }, {
    signal: controller.signal,
    fetchHfConfig: ({ endpoint, signal }) => {
      endpoints.push(endpoint);
      fetchSignal = signal;
      return new Promise(() => {});
    },
    fetchTruth: () => assert.fail("cancelled config must never fetch checkpoint metadata"),
  });
  const rejected = assert.rejects(result, { name: "AbortError" });
  controller.abort();
  await rejected;
  assert.equal(fetchSignal.aborted, true);
  assert.deepEqual(endpoints, ["huggingface"]);
});

test("aborting a deferred checkpoint read prevents a background update", async () => {
  const controller = new AbortController();
  let resolveTruth;
  let fetchSignal;
  const initial = await buildStructureForPayload({ source: "builtin", model_id: "org/example" }, {
    signal: controller.signal,
    fetchBuiltinConfig: async () => ({ config: {
      model_type: "qwen3",
      architectures: ["Qwen3ForCausalLM"],
      num_hidden_layers: 1,
      hidden_size: 1024,
      num_attention_heads: 16,
    } }),
    fetchBuiltinSkeletonTruth: async () => null,
    fetchTruth: ({ signal }) => {
      fetchSignal = signal;
      return new Promise((resolve) => { resolveTruth = resolve; });
    },
    onBackgroundUpdate: () => assert.fail("stale checkpoint update"),
    onBackgroundError: () => assert.fail("aborting is not a checkpoint error"),
  });
  assert.equal(initial.source.checkpoint_truth, "not-requested");
  controller.abort();
  resolveTruth({ parameterTotal: 123 });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(fetchSignal.aborted, true);
});

function mountUseStructureHook() {
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE;
  const hooks = [];
  const pendingEffects = [];
  let hookIndex = 0;
  let currentResult;

  const dispatcher = {
    useState(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) {
        hooks[idx] = { value: typeof initial === "function" ? initial() : initial };
      }
      const cell = hooks[idx];
      const setState = (next) => {
        const value = typeof next === "function" ? next(cell.value) : next;
        if (!Object.is(cell.value, value)) {
          cell.value = value;
          render();
        }
      };
      return [cell.value, setState];
    },
    useRef(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) hooks[idx] = { current: initial };
      return hooks[idx];
    },
    useMemo(factory, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        hooks[idx] = { value: factory(), deps };
      }
      return hooks[idx].value;
    },
    useCallback(fn, deps) {
      return dispatcher.useMemo(() => fn, deps);
    },
    useEffect(effect, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        pendingEffects.push({ idx, effect, deps, prevCleanup: prev?.cleanup });
      }
    },
  };

  function depsEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    return a.every((value, i) => Object.is(value, b[i]));
  }

  function render() {
    hookIndex = 0;
    const prevH = internals.H;
    internals.H = dispatcher;
    try {
      currentResult = useStructure();
    } finally {
      internals.H = prevH;
    }
    while (pendingEffects.length > 0) {
      const item = pendingEffects.shift();
      item.prevCleanup?.();
      const cleanup = item.effect();
      hooks[item.idx] = { deps: item.deps, cleanup: typeof cleanup === "function" ? cleanup : undefined };
    }
    return currentResult;
  }

  render();
  return {
    result: () => currentResult,
    unmount() {
      for (const hook of hooks) {
        if (hook && typeof hook.cleanup === "function") hook.cleanup();
      }
    },
  };
}

function makeConfig(hiddenSize) {
  return {
    model_type: "qwen3",
    architectures: ["Qwen3ForCausalLM"],
    num_hidden_layers: 1,
    hidden_size: hiddenSize,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    intermediate_size: hiddenSize * 2,
    vocab_size: 256,
  };
}

test("useStructure A -> B -> A rapid switching ignores stale responses and keeps final A", async (t) => {
  const requests = [];
  t.mock.method(globalThis, "fetch", (url, { method = "GET", signal } = {}) => {
    const target = String(url);
    if (!target.endsWith("/config.json") || method.toUpperCase() !== "GET" || requests.length >= 3) {
      return Promise.resolve(new Response("not found", { status: 404 }));
    }
    let resolve;
    const promise = new Promise((res, rej) => {
      resolve = res;
      signal?.addEventListener("abort", () => rej(signal.reason), { once: true });
    });
    requests.push({ url: target, signal, resolve });
    return promise;
  });

  const hook = mountUseStructureHook();
  const buildA1 = hook.result().build({ source: "hf", model_id: "org/model-a" });
  const buildB = hook.result().build({ source: "hf", model_id: "org/model-b" });
  const buildA2 = hook.result().build({ source: "hf", model_id: "org/model-a" });

  assert.equal(requests.length, 3);
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(requests[1].signal.aborted, true);
  assert.equal(requests[2].signal.aborted, false);

  // Even if stale responses attempt to resolve, aborted signals prevent stale state commits.
  const headers = { "x-repo-commit": "a".repeat(40) };
  requests[0].resolve(new Response(JSON.stringify(makeConfig(64)), { status: 200, headers }));
  requests[1].resolve(new Response(JSON.stringify(makeConfig(128)), { status: 200, headers }));
  requests[2].resolve(new Response(JSON.stringify(makeConfig(256)), { status: 200, headers }));

  const [resA1, resB, resA2] = await Promise.all([buildA1, buildB, buildA2]);
  assert.equal(resA1, null);
  assert.equal(resB, null);
  assert.equal(resA2.summary.hidden_size, 256);
  assert.equal(hook.result().structure.summary.hidden_size, 256);
  assert.equal(hook.result().error, "");
  assert.equal(hook.result().loading, false);
  hook.unmount();
});

test("useStructure retains previous successful structure when a framework switch fails", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("not found", { status: 404 }));
  const hook = mountUseStructureHook();

  const initial = await hook.result().build(
    { source: "config", config_json: makeConfig(512) },
    { frameworkProfile: "neutral" },
  );
  assert.ok(initial);
  assert.equal(hook.result().structure.summary.hidden_size, 512);
  assert.equal(hook.result().frameworkProfile, "neutral");

  const failed = await hook.result().build(
    { source: "hf", model_id: "org/broken-switch" },
    { frameworkProfile: "vllm" },
  );
  assert.equal(failed, null);
  assert.equal(hook.result().structure, initial);
  assert.equal(hook.result().frameworkProfile, "neutral");
  assert.ok(hook.result().error);
  assert.equal(hook.result().loading, false);
  hook.unmount();
});

test("useStructure ignores delayed metadata/artifact arrival after cancellation", async (t) => {
  let resolveDelayedTruth;
  let delayedTruthSignal;
  t.mock.method(globalThis, "fetch", (url, { signal } = {}) => {
    const target = String(url);
    if (target.endsWith("models/catalog.json")) {
      return Promise.resolve(new Response(JSON.stringify({
        models: [{
          model_id: "org/deferred-model",
          config_path: "org/deferred-model/config.json",
          revision: "main",
        }],
      }), { status: 200 }));
    }
    if (target.includes("models/org/deferred-model/config.json")) {
      return Promise.resolve(new Response(JSON.stringify(makeConfig(128)), { status: 200 }));
    }
    if (target.includes("skeleton-truth.json") || target.includes("header-truth.json") || target.includes("source-ref.json")) {
      return Promise.resolve(new Response("not found", { status: 404 }));
    }
    if (target.includes("org/deferred-model") && target.includes("config.json")) {
      return Promise.resolve(new Response(JSON.stringify(makeConfig(128)), {
        status: 200,
        headers: { "x-repo-commit": "a".repeat(40) },
      }));
    }
    if (target.includes("model.safetensors")) {
      delayedTruthSignal = signal;
      return new Promise((resolve) => {
        resolveDelayedTruth = resolve;
      });
    }
    return Promise.resolve(new Response("not found", { status: 404 }));
  });

  const hook = mountUseStructureHook();
  const initial = await hook.result().build({ source: "builtin", model_id: "org/deferred-model" });
  assert.equal(initial.summary.hidden_size, 128);
  assert.equal(initial.source.checkpoint_truth, "not-requested");

  // Allow the deferred checkpoint metadata request to start before cancelling.
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(delayedTruthSignal, "deferred checkpoint metadata fetch should have started");

  // Switch to another model before deferred safetensors metadata arrives.
  const replacement = await hook.result().build({
    source: "config",
    config_json: makeConfig(1024),
  });
  assert.equal(replacement.summary.hidden_size, 1024);
  assert.equal(delayedTruthSignal.aborted, true);

  // Delayed metadata resolves late; it must be ignored and must not overwrite replacement.
  resolveDelayedTruth?.(new Response(JSON.stringify({ parameterTotal: 999999 }), { status: 200 }));
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(hook.result().structure, replacement);
  assert.equal(hook.result().structure.summary.hidden_size, 1024);
  assert.equal(hook.result().error, "");
  hook.unmount();
});
