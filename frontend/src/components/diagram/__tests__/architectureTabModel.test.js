import assert from "node:assert/strict";
import test from "node:test";
import { buildStructureFromConfig } from "../../../structure/buildStructure.js";
import { PUBLIC_CHIPS } from "../../../cost/chips/public.js";
import { prepareNodeLensRows } from "../../../cost/nodeLens.js";
import { COMPARISON_MODE } from "../../../diagram/compare.js";
import {
  buildSvgExportOptions,
  computeCompareLensResult,
  diagramLabels,
} from "../architectureTabModel.js";

const MINI_CONFIG = {
  architectures: ["Qwen3ForCausalLM"],
  num_hidden_layers: 2,
  hidden_size: 256,
  intermediate_size: 512,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  head_dim: 64,
  vocab_size: 1024,
  tie_word_embeddings: true,
};

test("diagramLabels returns localized English and Chinese UI strings", () => {
  const en = diagramLabels("en");
  const zh = diagramLabels("zh");
  assert.equal(en.architecture, "Architecture");
  assert.equal(en.chipComparison, "Chip comparison");
  assert.equal(zh.architecture, "架构");
  assert.equal(zh.chipComparison, "芯片对比");
});

test("computeCompareLensResult reuses primaryPreparedRows on chip comparison and falls back on plan comparison", () => {
  const structure = buildStructureFromConfig(MINI_CONFIG, { modelId: "test/mini" });
  const chipA = PUBLIC_CHIPS[0];
  const chipB = PUBLIC_CHIPS[1] || PUBLIC_CHIPS[0];
  const plan = { tp: 1, pp: 1, dp: 1, ep: 1, attnMode: "tp" };
  const baseOpts = {
    phase: "prefill",
    batch: 1,
    sequence: 128,
    plan,
    interNode: false,
    interNodeBandwidth: 0,
    commLatencySeconds: 0,
  };

  // Null scenario -> null
  assert.equal(computeCompareLensResult({
    structure,
    comparisonMode: COMPARISON_MODE.OFF,
    compareScenario: null,
    effectiveBaseLensOptions: baseOpts,
    plan,
  }), null);

  // Chip comparison reuses primaryPreparedRows
  const prepared = prepareNodeLensRows(structure, baseOpts);
  assert.equal(prepared.ok, true);
  const reused = computeCompareLensResult({
    structure,
    comparisonMode: COMPARISON_MODE.CHIP,
    primaryPreparedRows: prepared,
    compareScenario: { chip: chipB, plan },
    effectiveBaseLensOptions: baseOpts,
    plan,
  });
  assert.equal(reused.ok, true);
  assert.ok(Object.keys(reused.nodes).length > 0);

  // Plan comparison runs full buildNodeLens with target plan
  const planCompare = computeCompareLensResult({
    structure,
    comparisonMode: COMPARISON_MODE.PLAN,
    primaryPreparedRows: prepared,
    compareScenario: { chip: chipA, plan: { ...plan, tp: 2 } },
    effectiveBaseLensOptions: baseOpts,
    plan,
  });
  assert.equal(planCompare.ok, true);
  assert.ok(Object.keys(planCompare.nodes).length > 0);
});

test("buildSvgExportOptions constructs consistent export payloads with and without comparison", () => {
  const structure = { summary: { model_family: "MiniModel", model_type: "qwen3" } };
  const flips = new Set(["root.0"]);
  const active = new Set(["vram"]);
  const optsCompare = buildSvgExportOptions({
    structure,
    label: "Base",
    theme: "dark",
    language: "en",
    paneNodeLens: {},
    activeLenses: active,
    compareActive: true,
    flipPaths: flips,
    selectedPath: "root.0",
    matchedPaths: new Set(),
    searchActive: true,
    filenameSuffix: "-primary",
  });
  assert.equal(optsCompare.title, "MiniModel");
  assert.equal(optsCompare.comparisonPaths, flips);
  assert.equal(optsCompare.filenameSuffix, "-primary");

  const optsSingle = buildSvgExportOptions({
    structure: { summary: { model_type: "qwen3" } },
    compareActive: false,
    flipPaths: flips,
  });
  assert.equal(optsSingle.title, "qwen3");
  assert.equal(optsSingle.comparisonPaths, undefined);
  assert.equal(optsSingle.theme, "light");

  const optsFallback = buildSvgExportOptions({ structure: null });
  assert.equal(optsFallback.title, "model");
});
