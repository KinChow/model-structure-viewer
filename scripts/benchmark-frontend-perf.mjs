#!/usr/bin/env node
/**
 * Reproducible frontend performance & memory benchmark suite (Stage 7):
 * 1) Cold-start vs hot-path structure build & cost analysis on large models
 * 2) PP=1..128 projection & PD transfer latency + sparse scope read counts
 * 3) Large-model first (cold) vs warm ELK layout and focused subgraph layout
 * 4) Dual-pane comparison lens + SVG export latency & memory delta
 * 5) Repeated model switching heap retention check (run with --expose-gc for exact GC)
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildStructureFromConfig } from "../frontend/src/structure/buildStructure.js";
import { analyzeModel } from "../frontend/src/cost/analyzeModel.js";
import { projectPlan } from "../frontend/src/cost/parallel.js";
import { pdKvTransferBytes } from "../frontend/src/cost/comm.js";
import { PUBLIC_CHIPS } from "../frontend/src/cost/chips/public.js";
import { buildNodeLens, classifyNodeLensForChip } from "../frontend/src/diagram/lens.js";
import { prepareNodeLensRows } from "../frontend/src/cost/nodeLens.js";
import { buildFocusedLayoutGraph } from "../frontend/src/diagram/focusGraph.js";
import { layoutGraphWithElkOnly } from "../frontend/src/diagram/elkOnlyLayout.js";
import { renderLayoutGraphToSvg } from "../frontend/src/diagram/exportSvg.js";
import { graphCollapsiblePaths } from "../frontend/src/structure/graph/selectors.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CATALOG = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", "catalog.json"), "utf8"));

function readConfig(modelId) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, "models", modelId, "config.json"), "utf8"));
}

function medianMs(fn, runs = 7) {
  fn();
  const samples = [];
  for (let i = 0; i < runs; i += 1) {
    const start = performance.now();
    fn();
    samples.push(performance.now() - start);
  }
  samples.sort((a, b) => a - b);
  return +samples[Math.floor(runs / 2)].toFixed(3);
}

function heapMiB() {
  return +(process.memoryUsage().heapUsed / (1024 * 1024)).toFixed(2);
}

async function run() {
  const chipA = PUBLIC_CHIPS[0];
  const chipB = PUBLIC_CHIPS[1] || PUBLIC_CHIPS[0];
  const largeModels = [
    "Qwen/Qwen3.5-122B-A10B",
    "zai-org/GLM-5.4",
    "moonshotai/Kimi-K3.1-Pro",
  ];

  // 1. Cold vs hot build & analysis
  const coldHot = [];
  const builtByModel = new Map();
  for (const id of largeModels) {
    const cfg = readConfig(id);
    const t0 = performance.now();
    const structure = buildStructureFromConfig(cfg, { modelId: id });
    const coldBuildMs = +(performance.now() - t0).toFixed(3);
    const t1 = performance.now();
    const analysis = analyzeModel({ structure, machine: chipA });
    const coldAnalyzeMs = +(performance.now() - t1).toFixed(3);
    const hotBuildMs = medianMs(() => buildStructureFromConfig(cfg, { modelId: id }), 5);
    const hotAnalyzeMs = medianMs(() => analyzeModel({ structure, machine: chipA }), 5);
    builtByModel.set(id, { structure, analysis });
    coldHot.push({
      model: id,
      nodes: structure.graph.nodes.length,
      coldBuildMs,
      hotBuildMs,
      coldAnalyzeMs,
      hotAnalyzeMs,
    });
  }

  // 2. PP=1..128 projection & PD transfer scaling on Kimi-K3.1-Pro
  const kimi = builtByModel.get("moonshotai/Kimi-K3.1-Pro");
  const accounting = kimi.analysis.cost.memory.accounting;
  const ppScaling = [1, 4, 16, 64, 128].map((pp) => {
    const plan = { tp: 1, pp };
    const options = { graph: kimi.structure.graph, accounting, config: kimi.analysis.config, plan };
    const counter = { reads: 0 };
    const wrap = (item) => Object.defineProperty({ ...item }, "scope", {
      get() {
        counter.reads += 1;
        return item.scope;
      },
    });
    projectPlan({
      ...options,
      accounting: { ...accounting, pools: accounting.pools.map(wrap), buffers: accounting.buffers.map(wrap) },
    });
    return {
      pp,
      scopeReads: counter.reads,
      projectionMs: medianMs(() => projectPlan(options), 7),
      pdTransferMs: medianMs(() => pdKvTransferBytes({
        config: kimi.analysis.config,
        prefillAccounting: accounting,
        pdPlan: { decode_plan: plan },
      }), 7),
    };
  });

  // 3. Large-model first (cold) vs warm ELK layout + focused subgraph layout
  const kimiGraph = kimi.structure.graph;
  const focusTarget = kimiGraph.nodes.find((n) => n.name === "Vision Tower")
    || kimiGraph.nodes.find((n) => n.parent_id === kimiGraph.root_id && graphCollapsiblePaths(kimiGraph).has(n.id));
  const expandedFocus = new Set([kimiGraph.root_id, focusTarget.id]);
  const allCollapsible = graphCollapsiblePaths(kimiGraph);
  for (const node of kimiGraph.nodes) {
    if (node.id.startsWith(`${focusTarget.id}.`) && allCollapsible.has(node.id)) expandedFocus.add(node.id);
  }
  const focusedBase = buildFocusedLayoutGraph(kimi.structure, expandedFocus, focusTarget.id);
  const tElkCold = performance.now();
  const coldLayout = await layoutGraphWithElkOnly(focusedBase);
  const coldElkMs = +(performance.now() - tElkCold).toFixed(3);
  const tElkWarm = performance.now();
  await layoutGraphWithElkOnly(focusedBase);
  const warmElkMs = +(performance.now() - tElkWarm).toFixed(3);

  // 4. Dual-pane comparison lens: real chip-reuse path vs full rebuild + SVG export
  const preparedPrimary = prepareNodeLensRows(kimi.structure, { phase: "prefill", plan: { tp: 8, pp: 1 } });
  if (typeof globalThis.gc === "function") globalThis.gc();
  const beforeFreshHeapMiB = heapMiB();
  const tFresh = performance.now();
  const lensFresh = buildNodeLens(kimi.structure, chipB, { phase: "prefill", plan: { tp: 8, pp: 1 } });
  const freshCompareMs = +(performance.now() - tFresh).toFixed(3);
  const afterFreshHeapMiB = heapMiB();

  if (typeof globalThis.gc === "function") globalThis.gc();
  const beforeReuseHeapMiB = heapMiB();
  const tReuse = performance.now();
  const lensReused = classifyNodeLensForChip(preparedPrimary, chipB, {});
  const reuseCompareMs = +(performance.now() - tReuse).toFixed(3);
  const afterReuseHeapMiB = heapMiB();

  const tSvg = performance.now();
  const svg = renderLayoutGraphToSvg(coldLayout, { language: "en" });
  const svgMs = +(performance.now() - tSvg).toFixed(3);

  // 5. Repeated model switching heap retention check
  const switchIds = CATALOG.models.slice(0, 15).map((m) => m.model_id);
  if (typeof globalThis.gc === "function") globalThis.gc();
  const heapBeforeSwitchesMiB = heapMiB();
  for (const id of switchIds) {
    const s = buildStructureFromConfig(readConfig(id), { modelId: id });
    analyzeModel({ structure: s, machine: chipA });
  }
  if (typeof globalThis.gc === "function") globalThis.gc();
  const heapAfterSwitchesMiB = heapMiB();

  const report = {
    coldHot,
    ppScaling,
    layout: {
      model: "moonshotai/Kimi-K3.1-Pro",
      focusTarget: focusTarget.name,
      nodes: coldLayout.nodes.length,
      edges: coldLayout.edges.length,
      coldElkMs,
      warmElkMs,
    },
    dualCanvasAndSvg: {
      lensNodesFresh: Object.keys(lensFresh.nodes || {}).length,
      lensNodesReused: Object.keys(lensReused.nodes || {}).length,
      freshCompareMs,
      reuseCompareMs,
      freshHeapDeltaMiB: +(afterFreshHeapMiB - beforeFreshHeapMiB).toFixed(2),
      reuseHeapDeltaMiB: +(afterReuseHeapMiB - beforeReuseHeapMiB).toFixed(2),
      svgBytes: svg.length,
      svgMs,
    },
    modelSwitching: {
      modelsSwitched: switchIds.length,
      gcAvailable: typeof globalThis.gc === "function",
      beforeHeapMiB: heapBeforeSwitchesMiB,
      afterHeapMiB: heapAfterSwitchesMiB,
      deltaHeapMiB: +(heapAfterSwitchesMiB - heapBeforeSwitchesMiB).toFixed(2),
    },
  };
  console.log(JSON.stringify(report, null, 2));
  if (process.argv.includes("--check-budgets")) {
    const expectedScopeReads = accounting.pools.length + accounting.buffers.length;
    const badPp = ppScaling.find((entry) => entry.scopeReads !== expectedScopeReads);
    if (badPp) {
      throw new Error(`PP=${badPp.pp} scopeReads=${badPp.scopeReads} !== ${expectedScopeReads}`);
    }
    if (report.dualCanvasAndSvg.lensNodesFresh !== report.dualCanvasAndSvg.lensNodesReused) {
      throw new Error("Dual-pane chip reuse node count mismatch");
    }
    if (report.modelSwitching.gcAvailable && report.modelSwitching.deltaHeapMiB > 16) {
      throw new Error(`Model switching retained heap delta ${report.modelSwitching.deltaHeapMiB} MiB > 16 MiB`);
    }
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
