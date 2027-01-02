import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadModelArtifacts } from "../frontend/src/model/loadModelArtifacts.js";
import { buildStructureFromArtifacts, buildStructureFromConfig } from "../frontend/src/structure/buildStructure.js";
import { normalizeConfig } from "../frontend/src/structure/config/normalize.js";
import { isCheckpointSkeletonGraph } from "../frontend/src/structure/graph/selectors.js";
import { formulaForOperator } from "../frontend/src/structure/operators/formulas/index.js";
import { prepareNodeLensRows } from "../frontend/src/cost/nodeLens.js";
import { projectPlan } from "../frontend/src/cost/parallel.js";
import { aggregateCost } from "../frontend/src/cost/aggregate.js";
import { analyzeModel, buildWorkspaceMemoryContext } from "../frontend/src/cost/analyzeModel.js";
import { PUBLIC_CHIPS } from "../frontend/src/cost/chips/public.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models", "catalog.json"), "utf8"));

// --dump-graphs <dir>：把每模型 structure.graph 落盘（供 NV-1 对账 harness 作 msv_graph）。
// 不传该参数时行为不变（仍只打印通过/节点数）。
const dumpArgIndex = process.argv.indexOf("--dump-graphs");
const dumpDir = dumpArgIndex !== -1 ? path.resolve(process.argv[dumpArgIndex + 1]) : null;
if (dumpDir) await fs.mkdir(dumpDir, { recursive: true });

const results = [];
// P7（步骤 7）：判据全部改走 structure.graph——legacy root 视图已停产。
// 层级判据 = root_id 直接子节点（parent_id 挂接 + order 排序）；算子注册
// 检查遍历全部图节点，语义 id 取 canonical_id（与原树节点 id 同源）。
function topLevelNodes(graph) {
  return (graph?.nodes || [])
    .filter((node) => node.parent_id === graph.root_id)
    .sort((left, right) => (left.order || 0) - (right.order || 0) || left.id.localeCompare(right.id));
}

async function readOptionalJson(directory, filename) {
  try {
    return JSON.parse(await fs.readFile(path.join(directory, filename), "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return null;
    throw error;
  }
}

function validateCheckpointGraph(structure) {
  const { graph, summary } = structure;
  const errors = [];
  if (summary.strategy !== "skeleton-truth-file" || !isCheckpointSkeletonGraph(graph)) {
    errors.push("missing checkpoint structure");
  }
  if (!(summary.parameters_total > 0) || !graph.nodes.some((node) => node.weight_shapes)) {
    errors.push("missing checkpoint parameter or shape evidence");
  }
  if (graph.nodes.some((node) => node.type === "operator" || node.input_shape || node.output_shape)
    || graph.edges.some((edge) => edge.evidence !== "module-order")) {
    errors.push("checkpoint structure includes inferred forward semantics");
  }
  return errors;
}

function collectValidationErrors(structure, normalized) {
  const errors = [];
  const graph = structure?.graph;
  if (!structure?.summary || !graph?.nodes?.length || topLevelNodes(graph).length === 0) {
    errors.push("missing summary/graph/top-level graph nodes");
    return errors;
  }
  if (structure.source?.diagnostics?.resolution === "unsupported") {
    errors.push("resolved to unsupported");
  }
  const topLevel = topLevelNodes(graph);
  if (normalized.layers && !topLevel.some((node) => node.type === "decoder")) {
    errors.push("text layers exist but decoder is missing");
  }
  if (normalized.hasVision && !topLevel.some((node) => node.type === "vision-encoder")) {
    errors.push("vision config exists but vision graph is missing");
  }
  for (const node of graph.nodes) {
    if (node.input_shape != null && (!Array.isArray(node.input_shape) || !node.input_shape.every(Number.isInteger))) {
      errors.push(`node ${node.canonical_id || node.id} has non-array/non-integer input_shape`);
    }
    if (node.output_shape != null && (!Array.isArray(node.output_shape) || !node.output_shape.every(Number.isInteger))) {
      errors.push(`node ${node.canonical_id || node.id} has non-array/non-integer output_shape`);
    }
    if (node.type !== "operator") continue;
    const formulaId = node.attributes?.operator_id;
    if (!formulaId || !formulaForOperator(formulaId)) {
      errors.push(`operator ${node.canonical_id || node.id} has no registered formula`);
    }
  }
  return errors;
}

for (const entry of catalog.models) {
  try {
    const directory = path.dirname(path.join(repoRoot, "models", entry.config_path));
    const config = await readOptionalJson(directory, "config.json");
    const [skeleton, header, sourceRef] = await Promise.all([
      readOptionalJson(directory, "skeleton-truth.json"),
      readOptionalJson(directory, "header-truth.json"),
      readOptionalJson(directory, "source-ref.json"),
    ]);
    const checkpoint = skeleton ?? header;
    const modelId = entry.model_id;
    const normalized = normalizeConfig(config);
    const artifacts = await loadModelArtifacts(
      { source: "builtin", model_id: modelId },
      {
        fetchBuiltinConfig: async () => ({ model_id: modelId, revision: entry.revision, config }),
        fetchBuiltinSkeletonTruth: async () => checkpoint,
        fetchBuiltinSourceRef: async () => sourceRef,
        deferCheckpointTruth: true,
      },
    );
    const structure = buildStructureFromArtifacts(artifacts);
    const checkpointOnly = entry.structure_mode === "checkpoint-skeleton";
    const errors = checkpointOnly
      ? validateCheckpointGraph(structure)
      : collectValidationErrors(structure, normalized);
    if (entry.revision && (
      artifacts.configCommit !== entry.revision || artifacts.checkpointTruthCommit !== entry.revision
    )) {
      errors.push("missing or mismatched pinned checkpoint revision");
    }
    const template = checkpointOnly ? null
      : buildStructureFromConfig(config, { modelId, source: "built-in config verification" });
    if (template) errors.push(...collectValidationErrors(template, normalized).map((error) => `config-only: ${error}`));
    let costComplete = false;
    let evidenceMacParity = false;
    let weightParity = false;
    if (!checkpointOnly && template) {
      const memCtx = buildWorkspaceMemoryContext(structure, { config: normalized });
      if (!memCtx.checkpointCapacityUsable) {
        errors.push(`built-in checkpoint trust unusable: ${structure.source?.checkpoint_trust?.reason || "unknown"}`);
      }
      const liveCost = aggregateCost({
        graph: memCtx.graph,
        config: memCtx.config,
        parameterCount: memCtx.parameterCount,
        logicalParameterTotal: memCtx.logicalParameterTotal,
        storageBytes: memCtx.storageBytes,
        checkpointTruthStatus: memCtx.checkpointTruthStatus,
        checkpointCapacityUsable: memCtx.checkpointCapacityUsable,
        phase: "decode",
        batch: 1,
        sequence: 2048,
      });
      const tplCost = aggregateCost({
        graph: template.graph,
        config: normalized,
        phase: "decode",
        batch: 1,
        sequence: 2048,
      });
      const analyzed = analyzeModel({
        structure,
        machine: PUBLIC_CHIPS[0],
        phase: "decode",
        loads: { prefill: { batch: 1, sequence: 2048 }, decode: { batch: 1, sequence: 2048 } },
        gpusPerNode: 8,
      });
      if (!analyzed.forwardSupported || analyzed.cost?.memory?.weightBytes !== liveCost.memory.weightBytes) {
        errors.push("analyzeModel weight parity mismatch against aggregateCost");
      }
      const lens = prepareNodeLensRows(structure, {
        phase: "decode", batch: 1, sequence: 2048, nodeCosts: liveCost.nodes, config: normalized,
      });
      const projection = projectPlan({ graph: structure.graph, config: normalized, accounting: liveCost.memory.accounting });
      const root = lens.rows?.find(row => row.path === structure.graph.root_id);
      const total = liveCost.memory.weightBytes;
      weightParity = total > 0 && [root?.aggregate_weightBytes, projection.stages[0]?.weightBytes]
        .every(value => Number.isFinite(value) && Math.abs(value - total) <= total * 1e-6);
      if (!weightParity) errors.push("single-device root and stage weights must match resident weights");
      costComplete = Boolean(liveCost.computeComplete && tplCost.computeComplete);
      evidenceMacParity = liveCost.totalMacs === tplCost.totalMacs;
      if (!costComplete) errors.push("cost accounting incomplete at decode seq=2048");
      if (!evidenceMacParity) {
        errors.push(`truth/template MAC mismatch: live=${liveCost.totalMacs} vs template=${tplCost.totalMacs}`);
      }
    }
    if (dumpDir && structure?.graph) {
      const file = path.join(dumpDir, `${entry.model_id.replace(/\//g, "__")}.graph.json`);
      await fs.writeFile(file, JSON.stringify(template?.graph ?? structure.graph));
    }
    const ok = errors.length === 0;
    results.push({
      model_id: entry.model_id,
      ok,
      structure_mode: checkpointOnly ? "checkpoint-skeleton" : "forward-template",
      cost_complete: costComplete,
      weight_parity: weightParity,
      evidence_mac_parity: evidenceMacParity,
      architecture: structure?.summary?.architecture || null,
      graph_root: structure?.graph?.nodes?.find((node) => node.id === structure.graph.root_id)?.name || null,
      nodes: structure?.graph?.nodes?.length || 0,
      error: errors.join("; "),
    });
  } catch (error) {
    results.push({
      model_id: entry.model_id,
      ok: false,
      architecture: null,
      graph_root: null,
      nodes: 0,
      error: error.stack || error.message,
    });
  }
}

const failed = results.filter((result) => !result.ok);
const forwardTemplates = results.filter((result) => result.structure_mode === "forward-template").length;
const checkpointSkeletons = results.filter((result) => result.structure_mode === "checkpoint-skeleton").length;
const costCompleteCount = results.filter((result) => result.cost_complete).length;
const evidenceParityCount = results.filter((result) => result.evidence_mac_parity).length;
console.log(JSON.stringify({
  total: results.length,
  passed: results.length - failed.length,
  failed: failed.length,
  forward_templates: forwardTemplates,
  checkpoint_skeletons: checkpointSkeletons,
  cost_complete: costCompleteCount,
  weight_parity: results.filter(result => result.weight_parity).length,
  evidence_mac_parity: evidenceParityCount,
}, null, 2));

if (failed.length > 0) {
  console.log(JSON.stringify(failed, null, 2));
  process.exit(1);
}

for (const result of results) {
  console.log(`${result.model_id}\t${result.architecture}\tnodes=${result.nodes}`);
}
