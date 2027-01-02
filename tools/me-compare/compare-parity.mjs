// Developer parity gate: compare Graph v2 vs React Flow layout projection
// vs standalone Model Explorer adapter across all built-in models on BOTH
// original IDs and fully opaque renumbered IDs (including root_id).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildStructureFromArtifacts } from "../../frontend/src/structure/buildStructure.js";
import { createModelArtifacts } from "../../frontend/src/model/modelArtifacts.js";
import { layoutGraph } from "../../frontend/src/diagram/layout.js";
import { buildLayoutProjection } from "../../frontend/src/diagram/layoutProjection.js";
import { graphCollapsiblePaths } from "../../frontend/src/structure/graph/selectors.js";
import { edgeEvidenceSummary, explorerCollections } from "./adapter.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const modelsRoot = path.join(repoRoot, "models");
const catalog = JSON.parse(fs.readFileSync(path.join(modelsRoot, "catalog.json"), "utf8"));
const list = Array.isArray(catalog) ? catalog : (catalog.models || []);

function loadJson(filePath) {
  return fs.existsSync(filePath) ? JSON.parse(fs.readFileSync(filePath, "utf8")) : null;
}

function symmetricDiffCount(left, right) {
  const leftSet = new Set(left);
  const rightSet = new Set(right);
  let diff = 0;
  for (const item of leftSet) if (!rightSet.has(item)) diff += 1;
  for (const item of rightSet) if (!leftSet.has(item)) diff += 1;
  return diff;
}

function edgeTuple(source, target, evidence, relation, label) {
  return JSON.stringify([source, target, evidence ?? "unknown", relation || null, label || null]);
}

function expectedNamespace(node, rootId, byId) {
  if (!node.parent_id || node.parent_id === rootId) return "";
  const parent = byId.get(node.parent_id);
  if (!parent) return "";
  const prefix = expectedNamespace(parent, rootId, byId);
  const seg = `${(parent.name || parent.type).replaceAll("/", "∕")} · ${parent.id}`;
  return prefix ? `${prefix}/${seg}` : seg;
}

function renumberGraphOpaque(graph, prefix = "n") {
  const idMap = new Map(graph.nodes.map((node, index) => [node.id, `${prefix}${index}`]));
  return {
    ...graph,
    root_id: idMap.get(graph.root_id),
    nodes: graph.nodes.map((node) => ({
      ...node,
      id: idMap.get(node.id),
      parent_id: node.parent_id != null ? idMap.get(node.parent_id) : null,
    })),
    edges: (graph.edges || []).map((edge) => ({
      ...edge,
      source: idMap.get(edge.source) ?? edge.source,
      target: idMap.get(edge.target) ?? edge.target,
    })),
  };
}

function verifyGraphParity(id, graph) {
  const rawNodeIds = graph.nodes.map((n) => n.id);
  const rf = layoutGraph({ graph }, graphCollapsiblePaths(graph));
  const projection = buildLayoutProjection(rf, { topLevelFlow: "linear" });
  const me = explorerCollections(graph, { includeInferred: true })[0].graphs[0];
  const dataflowEdges = (graph.edges || []).filter((e) => e.kind === "dataflow" && e.source !== e.target);
  const rawTuples = dataflowEdges.map((e) => edgeTuple(e.source, e.target, e.evidence, e.relation, e.label));
  const rfTuples = (rf.edges || [])
    .filter((e) => e.kind === "dataflow")
    .map((e) => edgeTuple(e.source, e.target, e.evidence, e.relation, e.label));
  const meTuples = me.nodes.flatMap((n) =>
    (n.incomingEdges || []).map((inc) => {
      const meta = Object.fromEntries((inc.metadata || []).map((m) => [m.key, m.value]));
      return edgeTuple(inc.sourceNodeId, n.id, meta.evidence, meta.relation, meta.label);
    }),
  );

  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const nsById = new Map(me.nodes.map((n) => [n.id, n.namespace]));
  const rfNodeDiff = symmetricDiffCount(rawNodeIds, rf.nodes.map((n) => n.path));
  const meNodeDiff = symmetricDiffCount(rawNodeIds, me.nodes.map((n) => n.id));
  const rfEdgeDiff = symmetricDiffCount(rawTuples, rfTuples);
  const meEdgeDiff = symmetricDiffCount(rawTuples, meTuples);
  const rfEdgeCountMismatch = new Set(rawTuples).size !== rfTuples.length ? 1 : 0;
  const rfBadParent = graph.nodes.filter((n) => n.parent_id && projection.layoutParentByPath.get(n.id) !== n.parent_id).length;
  const meBadNamespace = graph.nodes.filter((n) => nsById.get(n.id) !== expectedNamespace(n, graph.root_id, byId)).length;

  return {
    id,
    nodes: rawNodeIds.length,
    dataflow: dataflowEdges.length,
    rfNodeDiff,
    meNodeDiff,
    rfEdgeDiff,
    meEdgeDiff,
    rfEdgeCountMismatch,
    rfBadParent,
    meBadNamespace,
  };
}

let completed = 0;
let totalNodes = 0;
let totalDataflow = 0;
const failures = [];

for (const entry of list) {
  const id = typeof entry === "string" ? entry : (entry.id || entry.model_id);
  const dir = path.join(modelsRoot, id);
  const configPath = path.join(dir, "config.json");
  const config = loadJson(configPath);
  if (!config) {
    failures.push({ id, error: `Missing catalog config: ${configPath}` });
    continue;
  }
  const structure = buildStructureFromArtifacts(createModelArtifacts({
    config,
    modelId: id,
    checkpointTruth: loadJson(path.join(dir, "skeleton-truth.json")) ?? loadJson(path.join(dir, "header-truth.json")),
    sourceRef: loadJson(path.join(dir, "source-ref.json")),
  }));
  const graph = structure.graph;
  const orig = verifyGraphParity(id, graph);
  const opaque = verifyGraphParity(`${id}#opaque`, renumberGraphOpaque(graph));
  completed += 1;
  totalNodes += orig.nodes;
  totalDataflow += orig.dataflow;
  for (const check of [orig, opaque]) {
    const failed = check.rfNodeDiff || check.meNodeDiff || check.rfEdgeDiff || check.meEdgeDiff
      || check.rfEdgeCountMismatch || check.rfBadParent || check.meBadNamespace;
    if (failed) {
      failures.push({ ...check, evidence: edgeEvidenceSummary(graph) });
    }
  }
}

if (completed !== list.length) {
  failures.push({ error: `Completed ${completed}/${list.length} catalog models` });
}

console.log(JSON.stringify({
  completed,
  catalogTotal: list.length,
  checkedGraphs: completed * 2,
  totalNodes,
  totalDataflow,
  failures: failures.length,
}, null, 2));

if (failures.length > 0) {
  console.error(failures);
  process.exit(1);
}
