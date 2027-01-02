import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildStructureFromConfig } from "../../structure/buildStructure.js";
import { graphRoot } from "../../structure/graph/selectors.js";
import { layoutGraph } from "../layout.js";
import { layoutGraphWithElkOnly as layoutGraphWithElk } from "../elkOnlyLayout.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function expandedPaths(rootView) {
  const paths = new Set();
  function visit(node, currentPath) {
    paths.add(currentPath);
    (node.children || []).forEach((child, index) => visit(child, `${currentPath}.${index}`));
  }
  visit(rootView, "root");
  return paths;
}

test("all built-in templates use semantic graph edges for multi-operator modules", async () => {
  const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models/catalog.json"), "utf8"));
  const checked = [];
  for (const entry of catalog.models) {
    if (entry.structure_mode === "checkpoint-skeleton") continue;
    const config = JSON.parse(await fs.readFile(path.join(repoRoot, "models", entry.config_path), "utf8"));
    const structure = buildStructureFromConfig(config, { modelId: entry.model_id, source: "builtin-layout-test" });
    const graph = layoutGraph(structure, expandedPaths(graphRoot(structure.graph)));
    for (const parent of graph.nodes) {
      if (!(["attention", "mlp", "moe"].includes(parent.node?.type))) continue;
      const childDepth = parent.path.split(".").length + 1;
      const children = graph.nodes.filter((node) => node.path.startsWith(`${parent.path}.`) && node.path.split(".").length === childDepth);
      const edges = graph.edges.filter((edge) => edge.source.startsWith(`${parent.path}.`) && edge.target.startsWith(`${parent.path}.`));
      assert.equal(edges.some((edge) => edge.evidence === "module-order"), false, `${entry.model_id}: ${parent.node.name} has a sequential-only layout edge`);
      assert.ok(edges.filter((edge) => edge.evidence === "declared").length >= 2, `${entry.model_id}: ${parent.node.name} has no semantic flow`);
      checked.push({ modelId: entry.model_id, parent: parent.node.name, children: children.length });
    }
  }
  assert.ok(checked.length > 0);
});

test("all built-in template root-level dataflow edges retain a routed path after full expansion", async () => {
  const catalog = JSON.parse(await fs.readFile(path.join(repoRoot, "models/catalog.json"), "utf8"));
  let rootEdges = 0;
  for (const entry of catalog.models) {
    if (entry.structure_mode === "checkpoint-skeleton") continue;
    const config = JSON.parse(await fs.readFile(path.join(repoRoot, "models", entry.config_path), "utf8"));
    const structure = buildStructureFromConfig(config, { modelId: entry.model_id, source: "builtin-layout-route-test" });
    const graph = await layoutGraphWithElk(layoutGraph(structure, expandedPaths(graphRoot(structure.graph))));
    const siblingEdges = graph.edges.filter((edge) => (
      edge.kind === "dataflow"
      && edge.source.split(".").length === 2
      && edge.target.split(".").length === 2
    ));
    assert.ok(
      siblingEdges.every((edge) => Array.isArray(edge.bendPoints)),
      `${entry.model_id}: root-level edge lost its final-coordinate route`,
    );
    rootEdges += siblingEdges.length;
  }
  assert.ok(rootEdges > 0);
});
