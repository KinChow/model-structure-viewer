import { graphNodeAt } from "../../structure/graph/selectors.js";

export function explorerCollections(graph) {
  const inputs = new Map();
  for (const edge of graph.edges ?? []) {
    if (edge.kind !== "dataflow" || edge.source === edge.target) continue;
    const edges = inputs.get(edge.target) ?? [];
    edges.push({ sourceNodeId: edge.source, sourceNodeOutputId: "0", targetNodeInputId: String(edges.length) });
    inputs.set(edge.target, edges);
  }
  const groups = new Map();
  function namespace(parentId) {
    if (!parentId || parentId === graph.root_id) return "";
    if (groups.has(parentId)) return groups.get(parentId);
    const parent = graphNodeAt(graph, parentId);
    if (!parent) return "";
    const label = (parent.name || parent.type).replaceAll("/", "∕");
    const path = [namespace(parent.parent_id), label + " · " + parentId].filter(Boolean).join("/");
    groups.set(parentId, path);
    return path;
  }
  const nodes = graph.nodes.map(node => ({
    id: node.id, label: node.name || node.type, namespace: namespace(node.parent_id),
    incomingEdges: inputs.get(node.id) ?? [],
    attrs: [{ key: "module", value: node.canonical_id || node.id }, { key: "type", value: node.type }],
  }));
  return [{ label: "MSV", graphs: [{ id: "model", nodes }] }];
}

export function explorerOverlay(lens, metric) {
  const results = {};
  for (const [id, entry] of Object.entries(lens ?? {})) {
    const value = entry.metrics?.[metric];
    if (Number.isFinite(value)) results[id] = { value };
  }
  return { results };
}
