import { graphNodeAt } from "../../structure/graph/selectors.js";

export function isDeclaredDataflowEdge(edge) {
  return edge?.kind === "dataflow" && (!edge.evidence || edge.evidence === "declared");
}

/** Count declared vs inferred dataflow edges in Graph v2 for renderer disclosure. */
export function edgeEvidenceSummary(graph) {
  let declared = 0;
  let inferred = 0;
  const byEvidence = {};
  for (const edge of graph?.edges ?? []) {
    if (edge.kind !== "dataflow" || edge.source === edge.target) continue;
    const ev = edge.evidence || "declared";
    byEvidence[ev] = (byEvidence[ev] || 0) + 1;
    if (ev === "declared") declared += 1;
    else inferred += 1;
  }
  return { declared, inferred, total: declared + inferred, byEvidence };
}

/**
 * Convert Graph v2 into Model Explorer collections.
 * Model Explorer renders all edges with one line style, so by default only
 * declared dataflow edges are emitted; inferred edges (module-order / shape-match)
 * are opted in explicitly and carry evidence/relation/label metadata.
 */
export function explorerCollections(graph, { includeInferred = false } = {}) {
  const inputs = new Map();
  const inferredInputsByNode = new Map();
  for (const edge of graph.edges ?? []) {
    if (edge.kind !== "dataflow" || edge.source === edge.target) continue;
    const evidence = edge.evidence || "declared";
    const inferred = evidence !== "declared";
    if (inferred) {
      inferredInputsByNode.set(edge.target, (inferredInputsByNode.get(edge.target) || 0) + 1);
      if (!includeInferred) continue;
    }
    const edges = inputs.get(edge.target) ?? [];
    const metadata = [
      { key: "evidence", value: evidence },
      ...(edge.relation ? [{ key: "relation", value: String(edge.relation) }] : []),
      ...(edge.label ? [{ key: "label", value: String(edge.label) }] : []),
    ];
    edges.push({
      sourceNodeId: edge.source,
      sourceNodeOutputId: "0",
      targetNodeInputId: String(edges.length),
      metadata,
    });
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
  const nodes = graph.nodes.map((node) => {
    const inferredCount = inferredInputsByNode.get(node.id) || 0;
    return {
      id: node.id,
      label: node.name || node.type,
      namespace: namespace(node.parent_id),
      incomingEdges: inputs.get(node.id) ?? [],
      attrs: [
        { key: "module", value: node.canonical_id || node.id },
        { key: "type", value: node.type },
        ...(inferredCount > 0 ? [{ key: "inferred_inputs", value: String(inferredCount) }] : []),
      ],
    };
  });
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
