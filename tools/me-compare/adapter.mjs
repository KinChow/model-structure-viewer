// Standalone developer-only Graph v2 -> Model Explorer adapter for parity
// comparison against React Flow + ELK. Never imported by frontend/src/.
import { graphNodeAt } from "../../frontend/src/structure/graph/selectors.js";

export function isDeclaredDataflowEdge(edge) {
  return edge?.kind === "dataflow" && edge.evidence === "declared";
}

/** Count declared vs inferred/unknown dataflow edges in Graph v2. */
export function edgeEvidenceSummary(graph) {
  let declared = 0;
  let inferred = 0;
  const byEvidence = {};
  for (const edge of graph?.edges ?? []) {
    if (edge.kind !== "dataflow" || edge.source === edge.target) continue;
    const ev = edge.evidence || "unknown";
    byEvidence[ev] = (byEvidence[ev] || 0) + 1;
    if (ev === "declared") declared += 1;
    else inferred += 1;
  }
  return { declared, inferred, total: declared + inferred, byEvidence };
}

/** Convert Graph v2 into Model Explorer collections for parity verification. */
export function explorerCollections(graph, { includeInferred = true } = {}) {
  const inputs = new Map();
  const inferredInputsByNode = new Map();
  for (const edge of graph.edges ?? []) {
    if (edge.kind !== "dataflow" || edge.source === edge.target) continue;
    const evidence = edge.evidence || "unknown";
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
    const path = [namespace(parent.parent_id), `${label} · ${parentId}`].filter(Boolean).join("/");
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
