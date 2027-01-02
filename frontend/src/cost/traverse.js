import { graphChildren, graphNodeAt } from "../structure/graph/selectors.js";

export function isDiagnosticNode(node) {
  return node?.type === "checkpoint-gaps" || node?.attributes?.execution_role === "diagnostic";
}

export function isExecutionDisabled(node) {
  if (isDiagnosticNode(node)) return true;
  if (node?.attributes?.compute_multiplier === 0) return true;
  return Number.isFinite(node?.repeat) && node.repeat === 0;
}

export function childRepeatMultiplier(node, inheritedMultiplier = 1, { repeatHandled = false } = {}) {
  if (inheritedMultiplier === 0 || isExecutionDisabled(node)) return 0;
  if (repeatHandled) return inheritedMultiplier;
  const repeat = Number.isFinite(node?.repeat) ? node.repeat : 1;
  const childHasExplicitRepeat = (node?.children || []).some((child) => Number.isFinite(child?.repeat));
  return inheritedMultiplier * (childHasExplicitRepeat ? 1 : repeat);
}

/** 驻留容量用的 repeat：`repeat=0` 仍占显存（原则 §3.8，对标 vLLM named_parameters）。 */
export function residentRepeat(node) {
  const repeat = Number.isFinite(node?.repeat) ? node.repeat : 1;
  if (repeat !== 0) return repeat;
  const children = node?.children || [];
  if (children.some((child) => Number.isFinite(child?.repeat))) return 1;
  const stages = children.filter((child) => /(?:^|\.)\d+$/.test(String(child.id || ""))).length;
  if (stages > 1) return 1;
  const modules = node?.attributes?.modules;
  return Number.isFinite(modules) && modules > 0 ? modules : 1;
}

export function childResidentRepeat(node, inheritedMultiplier = 1, { repeatHandled = false } = {}) {
  if (repeatHandled) return inheritedMultiplier;
  const childHasExplicitRepeat = (node?.children || []).some((child) => Number.isFinite(child?.repeat));
  return inheritedMultiplier * (childHasExplicitRepeat ? 1 : residentRepeat(node));
}

export function graphNodeToNode(graphNode) {
  return {
    id: graphNode.canonical_id || graphNode.module_id || graphNode.id,
    name: graphNode.name || graphNode.module_id || graphNode.id,
    type: graphNode.type || "module",
    repeat: graphNode.repeat ?? undefined,
    attributes: graphNode.attributes || {},
    source_fields: graphNode.source_fields || [],
    confidence: graphNode.confidence || "high",
    children: [],
    params: graphNode.params ?? undefined,
    weight_shapes: graphNode.weight_shapes || undefined,
    dtype: graphNode.dtype || undefined,
    input_shape: graphNode.input_shape || undefined,
    output_shape: graphNode.output_shape || undefined,
    value_source: graphNode.value_source || undefined,
    tensor_names: graphNode.tensor_names || undefined,
  };
}

// WeakMap cache of static pre-order traversal records per graph.nodes array so
// weight ledger, computeNodeCosts, cache accounting, and communication share one
// graph projection pass and release cleanly on GC when switching models.
const traversalPlanByNodes = new WeakMap();

function buildTraversalPlan(graph) {
  const entries = [];
  const nodeById = new Map();
  const childrenById = new Map();
  // Convert each graph node at most once and link shared child references.
  function projectNode(nodeId) {
    let node = nodeById.get(nodeId);
    if (node) return node;
    const graphNode = graphNodeAt(graph, nodeId);
    if (!graphNode) return null;
    node = graphNodeToNode(graphNode);
    nodeById.set(nodeId, node);
    const children = graphChildren(graph, nodeId);
    childrenById.set(nodeId, children);
    if (children.length) {
      node.children = children.map((child) => projectNode(child.id)).filter(Boolean);
    }
    return node;
  }

  function walk(nodeId, multiplier = 1, resident = 1, weightResident = 1, parentIdx = -1, parentDiagnostic = false) {
    const graphNode = graphNodeAt(graph, nodeId);
    if (!graphNode) return;
    const node = projectNode(nodeId);
    const children = childrenById.get(nodeId) || [];
    const ownDiagnostic = parentDiagnostic || isDiagnosticNode(node);
    const ownMultiplier = ownDiagnostic || node.attributes?.compute_multiplier === 0 ? 0 : multiplier;
    const ownResident = ownDiagnostic ? 0 : resident;
    const ownWeightResident = ownDiagnostic || node.attributes?.weight_resident === false ? 0 : weightResident;
    const myIdx = entries.length;
    entries.push({
      node,
      path: graphNode.id,
      parentId: graphNode.parent_id ?? null,
      multiplier: ownMultiplier,
      resident: ownResident,
      weightResident: ownWeightResident,
      diagnostic: ownDiagnostic,
      parentIdx,
    });
    const childHasExplicitRepeat = children.some((child) => Number.isFinite(child.repeat));
    const childMultiplier = ownDiagnostic
      ? 0
      : childRepeatMultiplier(node, ownMultiplier, { repeatHandled: childHasExplicitRepeat });
    const childResident = ownDiagnostic
      ? 0
      : childResidentRepeat(node, ownResident, { repeatHandled: childHasExplicitRepeat });
    const childWeightResident = ownWeightResident === 0
      ? 0
      : childResidentRepeat(node, ownWeightResident, { repeatHandled: childHasExplicitRepeat });
    for (const child of children) {
      walk(child.id, childMultiplier, childResident, childWeightResident, myIdx, ownDiagnostic);
    }
  }
  const rootId = graph.root_id || graph.nodes.find((node) => node.parent_id == null)?.id || "root";
  walk(rootId);
  return { rootId, entries };
}

export function walkStructure(graph, visit) {
  if (!graph?.nodes?.length) return;
  const rootId = graph.root_id || graph.nodes.find((node) => node.parent_id == null)?.id || "root";
  let cached = traversalPlanByNodes.get(graph.nodes);
  if (!cached || cached.rootId !== rootId) {
    cached = buildTraversalPlan(graph);
    traversalPlanByNodes.set(graph.nodes, cached);
  }
  const { entries } = cached;
  const contexts = new Array(entries.length);
  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i];
    contexts[i] = visit({
      node: entry.node,
      path: entry.path,
      parentId: entry.parentId,
      multiplier: entry.multiplier,
      resident: entry.resident,
      weightResident: entry.weightResident,
      diagnostic: entry.diagnostic,
      parentContext: entry.parentIdx >= 0 ? contexts[entry.parentIdx] : undefined,
    });
  }
}
