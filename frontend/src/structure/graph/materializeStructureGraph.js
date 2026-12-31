import { materializeDeclaredEdges } from "./declaredEdges.js";

function isOutputNode(item) {
  const type = String(item?.node?.type || "").toLowerCase();
  return type === "output" || type === "head";
}

function flattenTree(root) {
  const items = [];
  function visit(node, path, parentId = null) {
    const item = { node, path, parentId, childItems: [] };
    items.push(item);
    item.childItems = (node?.children || []).map((child, index) =>
      visit(child, `${path}.${index}`, path));
    return item;
  }
  if (root) visit(root, "root");
  return items;
}

export function materializeStructureGraph(root, { modelId = root?.id || root?.name } = {}) {
  const items = flattenTree(root);
  const canonicalItems = new Map();
  const nodesByPath = new Map();
  for (const item of items) {
    const key = item.node?.id;
    const matches = canonicalItems.get(key);
    if (matches) matches.push(item);
    else canonicalItems.set(key, [item]);
    nodesByPath.set(item.path, item.node);
  }
  const declared = new Map(items.map(item => [item.path, materializeDeclaredEdges(item, canonicalItems, modelId)]));
  const semanticParents = new Set(items.filter(item => declared.get(item.path) !== null).map(item => item.path));
  const orderedPairs = new Set(items.flatMap((item) =>
    item.childItems.slice(0, -1).map((source, index) =>
      `${source.path}=>${item.childItems[index + 1].path}`)));

  const moduleOrderEdges = items.flatMap((item) => {
    if (semanticParents.has(item.path)) return [];
    return item.childItems.slice(0, -1).map((source, index) => {
      const target = item.childItems[index + 1];
      const edgeSource = isOutputNode(target) ? item.path : source.path;
      return {
        id: `${edgeSource}~${target.path}`,
        source: edgeSource,
        target: target.path,
        kind: "dataflow",
        evidence: "module-order",
      };
    });
  });

  const dataflowEdges = items.flatMap((item) => {
    const semantic = declared.get(item.path);
    if (semantic) return semantic;
    const operators = item.childItems.filter((child) => child.node?.type === "operator");
    const nearestTargetByInputShape = new Map();
    const edges = [];
    // Scan in reverse sibling index order so the map only contains strictly
    // later siblings (j > i) and overwriting yields the nearest forward match.
    for (let i = operators.length - 1; i >= 0; i -= 1) {
      const source = operators[i];
      if (source.node?.output_shape) {
        const serializedOutput = JSON.stringify(source.node.output_shape);
        const target = nearestTargetByInputShape.get(serializedOutput);
        if (target) {
          edges.push({
            id: `${source.path}=>${target.path}`,
            source: source.path,
            target: target.path,
            kind: "dataflow",
            evidence: orderedPairs.has(`${source.path}=>${target.path}`) ? "module-order" : "shape-match",
          });
        }
      }
      if (source.node?.input_shape) {
        nearestTargetByInputShape.set(JSON.stringify(source.node.input_shape), source);
      }
    }
    edges.reverse();
    return edges;
  });

  const dataflowPairs = new Set(dataflowEdges.map((edge) => `${edge.source}=>${edge.target}`));
  return {
    version: 2,
    schema_version: 2,
    root_id: "root",
    nodes: items.map((item) => ({
      id: item.path,
      canonical_id: item.node?.id || item.path,
      module_id: item.node?.id || null,
      parent_id: item.parentId,
      order: item.parentId == null ? 0 : Number(item.path.split(".").at(-1)),
      name: item.node?.name || "",
      type: item.node?.type || "module",
      repeat: item.node?.repeat ?? null,
      attributes: item.node?.attributes || {},
      source_fields: item.node?.source_fields || [],
      confidence: item.node?.confidence || "high",
      params: item.node?.params ?? null,
      weight_shapes: item.node?.weight_shapes || null,
      dtype: item.node?.dtype || null,
      input_shape: item.node?.input_shape || null,
      output_shape: item.node?.output_shape || null,
      value_source: item.node?.value_source || null,
      tensor_names: item.node?.tensor_names || null,
      source_ref: item.node?.source_ref ?? null,
    })),
    edges: [
      ...dataflowEdges,
      ...moduleOrderEdges.filter((edge) => !dataflowPairs.has(`${edge.source}=>${edge.target}`)),
    ].map((edge) => {
      const sourceNode = nodesByPath.get(edge.source);
      const targetNode = nodesByPath.get(edge.target);
      return {
        ...edge,
        // Graph Protocol v2 keeps optional relation metadata explicit so the
        // frontend and Pydantic serializers expose the same edge shape.
        relation: edge.relation ?? null,
        label: edge.label ?? null,
        source_canonical_id: sourceNode?.id || edge.source,
        target_canonical_id: targetNode?.id || edge.target,
      };
    }),
  };
}
