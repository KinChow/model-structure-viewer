import { packElkGeometry } from "./elkGeometry.js";

// The MSV projection uses local edges, fixed-side ports and separate layout
// for each compound. Compare ordered topology after replacing request-local
// IDs with port ordinals and child signatures.
function findRepeatedCompounds(root) {
  const signatures = new Map();
  const groupByNode = new Map();
  let localEdgesOnly = true;

  function index(node) {
    const { id, children = [], ports = [], edges = [], ...shape } = node;
    const childGroups = children.map(index);
    const portOrder = new Map();
    for (const port of ports) portOrder.set(port.id, portOrder.size);
    for (const child of children) {
      for (const port of child.ports || []) portOrder.set(port.id, portOrder.size);
    }
    let closed = true;
    function ordinal(endpoint) {
      const position = portOrder.get(endpoint);
      if (position === undefined) localEdgesOnly = false;
      if (position < ports.length) closed = false;
      return position;
    }
    const topology = edges.map(({ id, sources, targets, ...style }) => [
      id.startsWith("__elk_order__"), sources.map(ordinal), targets.map(ordinal), style,
    ]);
    const key = JSON.stringify([
      shape,
      ports.map(({ id, ...port }) => port),
      childGroups.map((group) => group.index),
      topology,
    ]);
    let group = signatures.get(key);
    if (!group) {
      group = { index: signatures.size, reusable: children.length > 0 && closed, count: 0 };
      signatures.set(key, group);
    }
    group.count += 1;
    if (group.reusable) groupByNode.set(node, group);
    return group;
  }

  index(root);
  const occurrences = new Map();
  function select(node) {
    const group = groupByNode.get(node);
    if (group?.count > 1) {
      if (!occurrences.has(group)) occurrences.set(group, []);
      occurrences.get(group).push(node);
      return;
    }
    node.children?.forEach(select);
  }
  if (localEdgesOnly) root.children?.forEach(select);
  return [...occurrences.values()].filter((nodes) => nodes.length > 1);
}

export async function layoutWithSubgraphReuse(graph, solve) {
  const repeated = findRepeatedCompounds(graph);
  if (!repeated.length) return packElkGeometry(await solve(graph));

  const layouts = new Map();
  function collapse(node) {
    const reused = layouts.get(node.id);
    if (reused) {
      const { children, edges, ...shell } = node;
      const { width, height } = reused.template;
      return { ...shell, width, height };
    }
    return node.children ? { ...node, children: node.children.map(collapse) } : node;
  }

  try {
    for (const instances of repeated) {
      // Keep the original input for ID lookup and for retrying a full solve.
      const template = await solve(structuredClone(instances[0]));
      for (const source of instances) layouts.set(source.id, { source, template });
    }

    // ELK still places each shell and routes its outer edges using its own
    // ports. Copy only the reduced graph before handing it to the solver.
    const result = await solve(structuredClone(collapse(graph)));
    return packElkGeometry(result, layouts);
  } catch {
    return packElkGeometry(await solve(graph));
  }
}
