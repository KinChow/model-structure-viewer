import { buildElkHierarchyEdges } from "./elkHierarchyEdges.js";
import { buildLayoutProjection } from "./layoutProjection.js";
import { layoutWithSubgraphReuse } from "./elkSubgraphReuse.js";
import { createRetryableLoader } from "../shared/retryableLoader.js";

const getElk = createRetryableLoader(() => {
  // In browser production bundles (__MSV_BROWSER_BUILD__ === true), Vite tree-shakes
  // the Node-only elk.bundled.js fallback so dist ships a single ELK worker copy.
  const useBundledNodeElk = !(typeof __MSV_BROWSER_BUILD__ !== "undefined" && __MSV_BROWSER_BUILD__)
    && typeof Worker === "undefined";
  return (useBundledNodeElk
    ? import("elkjs/lib/elk.bundled.js")
    : import("elkjs/lib/elk-api.js")).then(({ default: Elk }) => {
    if (useBundledNodeElk) return new Elk({ algorithms: ["layered"] });
    return new Elk({
      algorithms: ["layered"],
      workerFactory: () => new Worker(new URL("./elkLayoutWorker.js", import.meta.url), { type: "module" }),
    });
  });
});

const PORT_LAYOUT = {
  "elk.portConstraints": "FIXED_SIDE",
  "elk.portAlignment.default": "CENTER",
};

const BASE = {
  "elk.algorithm": "layered",
  "elk.edgeRouting": "ORTHOGONAL",
  "elk.spacing.nodeNode": "28",
  "elk.spacing.edgeNode": "18",
  "elk.spacing.edgeEdge": "10",
  "elk.layered.spacing.nodeNodeBetweenLayers": "44",
  "elk.layered.spacing.edgeNodeBetweenLayers": "18",
  "elk.layered.spacing.edgeEdgeBetweenLayers": "10",
  "elk.layered.layering.strategy": "LONGEST_PATH",
};

function nodeType(node) {
  return String(node?.node?.type || node?.typeClass || "").toLowerCase();
}

function parentPath(path) {
  const index = path.lastIndexOf(".");
  return index < 0 ? null : path.slice(0, index);
}

function nodeHeight(node) {
  return node.isCollapsible && node.isExpanded ? 28 : node.height;
}

function isAuxiliaryNode(node) {
  const type = nodeType(node);
  return type.includes("mtp") || type.includes("dspark") || type.includes("draft");
}

/**
 * Production all-ELK layout.
 *
 * Project the visible Graph IR and layout-only lanes into an ELK compound
 * graph. ELK supplies both local geometry and the routes between compounds.
 */
export async function layoutGraphWithElkOnly(graph) {
  const elk = await getElk();
  const projection = buildLayoutProjection(graph, { topLevelFlow: "linear" });
  const graphRootId = projection.graphRootId || graph.rootId || graph.root_id || "root";
  const nodeByPath = projection.nodeByPath;
  const virtualById = new Map(projection.virtualNodes.map((node) => [node.id, node]));
  const parentByPath = projection.layoutParentByPath;
  const childrenByParent = projection.layoutChildrenByParent;
  const hierarchy = buildElkHierarchyEdges(graph, {
    layoutParentByPath: parentByPath,
    virtualNodeIds: projection.virtualNodes.map((node) => node.id),
  });

  const rawParent = (path) => (parentByPath.has(path) ? parentByPath.get(path) : parentPath(path));
  const childrenOf = (owner) => childrenByParent.get(owner) || [];
  const isVirtual = (id) => virtualById.has(id);
  const directionOf = (id) => {
    if (id === graphRootId) return "RIGHT";
    if (isVirtual(id)) return "RIGHT";
    return "DOWN";
  };
  const sidesOf = (direction) => direction === "RIGHT"
    ? { in: "WEST", out: "EAST" }
    : { in: "NORTH", out: "SOUTH" };
  const portId = (path, direction) => `${path}::${direction}`;

  const directEdgesByOwner = new Map();
  const addDirect = (owner, edge) => {
    const list = directEdgesByOwner.get(owner) || [];
    list.push(edge);
    directEdgesByOwner.set(owner, list);
  };
  for (const edge of graph.edges || []) {
    if (edge.kind !== "dataflow" && edge.kind !== "module-order") continue;
    const sourceOwner = rawParent(edge.source);
    const targetOwner = rawParent(edge.target);
    if (sourceOwner && sourceOwner === targetOwner) addDirect(sourceOwner, edge);
  }
  for (const [owner, parts] of hierarchy.partsByOwner) {
    for (const part of parts) addDirect(owner, part);
  }

  // ELK only uses identifiers to relate layout elements. Keep Graph IR paths
  // on the main thread, where they also identify canvas and inspector nodes.
  const pathByElkId = [];
  const elkIdByPath = new Map();
  function elkId(path) {
    let id = elkIdByPath.get(path);
    if (id === undefined) {
      id = String(pathByElkId.length);
      pathByElkId.push(path);
      elkIdByPath.set(path, id);
    }
    return id;
  }
  function makeEdge(edge, orderId) {
    const source = edge.source.includes("::") ? edge.source : portId(edge.source, "out");
    const target = edge.target.includes("::") ? edge.target : portId(edge.target, "in");
    return { id: orderId ?? elkId(edge.id), sources: [elkId(source)], targets: [elkId(target)] };
  }

  let orderEdgeCount = 0;
  function edgesFor(owner, children) {
    const projected = directEdgesByOwner.get(owner) || [];
    const edges = projected.map((edge) => makeEdge(edge));
    if (children.length > 1 && !projected.some((edge) => edge.evidence === "declared")) {
      const pairs = new Set(projected.map((edge) => `${edge.source}=>${edge.target}`));
      for (let index = 1; index < children.length; index += 1) {
        const source = children[index - 1];
        const target = children[index];
        if (!pairs.has(`${source}=>${target}`)) {
          edges.push(makeEdge({ source, target }, `__elk_order__${orderEdgeCount++}`));
        }
      }
    }
    return edges;
  }

  const portOptions = Object.fromEntries(["NORTH", "SOUTH", "EAST", "WEST"]
    .map((side) => [side, { "elk.port.side": side }]));
  function portsFor(id) {
    const sides = sidesOf(directionOf(rawParent(id)));
    const ports = [];
    for (const direction of ["in", "out"]) {
      const port = elkId(portId(id, direction));
      ports.push({ id: port, layoutOptions: portOptions[sides[direction]] });
    }
    for (const bridge of hierarchy.portsByNode.get(id) || []) {
      ports.push({ id: elkId(bridge.id), layoutOptions: portOptions[bridge.side || sides[bridge.direction]] });
    }
    return ports;
  }

  function shapeFor(id) {
    const virtual = isVirtual(id);
    const node = nodeByPath.get(id);
    const children = childrenOf(id);
    const shape = { id: elkId(id), ports: portsFor(id) };
    const edges = edgesFor(id, children);
    if (children.length) shape.children = children.map(shapeFor);
    else if (node) {
      shape.width = node.width;
      shape.height = nodeHeight(node);
    }
    if (edges.length) shape.edges = edges;
    // A leaf contributes fixed dimensions and ports to its owner's solver.
    // Layering and spacing settings belong on the compound being laid out.
    let options = children.length ? {
      ...PORT_LAYOUT,
      ...BASE,
      "elk.direction": directionOf(id),
      "elk.padding": virtual ? "[top=28,left=28,bottom=28,right=28]" : "[top=54,left=40,bottom=40,right=40]",
    } : PORT_LAYOUT;
    if (id !== graphRootId && !virtual && rawParent(id) === graphRootId) {
      options = { ...options, "elk.partitioning.partition": isAuxiliaryNode(node) ? "1" : "0" };
    }
    shape.layoutOptions = options;
    return shape;
  }

  const model = shapeFor(graphRootId);
  const input = {
    id: "__elk_only_root__",
    layoutOptions: {
      ...BASE,
      "elk.direction": "RIGHT",
      "elk.partitioning.activate": "true",
      "elk.layered.considerModelOrder.strategy": "NODES_AND_EDGES",
      "elk.padding": "24",
    },
    children: [model],
  };
  const geometry = typeof Worker === "undefined"
    ? await layoutWithSubgraphReuse(input, (subgraph) => elk.layout(subgraph))
    : await elk.layout(input);
  const { nodeIds, boxes, edgeIds, routeOffsets, coordinates } = geometry;
  const positions = new Map();
  const frames = [];
  nodeIds.forEach((elkNodeId, index) => {
    const id = pathByElkId[elkNodeId];
    const offset = index * 4;
    const x = boxes[offset];
    const y = boxes[offset + 1];
    positions.set(id, { x, y });
    if (isVirtual(id) || childrenOf(id).length === 0) return;
    const node = nodeByPath.get(id);
    frames.push({
      id, x, y, width: boxes[offset + 2], height: boxes[offset + 3],
      label: id === graphRootId
        ? "model"
        : `${node.displayName} · ${node.node?.type || "module"}${node.repeat > 1 ? ` · ×${node.repeat}` : ""}`,
      classLabel: id === graphRootId ? (node.node?.attributes?.class || node.node?.name || null) : null,
      depth: node.depth,
      edgeAnchorOffset: node.depth === 1 ? 70 : null,
      kind: "graph-group",
    });
  });

  const routes = new Map();
  edgeIds.forEach((elkEdgeId, index) => {
    const points = [];
    for (let offset = routeOffsets[index]; offset < routeOffsets[index + 1]; offset += 2) {
      points.push({ x: coordinates[offset], y: coordinates[offset + 1] });
    }
    routes.set(pathByElkId[elkEdgeId], points);
  });

  const compoundRoutes = new Map();
  for (const [edgeId, segments] of hierarchy.segmentsByEdge) {
    const parts = segments.map((segment) => routes.get(segment));
    if (parts.some((part) => !part)) continue;
    compoundRoutes.set(edgeId, parts.flatMap((part, index) => index ? part.slice(1) : part));
  }

  return {
    ...graph,
    rootId: graphRootId,
    layoutReady: true,
    nodes: graph.nodes.map((node) => ({ ...node, ...(positions.get(node.path) || {}) })),
    edges: graph.edges.map((edge) => {
      const points = compoundRoutes.get(edge.id) || routes.get(edge.id);
      return points ? { ...edge, bendPoints: points.slice(1, -1), routePoints: points } : { ...edge };
    }),
    containerFrames: frames,
    layoutEngine: "elk-only",
  };
}
