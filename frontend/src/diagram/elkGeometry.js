// Transfer only the part of the ELK result consumed by the canvas. Float64
// preserves ELK coordinates, including fractional positions at compound ports.
export function packElkGeometry(result, reusedLayouts) {
  const nodeIds = [];
  const boxes = [];
  const edgeIds = [];
  const routeOffsets = [0];
  const coordinates = [];

  function visit(node, originX = 0, originY = 0, source = node) {
    const x = originX + (node.x || 0);
    const y = originY + (node.y || 0);
    if (node !== result) {
      nodeIds.push(source.id);
      boxes.push(x, y, node.width, node.height);
    }
    const reused = reusedLayouts?.get(source.id);
    const local = reused?.template ?? node;
    const ids = reused?.source ?? source;
    const edges = local.edges || [];
    for (let index = 0; index < edges.length; index += 1) {
      const edge = edges[index];
      const id = ids.edges[index].id;
      if (id.startsWith("__elk_order__")) continue;
      const start = coordinates.length;
      const append = (point) => {
        if (point) coordinates.push(x + point.x, y + point.y);
      };
      for (const section of edge.sections || []) {
        append(section.startPoint);
        for (const point of section.bendPoints || []) append(point);
        append(section.endPoint);
      }
      if (coordinates.length - start < 4) {
        coordinates.length = start;
        continue;
      }
      edgeIds.push(id);
      routeOffsets.push(coordinates.length);
    }
    const children = local.children || [];
    for (let index = 0; index < children.length; index += 1) {
      visit(children[index], x, y, ids.children[index]);
    }
  }
  visit(result);

  return {
    nodeIds: Uint32Array.from(nodeIds),
    boxes: Float64Array.from(boxes),
    edgeIds: Uint32Array.from(edgeIds),
    routeOffsets: Uint32Array.from(routeOffsets),
    coordinates: Float64Array.from(coordinates),
  };
}
