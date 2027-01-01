// Core IR module specification builders shared by layers and operators without reverse deps.

export function moduleSpec(id, name, type, attributes = {}, children = [], repeat = undefined) {
  return {
    kind: "module",
    id,
    name,
    type,
    repeat,
    attributes: Object.fromEntries(
      Object.entries(attributes).filter(([, value]) => value !== undefined && value !== null),
    ),
    children,
  };
}

function assertValidShapeDims(shape, fieldName, specId) {
  if (shape == null) return shape ?? null;
  if (!Array.isArray(shape) || !shape.every((dim) => dim == null || Number.isNaN(dim) || Number.isInteger(dim))) {
    throw new TypeError(
      `Invalid ${fieldName} for "${specId ?? "node"}": expected integer dimension array or null, got ${JSON.stringify(shape)}`,
    );
  }
  return shape;
}

export function withShapeDims(spec, inputShape, outputShape) {
  return {
    ...spec,
    input_shape: assertValidShapeDims(inputShape, "input_shape", spec?.id),
    output_shape: assertValidShapeDims(outputShape, "output_shape", spec?.id),
  };
}
