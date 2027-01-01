// Pure nullable arithmetic and action-vector helpers shared across cost accounting and UI.

/** Add two numeric quantities; unknown (null/undefined) propagates as null. */
export function addNullable(left, right) {
  if (left == null || right == null) return null;
  return left + right;
}

/** Divide numerator by a positive finite denominator; unknown inputs yield null. */
export function divNullable(numerator, denominator) {
  if (typeof numerator !== "number" || !Number.isFinite(numerator)) return null;
  if (typeof denominator !== "number" || !Number.isFinite(denominator) || denominator <= 0) return null;
  return numerator / denominator;
}

/** Explicit unknown action vector for an unbilled/unsupported compute leaf. */
export function unknownActions() {
  return {
    matrix: null,
    vector: null,
    sfu: null,
    computeDtypes: {},
    bytes: {
      weights: null,
      actIn: null,
      actOut: null,
      kvRead: null,
      indexRead: null,
    },
  };
}

/** Extract per-dtype matrix buckets from an action vector (supporting both computeDtypes and legacy computeDtype). */
export function extractComputeDtypes(actions) {
  if (!actions) return {};
  if (actions.computeDtypes && typeof actions.computeDtypes === "object") {
    const out = {};
    for (const [dtype, value] of Object.entries(actions.computeDtypes)) {
      if (value !== undefined) out[dtype] = value;
    }
    if (Object.keys(out).length > 0) return out;
  }
  if (actions.computeDtype) {
    return { [actions.computeDtype]: actions.matrix ?? null };
  }
  return {};
}

/** Merge two computeDtype bucket maps, propagating null within any bucket that contains null. */
export function mergeComputeDtypes(left, right) {
  const merged = {};
  const keys = new Set([
    ...Object.keys(left || {}),
    ...Object.keys(right || {}),
  ]);
  for (const key of keys) {
    const hasLeft = Object.hasOwn(left || {}, key);
    const hasRight = Object.hasOwn(right || {}, key);
    if (hasLeft && hasRight) {
      merged[key] = addNullable(left[key], right[key]);
    } else if (hasLeft) {
      merged[key] = left[key];
    } else {
      merged[key] = right[key];
    }
  }
  return merged;
}

/** Scale all numeric buckets of a computeDtypes map by a divisor. */
export function divideComputeDtypes(computeDtypes, divisor) {
  if (!computeDtypes || typeof computeDtypes !== "object") return undefined;
  const out = {};
  for (const [dtype, value] of Object.entries(computeDtypes)) {
    out[dtype] = value == null ? null : value / divisor;
  }
  return out;
}

function optionalByteField(bytes, key) {
  if (!bytes || typeof bytes !== "object") return null;
  return Object.hasOwn(bytes, key) ? bytes[key] : 0;
}

/** Sum two action vectors while propagating unknown (null) fields and merging computeDtypes. */
export function addActions(left, right) {
  if (left == null) return right;
  if (right == null) return left;
  const computeDtypes = mergeComputeDtypes(
    extractComputeDtypes(left),
    extractComputeDtypes(right),
  );
  return {
    matrix: addNullable(left.matrix, right.matrix),
    vector: addNullable(left.vector, right.vector),
    sfu: addNullable(left.sfu, right.sfu),
    computeDtypes,
    bytes: {
      weights: addNullable(left.bytes?.weights, right.bytes?.weights),
      actIn: addNullable(left.bytes?.actIn, right.bytes?.actIn),
      actOut: addNullable(left.bytes?.actOut, right.bytes?.actOut),
      kvRead: addNullable(optionalByteField(left.bytes, "kvRead"), optionalByteField(right.bytes, "kvRead")),
      indexRead: addNullable(optionalByteField(left.bytes, "indexRead"), optionalByteField(right.bytes, "indexRead")),
    },
  };
}
