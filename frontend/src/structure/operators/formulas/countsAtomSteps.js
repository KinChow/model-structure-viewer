// Shared atom-step decompositions for linear & RMSNorm modules.
// Extracted from counts.js to keep formula modules cohesive and readable.

function linearDecompose(p) {
  return [
    { atom: "matmul", args: { batch: 1, m: p.tokens * (p.expertFraction ?? 1), k: p.inDim, n: p.out, bytesPerElement: p.b, weightBytesPerElement: p.weightBytesPerElement, rhs: "weight", outElements: p.tokens * p.out } },
    ...(p.bias ? [{ atom: "add", args: { elements: p.tokens * p.out, bytesPerElement: p.b, weightElements: p.out } }] : []),
  ];
}

function linearResident(p) {
  return p.bias ? [{ name: "GEMM 输出在 epilogue 内加 bias", elements: p.tokens * p.out }] : [];
}

function linearCompulsory(p) {
  return (p.tokens * p.inDim + p.tokens * p.out) * p.b + (p.out * p.inDim + (p.bias ? p.out : 0)) * p.b;
}

function rmsnormDecompose(p) {
  const e = p.tokens * p.hidden;
  return [
    { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    { atom: "reduce_sum", args: { elements: e, groups: p.tokens, bytesPerElement: p.b } },
    { atom: "rsqrt", args: { elements: p.tokens, bytesPerElement: p.b } },
    { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    { atom: "mul", args: { elements: e, bytesPerElement: p.b, weightElements: p.hidden } },
    ...(p.weightOne ? [{ atom: "add", args: { elements: e, bytesPerElement: p.b } }] : []),
    ...(p.gated ? [
      { atom: "sigmoid", args: { elements: e, bytesPerElement: p.b } },
      { atom: "mul", args: { elements: e, bytesPerElement: p.b } },
    ] : []),
  ];
}

function rmsnormResident(p) {
  const e = p.tokens * p.hidden;
  return [
    { name: "x 的平方", elements: e },
    { name: "均方和", elements: p.tokens },
    { name: "rstd", elements: p.tokens },
    { name: "x·rstd", elements: e },
    ...(p.weightOne ? [{ name: "(1+w) 缩放中间态", elements: e }] : []),
    ...(p.gated ? [{ name: "sigmoid(gate)", elements: e }] : []),
  ];
}

function rmsnormCompulsory(p) {
  return (2 * p.tokens * p.hidden + (p.gated ? p.tokens * p.hidden : 0)) * p.b + p.hidden * p.b;
}

/** linear 三件套入口：{ decompose, resident, compulsory }。 */
export function linearAtomSteps(p) {
  return { decompose: linearDecompose(p), resident: linearResident(p), compulsory: linearCompulsory(p) };
}

/** rmsnorm 三件套入口：{ decompose, resident, compulsory }。 */
export function rmsnormAtomSteps(p) {
  return { decompose: rmsnormDecompose(p), resident: rmsnormResident(p), compulsory: rmsnormCompulsory(p) };
}
