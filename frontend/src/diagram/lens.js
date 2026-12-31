// Diagram-layer facade for per-node roofline lens; pure cost calculations live in cost/nodeLens.js.
export {
  buildNodeLens,
  classifyNodeLensForChip,
  prepareNodeLensRows,
} from "../cost/nodeLens.js";
