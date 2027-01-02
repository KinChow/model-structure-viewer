// Public parallel projection & deployment-fit facade.
// Focused implementations live in stagePlacement.js, capacityFit.js,
// planProjection.js, and deploymentFit.js (strictly acyclic DAG).
export {
  layerSpanForNode,
  stageFractionForScope,
  stageIndexForNonLayerPath,
  stageLayerBounds,
} from "./stagePlacement.js";
export {
  combineThreeValuedFit,
  maxContextForStages,
  peakCardVramForStages,
  planFitsCard,
  ranksAvailable,
  stagePeakVramBytes,
  validatePdPlan,
} from "./capacityFit.js";
export {
  expertWeightRange,
  kvBytesPerCard,
  nodeCostPerCard,
  projectNodePlan,
  projectPdFit,
  projectPlan,
  stateBytesPerCard,
  validatePlan,
  weightBytesPerCard,
} from "./planProjection.js";
export { evaluateDeploymentFit } from "./deploymentFit.js";
