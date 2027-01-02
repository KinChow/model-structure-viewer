// Stable barrel for node -> counts ctx extractors, organized by operator domain
// under ./extractors/{helpers,attention,linearAndMoe}.js.
import { ATTENTION_FROM_NODE } from "./extractors/attention.js";
import { LINEAR_AND_MOE_FROM_NODE } from "./extractors/linearAndMoe.js";
export {
  LAYER_INDEX_RE,
  ROUTED_EXPERT_RE,
  VISION_PATH_RE,
  expertFractionFor,
  isVisionPath,
  layerIndexOf,
  staticWidth,
  tokensFor,
} from "./extractors/helpers.js";

export const FROM_NODE = {
  ...ATTENTION_FROM_NODE,
  ...LINEAR_AND_MOE_FROM_NODE,
};
