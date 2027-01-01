// Backward-compatible re-export; pure implementation lives in shared/checkpointTensors.js
// so structure/ never depends on model/.
export { isTensorKey, mtpTensorCount } from "../shared/checkpointTensors.js";
