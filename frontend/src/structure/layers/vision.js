import { recipeFlag, recipeValue } from "../archs/index.js";
import { nativeVitTowerModule } from "./nativeVit.js";
import { genericVisionTowerModule } from "./vision/genericTower.js";
import { separateQkvVisionTowerModule } from "./vision/separateQkvTower.js";
import { swigluBlocksVisionTowerModule } from "./vision/swigluBlocksTower.js";
import { encoderBlocksVitTowerModule } from "./vision/encoderBlocksTower.js";
import { blocksVisionTowerModule } from "./vision/blocksTower.js";

/** Dispatch to the matching vision tower builder for the normalized model recipe. */
export function visionTowerModule(normalized) {
  if (recipeFlag(normalized, "visionNativeVit")) {
    return nativeVitTowerModule(normalized);
  }
  if (recipeFlag(normalized, "visionNativeMiniMax")) {
    return separateQkvVisionTowerModule(normalized);
  }
  if (recipeFlag(normalized, "visionSpecialized")) {
    return swigluBlocksVisionTowerModule(normalized);
  }
  if (recipeValue(normalized, "visionTowerLayout") === "encoder_blocks_fused") {
    return encoderBlocksVitTowerModule(normalized);
  }
  if (recipeValue(normalized, "visionTowerLayout") === "blocks") {
    return blocksVisionTowerModule(normalized);
  }
  return genericVisionTowerModule(normalized);
}
