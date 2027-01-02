// Pure derived scenario, comparison lens, and SVG export option helpers for ArchitectureTab.
import { COMPARISON_MODE } from "../../diagram/compare.js";
import { buildNodeLens, classifyNodeLensForChip } from "../../diagram/lens.js";
import { buildCompareNodeLensOptions } from "../workspaceViewModel.js";

/** Localized UI labels for ArchitectureTab toolbar and comparison panes. */
export function diagramLabels(language) {
  return language === "en" ? {
    architecture: "Architecture",
    focus: "Focus canvas",
    exitFocus: "Exit focus",
    exportSvg: "SVG",
    exportOk: "SVG exported",
    exportEmpty: "Nothing to export",
    exportFail: "Export failed",
    expandAll: "Expand all",
    collapseAll: "Collapse all",
    openModule: "Open module detail",
    closeModule: "Close module detail",
    base: "Base",
    chipComparison: "Chip comparison",
    planComparison: "Plan comparison",
  } : {
    architecture: "架构",
    focus: "专注画布",
    exitFocus: "退出专注",
    exportSvg: "SVG",
    exportOk: "已导出 SVG",
    exportEmpty: "无可导出内容",
    exportFail: "导出失败",
    expandAll: "展开全部",
    collapseAll: "收起全部",
    openModule: "打开模块详情",
    closeModule: "退出模块详情",
    base: "基准",
    chipComparison: "芯片对比",
    planComparison: "方案对比",
  };
}

/**
 * Compute the comparison pane lens result, reusing primaryPreparedRows on chip
 * comparison so identical model/plan/load projection is never duplicated.
 */
export function computeCompareLensResult({
  structure,
  comparisonMode,
  primaryPreparedRows,
  compareScenario,
  efficiency,
  effectiveBaseLensOptions,
  plan,
  nodeLensResult,
}) {
  if (!compareScenario) return null;
  if (comparisonMode === COMPARISON_MODE.CHIP && primaryPreparedRows?.ok) {
    return classifyNodeLensForChip(primaryPreparedRows, compareScenario.chip, {
      efficiency,
      interNode: effectiveBaseLensOptions.interNode,
      interNodeBandwidth: effectiveBaseLensOptions.interNodeBandwidth,
      commLatencySeconds: effectiveBaseLensOptions.commLatencySeconds,
    });
  }
  return buildNodeLens(
    structure,
    compareScenario.chip,
    buildCompareNodeLensOptions(effectiveBaseLensOptions, compareScenario, {
      basePlan: plan,
      baseLensResult: nodeLensResult,
    }),
  );
}

/** Build pure SVG export options for primary or comparison diagram panes. */
export function buildSvgExportOptions({
  structure,
  label,
  theme = "light",
  language = "zh",
  paneNodeLens,
  activeLenses,
  compareActive = false,
  flipPaths,
  selectedPath,
  matchedPaths,
  searchActive = false,
  filenameSuffix = "",
}) {
  return {
    title: structure?.summary?.model_family || structure?.summary?.model_type || "model",
    scenarioLabel: label,
    theme,
    language,
    nodeLens: paneNodeLens,
    activeLenses,
    comparisonPaths: compareActive ? flipPaths : undefined,
    selectedPath,
    matchedPaths,
    searchActive,
    filenameSuffix,
  };
}
