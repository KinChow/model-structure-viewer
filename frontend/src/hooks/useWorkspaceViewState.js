import { useCallback, useEffect, useState } from "react";

// 视图预设：仅切换既有面板的折叠/展开与 lens 叠加（展示层），不隐藏、不改任何 cost 计算。
// custom 表示"用户自定义"，不覆盖当前状态。
export const PRESET_VIEWS = {
  structure: { cost: false, lenses: [] },
  planning: { cost: true, lenses: ["vram"] },
  perf: { cost: true, lenses: ["compute", "memory"] },
};

function readSavedViewPreset() {
  try {
    return (typeof localStorage !== "undefined" && localStorage.getItem("msv-view-preset")) || "custom";
  } catch {
    return "custom";
  }
}

function persistViewPreset(name) {
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem("msv-view-preset", name);
  } catch {
    /* ignore */
  }
}

export function useWorkspaceViewState({ structure } = {}) {
  const [auxView, setAuxView] = useState(null);
  const [focusPath, setFocusPath] = useState(null);
  const [costOpen, setCostOpen] = useState(false);
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false);
  const [activeLenses, setActiveLenses] = useState(() => new Set(["vram"]));
  const [showInspector, setShowInspector] = useState(true);
  const [showDiagnostics, setShowDiagnostics] = useState(true);
  const [viewPreset, setViewPreset] = useState(() => readSavedViewPreset());

  useEffect(() => {
    setFocusPath(null);
  }, [structure]);

  const markViewCustom = useCallback(() => {
    setViewPreset("custom");
    persistViewPreset("custom");
  }, []);

  const applyViewPreset = useCallback((name) => {
    setViewPreset(name);
    persistViewPreset(name);
    const preset = PRESET_VIEWS[name];
    if (!preset) return;
    setCostOpen(preset.cost);
    setInspectorCollapsed(false);
    setActiveLenses(new Set(preset.lenses));
    setShowInspector(true);
    setShowDiagnostics(true);
  }, []);

  useEffect(() => {
    const saved = readSavedViewPreset();
    if (saved && saved !== "custom" && PRESET_VIEWS[saved]) {
      setCostOpen(PRESET_VIEWS[saved].cost);
      setInspectorCollapsed(false);
      setActiveLenses(new Set(PRESET_VIEWS[saved].lenses));
      setShowInspector(true);
      setShowDiagnostics(true);
    }
  }, []);

  return {
    auxView,
    setAuxView,
    focusPath,
    setFocusPath,
    costOpen,
    setCostOpen,
    inspectorCollapsed,
    setInspectorCollapsed,
    activeLenses,
    setActiveLenses,
    showInspector,
    setShowInspector,
    showDiagnostics,
    setShowDiagnostics,
    viewPreset,
    applyViewPreset,
    markViewCustom,
  };
}
