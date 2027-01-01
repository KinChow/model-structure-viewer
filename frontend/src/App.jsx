import { lazy, Suspense, useEffect, useMemo, useCallback, useRef, useState } from "react";
import Drawer from "./components/Drawer";
import ModelEntry from "./components/ModelEntry";
import { useBuiltinModels } from "./hooks/useBuiltinModels";
import { useHfSearch } from "./hooks/useHfSearch";
import { useStructure } from "./hooks/useStructure";
import { FRAMEWORK_PROFILES } from "./structure/buildStructure.js";
import { useExport } from "./hooks/useExport";
import { computeMatches } from "./diagram/match";
import { PUBLIC_CHIPS } from "./cost/chips/public.js";
import { loadLocalChipOverrides, mergeChipCatalog } from "./cost/chips/loadLocal.js";
import { graphCollapsiblePaths, graphNodeAt } from "./structure/graph/selectors.js";
import { formatSourceLabel } from './formatters.js';
import { formatIssue } from "./i18n/format.js";

const DetailWorkspace = lazy(() => import("./components/DetailWorkspace"));

function DetailWorkspaceFallback({ theme, language }) {
  return <div className={`detail-page theme-${theme}`}><div className="detail-loading-overlay" role="status" aria-live="polite"><span className="detail-loading-dot" aria-hidden="true" /><span>{language === "en" ? "Preparing model view" : "正在准备模型视图"}<i aria-hidden="true">...</i></span></div></div>;
}

function ancestorCollapsiblePaths(graph, path) {
  const paths = [];
  let current = graphNodeAt(graph, path);
  while (current?.parent_id != null) {
    current = graphNodeAt(graph, current.parent_id);
    if (current) paths.push(current.id);
  }
  return paths;
}

function App() {
  const { models: builtinModels, refresh: refreshBuiltinModels, loading: catalogPending, error: catalogError } = useBuiltinModels();
  const hf = useHfSearch();
  const { structure, frameworkProfile: builtProfile, build, clear, loading, loadingPhase, error: structureError } = useStructure();
  const exporter = useExport();

  const [modelId, setModelId] = useState("deepseek-ai/DeepSeek-V3.1");
  const [revision, setRevision] = useState(() => new URLSearchParams(window.location.search).get("revision") || "main");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [fitNonce, setFitNonce] = useState(0);
  const [parseError, setParseError] = useState("");
  const [selectedNodePath, setSelectedNodePath] = useState(null);
  const [layersExpandedPaths, setLayersExpandedPaths] = useState(() => new Set(["root"]));
  const [searchTerm, setSearchTerm] = useState("");
  const [chips, setChips] = useState(PUBLIC_CHIPS);
  const [chipError, setChipError] = useState("");
  const [language, setLanguage] = useState(() => localStorage.getItem("msv-language") || (navigator.language?.toLowerCase().startsWith("zh") ? "zh" : "en"));
  const [theme, setTheme] = useState(() => localStorage.getItem("msv-theme") || "dark");
  // 框架预设：切换 vLLM≠SGLang 的建模分叉（当前作用于线性 ssm state dtype）。默认 neutral=现状。
  const [frameworkProfile, setFrameworkProfile] = useState(() => {
    const fw = new URLSearchParams(window.location.search).get("fw");
    return FRAMEWORK_PROFILES.includes(fw) ? fw : "neutral";
  });
  const pendingModel = useRef(null);
  const openedModel = useRef(null);
  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("source") === "local") {
      setParseError({ code: "model.localDirectoryRequired" });
    }
  }, []);
  function handleAddChip(chip) {
    setChips((current) => [...current.filter((entry) => entry.id !== chip.id), chip]);
  }

  useEffect(() => {
    let active = true;
    loadLocalChipOverrides()
      .then((localChips) => {
        if (active && localChips.length > 0) setChips(mergeChipCatalog(PUBLIC_CHIPS, localChips));
      })
      .catch((err) => {
        if (active) setChipError(err.issues || err.issue || { code: "chip.loadFailed" });
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const model = params.get("model");
    if (!model) return;
    void handleGenerate({ source: params.get("source") || "hf", modelId: model, endpoint: params.get("endpoint") || "huggingface" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const searchError = drawerOpen ? hf.error : null;
  const error = formatIssue(language, parseError || searchError || structureError || exporter.error || chipError || catalogError);
  const sourceLabel = formatSourceLabel(structure?.source, language);
  const matchedPaths = useMemo(
    () => computeMatches(structure?.graph, searchTerm),
    [structure, searchTerm]
  );
  const matchResults = useMemo(
    () => [...matchedPaths].map((path) => {
      const node = graphNodeAt(structure?.graph, path);
      return { path, name: node?.name || path, type: node?.type || "node" };
    }),
    [matchedPaths, structure]
  );

  const handleSelectNode = useCallback((path) => {
    setSelectedNodePath(path);
    setDrawerOpen(false);
    if (!path || !structure) return;
    const ancestors = ancestorCollapsiblePaths(structure.graph, path);
    if (ancestors.length > 0) {
      setLayersExpandedPaths((previous) => {
        if (ancestors.every((ancestor) => previous.has(ancestor))) return previous;
        const next = new Set(previous);
        ancestors.forEach((ancestor) => next.add(ancestor));
        return next;
      });
    }
  }, [structure]);

  const handleToggleLayerPath = useCallback((path) => {
    setSelectedNodePath(path);
    setLayersExpandedPaths((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  }, []);

  function handleExpandAllLayers() {
    setLayersExpandedPaths(graphCollapsiblePaths(structure?.graph));
  }

  function handleCollapseAllLayers() {
    setSelectedNodePath(null);
    setLayersExpandedPaths(new Set(["root"]));
  }

  const handleCloseDrawer = useCallback(() => setDrawerOpen(false), []);

  function handleOpenDrawer() {
    setDrawerOpen((prev) => {
      const opening = !prev;
      if (opening) setSelectedNodePath(null);
      return opening;
    });
  }

  function handleGenerate(overrides = {}) {
    const source = overrides.source ?? "hf";
    return openModel({
      source,
      endpoint: overrides.endpoint ?? "huggingface",
      model_id: source === "config" ? null : (overrides.modelId ?? modelId).trim(),
      files: overrides.files,
      builtin_entry: overrides.builtinEntry,
      revision,
      detail_level: "compressed",
    }, frameworkProfile);
  }

  async function openModel(payload, profile) {
    setParseError("");
    const request = { payload };
    pendingModel.current = request;
    const data = await build(payload, { frameworkProfile: profile });
    if (pendingModel.current !== request) return;
    pendingModel.current = null;
    if (!data) return;

    const modelChanged = openedModel.current !== payload;
    openedModel.current = payload;
    if (modelChanged) {
      exporter.reset();
      setZoom(1);
      setFitNonce((value) => value + 1);
      setSelectedNodePath(null);
      setLayersExpandedPaths(new Set(["root"]));
      setSearchTerm("");
    }
    const params = new URLSearchParams();
    if (payload.model_id) {
      params.set("model", payload.model_id);
      params.set("source", payload.source);
      if (payload.source === "hf") {
        params.set("endpoint", payload.endpoint);
        if (payload.revision !== "main") params.set("revision", payload.revision);
      }
    }
    if (profile !== "neutral") params.set("fw", profile);
    const query = params.toString();
    window.history.replaceState(null, "", query ? `?${query}` : window.location.pathname);
  }

  function handleFrameworkProfileChange(next) {
    if (!FRAMEWORK_PROFILES.includes(next)) return;
    setFrameworkProfile(next);
    const payload = pendingModel.current?.payload || openedModel.current;
    if (payload) void openModel(payload, next);
  }

  function handleOpenLocalFiles(files) {
    if (files.length) void handleGenerate({ source: "config", files: [...files] });
  }

  function handleLanguageChange(next) {
    setLanguage(next);
    localStorage.setItem("msv-language", next);
  }

  function handleThemeChange() {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    localStorage.setItem("msv-theme", next);
  }

  if (!structure) {
    return (
      <main className="app-shell">
        <ModelEntry
          catalogPending={catalogPending}
          builtinModels={builtinModels}
          modelId={modelId}
          onModelIdChange={setModelId}
          onOpenModel={(id, selectedSource = "hf", selectedEndpoint = "huggingface") => {
            void handleGenerate({ source: selectedSource, modelId: id, endpoint: selectedEndpoint });
          }}
          onOpenLocalFiles={handleOpenLocalFiles}
          language={language}
          onLanguageChange={handleLanguageChange}
          theme={theme}
          onThemeChange={handleThemeChange}
          loading={loading}
          loadingPhase={loadingPhase}
        />
        {error && <div className="error entry-error" role="alert">{error}</div>}
      </main>
    );
  }

  if (structure) {
    return (
      <>
        <Suspense fallback={<DetailWorkspaceFallback theme={theme} language={language} />}>
          <DetailWorkspace
            structure={structure}
            frameworkProfile={builtProfile}
            sourceLabel={sourceLabel}
            language={language}
            theme={theme}
            onLanguageChange={handleLanguageChange}
            onThemeChange={handleThemeChange}
            onBack={() => {
              window.history.replaceState(null, "", window.location.pathname);
              pendingModel.current = null;
              openedModel.current = null;
              clear();
              exporter.reset();
              setRevision("main");
              setDrawerOpen(false);
              setParseError("");
              setSelectedNodePath(null);
              setSearchTerm("");
              setLayersExpandedPaths(new Set(["root"]));
            }}
            onSettings={handleOpenDrawer}
            selectedNodePath={selectedNodePath}
            onSelectNode={handleSelectNode}
            onCloseNode={() => setSelectedNodePath(null)}
            searchTerm={searchTerm}
            onSearchChange={setSearchTerm}
            matchResults={matchResults}
            matchedPaths={matchedPaths}
            expandedGroups={layersExpandedPaths}
            zoom={zoom}
            fitNonce={fitNonce}
            onFit={() => { setZoom(1); setFitNonce((value) => value + 1); }}
            chips={chips}
            onAddChip={handleAddChip}
            onToggleLayerPath={handleToggleLayerPath}
            onExpandAllLayers={handleExpandAllLayers}
            onCollapseAllLayers={handleCollapseAllLayers}
            exporter={exporter}
            loading={loading}
            loadingPhase={loadingPhase}
          />
        </Suspense>
        {error && <div className="error detail-error" role="alert">{error}</div>}
        <Drawer
          open={drawerOpen}
          onClose={handleCloseDrawer}
          theme={theme}
          revision={revision}
          onRevisionChange={setRevision}
          language={language}
          frameworkProfile={frameworkProfile}
          onFrameworkProfileChange={handleFrameworkProfileChange}
          builtinModels={builtinModels}
          onRefreshBuiltinModels={refreshBuiltinModels}
          onPickBuiltinModel={(entry) => { void handleGenerate({ source: "builtin", modelId: entry.modelId, builtinEntry: entry }); setDrawerOpen(false); }}
          searchQuery={hf.query}
          onSearchQueryChange={hf.setQuery}
          searchResults={hf.results}
          onSearch={hf.search}
          searchDisabled={hf.loading}
          onPickHfModel={(id) => { void handleGenerate({ source: "hf", modelId: id }); setDrawerOpen(false); }}
        />
      </>
    );
  }

}

export default App;
