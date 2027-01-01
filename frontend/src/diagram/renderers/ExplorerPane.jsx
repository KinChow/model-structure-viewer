import { useEffect, useMemo, useRef, useState } from "react";
import { graphNodeAt } from "../../structure/graph/selectors.js";
import { edgeEvidenceSummary, explorerCollections, explorerOverlay } from "./explorer.js";

// The visualizer registers global services and workers. Removing just the
// custom element retains its document listeners across renderer switches.
function mountFrame(container) {
  const frame = document.createElement("iframe");
  frame.title = "Model Explorer";
  container.replaceChildren(frame);
  const doc = frame.contentDocument;
  doc.body.style.cssText = "margin:0;height:100vh;overflow:hidden";
  return doc;
}

export default function ExplorerPane({ graph, selectedPath, onSelectNode, nodeLens, language }) {
  const host = useRef(null);
  const [ready, setReady] = useState(null);
  const [failed, setFailed] = useState(false);
  const [metric, setMetric] = useState("vramBytes");
  const [includeInferred, setIncludeInferred] = useState(false);
  const onSelect = useRef(onSelectNode);
  onSelect.current = onSelectNode;
  const english = language === "en";
  const evidence = useMemo(() => edgeEvidenceSummary(graph), [graph]);

  useEffect(() => {
    const container = host.current;
    let disposed = false;
    setReady(null);
    setFailed(false);
    const doc = mountFrame(container);
    const script = doc.createElement("script");
    script.src = new URL(import.meta.env.BASE_URL + "model-explorer-0.2.0.js", document.baseURI).href;
    script.onerror = () => { if (!disposed) setFailed(true); };
    script.onload = () => {
      if (disposed) return;
      const view = doc.createElement("model-explorer-visualizer");
      view.style.cssText = "display:block;width:100%;height:100%";
      view.theme = container.closest(".theme-light") ? "light" : "dark";
      view.addEventListener("selectedNodeChanged", ({ detail }) => {
        if (!disposed && graphNodeAt(graph, detail?.nodeId)) onSelect.current(detail.nodeId);
      });
      view.addEventListener("modelGraphProcessed", () => {
        if (!disposed) setReady(view);
      });
      view.graphCollections = explorerCollections(graph, { includeInferred });
      doc.body.append(view);
    };
    doc.head.append(script);
    return () => { disposed = true; container.replaceChildren(); };
  }, [graph, includeInferred]);
  useEffect(() => {
    if (ready?.isConnected && selectedPath) ready.selectNode(selectedPath, "model", "MSV");
  }, [ready, selectedPath]);
  useEffect(() => {
    if (ready?.isConnected && nodeLens) ready.addNodeDataProviderData(metric, explorerOverlay(nodeLens, metric), 0, true);
  }, [ready, nodeLens, metric]);
  return <>
    <div className="explorer-controls" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px", marginBottom: "6px", fontSize: "12px" }}>
      <select value={metric} aria-label="Model Explorer metric" onChange={e => setMetric(e.target.value)}>
        <option value="vramBytes">VRAM (B)</option>
        <option value="macs">MACs</option>
        <option value="communicationSeconds">Communication (s)</option>
      </select>
      <span data-testid="explorer-edge-evidence">
        {english
          ? `Edges: ${evidence.declared} declared${evidence.inferred > 0 ? ` · ${evidence.inferred} inferred` : ""}`
          : `边来源：${evidence.declared} 声明${evidence.inferred > 0 ? ` · ${evidence.inferred} 推断` : ""}`}
      </span>
      {evidence.inferred > 0 && (
        <label style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
          <input
            type="checkbox"
            checked={includeInferred}
            onChange={(e) => setIncludeInferred(e.target.checked)}
          />
          {english
            ? "Include inferred edges (uniform line style in Explorer β)"
            : "包含推断边（Explorer β 无法按虚线区分，完整样式请用 React Flow）"}
        </label>
      )}
    </div>
    {failed && <p role="alert">{english ? "Cannot load Model Explorer" : "无法加载 Model Explorer"}</p>}
    <div className="explorer-host" ref={host} data-ready={Boolean(ready)} />
  </>;
}
