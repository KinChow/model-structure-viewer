import { useEffect, useRef, useState } from "react";
import { graphNodeAt } from "../../structure/graph/selectors.js";
import { explorerCollections, explorerOverlay } from "./explorer.js";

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
  const onSelect = useRef(onSelectNode);
  onSelect.current = onSelectNode;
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
      view.graphCollections = explorerCollections(graph);
      doc.body.append(view);
    };
    doc.head.append(script);
    return () => { disposed = true; container.replaceChildren(); };
  }, [graph]);
  useEffect(() => {
    if (ready?.isConnected && selectedPath) ready.selectNode(selectedPath, "model", "MSV");
  }, [ready, selectedPath]);
  useEffect(() => {
    if (ready?.isConnected && nodeLens) ready.addNodeDataProviderData(metric, explorerOverlay(nodeLens, metric), 0, true);
  }, [ready, nodeLens, metric]);
  return <>
    <select value={metric} aria-label="Model Explorer metric" onChange={e => setMetric(e.target.value)}>
      <option value="vramBytes">VRAM (B)</option><option value="macs">MACs</option><option value="communicationSeconds">Communication (s)</option>
    </select>
    {failed && <p role="alert">{language === "en" ? "Cannot load Model Explorer" : "无法加载 Model Explorer"}</p>}
    <div className="explorer-host" ref={host} data-ready={Boolean(ready)} />
  </>;
}
