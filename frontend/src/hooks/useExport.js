import { useCallback, useRef, useState } from "react";
import { createRetryableLoader } from "../shared/retryableLoader.js";

const loadExporters = createRetryableLoader(() => import("../exporters.js"));

export function useExport({ loadModule = loadExporters } = {}) {
  const [format, setFormat] = useState("mermaid");
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const requestIdRef = useRef(0);

  const run = useCallback(
    async (structure, fmt = format) => {
      if (!structure) return;
      const requestId = requestIdRef.current + 1;
      requestIdRef.current = requestId;
      setError("");
      try {
        const { exportStructure } = await loadModule();
        if (requestIdRef.current !== requestId) return;
        setText(exportStructure(structure, fmt));
      } catch (err) {
        if (requestIdRef.current !== requestId) return;
        setError(err.message);
      }
    },
    [format, loadModule],
  );

  const reset = useCallback(() => {
    requestIdRef.current += 1;
    setText("");
  }, []);

  return { format, setFormat, text, run, reset, error };
}
