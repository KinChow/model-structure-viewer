import { useCallback, useEffect, useRef, useState } from "react";
import { fetchBuiltinCatalogApi } from "../api/client.js";

export function useBuiltinModels() {
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const requestIdRef = useRef(0);
  const abortRef = useRef(null);
  const mountedRef = useRef(true);

  const refresh = useCallback(async () => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const catalog = await fetchBuiltinCatalogApi({ signal: controller.signal });
      if (!mountedRef.current || requestIdRef.current !== requestId) {
        return catalog.models;
      }
      setModels(catalog.models);
      setError(null);
      setLoading(false);
      return catalog.models;
    } catch (err) {
      if (!mountedRef.current || requestIdRef.current !== requestId || controller.signal.aborted) {
        return [];
      }
      setModels([]);
      setError(err?.issue || err?.message || String(err));
      setLoading(false);
      return [];
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refresh();
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [refresh]);

  return { models, refresh, loading, error };
}
