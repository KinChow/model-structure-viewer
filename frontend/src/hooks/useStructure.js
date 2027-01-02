import { useCallback, useEffect, useRef, useState } from "react";
import { loadModelArtifacts, resolveDeferredCheckpointTruth } from "../model/loadModelArtifacts.js";
import { createRetryableLoader } from "../shared/retryableLoader.js";

const loadStructureBuilder = createRetryableLoader(() => import("../structure/buildStructure.js"));

export async function buildStructureForPayload(payload, {
  fetchHfConfig,
  fetchBuiltinConfig,
  fetchTruth,
  onBackgroundUpdate,
  onBackgroundError,
  onProgress,
  fetchBuiltinSkeletonTruth,
  frameworkProfile,
  signal,
} = {}) {
  const artifactsPromise = loadModelArtifacts(payload, {
    fetchHfConfig,
    fetchBuiltinConfig,
    fetchTruth,
    fetchBuiltinSkeletonTruth,
    deferCheckpointTruth: Boolean(onBackgroundUpdate && (payload.source === "builtin" || payload.source === "auto")),
    onProgress,
    signal,
  });
  const builderLoad = loadStructureBuilder();
  const [artifacts, { buildStructureFromArtifacts }] = await Promise.all([artifactsPromise, builderLoad]);
  signal?.throwIfAborted();
  onProgress?.("building");
  const structure = buildStructureFromArtifacts(artifacts, { frameworkProfile });
  if (artifacts.deferredTruth) {
    void resolveDeferredCheckpointTruth(artifacts, { fetchTruth, signal })
      .then((updatedArtifacts) => {
        if (!signal?.aborted) onBackgroundUpdate(buildStructureFromArtifacts(updatedArtifacts, { frameworkProfile }));
      })
      .catch((err) => {
        if (!signal?.aborted) onBackgroundError?.(err);
      });
  }
  return structure;
}

export function useStructure() {
  const [built, setBuilt] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingPhase, setLoadingPhase] = useState("reading");
  const [error, setError] = useState("");
  const requestRef = useRef(null);
  useEffect(() => () => requestRef.current?.abort(), []);

  const build = useCallback(async (payload, buildOptions = {}) => {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    const { signal } = controller;
    setError("");
    setLoadingPhase("reading");
    setLoading(true);
    try {
      const data = await buildStructureForPayload(payload, {
        frameworkProfile: buildOptions.frameworkProfile,
        signal,
        onBackgroundUpdate: (updated) => {
          if (!signal.aborted) setBuilt({ structure: updated, frameworkProfile: buildOptions.frameworkProfile });
        },
        onBackgroundError: (err) => {
          if (!signal.aborted) setError(err?.issue || err?.message || String(err));
        },
        onProgress: (phase) => {
          if (!signal.aborted) setLoadingPhase(phase);
        },
      });
      if (signal.aborted) return null;
      setBuilt({ structure: data, frameworkProfile: buildOptions.frameworkProfile });
      return data;
    } catch (err) {
      if (signal.aborted) return null;
      setError(err?.issue || err?.message || String(err));
      return null;
    } finally {
      if (!signal.aborted) {
        setLoading(false);
        setLoadingPhase("ready");
      }
    }
  }, []);

  const clear = useCallback(() => {
    requestRef.current?.abort();
    requestRef.current = null;
    setBuilt(null);
    setLoading(false);
    setError("");
  }, []);
  return { ...built, build, clear, loading, loadingPhase, error };
}
