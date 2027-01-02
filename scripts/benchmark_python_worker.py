#!/usr/bin/env python3
"""Reproducible Python serialization & concurrent worker/cache benchmark (Stage 7)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import tracemalloc

from pydantic import TypeAdapter

from model_structure_viewer.schemas import ModelStructure
from model_structure_viewer.structure_cache import (
    StructureByteCache,
    serialize_model_structure,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_large_structure() -> ModelStructure:
    import subprocess
    import shutil

    node = shutil.which("node")
    if not node:
        raise RuntimeError("node executable not found on PATH")
    script = (
        "import fs from 'node:fs';"
        "import { buildStructureFromConfig } from './frontend/src/structure/buildStructure.js';"
        "const cfg = JSON.parse(fs.readFileSync('models/moonshotai/Kimi-K3.1-Pro/config.json','utf8'));"
        "console.log(JSON.stringify(buildStructureFromConfig(cfg, { modelId: 'moonshotai/Kimi-K3.1-Pro' })));"
    )
    proc = subprocess.run([node, "--input-type=module", "-e", script], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return ModelStructure.model_validate_json(proc.stdout)


def bench_serializer(structure: ModelStructure, runs: int = 7) -> dict:
    timings_ms: list[float] = []
    tracemalloc.start()
    tracemalloc.reset_peak()
    payload = b""
    for _ in range(runs):
        t0 = time.perf_counter()
        payload = serialize_model_structure(structure)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "nodes": len(structure.graph.nodes),
        "bytes": len(payload),
        "medianMs": round(statistics.median(timings_ms), 3),
        "peakMiB": round(peak / (1024 * 1024), 2),
        "retainedMiB": round(current / (1024 * 1024), 2),
    }


def bench_concurrent_cache(structure: ModelStructure, workers: int = 8, keys: int = 4) -> dict:
    cache = StructureByteCache()
    builds = 0

    def factory() -> ModelStructure:
        nonlocal builds
        builds += 1
        time.sleep(0.01)
        return structure

    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(cache.build_or_join, f"k{i % keys}", factory)
            for i in range(workers * 2)
        ]
        results = [f.result() for f in futures]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(results) == workers * 2
    assert builds == keys, f"expected single-flight deduplication ({keys}), got {builds}"
    return {
        "workers": workers,
        "requests": workers * 2,
        "uniqueKeys": keys,
        "actualBuilds": builds,
        "cacheTotalBytes": cache.total_bytes,
        "elapsedMs": round(elapsed_ms, 3),
        "peakMiB": round(peak / (1024 * 1024), 2),
        "retainedMiB": round(current / (1024 * 1024), 2),
    }


def main() -> int:
    structure = load_large_structure()
    report = {
        "model": "moonshotai/Kimi-K3.1-Pro",
        "serialization": bench_serializer(structure),
        "concurrentCache": bench_concurrent_cache(structure),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
