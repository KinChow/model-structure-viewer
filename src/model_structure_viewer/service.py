from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from .resolve import ModelSourceResolver
from .resolve.endpoints import endpoint_revision, endpoint_url
from .schemas import ModelStructure, StructureRequest, VerifyRequest, VerifyResponse
from .settings import AppSettings, parse_bool, resolve_effective_cache_policy
from .structure import build_model_structure
from .verification.transformers_verify import verify_transformers_structure
from .verification.summary import minimal_summary
from .worker_runner import (
    DEFAULT_WORKER_TIMEOUT_SECONDS as _DEFAULT_WORKER_TIMEOUT_SECONDS,
    flush_standard_streams as _flush_standard_streams,
    run_worker_process,
    suppress_third_party_output as _suppress_third_party_output,
    worker_timeout_seconds as _worker_timeout_seconds,
)

_DEFAULT_STRUCTURE_CACHE_SIZE = 8
_DEFAULT_STRUCTURE_CACHE_MAX_BYTES = 64 * 1024 * 1024
_CACHEABLE_METADATA_NAMES = {"config.json", "README.md"}
_CACHEABLE_METADATA_PREFIXES = ("configuration_", "modeling_", "tokenization_")
_STRUCTURE_CACHE: OrderedDict[str, tuple[ModelStructure, bytes]] = OrderedDict()
_STRUCTURE_CACHE_BYTES = 0
_STRUCTURE_CACHE_LOCK = threading.Lock()


def build_structure_response(
    payload: StructureRequest,
    base_settings: AppSettings,
) -> ModelStructure:
    """Resolve a config per ``payload`` and build the structure tree.

    Shared by the FastAPI ``/api/structure`` route and the CLI ``inspect``
    command. Lives outside ``api`` so the CLI does not have to import the
    FastAPI app (which would trigger CORS / static-mount setup).
    """
    request_settings, resolved = _resolve_request(payload, base_settings)
    cache_key = _structure_cache_key(payload, request_settings, resolved)
    cached = _get_cached_structure(cache_key)
    if cached is not None:
        return cached

    structure = _build_layered_structure(
        resolved.config,
        source=resolved.source,
        detail_level=payload.detail_level,
        local_dir=resolved.local_dir,
    )
    return _put_cached_structure(cache_key, structure)


def build_structure_json_response(
    payload: StructureRequest,
    base_settings: AppSettings,
) -> bytes:
    """Read-only JSON bytes path for HTTP ``POST /api/structure``.

    Cache hits return immutable pre-serialized UTF-8 JSON bytes without deep-copying
    or re-serializing large ModelStructure trees, while Python callers of
    ``build_structure_response`` continue to receive isolated deep copies.
    """
    request_settings, resolved = _resolve_request(payload, base_settings)
    cache_key = _structure_cache_key(payload, request_settings, resolved)
    cached_json = _get_cached_structure_json(cache_key)
    if cached_json is not None:
        return cached_json

    structure = _build_layered_structure(
        resolved.config,
        source=resolved.source,
        detail_level=payload.detail_level,
        local_dir=resolved.local_dir,
    )
    _, json_bytes = _put_cached_structure_entry(cache_key, structure)
    return json_bytes


def verify_structure_response(
    payload: VerifyRequest,
    base_settings: AppSettings,
) -> VerifyResponse:
    """Resolve a config and strictly validate Transformers meta construction."""
    _, resolved = _resolve_request(payload, base_settings)
    worker_result = _run_transformers_verify_worker(
        resolved.config,
        source=resolved.source,
        local_dir=resolved.local_dir,
        timeout_seconds=_worker_timeout_seconds(),
        msv_graph=payload.msv_graph,
    )
    return VerifyResponse.model_validate(worker_result)


def _settings_for_payload(payload: StructureRequest, base_settings: AppSettings) -> AppSettings:
    """Apply only explicitly supplied request values to the process settings."""
    selected_endpoint_url = endpoint_url(payload.endpoint)
    return base_settings.with_overrides(
        model_root=payload.model_root,
        hf_endpoint=selected_endpoint_url or payload.hf_endpoint,
        cache_policy=payload.cache_policy,
        offline=payload.offline,
        auto_fetch_remote_code=payload.auto_fetch_remote_code,
    )


def _revision_for_payload(payload: StructureRequest) -> str:
    return endpoint_revision(payload.endpoint, payload.revision)


def _resolve_request(payload: StructureRequest, base_settings: AppSettings):
    """Apply request overrides and resolve the source once for each service path."""
    request_settings = _settings_for_payload(payload, base_settings)
    effective_policy = resolve_effective_cache_policy(request_settings, payload.cache_policy)
    resolver = ModelSourceResolver(request_settings)
    resolved = resolver.resolve(
        source=payload.source,
        model_id=payload.model_id,
        config_path=payload.config_path,
        config_json=payload.config_json,
        revision=_revision_for_payload(payload),
        cache_policy=effective_policy,
        detail_level=payload.detail_level,
    )
    return request_settings, resolved


def clear_structure_cache() -> None:
    """Clear the in-process structure cache. Intended for tests and service resets."""
    global _STRUCTURE_CACHE_BYTES
    with _STRUCTURE_CACHE_LOCK:
        _STRUCTURE_CACHE.clear()
        _STRUCTURE_CACHE_BYTES = 0


def _get_cached_structure(cache_key: str) -> ModelStructure | None:
    with _STRUCTURE_CACHE_LOCK:
        if not _structure_cache_size() or not _structure_cache_max_bytes():
            return None
        entry = _STRUCTURE_CACHE.get(cache_key)
        if entry is None:
            return None
        _STRUCTURE_CACHE.move_to_end(cache_key)
        cached = entry[0]
    # Deep-copy outside the lock so large graphs never stall concurrent cache lookups or clears.
    return cached.model_copy(deep=True)


def _get_cached_structure_json(cache_key: str) -> bytes | None:
    with _STRUCTURE_CACHE_LOCK:
        if not _structure_cache_size() or not _structure_cache_max_bytes():
            return None
        entry = _STRUCTURE_CACHE.get(cache_key)
        if entry is None:
            return None
        _STRUCTURE_CACHE.move_to_end(cache_key)
        return entry[1]


def _put_cached_structure_entry(cache_key: str, structure: ModelStructure) -> tuple[ModelStructure, bytes]:
    limit = _structure_cache_size()
    max_bytes = _structure_cache_max_bytes()
    json_bytes = structure.model_dump_json().encode("utf-8")
    if limit <= 0 or max_bytes <= 0 or len(json_bytes) > max_bytes:
        return structure, json_bytes
    # Build the immutable private snapshot outside the lock before acquiring for O(1) LRU insertion.
    snapshot = structure.model_copy(deep=True)
    global _STRUCTURE_CACHE_BYTES
    with _STRUCTURE_CACHE_LOCK:
        current_limit = _structure_cache_size()
        current_max_bytes = _structure_cache_max_bytes()
        if current_limit <= 0 or current_max_bytes <= 0 or len(json_bytes) > current_max_bytes:
            return structure, json_bytes
        previous = _STRUCTURE_CACHE.pop(cache_key, None)
        if previous is not None:
            _STRUCTURE_CACHE_BYTES -= len(previous[1])
        _STRUCTURE_CACHE[cache_key] = (snapshot, json_bytes)
        _STRUCTURE_CACHE_BYTES += len(json_bytes)
        _STRUCTURE_CACHE.move_to_end(cache_key)
        while len(_STRUCTURE_CACHE) > current_limit or _STRUCTURE_CACHE_BYTES > current_max_bytes:
            _, evicted = _STRUCTURE_CACHE.popitem(last=False)
            _STRUCTURE_CACHE_BYTES -= len(evicted[1])
    return structure, json_bytes


def _put_cached_structure(cache_key: str, structure: ModelStructure) -> ModelStructure:
    stored, _ = _put_cached_structure_entry(cache_key, structure)
    return stored


def _structure_cache_size() -> int:
    raw = os.environ.get("MSV_STRUCTURE_CACHE_SIZE")
    if raw is None:
        return _DEFAULT_STRUCTURE_CACHE_SIZE
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_STRUCTURE_CACHE_SIZE


def _structure_cache_max_bytes() -> int:
    raw = os.environ.get("MSV_STRUCTURE_CACHE_MAX_BYTES")
    if raw is None:
        return _DEFAULT_STRUCTURE_CACHE_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_STRUCTURE_CACHE_MAX_BYTES


def _structure_cache_key(
    payload: StructureRequest,
    settings: AppSettings,
    resolved,
) -> str:
    material = {
        "payload": payload.model_dump(mode="json", exclude={"config_json"}),
        "config_hash": _stable_hash(resolved.config),
        "config_json_hash": _stable_hash(payload.config_json) if payload.config_json else None,
        "settings": {
            "model_root": str(settings.model_root),
            "hf_endpoint": settings.hf_endpoint,
            "cache_policy": resolve_effective_cache_policy(settings, payload.cache_policy),
            "offline": settings.offline,
            "auto_fetch_remote_code": settings.auto_fetch_remote_code,
        },
        "source": resolved.source,
        "local_dir": str(resolved.local_dir) if resolved.local_dir is not None else None,
        "metadata": _metadata_fingerprint(resolved.local_dir),
    }
    return _stable_hash(material)


def _stable_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return sha256(payload.encode("utf-8")).hexdigest()


def _metadata_fingerprint(local_dir: Path | None) -> list[dict[str, object]]:
    if local_dir is None or not local_dir.exists():
        return []
    fingerprints: list[dict[str, object]] = []
    for path in sorted(local_dir.iterdir()):
        if not path.is_file() or not _is_cacheable_metadata(path.name):
            continue
        stat = path.stat()
        fingerprints.append(
            {
                "name": path.name,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return fingerprints


def _is_cacheable_metadata(filename: str) -> bool:
    return filename in _CACHEABLE_METADATA_NAMES or (
        filename.endswith(".py") and filename.startswith(_CACHEABLE_METADATA_PREFIXES)
    )


def _build_layered_structure(
    config: dict[str, Any],
    *,
    source: dict[str, Any],
    detail_level: str,
    local_dir: Path | None,
) -> ModelStructure:
    worker_result = _run_introspection_worker(
        config,
        source=source,
        detail_level=detail_level,
        local_dir=local_dir,
        timeout_seconds=_worker_timeout_seconds(),
    )
    if worker_result.get("ok"):
        return ModelStructure.model_validate(worker_result["structure"])

    from .errors import IntrospectionError

    raise IntrospectionError(str(worker_result.get("message") or "introspection worker failed"))


def _run_introspection_worker(
    config: dict[str, Any],
    *,
    source: dict[str, Any],
    detail_level: str,
    local_dir: Path | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    if parse_bool(os.environ.get("MSV_DISABLE_STRUCTURE_WORKER", "0")):
        try:
            with _suppress_third_party_output():
                structure = build_model_structure(
                    config,
                    source=source,
                    detail_level=detail_level,
                    local_dir=local_dir,
                )
            return {"ok": True, "structure": structure.model_dump(mode="json")}
        except Exception as exc:  # noqa: BLE001 - worker contract mirrors subprocess failures
            return {
                "ok": False,
                "failure_kind": "worker_failed",
                "message": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
            }

    execution = _run_worker_process(
        "msv-structure-worker-",
        {"config": config, "source": source, "detail_level": detail_level, "local_dir": str(local_dir) if local_dir is not None else None},
        _structure_worker_entrypoint,
        timeout_seconds,
    )
    return execution["output"] or {
        "ok": False,
        "failure_kind": execution["failure_kind"],
        "message": execution["message"],
        **execution.get("details", {}),
    }


def _run_transformers_verify_worker(
    config: dict[str, Any],
    *,
    source: dict[str, Any],
    local_dir: Path | None,
    timeout_seconds: float,
    msv_graph: Any = None,
) -> dict[str, Any]:
    if parse_bool(os.environ.get("MSV_DISABLE_STRUCTURE_WORKER", "0")):
        try:
            with _suppress_third_party_output():
                return verify_transformers_structure(
                    config,
                    source=source,
                    local_dir=local_dir,
                    msv_graph=msv_graph,
                ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001 - keep direct mode contract equal to subprocess mode
            return {
                "ok": False,
                "status": "failed",
                "strategy": "transformers-meta",
                "model_id": source.get("model_id"),
                "source": source,
                "summary": minimal_summary(config),
                "diagnostics": {"failure_kind": "worker_failed", "error_type": type(exc).__name__},
                "error": f"{type(exc).__name__}: {exc}",
            }

    execution = _run_worker_process(
        "msv-verify-worker-",
        {
            "config": config,
            "source": source,
            "local_dir": str(local_dir) if local_dir is not None else None,
            "msv_graph": msv_graph,
        },
        _verify_worker_entrypoint,
        timeout_seconds,
    )
    if execution["output"] is not None:
        return execution["output"]
    return {
        "ok": False,
        "status": "failed",
        "strategy": "transformers-meta",
        "model_id": source.get("model_id"),
        "source": source,
        "summary": minimal_summary(config),
        "diagnostics": {
            "failure_kind": execution["failure_kind"],
            **execution.get("details", {}),
        },
        "error": execution["message"],
    }


def _run_worker_process(prefix: str, payload: dict[str, Any], entrypoint, timeout_seconds: float) -> dict[str, Any]:
    """Run a JSON-file worker via ``worker_runner`` while preserving ``service.get_context`` patching."""
    return run_worker_process(
        entrypoint,
        payload,
        timeout_seconds=timeout_seconds,
        prefix=prefix,
        context_factory=get_context,
    )


def _structure_worker_entrypoint(input_path: Path, output_path: Path) -> None:
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        with _suppress_third_party_output():
            structure = build_model_structure(
                payload["config"],
                source=payload["source"],
                detail_level=payload["detail_level"],
                local_dir=payload.get("local_dir"),
            )
        result = {"ok": True, "structure": structure.model_dump(mode="json")}
    except Exception as exc:  # noqa: BLE001 - third-party model code can raise anything
        result = {
            "ok": False,
            "failure_kind": "worker_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "error_type": type(exc).__name__,
        }
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def _verify_worker_entrypoint(input_path: Path, output_path: Path) -> None:
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        with _suppress_third_party_output():
            result = verify_transformers_structure(
                payload["config"],
                source=payload["source"],
                local_dir=payload.get("local_dir"),
                msv_graph=payload.get("msv_graph"),
            ).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001 - third-party model code can raise anything
        result = {
            "ok": False,
            "status": "failed",
            "strategy": "transformers-meta",
            "source": {},
            "summary": {},
            "diagnostics": {"failure_kind": "worker_failed", "error_type": type(exc).__name__},
            "error": f"{type(exc).__name__}: {exc}",
        }
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
