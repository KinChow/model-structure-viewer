from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

from .errors import ConfigError
from .exporters import export_structure
from .resolve import ModelSourceResolver, SourceResolutionError
from .schemas import StructureRequest, VerifyRequest
from .service import build_structure_response, verify_structure_response
from .settings import AppSettings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="msv", description="Model Structure Viewer")
    parser.add_argument("--root", default=None, help="Model root directory.")
    parser.add_argument("--endpoint", default=None, help="Hugging Face endpoint.")
    parser.add_argument("--offline", action="store_true", default=None, help="Disable remote HF access.")
    parser.add_argument(
        "--no-auto-fetch-remote-code",
        dest="no_auto_fetch_remote_code",
        action="store_true",
        help="Do not auto-download modeling_*.py / configuration_*.py from HF.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List local models.")
    list_parser.set_defaults(func=cmd_list)

    search_parser = subparsers.add_parser("search", help="Search Hugging Face models.")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=10)
    search_parser.set_defaults(func=cmd_search)

    inspect_parser = subparsers.add_parser("inspect", help="Build a model structure.")
    inspect_parser.add_argument("--model", default=None, help="Model id, for example MiniMaxAI/MiniMax-M3.")
    inspect_parser.add_argument("--config", default=None, help="Path to config.json.")
    inspect_parser.add_argument("--source", choices=["auto", "builtin", "local", "hf", "config"], default="auto")
    inspect_parser.add_argument("--revision", default="main")
    inspect_parser.add_argument("--cache-policy", choices=["prefer-local", "refresh", "offline"], default="prefer-local")
    inspect_parser.add_argument("--format", choices=["json", "mermaid", "dot"], default="json")
    inspect_parser.add_argument("--detail-level", choices=["compressed", "expanded"], default="compressed")
    inspect_parser.set_defaults(func=cmd_inspect)

    verify_parser = subparsers.add_parser("verify", help="Validate Transformers meta-model construction.")
    verify_parser.add_argument("--model", default=None, help="Model id, for example MiniMaxAI/MiniMax-M3.")
    verify_parser.add_argument("--config", default=None, help="Path to config.json.")
    verify_parser.add_argument("--source", choices=["auto", "builtin", "local", "hf", "config"], default="auto")
    verify_parser.add_argument("--revision", default="main")
    verify_parser.add_argument("--cache-policy", choices=["prefer-local", "refresh", "offline"], default="prefer-local")
    verify_parser.add_argument("--format", choices=["json", "text"], default="json")
    verify_parser.add_argument(
        "--graph",
        default=None,
        help="Path to a JSON file with the frontend Graph (msv_graph) for reconciliation.",
    )
    verify_parser.set_defaults(func=cmd_verify)

    dump_parser = subparsers.add_parser(
        "dump-source-ref",
        help="Write catalog-side source-ref.json from a Transformers meta walk.",
    )
    dump_parser.add_argument("--model", required=True, help="Model id, for example Qwen/Qwen3.5-0.8B.")
    dump_parser.add_argument("--config", default=None, help="Path to config.json.")
    dump_parser.add_argument("--source", choices=["auto", "builtin", "local", "hf", "config"], default="builtin")
    dump_parser.add_argument("--revision", default="main")
    dump_parser.add_argument("--cache-policy", choices=["prefer-local", "refresh", "offline"], default="prefer-local")
    dump_parser.add_argument(
        "--out",
        default=None,
        help="Output path. Default: models/<org>/<id>/source-ref.json next to catalog config.",
    )
    dump_parser.set_defaults(func=cmd_dump_source_ref)

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI server.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    settings = AppSettings.from_env().with_overrides(
        model_root=args.root,
        hf_endpoint=args.endpoint,
        offline=args.offline,
        auto_fetch_remote_code=False if getattr(args, "no_auto_fetch_remote_code", False) else None,
    )
    try:
        return args.func(args, settings)
    except SourceResolutionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def cmd_list(args: argparse.Namespace, settings: AppSettings) -> int:
    resolver = ModelSourceResolver(settings)
    for entry in resolver.list_local_models():
        print(f"{entry.model_id}\t{entry.config_path}")
    return 0


def cmd_search(args: argparse.Namespace, settings: AppSettings) -> int:
    resolver = ModelSourceResolver(settings)
    for item in resolver.search_hf_models(args.query, limit=args.limit):
        tag = item.pipeline_tag or "-"
        print(f"{item.model_id}\t{tag}\tdownloads={item.downloads or 0}\tlikes={item.likes or 0}")
    return 0


def _load_json_file(
    path: str,
    *,
    expected_types: type | tuple[type, ...],
    expected_label: str,
    label: str,
):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid {label} file '{path}': {exc}") from exc
    if not isinstance(payload, expected_types):
        raise ConfigError(f"{label} file '{path}' must contain a JSON {expected_label}")
    return payload


def _resolve_config_source(
    source: str,
    config_path: str | None,
    model_id: str | None,
) -> tuple[str, str | None, dict | None]:
    config_json = None
    effective_source = source
    if effective_source == "config":
        if not config_path:
            raise ConfigError("--config is required when --source config is used")
        config_json = _load_json_file(
            config_path,
            expected_types=dict,
            expected_label="object",
            label="config",
        )
    elif config_path and effective_source == "auto" and not model_id:
        effective_source = "local"
    return effective_source, (config_path if effective_source != "config" else None), config_json


def cmd_inspect(args: argparse.Namespace, settings: AppSettings) -> int:
    source, config_path, config_json = _resolve_config_source(args.source, args.config, args.model)
    payload = StructureRequest(
        source=source,
        model_id=args.model,
        config_path=config_path,
        config_json=config_json,
        revision=args.revision,
        cache_policy=args.cache_policy,
        detail_level=args.detail_level,
    )
    structure = build_structure_response(payload, settings)
    print(export_structure(structure, args.format), end="")
    return 0


def cmd_verify(args: argparse.Namespace, settings: AppSettings) -> int:
    source, config_path, config_json = _resolve_config_source(args.source, args.config, args.model)
    # --graph 把前端 Graph JSON 原样作为 msv_graph 上行（整体 {"nodes": [...]}
    # 或裸节点列表都收，见 verification/compare_structure.py _msv_nodes）。
    msv_graph = None
    if args.graph:
        msv_graph = _load_json_file(
            args.graph,
            expected_types=(dict, list),
            expected_label="object or array",
            label="graph",
        )
    payload = VerifyRequest(
        source=source,
        model_id=args.model,
        config_path=config_path,
        config_json=config_json,
        revision=args.revision,
        cache_policy=args.cache_policy,
        msv_graph=msv_graph,
    )
    result = verify_structure_response(payload, settings)
    if args.format == "text":
        model = result.model_id or args.model or args.config or "<config>"
        print(f"{result.status}\t{model}\tstrategy={result.strategy}\terror={result.error or '-'}")
    else:
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    return 0 if result.ok else 1


def cmd_dump_source_ref(args: argparse.Namespace, settings: AppSettings) -> int:
    """Walk Transformers meta modules and write catalog-side source-ref.json (§5.3)."""
    source, config_path, config_json = _resolve_config_source(
        args.source,
        getattr(args, "config", None),
        args.model,
    )
    payload = VerifyRequest(
        source=source,
        model_id=args.model,
        config_path=config_path,
        config_json=config_json,
        revision=args.revision,
        cache_policy=args.cache_policy,
    )
    result = verify_structure_response(payload, settings)
    if not result.ok or result.evidence is None:
        print(f"error: dump-source-ref failed: {result.error or result.status}", file=sys.stderr)
        return 1
    rows = [
        {
            "module_path": module.get("path"),
            "class_name": module.get("class"),
            "source_ref": module.get("source_ref"),
            "has_params": bool(module.get("params")),
        }
        for module in (result.evidence.modules or [])
    ]
    document = {
        "model_id": result.model_id or args.model,
        "transformers_version": next(
            (row["source_ref"].get("version") for row in rows if isinstance(row.get("source_ref"), dict) and row["source_ref"].get("framework") == "transformers" and row["source_ref"].get("version")),
            None,
        ),
        "modules": rows,
    }
    out_path = Path(args.out) if args.out else _default_source_ref_path(args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(rows)} modules)")
    return 0


def _default_source_ref_path(model_id: str) -> Path:
    parts = [part for part in str(model_id).split("/") if part]
    return Path(__file__).resolve().parents[2] / "models" / Path(*parts) / "source-ref.json"


def cmd_serve(args: argparse.Namespace, settings: AppSettings) -> int:
    import uvicorn
    from . import api

    api.set_settings(settings)
    uvicorn.run(api.app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
