"""Isolated multiprocessing worker execution with timeout and output capture."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from multiprocessing import get_context
from pathlib import Path
from typing import Any

DEFAULT_WORKER_TIMEOUT_SECONDS = 90.0


def worker_timeout_seconds() -> float:
    """Return the worker subprocess timeout in seconds from the environment."""
    raw = os.environ.get("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS")
    if raw is None:
        return DEFAULT_WORKER_TIMEOUT_SECONDS
    try:
        return max(1.0, float(raw))
    except ValueError:
        return DEFAULT_WORKER_TIMEOUT_SECONDS


def run_worker_process(
    target: Callable[[Path, Path], None],
    payload: dict[str, Any],
    *,
    timeout_seconds: float | None = None,
    prefix: str = "msv-worker-",
    context_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run a JSON-file worker subprocess and return one normalized result dict."""
    effective_timeout = worker_timeout_seconds() if timeout_seconds is None else timeout_seconds
    spawn_context = context_factory or get_context
    with tempfile.TemporaryDirectory(prefix=prefix) as temp_dir:
        temp_path = Path(temp_dir)
        input_path = temp_path / "input.json"
        output_path = temp_path / "output.json"
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        process = spawn_context("spawn").Process(target=target, args=(input_path, output_path))
        process.start()
        process.join(effective_timeout)
        if process.is_alive():
            process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            return {
                "output": None,
                "failure_kind": "worker_timeout",
                "message": f"worker timed out after {effective_timeout:g}s",
                "details": {
                    "worker_timeout_seconds": effective_timeout,
                    "worker_exit_code": process.exitcode,
                },
            }
        if output_path.exists():
            try:
                return {"output": json.loads(output_path.read_text(encoding="utf-8"))}
            except json.JSONDecodeError as exc:
                return {
                    "output": None,
                    "failure_kind": "worker_failed",
                    "message": f"worker returned invalid JSON: {exc}",
                    "details": {
                        "error_type": type(exc).__name__,
                        "worker_exit_code": process.exitcode,
                    },
                }
        failure_kind = "worker_killed" if process.exitcode and process.exitcode < 0 else "worker_failed"
        return {
            "output": None,
            "failure_kind": failure_kind,
            "message": f"worker exited with code {process.exitcode}",
            "details": {"worker_exit_code": process.exitcode},
        }


@contextmanager
def suppress_third_party_output():
    """Redirect Python stdio and OS file descriptors 1/2 into temporary buffers."""
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        flush_standard_streams()
        with (
            tempfile.TemporaryFile("w+", encoding="utf-8") as stdout_buffer,
            tempfile.TemporaryFile("w+", encoding="utf-8") as stderr_buffer,
        ):
            os.dup2(stdout_buffer.fileno(), 1)
            os.dup2(stderr_buffer.fileno(), 2)
            with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                yield
                flush_standard_streams()
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def flush_standard_streams() -> None:
    """Flush Python stdout and stderr without failing on broken streams."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001 - flushing should never break cleanup
            continue
