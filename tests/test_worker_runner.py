"""Unit tests for the extracted subprocess worker runner."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from model_structure_viewer import service, worker_runner


class _FakeProcess:
    def __init__(
        self,
        *,
        alive_steps: list[bool],
        exitcode: int | None,
        on_start=None,
    ):
        self._alive_steps = list(alive_steps)
        self.exitcode = exitcode
        self._on_start = on_start
        self.started = False
        self.join_timeouts: list[float | None] = []
        self.terminated = False
        self.killed = False

    def start(self) -> None:
        self.started = True
        if self._on_start is not None:
            self._on_start()

    def join(self, timeout: float | None = None) -> None:
        self.join_timeouts.append(timeout)

    def is_alive(self) -> bool:
        if self._alive_steps:
            return self._alive_steps.pop(0)
        return False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def _fake_context_factory(proc_factory):
    def _factory(method: str):
        assert method == "spawn"

        class _Ctx:
            def Process(self, target, args):
                return proc_factory(target, args)

        return _Ctx()

    return _factory


def test_worker_runner_success_with_simulated_process(monkeypatch):
    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "15")
    captured: dict[str, object] = {}

    def _target(_input_path: Path, _output_path: Path) -> None:
        return None

    def _proc_factory(target, args):
        input_path, output_path = args
        captured["target"] = target
        captured["prefix"] = input_path.parent.name

        def _on_start():
            captured["input_payload"] = json.loads(input_path.read_text(encoding="utf-8"))
            output_path.write_text(json.dumps({"ok": True, "value": 42}), encoding="utf-8")

        proc = _FakeProcess(alive_steps=[False], exitcode=0, on_start=_on_start)
        captured["proc"] = proc
        return proc

    result = worker_runner.run_worker_process(
        _target,
        {"hello": "world"},
        prefix="msv-unit-",
        context_factory=_fake_context_factory(_proc_factory),
    )

    assert result == {"output": {"ok": True, "value": 42}}
    assert captured["target"] is _target
    assert str(captured["prefix"]).startswith("msv-unit-")
    assert captured["input_payload"] == {"hello": "world"}
    assert captured["proc"].join_timeouts == [15.0]


def test_worker_runner_real_spawn_subprocess():
    result = worker_runner.run_worker_process(
        service._structure_worker_entrypoint,
        {
            "config": {
                "model_type": "bert",
                "architectures": ["BertModel"],
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "intermediate_size": 64,
                "vocab_size": 128,
            },
            "source": {"kind": "test"},
            "detail_level": "compressed",
            "local_dir": None,
        },
        timeout_seconds=30.0,
        prefix="msv-real-spawn-",
    )

    assert result["output"]["ok"] is True
    assert result["output"]["structure"]["summary"]["model_type"] == "bert"


def test_worker_runner_timeout_terminate_and_force_kill(monkeypatch):
    holder: dict[str, _FakeProcess] = {}

    def _graceful_factory(_target, _args):
        proc = _FakeProcess(alive_steps=[True, False], exitcode=-15)
        holder["proc"] = proc
        return proc

    monkeypatch.setattr(worker_runner, "get_context", _fake_context_factory(_graceful_factory))
    graceful = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {"x": 1},
        timeout_seconds=2.5,
    )
    assert graceful == {
        "output": None,
        "failure_kind": "worker_timeout",
        "message": "worker timed out after 2.5s",
        "details": {"worker_timeout_seconds": 2.5, "worker_exit_code": -15},
    }
    assert holder["proc"].terminated is True
    assert holder["proc"].killed is False
    assert holder["proc"].join_timeouts == [2.5, 2]

    def _stubborn_factory(_target, _args):
        proc = _FakeProcess(alive_steps=[True, True], exitcode=-9)
        holder["proc"] = proc
        return proc

    monkeypatch.setattr(worker_runner, "get_context", _fake_context_factory(_stubborn_factory))
    forced = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {"x": 2},
        timeout_seconds=3.0,
    )
    assert forced["failure_kind"] == "worker_timeout"
    assert forced["details"]["worker_exit_code"] == -9
    assert holder["proc"].terminated is True
    assert holder["proc"].killed is True
    assert holder["proc"].join_timeouts == [3.0, 2, None]


def test_worker_runner_corrupt_json_and_missing_output():
    corrupt = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {},
        timeout_seconds=5.0,
        context_factory=_fake_context_factory(
            lambda _t, args: _FakeProcess(
                alive_steps=[False],
                exitcode=0,
                on_start=lambda: args[1].write_text("{corrupt", encoding="utf-8"),
            )
        ),
    )
    assert corrupt["output"] is None
    assert corrupt["failure_kind"] == "worker_failed"
    assert "worker returned invalid JSON:" in corrupt["message"]
    assert corrupt["details"]["error_type"] == "JSONDecodeError"
    assert corrupt["details"]["worker_exit_code"] == 0

    nonzero = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {},
        timeout_seconds=5.0,
        context_factory=_fake_context_factory(
            lambda _t, _args: _FakeProcess(alive_steps=[False], exitcode=3)
        ),
    )
    assert nonzero == {
        "output": None,
        "failure_kind": "worker_failed",
        "message": "worker exited with code 3",
        "details": {"worker_exit_code": 3},
    }

    missing_zero = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {},
        timeout_seconds=5.0,
        context_factory=_fake_context_factory(
            lambda _t, _args: _FakeProcess(alive_steps=[False], exitcode=0)
        ),
    )
    assert missing_zero == {
        "output": None,
        "failure_kind": "worker_failed",
        "message": "worker exited with code 0",
        "details": {"worker_exit_code": 0},
    }

    killed = worker_runner.run_worker_process(
        lambda _i, _o: None,
        {},
        timeout_seconds=5.0,
        context_factory=_fake_context_factory(
            lambda _t, _args: _FakeProcess(alive_steps=[False], exitcode=-9)
        ),
    )
    assert killed == {
        "output": None,
        "failure_kind": "worker_killed",
        "message": "worker exited with code -9",
        "details": {"worker_exit_code": -9},
    }


def test_worker_timeout_seconds_and_output_suppression(monkeypatch, capfd):
    monkeypatch.delenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", raising=False)
    assert worker_runner.worker_timeout_seconds() == worker_runner.DEFAULT_WORKER_TIMEOUT_SECONDS

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "0.25")
    assert worker_runner.worker_timeout_seconds() == 1.0

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "42.5")
    assert worker_runner.worker_timeout_seconds() == 42.5

    monkeypatch.setenv("MSV_STRUCTURE_WORKER_TIMEOUT_SECONDS", "not-a-number")
    assert worker_runner.worker_timeout_seconds() == worker_runner.DEFAULT_WORKER_TIMEOUT_SECONDS

    with worker_runner.suppress_third_party_output():
        print("hidden python stdout")
        print("hidden python stderr", file=sys.stderr)
        os.write(1, b"hidden fd stdout\n")
        os.write(2, b"hidden fd stderr\n")

    print("visible stdout")
    captured = capfd.readouterr()
    assert "hidden" not in captured.out
    assert "hidden" not in captured.err
    assert "visible stdout" in captured.out

    with pytest.raises(RuntimeError, match="boom"):
        with worker_runner.suppress_third_party_output():
            print("hidden before boom")
            raise RuntimeError("boom")

    print("after boom")
    captured_after = capfd.readouterr()
    assert "hidden before boom" not in captured_after.out
    assert "after boom" in captured_after.out

    class _BrokenStream:
        def flush(self) -> None:
            raise OSError("broken pipe")

    monkeypatch.setattr(sys, "stdout", _BrokenStream())
    worker_runner.flush_standard_streams()
