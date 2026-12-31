"""Contract tests for all 6 CLI command handlers in cli.py."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest
import uvicorn

from model_structure_viewer import api, cli, service
from model_structure_viewer.schemas import VerifyEvidence, VerifyResponse
from model_structure_viewer.settings import AppSettings


def _tiny_bert_config() -> dict[str, object]:
    return {
        "model_type": "bert",
        "architectures": ["BertModel"],
        "num_hidden_layers": 1,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "vocab_size": 128,
    }


class _FakeResponse:
    def __init__(self, body: str):
        self._data = body.encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


@pytest.fixture(autouse=True)
def _clean_cache_and_settings():
    original = api.get_settings()
    service.clear_structure_cache()
    try:
        yield
    finally:
        api.set_settings(original)
        service.clear_structure_cache()


def test_cli_list_outputs_tab_separated_entries(tmp_path, capsys):
    model_dir = tmp_path / "Org" / "TinyBert"
    model_dir.mkdir(parents=True)
    cfg = model_dir / "config.json"
    cfg.write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")

    code = cli.main(["--root", str(tmp_path), "list"])
    captured = capsys.readouterr()

    assert code == 0
    assert captured.out.strip() == f"Org/TinyBert\t{cfg}"


def test_cli_search_formats_results_and_handles_offline(monkeypatch, capsys):
    def fake_urlopen(request, timeout=0):
        return _FakeResponse(
            json.dumps(
                [
                    {
                        "modelId": "Qwen/Qwen3.5-0.8B",
                        "pipeline_tag": "text-generation",
                        "downloads": 42,
                        "likes": 7,
                    },
                    {
                        "modelId": "Org/NoTag",
                        "pipeline_tag": None,
                        "downloads": None,
                        "likes": None,
                    },
                ]
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    code = cli.main(["search", "qwen", "--limit", "5"])
    captured = capsys.readouterr()

    assert code == 0
    lines = captured.out.strip().splitlines()
    assert lines == [
        "Qwen/Qwen3.5-0.8B\ttext-generation\tdownloads=42\tlikes=7",
        "Org/NoTag\t-\tdownloads=0\tlikes=0",
    ]

    err_code = cli.main(["--offline", "search", "qwen"])
    err_captured = capsys.readouterr()
    assert err_code == 2
    assert "error:" in err_captured.err


def test_cli_inspect_supports_formats_sources_and_errors(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("MSV_DISABLE_STRUCTURE_WORKER", "1")
    config_file = tmp_path / "bert-config.json"
    config_file.write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")

    # --source config --format json
    code_json = cli.main(
        ["inspect", "--source", "config", "--config", str(config_file), "--format", "json"]
    )
    out_json = capsys.readouterr().out
    assert code_json == 0
    parsed = json.loads(out_json)
    assert parsed["summary"]["model_type"] == "bert"

    # --source auto with --config (falls back to local) and --format mermaid
    code_mmd = cli.main(["inspect", "--config", str(config_file), "--format", "mermaid"])
    out_mmd = capsys.readouterr().out
    assert code_mmd == 0
    assert out_mmd.startswith("flowchart TD")

    # --model + --source local + --format dot + --detail-level expanded
    local_dir = tmp_path / "Org" / "TinyBert"
    local_dir.mkdir(parents=True)
    (local_dir / "config.json").write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")
    code_dot = cli.main(
        [
            "--root",
            str(tmp_path),
            "inspect",
            "--model",
            "Org/TinyBert",
            "--source",
            "local",
            "--format",
            "dot",
            "--detail-level",
            "expanded",
        ]
    )
    out_dot = capsys.readouterr().out
    assert code_dot == 0
    assert out_dot.startswith("digraph ModelStructure {")

    # Missing model -> exit 2 with stderr message
    missing_code = cli.main(
        ["--root", str(tmp_path), "--offline", "inspect", "--source", "local", "--model", "Org/Missing"]
    )
    missing_err = capsys.readouterr().err
    assert missing_code == 2
    assert "error:" in missing_err


def test_cli_verify_text_json_auto_config_and_errors(tmp_path, monkeypatch, capsys):
    config_file = tmp_path / "bert-config.json"
    config_file.write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")
    graph_file = tmp_path / "graph.json"
    graph_file.write_text(json.dumps({"nodes": []}), encoding="utf-8")

    seen_payloads = []

    def fake_verify(payload, settings):
        seen_payloads.append(payload)
        ok = payload.model_id != "fail"
        return VerifyResponse(
            ok=ok,
            status="passed" if ok else "failed",
            strategy="transformers-meta",
            model_id=payload.model_id,
            error=None if ok else "meta failed",
        )

    monkeypatch.setattr(cli, "verify_structure_response", fake_verify)

    # --source auto with --config promotes source to local and emits text format
    code_text = cli.main(
        [
            "verify",
            "--config",
            str(config_file),
            "--graph",
            str(graph_file),
            "--format",
            "text",
        ]
    )
    out_text = capsys.readouterr().out
    assert code_text == 0
    assert "passed\t" in out_text
    assert "strategy=transformers-meta" in out_text
    assert seen_payloads[-1].source == "local"
    assert seen_payloads[-1].config_path == str(config_file)
    assert seen_payloads[-1].msv_graph == {"nodes": []}

    # Failing verification in json format returns exit code 1
    code_fail = cli.main(
        [
            "verify",
            "--source",
            "config",
            "--config",
            str(config_file),
            "--model",
            "fail",
            "--format",
            "json",
        ]
    )
    out_fail = capsys.readouterr().out
    assert code_fail == 1
    assert json.loads(out_fail)["ok"] is False

    # Unpatched missing local model -> SourceResolutionError -> exit 2
    monkeypatch.undo()
    err_code = cli.main(
        ["--root", str(tmp_path), "--offline", "verify", "--source", "local", "--model", "Org/Missing"]
    )
    err_out = capsys.readouterr().err
    assert err_code == 2
    assert "error:" in err_out


def test_cli_dump_source_ref_default_path_and_failure_handling(tmp_path, monkeypatch, capsys):
    # Verify default output path calculation points inside repo models/<org>/<id>/source-ref.json.
    default_path = cli._default_source_ref_path("Org/DemoModel")
    assert default_path.parts[-4:] == ("models", "Org", "DemoModel", "source-ref.json")

    target_default = tmp_path / "models" / "Org" / "DemoModel" / "source-ref.json"
    monkeypatch.setattr(cli, "_default_source_ref_path", lambda model_id: target_default)

    def fake_verify_ok(payload, settings):
        return VerifyResponse(
            ok=True,
            status="passed",
            strategy="transformers-meta",
            model_id=payload.model_id,
            evidence=VerifyEvidence(
                modules=[
                    {
                        "path": "root.norm",
                        "class": "RMSNorm",
                        "params": 8,
                        "source_ref": {"framework": "transformers", "version": "5.0.0"},
                    }
                ]
            ),
        )

    monkeypatch.setattr(cli, "verify_structure_response", fake_verify_ok)
    code_ok = cli.main(["dump-source-ref", "--model", "Org/DemoModel"])
    out_ok = capsys.readouterr().out
    assert code_ok == 0
    assert target_default.exists()
    written = json.loads(target_default.read_text(encoding="utf-8"))
    assert written["transformers_version"] == "5.0.0"
    assert len(written["modules"]) == 1
    assert "wrote " in out_ok

    # Failure when verify returns ok=False or missing evidence -> exit 1
    monkeypatch.setattr(
        cli,
        "verify_structure_response",
        lambda payload, settings: VerifyResponse(
            ok=False, status="failed", strategy="transformers-meta", error="broken"
        ),
    )
    code_fail = cli.main(["dump-source-ref", "--model", "Org/DemoModel", "--out", str(tmp_path / "out.json")])
    err_fail = capsys.readouterr().err
    assert code_fail == 1
    assert "dump-source-ref failed: broken" in err_fail


def test_cli_serve_applies_settings_and_invokes_uvicorn(tmp_path, monkeypatch):
    captured: dict[str, object] = {}

    def fake_uvicorn_run(app_obj, host, port):
        captured["app"] = app_obj
        captured["host"] = host
        captured["port"] = port
        captured["settings"] = api.get_settings()

    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)

    code = cli.main(
        [
            "--root",
            str(tmp_path),
            "--endpoint",
            "https://hf-mirror.example.com/",
            "--offline",
            "--no-auto-fetch-remote-code",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "9123",
        ]
    )

    assert code == 0
    assert captured["app"] is api.app
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9123
    applied = captured["settings"]
    assert isinstance(applied, AppSettings)
    assert applied.model_root == tmp_path
    assert applied.hf_endpoint == "https://hf-mirror.example.com"
    assert applied.offline is True
    assert applied.auto_fetch_remote_code is False


def test_cli_malformed_json_and_dump_source_ref_config_contract(tmp_path, monkeypatch, capsys):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2]", encoding="utf-8")
    scalar_json = tmp_path / "scalar.json"
    scalar_json.write_text("42", encoding="utf-8")
    good_config = tmp_path / "good.json"
    good_config.write_text(json.dumps(_tiny_bert_config()), encoding="utf-8")

    # Malformed JSON and wrong root types return exit code 2 cleanly (no unhandled exception)
    for argv in (
        ["--offline", "inspect", "--source", "config", "--config", str(bad_json)],
        ["--offline", "inspect", "--source", "config", "--config", str(list_json)],
        ["--offline", "inspect", "--source", "config"],
        ["--offline", "verify", "--source", "config", "--config", str(bad_json)],
        ["--offline", "verify", "--graph", str(bad_json)],
        ["--offline", "verify", "--graph", str(scalar_json)],
        ["--offline", "dump-source-ref", "--model", "Org/Demo", "--source", "config"],
        ["--offline", "dump-source-ref", "--model", "Org/Demo", "--source", "config", "--config", str(bad_json)],
    ):
        code = cli.main(argv)
        err = capsys.readouterr().err
        assert code == 2, f"expected exit 2 for {argv}, got {code}"
        assert "error:" in err
        assert "Traceback" not in err

    # dump-source-ref --source config --config <valid> passes config_json consistently
    seen: list[object] = []

    def fake_verify(payload, settings):
        seen.append(payload)
        return VerifyResponse(
            ok=True,
            status="passed",
            strategy="transformers-meta",
            model_id=payload.model_id,
            evidence=VerifyEvidence(modules=[]),
        )

    monkeypatch.setattr(cli, "verify_structure_response", fake_verify)
    out_file = tmp_path / "source-ref.json"
    code = cli.main([
        "--offline",
        "dump-source-ref",
        "--model",
        "Org/Demo",
        "--source",
        "config",
        "--config",
        str(good_config),
        "--out",
        str(out_file),
    ])
    capsys.readouterr()
    assert code == 0
    assert out_file.exists()
    assert seen[-1].source == "config"
    assert seen[-1].config_json == _tiny_bert_config()
