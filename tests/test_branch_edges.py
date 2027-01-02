"""Targeted branch-coverage unit tests for Python edge cases."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from model_structure_viewer.resolve.local_cache import LocalModelCache
from model_structure_viewer.resolve.remote_code import RemoteCodeFetcher
from model_structure_viewer.resolve.resolver import ModelSourceResolver
from model_structure_viewer.settings import AppSettings
from model_structure_viewer.structure.fold import (
    _class_label,
    _match_group_separator_pattern,
    collapse,
)
from model_structure_viewer.structure.recovery import (
    MetaRecoveryError,
    _compose_normalizers,
    _compose_runtime_patches,
    _recover_with_runtime_compat,
)
from model_structure_viewer.structure.repair.strategies.minimax_config_adapter import (
    MiniMaxConfigNormalizer,
)
from model_structure_viewer.structure.semantics import display_name
from model_structure_viewer.structure.summary import extract_summary
from model_structure_viewer.structure_cache import StructureByteCache
from model_structure_viewer.errors import (
    IntrospectionError,
    NotFoundError,
)
from model_structure_viewer.schemas import (
    ModelStructure,
    StructureGraph,
    StructureGraphNode,
)


def _node(nid: str, name: str, *, ntype: str = "layer", parent: str | None = "root", repeat: int | None = None, cls: str | None = None) -> StructureGraphNode:
    attrs = {"class": cls} if cls else {}
    return StructureGraphNode(
        id=nid,
        canonical_id=nid,
        name=name,
        type=ntype,
        parent_id=parent,
        repeat=repeat,
        attributes=attrs,
    )


def test_fold_edge_branches():
    # Empty child list & pattern breaks on mismatched repeat / signature / separator
    root = _node("root", "Root", ntype="model", parent=None)
    empty = StructureGraph(root_id="root", nodes=[root], edges=[])
    folded_empty = collapse(empty)
    assert len(folded_empty.nodes) == 1

    # _class_label without attributes.class falls back to node.name
    plain = _node("plain", "PlainLayer", cls=None)
    assert _class_label(plain) == "PlainLayer"

    # _find_pattern_end branches: repeat mismatch, group sig mismatch, separator mismatch
    n0 = _node("g0", "L0", ntype="layer-group", repeat=2, cls="A")
    sep1 = _node("s1", "Sep1", ntype="layer", cls="S1")
    n1_bad_repeat = _node("g1", "L1", ntype="layer-group", repeat=3, cls="A")
    n1_bad_sig = _node("g2", "L2", ntype="layer-group", repeat=2, cls="B")
    n1_ok = _node("g3", "L3", ntype="layer-group", repeat=2, cls="A")
    sep2_bad = _node("s2", "Sep2", ntype="layer", cls="S2")
    n2_ok = _node("g4", "L4", ntype="layer-group", repeat=2, cls="A")

    nodes_map = {n.id: n for n in (n0, sep1, n1_bad_repeat, n1_bad_sig, n1_ok, sep2_bad, n2_ok)}
    sig = lambda nid: (nodes_map[nid].type, nodes_map[nid].attributes.get("class"), nodes_map[nid].repeat)

    assert _match_group_separator_pattern(["g0", "s1", "g1"], 0, sig, nodes_map) is None
    assert _match_group_separator_pattern(["g0", "s1", "g2"], 0, sig, nodes_map) is None
    # Pattern matches once (g0, s1, g3), then breaks on sep2_bad before g4 -> returns index - 2 (1)
    assert _match_group_separator_pattern(["g0", "s1", "g3", "s2", "g4"], 0, sig, nodes_map) == 1


def test_local_cache_listing_edge_branches(tmp_path: Path):
    # Hidden directory, non-model config, root-level config.json, invalid JSON, and remote snapshot edge cases
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    (tmp_path / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    bad_dir = tmp_path / "org" / "bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text("{not-json", encoding="utf-8")
    non_model = tmp_path / "org" / "plain"
    non_model.mkdir(parents=True)
    (non_model / "config.json").write_text('{"hello":"world"}', encoding="utf-8")

    # Remote snapshots: invalid json ref, non-string fields, excluded model_id, missing snapshot config
    refs_dir = tmp_path / ".msv-cache" / "m1" / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "bad.json").write_text("{bad", encoding="utf-8")
    (refs_dir / "non_str.json").write_text('{"model_id": 123, "snapshot_id": null}', encoding="utf-8")
    (refs_dir / "missing_snap.json").write_text('{"model_id": "org/missing", "snapshot_id": "s1"}', encoding="utf-8")

    cache = LocalModelCache(tmp_path)
    entries = cache.list_local_models()
    assert entries == []


def test_remote_code_fetcher_skips_weight_and_non_metadata_files(tmp_path: Path):
    class FakeHF:
        def list_tree(self, model_id: str, revision: str) -> list[dict[str, str]]:
            return [{"path": f} for f in ["config.json", "README.md", "model.safetensors", "modeling_custom.py", "helper_custom.bin"]]

        def download_text(self, model_id: str, filename: str, revision: str) -> str:
            return "# code\n"

    fetcher = RemoteCodeFetcher(FakeHF())
    # Pre-create modeling_custom.py to hit target.exists() skip branch
    (tmp_path / "modeling_custom.py").write_text("# existing\n", encoding="utf-8")
    res = fetcher.ensure_remote_code(
        model_id="org/m",
        revision="main",
        config={"auto_map": {"AutoModel": "modeling_custom.CustomModel"}},
        local_dir=tmp_path,
    )
    assert res["fetched"] == []
    assert res["errors"] == []


def test_resolver_offline_not_found(tmp_path: Path):
    settings = AppSettings(
        model_root=tmp_path,
        hf_endpoint="https://huggingface.co",
        cache_policy="offline",
    )
    resolver = ModelSourceResolver(settings)
    with pytest.raises(NotFoundError):
        resolver.resolve(model_id="org/nonexistent-model", cache_policy="offline")


def test_recovery_compose_and_retry_exhaustion():
    from model_structure_viewer.structure.repair.compat import (
        AttentionImplementationNormalizer,
        KimiRemoteCodeCompatPatch,
        KimiTieWeightsCompatPatch,
    )

    assert _compose_runtime_patches(None, None) is None
    assert _compose_normalizers(None, None) is None
    assert _compose_runtime_patches(KimiTieWeightsCompatPatch(), KimiRemoteCodeCompatPatch()) is not None
    assert _compose_normalizers(AttentionImplementationNormalizer("sdpa"), AttentionImplementationNormalizer("eager")) is not None

    # _recover_with_runtime_compat raises MetaRecoveryError when an adapter matches then retry fails with non-matching error
    from unittest.mock import patch

    err = IntrospectionError("FlashAttention2 has been toggled on, but it cannot be used due to the following error: flash_attn is not installed")
    with patch(
        "model_structure_viewer.structure.recovery._invoke_meta_builder",
        side_effect=IntrospectionError("unrelated terminal failure"),
    ):
        with pytest.raises(MetaRecoveryError):
            _recover_with_runtime_compat(
                {"model_type": "test"},
                source={"kind": "inline"},
                local_dir=None,
                error=err,
                diagnostics={},
                recovery_prefix=None,
            )


def test_minimax_normalizer_already_populated_and_semantics_summary_and_cache_recheck(monkeypatch):
    # Already-populated attributes on vision_config and text_config exercise the False branches
    vision = SimpleNamespace(
        depth=2,
        rope_parameters={"rope_theta": 10000},
        rope_theta=10000,
        spatial_merge_size=2,
    )
    text = SimpleNamespace(
        pad_token_id=0,
        attention_dropout=0.1,
        layer_types=["full"],
        mlp_layer_types=["moe"],
        sparse_field=1,
        rope_parameters={"rope_theta": 10000},
        hidden_size=128,
    )
    hf_cfg = SimpleNamespace(vision_config=vision, text_config=text, merged_hidden_size=256)
    norm = MiniMaxConfigNormalizer(
        temporal_patch_size=2,
        spatial_merge_size=2,
        layer_types=["full"],
        mlp_layer_types=["moe"],
        sparse_index_fields={"sparse_field": 1},
        text_rope_parameters={"rope_theta": 10000},
    )
    norm.normalize(hf_cfg)
    assert hf_cfg.merged_hidden_size == 256

    # display_name with punctuation-only attr falls back to class_name
    class DemoMod:
        pass

    assert display_name("___", DemoMod()) == "DemoMod"

    # extract_summary with non-dict text_config
    summary = extract_summary({"model_type": "demo", "text_config": "invalid"}, confidence="high")
    assert summary["model_type"] == "demo"

    # StructureByteCache.put re-checking max_bytes inside lock (disabled after initial check)
    cache = StructureByteCache()
    calls = {"n": 0}

    def fake_limit():
        calls["n"] += 1
        return 10 if calls["n"] == 1 else 0

    monkeypatch.setattr("model_structure_viewer.structure_cache.structure_cache_size", fake_limit)
    struct = ModelStructure(
        title="t",
        source={"kind": "inline"},
        summary={},
        graph=StructureGraph(root_id="root", nodes=[_node("root", "Root", ntype="model", parent=None)], edges=[]),
    )
    cache.put_entry("k1", struct)
    assert "k1" not in cache.entries
