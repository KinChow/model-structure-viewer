import json
from pathlib import Path

from model_structure_viewer.verification.compare_structure import (
    canonical_reconciliation_path,
    diff_module_evidence,
)

# fixture 是生产规则输入，随包分发（verification/fixtures/）；tests 只是消费者。
_FIXTURE = Path(__file__).parent.parent / "src" / "model_structure_viewer" / "verification" / "fixtures" / "canonical_path_contract.json"


def _backend_modules():
    """合成 evidence（transformers_verify.extract_evidence_modules 的产物形态）。"""
    return [
        {
            "path": "root.model.layers.0.self_attn.q_proj",
            "class": "Linear",
            "params": 4194304,
            "weight_shapes": {"weight": [4096, 1024]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        },
        {
            "path": "root.model.layers.0.self_attn.k_proj",
            "class": "Linear",
            "params": 524288,
            "weight_shapes": {"weight": [512, 1024]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        },
        {
            "path": "root.model.layers.0.mlp.down_proj",
            "class": "Linear",
            "params": 3670016,
            "weight_shapes": {"weight": [1024, 3584]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        },
        {
            "path": "root.model.norm",
            "class": "Qwen3RMSNorm",
            "params": 1024,
            "weight_shapes": {"weight": [1024]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        },
    ]


def _msv_graph():
    """合成前端 Graph（整体形态 {"nodes": [...]}），覆盖三分类各一例。"""
    return {
        "nodes": [
            # 全匹配：path 命中 + class 一致 + weight_shapes 正维一致
            # params 走 weightMatrices 声明（catalog 节点通常无 params）
            {
                "id": "root.0",
                "canonical_id": "layers.0.self_attn.q_proj",
                "type": "operator",
                "attributes": {"class": "Linear", "operator_id": "linear", "weightMatrices": [{"class": "tp", "out": 4096, "in": 1024}]},
                "weight_shapes": {"weight": [4096, 1024]},
            },
            # class mismatch：path 命中但 class/operator_id 都对不上
            # 声明元素 1024×3584 = 后端 params 3670016，params 一致、只报 class
            {
                "id": "root.1",
                "canonical_id": "layers.0.mlp.down_proj",
                "type": "operator",
                "attributes": {"class": "Conv1d", "operator_id": "conv1d", "weightMatrices": [{"class": "tp", "out": 1024, "in": 3584}]},
                "weight_shapes": {"weight": [1024, 3584]},
            },
            # shape mismatch：path/class 命中但正维分歧（4096 vs 2048）
            {
                "id": "root.2",
                "canonical_id": "layers.0.self_attn.k_proj",
                "type": "operator",
                "attributes": {"class": "Linear", "operator_id": "linear", "weightMatrices": [{"class": "tp", "out": 512, "in": 2048}]},
                "weight_shapes": {"weight": [512, 2048]},
            },
            # only_msv：后端无（P0-2：须带声明才参与对账；且不得命中
            # known_divergences——^lm_head 是 tied 专属登记，这里用假想模块）
            {"id": "root.3", "canonical_id": "layers.custom_head", "type": "output", "attributes": {"class": "Linear", "weightMatrices": [{"class": "tp", "out": 1, "in": 1}]}},
        ]
    }


def test_diff_module_evidence_classifies_three_way():
    diff = diff_module_evidence(transformers_modules=_backend_modules(), msv_graph=_msv_graph())

    assert diff["only_transformers"] == ["norm"]
    assert diff["only_msv"] == ["layers.custom_head"]
    kinds = {(entry["path"], entry["kind"]) for entry in diff["mismatches"]}
    assert ("layers.mlp.down_proj", "class") in kinds
    assert ("layers.self_attn.k_proj", "shape") in kinds
    # k_proj 声明 in=2048 对不上后端 1024，params 也会报——params 专项见下测。
    assert {kind for _, kind in kinds} <= {"class", "shape", "params"}
    shape_entry = next(entry for entry in diff["mismatches"] if entry["kind"] == "shape")
    assert shape_entry["transformers"] == {"weight": [512, 1024]}
    assert shape_entry["msv"] == {"weight": [512, 2048]}


def test_diff_module_evidence_clean_match_reports_empty_buckets():
    msv_graph = {
        "nodes": [
            {
                "id": "root.0",
                "canonical_id": "layers.0.self_attn.q_proj",
                "attributes": {"class": "Linear"},
                "weight_shapes": {"weight": [4096, 1024]},
            },
            # 后缀容忍：前端通用标签是后端专有类名的尾部
            {"id": "root.1", "canonical_id": "norm", "attributes": {"class": "RMSNorm"}},
        ]
    }

    diff = diff_module_evidence(
        transformers_modules=[_backend_modules()[0], _backend_modules()[3]],
        msv_graph=msv_graph,
    )

    assert diff["only_transformers"] == []
    assert diff["only_msv"] == []
    assert diff["mismatches"] == []


def test_diff_module_evidence_skips_placeholder_dims_and_missing_shapes():
    modules = [
        {
            "path": "root.model.layers.0.self_attn.q_proj",
            "class": "Linear",
            "params": None,
            "weight_shapes": {"weight": [4096, 1024]},
            "dtype": None,
            "value_source": "introspect",
            "repeat": None,
        }
    ]
    # -1 占位维不参与比较；weight_shapes 缺失的节点整段跳过 shape 检查
    msv_graph = {
        "nodes": [
            {
                "id": "root.0",
                "canonical_id": "layers.0.self_attn.q_proj",
                "attributes": {"class": "Linear"},
                "weight_shapes": {"weight": [4096, -1]},
            },
            {"id": "root.1", "canonical_id": "layers.0.self_attn.o_proj", "attributes": {"class": "Linear"}},
        ]
    }

    diff = diff_module_evidence(transformers_modules=modules, msv_graph=msv_graph)

    assert diff["mismatches"] == []
    assert diff["only_msv"] == ["layers.self_attn.o_proj"]
    assert diff["only_transformers"] == []


def test_diff_module_evidence_params_from_weight_matrices():
    """catalog 节点无 params 时，用 weightMatrices 声明对 named_parameters.numel。"""
    modules = [
        {
            "path": "root.model.layers.0.self_attn.q_proj",
            "class": "Linear",
            "params": 4096 * 1024,
            "weight_shapes": {"weight": [4096, 1024]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        }
    ]
    matching = {
        "nodes": [
            {
                "id": "root.0",
                "canonical_id": "layers.0.self_attn.q_proj",
                "type": "operator",
                "attributes": {
                    "class": "Linear",
                    "operator_id": "linear",
                    "weightMatrices": [{"class": "tp", "out": 4096, "in": 1024}],
                },
            }
        ]
    }
    assert diff_module_evidence(transformers_modules=modules, msv_graph=matching)["mismatches"] == []

    mismatched = {
        "nodes": [
            {
                "id": "root.0",
                "canonical_id": "layers.0.self_attn.q_proj",
                "type": "operator",
                "attributes": {
                    "class": "Linear",
                    "operator_id": "linear",
                    "weightMatrices": [{"class": "tp", "out": 2048, "in": 1024}],
                },
            }
        ]
    }
    diff = diff_module_evidence(transformers_modules=modules, msv_graph=mismatched)
    assert {(entry["path"], entry["kind"]) for entry in diff["mismatches"]} == {
        ("layers.self_attn.q_proj", "params"),
    }
    entry = diff["mismatches"][0]
    assert entry["transformers"] == 4096 * 1024
    assert entry["msv"] == 2048 * 1024


def test_diff_module_evidence_params_skips_shared_and_null():
    """tied lm_head 的 shared 组不计入本节点 numel；两侧缺数不伪造。"""
    modules = [
        {
            "path": "root.lm_head",
            "class": "Linear",
            "params": 151936 * 1024,
            "weight_shapes": {"weight": [151936, 1024]},
            "dtype": "BF16",
            "value_source": "introspect",
            "repeat": None,
        }
    ]
    tied = {
        "nodes": [
            {
                "id": "root.lm_head",
                "canonical_id": "lm_head",
                "type": "operator",
                "attributes": {
                    "class": "Linear",
                    "operator_id": "linear",
                    "weightMatrices": [{"class": "vocab", "out": 151936, "in": 1024, "shared": True}],
                },
            }
        ]
    }
    # shared 组跳过 → 前端声明 0，不报 params mismatch（tied 已在 known_divergences）
    assert not any(entry["kind"] == "params" for entry in diff_module_evidence(
        transformers_modules=modules, msv_graph=tied,
    )["mismatches"])

    no_decl = {
        "nodes": [
            {
                "id": "root.lm_head",
                "canonical_id": "lm_head",
                "type": "module",
                "attributes": {"class": "Linear"},
            }
        ]
    }
    assert not any(entry["kind"] == "params" for entry in diff_module_evidence(
        transformers_modules=modules, msv_graph=no_decl,
    )["mismatches"])


def test_canonical_reconciliation_path_folds_wrappers_and_instances():
    assert canonical_reconciliation_path("root.model.layers.0.self_attn.q_proj") == "layers.self_attn.q_proj"
    assert canonical_reconciliation_path("model.language_model.embed_tokens") == "embed_tokens"
    assert canonical_reconciliation_path("root.visual.blocks.0.group0") == "visual.blocks"
    assert canonical_reconciliation_path("root.language_model.layers.0.group0.pattern0") == "layers"
    # 整树节点折叠为空键——调用方据空键排除出 diff
    assert canonical_reconciliation_path("root") == ""
    assert canonical_reconciliation_path("model") == ""


def test_canonical_path_contract_fixture_pairs_reconcile():
    contract = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert contract["pairs"], "契约样例不能为空"
    for pair in contract["pairs"]:
        backend_key = canonical_reconciliation_path(pair["backend"])
        frontend_key = canonical_reconciliation_path(pair["frontend"])
        assert backend_key == frontend_key, (
            f"{pair['backend']} <-> {pair['frontend']}: {backend_key!r} != {frontend_key!r}"
        )
        assert backend_key, f"契约样例不应折叠到空键: {pair['backend']}"


def test_missing_reconciliation_rules_raise_explicit_error(tmp_path, monkeypatch):
    import pytest

    from model_structure_viewer.verification import compare_structure

    monkeypatch.setattr(compare_structure, "files", lambda package: tmp_path)
    with pytest.raises(compare_structure.ReconciliationRulesError, match="packaged reconciliation rules"):
        compare_structure.load_reconciliation_rules()

    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "canonical_path_contract.json").write_text(
        json.dumps({"reconciliation_rules": {}}),
        encoding="utf-8",
    )
    with pytest.raises(compare_structure.ReconciliationRulesError, match="missing or invalid"):
        compare_structure.load_reconciliation_rules()


def test_diff_module_evidence_handles_renaming_folding_divergences_disjoint_shapes_and_edge_inputs():
    rules = {
        "renaming": [{"backend": "old_proj", "frontend": "new_proj"}],
        "fold_frontend_suffixes": ["rmsnorm"],
        "known_divergences": [
            {"pattern": r"^ignored_backend$", "reason": "expected", "apply_to": ["only_transformers"]},
            {"pattern": r"^ignored_frontend$", "reason": "expected", "apply_to": ["only_msv"]},
            {"pattern": r"^mismatch_ignored$", "reason": "expected", "apply_to": ["mismatches"]},
        ],
    }
    backend = [
        {"path": "root", "class": "Model"},
        {"path": "root.model.old_proj", "class": "Linear", "params": 16, "weight_shapes": {"weight": [4, 4]}},
        {"path": "root.model.norm", "class": "QwenRMSNorm", "params": 4, "weight_shapes": {"weight": [4]}},
        {"path": "root.model.ignored_backend", "class": "Linear"},
        {"path": "root.model.mismatch_ignored", "class": "Linear", "params": 16, "weight_shapes": {"weight": [4, 4]}},
        {"path": "root.model.disjoint", "class": "Linear", "params": 16, "weight_shapes": {"w_a": [4, 4]}},
        {"path": "root.model.rank_diff", "class": "Linear", "params": 16, "weight_shapes": {"weight": [4, 4]}},
        {"path": "root.model.nonlist", "class": "ModuleList", "params": None, "weight_shapes": {"weight": "opaque"}},
    ]
    # Bare list form of msv_graph
    msv_nodes = [
        {"id": "root", "canonical_id": "model", "type": "model"},
        {"id": "root.0", "canonical_id": "new_proj", "type": "operator", "params": 16, "attributes": {"class": "Linear", "weightMatrices": [{"out": 4, "in": 4}]}, "weight_shapes": {"weight": [4, 4]}},
        {"id": "root.1", "canonical_id": "norm.rmsnorm", "type": "operator", "attributes": {"class": "RMSNorm", "weightMatrices": [{"out": 4, "in": 1}]}, "weight_shapes": {"weight": [4]}},
        {"id": "root.2", "canonical_id": "pure_op", "type": "operator", "attributes": {"class": "Softmax"}},
        {"id": "root.3", "canonical_id": "ignored_frontend", "type": "module", "attributes": {"class": "Linear"}},
        {"id": "root.4", "canonical_id": "mismatch_ignored", "type": "operator", "attributes": {"class": "Conv1d", "weightMatrices": [{"out": 4, "in": 4}]}, "weight_shapes": {"weight": [4, 4]}},
        {"id": "root.5", "canonical_id": "disjoint", "type": "operator", "attributes": {"class": "Linear", "weightMatrices": [{"out": 4, "in": 4}]}, "weight_shapes": {"w_b": [4, 4]}},
        {"id": "root.6", "canonical_id": "rank_diff", "type": "operator", "attributes": {"class": "Linear", "weightMatrices": [{"out": 4, "in": 4}]}, "weight_shapes": {"weight": [4, 4, 1]}},
        {"id": "root.7", "canonical_id": "nonlist", "type": "module", "attributes": {"class": "CustomContainer"}, "weight_shapes": {"weight": [4, 4]}},
    ]

    diff = diff_module_evidence(transformers_modules=backend, msv_graph=msv_nodes, rules=rules)
    assert diff["only_transformers"] == []
    assert diff["only_msv"] == []
    assert diff["classified"]["renaming"] == 1
    assert diff["classified"]["nonparam_drop"] == 1
    assert diff["classified"]["fold_frontend_suffixes"] == 1
    assert diff["classified"]["known_divergences"] == 3

    mismatch_by_path = {(m["path"], m["kind"]): m for m in diff["mismatches"]}
    assert ("disjoint", "shape") in mismatch_by_path
    assert ("rank_diff", "shape") in mismatch_by_path
    # Generic container ModuleList & non-list weight_shapes produce no mismatch
    assert all(m["path"] != "nonlist" for m in diff["mismatches"])

    # Invalid msv_graph type falls back to empty node list cleanly
    empty_diff = diff_module_evidence(transformers_modules=[], msv_graph="not-a-graph")
    assert empty_diff["only_msv"] == []
