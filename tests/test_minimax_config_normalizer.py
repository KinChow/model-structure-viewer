from types import SimpleNamespace

from model_structure_viewer.structure.repair.strategies.minimax_config_adapter import (
    MiniMaxConfigNormalizer,
    MiniMaxM2ConfigNormalizer,
)


def test_minimax_m2_config_normalizer_sets_root_rope_parameters():
    config = SimpleNamespace()
    normalizer = MiniMaxM2ConfigNormalizer({"rope_type": "default", "rope_theta": 5000000})

    diagnostics = normalizer.normalize(config)

    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 5000000}
    assert diagnostics["config_normalizer"] == "minimax_m2_config_normalizer"
    assert diagnostics["normalized_fields"] == ["rope_parameters"]
    assert diagnostics["normalized_targets"] == ["root.rope_parameters"]


def test_minimax_m2_config_normalizer_does_not_overwrite_existing_rope_parameters():
    config = SimpleNamespace(rope_parameters={"rope_type": "yarn"})
    normalizer = MiniMaxM2ConfigNormalizer({"rope_type": "default", "rope_theta": 5000000})

    diagnostics = normalizer.normalize(config)

    assert config.rope_parameters == {"rope_type": "yarn"}
    assert diagnostics["normalized_targets"] == []


def test_minimax_config_normalizer_sets_missing_top_level_temporal_patch_size():
    config = SimpleNamespace(vision_config=SimpleNamespace())
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert config.temporal_patch_size == 2
    assert diagnostics["config_normalizer"] == "minimax_config_normalizer"
    assert diagnostics["normalized_fields"] == ["temporal_patch_size"]
    assert "root" in diagnostics["normalized_targets"]


def test_minimax_config_normalizer_sets_missing_vision_temporal_patch_size():
    vision_config = SimpleNamespace()
    config = SimpleNamespace(vision_config=vision_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert vision_config.temporal_patch_size == 2
    assert "vision_config" in diagnostics["normalized_targets"]


def test_minimax_config_normalizer_does_not_overwrite_existing_values():
    vision_config = SimpleNamespace(temporal_patch_size=8)
    config = SimpleNamespace(temporal_patch_size=4, vision_config=vision_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert config.temporal_patch_size == 4
    assert vision_config.temporal_patch_size == 8
    assert diagnostics["normalized_targets"] == []


def test_minimax_config_normalizer_sets_missing_vision_rope_parameters():
    vision_config = SimpleNamespace(rope_theta=10000.0)
    config = SimpleNamespace(vision_config=vision_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2, spatial_merge_size=2)

    diagnostics = normalizer.normalize(config)

    assert vision_config.rope_parameters == {"rope_theta": 10000.0}
    assert "vision_config.rope_parameters" in diagnostics["normalized_targets"]
    assert "rope_parameters" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_vision_spatial_merge_size():
    vision_config = SimpleNamespace()
    config = SimpleNamespace(vision_config=vision_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2, spatial_merge_size=2)

    diagnostics = normalizer.normalize(config)

    assert vision_config.spatial_merge_size == 2
    assert "vision_config.spatial_merge_size" in diagnostics["normalized_targets"]
    assert "spatial_merge_size" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_merged_hidden_size():
    text_config = SimpleNamespace(hidden_size=6144)
    vision_config = SimpleNamespace(spatial_merge_size=2)
    config = SimpleNamespace(text_config=text_config, vision_config=vision_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2, spatial_merge_size=2)

    diagnostics = normalizer.normalize(config)

    assert config.merged_hidden_size == 24576
    assert "root.merged_hidden_size" in diagnostics["normalized_targets"]
    assert "merged_hidden_size" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_text_pad_token_id_default():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert text_config.pad_token_id is None
    assert "text_config.pad_token_id" in diagnostics["normalized_targets"]
    assert "pad_token_id" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_text_attention_dropout_default():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert text_config.attention_dropout == 0.0
    assert "text_config.attention_dropout" in diagnostics["normalized_targets"]
    assert "attention_dropout" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_text_layer_types():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(
        temporal_patch_size=2,
        layer_types=["full_attention", "minimax_m3_sparse"],
    )

    diagnostics = normalizer.normalize(config)

    assert text_config.layer_types == ["full_attention", "minimax_m3_sparse"]
    assert "text_config.layer_types" in diagnostics["normalized_targets"]
    assert "layer_types" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_text_mlp_layer_types():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(
        temporal_patch_size=2,
        mlp_layer_types=["dense", "sparse"],
    )

    diagnostics = normalizer.normalize(config)

    assert text_config.mlp_layer_types == ["dense", "sparse"]
    assert "text_config.mlp_layer_types" in diagnostics["normalized_targets"]
    assert "mlp_layer_types" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_sparse_index_fields():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(
        temporal_patch_size=2,
        sparse_index_fields={
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_block_size": 128,
            "index_topk_blocks": 16,
            "index_local_blocks": 1,
        },
    )

    diagnostics = normalizer.normalize(config)

    assert text_config.index_n_heads == 4
    assert text_config.index_head_dim == 128
    assert text_config.index_block_size == 128
    assert text_config.index_topk_blocks == 16
    assert text_config.index_local_blocks == 1
    assert "text_config.index_head_dim" in diagnostics["normalized_targets"]
    assert "index_head_dim" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_sets_missing_text_rope_parameters():
    text_config = SimpleNamespace()
    config = SimpleNamespace(text_config=text_config)
    normalizer = MiniMaxConfigNormalizer(
        temporal_patch_size=2,
        text_rope_parameters={
            "rope_type": "default",
            "rope_theta": 5000000,
            "partial_rotary_factor": 0.5,
        },
    )

    diagnostics = normalizer.normalize(config)

    assert text_config.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 5000000,
        "partial_rotary_factor": 0.5,
    }
    assert "text_config.rope_parameters" in diagnostics["normalized_targets"]
    assert "rope_parameters" in diagnostics["normalized_fields"]


def test_minimax_config_normalizer_handles_missing_vision_config():
    config = SimpleNamespace()
    normalizer = MiniMaxConfigNormalizer(temporal_patch_size=2)

    diagnostics = normalizer.normalize(config)

    assert config.temporal_patch_size == 2
    assert diagnostics["normalized_targets"] == ["root"]


def test_minimax_config_adapter_strategy_matches_and_applies_m2_and_m3_paths():
    from model_structure_viewer.structure.repair.context import RepairContext
    from model_structure_viewer.structure.repair.errors import IntrospectionFailureKind
    from model_structure_viewer.structure.repair.strategies.minimax_config_adapter import (
        MiniMaxConfigAdapterStrategy,
        _derive_layer_types,
        _derive_mlp_layer_types,
        _derive_root_rope_parameters,
        _derive_sparse_index_fields,
        _derive_text_rope_parameters,
    )

    strategy = MiniMaxConfigAdapterStrategy()

    # Non-matching failure kind, non-minimax, and unrelated error
    assert not strategy.matches(RepairContext(
        config={"model_type": "minimax_m2"},
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.UNKNOWN,
        original_error="rope_parameters",
    ))
    assert not strategy.matches(RepairContext(
        config={"model_type": "qwen3"},
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="rope_parameters",
    ))
    assert not strategy.matches(RepairContext(
        config={"model_type": "minimax_m3"},
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="other_field",
    ))

    # MiniMax-M2 rope_parameters derivation (success + skipped)
    m2_ctx = RepairContext(
        config={"model_type": "minimax_m2", "rope_theta": 5000000, "partial_rotary_factor": 0.5},
        source={"model_id": "MiniMaxAI/MiniMax-M2.7"},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="has no attribute 'rope_parameters'",
    )
    assert strategy.matches(m2_ctx)
    m2_res = strategy.apply(m2_ctx)
    assert m2_res.diagnostics["repair_status"] == "prepared"
    assert m2_res.config["rope_parameters"] == {
        "rope_type": "default",
        "rope_theta": 5000000,
        "partial_rotary_factor": 0.5,
    }

    m2_skip = strategy.apply(RepairContext(
        config={"model_type": "minimax_m2"},
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="rope_parameters",
    ))
    assert m2_skip.diagnostics["repair_status"] == "skipped"
    assert m2_skip.diagnostics["reason"] == "rope_parameters_not_derived"

    # MiniMax-M3 temporal_patch_size derivation (success + skipped)
    m3_skip = strategy.apply(RepairContext(
        config={"model_type": "minimax_m3"},
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="temporal_patch_size",
    ))
    assert m3_skip.diagnostics["repair_status"] == "skipped"
    assert m3_skip.diagnostics["reason"] == "temporal_patch_size_not_found"

    m3_cfg = {
        "model_type": "minimax_m3",
        "vision_config": {"temporal_patch_size": 2, "spatial_merge_size": 2},
        "text_config": {
            "num_hidden_layers": 2,
            "rope_theta": 1000000,
            "partial_rotary_factor": 0.25,
            "moe_layer_freq": [0, 1],
            "sparse_attention_config": {
                "sparse_attention_freq": [0, 1],
                "sparse_num_index_heads": 4,
                "sparse_index_dim": 64,
                "sparse_block_size": 128,
                "sparse_topk_blocks": 8,
                "sparse_local_block": 1,
            },
        },
    }
    m3_res = strategy.apply(RepairContext(
        config=m3_cfg,
        source={},
        local_dir=None,
        failure_kind=IntrospectionFailureKind.CONFIG_FIELD_MISSING,
        original_error="temporal_patch_size",
    ))
    assert m3_res.diagnostics["repair_status"] == "prepared"
    assert m3_res.config["temporal_patch_size"] == 2

    # Helper branches: explicit overrides, fallback num_hidden_layers, and missing dicts
    assert _derive_root_rope_parameters({"rope_parameters": {"rope_type": "yarn"}}) == {"rope_type": "yarn"}
    assert _derive_layer_types({}) is None
    assert _derive_layer_types({"text_config": {"layer_types": ["full_attention"]}}) == ["full_attention"]
    assert _derive_layer_types({"text_config": {"num_hidden_layers": 2}}) == ["full_attention", "full_attention"]
    assert _derive_layer_types({"text_config": {}}) is None
    assert _derive_mlp_layer_types({}) is None
    assert _derive_mlp_layer_types({"text_config": {"mlp_layer_types": ["dense"]}}) == ["dense"]
    assert _derive_mlp_layer_types({"text_config": {"num_hidden_layers": 2}}) == ["sparse", "sparse"]
    assert _derive_mlp_layer_types({"text_config": {}}) is None
    assert _derive_sparse_index_fields({}) == {}
    assert _derive_sparse_index_fields({"text_config": {}}) == {}
    assert _derive_text_rope_parameters({}) is None
    assert _derive_text_rope_parameters({"text_config": {"rope_parameters": {"rope_type": "linear"}}}) == {"rope_type": "linear"}
    assert _derive_text_rope_parameters({"text_config": {}}) is None
