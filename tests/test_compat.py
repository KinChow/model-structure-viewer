from __future__ import annotations

from types import SimpleNamespace

import pytest

from model_structure_viewer.structure.repair.compat import (
    AttentionImplementationNormalizer,
    CompositeConfigNormalizer,
    CompositeRuntimePatch,
    KimiRemoteCodeCompatPatch,
    KimiTieWeightsCompatPatch,
    is_flash_attention2_unavailable,
    is_kimi_output_recorder_import_error,
    is_kimi_tie_weights_signature_error,
)


def test_compat_error_predicates():
    assert is_flash_attention2_unavailable(RuntimeError("FlashAttention2 is not installed"))
    assert is_flash_attention2_unavailable(RuntimeError("flash_attention_2 does not support CPU"))
    assert not is_flash_attention2_unavailable(RuntimeError("unrelated error"))

    assert is_kimi_tie_weights_signature_error(
        TypeError("KimiK3ForConditionalGeneration.tie_weights() got an unexpected keyword argument 'recompute_mapping'")
    )
    assert not is_kimi_tie_weights_signature_error(TypeError("OtherModel.tie_weights() failed"))

    assert is_kimi_output_recorder_import_error(
        ImportError("cannot import name 'OutputRecorder' from 'transformers.utils.generic'")
    )
    assert not is_kimi_output_recorder_import_error(ImportError("cannot import name 'Foo'"))


def test_kimi_remote_code_compat_patch_bridges_and_restores_output_recorder(monkeypatch):
    import transformers.modeling_utils as modeling_utils
    import transformers.utils.generic as generic_utils

    sentinel = object()
    monkeypatch.setattr(modeling_utils, "OutputRecorder", sentinel, raising=False)
    monkeypatch.delattr(generic_utils, "OutputRecorder", raising=False)

    with KimiRemoteCodeCompatPatch().activate():
        assert getattr(generic_utils, "OutputRecorder") is sentinel
    assert not hasattr(generic_utils, "OutputRecorder")

    # Already present: leave untouched on exit
    existing = object()
    monkeypatch.setattr(generic_utils, "OutputRecorder", existing, raising=False)
    with KimiRemoteCodeCompatPatch().activate():
        assert generic_utils.OutputRecorder is existing
    assert generic_utils.OutputRecorder is existing

    # Missing in both modules raises clear RuntimeError
    monkeypatch.delattr(generic_utils, "OutputRecorder", raising=False)
    monkeypatch.delattr(modeling_utils, "OutputRecorder", raising=False)
    with pytest.raises(RuntimeError, match="does not expose OutputRecorder"):
        with KimiRemoteCodeCompatPatch().activate():
            pass


def test_kimi_tie_weights_compat_patch_handles_kimi_and_reraises_non_kimi(monkeypatch):
    import transformers.modeling_utils as modeling_utils

    class FakePreTrainedModel:
        def init_weights(self):
            raise TypeError(
                "KimiK3ForConditionalGeneration.tie_weights() got an unexpected keyword argument 'recompute_mapping'"
            )

    monkeypatch.setattr(modeling_utils, "PreTrainedModel", FakePreTrainedModel)

    class KimiK3ForConditionalGeneration(FakePreTrainedModel):
        def __init__(self):
            self.tied = False

        def tie_weights(self):
            self.tied = True
            return "tied"

    class OtherModel(FakePreTrainedModel):
        def tie_weights(self):
            return "should-not-run"

    original = FakePreTrainedModel.init_weights
    with KimiTieWeightsCompatPatch().activate():
        kimi = KimiK3ForConditionalGeneration()
        assert FakePreTrainedModel.init_weights(kimi) == "tied"
        assert kimi.tied is True

        # Non-Kimi class with the same error message still re-raises
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            FakePreTrainedModel.init_weights(OtherModel())
    assert FakePreTrainedModel.init_weights is original

    # Unrelated TypeError inside original init_weights re-raises
    class FakeOtherErrorModel:
        def init_weights(self):
            raise TypeError("completely unrelated")

    monkeypatch.setattr(modeling_utils, "PreTrainedModel", FakeOtherErrorModel)
    with KimiTieWeightsCompatPatch().activate():
        with pytest.raises(TypeError, match="completely unrelated"):
            FakeOtherErrorModel.init_weights(KimiK3ForConditionalGeneration())


def test_composite_runtime_patch_activates_and_exits_children():
    events: list[str] = []

    class DummyPatch:
        def __init__(self, label: str):
            self.name = label

        def activate(self):
            label = self.name

            class _Ctx:
                def __enter__(self):
                    events.append(f"enter:{label}")

                def __exit__(self, *args):
                    events.append(f"exit:{label}")
                    return False

            return _Ctx()

    composite = CompositeRuntimePatch(DummyPatch("a"), None, DummyPatch("b"))
    with composite.activate():
        events.append("body")
    assert events == ["enter:a", "enter:b", "body", "exit:b", "exit:a"]


def test_attention_normalizer_and_composite_config_normalizer():
    text_cfg = SimpleNamespace(_attn_implementation="flash_attention_2")
    vision_cfg = SimpleNamespace(attn_implementation="sdpa")
    root = SimpleNamespace(
        _attn_implementation_internal="flash_attention_2",
        text_config=text_cfg,
        vision_config=vision_cfg,
    )
    # Add cycle to exercise `id(value) in seen` guard
    text_cfg.text_config = root

    attn_norm = AttentionImplementationNormalizer("eager")

    class ExtraNormalizer:
        name = "extra_norm"

        def normalize(self, _cfg):
            return {
                "config_normalizer": self.name,
                "normalized_targets": ["extra.target"],
                "previous_attention_backends": {"extra": "legacy"},
                "custom_flag": True,
            }

    composite = CompositeConfigNormalizer(attn_norm, None, ExtraNormalizer())
    diag = composite.normalize(root)

    assert root._attn_implementation_internal == "eager"
    assert text_cfg._attn_implementation == "eager"
    assert vision_cfg.attn_implementation == "sdpa"
    assert diag["applied_config_normalizers"] == ["attention_implementation_normalizer", "extra_norm"]
    assert "extra.target" in diag["normalized_targets"]
    assert diag["previous_attention_backends"]["extra"] == "legacy"
    assert diag["custom_flag"] is True
