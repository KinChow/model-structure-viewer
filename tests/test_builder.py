from __future__ import annotations

import pytest

from model_structure_viewer.errors import IntrospectionError
from model_structure_viewer.structure import builder
from model_structure_viewer.structure.recovery import MetaRecoveryError


def test_build_model_structure_reraises_known_errors_and_wraps_unexpected(monkeypatch):
    def raise_meta(*_args, **_kwargs):
        raise MetaRecoveryError("meta failed", diagnostics={"failure_kind": "unknown"})

    monkeypatch.setattr(builder, "build_meta_model_with_recovery", raise_meta)
    with pytest.raises(MetaRecoveryError, match="meta failed"):
        builder.build_model_structure({})

    def raise_introspection(*_args, **_kwargs):
        raise IntrospectionError("introspect failed")

    monkeypatch.setattr(builder, "build_meta_model_with_recovery", raise_introspection)
    with pytest.raises(IntrospectionError, match="introspect failed"):
        builder.build_model_structure({})

    def raise_unexpected(*_args, **_kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(builder, "build_meta_model_with_recovery", raise_unexpected)
    with pytest.raises(IntrospectionError, match="Unexpected introspection failure: ValueError: boom"):
        builder.build_model_structure({})
