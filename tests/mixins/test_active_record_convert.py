"""Invariants for ActiveRecordMixin.convert_without_saving."""

import copy
import warnings

import pytest
from pydantic import BaseModel

from gpustack.schemas.model_provider import ModelProvider, ModelProviderCreate
from gpustack.schemas.models import Model, ModelCreate


def _model_create() -> ModelCreate:
    return ModelCreate(
        name="test-model",
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend="vllm",
    )


def _provider_create() -> ModelProviderCreate:
    return ModelProviderCreate(
        name="prov-a",
        config={
            "type": "openai",
            "openaiCustomUrl": "https://api.example.com/v1",
        },
        models=[],
        api_tokens=[],
    )


def _provider_dict() -> dict:
    return {
        "name": "prov-a",
        "config": {
            "type": "openai",
            "openaiCustomUrl": "https://api.example.com/v1",
        },
        "models": [],
    }


@pytest.mark.parametrize(
    "model_cls,source_factory,update,expected_name,expected_field,expected_value",
    [
        (
            Model,
            lambda: _model_create().model_dump(),
            None,
            "test-model",
            "replicas",
            1,
        ),
        (
            Model,
            lambda: _model_create().model_dump(),
            {"replicas": 2},
            "test-model",
            "replicas",
            2,
        ),
        (Model, _model_create, None, "test-model", "replicas", 1),
        (Model, _model_create, {"replicas": 3}, "test-model", "replicas", 3),
        (ModelProvider, _provider_dict, None, "prov-a", "name", "prov-a"),
        (
            ModelProvider,
            _provider_dict,
            {"name": "prov-b"},
            "prov-b",
            "name",
            "prov-b",
        ),
        (ModelProvider, _provider_create, None, "prov-a", "name", "prov-a"),
        (
            ModelProvider,
            _provider_create,
            {"name": "prov-c"},
            "prov-c",
            "name",
            "prov-c",
        ),
    ],
)
def test_convert_without_saving_validates_sources_without_mutation(
    model_cls, source_factory, update, expected_name, expected_field, expected_value
):
    """dict and SQLModel sources produce instrumented table rows without mutating input."""
    source = source_factory()
    original_snapshot = (
        copy.deepcopy(source) if isinstance(source, dict) else source.model_dump()
    )
    original_update = copy.deepcopy(update)

    obj = model_cls.convert_without_saving(source, update=update)

    assert isinstance(obj, model_cls)
    assert hasattr(obj, "_sa_instance_state")
    assert obj.name == expected_name
    assert getattr(obj, expected_field) == expected_value
    current_snapshot = source if isinstance(source, dict) else source.model_dump()
    assert current_snapshot == original_snapshot
    assert update == original_update


def test_convert_without_saving_returns_same_instance_for_target_class():
    """Passing an instance of the target class returns it and applies updates in place."""
    instance = Model.model_validate(_model_create().model_dump())

    unchanged = Model.convert_without_saving(instance)
    assert unchanged is instance
    assert instance.replicas == 1

    updated = Model.convert_without_saving(instance, update={"replicas": 4})
    assert updated is instance
    assert instance.replicas == 4


@pytest.mark.parametrize(
    "model_cls,source_factory,update,expected_field,expected_value",
    [
        (Model, lambda: _model_create().model_dump(), None, "replicas", 1),
        (Model, lambda: _model_create().model_dump(), {"replicas": 2}, "replicas", 2),
        (Model, _model_create, None, "replicas", 1),
        (Model, _model_create, {"replicas": 3}, "replicas", 3),
        (ModelProvider, _provider_dict, None, "name", "prov-a"),
        (ModelProvider, _provider_dict, {"name": "prov-b"}, "name", "prov-b"),
        (ModelProvider, _provider_create, None, "name", "prov-a"),
        (ModelProvider, _provider_create, {"name": "prov-c"}, "name", "prov-c"),
    ],
)
def test_convert_without_saving_works_without_sqlmodel_legacy_wrappers(
    monkeypatch, model_cls, source_factory, update, expected_field, expected_value
):
    """Conversion must not rely on legacy parse_obj/from_orm wrappers accepting update."""
    monkeypatch.setattr(
        model_cls, "parse_obj", classmethod(BaseModel.parse_obj.__func__)
    )
    monkeypatch.setattr(model_cls, "from_orm", classmethod(BaseModel.from_orm.__func__))

    obj = model_cls.convert_without_saving(source_factory(), update=update)

    assert isinstance(obj, model_cls)
    assert hasattr(obj, "_sa_instance_state")
    assert getattr(obj, expected_field) == expected_value


@pytest.mark.parametrize(
    "model_cls,source_factory",
    [
        (Model, lambda: _model_create().model_dump()),
        (Model, _model_create),
        (ModelProvider, _provider_dict),
        (ModelProvider, _provider_create),
    ],
)
def test_convert_without_saving_emits_no_legacy_deprecation_warnings(
    model_cls, source_factory
):
    """Conversion emits no DeprecationWarning referencing parse_obj or from_orm."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        model_cls.convert_without_saving(source_factory())

    legacy = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and ("parse_obj" in str(w.message) or "from_orm" in str(w.message))
    ]
    assert legacy == []


@pytest.mark.parametrize("model_cls", [Model, ModelProvider])
@pytest.mark.parametrize("source", [None, "invalid", 123])
@pytest.mark.parametrize("update", [None, {"name": "ignored"}])
def test_convert_without_saving_returns_none_for_unsupported_source(
    model_cls, source, update
):
    """Unsupported source types return None without raising UnboundLocalError."""
    original_update = copy.deepcopy(update)
    assert model_cls.convert_without_saving(source, update=update) is None
    assert update == original_update
