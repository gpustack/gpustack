import pytest

from gpustack.schemas.models import Model, ModelCreate, ModelUpdate
from gpustack.validation.pd.common import effective_model_spec

MODEL_FIELDS = {
    "name": "service",
    "source": "local_path",
    "local_path": "/models/service",
}


@pytest.mark.parametrize("stored_value", [False, True])
@pytest.mark.parametrize("backend", [None, "Custom", "vLLM"])
def test_omitted_distributed_update_inherits_storage(stored_value, backend):
    stored = Model(
        **MODEL_FIELDS,
        backend="custom-frontend",
        distributed_inference_across_workers=stored_value,
    )
    fields = {**MODEL_FIELDS}
    if backend is not None:
        fields["backend"] = backend
    update = ModelUpdate(**fields)

    assert update.distributed_inference_across_workers is None
    assert "distributed_inference_across_workers" not in update.model_fields_set
    assert "distributed_inference_across_workers" not in update.model_dump(
        exclude_unset=True
    )
    effective = effective_model_spec(update, stored)
    assert effective.distributed_inference_across_workers is stored_value
    assert effective.backend == (backend or stored.backend)


@pytest.mark.parametrize("backend", [None, "Custom", "vLLM"])
@pytest.mark.parametrize("submitted", [False, True, None])
def test_explicit_distributed_update_retains_defaulting_rules(backend, submitted):
    fields = {**MODEL_FIELDS, "distributed_inference_across_workers": submitted}
    if backend is not None:
        fields["backend"] = backend

    update = ModelUpdate(**fields)

    expected = submitted if submitted is not None else backend != "Custom"
    assert update.distributed_inference_across_workers is expected
    assert "distributed_inference_across_workers" in update.model_fields_set
    assert (
        update.model_dump(exclude_unset=True)["distributed_inference_across_workers"]
        is expected
    )


@pytest.mark.parametrize(
    "backend,expected",
    [
        (None, True),
        ("vLLM", True),
        ("SGLang", True),
        ("MindIE", True),
        ("Custom", False),
        ("custom-frontend", False),
    ],
)
def test_create_still_defaults_distributed_from_backend(backend, expected):
    fields = {**MODEL_FIELDS}
    if backend is not None:
        fields["backend"] = backend

    assert ModelCreate(**fields).distributed_inference_across_workers is expected
