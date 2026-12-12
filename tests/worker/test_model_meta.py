from unittest.mock import Mock, patch

import pytest

from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    Model,
    ModelInstance,
    RoleNameEnum,
    RoleSpec,
    SourceEnum,
    get_backend,
    role_effective_model,
)
from gpustack.worker.model_meta import get_meta_from_running_instance


@pytest.mark.parametrize(
    "backend, role, category, skip",
    [
        ("community-engine", RoleNameEnum.PREFILL, CategoryEnum.IMAGE, True),
        ("community-engine", RoleNameEnum.PREFILL, CategoryEnum.VIDEO, True),
        ("community-engine", RoleNameEnum.PREFILL, CategoryEnum.LLM, False),
        ("community-engine", RoleNameEnum.ROUTER, CategoryEnum.IMAGE, True),
        ("undeclared-engine", None, CategoryEnum.IMAGE, False),
        (BackendEnum.SGLANG, None, CategoryEnum.IMAGE, True),
    ],
)
def test_metadata_uses_effective_backend_family(backend, role, category, skip):
    model = Model(
        name="test",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        backend=BackendEnum.VLLM if role else backend,
        roles=[RoleSpec(name=role, backend=backend)] if role else None,
        categories=[category],
    )
    effective = role_effective_model(model, role)
    instance = ModelInstance(
        name="test-instance",
        model_name=model.name,
        worker_ip="127.0.0.1",
        port=8080,
        role=role,
    )
    response = Mock()
    response.json.return_value = {"data": [{"max_model_len": 4096}]}
    with patch("gpustack.worker.model_meta.requests.get", return_value=response) as get:
        metadata = get_meta_from_running_instance(
            instance,
            get_backend(effective),
            effective,
            backend_family=(
                BackendEnum.SGLANG
                if backend == "community-engine" and role != RoleNameEnum.ROUTER
                else backend
            ),
        )

    assert effective.backend == backend
    if skip:
        get.assert_not_called()
        assert metadata == {}
    else:
        get.assert_called_once_with("http://127.0.0.1:8080/v1/models", timeout=1)
        assert metadata == {"max_model_len": 4096}


def test_mindie_metadata_uses_info_endpoint():
    model = Model(
        name="test",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        backend=BackendEnum.ASCEND_MINDIE,
        categories=[CategoryEnum.LLM],
    )
    instance = ModelInstance(
        name="test-instance", model_name=model.name, worker_ip="127.0.0.1", port=8080
    )
    response = Mock()
    response.json.return_value = {
        "models": [{"model_id": "test-model"}],
        "max_input_length": 1024,
    }
    with patch("gpustack.worker.model_meta.requests.get", return_value=response) as get:
        metadata = get_meta_from_running_instance(instance, get_backend(model), model)

    get.assert_called_once_with("http://127.0.0.1:8080/info", timeout=1)
    assert metadata == {"model_id": "test-model", "max_input_length": 1024}


@pytest.mark.parametrize(
    "role, should_fetch",
    [
        (RoleNameEnum.ROUTER, False),
        (RoleNameEnum.KV_CONDUCTOR, False),
        (RoleNameEnum.PREFILL, True),
    ],
)
def test_metadata_fetch_skips_roles_without_model_metadata(role, should_fetch):
    model = Model(
        name="test",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/model",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
    )
    instance = ModelInstance(
        name="test-instance",
        model_name=model.name,
        worker_ip="127.0.0.1",
        port=8080,
        role=role,
    )
    response = Mock()
    response.json.return_value = {"data": [{"max_model_len": 4096}]}

    with patch("gpustack.worker.model_meta.requests.get", return_value=response) as get:
        metadata = get_meta_from_running_instance(instance, get_backend(model), model)

    if should_fetch:
        get.assert_called_once_with("http://127.0.0.1:8080/v1/models", timeout=1)
        assert metadata == {"max_model_len": 4096}
    else:
        get.assert_not_called()
        assert metadata == {}


@pytest.mark.parametrize("role", ["kv-conductor", "router"])
def test_metadata_fetch_skips_raw_string_roles(role):
    instance = Mock(role=role)

    with patch("gpustack.worker.model_meta.requests.get") as get:
        metadata = get_meta_from_running_instance(instance, BackendEnum.VLLM, None)

    get.assert_not_called()
    assert metadata == {}
