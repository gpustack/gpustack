"""Unit tests for model reuse and post-deployment compatibility checks."""

from unittest.mock import Mock

import pytest

from e2e.utils.models import (
    ModelCompatibilityError,
    ModelHelper,
    assert_model_compatible,
)


def _model(**overrides) -> dict:
    model = {
        "id": 1,
        "name": "e2e-model",
        "backend": "vLLM",
        "backend_version": "0.32.0",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
        "categories": ["llm"],
        "backend_parameters": ["--max-model-len=8192"],
        "extended_kv_cache": {"enabled": True, "mode": "local", "ram_size": 2},
        "replicas": 1,
    }
    model.update(overrides)
    return model


# Per-role override fields the server echoes back on every role.
_ROLE_OVERRIDE_KEYS = (
    "backend",
    "backend_version",
    "image_name",
    "run_command",
    "backend_parameters",
    "env",
    "env_mode",
    "gpu_selector",
    "worker_selector",
    "gpu_type_selector",
    "extended_kv_cache",
    "speculative_config",
    "lora_list",
    "dependencies",
    "resources",
)


def _server_roles(prefill: int = 1, decode: int = 1, router: int = 1) -> list:
    """Role list shaped like the server response, override fields as nulls."""
    counts = (("prefill", prefill), ("decode", decode), ("router", router))
    return [
        {"name": name, "replicas": count, **{key: None for key in _ROLE_OVERRIDE_KEYS}}
        for name, count in counts
    ]


def _requested_roles(prefill: int = 1, decode: int = 1, router: int = 1) -> list:
    """Role list shaped like a deployment request: name and replicas only."""
    counts = (("prefill", prefill), ("decode", decode), ("router", router))
    return [{"name": name, "replicas": count} for name, count in counts]


def test_identical_model_can_be_reused():
    model = _model()

    assert_model_compatible(
        model,
        backend="vLLM",
        backend_version="v0.32.0",
        source="huggingface",
        repo_id="Qwen/Qwen3-0.6B",
        expected_fields={
            "categories": ["llm"],
            "extended_kv_cache": {"enabled": True, "mode": "local"},
        },
    )


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"backend": "SGLang"}, "backend"),
        ({"backend_version": "0.31.0"}, "backend_version"),
        ({"huggingface_repo_id": "Qwen/other"}, "huggingface_repo_id"),
        ({"source": "model_scope"}, "source"),
    ],
)
def test_identity_mismatch_fails(override, expected):
    with pytest.raises(ModelCompatibilityError, match=expected):
        assert_model_compatible(
            _model(**override),
            backend="vLLM",
            backend_version="0.32.0",
            source="huggingface",
            repo_id="Qwen/Qwen3-0.6B",
        )


def test_feature_mismatch_reports_the_nested_field():
    with pytest.raises(ModelCompatibilityError, match="extended_kv_cache.mode"):
        assert_model_compatible(
            _model(),
            backend="vLLM",
            expected_fields={"extended_kv_cache": {"mode": "shared"}},
        )


def test_replicas_do_not_block_reuse():
    assert_model_compatible(_model(replicas=3), backend="vLLM")


def test_unspecified_version_keeps_local_default_behavior():
    assert_model_compatible(_model(), backend="vLLM", backend_version=None)


def test_reuse_mismatch_does_not_create_or_update_a_model():
    client = Mock()
    client.get_model_by_name.return_value = _model()
    helper = ModelHelper(client)

    with pytest.raises(ModelCompatibilityError, match="backend_version"):
        helper.get_or_deploy_model(
            repo_id="Qwen/Qwen3-0.6B",
            name="e2e-model",
            backend="vLLM",
            backend_version="0.33.0",
            wait=False,
        )

    client.create_model.assert_not_called()
    client.update_model.assert_not_called()


def test_release_mode_forbids_history_model_reuse():
    client = Mock()
    client.get_model_by_name.return_value = _model()
    helper = ModelHelper(client, release_validator=Mock())

    with pytest.raises(ModelCompatibilityError, match="history reuse"):
        helper.get_or_deploy_model(
            repo_id="Qwen/Qwen3-0.6B",
            name="e2e-model",
            backend="vLLM",
            backend_version="0.32.0",
            wait=False,
        )

    client.create_model.assert_not_called()


def test_release_mode_allows_compatible_reuse_within_the_same_run():
    name = "e2e-release-run-123-test-dense"
    client = Mock()
    client.get_model_by_name.return_value = _model(name=name)
    validator = Mock()
    validator.target.run_id = "run-123"
    helper = ModelHelper(client, release_validator=validator)

    model, created = helper.get_or_deploy_model(
        repo_id="Qwen/Qwen3-0.6B",
        name=name,
        backend="vLLM",
        backend_version="0.32.0",
        wait=False,
    )

    assert created is False
    assert model["name"] == name
    client.create_model.assert_not_called()


def test_release_mode_rejects_incompatible_reuse_within_the_same_run():
    name = "e2e-release-run-123-test-dense"
    client = Mock()
    client.get_model_by_name.return_value = _model(name=name)
    validator = Mock()
    validator.target.run_id = "run-123"
    helper = ModelHelper(client, release_validator=validator)

    with pytest.raises(ModelCompatibilityError, match="backend_version"):
        helper.get_or_deploy_model(
            repo_id="Qwen/Qwen3-0.6B",
            name=name,
            backend="vLLM",
            backend_version="0.33.0",
            wait=False,
        )

    client.create_model.assert_not_called()
    client.update_model.assert_not_called()


def test_new_deployment_is_validated_after_it_becomes_ready():
    from unittest.mock import patch

    client = Mock()
    client.get_default_cluster.return_value = {"id": 1}
    client.create_model.return_value = _model()
    validator = Mock()
    helper = ModelHelper(client, release_validator=validator)

    with patch("e2e.utils.models.wait_for_model_ready", return_value=_model()):
        helper.deploy_model(
            repo_id="Qwen/Qwen3-0.6B",
            name="e2e-model",
            backend="vLLM",
            backend_version="0.32.0",
        )

    validator.validate_model.assert_called_once()
    assert client.create_model.call_args.kwargs["backend_version"] == "0.32.0"


def test_version_prefix_is_normalized_by_the_reuse_entrypoint():
    client = Mock()
    client.get_model_by_name.return_value = _model()
    helper = ModelHelper(client)

    model, created = helper.get_or_deploy_model(
        repo_id="Qwen/Qwen3-0.6B",
        name="e2e-model",
        backend="vLLM",
        backend_version="v0.32.0",
        wait=False,
    )

    assert created is False
    assert model["backend_version"] == "0.32.0"


def test_pinned_image_is_passed_to_the_deployment_request():
    client = Mock()
    client.get_default_cluster.return_value = {"id": 1}
    client.create_model.return_value = _model()
    validator = Mock()
    validator.target.selection_mode = "pinned-image"
    validator.target.runner_image = "custom/runner:v1"
    helper = ModelHelper(client, release_validator=validator)

    helper.deploy_model(
        repo_id="Qwen/Qwen3-0.6B",
        name="e2e-model",
        backend="vLLM",
        backend_version="0.32.0",
        wait=False,
    )

    assert client.create_model.call_args.kwargs["image_name"] == "custom/runner:v1"


def test_server_expanded_roles_do_not_block_reuse():
    model = _model(roles=_server_roles())

    assert_model_compatible(
        model,
        backend="vLLM",
        backend_version="0.32.0",
        expected_fields={"roles": _requested_roles()},
    )


def test_list_contents_still_must_match():
    with pytest.raises(ModelCompatibilityError, match="backend_parameters"):
        assert_model_compatible(
            _model(backend_parameters=["--max-model-len=4096"]),
            backend="vLLM",
            expected_fields={"backend_parameters": ["--max-model-len=8192"]},
        )


def test_role_names_must_match_for_reuse():
    client = Mock()
    client.get_model_by_name.return_value = _model(roles=_server_roles())
    helper = ModelHelper(client)

    with pytest.raises(ModelCompatibilityError, match="roles"):
        helper.get_or_deploy_model(
            repo_id="Qwen/Qwen3-0.6B",
            name="e2e-model",
            backend="vLLM",
            backend_version="0.32.0",
            roles=_requested_roles()[:2],
            wait=False,
        )

    client.update_model.assert_not_called()


def test_matching_role_layout_is_reused_without_update():
    client = Mock()
    client.get_model_by_name.return_value = _model(roles=_server_roles())
    helper = ModelHelper(client)

    model, created = helper.get_or_deploy_model(
        repo_id="Qwen/Qwen3-0.6B",
        name="e2e-model",
        backend="vLLM",
        backend_version="0.32.0",
        roles=_requested_roles(),
        wait=False,
    )

    assert created is False
    client.update_model.assert_not_called()


def test_catalog_stopped_leftover_with_different_replicas_is_scaled_back_and_reused():
    client = Mock()
    client.get_model_by_name.return_value = _model(replicas=0)
    helper = ModelHelper(client)
    helper.scale_model = Mock()

    model, created = helper.get_or_deploy_catalog_model(
        "Qwen3-Embedding-0.6B",
        name="e2e-model",
        backend="vLLM",
        replicas=2,
        wait=False,
    )

    assert created is False
    assert model["id"] == 1
    helper.scale_model.assert_called_once_with(1, replicas=1, wait=False)
    client.create_model.assert_not_called()
    client.update_model.assert_not_called()


def test_catalog_reuse_still_rejects_non_replica_mismatch():
    client = Mock()
    client.get_model_by_name.return_value = _model(replicas=0)
    helper = ModelHelper(client)
    helper.scale_model = Mock()

    with pytest.raises(ModelCompatibilityError):
        helper.get_or_deploy_catalog_model(
            "Qwen3-Embedding-0.6B",
            name="e2e-model",
            backend="SGLang",
            replicas=2,
            wait=False,
        )

    helper.scale_model.assert_not_called()


def test_leftover_role_replicas_are_converged_on_reuse():
    client = Mock()
    client.get_model_by_name.return_value = _model(roles=_server_roles(prefill=2))
    client.update_model.return_value = _model(roles=_server_roles())
    helper = ModelHelper(client)

    model, created = helper.get_or_deploy_model(
        repo_id="Qwen/Qwen3-0.6B",
        name="e2e-model",
        backend="vLLM",
        backend_version="0.32.0",
        roles=_requested_roles(),
        wait=False,
    )

    assert created is False
    client.update_model.assert_called_once()
    assert client.update_model.call_args.kwargs["roles"] == _requested_roles()
