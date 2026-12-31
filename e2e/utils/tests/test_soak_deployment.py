"""Unit tests for soak deployment resolution and target preparation."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from e2e.utils.config import E2EConfig, load_config
from e2e.utils.detector_check import run_detector_check
from e2e.utils.soak_deployment import (
    SoakTarget,
    attach_existing_target,
    deploy_managed_target,
    deployment_kwargs,
    scenario_for_target,
)
from e2e.tests.stability.test_engine_soak import _detector_check


def _config() -> E2EConfig:
    config = E2EConfig()
    config.models.default_model = "Qwen/Qwen3-0.6B"
    config.models.source = "huggingface"
    config.models.deploy_timeout = 600
    config.soak.replicas = 2
    return config


def _model(model_id=7, name="soak-model") -> dict:
    return {
        "id": model_id,
        "name": name,
        "backend": "vLLM",
        "backend_version": "0.31.0",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
    }


def _instance(name="replica-0", state="running") -> dict:
    return {"id": 10, "name": name, "state": state, "restart_count": 0}


def test_legacy_config_keeps_the_existing_deployment_request():
    config = _config()
    config.soak.gpu_memory_utilization = 0.15

    kwargs = deployment_kwargs(config, config.soak, "soak-model", "0.31.0")

    assert kwargs == {
        "repo_id": "Qwen/Qwen3-0.6B",
        "source": "huggingface",
        "name": "soak-model",
        "backend": "vLLM",
        "replicas": 1,
        "backend_version": "0.31.0",
        "backend_parameters": ["--gpu-memory-utilization", "0.15"],
        "wait": True,
        "timeout": 600,
    }


def test_custom_deployment_forwards_parameters_environment_and_selectors():
    config = _config()
    deployment = config.soak.deployment
    deployment.repo_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    deployment.backend_parameters = ["--tokenizer-mode=deepseek_v41"]
    deployment.env = {"VLLM_USE_V2_MODEL_RUNNER": "1"}
    deployment.gpu_selector = {"gpus_per_replica": 8}
    deployment.worker_selector = {"gpu-model": "h100"}
    deployment.deploy_timeout = 7200
    config.soak.gpu_memory_utilization = 0.9

    kwargs = deployment_kwargs(config, config.soak, "deepseek", "0.31.0")

    assert kwargs["repo_id"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert kwargs["backend_parameters"] == [
        "--tokenizer-mode=deepseek_v41",
        "--gpu-memory-utilization",
        "0.9",
    ]
    assert kwargs["backend_parameters"].count("--gpu-memory-utilization") == 1
    assert kwargs["env"] == deployment.env
    assert kwargs["gpu_selector"] == {"gpus_per_replica": 8}
    assert kwargs["worker_selector"] == {"gpu-model": "h100"}
    assert kwargs["timeout"] == 7200


def test_managed_target_replaces_leftover_and_scales_one_replica_at_a_time():
    config = _config()
    helper = Mock()
    helper.client.get_model_by_name.return_value = _model(model_id=6)
    helper.deploy_model.return_value = _model()
    helper.scale_model.return_value = _model()
    helper.get_model_instances.return_value = [
        _instance("replica-0"),
        _instance("replica-1"),
    ]

    target = deploy_managed_target(helper, config, config.soak, "soak-model", "0.31.0")

    helper.delete_model_and_wait.assert_called_once_with(6)
    helper.deploy_model.assert_called_once()
    helper.scale_model.assert_called_once_with(7, 2, wait=True, timeout=600)
    assert target.managed is True
    assert target.replica_count == 2
    assert set(target.startup["restart_counts"]) == {"replica-0", "replica-1"}


def test_existing_target_reads_layout_without_modifying_models():
    client = Mock()
    client.get_model_by_name.return_value = _model(name="production-model")
    helper = Mock()
    helper.get_model_instances.return_value = [
        _instance("replica-0"),
        _instance("replica-1"),
    ]

    target = attach_existing_target(client, helper, "production-model")

    assert target.name == "production-model"
    assert target.replica_count == 2
    assert target.managed is False
    client.create_model.assert_not_called()
    client.delete_model.assert_not_called()
    helper.deploy_model.assert_not_called()
    helper.scale_model.assert_not_called()
    helper.delete_model_and_wait.assert_not_called()
    helper.stop_running_models.assert_not_called()


@pytest.mark.parametrize(
    "model, instances, error, match",
    [
        (None, [], ValueError, "was not found"),
        (_model(), [], AssertionError, "no running instances"),
        (
            _model(),
            [_instance("replica-0"), _instance("replica-1", "error")],
            AssertionError,
            "not running",
        ),
    ],
)
def test_existing_target_rejects_an_unusable_model(model, instances, error, match):
    client = Mock()
    client.get_model_by_name.return_value = model
    helper = Mock()
    helper.get_model_instances.return_value = instances

    with pytest.raises(error, match=match):
        attach_existing_target(client, helper, "soak-model")


def test_scenario_uses_actual_layout_and_does_not_expose_environment_values():
    config = _config()
    config.soak.deployment.env = {"PRIVATE_TOKEN": "do-not-report"}
    model = _model()
    model["env"] = config.soak.deployment.env
    model["backend_parameters"] = ["--gpu-memory-utilization", "0.9"]
    target = SoakTarget(model, model["name"], 3, True, {})

    scenario = scenario_for_target(config, config.soak, "0.31.0", target)
    serialized = json.dumps(scenario)

    assert scenario["replicas"] == 3
    assert scenario["deployment"]["env_sha256"]
    assert "do-not-report" not in serialized
    assert "PRIVATE_TOKEN" not in serialized


def test_existing_mode_requires_a_deployment_name(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("soak:\n  deployment:\n    mode: existing\n", encoding="utf-8")

    with pytest.raises(ValueError, match="name is required"):
        load_config(str(path))


@pytest.mark.parametrize(
    "deployment, match",
    [
        ("mode: invalid", "Invalid soak deployment mode"),
        ("source: invalid", "Invalid soak deployment source"),
    ],
)
def test_deployment_config_rejects_invalid_values(tmp_path, deployment, match):
    path = tmp_path / "config.yaml"
    path.write_text(f"soak:\n  deployment:\n    {deployment}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_config(str(path))


def test_deepseek_h100_example_is_a_valid_existing_configuration():
    path = Path(__file__).parents[2] / "config-soak-deepseek-v41-h100.yaml.example"

    config = load_config(str(path))

    assert config.test_mode == "connect"
    assert config.soak.deployment.mode == "existing"
    assert config.soak.deployment.name == "deepseek-v4.1-flash"
    assert config.soak.deployment.detector_recovery_timeout == 1800
    assert config.models.default_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert config.models.backend_versions["vLLM"] == "0.33.0"


def test_detector_reuses_custom_deployment_and_recovery_timeout(tmp_path):
    config = _config()
    deployment = config.soak.deployment
    deployment.repo_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    deployment.backend_parameters = ["--tokenizer-mode=deepseek_v41"]
    deployment.env = {"VLLM_USE_V2_MODEL_RUNNER": "1"}
    deployment.gpu_selector = {"gpus_per_replica": 8}
    deployment.deploy_timeout = 7200
    deployment.detector_recovery_timeout = 1800
    client = Mock()
    client.get_model_by_name.return_value = None
    helper = Mock()
    helper.deploy_model.return_value = _model(name="detector-model")
    helper.get_model_instances.return_value = [_instance()]
    docker = Mock()
    docker._get_container_name.return_value = "server"
    evidence = Mock()
    evidence.server_container = "server"
    evidence.manifest.return_value = []

    with (
        patch("e2e.utils.detector_check.EvidenceCollector", return_value=evidence),
        patch("e2e.utils.detector_check.InstanceObserver") as observer,
        patch("e2e.utils.detector_check._wait_for", return_value=1.0),
        patch("e2e.utils.detector_check._check_hang", return_value={}) as hang,
        patch("e2e.utils.detector_check._check_crash", return_value={}) as crash,
    ):
        run_detector_check(
            client,
            helper,
            config,
            config.soak,
            docker,
            "0.31.0",
            "detector-model",
            tmp_path,
        )

    kwargs = helper.deploy_model.call_args.kwargs
    assert kwargs["repo_id"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert kwargs["env"] == deployment.env
    assert kwargs["gpu_selector"] == {"gpus_per_replica": 8}
    assert kwargs["timeout"] == 7200
    assert hang.call_args.args[-1] == 1800
    assert crash.call_args.args[-1] == 1800
    observer.return_value.start.assert_called_once()
    observer.return_value.stop.assert_called_once()


def test_existing_mode_skips_fault_injection(tmp_path):
    config = _config()
    config.soak.deployment.mode = "existing"
    config.soak.deployment.name = "production-model"

    with patch("e2e.tests.stability.test_engine_soak.run_detector_check") as check:
        result = _detector_check(
            Mock(), Mock(), config, config.soak, None, "0.31.0", tmp_path
        )

    assert result == {"skipped": "existing deployments are not fault-injected"}
    check.assert_not_called()
