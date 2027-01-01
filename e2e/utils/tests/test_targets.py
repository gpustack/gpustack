"""Unit tests for complete runner-release target resolution."""

import pytest

from e2e.utils.config import E2EConfig, TargetConfig
from e2e.utils.targets import (
    AmbiguousRunnerError,
    NoRunnerError,
    RunnerEvidenceError,
    engine_target,
    expected_runtime_packages,
    resolve_runner,
    validate_release_config,
)


def _config(**overrides) -> E2EConfig:
    target = TargetConfig(
        engine="vllm",
        engine_version="0.32.0",
        accelerator="cuda",
        accelerator_version="12.9",
        platform="linux/amd64",
    )
    for key, value in overrides.items():
        if hasattr(target, key):
            setattr(target, key, value)
    config = E2EConfig(
        test_mode="deploy",
        release_validation=True,
        run_id="run-123",
        target=target,
    )
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def _runner(**overrides) -> dict:
    runner = {
        "backend": "cuda",
        "backend_version": "12.9",
        "backend_variant": "",
        "service": "vllm",
        "service_version": "0.32.0",
        "platform": "linux/amd64",
        "docker_image": "gpustack/runner:cuda12.9-vllm0.32.0",
        "dependencies": {"vllm": "0.32.0+cu129", "torch": "2.13.0+cu129"},
    }
    runner.update(overrides)
    return runner


def test_release_target_has_a_complete_stable_id():
    target = engine_target(_config())

    assert target.engine == "vLLM"
    assert target.service == "vllm"
    assert target.target_id == "vllm-0.32.0-cuda12.9-linux-amd64"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"run_id": ""}, "run_id"),
        ({"test_mode": "connect"}, "test_mode"),
        ({"engine": ""}, "target.engine"),
        ({"engine_version": ""}, "target.engine_version"),
        ({"accelerator_version": ""}, "target.accelerator_version"),
        ({"platform": ""}, "target.platform"),
    ],
)
def test_release_target_rejects_incomplete_configuration(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_release_config(_config(**overrides))


def test_pinned_image_mode_requires_an_image():
    with pytest.raises(ValueError, match="target.runner_image"):
        validate_release_config(_config(selection_mode="pinned-image"))


def test_resolve_runner_matches_the_full_coordinate():
    target = engine_target(_config())
    expected = _runner()
    other = _runner(backend_version="13.0")

    resolved = resolve_runner([other, expected], target)

    assert resolved["docker_image"] == expected["docker_image"]
    assert resolved["dependencies"]["vllm"] == "0.32.0+cu129"


def test_resolve_runner_skips_deprecated_entries():
    # A catalog keeps a deprecated entry beside its replacement; a release
    # validates against the live image, never the retired one.
    target = engine_target(_config())
    deprecated = _runner(deprecated=True, docker_image="gpustack/runner:retired")
    replacement = _runner()

    resolved = resolve_runner([deprecated, replacement], target)

    assert resolved["docker_image"] == replacement["docker_image"]


def test_resolve_runner_finds_nothing_when_every_match_is_deprecated():
    target = engine_target(_config())

    with pytest.raises(NoRunnerError, match="No runner"):
        resolve_runner([_runner(deprecated=True)], target)


def test_resolve_runner_rejects_missing_or_ambiguous_coordinates():
    target = engine_target(_config())

    with pytest.raises(NoRunnerError, match="No runner"):
        resolve_runner([_runner(backend_version="13.0")], target)
    with pytest.raises(AmbiguousRunnerError, match="Multiple runners"):
        resolve_runner([_runner(), _runner()], target)


def test_runtime_packages_come_from_the_selected_runner():
    target = engine_target(_config())

    assert expected_runtime_packages(target, _runner()) == {
        "vllm": "0.32.0+cu129",
        "torch": "2.13.0+cu129",
    }


def test_cann_vllm_requires_both_engine_packages():
    config = _config(
        accelerator="cann",
        accelerator_version="9.1",
        accelerator_variant="910b",
        platform="linux/arm64",
    )
    target = engine_target(config)
    runner = _runner(
        backend="cann",
        backend_version="9.1",
        backend_variant="910b",
        service_version="0.30.0",
        platform="linux/arm64",
        dependencies={"vllm": "0.30.0+empty"},
    )

    with pytest.raises(RunnerEvidenceError, match="vllm-ascend"):
        expected_runtime_packages(target, runner)


def test_missing_dependency_declarations_require_explicit_expectations():
    target = engine_target(_config())

    with pytest.raises(RunnerEvidenceError, match="dependencies"):
        expected_runtime_packages(target, _runner(dependencies=None))

    target.expected_runtime_versions["vllm"] = "0.32.0+cu129"
    assert expected_runtime_packages(target, _runner(dependencies=None)) == {
        "vllm": "0.32.0+cu129"
    }


def test_legacy_backend_version_resolution_remains_available():
    config = E2EConfig()
    config.models.backend_versions["cuda_vLLM"] = "0.31.0"

    assert engine_target(config, backend="vLLM").engine_version == "0.31.0"


def test_release_run_namespaces_server_state_models_and_artifacts():
    from e2e.utils.models import model_name
    from e2e.utils.targets import prepare_release_run

    config = _config()
    target = prepare_release_run(config)
    prepared_again = prepare_release_run(config)

    assert prepared_again == target
    assert config.docker.container_prefix.endswith("-run-123")
    assert config.docker.data_dir.endswith("/run-123")
    assert "/vllm-0.32.0-cuda12.9-linux-amd64/run-123" in (config.test.artifacts_dir)
    assert model_name(config, "e2e-test-dense").startswith(
        "e2e-release-run-123-test-dense"
    )


def test_normal_model_names_keep_the_existing_reuse_contract():
    from e2e.utils.models import model_name

    assert model_name(E2EConfig(), "e2e-test-dense") == "e2e-test-dense"


def test_gpu_model_distinguishes_otherwise_identical_targets():
    target = engine_target(_config(gpu_model="NVIDIA H100"))

    assert "NVIDIA-H100" in target.target_id


def test_run_id_is_normalized_before_use_in_namespaces():
    from e2e.utils.targets import prepare_release_run

    config = _config(run_id="release/001")
    target = prepare_release_run(config)

    assert config.run_id == "release-001"
    assert target.run_id == "release-001"
    assert config.docker.container_prefix.endswith("-release-001")


def test_yaml_release_target_is_not_cleared_by_empty_environment(tmp_path, monkeypatch):
    from e2e.utils.config import load_config

    for variable in ("E2E_RUN_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        monkeypatch.delenv(variable, raising=False)
    path = tmp_path / "release.yaml"
    path.write_text(
        "release_validation: true\n"
        "run_id: yaml-run\n"
        "test_mode: deploy\n"
        "target:\n"
        "  engine: vllm\n"
        "  engine_version: 0.32.0\n"
        "  accelerator: cuda\n"
        "  accelerator_version: '12.9'\n"
        "  platform: linux/amd64\n"
    )

    config = load_config(str(path))

    assert config.run_id == "yaml-run"
    assert engine_target(config).target_id == "vllm-0.32.0-cuda12.9-linux-amd64"


def test_docker_health_timeout_environment_override(tmp_path, monkeypatch):
    from e2e.utils.config import load_config

    monkeypatch.setenv("E2E_DOCKER_HEALTH_TIMEOUT", "900")

    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}")
    config = load_config(str(config_file))

    assert config.docker.health_timeout == 900
