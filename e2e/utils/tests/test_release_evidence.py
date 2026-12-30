"""Unit tests for release-run evidence and per-instance version checks."""

import json
from unittest.mock import Mock

import pytest

from e2e.utils.evidence import ReleaseValidator, _package_candidates
from e2e.utils.targets import EngineTarget


def _target() -> EngineTarget:
    return EngineTarget(
        engine="vLLM",
        engine_version="0.32.0",
        accelerator="cuda",
        accelerator_version="12.9",
        accelerator_variant="",
        platform="linux/amd64",
        selection_mode="auto",
        runner_image="gpustack/runner:cuda12.9-vllm0.32.0",
        expected_runtime_versions={"vllm": "0.32.0+cu129"},
        run_id="run-123",
    )


def _worker() -> dict:
    return {
        "id": 7,
        "name": "worker-a",
        "status": {
            "hostname": "host-a",
            "os": {"name": "Ubuntu"},
            "kernel": {"name": "Linux", "architecture": "x86_64"},
            "gpu_devices": [
                {
                    "uuid": "GPU-a",
                    "type": "cuda",
                    "name": "NVIDIA H100",
                    "driver_version": "575.57.08",
                    "runtime_version": "12.9",
                    "compute_capability": "9.0",
                }
            ],
        },
    }


def _instance(instance_id=1, role=None, **overrides) -> dict:
    instance = {
        "id": instance_id,
        "name": f"model-a-{role or 'default'}-{instance_id}",
        "model_id": 10,
        "worker_id": 7,
        "state": "running",
        "backend": "vLLM",
        "backend_version": "0.32.0",
        "role": role,
    }
    instance.update(overrides)
    return instance


def _validator(instances, **kwargs) -> ReleaseValidator:
    client = Mock()
    client.list_model_instances.return_value = {"items": instances}
    client.list_workers.return_value = {"items": [_worker()]}
    docker = Mock()
    docker.list_container_names.return_value = [
        f"{instance['name']}-run-0"
        for instance in instances
        if instance["role"] != "router"
    ]
    docker.inspect_container.return_value = {
        "image": "gpustack/runner:cuda12.9-vllm0.32.0",
        "image_id": "sha256:abc",
        "image_digest": "sha256:def",
    }
    docker.exec_command.return_value = Mock(
        returncode=0,
        stdout=json.dumps({"vllm": "0.32.0+cu129"}),
        stderr="",
    )
    validator_kwargs = {
        "client": client,
        "docker_manager": docker,
        "target": _target(),
        "artifacts_dir": "/tmp/release-evidence-test",
    }
    validator_kwargs.update(kwargs)
    return ReleaseValidator(**validator_kwargs)


def test_server_evidence_is_recorded_on_init():
    reporter = Mock()

    _validator(
        [],
        reporter=reporter,
        server_container="run-1-shared-server",
        server_image="gpustack/runner:cuda12.9-vllm0.32.0",
    )

    evidence = reporter.set_server_evidence.call_args.args[0]
    assert evidence["server_container"] == "run-1-shared-server"
    assert evidence["server_image"] == "gpustack/runner:cuda12.9-vllm0.32.0"
    assert evidence["server_image_id"] == "sha256:abc"
    assert evidence["server_image_digest"] == "sha256:def"


def test_server_inspect_failure_records_a_problem_instead_of_raising():
    reporter = Mock()
    validator = _validator([], reporter=reporter, server_container="run-1-server")

    def boom(_container):
        raise RuntimeError("docker inspect failed")

    validator.docker_manager.inspect_container.side_effect = boom
    validator._record_server_evidence()

    evidence = reporter.set_server_evidence.call_args.args[0]
    assert "docker inspect failed" in evidence["server_image_error"]
    assert not evidence.get("server_image")


def test_server_image_mismatch_leaves_the_image_untrusted():
    reporter = Mock()
    validator = _validator(
        [],
        reporter=reporter,
        server_container="run-1-server",
        server_image="gpustack/gpustack:expected",
    )
    validator.docker_manager.inspect_container.return_value = {
        "image": "gpustack/gpustack:actual",
        "image_id": "sha256:abc",
        "image_digest": "",
    }

    validator._record_server_evidence()

    evidence = reporter.set_server_evidence.call_args.args[0]
    assert "expected" in evidence["server_image_error"]
    assert "actual" in evidence["server_image_error"]
    assert not evidence.get("server_image")


def test_every_engine_instance_is_checked_and_recorded(monkeypatch):
    validator = _validator([_instance(1), _instance(2)])
    attach = Mock()
    monkeypatch.setattr("e2e.utils.evidence.allure.attach", attach)
    model = {
        "id": 10,
        "name": "model-a",
        "backend": "vLLM",
        "backend_version": "0.32.0",
    }

    evidence = validator.validate_model(model)

    assert evidence["trusted"] is True
    assert len(evidence["instances"]) == 2
    assert evidence["instances"][0]["runtime_versions"] == {"vllm": "0.32.0+cu129"}
    assert validator.docker_manager.exec_command.call_count == 2
    attach.assert_called_once()
    assert json.loads(attach.call_args.args[0]) == evidence


def test_model_evidence_records_source_and_repository(monkeypatch):
    validator = _validator([_instance(1)])
    monkeypatch.setattr("e2e.utils.evidence.allure.attach", Mock())
    model = {
        "id": 10,
        "name": "model-a",
        "backend": "vLLM",
        "backend_version": "0.32.0",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-0.6B",
    }

    evidence = validator.validate_model(model)

    assert evidence["source"] == "huggingface"
    assert evidence["huggingface_repo_id"] == "Qwen/Qwen3-0.6B"


def test_one_stale_instance_fails_the_whole_model(monkeypatch):
    validator = _validator([_instance(1), _instance(2, backend_version="0.31.0")])
    attach = Mock()
    monkeypatch.setattr("e2e.utils.evidence.allure.attach", attach)

    with pytest.raises(AssertionError, match="backend_version"):
        validator.validate_model(
            {
                "id": 10,
                "name": "model-a",
                "backend": "vLLM",
                "backend_version": "0.32.0",
            }
        )

    attach.assert_called_once()
    evidence = json.loads(attach.call_args.args[0])
    assert evidence["trusted"] is False
    assert "backend_version" in evidence["error"]
    assert len(validator.models) == 1


def test_pd_router_does_not_need_an_engine_package():
    validator = _validator([_instance(1, "prefill"), _instance(2, "router")])
    evidence = validator.validate_model(
        {
            "id": 10,
            "name": "model-a",
            "backend": "vLLM",
            "backend_version": "0.32.0",
        }
    )

    router = next(i for i in evidence["instances"] if i["role"] == "router")
    assert router["engine_check"] == "not_applicable"
    assert validator.docker_manager.exec_command.call_count == 1


def test_a_summary_without_executed_tests_is_not_trusted():
    validator = _validator([_instance(1)])

    summary = validator.finish(exit_code=0, tests_run=0, tests_skipped=0)

    assert summary["trusted"] is False
    assert "No executed tests" in summary["trust_errors"]


def test_runtime_package_mismatch_fails_before_inference():
    validator = _validator([_instance(1)])
    validator.docker_manager.exec_command.return_value = Mock(
        returncode=0,
        stdout=json.dumps({"vllm": "0.31.0"}),
        stderr="",
    )

    with pytest.raises(AssertionError, match="runtime version mismatch"):
        validator.validate_model(
            {
                "id": 10,
                "name": "model-a",
                "backend": "vLLM",
                "backend_version": "0.32.0",
            }
        )


def test_actual_image_must_match_the_selected_runner():
    validator = _validator([_instance(1)])
    validator.docker_manager.inspect_container.return_value = {
        "image": "gpustack/runner:cuda13.0-vllm0.32.0",
        "image_digest": "sha256:other",
    }

    with pytest.raises(AssertionError, match="image mismatch"):
        validator.validate_model(
            {
                "id": 10,
                "name": "model-a",
                "backend": "vLLM",
                "backend_version": "0.32.0",
            }
        )


def test_image_id_is_accepted_after_resolving_the_expected_tag():
    validator = _validator([_instance(1)])
    validator.docker_manager.inspect_container.return_value = {
        "image": "sha256:abc",
        "image_digest": "sha256:abc",
    }
    validator.docker_manager.get_image_id.return_value = "sha256:abc"

    evidence = validator.validate_model(
        {
            "id": 10,
            "name": "model-a",
            "backend": "vLLM",
            "backend_version": "0.32.0",
        }
    )

    assert evidence["trusted"] is True
    validator.docker_manager.get_image_id.assert_called_once_with(
        "gpustack/runner:cuda12.9-vllm0.32.0"
    )


def test_manifest_has_no_credential_fields():
    validator = _validator([_instance(1)])
    validator.finish(exit_code=0, tests_run=0, tests_skipped=0)

    content = validator.artifacts_dir.joinpath("run-manifest.json").read_text()
    for forbidden in ('"env"', '"api_key"', '"password"', '"token"'):
        assert forbidden not in content


def test_mooncake_probe_accepts_the_cuda_distribution_alias():
    assert _package_candidates("mooncake-transfer-engine", "13.0") == [
        "mooncake-transfer-engine-npu",
        "mooncake-transfer-engine-rocm",
        "mooncake-transfer-engine-cuda13",
        "mooncake-transfer-engine",
    ]
