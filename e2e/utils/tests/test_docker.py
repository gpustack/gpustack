"""Unit tests for Docker gateway port configuration."""

import subprocess
from unittest.mock import Mock

from e2e.utils.config import load_config
from e2e.utils.docker import DockerManager


def _manager() -> DockerManager:
    manager = DockerManager.__new__(DockerManager)
    manager.image = "gpustack/gpustack:dev"
    manager.cache_dir = "/tmp/cache"
    manager.runtime = ""
    manager.use_sudo = False
    manager.executor = Mock()
    manager._run_command = Mock(
        return_value=subprocess.CompletedProcess(
            args=[], returncode=0, stdout="container-id\n", stderr=""
        )
    )
    return manager


def test_custom_gateway_port_is_passed_to_the_container():
    manager = _manager()

    manager.run_allinone(
        container_name="test-server",
        runtime="",
        privileged=False,
        mount_docker_sock=False,
        server_port=8088,
    )

    command = manager._run_command.call_args.args[0]
    port_index = command.index("--port")
    assert command[port_index + 1] == "8088"


def test_default_gateway_port_keeps_the_existing_command():
    manager = _manager()

    manager.run_allinone(
        container_name="test-server",
        runtime="",
        privileged=False,
        mount_docker_sock=False,
    )

    command = manager._run_command.call_args.args[0]
    assert "--port" not in command


def test_docker_port_environment_override(tmp_path, monkeypatch):
    monkeypatch.setenv("E2E_DOCKER_PORT", "8088")

    config_file = tmp_path / "config.yaml"
    config_file.write_text("{}")
    config = load_config(str(config_file))

    assert config.docker.port == 8088


def _docker_commands(stdout_by_format):
    """Mock _run_command dispatching on the template passed via -f."""

    def _dispatch(command, **kwargs):
        fmt = command[command.index("-f") + 1]
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=stdout_by_format[fmt],
            stderr="",
        )

    return Mock(side_effect=_dispatch)


def test_inspect_container_separates_image_id_from_registry_digest():
    manager = _manager()
    manager._run_command = _docker_commands(
        {
            "{{.Config.Image}}\t{{.Image}}": (
                "gpustack/gpustack:dev\tsha256:local-id\n"
            ),
            "{{json .RepoDigests}}": ('["gpustack/gpustack@sha256:registry-digest"]\n'),
        }
    )

    inspected = manager.inspect_container("server")

    assert inspected == {
        "image": "gpustack/gpustack:dev",
        "image_id": "sha256:local-id",
        "image_digest": "sha256:registry-digest",
    }


def test_inspect_container_digest_is_empty_without_repo_digests():
    manager = _manager()
    manager._run_command = _docker_commands(
        {
            "{{.Config.Image}}\t{{.Image}}": (
                "gpustack/gpustack:dev\tsha256:local-id\n"
            ),
            "{{json .RepoDigests}}": "[]\n",
        }
    )

    inspected = manager.inspect_container("server")

    assert inspected["image_digest"] == ""


def test_inspect_container_tolerates_digest_query_failure():
    manager = _manager()
    manager._run_command = Mock(
        side_effect=[
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout="gpustack/gpustack:dev\tsha256:local-id\n",
                stderr="",
            ),
            subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout="",
                stderr="no such image",
            ),
        ]
    )

    inspected = manager.inspect_container("server")

    assert inspected["image_digest"] == ""


def test_docker_redact_secrets_masks_tokens_and_passwords():
    from e2e.utils.docker import _redact_secrets

    original = [
        "docker",
        "run",
        "img",
        "--bootstrap-password",
        "pw-secret",
        "--token=tok-secret",
        "--database-url",
        "postgres://secret",
        "--env",
        "FOO=bar",
    ]
    redacted = _redact_secrets(original)
    text = " ".join(redacted)
    assert "pw-secret" not in text
    assert "tok-secret" not in text
    assert "postgres://secret" not in text
    assert "--token=***" in redacted
    assert "FOO=bar" in redacted
    assert "pw-secret" in original  # input list not mutated
