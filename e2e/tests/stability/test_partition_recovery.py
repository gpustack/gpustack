"""Network-partition recovery between worker and server (gpustack#6636).

A worker that loses its connection to the server without its process
exiting must resume reconciling once connectivity returns: instances flip
to unreachable while the worker is offline and come back to serving
afterwards. The stuck-forever variant of that flip is the regression this
scenario guards.

The scenario deploys its own split stack (server-only container plus a
separate worker container joined via a Docker cluster) because the partition
needs the two roles in separate processes. The split is enforced on the
Docker host by dropping host-originated packets to the server's lan address
and port — the exact path the host-networked worker uses for its watch and
heartbeat — while the test client's inbound traffic arrives through a
different chain and keeps working throughout.
"""

import json
import logging
import shlex
from typing import Optional
from urllib.parse import urlparse

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.docker import DockerError, DockerManager
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import (
    wait_for_any_worker_ready,
    wait_for_condition,
    wait_for_model_ready,
    wait_for_model_serving,
    wait_for_server_healthy,
)

logger = logging.getLogger(__name__)

# The server marks a worker unreachable only after the heartbeat grace
# period elapses (30s interval, 150s grace), and the model reconciler needs
# another pass after the watch reconnects before serving resumes.
PARTITION_EFFECT_TIMEOUT = 420
RECOVERY_TIMEOUT = 600
PARTITION_COMMENT = "gpustack-e2e-partition"


def _clear_partition_rules(docker_manager: DockerManager) -> None:
    """Remove every tagged partition rule on the host, best-effort.

    Matching by comment rather than by this run's (host, port) also finds
    rules left behind by a run whose process was killed before its
    ``finally`` could delete them.
    """
    listing = docker_manager.executor.run(
        ["iptables", "-S", "OUTPUT"], sudo=True, timeout=30, check=False
    )
    if listing.returncode != 0:
        logger.warning(f"Could not list iptables OUTPUT rules: {listing.stdout}")
        return
    for line in listing.stdout.splitlines():
        tokens = shlex.split(line.strip())
        if (
            len(tokens) > 1
            and tokens[0] == "-A"
            and "--comment" in tokens
            and PARTITION_COMMENT in tokens
        ):
            docker_manager.executor.run(
                ["iptables", "-D", *tokens[1:]],
                sudo=True,
                timeout=30,
                check=False,
            )


def _attach_json(data, name: str) -> None:
    allure.attach(
        json.dumps(data, indent=2, default=str),
        name=name,
        attachment_type=allure.attachment_type.JSON,
    )


@pytest.mark.stability
@pytest.mark.slow
@pytest.mark.nvidia
class TestNetworkPartitionRecovery:
    """Instances survive a worker-server network partition and its healing."""

    @pytest.fixture(scope="class")
    def split_stack(
        self,
        request: pytest.FixtureRequest,
        e2e_config: E2EConfig,
    ):
        """Server-only container plus a separate worker and one model."""
        try:
            docker_manager = request.getfixturevalue("docker_manager")
        except DockerError:
            pytest.skip("Docker is unavailable on the test host")

        if not e2e_config.ssh.host:
            pytest.skip(
                "Network partitioning needs iptables on the Docker host; "
                "configure ssh for a remote Docker host"
            )

        admin_password = e2e_config.server.admin_password or "Admin@123"
        port = e2e_config.docker.port or 80

        docker_manager.cleanup_all(include_shared=True)
        _clear_partition_rules(docker_manager)
        request.addfinalizer(lambda: _clear_partition_rules(docker_manager))

        with allure.step("Deploy the split stack"):
            docker_manager.run_server_only(
                bootstrap_password=admin_password,
                extra_args=["--port", str(port)],
            )
            client = GPUStackClient(
                base_url=docker_manager.get_server_url(port=port),
                admin_password=admin_password,
            )
            with client:
                wait_for_server_healthy(client, timeout=300)

                cluster = client.create_cluster(
                    name="e2e-partition-cluster", provider="Docker"
                )
                registration = client.get_registration_token(cluster["id"])
                server_url = registration.get("server_url")
                assert server_url, "Registration command has no server URL"

                # The worker must reach the server exactly where the
                # registration command says, so the partition rule can
                # target that address.
                parsed = urlparse(server_url)
                server_host = parsed.hostname
                server_port = parsed.port or 80

                docker_manager.run_worker(
                    server_url=server_url,
                    token=registration["token"],
                    worker_name="partition",
                )
                worker = wait_for_any_worker_ready(client, timeout=300)

                model_helper = ModelHelper(client)
                model = model_helper.deploy_huggingface_model(
                    repo_id=e2e_config.models.default_model,
                    name=model_name(e2e_config, "e2e-partition-model"),
                    backend="vLLM",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                wait_for_model_ready(client, model["id"], timeout=300)
                wait_for_model_serving(client, model["name"])

                yield {
                    "client": client,
                    "docker_manager": docker_manager,
                    "worker_id": worker["id"],
                    "model": model,
                    "server_host": server_host,
                    "server_port": server_port,
                }

        if e2e_config.test.cleanup:
            docker_manager.cleanup_all(include_shared=True)

    def _iptables(
        self,
        docker_manager: DockerManager,
        action: str,
        server_host: str,
        server_port: int,
    ) -> None:
        docker_manager.executor.run(
            [
                "iptables",
                action,
                "OUTPUT",
                "-d",
                server_host,
                "-p",
                "tcp",
                "--dport",
                str(server_port),
                "-m",
                "comment",
                "--comment",
                PARTITION_COMMENT,
                "-j",
                "DROP",
            ],
            sudo=True,
            timeout=30,
        )

    def _worker_state(self, client: GPUStackClient, worker_id: int) -> str:
        return client.get_worker(worker_id).get("state", "")

    def _instance_state(self, client: GPUStackClient, model_id: int) -> Optional[str]:
        instances = client.list_model_instances(model_id=model_id).get("items", [])
        return instances[0].get("state") if instances else None

    @allure.title("Worker-server partition heals and instances resume serving")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_worker_partition_self_heals(self, split_stack: dict):
        client = split_stack["client"]
        docker_manager = split_stack["docker_manager"]
        server_host = split_stack["server_host"]
        server_port = split_stack["server_port"]
        model = split_stack["model"]

        try:
            with allure.step("Baseline: the model serves through the gateway"):
                response = wait_for_model_serving(client, model["name"])
                assert response["choices"][0]["message"]["content"]

            with allure.step("Cut the worker off from the server"):
                self._iptables(docker_manager, "-I", server_host, server_port)
                # Heartbeat loss flips the worker to not_ready (sticky
                # "Heartbeat lost" state); unreachable is reserved for the
                # server failing the worker's own healthz port. Either
                # degradation proves the partition took effect.
                wait_for_condition(
                    lambda: self._worker_state(client, split_stack["worker_id"])
                    in ("not_ready", "unreachable"),
                    timeout=PARTITION_EFFECT_TIMEOUT,
                    interval=10,
                    description="worker to degrade during the partition",
                )
                _attach_json(
                    {
                        "worker": self._worker_state(client, split_stack["worker_id"]),
                        "instance": self._instance_state(client, model["id"]),
                    },
                    "states during the partition",
                )

            with allure.step("Restore connectivity"):
                self._iptables(docker_manager, "-D", server_host, server_port)

            with allure.step("Worker, instance and serving self-heal"):
                wait_for_condition(
                    lambda: self._worker_state(client, split_stack["worker_id"])
                    == "ready",
                    timeout=RECOVERY_TIMEOUT,
                    interval=10,
                    description="worker to return to ready after the partition",
                )
                wait_for_model_ready(client, model["id"], timeout=RECOVERY_TIMEOUT)
                response = wait_for_model_serving(
                    client, model["name"], timeout=RECOVERY_TIMEOUT
                )
                assert response["choices"][0]["message"]["content"]

        finally:
            _clear_partition_rules(docker_manager)
