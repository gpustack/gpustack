"""Helm chart installation tests on a provisioned k3s cluster.

Covers the two P0 installation shapes: the server-only default install
(H-A1) and the full stack with workers and the operator (H-A2). The
cluster comes from the ``helm_cluster`` session fixture (script-installed
k3s or an existing one on the host); each test class installs and removes
its own chart release.

Run with: uv run pytest -c e2e/pytest.ini -m helm_install
"""

import logging

import allure
import httpx
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.helm import HelmCluster
from e2e.utils.wait import wait_for_server_healthy
from e2e.tests.helm_stack import deploy_chart_env, wait_worker_ready

logger = logging.getLogger(__name__)


def _probe_direct(helm_cluster: HelmCluster) -> None:
    """Probe /healthz and /readyz on the server pod itself.

    Runs the check inside the pod with python3 (always present in the
    server image), bypassing the gateway: this proves the server workload
    and its probe wiring, independently of the ingress chain.
    """

    def probe(path: str) -> int:
        result = helm_cluster.kubectl(
            [
                "exec",
                helm_cluster.server_pod(),
                "-n",
                helm_cluster.config.namespace,
                "--",
                "python3",
                "-c",
                f"import urllib.request;print(urllib.request.urlopen("
                f"'http://localhost:30080{path}').status)",
            ]
        )
        return int(result.stdout.strip())

    assert probe("/healthz") == 200, "server /healthz is not 200 in-pod"
    assert probe("/readyz") == 200, "server /readyz is not 200 in-pod"


@pytest.mark.installation
@pytest.mark.helm_install
@pytest.mark.slow
class TestHelmServerOnlyInstall:
    """H-A1: server-only default chart install."""

    @pytest.fixture(scope="class")
    def helm_env(self, helm_cluster: HelmCluster, e2e_config):
        """Server-only chart release on the session's k3s cluster."""
        yield from deploy_chart_env(helm_cluster, e2e_config, enable_worker=False)

    @allure.feature("Installation")
    @allure.story("Helm Install")
    @allure.title("Helm server-only install: rollout, admin login, version pin")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_server_only_install(self, helm_cluster: HelmCluster, helm_env: dict):
        with allure.step("Wait for the server to become healthy via the gateway"):
            client = GPUStackClient(
                base_url=helm_env["server_url"],
                admin_password=helm_env["password"],
            )
            with client:
                wait_for_server_healthy(client, timeout=600)

                with allure.step("Verify the version matches the chart appVersion"):
                    # appVersion, not the chart version string: dev charts
                    # name themselves 2.3.0-dev.<sha> while the server they
                    # pin reports v2.3-dev, so only appVersion is portable
                    version = client.get_version().get("version", "")
                    allure.attach(
                        str(version),
                        name="server version",
                        attachment_type=allure.attachment_type.TEXT,
                    )
                    assert helm_env["app_version"] in version, (
                        f"Expected version containing {helm_env['app_version']}, "
                        f"got {version}"
                    )

        with allure.step("Probe /healthz and /readyz inside the server pod"):
            _probe_direct(helm_cluster)

        with allure.step("Verify the UI answers through the gateway ingress"):
            response = httpx.get(f"{helm_env['server_url']}/", timeout=30)
            assert (
                response.status_code == 200
            ), f"Gateway UI returned {response.status_code}"


@pytest.mark.installation
@pytest.mark.helm_install
@pytest.mark.slow
class TestHelmFullStackInstall:
    """H-A2: full stack with worker and operator."""

    @pytest.fixture(scope="class")
    def helm_env(self, helm_cluster: HelmCluster, e2e_config):
        """Full-stack chart release (workers enabled) on the k3s cluster."""
        yield from deploy_chart_env(helm_cluster, e2e_config, enable_worker=True)

    @allure.feature("Installation")
    @allure.story("Helm Install")
    @allure.title("Helm full-stack install: operator, CRDs, APIServices, worker")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_full_stack_install(self, helm_cluster: HelmCluster, helm_env: dict):
        # One client for the whole test: the worker wait below polls for
        # many minutes, and a client closed by an earlier `with` block
        # turns that wait into a silent sleep (its poll errors are logged
        # at debug level)
        with GPUStackClient(
            base_url=helm_env["server_url"],
            admin_password=helm_env["password"],
        ) as client:
            with allure.step("Wait for the server to become healthy"):
                wait_for_server_healthy(client, timeout=600)

            with allure.step("Wait for the operator CRDs to be established"):
                helm_cluster.wait_crds_established()

            with allure.step("Wait for the aggregated APIServices to be available"):
                helm_cluster.wait_apiservices_available()

            with allure.step("Wait for a Kubernetes worker to register as ready"):
                # The chart worker's first heartbeat can lag its
                # registration by several minutes on this stack, so the
                # budget covers a slow READY flip, not just the pod start
                worker = wait_worker_ready(helm_cluster, client, timeout=1800)
                assert worker.get("provider") == "Kubernetes", (
                    f"Expected a Kubernetes worker, got provider "
                    f"{worker.get('provider')!r}"
                )
