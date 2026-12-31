"""Shared chart-release helpers for the Helm install and GPU Service suites."""

import json
import logging
from typing import Generator

import allure

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.helm import HelmCluster, chart_version_for, worker_sets
from e2e.utils.wait import wait_for_any_worker_ready

logger = logging.getLogger(__name__)


def wait_worker_ready(
    helm_cluster: HelmCluster, client: GPUStackClient, timeout: int = 900
) -> dict:
    """Wait for a worker, attaching cluster evidence when it never comes.

    A worker that stays absent is diagnosed from the DaemonSet and pod
    state, which is gone by the time teardown finishes, so the snapshot has
    to be taken right at the timeout. The raw worker rows go in first: a
    registered-but-never-ready worker is only visible there (its state
    field), while the pod itself looks healthy.
    """
    try:
        return wait_for_any_worker_ready(client, timeout=timeout)
    except Exception:
        try:
            allure.attach(
                json.dumps(client.list_workers(), indent=2, default=str),
                name="worker rows at timeout",
                attachment_type=allure.attachment_type.JSON,
            )
        except Exception as e:  # noqa: BLE001 - evidence must never mask the failure
            logger.warning(f"Failed to attach worker rows: {e}")
        attach_failure_evidence(helm_cluster)
        raise


def attach_failure_evidence(helm_cluster: HelmCluster) -> None:
    """Snapshot cluster-side state into the report when an install fails."""
    try:
        allure.attach(
            helm_cluster.failure_evidence(),
            name="k8s failure evidence",
            attachment_type=allure.attachment_type.TEXT,
        )
    except Exception as e:  # noqa: BLE001 - evidence must never mask the failure
        logger.warning(f"Failed to collect k8s failure evidence: {e}")


def install_chart_release(
    helm_cluster: HelmCluster, e2e_config: E2EConfig, enable_worker: bool
) -> str:
    """Install the chart release and wait for the server rollout.

    Returns the chart version installed. On failure the cluster state is
    attached to the report and the error propagates; the release is then
    intentionally left on the host for debugging.
    """
    chart_version = e2e_config.helm.chart_version or chart_version_for(
        e2e_config.upgrade.to_version
    )
    try:
        with allure.step(f"Install chart {chart_version} (worker={enable_worker})"):
            helm_cluster.install_release(
                chart_version, worker_sets(e2e_config.helm, enable_worker)
            )
        with allure.step("Wait for the server rollout to complete"):
            helm_cluster.rollout(f"statefulset/{helm_cluster.config.release}-server")
    except Exception:
        attach_failure_evidence(helm_cluster)
        logger.error(
            "Helm install failed; the release is kept on %s for debugging "
            "(clean up with: helm uninstall %s -n %s)",
            helm_cluster.config.host or "localhost",
            helm_cluster.config.release,
            helm_cluster.config.namespace,
        )
        raise
    return chart_version


def deploy_chart_env(
    helm_cluster: HelmCluster, e2e_config: E2EConfig, enable_worker: bool
) -> Generator[dict, None, None]:
    """Install the chart release and hand the server access to the test.

    Yields {"chart_version", "app_version", "server_url", "password"} and
    removes the release afterwards, unless cleanup is disabled.
    """
    chart_version = install_chart_release(helm_cluster, e2e_config, enable_worker)
    password = helm_cluster.initial_admin_password()
    yield {
        "chart_version": chart_version,
        "app_version": helm_cluster.app_version(chart_version),
        "server_url": helm_cluster.server_url(),
        "password": password,
    }
    if e2e_config.test.cleanup:
        with allure.step("Uninstall the chart release"):
            helm_cluster.cleanup_release()
