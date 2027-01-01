"""Helm chart version upgrade tests on a provisioned k3s cluster.

One class-scoped fixture performs the whole upgrade flow — install the old
chart, seed state (API key, model), snapshot the secrets that must survive,
run helm upgrade — and the three tests assert different sides of that same
upgrade: version/state continuity (H-B1), secret stability (H-B2) and
embedded-database migration (H-B3). The from versions come from the shared
upgrade.source_versions() matrix, the same one the Docker upgrade suite
uses; chart versions are derived from the release tags.

Run with: uv run pytest -c e2e/pytest.ini -m helm_upgrade
"""

import logging
import time
from typing import Generator, List, Set

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig, UpgradeSource, load_config
from e2e.utils.helm import HelmCluster, chart_version_for, worker_sets
from e2e.utils.models import ModelHelper
from e2e.utils.usage import message_text
from e2e.utils.wait import (
    wait_for_model_serving,
    wait_for_server_healthy,
)
from e2e.tests.helm_stack import wait_worker_ready

logger = logging.getLogger(__name__)

# Secrets the chart preserves across upgrades through helm lookup; every
# one of them rotating would invalidate sessions, workers or credentials
_PRESERVED_SECRETS = (
    "registration-token",
    "{release}-jwt-key",
    "{release}-server-bootstrap-password",
    "{release}-tempo-query-tls",
)


def pytest_generate_tests(metafunc):
    """Parametrize the upgrade starting points from the shared matrix."""
    if "upgrade_from" not in metafunc.fixturenames:
        return
    config = load_config(metafunc.config.getoption("--e2e-config"))
    sources = config.upgrade.source_versions()
    metafunc.parametrize(
        "upgrade_from",
        sources,
        ids=[f"from_v{s.version}" for s in sources],
        indirect=True,
        scope="class",
    )


@pytest.fixture(scope="class")
def upgrade_from(request: pytest.FixtureRequest) -> UpgradeSource:
    """Upgrade starting point, parametrized per configured version."""
    return request.param


def _preserved_secret_names(release: str) -> List[str]:
    return [template.format(release=release) for template in _PRESERVED_SECRETS]


def _worker_names(client: GPUStackClient) -> Set[str]:
    return {
        worker.get("name")
        for worker in client.list_workers().get("items", [])
        if worker.get("name")
    }


def _secret_digests(helm_cluster: HelmCluster, release: str) -> dict:
    return {
        name: helm_cluster.secret_digest(name)
        for name in _preserved_secret_names(release)
    }


def _delete_model_quietly(env: dict) -> None:
    """Stop and delete the seeded model, tolerating a dead server."""
    try:
        client = GPUStackClient(
            base_url=env["server_url"],
            admin_password=env["password"],
        )
        with client:
            ModelHelper(client).delete_model_and_wait(env["model"]["id"])
    except Exception as e:  # noqa: BLE001 - teardown must not mask results
        logger.warning(f"Failed to delete the seeded model: {e}")


@pytest.mark.upgrade
@pytest.mark.helm_upgrade
@pytest.mark.slow
class TestHelmChartUpgrade:
    """H-B1/B2/B3: chart upgrade with state, secret and database continuity."""

    @pytest.fixture(scope="class")
    def helm_upgrade_env(
        self,
        helm_cluster: HelmCluster,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ) -> Generator[dict, None, None]:
        """Run install → seed → snapshot → upgrade once for the class."""
        helm = e2e_config.helm
        from_chart = chart_version_for(upgrade_from.version)
        to_chart = helm.chart_version or chart_version_for(
            e2e_config.upgrade.to_version
        )
        seed_model = bool(helm.gpu_vendors)
        env = {
            "from_version": upgrade_from.version,
            "from_chart": from_chart,
            "to_chart": to_chart,
            "to_app_version": helm_cluster.app_version(to_chart),
            "server_url": None,
            "password": None,
            "api_key_value": None,
            "model": None,
            "seeded_model": False,
            "workers_before": set(),
            "secrets_before": {},
            "pvc_before": None,
        }
        try:
            with allure.step(f"Install chart {from_chart} (full stack)"):
                helm_cluster.install_release(
                    from_chart, worker_sets(helm, enable_worker=True)
                )
                helm_cluster.rollout(
                    f"statefulset/{helm_cluster.config.release}-server",
                )
                env["password"] = helm_cluster.initial_admin_password()
                env["server_url"] = helm_cluster.server_url()

            def client_factory() -> GPUStackClient:
                return GPUStackClient(
                    base_url=env["server_url"],
                    admin_password=env["password"],
                )

            with allure.step("Wait for the old server to become healthy"):
                client = client_factory()
                with client:
                    wait_for_server_healthy(client, timeout=600)
                    wait_worker_ready(helm_cluster, client, timeout=900)

            with allure.step("Seed state before the upgrade"):
                client = client_factory()
                with client:
                    api_key = client.create_api_key(
                        name="e2e-helm-upgrade-key",
                        description="Created before the helm upgrade",
                    )
                    env["api_key_value"] = api_key.get("value")
                    assert env["api_key_value"]

                    if seed_model:
                        model_helper = ModelHelper(client)
                        model = model_helper.get_or_deploy_model(
                            repo_id=e2e_config.models.default_model,
                            source=e2e_config.models.source,
                            name="e2e-helm-upgrade-model",
                            backend="vLLM",
                            replicas=1,
                            wait=True,
                            timeout=e2e_config.models.deploy_timeout,
                        )[0]
                        env["model"] = model
                        env["seeded_model"] = True
                        # The gateway can briefly 503 while it syncs the
                        # route to the freshly started backend, so poll
                        # until it serves before asserting on content.
                        wait_for_model_serving(client, model["name"])
                        response = model_helper.verify_model_inference(
                            model_name=model["name"],
                            chat_template_kwargs={"enable_thinking": False},
                        )
                        assert message_text(response["choices"][0]["message"])
                    else:
                        logger.info(
                            "Model seeding skipped: no helm.gpu_vendors "
                            "configured, the CPU worker cannot serve vLLM"
                        )

            with allure.step("Snapshot pre-upgrade state"):
                client = client_factory()
                with client:
                    env["workers_before"] = _worker_names(client)
                env["secrets_before"] = _secret_digests(helm_cluster, helm.release)
                env["pvc_before"] = helm_cluster.pvc_creation_timestamp()
                allure.attach(
                    "\n".join(
                        f"{name}: {digest}"
                        for name, digest in env["secrets_before"].items()
                    ),
                    name="pre-upgrade secret digests",
                    attachment_type=allure.attachment_type.TEXT,
                )

            with allure.step(f"Upgrade the chart to {to_chart}"):
                helm_cluster.upgrade_release(
                    to_chart, worker_sets(helm, enable_worker=True)
                )
                helm_cluster.rollout(
                    f"statefulset/{helm_cluster.config.release}-server"
                )

            with allure.step("Wait for the upgraded server to become healthy"):
                client = client_factory()
                with client:
                    wait_for_server_healthy(client, timeout=600)
        except Exception:
            try:
                allure.attach(
                    helm_cluster.failure_evidence(),
                    name="k8s failure evidence",
                    attachment_type=allure.attachment_type.TEXT,
                )
            except Exception as e:  # noqa: BLE001 - evidence must not mask the failure
                logger.warning(f"Failed to collect k8s failure evidence: {e}")
            raise

        yield env

        with allure.step("Tear down the upgrade environment"):
            if e2e_config.test.cleanup:
                # Also after a failed setup: leftover releases poison the
                # next suite's install with ownership conflicts
                if env.get("model"):
                    _delete_model_quietly(env)
                helm_cluster.cleanup_release()
            else:
                logger.warning(
                    "Leaving the helm upgrade release on %s in place "
                    "(cleanup disabled)",
                    helm_cluster.config.host or "localhost",
                )

    @allure.feature("Upgrade")
    @allure.story("Helm Upgrade")
    @allure.title("Helm upgrade: version, API key, model and worker continuity")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_upgrade_version_and_state(
        self, helm_cluster: HelmCluster, e2e_config: E2EConfig, helm_upgrade_env: dict
    ):
        with allure.step("Verify the server runs the upgraded chart version"):
            client = GPUStackClient(
                base_url=helm_upgrade_env["server_url"],
                admin_password=helm_upgrade_env["password"],
            )
            with client:
                version = client.get_version().get("version", "")
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                # appVersion, not the chart version string: dev charts
                # name themselves 2.3.0-dev.<sha> while the server they
                # pin reports v2.3-dev, so only appVersion is portable
                assert helm_upgrade_env["to_app_version"] in version, (
                    f"Expected version containing "
                    f"{helm_upgrade_env['to_app_version']}, got {version}"
                )

        with allure.step("Verify the pre-upgrade API key still authenticates"):
            key_client = GPUStackClient(
                base_url=helm_upgrade_env["server_url"],
                api_key=helm_upgrade_env["api_key_value"],
            )
            with key_client:
                user = key_client.get_current_user()
                assert user["username"] == "admin"

                if helm_upgrade_env["seeded_model"]:
                    with allure.step(
                        "Verify the pre-upgrade model still serves with the key"
                    ):
                        # The gateway can briefly 503 while it re-syncs the
                        # route to the backend, so poll until it serves.
                        response = wait_for_model_serving(
                            key_client, helm_upgrade_env["model"]["name"]
                        )
                        assert message_text(response["choices"][0]["message"])

        with allure.step("Verify the worker set is unchanged (no re-registration)"):
            client = GPUStackClient(
                base_url=helm_upgrade_env["server_url"],
                admin_password=helm_upgrade_env["password"],
            )
            with client:
                workers_after = _worker_names(client)
            assert workers_after == helm_upgrade_env["workers_before"], (
                f"Worker set changed across the upgrade: "
                f"{helm_upgrade_env['workers_before']} -> {workers_after}"
            )

    @allure.feature("Upgrade")
    @allure.story("Helm Upgrade")
    @allure.title("Helm upgrade: preserved secrets are not rotated")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_upgrade_secrets_stable(
        self, helm_cluster: HelmCluster, e2e_config: E2EConfig, helm_upgrade_env: dict
    ):
        release = e2e_config.helm.release
        with allure.step("Compare every preserved secret with its pre-upgrade digest"):
            digests_after = _secret_digests(helm_cluster, release)
            allure.attach(
                "\n".join(
                    f"{name}: {digest}" for name, digest in digests_after.items()
                ),
                name="post-upgrade secret digests",
                attachment_type=allure.attachment_type.TEXT,
            )
            for name, before in helm_upgrade_env["secrets_before"].items():
                after = digests_after.get(name)
                assert after == before, (
                    f"Secret {name} rotated across the upgrade "
                    f"({before} -> {after})"
                )

        with allure.step("Verify the pre-upgrade admin password still logs in"):
            client = GPUStackClient(
                base_url=helm_upgrade_env["server_url"],
                admin_password=helm_upgrade_env["password"],
            )
            with client:
                assert client.get_current_user()["username"] == "admin"

    @allure.feature("Upgrade")
    @allure.story("Helm Upgrade")
    @allure.title("Helm upgrade: embedded database migrated in place")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_upgrade_database_migrated(
        self, helm_cluster: HelmCluster, e2e_config: E2EConfig, helm_upgrade_env: dict
    ):
        with allure.step("Verify the data PVC was not recreated"):
            pvc_after = helm_cluster.pvc_creation_timestamp()
            assert pvc_after == helm_upgrade_env["pvc_before"], (
                f"Server data PVC changed across the upgrade: "
                f"{helm_upgrade_env['pvc_before']} -> {pvc_after}"
            )

        with allure.step("Verify the server pod stays stable after the rollout"):
            # The startupProbe covers the migration window (~300s); a crash
            # loop right after the rollout means the migration broke the
            # startup path rather than the upgrade machinery.
            assert (
                helm_cluster.restart_count() == 0
            ), "Server pod restarted after the upgrade rollout"
            time.sleep(60)
            assert (
                helm_cluster.restart_count() == 0
            ), "Server pod is crash-looping after the upgrade"

        with allure.step("Verify pre-upgrade rows survived and new writes work"):
            client = GPUStackClient(
                base_url=helm_upgrade_env["server_url"],
                admin_password=helm_upgrade_env["password"],
            )
            with client:
                workers = client.list_workers().get("items", [])
                assert workers, "No worker rows survived the upgrade"

                new_key = client.create_api_key(
                    name="e2e-helm-upgrade-post-key",
                    description="Created after the helm upgrade",
                )
                assert new_key.get("value"), (
                    "Post-upgrade API key creation returned no value; the "
                    "migrated schema rejected the write"
                )
