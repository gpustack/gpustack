"""
Test Case: Legacy data migration upgrade (pre-v2.0 SQLite → v2 PostgreSQL)

Covers the documented migration path from GPUStack v0.7.x (embedded
SQLite) to v2.x (embedded PostgreSQL) with GPUSTACK_DATA_MIGRATION=true.
Without the flag the new server initializes a fresh database and every
credential from the old installation is lost, so the suite verifies the
import runs, the migrated API key keeps working, the worker identity
survives, and both the migrated key and a newly created key can serve
inference on a model deployed after the migration.
"""

import logging
import time

import allure
import pytest

from e2e.tests.upgrade.test_upgrade import (
    _admin_client_factory,
    _cleanup_models,
    _prepare_data_dir,
    _release_data_dir,
)
from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig, UpgradeSource, load_config
from e2e.utils.docker import DockerManager
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper
from e2e.utils.usage import message_text
from e2e.utils.wait import (
    wait_for_any_worker_ready,
    wait_for_model_serving,
    wait_for_server_healthy,
)

logger = logging.getLogger(__name__)

_SOURCES = {}

# Enables the SQLite → embedded-PostgreSQL import on the target version's
# first boot. Must only be set on the post-upgrade container.
_MIGRATION_ENV = {"GPUSTACK_DATA_MIGRATION": "true"}


def pytest_generate_tests(metafunc):
    if "legacy_upgrade_from" not in metafunc.fixturenames:
        return
    if "legacy" not in _SOURCES:
        config = load_config(metafunc.config.getoption("--e2e-config"))
        _SOURCES["legacy"] = config.upgrade.legacy_source_versions()
    sources = _SOURCES["legacy"]
    metafunc.parametrize(
        "legacy_upgrade_from",
        sources,
        ids=[f"from_v{s.version}" for s in sources],
        indirect=True,
        scope="class",
    )


def _identity_names(response: dict, field: str) -> list:
    return sorted(item.get(field) for item in response.get("items", []))


@allure.feature("Upgrade")
@allure.story("Legacy Data Migration")
class TestLegacyDataMigration:
    """Pre-v2.0 (embedded SQLite) to v2 data-migration upgrade tests."""

    @pytest.fixture(scope="class")
    def legacy_upgrade_from(self, request: pytest.FixtureRequest) -> UpgradeSource:
        """Migration starting point, parametrized per configured version."""
        return request.param

    @pytest.fixture(scope="class")
    def legacy_upgrade_env(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        legacy_upgrade_from: UpgradeSource,
    ):
        """Prepare the legacy migration test environment."""
        docker_manager.cleanup_all(include_shared=True)

        admin_password = e2e_config.server.admin_password or "Admin@123"
        data_dir = "/home/seal/gpustack-e2e/legacy-migration-data"

        docker_manager.pull_image(legacy_upgrade_from.image)
        docker_manager.pull_image(e2e_config.upgrade.to_image)

        _prepare_data_dir(docker_manager, legacy_upgrade_from.image, data_dir)

        env = {
            "from_version": legacy_upgrade_from.version,
            "from_image": legacy_upgrade_from.image,
            "to_version": e2e_config.upgrade.to_version,
            "to_image": e2e_config.upgrade.to_image,
            "password": admin_password,
            "data_dir": data_dir,
            "server_url": docker_manager.get_server_url(),
        }

        yield env

        if e2e_config.test.cleanup:
            _cleanup_models(env)
            docker_manager.cleanup_all()
        _release_data_dir(docker_manager, e2e_config.upgrade.to_image, data_dir)

    @allure.title(
        "Legacy data migration: API key and worker survive, "
        "old and new keys serve inference on a new model"
    )
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_legacy_data_migration(
        self,
        legacy_upgrade_env,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        env = legacy_upgrade_env
        admin_client_factory = _admin_client_factory(env)

        with allure.step(f"Deploy legacy version {env['from_version']} (all-in-one)"):
            with allure.step(f"Start all-in-one container from {env['from_image']}"):
                # --enable-worker was introduced in 2.0.1; legacy images
                # reject it and run their embedded worker by default.
                docker_manager.run_allinone(
                    bootstrap_password=env["password"],
                    image=env["from_image"],
                    data_dir=env["data_dir"],
                    enable_worker=False,
                )
                time.sleep(e2e_config.docker.startup_wait)

            with allure.step("Verify server is healthy and version matches"):
                # Pre-v2.0 servers have no /auth/login; authenticate with
                # HTTP basic auth for the legacy-phase management calls.
                legacy_admin = GPUStackClient(
                    base_url=env["server_url"],
                    admin_password=env["password"],
                    basic_auth=True,
                )
                with legacy_admin:
                    wait_for_server_healthy(legacy_admin, timeout=300)
                    version = legacy_admin.get_version()
                    allure.attach(
                        str(version),
                        name="server version",
                        attachment_type=allure.attachment_type.TEXT,
                    )
                    assert env["from_version"] in version.get(
                        "version", ""
                    ), f"Expected version {env['from_version']}"

        with allure.step("Create API key and record identities before migration"):
            with legacy_admin:
                with allure.step("Wait for worker to be ready"):
                    wait_for_any_worker_ready(legacy_admin, timeout=300)

                with allure.step("Create API key"):
                    api_key = legacy_admin.create_api_key_legacy(
                        name="e2e-legacy-migration-key",
                        description="Created before migration",
                    )
                    env["old_api_key_id"] = api_key["id"]
                    env["old_api_key_value"] = api_key.get("value")
                    assert env["old_api_key_value"]

                env["pre_migration_identities"] = {
                    "api_keys": _identity_names(
                        legacy_admin.list_api_keys_legacy(), "name"
                    ),
                    "users": _identity_names(
                        legacy_admin.list_users_legacy(), "username"
                    ),
                    "workers": _identity_names(
                        legacy_admin.list_workers_legacy(), "name"
                    ),
                }
                allure.attach(
                    str(env["pre_migration_identities"]),
                    name="identities before migration",
                    attachment_type=allure.attachment_type.TEXT,
                )

        with allure.step("Perform migration upgrade"):
            container_name = docker_manager._get_container_name("allinone")

            with allure.step("Stop and remove legacy container"):
                docker_manager.stop_container(container_name)
                docker_manager.remove_container(container_name)

            with allure.step(
                f"Start all-in-one container from {env['to_image']} "
                "with GPUSTACK_DATA_MIGRATION=true"
            ):
                docker_manager.run_allinone(
                    bootstrap_password=env["password"],
                    image=env["to_image"],
                    data_dir=env["data_dir"],
                    env=_MIGRATION_ENV,
                )
                time.sleep(e2e_config.docker.startup_wait)

        with allure.step("Verify migration ran and server is on the target version"):
            with allure.step("Verify migration log output"):
                logs = docker_manager.get_container_logs(container_name, tail=2000)
                allure.attach(
                    logs,
                    name="container logs after migration",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert "has migrated" in logs, (
                    "No per-table migration lines in container logs; "
                    "the SQLite import did not run"
                )
                assert (
                    "Migration completed successfully" in logs
                ), "Migration did not report success in container logs"

            with allure.step("Verify server is healthy and version matches"):
                client = admin_client_factory()
                with client:
                    wait_for_server_healthy(client, timeout=600)
                    time.sleep(10)
                    version = client.get_version()
                    allure.attach(
                        str(version),
                        name="server version",
                        attachment_type=allure.attachment_type.TEXT,
                    )
                    actual = version.get("version", "")
                    expected_tag = env["to_image"].rsplit(":", 1)[-1]
                    assert env["to_version"] in actual or expected_tag in actual, (
                        f"Server did not come up on the target version after "
                        f"the migration: expected {env['to_version']} "
                        f"(image tag {expected_tag}), got {actual}"
                    )

            with allure.step("Activate enterprise license if required"):
                client = admin_client_factory()
                with client:
                    ensure_server_licensed(client, e2e_config)

        with allure.step("Verify pre-migration API key authenticates"):
            key_client = GPUStackClient(
                base_url=env["server_url"],
                api_key=env["old_api_key_value"],
            )
            with key_client:
                user = key_client.get_current_user()
                assert user["username"] == "admin", (
                    f"Pre-migration API key resolved to unexpected user: "
                    f"{user.get('username')}"
                )

        with allure.step("Verify identities are preserved across the migration"):
            client = admin_client_factory()
            with client:
                post_identities = {
                    "api_keys": _identity_names(client.list_api_keys(), "name"),
                    "users": _identity_names(client.list_users(), "username"),
                    "workers": _identity_names(client.list_workers(), "name"),
                }
                allure.attach(
                    str(post_identities),
                    name="identities after migration",
                    attachment_type=allure.attachment_type.TEXT,
                )
                for kind in ("api_keys", "users", "workers"):
                    pre = env["pre_migration_identities"][kind]
                    post = post_identities[kind]
                    assert all(name in post for name in pre), (
                        f"{kind} lost across the migration: " f"{pre} -> {post}"
                    )

        with allure.step("Verify migrated worker returns to ready"):
            client = admin_client_factory()
            with client:
                wait_for_any_worker_ready(client, timeout=600)
                workers = client.list_workers().get("items", [])
                pre_workers = env["pre_migration_identities"]["workers"]
                migrated = [w for w in workers if w.get("name") in pre_workers]
                assert migrated, (
                    f"No migrated worker from {pre_workers} found after "
                    f"the migration: {workers}"
                )
                for worker in migrated:
                    assert worker.get("state") == "ready", (
                        f"Migrated worker {worker.get('name')} did not "
                        f"return to ready: state={worker.get('state')}"
                    )

        with allure.step("Deploy new model after migration"):
            client = admin_client_factory()
            with client:
                model_helper = ModelHelper(client)
                model = model_helper.deploy_model(
                    repo_id=e2e_config.models.default_model,
                    source=e2e_config.models.source,
                    name="e2e-legacy-migration-model",
                    backend="vLLM",
                    backend_version=resolve_backend_version(e2e_config, "vLLM"),
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                env["new_model_id"] = model["id"]
                env["new_model_name"] = model["name"]

        with allure.step("Verify pre-migration API key infers on the new model"):
            key_client = GPUStackClient(
                base_url=env["server_url"],
                api_key=env["old_api_key_value"],
            )
            with key_client:
                with allure.step("Verify the model is listed"):
                    models = key_client.openai_list_models()
                    model_ids = [m.get("id") for m in models.get("data", [])]
                    assert env["new_model_name"] in model_ids, (
                        f"New model not visible to the pre-migration key: "
                        f"{model_ids}"
                    )

                with allure.step("Verify chat completion"):
                    response = wait_for_model_serving(key_client, env["new_model_name"])
                    assert message_text(response["choices"][0]["message"])

        with allure.step("Verify API key created after migration works"):
            client = admin_client_factory()
            with allure.step("Create API key on migrated server"):
                with client:
                    new_key = client.create_api_key(
                        name="e2e-legacy-migration-new-key",
                        description="Created after migration",
                    )
                    assert new_key["id"] > 0
                    assert new_key.get("value")

            new_key_client = GPUStackClient(
                base_url=env["server_url"],
                api_key=new_key["value"],
            )
            with new_key_client:
                with allure.step("Verify the model is listed"):
                    models = new_key_client.openai_list_models()
                    model_ids = [m.get("id") for m in models.get("data", [])]
                    assert env["new_model_name"] in model_ids, (
                        f"New model not visible to the post-migration key: "
                        f"{model_ids}"
                    )

                with allure.step("Verify chat completion"):
                    response = wait_for_model_serving(
                        new_key_client, env["new_model_name"]
                    )
                    assert message_text(response["choices"][0]["message"])
