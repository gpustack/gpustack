"""
Test Case 8: Version upgrade - verify API key and model compatibility

The upgrade flow is verified against both the embedded database and the
supported external databases (PostgreSQL, MySQL, openGauss, OceanBase).
"""

import logging
import re
import time
from typing import Callable, Generator, List, Optional
from datetime import date, datetime
import json

import allure
import pytest

from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig, UpgradeSource, load_config
from e2e.utils.docker import DockerManager
from e2e.utils.k8s import K8sManager
from e2e.utils.ssh import ExecutorError
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper
from e2e.utils.usage import (
    message_text,
    send_billable_requests,
    wait_for_usage_requests,
)
from e2e.utils.wait import (
    WaitTimeoutError,
    check_model_instances_health,
    wait_for_any_worker_ready,
    wait_for_model_serving,
    wait_for_server_healthy,
    wait_for_model_ready,
)

logger = logging.getLogger(__name__)


_SOURCES = {}

# Attributed requests driven through the pre-upgrade API key; the same
# number must be readable from the usage aggregate after the upgrade.
_UPGRADE_USAGE_REQUESTS = 3

# Source versions confirmed to predate the benchmark API; only these may
# downgrade the benchmark-history check on a 404/405. Empty for now: the
# P0 source versions are expected to have the API, so a 404/405 there is
# a regression and must fail the upgrade path. Register a version here
# only once it is verified unsupported, and downgrade A5 to PARTIAL in
# the plan for legs upgrading from it.
_BENCHMARK_API_ABSENT_FROM = frozenset()

# Source versions confirmed to predate the usage query API; only these may
# downgrade the exact usage reconciliation on a 404/405. Register a version
# here only once it is verified unsupported, and downgrade A1 to PARTIAL in
# the plan for legs upgrading from it.
_USAGE_API_ABSENT_FROM = frozenset({"2.1.2"})


def pytest_generate_tests(metafunc):
    if "upgrade_from" not in metafunc.fixturenames:
        return
    kind = getattr(metafunc.cls, "_upgrade_source_kind", "embedded")
    # External database classes may each upgrade from their own versions.
    database = getattr(metafunc.cls, "_external_db_name", None)
    key = (kind, database)
    if key not in _SOURCES:
        config = load_config(metafunc.config.getoption("--e2e-config"))
        if kind == "external_db":
            _SOURCES[key] = config.upgrade.external_db_source_versions(database)
        elif kind == "k8s_cluster":
            _SOURCES[key] = config.upgrade.k8s_cluster_source_versions()
        else:
            _SOURCES[key] = config.upgrade.source_versions()
    sources = _SOURCES[key]
    metafunc.parametrize(
        "upgrade_from",
        sources,
        ids=[f"from_v{s.version}" for s in sources],
        indirect=True,
        scope="class",
    )


def _pause_before_chat_if_legacy_version(client: GPUStackClient) -> None:
    """Give pre-2.3.0 servers a moment after model readiness.

    Versions before 2.3.0 report a model ready before the inference backend
    actually serves requests, so chatting immediately can fail.
    """
    version = client.get_version().get("version", "")
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    if match and tuple(int(part) for part in match.groups()) < (2, 3, 0):
        logger.info(
            f"Server version {version} predates 2.3.0, "
            "waiting 3s for the model to actually serve"
        )
        time.sleep(3)


def _cleanup_models(upgrade_env: dict) -> None:
    """Stop and delete test models, waiting for GPU resources to free."""
    client = GPUStackClient(
        base_url=upgrade_env["server_url"],
        admin_password=upgrade_env["password"],
    )
    try:
        with client:
            model_helper = ModelHelper(client)
            for model_id in (
                upgrade_env.get("old_model_id"),
                upgrade_env.get("new_model_id"),
            ):
                if model_id is None:
                    continue
                try:
                    model_helper.stop_model(model_id, wait=True)
                    model_helper.delete_model_and_wait(model_id)
                except Exception as e:
                    logger.warning(f"Failed to clean up model {model_id}: {e}")
    except Exception as e:
        logger.warning(f"Failed to connect for model cleanup: {e}")


def _verify_api_key_works(
    upgrade_env: dict, admin_client_factory, api_key_value: str
) -> None:
    """Verify an API key authenticates and can chat with the old model."""
    # Readiness and health checks are management-API calls; a key
    # created before multi-tenancy is scoped to its owner's personal
    # principal and cannot see Platform-Org-owned model rows, so run
    # the setup with an admin session and reserve the key itself for
    # authentication and inference.
    if upgrade_env.get("old_model_id"):
        with allure.step("Wait for pre-upgrade model to be ready"):
            admin_client = admin_client_factory()
            with admin_client:
                wait_for_model_ready(
                    admin_client,
                    upgrade_env["old_model_id"],
                    timeout=300,
                )
                check_model_instances_health(admin_client, upgrade_env["old_model_id"])

    client = GPUStackClient(
        base_url=upgrade_env["server_url"],
        api_key=api_key_value,
    )

    with client:
        with allure.step("Verify API key authentication"):
            user = client.get_current_user()
            assert user["username"] == "admin"

        if not upgrade_env.get("old_model_name"):
            logger.info("No old model deployed, skipping inference check")
            return

        with allure.step("Verify inference with API key"):
            # The gateway can return 503 right after the upgrade while it
            # re-syncs the route to the backend, so poll until the model
            # actually serves instead of failing on the first attempt.
            response = wait_for_model_serving(
                client,
                upgrade_env["old_model_name"],
            )
            assert message_text(response["choices"][0]["message"])


def _admin_client_factory(upgrade_env: dict) -> Callable[[], GPUStackClient]:
    """Factory for admin clients against the current server.

    Each call builds a fresh client so sessions stay short-lived across
    the upgrade, where the server container is replaced mid-class.
    """

    def create() -> GPUStackClient:
        return GPUStackClient(
            base_url=upgrade_env["server_url"],
            admin_password=upgrade_env["password"],
        )

    return create


def _resource_identities(client: GPUStackClient) -> dict:
    """Stable identity tuples of the resources an upgrade must carry over.

    Row counts cannot distinguish preservation from replacement — a
    dropped-and-recreated row would still count — so each resource is
    keyed by its identifiers and defining attributes instead.
    """

    def _identity_tuples(response: dict, *fields: str) -> list:
        return sorted(
            tuple(item.get(field) for field in fields)
            for item in response.get("items", [])
        )

    return {
        "models": _identity_tuples(client.list_models(), "id", "name", "backend"),
        "api_keys": _identity_tuples(client.list_api_keys(), "id", "name"),
        "model_routes": _identity_tuples(client.list_model_routes(), "id", "name"),
        "benchmarks": _identity_tuples(client.list_benchmarks(), "id", "name"),
    }


def _create_upgrade_benchmark(
    client: GPUStackClient, model_id: int, from_version: str
) -> Optional[int]:
    """Create a small benchmark row on the pre-upgrade server, if supported.

    The row (and the run it starts) is what the post-upgrade readability
    check reads back. The downgrade surface is doubly registered: only
    404/405 counts as "API absent", and only for source versions listed
    in ``_BENCHMARK_API_ABSENT_FROM``. Anything else — a 404 on a version
    expected to have the API, a validation error, a server error — is a
    real defect and fails the upgrade path instead of masquerading as a
    version gap.
    """
    instances = client.list_model_instances(model_id=model_id)
    items = instances.get("items", [])
    if not items:
        raise AssertionError(
            f"Model {model_id} has no instances on the pre-upgrade server; "
            f"cannot create the benchmark history row"
        )
    # Older servers (e.g. 2.1.2) enforce benchmarks.cluster_id NOT NULL
    # without defaulting it from the model, so pin it explicitly.
    model = client.get_model(model_id)
    cluster_id = model.get("cluster_id")
    try:
        benchmark = client.create_benchmark(
            name=f"e2e-upgrade-benchmark-{from_version}",
            model_id=model_id,
            model_instance_name=items[0]["name"],
            dataset_name="Random",
            dataset_input_tokens=64,
            dataset_output_tokens=16,
            **({"cluster_id": cluster_id} if cluster_id is not None else {}),
        )
    except GPUStackClientError as e:
        if (
            e.status_code not in (404, 405)
            or from_version not in _BENCHMARK_API_ABSENT_FROM
        ):
            raise
        logger.warning(
            f"Benchmark API not present on {from_version} "
            f"(HTTP {e.status_code}); the registered downgrade skips the "
            f"benchmark history check"
        )
        return None
    return benchmark["id"]


def _snapshot_usage_before_upgrade(
    admin_client_factory: Callable[[], GPUStackClient], upgrade_env: dict
) -> None:
    """Settle and snapshot the pre-upgrade usage rows of the old key.

    Usage rollups are flushed on a periodic cadence after the gateway pushes
    its metrics, so confirm the rows are queryable before the container is
    replaced — otherwise a collector race would look like upgrade data loss.
    The settled counts become the snapshot the post-upgrade reconciliation
    compares exactly, which catches double aggregation and token miscounts,
    not only lost rows. A failed snapshot fails the flow: silently falling
    back to weaker presence assertions would repaint a broken aggregate (or
    a broken usage API) as a pass. The downgrade surface is doubly
    registered: only 404/405 counts as "API absent", and only for source
    versions listed in ``_USAGE_API_ABSENT_FROM`` — their legs then skip the
    exact reconciliation and downgrade A1 to PARTIAL in the plan.
    """
    try:
        item, _ = wait_for_usage_requests(
            admin_client_factory(),
            min_requests=upgrade_env["pre_upgrade_usage_requests"],
            api_key_id=upgrade_env["old_api_key_id"],
            # Source releases without the faster flush cadence land their
            # first rollup well after 90s; the snapshot only needs the rows
            # to exist before the container is replaced, not promptly.
            timeout=300,
        )
    except GPUStackClientError as e:
        if (
            e.status_code not in (404, 405)
            or upgrade_env["from_version"] not in _USAGE_API_ABSENT_FROM
        ):
            raise AssertionError(
                f"Could not snapshot usage rows on the pre-upgrade server; "
                f"the exact reconciliation cannot proceed safely: {e}"
            ) from e
        logger.warning(
            f"Usage query API not present on {upgrade_env['from_version']} "
            f"(HTTP {e.status_code}); the registered downgrade skips the "
            f"exact usage reconciliation"
        )
        upgrade_env["pre_upgrade_usage_snapshot"] = None
        return
    except WaitTimeoutError as e:
        raise AssertionError(
            f"Could not snapshot usage rows on the pre-upgrade server; "
            f"the exact reconciliation cannot proceed safely: {e}"
        ) from e
    upgrade_env["pre_upgrade_usage_snapshot"] = {
        "api_requests": item["api_requests"],
        "total_tokens": item["total_tokens"],
    }
    upgrade_env["pre_upgrade_usage_date"] = date.today().isoformat()


def _run_upgrade_flow(
    upgrade_env: dict,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    db_label: str,
    extra_args: Optional[List[str]] = None,
    verify_db_data: Optional[Callable[[], None]] = None,
) -> None:
    """Run the version upgrade flow and verify compatibility afterwards.

    Args:
        db_label: Database backing the deployment, shown in Allure steps,
            e.g. "embedded database" or "external PostgreSQL".
        extra_args: Extra GPUStack arguments for both the old and the new
            container, e.g. --database-url for an external database.
        verify_db_data: Optional callable checking that GPUStack data is
            stored in the external database after the upgrade.
    """
    admin_client_factory = _admin_client_factory(upgrade_env)

    with allure.step(f"Deploy old version with {db_label} (all-in-one)"):
        with allure.step(
            f"Start all-in-one container from {upgrade_env['from_image']}"
        ):
            docker_manager.run_allinone(
                bootstrap_password=upgrade_env["password"],
                image=upgrade_env["from_image"],
                data_dir=upgrade_env["data_dir"],
                extra_args=extra_args,
            )
            time.sleep(e2e_config.docker.startup_wait)

        with allure.step("Verify server is healthy and version matches"):
            client = admin_client_factory()
            with client:
                wait_for_server_healthy(client, timeout=300)
                version = client.get_version()
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert upgrade_env["from_version"] in version.get(
                    "version", ""
                ), f"Expected version {upgrade_env['from_version']}"

        with allure.step("Activate enterprise license if required"):
            # Enterprise servers at 2.3.1 or later restrict most API
            # operations until a license is imported.
            client = admin_client_factory()
            with client:
                ensure_server_licensed(client, e2e_config)

    with allure.step("Create API key and model before upgrade"):
        client = admin_client_factory()
        with client:
            with allure.step("Create API key"):
                api_key = client.create_api_key(
                    name="e2e-upgrade-test-key",
                    description="Created before upgrade",
                )
                # Save API key value for post-upgrade verification
                upgrade_env["old_api_key_id"] = api_key["id"]
                upgrade_env["old_api_key_value"] = api_key.get("value")
                assert upgrade_env["old_api_key_value"]

            model_helper = ModelHelper(client)

            with allure.step("Wait for worker to be ready"):
                wait_for_any_worker_ready(client, timeout=300)

            with allure.step(f"Deploy model {e2e_config.models.default_model}"):
                model = model_helper.deploy_huggingface_model(
                    repo_id=e2e_config.models.default_model,
                    name="e2e-upgrade-test-model",
                    backend="vLLM",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                upgrade_env["old_model_id"] = model["id"]
                upgrade_env["old_model_name"] = model["name"]
                _pause_before_chat_if_legacy_version(client)

            with allure.step("Verify model inference before upgrade"):
                response = model_helper.verify_model_inference(model_name=model["name"])
                assert message_text(response["choices"][0]["message"])

    with allure.step("Generate attributed usage before upgrade"):
        key_client = GPUStackClient(
            base_url=upgrade_env["server_url"],
            api_key=upgrade_env["old_api_key_value"],
        )
        with key_client:
            upgrade_env["pre_upgrade_usage_requests"] = send_billable_requests(
                key_client,
                upgrade_env["old_model_name"],
                _UPGRADE_USAGE_REQUESTS,
            )
        assert (
            upgrade_env["pre_upgrade_usage_requests"] == _UPGRADE_USAGE_REQUESTS
        ), "Pre-upgrade usage traffic was not fully delivered"
        _snapshot_usage_before_upgrade(admin_client_factory, upgrade_env)

    with allure.step("Record pre-upgrade state for reconciliation"):
        client = admin_client_factory()
        with client:
            upgrade_env["old_benchmark_id"] = _create_upgrade_benchmark(
                client, upgrade_env["old_model_id"], upgrade_env["from_version"]
            )
            upgrade_env["pre_upgrade_identities"] = _resource_identities(client)
            allure.attach(
                json.dumps(upgrade_env["pre_upgrade_identities"], indent=2),
                name="resource identities before upgrade",
                attachment_type=allure.attachment_type.JSON,
            )

    with allure.step("Perform version upgrade"):
        container_name = docker_manager._get_container_name("allinone")

        with allure.step("Stop and remove old container"):
            # Models keep running across the upgrade; they are verified
            # against the new version afterwards. With an external
            # database its container keeps running as well.
            docker_manager.stop_container(container_name)
            docker_manager.remove_container(container_name)

        with allure.step(f"Start all-in-one container from {upgrade_env['to_image']}"):
            # Start new version (reusing the same cache volume)
            docker_manager.run_allinone(
                bootstrap_password=upgrade_env["password"],
                image=upgrade_env["to_image"],
                data_dir=upgrade_env["data_dir"],
                extra_args=extra_args,
            )
            time.sleep(e2e_config.docker.startup_wait)

    with allure.step("Verify server version is updated after upgrade"):
        client = admin_client_factory()
        with client:
            with allure.step("Wait for server to become healthy"):
                wait_for_server_healthy(client, timeout=300)
                time.sleep(10)

            with allure.step("Verify server version"):
                version = client.get_version()
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                # A bare "starts with v" fallback would accept any
                # well-formed version string — including an old one left
                # in place by a failed upgrade. Accept only the configured
                # target version, or the tag of the image actually
                # deployed (dev images carry their tag/commit in the
                # reported version).
                actual = version.get("version", "")
                expected_tag = upgrade_env["to_image"].rsplit(":", 1)[-1]
                assert upgrade_env["to_version"] in actual or expected_tag in actual, (
                    f"Server did not come up on the target version after "
                    f"the upgrade: expected {upgrade_env['to_version']} "
                    f"(image tag {expected_tag}), got {actual}"
                )

    with allure.step("Activate enterprise license if required"):
        # A license persisted in the database across the upgrade is left
        # untouched; otherwise the configured license is imported.
        client = admin_client_factory()
        with client:
            ensure_server_licensed(client, e2e_config)

    with allure.step("Verify usage data survived the upgrade"):
        # Runs before any further traffic on the old key so the
        # reconciliation is exact: the rows the pre-upgrade snapshot saw
        # must be exactly the ones readable afterwards. The snapshot is
        # always present for source versions with the usage query API —
        # a failed snapshot fails the flow before the container is ever
        # replaced; registered API-absent versions carry None.
        client = admin_client_factory()
        with client:
            snapshot = upgrade_env["pre_upgrade_usage_snapshot"]
            if snapshot is None:
                logger.info(
                    f"Source version {upgrade_env['from_version']} has no "
                    f"usage query API; exact usage reconciliation "
                    f"downgraded per registration"
                )
            else:
                item, _ = wait_for_usage_requests(
                    client,
                    min_requests=snapshot["api_requests"],
                    api_key_id=upgrade_env["old_api_key_id"],
                    start_date=upgrade_env["pre_upgrade_usage_date"],
                )
                allure.attach(
                    json.dumps({"snapshot": snapshot, "item": item}, indent=2),
                    name="usage reconciliation across upgrade",
                    attachment_type=allure.attachment_type.JSON,
                )
                assert item["api_requests"] == snapshot["api_requests"], (
                    f"Usage request count changed across the upgrade: "
                    f"{snapshot['api_requests']} -> {item['api_requests']} "
                    f"(double aggregation or lost rows)"
                )
                assert item["total_tokens"] == snapshot["total_tokens"], (
                    f"Usage token total changed across the upgrade: "
                    f"{snapshot['total_tokens']} -> {item['total_tokens']}"
                )

    with allure.step("Verify pre-upgrade API key still works after upgrade"):
        _verify_api_key_works(
            upgrade_env, admin_client_factory, upgrade_env["old_api_key_value"]
        )

    with allure.step("Verify resources are preserved across the upgrade"):
        client = admin_client_factory()
        with client:
            post_identities = _resource_identities(client)
            allure.attach(
                json.dumps(post_identities, indent=2),
                name="resource identities after upgrade",
                attachment_type=allure.attachment_type.JSON,
            )
            assert post_identities == upgrade_env["pre_upgrade_identities"], (
                f"Resource identities changed across the upgrade: "
                f"{upgrade_env['pre_upgrade_identities']} -> "
                f"{post_identities}"
            )

            old_benchmark_id = upgrade_env.get("old_benchmark_id")
            if old_benchmark_id is not None:
                benchmark = client.get_benchmark(old_benchmark_id)
                assert (
                    benchmark["id"] == old_benchmark_id
                ), "Pre-upgrade benchmark is not readable after the upgrade"

    with allure.step("Verify new API key can be created and used after upgrade"):
        client = admin_client_factory()
        with allure.step("Create API key on upgraded server"):
            with client:
                new_key = client.create_api_key(
                    name="e2e-upgrade-test-new-key",
                    description="Created after upgrade",
                )
                assert new_key["id"] > 0
                assert new_key.get("value")

        _verify_api_key_works(upgrade_env, admin_client_factory, new_key["value"])

    with allure.step("Stop pre-upgrade model to free GPU resources"):
        client = admin_client_factory()
        with client:
            model_helper = ModelHelper(client)
            model_helper.stop_model(upgrade_env["old_model_id"], wait=True)

    with allure.step("Deploy new model after upgrade"):
        client = admin_client_factory()
        with client:
            model_helper = ModelHelper(client)

            with allure.step("Wait for worker to be ready"):
                wait_for_any_worker_ready(client, timeout=300)

            with allure.step(f"Deploy model {e2e_config.models.default_model}"):
                model = model_helper.deploy_huggingface_model(
                    repo_id=e2e_config.models.default_model,
                    name="e2e-upgrade-test-new-model",
                    backend="vLLM",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                _pause_before_chat_if_legacy_version(client)

            with allure.step("Verify model inference after upgrade"):
                response = wait_for_model_serving(client, model["name"])
                allure.attach(
                    json.dumps(response, indent=2, ensure_ascii=False),
                    name="Model inference response",
                    attachment_type=allure.attachment_type.JSON,
                )
                pytest.assume(message_text(response["choices"][0]["message"]))

            # Deletion happens in fixture teardown after the model is stopped
            upgrade_env["new_model_id"] = model["id"]

    if verify_db_data:
        with allure.step(f"Verify GPUStack data is stored in {db_label}"):
            verify_db_data()


def _release_data_dir(docker_manager: DockerManager, image: str, data_dir: str) -> None:
    """Hand the data directory back to the host user and remove it."""
    uid, gid = docker_manager.executor.get_uid_gid()
    docker_manager._run_command(
        [
            "run",
            "--rm",
            "--entrypoint",
            "chown",
            "--volume",
            f"{data_dir}:/data",
            image,
            "-R",
            f"{uid}:{gid}",
            "/data",
        ],
        check=False,
    )
    docker_manager.executor.remove_dir(data_dir)


def _prepare_data_dir(docker_manager: DockerManager, image: str, data_dir: str) -> None:
    """Reset the data directory to a clean, host-user-owned state.

    A previous run may have left the directory owned by root — Docker
    creates missing bind-mount sources as root — in which case a plain
    chmod fails, so reclaim it with a throwaway container first.
    """
    _release_data_dir(docker_manager, image, data_dir)
    docker_manager.executor.ensure_dir(data_dir, mode="777")


@pytest.fixture(scope="class")
def upgrade_from(request: pytest.FixtureRequest) -> UpgradeSource:
    """Upgrade starting point, parametrized per configured version."""
    return request.param


def _external_db_upgrade_env(
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    upgrade_from: UpgradeSource,
    db_label: str,
    db_container: str,
    db_image: str,
    data_dir: str,
    deploy_db: Callable[[], None],
    database_url: str,
    pull_db_image: bool = True,
) -> Generator[dict, None, None]:
    """Deploy an external database and prepare the upgrade environment on it.

    Args:
        db_label: Database name shown in the Allure deploy step.
        db_container: Name of the database container.
        db_image: Database image to pull (tag selects the version).
        data_dir: GPUStack data directory on the Docker host.
        deploy_db: Callable that starts the database container and waits
            until it accepts connections.
        database_url: Connection URL passed to GPUStack via --database-url.
        pull_db_image: Whether to pull the database image; set False when
            the image is expected to already exist on the Docker host.
    """
    docker_manager.cleanup_all(include_shared=True)

    admin_password = e2e_config.server.admin_password or "Admin@123"

    # Pull both version images, and the database image unless it is
    # expected to already exist on the Docker host
    docker_manager.pull_image(upgrade_from.image)
    docker_manager.pull_image(e2e_config.upgrade.external_db_to_image())
    if pull_db_image:
        docker_manager.pull_image(db_image)

    _prepare_data_dir(docker_manager, upgrade_from.image, data_dir)

    with allure.step(f"Deploy {db_label}"):
        deploy_db()

    env = {
        "from_version": upgrade_from.version,
        "from_image": upgrade_from.image,
        "to_version": e2e_config.upgrade.external_db_to_version(),
        "to_image": e2e_config.upgrade.external_db_to_image(),
        "password": admin_password,
        "data_dir": data_dir,
        "server_url": docker_manager.get_server_url(),
        # Both containers share the Docker host, so the host-network
        # GPUStack container reaches the database on loopback.
        "database_url": database_url,
        "db_container": db_container,
    }

    yield env

    if e2e_config.test.cleanup:
        # Stop and delete models first so GPU resources are released
        # gracefully before the containers are removed.
        _cleanup_models(env)
        docker_manager.cleanup_all()
    _release_data_dir(
        docker_manager, e2e_config.upgrade.external_db_to_image(), data_dir
    )


def _verify_db_data(
    docker_manager: DockerManager,
    db_container: str,
    db_label: str,
    command_for_table: Callable[[str], List[str]],
) -> None:
    """Assert the GPUStack tables exist and hold rows in the database.

    Args:
        command_for_table: Builds the container-exec command counting the
            rows of the given table.
    """
    for table in ("workers", "models"):
        result = docker_manager.exec_command(db_container, command_for_table(table))
        rows = result.stdout.strip()
        allure.attach(
            rows,
            name=f"{table} row count",
            attachment_type=allure.attachment_type.TEXT,
        )
        assert (
            rows.isdigit() and int(rows) >= 1
        ), f"Expected {table} rows in external {db_label}, got: {rows}"


class TestVersionUpgrade:
    """Version upgrade tests."""

    @pytest.fixture(scope="class")
    def upgrade_env(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Prepare upgrade test environment."""
        docker_manager.cleanup_all(include_shared=True)

        admin_password = e2e_config.server.admin_password or "Admin@123"
        data_dir = "/home/seal/gpustack-e2e/upgrade-data"

        # Pull both version images
        docker_manager.pull_image(upgrade_from.image)
        docker_manager.pull_image(e2e_config.upgrade.to_image)

        _prepare_data_dir(docker_manager, upgrade_from.image, data_dir)

        env = {
            "from_version": upgrade_from.version,
            "from_image": upgrade_from.image,
            "to_version": e2e_config.upgrade.to_version,
            "to_image": e2e_config.upgrade.to_image,
            "password": admin_password,
            "data_dir": data_dir,
            "server_url": docker_manager.get_server_url(),
        }

        yield env

        if e2e_config.test.cleanup:
            # Stop and delete models first so GPU resources are released
            # gracefully before the containers are removed.
            _cleanup_models(env)
            docker_manager.cleanup_all()
        _release_data_dir(docker_manager, e2e_config.upgrade.to_image, data_dir)

    @allure.feature("Upgrade")
    @allure.story("Version Upgrade")
    @allure.title("Version upgrade: API key and model compatibility across versions")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_version_upgrade(
        self,
        upgrade_env,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        _run_upgrade_flow(
            upgrade_env,
            docker_manager,
            e2e_config,
            db_label="embedded database",
        )


class _ExternalDatabaseUpgradeBase:
    """Version upgrade tests with an external database.

    All GPUStack state lives in the external database, so the upgrade keeps
    the database container running and only replaces the GPUStack container
    with the new image. Each subclass picks its own database and, when
    configured, its own starting versions.
    """

    # Selects the external_db overrides from the upgrade configuration.
    _upgrade_source_kind = "external_db"
    # Selects the database-specific starting versions under
    # upgrade.external_db.databases when configured.
    _external_db_name: Optional[str] = None


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalPostgresUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external PostgreSQL database."""

    _external_db_name = "postgres"

    @pytest.fixture(scope="class")
    def upgrade_env_external_postgresql(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external PostgreSQL database."""
        postgres = e2e_config.postgres
        pg_container = docker_manager._get_container_name("postgres")

        def _deploy_postgres():
            docker_manager.run_postgres(
                container_name=pg_container,
                image=postgres.image,
                port=postgres.port,
                user=postgres.user,
                password=postgres.password,
                database=postgres.database,
            )
            docker_manager.wait_for_postgres_ready(
                pg_container,
                user=postgres.user,
                database=postgres.database,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"PostgreSQL {postgres.version}",
            db_container=pg_container,
            db_image=postgres.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-postgres",
            deploy_db=_deploy_postgres,
            database_url=postgres.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external PostgreSQL")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_postgres(
        self,
        upgrade_env_external_postgresql,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        postgres = e2e_config.postgres
        pg_container = upgrade_env_external_postgresql["db_container"]

        with allure.step(f"Verify PostgreSQL container {pg_container} is running"):
            assert docker_manager.is_container_running(
                pg_container
            ), f"Container {pg_container} is not running"

        def _verify_postgres_data():
            _verify_db_data(
                docker_manager,
                pg_container,
                "PostgreSQL",
                lambda table: [
                    "psql",
                    "-U",
                    postgres.user,
                    "-d",
                    postgres.database,
                    "-t",
                    "-c",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_postgresql,
            docker_manager,
            e2e_config,
            db_label="external PostgreSQL",
            extra_args=[
                "--database-url",
                upgrade_env_external_postgresql["database_url"],
            ],
            verify_db_data=_verify_postgres_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalMySQLUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external MySQL database."""

    _external_db_name = "mysql"

    @pytest.fixture(scope="class")
    def upgrade_env_external_mysql(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external MySQL database."""
        mysql = e2e_config.mysql
        db_container = docker_manager._get_container_name("mysql")

        def _deploy_mysql():
            docker_manager.run_mysql(
                container_name=db_container,
                image=mysql.image,
                port=mysql.port,
                root_password=mysql.password,
                database=mysql.database,
            )
            docker_manager.wait_for_mysql_ready(
                db_container,
                password=mysql.password,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"MySQL {mysql.version}",
            db_container=db_container,
            db_image=mysql.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-mysql",
            deploy_db=_deploy_mysql,
            database_url=mysql.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external MySQL")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_mysql(
        self,
        upgrade_env_external_mysql,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        mysql = e2e_config.mysql
        db_container = upgrade_env_external_mysql["db_container"]

        with allure.step(f"Verify MySQL container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_mysql_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "MySQL",
                lambda table: [
                    "mysql",
                    "-uroot",
                    f"-p{mysql.password}",
                    mysql.database,
                    "-N",
                    "-B",
                    "-e",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_mysql,
            docker_manager,
            e2e_config,
            db_label="external MySQL",
            extra_args=["--database-url", upgrade_env_external_mysql["database_url"]],
            verify_db_data=_verify_mysql_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalOpenGaussUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external openGauss database."""

    _external_db_name = "opengauss"

    @pytest.fixture(scope="class")
    def upgrade_env_external_opengauss(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external openGauss database."""
        opengauss = e2e_config.opengauss
        db_container = docker_manager._get_container_name("opengauss")

        def _deploy_opengauss():
            docker_manager.run_opengauss(
                container_name=db_container,
                image=opengauss.image,
                port=opengauss.port,
                password=opengauss.password,
            )
            docker_manager.wait_for_opengauss_ready(
                db_container,
                user=opengauss.user,
                password=opengauss.password,
                database=opengauss.database,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"openGauss {opengauss.version}",
            db_container=db_container,
            db_image=opengauss.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-opengauss",
            deploy_db=_deploy_opengauss,
            database_url=opengauss.database_url("127.0.0.1"),
            # The openGauss image is not publicly pullable in every
            # environment; use the one already loaded on the Docker host.
            pull_db_image=False,
        )

    @allure.title("Version upgrade with external openGauss")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_opengauss(
        self,
        upgrade_env_external_opengauss,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        opengauss = e2e_config.opengauss
        db_container = upgrade_env_external_opengauss["db_container"]

        with allure.step(f"Verify openGauss container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_opengauss_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "openGauss",
                lambda table: [
                    "su",
                    "-",
                    "omm",
                    "-c",
                    f"gsql -U {opengauss.user} -W {opengauss.password} "
                    f'-d {opengauss.database} -t -c "SELECT COUNT(*) FROM {table};"',
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_opengauss,
            docker_manager,
            e2e_config,
            db_label="external openGauss",
            extra_args=[
                "--database-url",
                upgrade_env_external_opengauss["database_url"],
            ],
            verify_db_data=_verify_opengauss_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalOceanBaseUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external OceanBase database."""

    _external_db_name = "oceanbase"

    @pytest.fixture(scope="class")
    def upgrade_env_external_oceanbase(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external OceanBase database."""
        oceanbase = e2e_config.oceanbase
        db_container = docker_manager._get_container_name("oceanbase")

        def _deploy_oceanbase():
            docker_manager.run_oceanbase(
                container_name=db_container,
                image=oceanbase.image,
                port=oceanbase.port,
                mode=oceanbase.mode,
            )
            docker_manager.wait_for_oceanbase_ready(db_container)

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"OceanBase {oceanbase.version}",
            db_container=db_container,
            db_image=oceanbase.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-oceanbase",
            deploy_db=_deploy_oceanbase,
            database_url=oceanbase.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external OceanBase")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_oceanbase(
        self,
        upgrade_env_external_oceanbase,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        oceanbase = e2e_config.oceanbase
        db_container = upgrade_env_external_oceanbase["db_container"]

        with allure.step(f"Verify OceanBase container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_oceanbase_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "OceanBase",
                lambda table: [
                    "obclient",
                    "-h",
                    "127.0.0.1",
                    "-P",
                    "2881",
                    f"-u{oceanbase.user}",
                    oceanbase.database,
                    "-N",
                    "-B",
                    "-e",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_oceanbase,
            docker_manager,
            e2e_config,
            db_label="external OceanBase",
            extra_args=[
                "--database-url",
                upgrade_env_external_oceanbase["database_url"],
            ],
            verify_db_data=_verify_oceanbase_data,
        )


_K8S_WORKER_PORTS = (10150, 10151)


def _preflight_k8s_upgrade(
    docker_manager: DockerManager, k8s_manager: K8sManager, e2e_config: E2EConfig
) -> None:
    """Fail fast, with the known fix attached, on the states that would
    otherwise surface only after a full deploy-and-wait cycle.

    Checks, on the Docker host through the executor (so a remote-host
    setup probes the right machine) and on the cluster:
    - the worker ports are free — an all-in-one's embedded worker or any
      non-e2e deployment holding them keeps the host-networked worker
      DaemonSet from ever binding;
    - the cluster API lists at least one ready node;
    - a GPU node requires gpu.type, because without it the manifests
      render the CPU-only worker DaemonSet, which never schedules onto
      a GPU node no matter how long the readiness wait runs.
    """
    try:
        result = docker_manager.executor.run(["ss", "-ltnH"], check=False)
        held = sorted(
            port
            for port in _K8S_WORKER_PORTS
            if re.search(rf":{port}\b", result.stdout or "")
        )
        assert not held, (
            f"Host ports {held} are in use on the Docker host; the "
            "host-networked Kubernetes worker DaemonSet cannot bind them. "
            "Remove whatever holds them — an all-in-one's embedded worker "
            "occupies these ports, so this scenario requires a server-only "
            "deployment on the same machine."
        )
    except FileNotFoundError:
        logger.warning("ss not available on the Docker host; port check skipped")
    except ExecutorError as e:
        logger.warning(f"Port check could not run on the Docker host: {e}")

    inventory = k8s_manager.node_gpu_inventory()
    assert inventory, "The cluster API returned no nodes; is k3s healthy?"
    not_ready = [name for name, ready, _ in inventory if not ready]
    assert not not_ready, f"Kubernetes nodes not ready: {not_ready}"

    gpu_type = (e2e_config.gpu.type or "").strip()
    gpu_nodes = [name for name, _, gpus in inventory if gpus]
    assert gpu_type or not gpu_nodes, (
        f"Nodes {gpu_nodes} report GPUs but gpu.type is not configured; "
        "the registration manifests then render the CPU-only worker "
        "DaemonSet, which never schedules onto a GPU node. Set gpu.type "
        "for this cluster in the e2e config."
    )


@allure.feature("Upgrade")
@allure.story("Registered Kubernetes Cluster Upgrade")
class TestKubernetesClusterUpgrade:
    """Version upgrade with a Kubernetes cluster registered as a worker.

    The Kubernetes worker (applied from the server's registration
    manifests onto the cluster named by ``worker.kubernetes``) must
    survive the server container replacement: the worker row keeps its
    identity in the preserved database, the worker pod reconnects to the
    upgraded server and returns to ready, and the registration APIs keep
    answering on the new version.
    """

    _upgrade_source_kind = "k8s_cluster"

    @pytest.fixture(scope="class")
    def upgrade_env_k8s_cluster(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        k8s_manager: K8sManager,
        upgrade_from: UpgradeSource,
    ):
        """Old-version server-only deployment with a registered Kubernetes worker."""
        if not e2e_config.worker.kubernetes.enabled:
            pytest.skip(
                "Kubernetes cluster not enabled in config "
                "(worker.kubernetes.enabled)"
            )

        docker_manager.cleanup_all(include_shared=True)

        # After cleanup_all so the only ports still held are deployments
        # this harness cannot remove on its own.
        _preflight_k8s_upgrade(docker_manager, k8s_manager, e2e_config)

        admin_password = e2e_config.server.admin_password or "Admin@123"
        data_dir = "/home/seal/gpustack-e2e/upgrade-data-k8s-cluster"

        docker_manager.pull_image(upgrade_from.image)
        docker_manager.pull_image(e2e_config.upgrade.to_image)
        _prepare_data_dir(docker_manager, upgrade_from.image, data_dir)

        env = {
            "from_version": upgrade_from.version,
            "from_image": upgrade_from.image,
            "to_version": e2e_config.upgrade.to_version,
            "to_image": e2e_config.upgrade.to_image,
            "password": admin_password,
            "data_dir": data_dir,
            "server_url": docker_manager.get_server_url(),
        }

        with allure.step(f"Deploy old version {upgrade_from.version} (server-only)"):
            # Server-only, not all-in-one: the Kubernetes worker pod is
            # host-networked and needs the worker ports (10150/10151) on the
            # same machine, which an embedded worker would occupy.
            docker_manager.run_server_only(
                bootstrap_password=admin_password,
                image=upgrade_from.image,
                extra_volumes=[f"{data_dir}:/var/lib/gpustack"],
            )
            time.sleep(e2e_config.docker.startup_wait)

        k8s_worker = None
        client = GPUStackClient(
            base_url=env["server_url"], admin_password=admin_password
        )
        with client:
            wait_for_server_healthy(client, timeout=300)
            version = client.get_version()
            assert upgrade_from.version in version.get(
                "version", ""
            ), f"Expected version {upgrade_from.version}, got {version}"

            ensure_server_licensed(client, e2e_config)

            with allure.step("Register a Kubernetes worker on the old server"):
                # The manifests API serves Kubernetes-provider clusters only;
                # the default cluster is a Docker cluster and answers 422.
                # The first volume mount is the gpustack data dir: the server
                # owns every field but the hostPath, so point it at the
                # node-local gpustack data directory.
                try:
                    cluster = client.create_cluster(
                        name="e2e-upgrade-k8s",
                        provider="Kubernetes",
                        k8s_options={
                            "volumeMounts": [
                                {
                                    "name": "gpustack-data",
                                    "mountPath": "/var/lib/gpustack",
                                    "volumeSource": {
                                        "hostPath": {
                                            "path": "/var/lib/gpustack",
                                            "type": "DirectoryOrCreate",
                                        }
                                    },
                                }
                            ]
                        },
                    )
                except GPUStackClientError as e:
                    pytest.fail(
                        "Cluster creation failed. The registration manifests "
                        "are served for Kubernetes-provider clusters only; "
                        "the default cluster is a Docker provider and its "
                        "signature is HTTP 422. This fixture creates the "
                        "Kubernetes cluster explicitly, so a failure here "
                        f"means a new server-side gate. Underlying error: {e}"
                    )
                env["k8s_cluster_id"] = cluster["id"]
                # Without the vendor list the manifest renders only the CPU
                # worker DaemonSet, which schedules nothing on a GPU-only node
                gpu_type = (e2e_config.gpu.type or "").strip().lower()
                render_options = {"runtime": [gpu_type]} if gpu_type else {}
                manifests = client.get_k8s_manifests(cluster["id"], **render_options)

                assert "DaemonSet" in manifests, (
                    "Rendered registration manifests contain no DaemonSet; "
                    "the worker would never be scheduled onto the cluster"
                )
                if gpu_type:
                    assert gpu_type in manifests, (
                        f"Rendered manifests carry no trace of runtime "
                        f"'{gpu_type}'; the server likely fell back to the "
                        "CPU-only worker DaemonSet, which never schedules "
                        "onto a GPU node"
                    )

                k8s_manager.create_namespace()
                k8s_manager.apply_manifest(manifests)

                deadline = time.time() + 900
                next_diagnostic = time.time()
                while time.time() < deadline:
                    workers = client.list_workers().get("items", [])
                    k8s_worker = next(
                        (
                            w
                            for w in workers
                            if w.get("provider") == "Kubernetes"
                            and w.get("state") == "ready"
                        ),
                        None,
                    )
                    if k8s_worker:
                        break
                    if time.time() >= next_diagnostic:
                        next_diagnostic = time.time() + 60
                        pods = k8s_manager.get_pods()
                        allure.attach(
                            "\n".join(
                                f"{pod.metadata.name}: {pod.status.phase}"
                                for pod in pods
                            )
                            or "no pods in the namespace",
                            name="Worker pods while waiting for registration",
                            attachment_type=allure.attachment_type.TEXT,
                        )
                    time.sleep(15)
                assert k8s_worker, (
                    "Kubernetes worker did not register on the old server. "
                    "See the attached pod snapshots: Pending points at "
                    "scheduling (a CPU-only manifest on a GPU node), while "
                    "CrashLoopBackOff points at the worker failing to bind "
                    "its host-network ports."
                )
                allure.attach(
                    json.dumps(k8s_worker, indent=2, default=str),
                    name="Kubernetes worker before upgrade",
                    attachment_type=allure.attachment_type.JSON,
                )
                env["k8s_worker_id"] = k8s_worker["id"]
                env["k8s_worker_name"] = k8s_worker["name"]

        yield env

        if e2e_config.test.cleanup:
            k8s_manager.cleanup_all()
            docker_manager.cleanup_all()
        _release_data_dir(docker_manager, e2e_config.upgrade.to_image, data_dir)

    @allure.title("Upgrade with a registered Kubernetes cluster")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    @pytest.mark.k8s_worker
    def test_upgrade_with_registered_k8s_cluster(
        self,
        upgrade_env_k8s_cluster,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        env = upgrade_env_k8s_cluster
        admin_client_factory = _admin_client_factory(env)

        with allure.step("Replace the server container with the new version"):
            container_name = docker_manager._get_container_name("server")
            docker_manager.stop_container(container_name)
            docker_manager.remove_container(container_name)
            docker_manager.run_server_only(
                bootstrap_password=env["password"],
                image=env["to_image"],
                extra_volumes=[f"{env['data_dir']}:/var/lib/gpustack"],
            )
            time.sleep(e2e_config.docker.startup_wait)

        client = admin_client_factory()
        with client:
            with allure.step("Verify server version is updated after upgrade"):
                wait_for_server_healthy(client, timeout=300)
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
                    f"the upgrade: expected {env['to_version']} "
                    f"(image tag {expected_tag}), got {actual}"
                )

            with allure.step("Activate enterprise license if required"):
                ensure_server_licensed(client, e2e_config)

            with allure.step(
                "Verify the registered Kubernetes worker survives the upgrade"
            ):

                def _heartbeat(worker):
                    value = (worker or {}).get("heartbeat_time")
                    return (
                        datetime.fromisoformat(value.replace("Z", "+00:00"))
                        if value
                        else None
                    )

                workers = client.list_workers().get("items", [])
                persisted_worker = next(
                    (w for w in workers if w.get("id") == env["k8s_worker_id"]),
                    None,
                )
                baseline_hb = _heartbeat(persisted_worker)
                deadline = time.time() + 600
                worker = None
                while time.time() < deadline:
                    workers = client.list_workers().get("items", [])
                    worker = next(
                        (w for w in workers if w.get("id") == env["k8s_worker_id"]),
                        None,
                    )
                    current_hb = _heartbeat(worker)
                    fresh_heartbeat = current_hb is not None and (
                        baseline_hb is None or current_hb > baseline_hb
                    )
                    if worker and worker.get("state") == "ready" and fresh_heartbeat:
                        break
                    time.sleep(15)
                assert worker, (
                    f"Kubernetes worker {env['k8s_worker_name']} "
                    f"(id={env['k8s_worker_id']}) is gone after the upgrade"
                )
                assert worker.get("state") == "ready", (
                    f"Kubernetes worker did not return to ready after the "
                    f"upgrade: state={worker.get('state')}"
                )
                assert baseline_hb is None or (
                    _heartbeat(worker) and _heartbeat(worker) > baseline_hb
                ), (
                    f"Kubernetes worker has no heartbeat newer than the "
                    f"upgrade: last={worker.get('heartbeat_time')}, "
                    f"baseline={persisted_worker and persisted_worker.get('heartbeat_time')}"
                )
                assert worker.get("provider") == "Kubernetes", (
                    f"Worker provider changed across the upgrade: "
                    f"{worker.get('provider')}"
                )
                allure.attach(
                    json.dumps(worker, indent=2, default=str),
                    name="Kubernetes worker after upgrade",
                    attachment_type=allure.attachment_type.JSON,
                )

            with allure.step("Verify registration APIs work on the new version"):
                cluster_id = env["k8s_cluster_id"]
                token_info = client.get_registration_token(cluster_id)
                assert token_info.get("token"), "Registration token is empty"
                manifests = client.get_k8s_manifests(cluster_id)
                assert manifests, "Empty Kubernetes manifests"
