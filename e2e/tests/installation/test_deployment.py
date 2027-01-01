"""
Test Case 2: First installation - all-in-one/server-only deployment
Test Case 5: Windows WSL installation
Test Case 6: AMD GPU installation
Test Case 7: Ascend GPU installation

These tests deploy GPUStack via Docker and verify the deployment process.
Run with: pytest e2e/tests/installation/test_deployment.py -v
"""

import logging
import time
from typing import Callable, Generator
import json

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.docker import DockerManager
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper
from e2e.utils.usage import verify_usage_data_plane
from e2e.utils.wait import wait_for_any_worker_ready, wait_for_server_healthy

logger = logging.getLogger(__name__)


def _verify_data_plane(client: GPUStackClient, model: dict) -> None:
    """Assert the datastore-dependent read paths beyond raw row counts.

    External-database installs have historically failed here while the row
    counts looked fine: usage aggregates reading an empty view, or category
    filters whose bind encoding breaks on one datastore. Verify those read
    paths against traffic this flow just generated.
    """
    with allure.step("Verify usage aggregation over attributed traffic"):
        item = verify_usage_data_plane(client, model["name"])
        allure.attach(
            json.dumps(item, indent=2),
            name="usage breakdown item",
            attachment_type=allure.attachment_type.JSON,
        )

    with allure.step("Verify catalog is readable"):
        catalog = client.list_catalog_models()
        assert catalog.get("items"), "Catalog is empty after installation"

    with allure.step("Verify model category filtering"):
        categories = (client.get_model(model["id"]) or {}).get("categories") or []
        if not categories:
            logger.info("Deployed model carries no categories, skipping filter check")
            return
        filtered = client.list_models(categories=categories[:1])
        names = [m["name"] for m in filtered.get("items", [])]
        assert (
            model["name"] in names
        ), f"Category filter for {categories[:1]} dropped the deployed model"
        miss = client.list_models(categories=["e2e-nonexistent-category"])
        assert not miss.get(
            "items"
        ), "Category filter matched a category no model carries"


def _dump_container_logs(docker_manager: DockerManager, container_name: str):
    """Dump container logs to the log stream and the Allure report."""
    try:
        logs = docker_manager.get_container_logs(container_name, tail=200)
        logger.error(
            "=== Container logs (%s) ===\n%s\n=== End logs ===",
            container_name,
            logs,
        )
        allure.attach(
            logs,
            name=f"container logs: {container_name}",
            attachment_type=allure.attachment_type.TEXT,
        )
    except Exception as e:
        logger.warning("Failed to get container logs for %s: %s", container_name, e)
    logger.warning(
        "Test failed — container '%s' kept for debugging. "
        "Run 'docker rm -f %s' to clean up manually.",
        container_name,
        container_name,
    )


def _deployment_env(
    request: pytest.FixtureRequest,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    mode: str,
    extra_args: list = None,
    pre_deploy=None,
) -> Generator[dict, None, None]:
    """Deploy a GPUStack container for the test and tear it down afterwards.

    On failure the container logs are dumped and the container is kept for
    debugging; on success all containers are cleaned up.

    Args:
        extra_args: Extra GPUStack arguments for the container.
        pre_deploy: Callable run after cleanup and before GPUStack starts,
            e.g. to deploy an external database.
    """
    password = e2e_config.docker.bootstrap_password
    container_name = docker_manager._get_container_name(mode)

    with allure.step(f"Deploy GPUStack in {mode} mode"):
        docker_manager.cleanup_all(include_shared=True)
        if pre_deploy:
            pre_deploy()
        try:
            if mode == "allinone":
                docker_manager.run_allinone(
                    bootstrap_password=password,
                    debug=True,
                    disable_update_check=True,
                    extra_args=extra_args,
                )
            else:
                docker_manager.run_server_only(
                    bootstrap_password=password,
                    debug=True,
                    disable_update_check=True,
                    extra_args=extra_args,
                )
        except Exception:
            _dump_container_logs(docker_manager, container_name)
            raise
        time.sleep(e2e_config.docker.startup_wait)

    with allure.step("Activate enterprise license if required"):
        # Enterprise servers at 2.3.1 or later restrict most API operations
        # until a license is imported.
        client = GPUStackClient(
            base_url=docker_manager.get_server_url(),
            admin_password=password,
        )
        try:
            wait_for_server_healthy(client, timeout=300)
            ensure_server_licensed(client, e2e_config)
        except Exception:
            _dump_container_logs(docker_manager, container_name)
            raise
        finally:
            client.close()

    yield {
        "mode": mode,
        "password": password,
        "container_name": container_name,
        "server_url": docker_manager.get_server_url(),
    }

    with allure.step(f"Tear down {mode} deployment"):
        rep = getattr(request.node, "rep_call", None)
        if rep is None or rep.failed:
            _dump_container_logs(docker_manager, container_name)
        else:
            docker_manager.cleanup_all()


def _external_db_env(
    request: pytest.FixtureRequest,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    db_label: str,
    deploy_db: Callable[[], None],
    database_url: str,
) -> Generator[dict, None, None]:
    """Deploy an external database, then GPUStack on top of it.

    Both containers share the Docker host, so the host-network GPUStack
    container reaches the database through its published port on loopback.

    Args:
        db_label: Database name shown in the Allure deploy step.
        deploy_db: Callable that starts the database container and waits
            until it accepts connections.
        database_url: Connection URL passed to GPUStack via --database-url.
    """

    def _pre_deploy():
        with allure.step(f"Deploy {db_label}"):
            deploy_db()

    yield from _deployment_env(
        request,
        docker_manager,
        e2e_config,
        "allinone",
        extra_args=["--database-url", database_url],
        pre_deploy=_pre_deploy,
    )


def _verify_allinone_deployment_with_external_db(
    deploy_env: dict,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    db_label: str,
    db_container: str,
    model_name: str,
    verify_db_data: Callable[[], None],
):
    """Shared flow for all-in-one deployments backed by an external database.

    Verifies both containers, server health, worker registration, catalog
    model deployment and inference, then runs verify_db_data to check the
    GPUStack tables landed in the external database.
    """
    container_name = deploy_env["container_name"]

    with allure.step(f"Verify {db_label} container {db_container} is running"):
        assert docker_manager.is_container_running(
            db_container
        ), f"Container {db_container} is not running"

    with allure.step(f"Verify container {container_name} is running"):
        assert docker_manager.is_container_running(
            container_name
        ), f"Container {container_name} is not running"

    client = GPUStackClient(
        base_url=deploy_env["server_url"],
        admin_password=deploy_env["password"],
    )

    with client:
        with allure.step("Verify server is healthy and reports a version"):
            with allure.step("Wait for server to become healthy"):
                wait_for_server_healthy(client, timeout=300)

            with allure.step("Verify server version"):
                version = client.get_version()
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert "version" in version

        with allure.step("Verify worker auto-registers with an NVIDIA GPU"):
            worker = wait_for_any_worker_ready(client, timeout=120)
            assert worker, "No worker registered in all-in-one mode"

        helper = ModelHelper(client)

        with allure.step(
            f"Deploy model {e2e_config.models.catalog_model} from catalog"
        ):
            model = helper.deploy_model_from_catalog(
                catalog_name=e2e_config.models.catalog_model,
                name=model_name,
                replicas=1,
                wait=True,
                timeout=e2e_config.models.deploy_timeout,
            )
            allure.attach(
                str(model),
                name="model",
                attachment_type=allure.attachment_type.TEXT,
            )
            assert model["ready_replicas"] >= 1, "Model not ready"

        with allure.step("Verify model inference"):
            response = helper.verify_model_inference(
                model_name=model["name"],
                prompt="Hello",
                max_tokens=256,
                chat_template_kwargs={"enable_thinking": False},
            )
            allure.attach(
                json.dumps(response, indent=2),
                name="Model inference response",
                attachment_type=allure.attachment_type.JSON,
            )
            msg = response["choices"][0]["message"]
            content = msg.get("content") or msg.get("reasoning") or ""
            pytest.assume(content)

        _verify_data_plane(client, model)

        with allure.step(f"Verify GPUStack data is stored in external {db_label}"):
            verify_db_data()

        if e2e_config.test.cleanup:
            with allure.step("Clean up the test model"):
                client.delete_model(model["id"])


@allure.feature("Installation & Deployment")
@allure.story("All-in-One Deployment (NVIDIA)")
@pytest.mark.installation
@pytest.mark.allinone
@pytest.mark.nvidia
class TestAllinoneDeployment:
    """All-in-one deployment tests (NVIDIA).

    A single end-to-end case deploys GPUStack in all-in-one mode and verifies:
    - Container starts successfully
    - Server is healthy and reports a version
    - Worker auto-registers
    - NVIDIA GPU is detected
    - Model can be deployed from the catalog and serve chat completions
    """

    @pytest.fixture
    def deploy_env(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container for the test, torn down based on the outcome."""
        yield from _deployment_env(request, docker_manager, e2e_config, "allinone")

    @allure.title("All-in-one deployment: install, verify, deploy model and chat")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_allinone_deployment(
        self,
        deploy_env: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        container_name = deploy_env["container_name"]

        with allure.step(f"Verify container {container_name} is running"):
            assert docker_manager.is_container_running(
                container_name
            ), f"Container {container_name} is not running"

        client = GPUStackClient(
            base_url=deploy_env["server_url"],
            admin_password=deploy_env["password"],
        )

        with client:
            with allure.step("Verify server is healthy and reports a version"):
                with allure.step("Wait for server to become healthy"):
                    wait_for_server_healthy(client, timeout=120)

                with allure.step("Verify server version"):
                    version = client.get_version()
                    allure.attach(
                        str(version),
                        name="server version",
                        attachment_type=allure.attachment_type.TEXT,
                    )
                    assert "version" in version

            with allure.step("Verify worker auto-registers with an NVIDIA GPU"):
                with allure.step("Wait for worker to register"):
                    worker = wait_for_any_worker_ready(client, timeout=120)
                    assert worker, "No worker registered in all-in-one mode"

                with allure.step("Verify NVIDIA GPU is detected on the worker"):
                    workers = client.list_workers().get("items", [])
                    assert len(workers) > 0, "No workers found"

                    gpu_devices = workers[0].get("status", {}).get("gpu_devices", [])
                    allure.attach(
                        str(gpu_devices),
                        name="gpu devices",
                        attachment_type=allure.attachment_type.TEXT,
                    )

                    assert len(gpu_devices) > 0, "No GPU detected on worker"
                    assert (
                        gpu_devices[0].get("vendor") == "nvidia"
                    ), f"Expected nvidia GPU, got {gpu_devices[0].get('vendor')}"

            helper = ModelHelper(client)

            with allure.step(
                f"Deploy model {e2e_config.models.catalog_model} from catalog"
            ):
                model = helper.deploy_model_from_catalog(
                    catalog_name=e2e_config.models.catalog_model,
                    name="e2e-install-test-model",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                assert model["ready_replicas"] >= 1, "Model not ready"

            with allure.step("Verify model inference"):
                response = helper.verify_model_inference(
                    model_name=model["name"],
                    prompt="Hello",
                    max_tokens=256,
                    chat_template_kwargs={"enable_thinking": False},
                )
                allure.attach(
                    str(response),
                    name="chat response",
                    attachment_type=allure.attachment_type.TEXT,
                )
                msg = response["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning") or ""
                pytest.assume(content)

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])

    @pytest.fixture
    def deploy_env_external_postgres(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container backed by an external PostgreSQL database."""
        postgres = e2e_config.postgres
        pg_container = docker_manager._get_container_name("postgres")
        database_url = postgres.database_url("127.0.0.1")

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

        yield from _external_db_env(
            request,
            docker_manager,
            e2e_config,
            f"PostgreSQL {postgres.version}",
            _deploy_postgres,
            database_url,
        )

    @allure.title("All-in-one deployment with external PostgreSQL database")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_allinone_deployment_with_external_postgres(
        self,
        deploy_env_external_postgres: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        postgres = e2e_config.postgres
        pg_container = docker_manager._get_container_name("postgres")

        def _verify_postgres_data():
            for table in ("workers", "models"):
                result = docker_manager.exec_command(
                    pg_container,
                    [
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
                rows = result.stdout.strip()
                allure.attach(
                    rows,
                    name=f"{table} row count",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert (
                    rows.isdigit() and int(rows) >= 1
                ), f"Expected {table} rows in external PostgreSQL, got: {rows}"

        _verify_allinone_deployment_with_external_db(
            deploy_env_external_postgres,
            docker_manager,
            e2e_config,
            db_label="PostgreSQL",
            db_container=pg_container,
            model_name="e2e-install-test-model-pg",
            verify_db_data=_verify_postgres_data,
        )

    @pytest.fixture
    def deploy_env_external_mysql(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container backed by an external MySQL database."""
        mysql = e2e_config.mysql
        db_container = docker_manager._get_container_name("mysql")
        database_url = mysql.database_url("127.0.0.1")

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

        yield from _external_db_env(
            request,
            docker_manager,
            e2e_config,
            f"MySQL {mysql.version}",
            _deploy_mysql,
            database_url,
        )

    @allure.title("All-in-one deployment with external MySQL database")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_allinone_deployment_with_external_mysql(
        self,
        deploy_env_external_mysql: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        mysql = e2e_config.mysql
        db_container = docker_manager._get_container_name("mysql")

        def _verify_mysql_data():
            for table in ("workers", "models"):
                result = docker_manager.exec_command(
                    db_container,
                    [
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
                rows = result.stdout.strip()
                allure.attach(
                    rows,
                    name=f"{table} row count",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert (
                    rows.isdigit() and int(rows) >= 1
                ), f"Expected {table} rows in external MySQL, got: {rows}"

        _verify_allinone_deployment_with_external_db(
            deploy_env_external_mysql,
            docker_manager,
            e2e_config,
            db_label="MySQL",
            db_container=db_container,
            model_name="e2e-install-test-model-mysql",
            verify_db_data=_verify_mysql_data,
        )

    @pytest.fixture
    def deploy_env_external_opengauss(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container backed by an external openGauss database."""
        opengauss = e2e_config.opengauss
        db_container = docker_manager._get_container_name("opengauss")
        database_url = opengauss.database_url("127.0.0.1")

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

        yield from _external_db_env(
            request,
            docker_manager,
            e2e_config,
            f"openGauss {opengauss.version}",
            _deploy_opengauss,
            database_url,
        )

    @allure.title("All-in-one deployment with external openGauss database")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_allinone_deployment_with_external_opengauss(
        self,
        deploy_env_external_opengauss: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        opengauss = e2e_config.opengauss
        db_container = docker_manager._get_container_name("opengauss")

        def _verify_opengauss_data():
            for table in ("workers", "models"):
                result = docker_manager.exec_command(
                    db_container,
                    [
                        "su",
                        "-",
                        "omm",
                        "-c",
                        f'gsql -U {opengauss.user} -W {opengauss.password} '
                        f'-d {opengauss.database} -t -c "SELECT COUNT(*) FROM {table};"',
                    ],
                )
                rows = result.stdout.strip()
                allure.attach(
                    rows,
                    name=f"{table} row count",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert (
                    rows.isdigit() and int(rows) >= 1
                ), f"Expected {table} rows in external openGauss, got: {rows}"

        _verify_allinone_deployment_with_external_db(
            deploy_env_external_opengauss,
            docker_manager,
            e2e_config,
            db_label="openGauss",
            db_container=db_container,
            model_name="e2e-install-test-model-opengauss",
            verify_db_data=_verify_opengauss_data,
        )

    @pytest.fixture
    def deploy_env_external_oceanbase(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container backed by an external OceanBase database."""
        oceanbase = e2e_config.oceanbase
        db_container = docker_manager._get_container_name("oceanbase")
        database_url = oceanbase.database_url("127.0.0.1")

        def _deploy_oceanbase():
            docker_manager.run_oceanbase(
                container_name=db_container,
                image=oceanbase.image,
                port=oceanbase.port,
                mode=oceanbase.mode,
            )
            docker_manager.wait_for_oceanbase_ready(db_container)

        yield from _external_db_env(
            request,
            docker_manager,
            e2e_config,
            f"OceanBase {oceanbase.version}",
            _deploy_oceanbase,
            database_url,
        )

    @allure.title("All-in-one deployment with external OceanBase database")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_allinone_deployment_with_external_oceanbase(
        self,
        deploy_env_external_oceanbase: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        oceanbase = e2e_config.oceanbase
        db_container = docker_manager._get_container_name("oceanbase")

        def _verify_oceanbase_data():
            for table in ("workers", "models"):
                result = docker_manager.exec_command(
                    db_container,
                    [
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
                rows = result.stdout.strip()
                allure.attach(
                    rows,
                    name=f"{table} row count",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert (
                    rows.isdigit() and int(rows) >= 1
                ), f"Expected {table} rows in external OceanBase, got: {rows}"

        _verify_allinone_deployment_with_external_db(
            deploy_env_external_oceanbase,
            docker_manager,
            e2e_config,
            db_label="OceanBase",
            db_container=db_container,
            model_name="e2e-install-test-model-oceanbase",
            verify_db_data=_verify_oceanbase_data,
        )


@allure.feature("Installation & Deployment")
@allure.story("All-in-One Deployment (NVIDIA)")
@pytest.mark.installation
@pytest.mark.allinone
@pytest.mark.nvidia
class TestAllinoneCatalogBackendSelection:
    """All-in-one deployment with an explicit catalog backend selection.

    Each backend param is its own fresh all-in-one installation; the
    deployment picks the catalog spec of that backend — the API
    equivalent of choosing the backend in the catalog deploy dialog.
    """

    @pytest.fixture
    def deploy_env(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """All-in-one container for the test, torn down based on the outcome."""
        yield from _deployment_env(request, docker_manager, e2e_config, "allinone")

    @allure.title("All-in-one: deploy catalog model with {backend} backend selection")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
    def test_allinone_catalog_backend_selection(
        self,
        deploy_env: dict,
        e2e_config: E2EConfig,
        backend: str,
    ):
        client = GPUStackClient(
            base_url=deploy_env["server_url"],
            admin_password=deploy_env["password"],
        )

        with client:
            catalog_name = e2e_config.models.catalog_model
            helper = ModelHelper(client)
            offered = helper.catalog_backends(catalog_name)
            if backend not in offered:
                pytest.skip(
                    f"Catalog model '{catalog_name}' offers no {backend} spec "
                    f"(offered: {offered})"
                )

            with allure.step(
                f"Deploy catalog model {catalog_name} with backend {backend}"
            ):
                model = helper.deploy_model_from_catalog(
                    catalog_name=catalog_name,
                    name=f"e2e-catalog-{backend.lower()}",
                    backend=backend,
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                assert model["ready_replicas"] >= 1, "Model not ready"
                assert (
                    model["backend"] == backend
                ), f"Expected {backend} backend, got {model['backend']}"

            with allure.step("Verify model inference"):
                response = helper.verify_model_inference(
                    model_name=model["name"],
                    prompt="Hello",
                    max_tokens=256,
                    chat_template_kwargs={"enable_thinking": False},
                )
                allure.attach(
                    json.dumps(response, indent=2),
                    name="Model inference response",
                    attachment_type=allure.attachment_type.JSON,
                )
                msg = response["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning") or ""
                pytest.assume(content)

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])


@allure.feature("Installation & Deployment")
@allure.story("Server-Only Deployment")
@pytest.mark.installation
@pytest.mark.server_only
class TestServerOnlyDeployment:
    """Server-only deployment tests.

    A single end-to-end case deploys GPUStack in server-only mode and verifies:
    - Container starts successfully (without GPU)
    - Server is healthy
    - No worker is auto-registered
    """

    @pytest.fixture
    def deploy_env(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """Server-only container for the test, torn down based on the outcome."""
        yield from _deployment_env(request, docker_manager, e2e_config, "server")

    @allure.title("Server-only deployment: install and verify no worker registers")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_server_only_deployment(
        self,
        deploy_env: dict,
        docker_manager: DockerManager,
    ):
        container_name = deploy_env["container_name"]

        with allure.step(f"Verify container {container_name} is running"):
            assert docker_manager.is_container_running(container_name)

        client = GPUStackClient(
            base_url=deploy_env["server_url"],
            admin_password=deploy_env["password"],
        )

        with client:
            with allure.step("Wait for server to become healthy"):
                wait_for_server_healthy(client, timeout=120)

            with allure.step("Verify no worker is registered"):
                # Wait briefly for any unexpected worker registration.
                time.sleep(10)
                workers = client.list_workers().get("items", [])
                ready_workers = [w for w in workers if w.get("state") == "ready"]
                assert (
                    len(ready_workers) == 0
                ), "Expected no ready workers in server-only mode"


# ============================================================================
# Platform-specific deployment tests
# ============================================================================


@allure.feature("Installation & Deployment")
@allure.story("Windows WSL Deployment")
@pytest.mark.installation
@pytest.mark.wsl
class TestWSLDeployment:
    """Windows WSL deployment tests."""

    @allure.title("All-in-one deployment with GPU passthrough on WSL")
    @allure.severity(allure.severity_level.NORMAL)
    @pytest.mark.skip(reason="WSL tests require Windows environment - run manually")
    def test_wsl_allinone_deployment(self):
        """Deploy all-in-one on WSL and verify GPU passthrough works."""
        pass


@allure.feature("Installation & Deployment")
@allure.story("AMD GPU Deployment")
@pytest.mark.installation
@pytest.mark.amd
class TestAMDDeployment:
    """AMD GPU deployment tests.

    Run on AMD GPU server with:
    pytest e2e/tests/installation/test_deployment.py -v -m amd --gpu-type amd
    """

    @allure.title("AMD deployment: server healthy and AMD GPU detected")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_amd_deployment(self, gpustack_client: GPUStackClient):
        with allure.step("Verify server is healthy and ready"):
            assert gpustack_client.health_check()
            assert gpustack_client.ready_check()

        with allure.step("Verify AMD GPU is detected on a worker"):
            workers = gpustack_client.list_workers().get("items", [])
            assert len(workers) > 0, "No workers found"

            gpu_devices = [
                gpu
                for worker in workers
                for gpu in worker.get("status", {}).get("gpu_devices", [])
            ]
            allure.attach(
                str(gpu_devices),
                name="gpu devices",
                attachment_type=allure.attachment_type.TEXT,
            )

            assert any(
                gpu.get("vendor") == "amd" for gpu in gpu_devices
            ), "No AMD GPU detected"


@allure.feature("Installation & Deployment")
@allure.story("Ascend NPU Deployment")
@pytest.mark.installation
@pytest.mark.ascend
class TestAscendDeployment:
    """Huawei Ascend NPU deployment tests.

    Run on Ascend server with:
    pytest e2e/tests/installation/test_deployment.py -v -m ascend --gpu-type ascend
    """

    @allure.title("Ascend deployment: server healthy and Ascend NPU detected")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_ascend_deployment(self, gpustack_client: GPUStackClient):
        with allure.step("Verify server is healthy and ready"):
            assert gpustack_client.health_check()
            assert gpustack_client.ready_check()

        with allure.step("Verify Ascend NPU is detected on a worker"):
            workers = gpustack_client.list_workers().get("items", [])
            assert len(workers) > 0, "No workers found"

            gpu_devices = [
                gpu
                for worker in workers
                for gpu in worker.get("status", {}).get("gpu_devices", [])
            ]
            allure.attach(
                str(gpu_devices),
                name="gpu devices",
                attachment_type=allure.attachment_type.TEXT,
            )

            assert any(
                gpu.get("vendor") in ["huawei", "ascend"] for gpu in gpu_devices
            ), "No Ascend NPU detected"
