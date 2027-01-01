"""Split installation: server-only container plus a separate worker.

The split stack is what the install script's separate server and worker
roles produce: a server-only container and a worker container joined via
a Docker cluster registration token, both on the Docker host. On that
topology a fresh install is verified end to end — a plain SGLang
deployment of the default model, and catalog deployments with an
explicit backend selection (the API equivalent of picking the backend in
the catalog deploy dialog).
"""

import logging
import time
from typing import Generator

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.docker import DockerManager
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_any_worker_ready, wait_for_server_healthy

logger = logging.getLogger(__name__)


@allure.feature("Installation & Deployment")
@allure.story("Split Deployment (Server-Only + Worker)")
@pytest.mark.installation
@pytest.mark.server_only
@pytest.mark.nvidia
class TestSplitStackDeployment:
    """Server-only plus separate-worker deployment tests."""

    @pytest.fixture(scope="class")
    def split_stack(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ) -> Generator[dict, None, None]:
        """Server-only container plus a separate worker container."""
        password = e2e_config.docker.bootstrap_password

        with allure.step("Deploy GPUStack in split mode"):
            docker_manager.cleanup_all(include_shared=True)
            try:
                docker_manager.run_server_only(
                    bootstrap_password=password,
                    debug=True,
                    disable_update_check=True,
                )
            except Exception:
                container_name = docker_manager._get_container_name("server")
                logs = docker_manager.get_container_logs(container_name, tail=200)
                logger.error(
                    "=== Container logs (%s) ===\n%s\n=== End logs ===",
                    container_name,
                    logs,
                )
                raise
            time.sleep(e2e_config.docker.startup_wait)

        client = GPUStackClient(
            base_url=docker_manager.get_server_url(),
            admin_password=password,
        )
        worker = None
        with client:
            with allure.step("Wait for server to become healthy"):
                wait_for_server_healthy(client, timeout=300)

            with allure.step("Activate enterprise license if required"):
                ensure_server_licensed(client, e2e_config)

            with allure.step("Register a separate worker via a Docker cluster"):
                cluster = client.create_cluster(
                    name="e2e-split-cluster", provider="Docker"
                )
                registration = client.get_registration_token(cluster["id"])
                server_url = registration.get("server_url")
                assert server_url, "Registration command has no server URL"

                docker_manager.run_worker(
                    server_url=server_url,
                    token=registration["token"],
                    worker_name="split",
                )
                worker = wait_for_any_worker_ready(client, timeout=300)
                assert worker, "Separate worker did not register"

        yield {
            "server_url": docker_manager.get_server_url(),
            "password": password,
            "worker_id": worker["id"],
        }

        if e2e_config.test.cleanup:
            docker_manager.cleanup_all(include_shared=True)

    @allure.title("Split stack: deploy default model with SGLang and chat")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.sglang
    def test_split_stack_sglang_deploy(
        self,
        split_stack: dict,
        e2e_config: E2EConfig,
    ):
        client = GPUStackClient(
            base_url=split_stack["server_url"],
            admin_password=split_stack["password"],
        )
        with client:
            helper = ModelHelper(client)
            name = model_name(e2e_config, "e2e-split-sglang")

            with allure.step(
                f"Deploy model {e2e_config.models.default_model} with SGLang"
            ):
                model = helper.deploy_model(
                    repo_id=e2e_config.models.default_model,
                    source=e2e_config.models.source,
                    name=name,
                    backend="SGLang",
                    backend_version=resolve_backend_version(e2e_config, "SGLang"),
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                assert model["ready_replicas"] >= 1, "Model not ready"
                assert (
                    model["backend"] == "SGLang"
                ), f"Expected SGLang backend, got {model['backend']}"

            with allure.step("Verify model inference"):
                response = helper.verify_model_inference(
                    model_name=model["name"],
                    prompt="Hello",
                    max_tokens=256,
                    chat_template_kwargs={"enable_thinking": False},
                )
                msg = response["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning") or ""
                pytest.assume(content)

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])

    @allure.title("Split stack: deploy catalog model with {backend} backend selection")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
    def test_split_stack_catalog_backend_selection(
        self,
        split_stack: dict,
        e2e_config: E2EConfig,
        backend: str,
    ):
        client = GPUStackClient(
            base_url=split_stack["server_url"],
            admin_password=split_stack["password"],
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

            name = model_name(e2e_config, f"e2e-split-catalog-{backend.lower()}")

            with allure.step(
                f"Deploy catalog model {catalog_name} with backend {backend}"
            ):
                model = helper.deploy_model_from_catalog(
                    catalog_name=catalog_name,
                    name=name,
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
                msg = response["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning") or ""
                pytest.assume(content)

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])
