"""
Stability scenarios: model availability across delete/redeploy cycles and
process restarts.

Test Case 23: delete a model and redeploy it under the same name
    -> TestModelStability.test_delete_and_redeploy_model
Test Case 24: verify a model after the worker restarts
    -> TestWorkerRestart.test_model_survives_worker_restart
Test Case 25: verify a model after the server restarts
    -> TestServerRestart.test_state_survives_server_restart

The serving-surface checks that used to be three separate defs against the
shared model (playground multi-turn chat, OpenAI chat completion, model
listing) are one OpenAI-compatible API scenario now, and the two
server-restart defs (model recovery, API key persistence) share a single
restart cycle: both verify database-persisted state, and one restart is
half the cost of two.
"""

import json
import logging
import time

import allure
import pytest

from e2e.conftest import _ensure_shared_server
from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.docker import DockerError, DockerManager, SHARED_SERVER_ROLE
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.openai_verify import verify_multi_turn_memory
from e2e.utils.verify import verify_model_inference, verify_model_streaming
from e2e.utils.wait import (
    wait_for_model_ready,
    wait_for_model_serving,
    wait_for_server_healthy,
    wait_for_worker_ready,
)

logger = logging.getLogger(__name__)

# A model delete is acknowledged before every component has dropped the
# name, so recreating it immediately can still answer 409; the redeploy
# retries the create for this many attempts before giving up.
REDEPLOY_NAME_CONFLICT_ATTEMPTS = 10


def _attach_json(data, name: str) -> None:
    """Attach a JSON payload as key evidence to the Allure report."""
    allure.attach(
        json.dumps(data, indent=2, default=str),
        name=name,
        attachment_type=allure.attachment_type.JSON,
    )


def _attach_api_key(api_key: dict, name: str) -> None:
    """Attach API key metadata with the secret value redacted."""
    redacted = {key: value for key, value in api_key.items() if key != "value"}
    redacted["value"] = "<redacted>"
    _attach_json(redacted, name)


def _deploy_default_model(
    model_helper: ModelHelper, e2e_config: E2EConfig, name: str
) -> dict:
    """Deploy the configured default model with vLLM under the given name."""
    return model_helper.deploy_model(
        repo_id=e2e_config.models.default_model,
        source=e2e_config.models.source,
        name=name,
        backend="vLLM",
        backend_version=resolve_backend_version(e2e_config, "vLLM"),
        replicas=1,
        wait=True,
        timeout=e2e_config.models.deploy_timeout,
    )


@pytest.mark.stability
@pytest.mark.model
@pytest.mark.nvidia
@allure.feature("Stability")
@allure.story("Model serving stability")
class TestModelStability:
    """Model-side stability scenarios against the session deployment."""

    @allure.title("Delete a model and redeploy it under the same name")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_delete_and_redeploy_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """Deleting a deployment frees its name for a fresh redeploy."""
        name = model_name(e2e_config, "e2e-test-redeploy")

        with allure.step("Stop other running models to free GPU resources"):
            # The scenario schedules its own instance, so a leftover holding
            # the GPU must not fail the readiness wait below. The
            # session-shared model is spared: its fixture is created once
            # per session, and a request after a stop here would receive
            # a stopped model.
            spared = []
            shared = gpustack_client.get_model_by_name(
                model_name(e2e_config, "e2e-shared-vllm")
            )
            if shared is not None:
                spared.append(shared["id"])
            stopped = model_helper.stop_running_models(exclude_ids=spared)
            allure.attach(
                "\n".join(stopped) if stopped else "no running models",
                name="Stopped models",
                attachment_type=allure.attachment_type.TEXT,
            )

        with allure.step(f"Deploy {e2e_config.models.default_model} as '{name}'"):
            model1 = _deploy_default_model(model_helper, e2e_config, name)
            cleanup_models.append(model1["id"])
            _attach_json(model1, "First deployment")

        with allure.step("Verify the first deployment serves inference"):
            verify_model_inference(model_helper, name)

        with allure.step("Delete the model and wait until it is gone"):
            first_model_id = model1["id"]
            assert model_helper.delete_model_and_wait(
                first_model_id
            ), f"Model {first_model_id} was not fully deleted"

        with allure.step(f"Redeploy '{name}' while the deletion propagates"):
            retries = 0
            for attempt in range(REDEPLOY_NAME_CONFLICT_ATTEMPTS):
                try:
                    model2 = _deploy_default_model(model_helper, e2e_config, name)
                    break
                except GPUStackClientError as e:
                    if (
                        e.status_code != 409
                        or attempt == REDEPLOY_NAME_CONFLICT_ATTEMPTS - 1
                    ):
                        raise
                    retries += 1
                    logger.info(
                        f"Redeploy of '{name}' collided with the in-flight "
                        f"deletion (409), retry {retries}"
                    )
                    time.sleep(0.5)
            cleanup_models.append(model2["id"])
            _attach_json(
                {"name_conflict_409_retries": retries}, "Redeploy retry census"
            )
            _attach_json(model2, "Redeployed model")

        with allure.step("Verify the redeployment is fresh, not a resurrection"):
            # A real redeploy creates a new row: the old id must not come
            # back, and the name must resolve to the new deployment.
            assert (
                model2["id"] != first_model_id
            ), f"Redeployed model reused the deleted id {first_model_id}"
            found = gpustack_client.get_model_by_name(name)
            assert found is not None and found["id"] == model2["id"], (
                f"Model '{name}' does not resolve to the redeployed id "
                f"{model2['id']} (found: {found})"
            )

        with allure.step("Verify the redeployed model serves inference"):
            verify_model_inference(model_helper, name)

    @allure.title(
        "OpenAI-compatible API: chat, multi-turn chat, streaming and model listing"
    )
    @allure.severity(allure.severity_level.CRITICAL)
    def test_openai_compatible_api(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
    ):
        """The serving surface of a running deployment answers the OpenAI API."""
        model = live_shared_vllm_model["name"]

        with allure.step(
            "Single-turn chat completion answers with the model asked for"
        ):
            response = gpustack_client.chat_completion(
                model=model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=50,
            )
            assert response["choices"][0]["message"]["content"], "Empty response"
            assert response["model"] == model, (
                f"Response names model '{response.get('model')}' instead of "
                f"the requested '{model}'"
            )
            _attach_json(response, "Single-turn response")

        with allure.step("Multi-turn conversation keeps the message history"):
            # The strict helper asserts the second turn actually recalls
            # the planted fact, so a stack that drops or scrambles history
            # cannot pass with a merely non-empty answer.
            verify_multi_turn_memory(gpustack_client, model, fact="42")

        with allure.step("Streaming chat completion delivers SSE chunks"):
            verify_model_streaming(gpustack_client, model)

        with allure.step("Model listing exposes the deployment"):
            listed = gpustack_client.openai_list_models()
            model_ids = [item.get("id") for item in listed.get("data", [])]
            _attach_json(model_ids, "Listed model ids")
            assert model_ids, "The model listing is empty"
            assert model in model_ids, (
                f"Deployed model '{model}' is missing from the listing: " f"{model_ids}"
            )


@pytest.mark.stability
@pytest.mark.worker
@pytest.mark.nvidia
@allure.feature("Stability")
@allure.story("Worker restart recovery")
class TestWorkerRestart:
    """Model availability across a worker runtime restart."""

    @pytest.fixture
    def worker_container(
        self, e2e_config: E2EConfig, request: pytest.FixtureRequest
    ) -> tuple[DockerManager, str]:
        """Docker manager and the container hosting the session worker.

        In deploy mode the session server is the shared all-in-one
        container, so restarting it restarts the embedded worker (the
        server inside goes down with it and must come back too). A session
        connected to an externally managed server cannot restart the
        worker process, so the scenario skips there instead of pretending
        to.
        """
        if e2e_config.test_mode == "connect":
            pytest.skip(
                "Worker restart needs a Docker-managed deployment; the "
                "connect-mode server manages its worker externally"
            )
        try:
            docker_manager = request.getfixturevalue("docker_manager")
        except DockerError as e:
            pytest.skip(f"Docker is unavailable on the test host: {e}")

        container_name = docker_manager._get_container_name(SHARED_SERVER_ROLE)
        if not docker_manager.is_container_running(container_name):
            pytest.skip(
                "The session server is not the Docker-deployed shared "
                "container; its worker is managed externally"
            )
        return docker_manager, container_name

    @allure.title("A running model survives a worker restart")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_model_survives_worker_restart(
        self,
        worker_container,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        """The worker comes back and the model recovers without a redeploy."""
        model = live_shared_vllm_model
        docker_manager, container_name = worker_container

        with allure.step("Record the baseline: model instances and their worker"):
            instances = model_helper.get_model_instances(model["id"])
            assert instances, f"Model '{model['name']}' has no instances"
            worker_id = instances[0]["worker_id"]
            _attach_json(
                {
                    "model": {
                        key: model.get(key)
                        for key in ("id", "name", "state", "replicas", "ready_replicas")
                    },
                    "instance_states": [
                        {
                            key: instance.get(key)
                            for key in ("id", "state", "worker_id", "worker_ip")
                        }
                        for instance in instances
                    ],
                    "worker": gpustack_client.get_worker(worker_id),
                },
                "Baseline before the restart",
            )

        with allure.step("Verify the model serves before the restart"):
            verify_model_inference(model_helper, model["name"])

        restart_started = time.monotonic()
        with allure.step(f"Restart the worker container {container_name}"):
            docker_manager.restart_container(container_name)

        timings = {}
        with allure.step("Wait for the server to answer again"):
            # The shared container hosts the server alongside the worker,
            # so the server must also pass its health gate before the API
            # queries below make sense.
            wait_for_server_healthy(gpustack_client, timeout=300)
            timings["server_healthy_after_s"] = round(
                time.monotonic() - restart_started, 1
            )

        with allure.step("Wait for the worker to be ready again"):
            wait_for_worker_ready(gpustack_client, worker_id, timeout=300)
            timings["worker_ready_after_s"] = round(
                time.monotonic() - restart_started, 1
            )

        with allure.step("Wait for the model to become ready again"):
            recovered = wait_for_model_ready(
                gpustack_client, model["id"], timeout=e2e_config.models.deploy_timeout
            )
            timings["model_ready_after_s"] = round(
                time.monotonic() - restart_started, 1
            )
            _attach_json(recovered, "Model after recovery")
            _attach_json(
                model_helper.get_model_instances(model["id"]),
                "Instances after recovery",
            )

        with allure.step("Verify the model serves again after the restart"):
            # The gateway re-syncs its routes right after a restart, so the
            # first requests can still answer 502/503 — poll until served.
            wait_for_model_serving(gpustack_client, model["name"])
            timings["first_inference_after_s"] = round(
                time.monotonic() - restart_started, 1
            )
            _attach_json(
                {
                    "restarted_container": container_name,
                    "note": (
                        "Restarting the shared all-in-one container restarts "
                        "the embedded worker (and the server with it)"
                    ),
                    "timings": timings,
                },
                "Restart recovery summary",
            )


@pytest.mark.stability
@pytest.mark.nvidia
@pytest.mark.slow
@allure.feature("Stability")
@allure.story("Server restart persistence")
class TestServerRestart:
    """Database-persisted state across a server restart."""

    @pytest.fixture(scope="class")
    def server_env(self, e2e_config: E2EConfig, request: pytest.FixtureRequest):
        """Dedicated all-in-one environment for the restart scenario.

        The scenario restarts the server deliberately, so it runs on its
        own container instead of the session's shared server: the
        host-network ports collide, and the shared deployment (with the
        password stored in its persisted data) should not be disturbed.
        All e2e containers are removed first so leftover deployments cannot
        hold the ports.

        The teardown removes the dedicated container and restores the
        shared server, so this scenario no longer has to run last:
        anything scheduled after it finds the healthy shared stack the
        session started with.
        """
        if e2e_config.test_mode == "connect":
            pytest.skip(
                "Server restart needs a Docker-managed deployment; the "
                "connect-mode server runs outside this harness"
            )
        if e2e_config.release_validation:
            pytest.skip(
                "Server restart removes every e2e container, including the "
                "release run's containers; release validation keeps its "
                "stack until its own teardown"
            )
        try:
            docker_manager = request.getfixturevalue("docker_manager")
        except DockerError as e:
            pytest.skip(f"Docker is unavailable on the test host: {e}")

        docker_manager.cleanup_all(include_shared=True)

        admin_password = e2e_config.server.admin_password or "Admin@123"

        docker_manager.run_allinone(
            bootstrap_password=admin_password,
        )

        time.sleep(e2e_config.docker.startup_wait)

        yield {
            "password": admin_password,
            "server_url": docker_manager.get_server_url(),
        }

        if not e2e_config.test.cleanup:
            logger.warning(
                "cleanup disabled: dedicated restart stack left running, "
                "shared server NOT restored (its ports stay occupied)"
            )
            return
        docker_manager.cleanup_all()
        # Restore the shared server the session started with. The
        # dedicated container held its ports, so this must not be attempted
        # before it is removed. A restore failure must not flip this
        # scenario's own result: log it and attach the container logs.
        try:
            _ensure_shared_server(docker_manager, e2e_config)
        except Exception as e:
            logger.error(f"Failed to restore the shared server: {e}")
            try:
                logs = docker_manager.get_container_logs(
                    docker_manager._get_container_name(SHARED_SERVER_ROLE),
                    tail=100,
                )
            except Exception:
                logs = "container logs unavailable"
            allure.attach(
                logs,
                name="Shared server restore failure logs",
                attachment_type=allure.attachment_type.TEXT,
            )

    @allure.title("Model and API keys survive a server restart")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_state_survives_server_restart(
        self,
        server_env,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """One restart cycle verifies both persisted-state contracts:
        the deployment auto-recovers and pre-restart credentials keep
        working."""
        server_url = server_env["server_url"]
        admin_password = server_env["password"]

        client = GPUStackClient(base_url=server_url, admin_password=admin_password)
        with client:
            with allure.step("Wait for the server and record its version"):
                wait_for_server_healthy(client, timeout=300)
                _attach_json(client.get_version(), "Server version before restart")

            with allure.step(
                f"Deploy {e2e_config.models.default_model} and verify it serves"
            ):
                model_helper = ModelHelper(client)
                model_name_ = model_name(e2e_config, "e2e-test-server-restart")
                model = _deploy_default_model(model_helper, e2e_config, model_name_)
                model_id = model["id"]
                _attach_json(model, "Model before the restart")
                verify_model_inference(model_helper, model_name_)

            with allure.step("Create an API key and verify it authenticates"):
                api_key = client.create_api_key(
                    name="e2e-test-restart-key",
                    description="Key created before the server restart",
                )
                key_value = api_key["value"]
                assert key_value, "The created API key has no value"
                _attach_api_key(api_key, "API key created before the restart")
                key_client = GPUStackClient(base_url=server_url, api_key=key_value)
                with key_client:
                    user = key_client.get_current_user()
                    assert user["username"] == "admin"

        with allure.step("Restart the server container"):
            restart_started = time.monotonic()
            container_name = docker_manager._get_container_name("allinone")
            docker_manager.restart_container(container_name)

        timings = {}
        client = GPUStackClient(base_url=server_url, admin_password=admin_password)
        with client:
            with allure.step("Wait for the server to be healthy again"):
                wait_for_server_healthy(client, timeout=300)
                timings["server_healthy_after_s"] = round(
                    time.monotonic() - restart_started, 1
                )

            with allure.step("Verify the deployment persisted and recovered"):
                # The model row and its replicas live in the database, so the
                # same id must come back ready without a redeploy.
                recovered = wait_for_model_ready(
                    client, model_id, timeout=e2e_config.models.deploy_timeout
                )
                timings["model_ready_after_s"] = round(
                    time.monotonic() - restart_started, 1
                )
                assert recovered["name"] == model["name"], (
                    f"Recovered model name '{recovered.get('name')}' does not "
                    f"match '{model['name']}'"
                )
                assert recovered["replicas"] == model["replicas"], (
                    f"Replica count changed across the restart: "
                    f"{model.get('replicas')} -> {recovered.get('replicas')}"
                )
                _attach_json(
                    {"before_restart": model, "after_restart": recovered},
                    "Model state across the restart",
                )

            with allure.step("Verify the pre-restart API key still authenticates"):
                key_client = GPUStackClient(base_url=server_url, api_key=key_value)
                with key_client:
                    user = key_client.get_current_user()
                    assert user["username"] == "admin"

                    with allure.step(
                        "...and can run inference with the recovered model"
                    ):
                        # The gateway re-syncs its routes right after a
                        # restart, so the first requests can still answer
                        # 502/503 — poll until the model actually serves.
                        response = wait_for_model_serving(key_client, model["name"])
                        assert response["choices"][0]["message"][
                            "content"
                        ], "Recovered model returned an empty answer"
                        timings["first_inference_after_s"] = round(
                            time.monotonic() - restart_started, 1
                        )
                        _attach_json(response, "Inference via the pre-restart key")

            with allure.step("Verify new API keys can be created after the restart"):
                fresh_key = client.create_api_key(
                    name="e2e-test-restart-key-post",
                    description="Key created after the server restart",
                )
                _attach_api_key(fresh_key, "API key created after the restart")
                fresh_client = GPUStackClient(
                    base_url=server_url, api_key=fresh_key["value"]
                )
                with fresh_client:
                    user = fresh_client.get_current_user()
                    assert user["username"] == "admin"

            if e2e_config.test.cleanup:
                client.delete_api_key(fresh_key["id"])
                client.delete_api_key(api_key["id"])
                client.delete_model(model_id)

        _attach_json(
            {"restarted_container": container_name, "timings": timings},
            "Restart recovery summary",
        )
