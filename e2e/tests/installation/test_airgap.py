"""Airgap offline-deployment tests.

Reproduces the customer airgap topology on a single GPU host through the
sandbox in ``e2e/fixtures/airgap/sandbox/``: a Docker-in-Docker workspace
on an internal-only network pulls GPUStack and runner images through a
private registry mirror, then serves the UI on a published port. This is
the offline equivalent of the "jumper + airgap GPU EC2" cloud flow:

- TC1 network isolation: the workspace plane has no egress, the online
  plane still works (three-way proof)
- TC2 offline image distribution: the inner dockerd pulls the runner image
  through the mirror
- TC3 offline deployment: local-path model deploy + chat through the
  product proxy path
- TC4 negative control: with the registry down, pulls must fail — proving
  the mirror is the only image source (no docker.io bypass)
- TC5 version switch: restart GPUStack with a newer tag over the existing
  data directory (offline upgrade: schema migration + serving continuity)

Run with: pytest e2e/tests/installation/test_airgap.py -v -m airgap

Requires the ``airgap`` section in the e2e config; the suite is skipped
when it is not configured. See config.yaml.example for the full reference.
"""

import json
import logging
import time

import allure
import pytest

from e2e.utils.airgap import AirgapSandbox
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import AirgapConfig
from e2e.utils.ssh import ExecutorError, SSHExecutor

logger = logging.getLogger(__name__)

# The image the negative control (TC4) pulls: small, part of the offline
# image set, and present in the private registry after prep.
NEGATIVE_CONTROL_IMAGE = "gpustack/runtime:pause"


@pytest.fixture(scope="module")
def airgap_config(e2e_config) -> AirgapConfig:
    """Gate the whole module on explicit airgap configuration."""
    cfg = e2e_config.airgap
    if not cfg.enabled or not cfg.host:
        pytest.skip(
            "airgap suite not enabled (set airgap.enabled + airgap.host in the e2e config)"
        )
    if not cfg.version.gpustack_tag:
        pytest.skip("airgap.version.gpustack_tag not configured")
    return cfg


@pytest.fixture(scope="module")
def airgap_sandbox(airgap_config) -> AirgapSandbox:
    """Upload the sandbox scripts to the GPU host and write its .env."""
    executor = SSHExecutor(airgap_config.host, airgap_config.port)
    sandbox = AirgapSandbox(executor, airgap_config, airgap_config.version)
    sandbox.upload()
    sandbox.write_env(airgap_config.version)
    return sandbox


@pytest.fixture(scope="module")
def airgap_round(airgap_sandbox):
    """Ensure a sandbox round is available for the tests.

    Default (airgap.fresh_round=false): a healthy sandbox from a previous
    round that already runs the configured version is reused as-is, so
    iterating on single cases does not pay the round cost each time.
    Anything not reusable (nothing running, a different version, a missing
    registry tag or staged model) falls back to the full clean round:
    reset wipes the workspace filesystems so every image is re-pulled
    through the mirror — the path under test — while the registry and the
    staged model cache are kept, so a re-run only re-pushes missing tags.
    """
    sandbox = airgap_sandbox

    if not sandbox.config.fresh_round and sandbox.round_reusable():
        with allure.step("probe the reusable sandbox for server health"):
            healthy = False
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if _healthy(sandbox):
                    healthy = True
                    break
                time.sleep(5)
        if healthy:
            with allure.step("reuse the healthy sandbox from a previous round"):
                sandbox.attach(
                    "round: reused existing sandbox",
                    "compose stack up, inner dockerd responsive, gpustack "
                    "running the configured image, runner tag in the "
                    "private registry, model staged — reset/prep/start "
                    "skipped (airgap.fresh_round: true forces a clean round)",
                )
                logger.info("reusing the existing airgap sandbox at %s", sandbox.ui_url)
                return sandbox
        logger.info("reuse candidate unhealthy; running a full round")

    logger.info("airgap round: reset + prep + start (this can take a while)")
    with allure.step("reset the workspace"):
        sandbox.run_attached("round: reset output", sandbox.reset)
    with allure.step("prepare the offline image set and model cache"):
        sandbox.run_attached("round: prep output (tail)", sandbox.prep, tail=25)
    with allure.step("start GPUStack in the workspace"):
        sandbox.run_attached("round: run output", sandbox.start_gpustack)

    deadline = time.monotonic() + 600
    last_error = None
    while time.monotonic() < deadline:
        probe = GPUStackClient(
            base_url=sandbox.ui_url,
            admin_password=sandbox.config.bootstrap_password,
            timeout=15,
        )
        try:
            if probe.health_check():
                probe.close()
                logger.info("airgap GPUStack healthy at %s", sandbox.ui_url)
                break
        except Exception as e:  # noqa: BLE001 - probe until deadline
            last_error = e
        finally:
            probe.close()
        time.sleep(5)
    else:
        pytest.fail(f"airgap GPUStack not healthy within 600s (last: {last_error})")
    return sandbox


@pytest.fixture(scope="module")
def airgap_clients(airgap_round):
    """Client factory for the sandbox GPUStack; closes clients on teardown."""
    created = []

    def _make(api_key: str = "") -> GPUStackClient:
        client = GPUStackClient(
            base_url=airgap_round.ui_url,
            api_key=api_key,
            admin_password="" if api_key else airgap_round.config.bootstrap_password,
            timeout=60,
        )
        created.append(client)
        return client

    yield _make
    for client in created:
        client.close()


def _wait_until(
    predicate, timeout: int, interval: int = 10, what: str = "condition", state=None
):
    """Poll a predicate until it holds or the timeout expires.

    Logs a progress line every 30 seconds so long waits (instance
    convergence, upgrade health) show what they are waiting on; ``state``
    is an optional callable returning a short status string for the line.
    """
    deadline = time.monotonic() + timeout
    start = time.monotonic()
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        elapsed = time.monotonic() - start
        if state and int(elapsed) % 30 < interval:
            logger.info("waiting for %s (%ds elapsed): %s", what, int(elapsed), state())
        time.sleep(interval)
    pytest.fail(f"timed out after {timeout}s waiting for {what}")


def _chat_and_verify(clients, model_name: str, prompt: str) -> dict:
    """Create a fresh API key and get a chat completion through the proxy."""
    key = clients().create_api_key(name=f"airgap-{int(time.time())}")
    client = clients(key["value"])

    def _try_chat():
        try:
            return client.chat_completion(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=16,
                # Thinking models spend the whole small budget on the
                # reasoning segment and return empty content; disable it.
                chat_template_kwargs={"enable_thinking": False},
            )
        except GPUStackClientError as e:
            # The gateway re-syncs its route after a version switch or a
            # fresh deploy and briefly refuses connections upstream.
            if e.status_code not in (502, 503, 504):
                raise
            return None

    response = _wait_until(
        _try_chat, timeout=180, interval=5, what="chat through the proxy"
    )
    message = (response.get("choices") or [{}])[0].get("message", {})
    # Reasoning-parser backends return null content with the text in a
    # reasoning field; either counts as served.
    content = (
        message.get("content")
        or message.get("reasoning_content")
        or message.get("reasoning")
    )
    assert content, f"empty chat content: {json.dumps(response)[:500]}"
    return response


@allure.feature("Installation & Deployment")
@allure.story("AirGap Installation")
@pytest.mark.airgap
@pytest.mark.installation
@pytest.mark.nvidia
@pytest.mark.slow
class TestAirgapOfflineDeployment:
    """Offline (airgap) installation and deployment on a single GPU host."""

    @allure.title("Network isolation")
    def test_network_isolation(self, airgap_round):
        """TC1: the workspace plane is isolated, the online plane is not."""
        sandbox = airgap_round

        with allure.step("workspace (airgap network) has no internet access"):
            result = sandbox.inner("curl -m 5 -sI https://gpustack.ai", check=False)
            assert result.returncode != 0, (
                "workspace can reach the internet — the airgap is broken:\n"
                f"{result.stdout}"
            )

        with allure.step("host online plane still reaches the internet (control)"):
            result = sandbox.host(
                "docker run --rm curlimages/curl -s -o /dev/null -m 10 -w '%{http_code}' "
                "https://gpustack.ai",
                check=False,
            )
            sandbox.attach("TC1: online plane control", result.stdout + result.stderr)
            assert result.returncode == 0 and result.stdout.strip() == "200", (
                "online plane cannot reach the internet "
                f"(rc={result.returncode}): {result.stderr}"
            )

        with allure.step("a container on the airgap network has no egress"):
            result = sandbox.host(
                "docker run --rm --network airgap-net curlimages/curl "
                "-m 5 -sI https://gpustack.ai",
                check=False,
            )
            assert result.returncode != 0, (
                "airgap-net allows egress:\n" f"{result.stdout}"
            )

        with allure.step("attach sandbox state evidence"):
            sandbox.attach("TC1: compose services", sandbox.compose_ps())

    @allure.title("Offline image distribution")
    def test_offline_image_distribution(self, airgap_round, airgap_clients):
        """TC2: the inner dockerd pulls the runner image through the mirror.

        The pull verifies every layer digest, so success also proves the
        copy-images -> registry -> mirror transfer was byte-exact.
        """
        sandbox = airgap_round
        runner = (
            f"gpustack/runner:cuda{airgap_round.config.version.cuda_version}"
            f"-vllm{airgap_round.config.version.vllm_version}"
        )
        client = airgap_clients()

        with allure.step(
            "inner daemon mirror configuration points at the private registry"
        ):
            registry_config = sandbox.inner_registry_config()
            sandbox.attach("TC2: inner docker info (registry)", registry_config)
            assert (
                "registry:5000" in registry_config
            ), "inner daemon is not configured with the registry mirror"

        previous_model = client.get_model_by_name(sandbox.config.model_name)
        if previous_model:
            with allure.step("remove the previous deployment using the runner image"):
                client.delete_model(previous_model["id"])
                _wait_until(
                    lambda: client.get_model_by_name(sandbox.config.model_name) is None,
                    timeout=180,
                    interval=5,
                    what="previous model deletion",
                    state=lambda: _instance_state(client, previous_model["id"]),
                )

        with allure.step(f"runner image {runner} is not cached in the workspace"):

            def remove_runner():
                sandbox.inner_rmi(runner)
                images = sandbox.inner_images()
                return not any(line.strip() == runner for line in images.splitlines())

            _wait_until(
                remove_runner,
                timeout=180,
                interval=5,
                what=f"runner image {runner} to be removable",
            )
            images = sandbox.inner_images()
            sandbox.attach("TC2: inner images before pull", images)
            assert not any(
                line.strip() == runner for line in images.splitlines()
            ), "runner image unexpectedly present after rmi"

        with allure.step("pull the runner image on the inner dockerd (via mirror)"):
            # Retry transient transport failures. Integrity failures are
            # terminal because a later successful attempt would hide a
            # registry or image-distribution correctness problem.
            # Snapshot the cumulative blob-GET count: the assertion below
            # must only see requests served during this pull.
            hits_before = sandbox.registry_blob_hits("gpustack/runner")
            for attempt in range(1, 4):
                result = sandbox.inner_pull(runner, timeout=1800, check=False)
                output = sandbox.pull_output(result)
                sandbox.attach(
                    f"TC2: inner pull output (attempt {attempt})",
                    output,
                )
                if result.returncode == 0:
                    break
                if _is_pull_integrity_error(output):
                    logger.error(
                        "pull attempt %d failed image integrity verification", attempt
                    )
                    break
                if attempt < 3:
                    logger.warning("pull attempt %d failed, retrying", attempt)
            assert (
                result.returncode == 0
            ), f"offline pull failed after {attempt} attempt(s):\n{output[-2000:]}"
            assert (
                "Status: Downloaded" in output
            ), f"expected a fresh download, got: {output[-500:]}"

        with allure.step("registry actually served the image layers"):
            hits = sandbox.registry_blob_hits("gpustack/runner", baseline=hits_before)
            logs = sandbox.registry_logs(grep="GET /v2/gpustack/runner", tail=30)
            sandbox.attach(
                "TC2: registry runner GETs",
                f"blob GET 200s served during this pull: {hits}\n\n{logs}",
            )
            assert hits > 0, (
                "the registry served no runner blob GETs during this pull "
                f"(served={hits}, baseline={hits_before}) — the mirror was not used"
            )

        with allure.step("runner image present in the inner store"):
            images = sandbox.inner_images()
            assert runner in images, f"runner missing after pull:\n{images}"

    @allure.title("Offline model deployment and chat")
    def test_offline_model_deployment_and_chat(self, airgap_round, airgap_clients):
        """TC3: deploy the staged model from a local path and chat with it."""
        sandbox = airgap_round
        model_name = sandbox.config.model_name
        client = airgap_clients()
        previous_model = client.get_model_by_name(model_name)
        previous_model_id = previous_model["id"] if previous_model else None

        with allure.step("deploy the model from the local cache path"):
            # The deploy script fail-fasts on a transient instance error
            # state; the product's restart_on_error usually recovers from
            # it (e.g. engine startup racing another workload draining the
            # shared GPU), so a failed exit is not fatal here — the next
            # step polls the API for convergence instead. A new model ID is
            # required so a failure before creation cannot reuse old state.
            try:
                output = sandbox.deploy_model()
            except ExecutorError as e:
                output = str(e)
                logger.warning("deploy script exited non-zero, polling for recovery")
            sandbox.attach("TC3: deploy output", output)

        with allure.step(
            "model record exists and reflects the configured vLLM version"
        ):
            model = _wait_until(
                lambda: client.get_model_by_name(model_name),
                timeout=120,
                interval=5,
                what=f"model {model_name} to exist",
            )
            sandbox.attach(
                "TC3: model record", json.dumps(model, indent=2, default=str)
            )
            assert previous_model_id is None or model["id"] != previous_model_id, (
                "deployment did not create a new model; the previous model "
                f"id={previous_model_id} is still present"
            )
            assert (
                model.get("backend_version") == sandbox.config.version.vllm_version
            ), (
                f"backend_version={model.get('backend_version')} "
                f"expected {sandbox.config.version.vllm_version}"
            )

        with allure.step("instance reaches running (self-heal window)"):
            # generous window: on a GPU shared with other workloads the
            # instance may go through several restart_on_error cycles
            # (engine startup contention) before converging
            _wait_until(
                lambda: _instance_running(client, model["id"]),
                timeout=1800,
                interval=15,
                what="deployed instance to reach running",
                state=lambda: _instance_state(client, model["id"]),
            )

        with allure.step("chat completion through the product proxy path"):
            response = _chat_and_verify(
                airgap_clients, model_name, "What is 2+3? Answer with just the number."
            )
            sandbox.attach(
                "TC3: chat response", json.dumps(response, indent=2, default=str)
            )

    @allure.title("Registry outage negative control")
    def test_registry_outage_negative_control(self, airgap_round):
        """TC4: with the registry down, inner pulls must fail.

        Proves the mirror is the only image source: there is no fallback to
        docker.io from the airgap network. The registry is restored and the
        pull repeated afterwards (self-healing round).
        """
        sandbox = airgap_round

        with allure.step(f"ensure {NEGATIVE_CONTROL_IMAGE} is not cached"):
            sandbox.inner_rmi(NEGATIVE_CONTROL_IMAGE)

        with allure.step("stop the private registry"):
            sandbox.stop_registry()
            try:
                with allure.step("inner pull fails while the registry is down"):
                    result = sandbox.inner_pull(
                        NEGATIVE_CONTROL_IMAGE, timeout=120, check=False
                    )
                    output = result.stdout + result.stderr
                    sandbox.attach("TC4: pull with registry down", output)
                    assert result.returncode != 0, (
                        "pull succeeded with the registry stopped — "
                        "an unexpected image source is in play:\n"
                        f"{output}"
                    )
                    assert (
                        "registry:5000" in output
                        or "registry-1.docker.io" in output
                        or "airgap" in output.lower()
                        or "no such host" in output.lower()
                    ), f"unexpected failure mode:\n{output}"
            finally:
                with allure.step("restart the registry (restore)"):
                    sandbox.start_registry()

            with allure.step("inner pull succeeds again once the registry is back"):
                result = sandbox.inner_pull(
                    NEGATIVE_CONTROL_IMAGE, timeout=300, check=False
                )
                output = result.stdout + result.stderr
                sandbox.attach("TC4: pull after registry restore", output)
                assert result.returncode == 0, f"restore pull failed:\n{output}"

    @allure.title("Version switch upgrade")
    def test_version_switch_upgrade(self, airgap_round, airgap_clients):
        """TC5: switch GPUStack to a newer version over the existing data.

        The offline upgrade path: the new gpustack image is served by the
        same private registry, and the container restarts over the existing
        data directory — schema migration included. The model deployed by
        TC3 must survive the upgrade and keep serving.
        """
        sandbox = airgap_round
        cfg = sandbox.config
        upgrade = cfg.upgrade_to
        if not upgrade.gpustack_tag:
            pytest.skip("airgap.upgrade_to not configured")

        client = airgap_clients()
        with allure.step("capture the pre-upgrade state"):
            model = client.get_model_by_name(cfg.model_name)
            assert model, "precondition failed: model from the deploy test not found"
            pre_state = {
                "id": model["id"],
                "name": model["name"],
                "backend_version": model.get("backend_version"),
            }
            sandbox.attach(
                "TC5: pre-upgrade model", json.dumps(model, indent=2, default=str)
            )

        with allure.step(f"prep the offline image set for {upgrade.gpustack_tag}"):
            sandbox.write_env(upgrade)
            prep_out = sandbox.prep()
            sandbox.attach(
                "TC5: prep output (tail)", "\n".join(prep_out.splitlines()[-25:])
            )

        with allure.step("restart GPUStack with the new tag over the same data"):
            run_out = sandbox.start_gpustack()
            sandbox.attach("TC5: run output", run_out)

        with allure.step("wait for the upgraded server to become healthy"):
            _wait_until(
                lambda: _healthy(sandbox),
                timeout=600,
                interval=10,
                what="upgraded server health",
            )

        with allure.step("model record survived the upgrade (data + schema migration)"):
            upgraded_client = airgap_clients()
            model_after = upgraded_client.get_model_by_name(cfg.model_name)
            assert model_after, "model disappeared after the upgrade"
            assert (
                model_after["id"] == pre_state["id"]
            ), f"model id changed across upgrade: {pre_state['id']} -> {model_after['id']}"
            assert model_after["name"] == pre_state["name"]
            assert model_after.get("backend_version") == pre_state["backend_version"], (
                "backend_version changed across upgrade: "
                f"{pre_state['backend_version']} -> {model_after.get('backend_version')}"
            )
            sandbox.attach(
                "TC5: post-upgrade model",
                json.dumps(model_after, indent=2, default=str),
            )

        with allure.step("the deployed instance keeps serving after the upgrade"):
            _wait_until(
                lambda: _instance_running(upgraded_client, model_after["id"]),
                timeout=900,
                interval=15,
                what="instance running after upgrade",
                state=lambda: _instance_state(upgraded_client, model_after["id"]),
            )
            response = _chat_and_verify(
                airgap_clients,
                cfg.model_name,
                "Reply with the single word: ok",
            )
            sandbox.attach(
                "TC5: post-upgrade chat", json.dumps(response, indent=2, default=str)
            )

        with allure.step("verify the upgraded server image and version"):
            expected_image = f"gpustack/gpustack:{upgrade.gpustack_tag}"
            actual_image = sandbox.running_gpustack_image()
            assert (
                actual_image == expected_image
            ), f"GPUStack container image is {actual_image}, expected {expected_image}"
            version_info = upgraded_client.get_version()
            sandbox.attach(
                "TC5: server version",
                json.dumps(version_info, indent=2, default=str),
            )
            assert _version_matches_tag(version_info, upgrade.gpustack_tag), (
                f"server version is {version_info.get('version')}, "
                f"expected {upgrade.gpustack_tag}"
            )


def _is_pull_integrity_error(output: str) -> bool:
    normalized = output.lower()
    return any(
        marker in normalized
        for marker in (
            "digest mismatch",
            "checksum mismatch",
            "unexpected digest",
            "verification failed",
        )
    )


def _version_matches_tag(version_info: dict, tag: str) -> bool:
    actual = str(version_info.get("version") or "")
    return actual.removeprefix("v") == tag.removeprefix("v")


def _healthy(sandbox: AirgapSandbox) -> bool:
    probe = GPUStackClient(
        base_url=sandbox.ui_url,
        admin_password=sandbox.config.bootstrap_password,
        timeout=15,
    )
    try:
        return probe.health_check()
    except Exception:  # noqa: BLE001 - probe until deadline
        return False
    finally:
        probe.close()


def _instance_running(client: GPUStackClient, model_id: int) -> bool:
    result = client.list_model_instances(model_id=model_id)
    items = result if isinstance(result, list) else result.get("items", [])
    return bool(items) and all(i.get("state") == "running" for i in items)


def _instance_state(client: GPUStackClient, model_id: int) -> str:
    """One-line instance status for wait-progress log lines."""
    try:
        result = client.list_model_instances(model_id=model_id)
        items = result if isinstance(result, list) else result.get("items", [])
        if not items:
            return "no instance yet"
        return ", ".join(
            f"{i.get('state')} "
            f"(restarts {i.get('restart_count', '?')}, {_state_summary(i)})"
            for i in items
        )
    except Exception as e:  # noqa: BLE001 - progress line only
        return f"query failed: {e}"


def _state_summary(instance: dict) -> str:
    """First line of state_message, uncut — hard character limits slice
    identifiers like image names mid-string and hide the actual failure."""
    message = str(instance.get("state_message") or "").strip()
    if not message:
        return "no message"
    return message.splitlines()[0]
