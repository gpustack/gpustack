"""TLS installation tests.

Deploy GPUStack with a self-signed server certificate so the gateway serves
HTTPS on the TLS port, in two scenarios:

Scenario 1 (all-in-one): a single container runs server + embedded worker
(--enable-worker). The embedded worker registers over the internal loopback
(the default server URL for embedded workers is http://127.0.0.1:<api_port>),
while the API and inference traffic go through the HTTPS endpoint.

Scenario 2 (server / worker split): a server-only container starts with no
worker; a separate worker container then registers over HTTPS using the
registration command from the API. The worker starts without the server CA
in its trust store, so registration exercises the CA bootstrap path: the
GPUSTACK_SERVER_CA_CERT_SHA256 checksum from the registration command is
compared against the bundle served at /v2/cacerts, imported into the
worker's system trust store, and only then the first connection verifies.

Both scenarios verify worker registration and deploy the catalog model
(qwen3-0.6b by default) with a chat completion over HTTPS.

Requires port 443 free on the Docker host. Run with:
pytest e2e/tests/installation/test_tls.py -v -m tls
"""

import ipaddress
import json
import logging
import time
from pathlib import Path
from typing import Generator, Optional

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.docker import DockerManager
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper
from e2e.utils.wait import (
    wait_for_any_worker_ready,
    wait_for_condition,
    wait_for_server_healthy,
)

logger = logging.getLogger(__name__)

# Certificate files are generated on the Docker host and mounted read-only
# into the containers at this path; the server references the files by their
# container paths.
CONTAINER_CERT_DIR = "/etc/gpustack/tls"
HOST_CERT_DIR = "/tmp/gpustack-e2e/tls-certs"

# Server log line emitted when the gateway picks up the TLS certificate
# (gpustack/server/server.py).
TLS_SERVE_LOG_PATTERN = "will serve TLS"


def _redact_secrets(env: dict) -> dict:
    """Mask token-bearing environment values before attaching them."""
    return {
        key: ("***" if "TOKEN" in key.upper() else value)
        for key, value in (env or {}).items()
    }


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


def _fingerprint_digest(openssl_output: str) -> Optional[str]:
    """Extract a fingerprint line from openssl output as bare lowercase hex."""
    for line in openssl_output.splitlines():
        if "ingerprint" in line and "=" in line:
            digest = line.split("=", 1)[1].strip()
            return digest.replace(":", "").lower()
    return None


def _generate_server_certificate(docker_manager: DockerManager) -> dict:
    """Generate a self-signed server certificate on the Docker host.

    The certificate is issued for the Docker host itself, so clients and the
    worker can connect to https://<docker host> without --insecure-tls.

    Returns:
        Paths on the Docker host, the HTTPS URL, and the certificate
        fingerprint.
    """
    host = docker_manager.executor.host
    cert_dir = HOST_CERT_DIR
    key_path = f"{cert_dir}/key.pem"
    cert_path = f"{cert_dir}/cert.pem"

    try:
        ipaddress.ip_address(host)
        host_entry = f"IP:{host}"
    except ValueError:
        host_entry = f"DNS:{host}"
    subject_alt_names = f"DNS:localhost,IP:127.0.0.1,{host_entry}"

    openssl_cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        "3650",
        "-nodes",
        "-keyout",
        key_path,
        "-out",
        cert_path,
        "-subj",
        f"/CN={host}",
        "-addext",
        f"subjectAltName={subject_alt_names}",
    ]

    with allure.step("Generate a self-signed server certificate on the Docker host"):
        docker_manager.executor.ensure_dir(cert_dir, mode="700")
        result = docker_manager.executor.run(openssl_cmd, check=False)
        assert result.returncode == 0, (
            f"openssl certificate generation failed on the Docker host:\n"
            f"{result.stderr}"
        )
        fingerprint = docker_manager.executor.run(
            [
                "openssl",
                "x509",
                "-in",
                cert_path,
                "-noout",
                "-fingerprint",
                "-sha256",
                "-subject",
            ],
            check=False,
        )
        digest = _fingerprint_digest(fingerprint.stdout)
        assert digest, (
            f"Failed to read the generated certificate fingerprint:\n"
            f"{fingerprint.stdout}{fingerprint.stderr}"
        )
        allure.attach(
            json.dumps(
                {
                    "host": host,
                    "key_path": key_path,
                    "cert_path": cert_path,
                    "subject_alt_names": subject_alt_names,
                    "sha256_fingerprint": digest,
                },
                indent=2,
            ),
            name="generated certificate",
            attachment_type=allure.attachment_type.JSON,
        )

    return {
        "host": host,
        "https_url": f"https://{host}",
        "cert_dir": cert_dir,
        "key_path": key_path,
        "cert_path": cert_path,
        "fingerprint": digest,
    }


def _server_tls_extra_args(certs: dict) -> list:
    """GPUStack server arguments enabling the TLS endpoint."""
    return [
        "--ssl-keyfile",
        f"{CONTAINER_CERT_DIR}/key.pem",
        "--ssl-certfile",
        f"{CONTAINER_CERT_DIR}/cert.pem",
        # Keep the worker-facing server URL aligned with the URL the tests
        # and worker actually use, so the registration command includes the
        # CA checksum and TLS verification succeeds against the SAN.
        "--server-external-url",
        certs["https_url"],
    ]


def _verify_tls_endpoint(docker_manager: DockerManager, certs: dict) -> None:
    """Verify the gateway serves TLS with the generated certificate.

    The handshake reveals the served certificate, so comparing its
    fingerprint with the generated one proves the TLS endpoint is wired to
    the --ssl-certfile we passed, not to some other listener on port 443.
    """
    with allure.step("Verify the gateway serves the generated certificate"):
        served = docker_manager.executor.run(
            [
                "bash",
                "-c",
                f"echo | openssl s_client -connect {certs['host']}:443 "
                "2>/dev/null | openssl x509 -noout -fingerprint -sha256",
            ],
            check=False,
        )
        allure.attach(
            served.stdout + served.stderr,
            name="served certificate fingerprint",
            attachment_type=allure.attachment_type.TEXT,
        )
        served_digest = _fingerprint_digest(served.stdout)
        assert served_digest, (
            f"No TLS handshake against {certs['host']}:443:\n"
            f"{served.stdout}{served.stderr}"
        )
        assert served_digest == certs["fingerprint"], (
            f"Certificate served on {certs['host']}:443 does not match the "
            f"generated one: served={served_digest}, "
            f"generated={certs['fingerprint']}"
        )


def _verify_gateway_tls_log(docker_manager: DockerManager, container_name: str) -> None:
    """Verify the server logged that the gateway is serving TLS."""
    with allure.step("Verify the server log reports TLS serving"):
        logs = docker_manager.get_container_logs(container_name, tail=400)
        matched = [
            line.strip() for line in logs.splitlines() if TLS_SERVE_LOG_PATTERN in line
        ]
        allure.attach(
            "\n".join(matched) or logs,
            name=f"TLS log lines: {container_name}",
            attachment_type=allure.attachment_type.TEXT,
        )
        assert matched, (
            f"No '{TLS_SERVE_LOG_PATTERN}' line in server logs; the gateway "
            "did not pick up the TLS certificate"
        )


def _tls_client(certs: dict, password: str) -> GPUStackClient:
    """Client that trusts only the CA generated for this test."""
    return GPUStackClient(
        base_url=certs["https_url"],
        admin_password=password,
        verify_ssl=certs["local_ca_path"],
    )


def _tls_server_env(
    request: pytest.FixtureRequest,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    mode: str,
    certs: dict,
) -> Generator[dict, None, None]:
    """Deploy a TLS-serving GPUStack server container for the test.

    Leftover containers are removed first. Failures keep containers with
    their logs attached; successful runs clean up unless cleanup is disabled.
    """
    password = e2e_config.docker.bootstrap_password
    container_name = docker_manager._get_container_name(mode)
    extra_args = _server_tls_extra_args(certs)
    volumes = [f"{certs['cert_dir']}:{CONTAINER_CERT_DIR}:ro"]

    with allure.step(f"Deploy GPUStack in {mode} mode with TLS enabled"):
        docker_manager.cleanup_all(include_shared=True)
        allure.attach(
            json.dumps(
                {
                    "mode": mode,
                    "image": docker_manager.image,
                    "container_name": container_name,
                    "https_url": certs["https_url"],
                    "extra_args": extra_args,
                    "volumes": volumes,
                },
                indent=2,
            ),
            name="deployment parameters",
            attachment_type=allure.attachment_type.JSON,
        )
        try:
            if mode == "allinone":
                docker_manager.run_allinone(
                    bootstrap_password=password,
                    debug=True,
                    disable_update_check=True,
                    extra_args=extra_args,
                    extra_volumes=volumes,
                )
            else:
                docker_manager.run_server_only(
                    bootstrap_password=password,
                    debug=True,
                    disable_update_check=True,
                    extra_args=extra_args,
                    extra_volumes=volumes,
                    use_host_network=False,
                    port_mappings=["443:443"],
                )
        except Exception:
            _dump_container_logs(docker_manager, container_name)
            raise
        time.sleep(e2e_config.docker.startup_wait)

    with allure.step("Activate enterprise license if required"):
        # Enterprise servers at 2.3.1 or later restrict most API operations
        # until a license is imported.
        client = _tls_client(certs, password)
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
        "https_url": certs["https_url"],
        "certs": certs,
    }

    with allure.step(f"Tear down {mode} deployment"):
        rep = getattr(request.node, "rep_call", None)
        if rep is None or rep.failed:
            _dump_container_logs(docker_manager, container_name)
        elif e2e_config.test.cleanup:
            docker_manager.cleanup_all()
        else:
            logger.info("Skipping deployment cleanup for %s", container_name)


def _verify_server_healthy_over_https(client: GPUStackClient) -> None:
    with allure.step("Verify server is healthy over HTTPS"):
        wait_for_server_healthy(client, timeout=120)
        version = client.get_version()
        allure.attach(
            str(version),
            name="server version",
            attachment_type=allure.attachment_type.TEXT,
        )
        assert "version" in version, f"No version in response: {version}"


def _verify_worker_ready_with_gpu(worker: dict) -> None:
    assert worker, "No worker registered"
    allure.attach(
        json.dumps(worker, indent=2, default=str),
        name="registered worker",
        attachment_type=allure.attachment_type.JSON,
    )
    gpu_devices = worker.get("status", {}).get("gpu_devices", [])
    assert gpu_devices, f"No GPU detected on worker {worker.get('name')}"
    assert (
        gpu_devices[0].get("vendor") == "nvidia"
    ), f"Expected nvidia GPU, got {gpu_devices[0].get('vendor')}"


def _deploy_and_verify_model(
    client: GPUStackClient,
    e2e_config: E2EConfig,
    model_name: str,
    cluster_id: Optional[int] = None,
) -> dict:
    """Deploy the catalog model and verify chat completion over HTTPS."""
    helper = ModelHelper(client)

    with allure.step(f"Deploy model {e2e_config.models.catalog_model} from catalog"):
        model = helper.deploy_model_from_catalog(
            catalog_name=e2e_config.models.catalog_model,
            name=model_name,
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
            cluster_id=cluster_id,
        )
        allure.attach(
            json.dumps(model, indent=2, default=str),
            name="model",
            attachment_type=allure.attachment_type.JSON,
        )
        assert model["ready_replicas"] >= 1, "Model not ready"

    with allure.step("Verify chat completion over HTTPS"):
        response = helper.verify_model_inference(
            model_name=model["name"],
            prompt="Hello",
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )
        allure.attach(
            json.dumps(response, indent=2, default=str),
            name="chat completion response",
            attachment_type=allure.attachment_type.JSON,
        )
        msg = response["choices"][0]["message"]
        content = msg.get("content") or msg.get("reasoning") or ""
        pytest.assume(content)

    return model


@allure.feature("Installation & Deployment")
@allure.story("TLS Deployment")
@pytest.mark.installation
@pytest.mark.tls
@pytest.mark.nvidia
class TestTLSInstallation:
    """TLS installation tests.

    Scenario 1 deploys all-in-one with --enable-worker over TLS; scenario 2
    splits server and worker so the worker registers over HTTPS through the
    CA bootstrap path. Both verify worker registration, catalog model
    deployment and inference over HTTPS.
    """

    @pytest.fixture
    def tls_certs(self, docker_manager: DockerManager, tmp_path: Path) -> dict:
        """Self-signed certificate on the Docker host and its local CA copy."""
        certs = _generate_server_certificate(docker_manager)
        with allure.step("Copy the public CA certificate for local HTTPS clients"):
            result = docker_manager.executor.run(
                ["openssl", "x509", "-in", certs["cert_path"]]
            )
            local_ca_path = tmp_path / "gpustack-server-ca.pem"
            local_ca_path.write_text(result.stdout, encoding="utf-8")
        certs["local_ca_path"] = str(local_ca_path)
        return certs

    @pytest.fixture
    def deploy_env_allinone(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        tls_certs: dict,
    ):
        """All-in-one TLS container for the test, retained when cleanup is disabled."""
        yield from _tls_server_env(
            request, docker_manager, e2e_config, "allinone", tls_certs
        )

    @allure.title("TLS: all-in-one with worker enabled, inference over HTTPS")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_allinone_tls_deployment(
        self,
        deploy_env_allinone: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        certs = deploy_env_allinone["certs"]
        password = deploy_env_allinone["password"]

        _verify_tls_endpoint(docker_manager, certs)
        _verify_gateway_tls_log(docker_manager, deploy_env_allinone["container_name"])

        client = _tls_client(certs, password)
        with client:
            _verify_server_healthy_over_https(client)

            with allure.step("Verify embedded worker auto-registers"):
                worker = wait_for_any_worker_ready(client, timeout=120)
                _verify_worker_ready_with_gpu(worker)

            model = _deploy_and_verify_model(client, e2e_config, "e2e-tls-model")

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])

    @pytest.fixture
    def deploy_env_split(
        self,
        request: pytest.FixtureRequest,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        tls_certs: dict,
    ):
        """Server-only TLS container for the test, retained when cleanup is disabled.

        On failure the worker container logs are attached as well — it is
        where a TLS bootstrap failure surfaces.
        """
        worker_container = docker_manager._get_container_name("worker-tls")
        yield from _tls_server_env(
            request, docker_manager, e2e_config, "server", tls_certs
        )
        rep = getattr(request.node, "rep_call", None)
        if rep is not None and rep.failed:
            _dump_container_logs(docker_manager, worker_container)

    @allure.title(
        "TLS: split server/worker, worker registers via CA bootstrap over HTTPS"
    )
    @allure.severity(allure.severity_level.BLOCKER)
    def test_server_worker_tls_deployment(
        self,
        deploy_env_split: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        certs = deploy_env_split["certs"]
        password = deploy_env_split["password"]

        _verify_tls_endpoint(docker_manager, certs)
        _verify_gateway_tls_log(docker_manager, deploy_env_split["container_name"])

        client = _tls_client(certs, password)
        with client:
            _verify_server_healthy_over_https(client)

            with allure.step("Verify no worker is registered yet"):
                # The worker only registers later in this test; any ready
                # worker now would mean a stale one survived cleanup.
                time.sleep(10)
                workers = client.list_workers().get("items", [])
                assert not [
                    w for w in workers if w.get("state") == "ready"
                ], f"Unexpected ready workers before the worker deploy: {workers}"

            with allure.step("Create a Docker cluster for the TLS worker"):
                cluster = client.create_cluster(
                    name="e2e-tls-split-cluster",
                    provider="Docker",
                )
                assert cluster["provider"] == "Docker"

            with allure.step("Fetch the worker registration command from the API"):
                registration = client.get_registration_token(cluster["id"])
                allure.attach(
                    json.dumps(
                        {
                            "server_url": registration.get("server_url"),
                            "token": "***",
                            "env": _redact_secrets(registration.get("env")),
                        },
                        indent=2,
                    ),
                    name="registration command",
                    attachment_type=allure.attachment_type.JSON,
                )
                assert registration.get("token"), "Registration command has no token"
                assert registration.get("server_url") == certs["https_url"], (
                    f"Registration server URL {registration.get('server_url')} "
                    f"does not match {certs['https_url']}"
                )
                checksum = registration.get("env", {}).get(
                    "GPUSTACK_SERVER_CA_CERT_SHA256"
                )
                assert checksum, (
                    "Registration command is missing "
                    "GPUSTACK_SERVER_CA_CERT_SHA256; the server did not "
                    "expose its CA for worker TLS bootstrap"
                )
                assert len(checksum) == 64, f"Invalid CA checksum: {checksum}"

            with allure.step("Deploy a worker container against the HTTPS server"):
                # The registration env (token + CA checksum) is passed the
                # same way the UI registration command does it; no CA is
                # mounted, so the worker must bootstrap trust from
                # /v2/cacerts on its own.
                docker_manager.run_worker(
                    server_url=certs["https_url"],
                    token=registration["token"],
                    worker_name="tls",
                    env=registration["env"],
                )

            with allure.step("Verify the worker registers over TLS"):
                worker_container = docker_manager._get_container_name("worker-tls")
                try:
                    worker = wait_for_any_worker_ready(client, timeout=180)
                except Exception:
                    _dump_container_logs(docker_manager, worker_container)
                    raise
                _verify_worker_ready_with_gpu(worker)

            model = _deploy_and_verify_model(
                client,
                e2e_config,
                "e2e-tls-split-model",
                cluster_id=cluster["id"],
            )

            if e2e_config.test.cleanup:
                with allure.step("Clean up the test model"):
                    client.delete_model(model["id"])

    @allure.title("TLS: benchmark runs and reads back over the HTTPS gateway")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_benchmark_over_tls(
        self,
        deploy_env_allinone: dict,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        """A benchmark measures a TLS-served model and its results read back.

        The whole flow — API, model inference the run drives, and the
        result readback — happens against the HTTPS endpoint of a
        self-signed stack, which is how a user operates a TLS deployment.
        """
        certs = deploy_env_allinone["certs"]
        password = deploy_env_allinone["password"]

        _verify_tls_endpoint(docker_manager, certs)
        client = _tls_client(certs, password)
        with client:
            _verify_server_healthy_over_https(client)

            with allure.step("Verify embedded worker auto-registers"):
                worker = wait_for_any_worker_ready(client, timeout=120)
                _verify_worker_ready_with_gpu(worker)

            model = _deploy_and_verify_model(
                client, e2e_config, "e2e-tls-benchmark-model"
            )

            benchmark = None
            try:
                with allure.step("Create a small benchmark over HTTPS"):
                    instances = client.list_model_instances(model_id=model["id"])
                    instance_name = instances["items"][0]["name"]
                    benchmark = client.create_benchmark(
                        name="e2e-tls-benchmark",
                        model_id=model["id"],
                        model_instance_name=instance_name,
                        dataset_name="Random",
                        dataset_input_tokens=128,
                        dataset_output_tokens=16,
                        stages=[{"rate": 1, "max_requests": 3}],
                    )

                with allure.step("The benchmark run completes over TLS"):
                    wait_for_condition(
                        lambda: client.get_benchmark(benchmark["id"]).get("state")
                        in ("completed", "stopped", "error"),
                        timeout=900,
                        interval=10,
                        description=f"benchmark {benchmark['id']} to reach a "
                        "terminal state",
                    )
                    result = client.get_benchmark(benchmark["id"])
                    assert result["state"] == "completed", (
                        f"Benchmark over TLS did not complete: "
                        f"state={result.get('state')} "
                        f"state_message={result.get('state_message')}"
                    )
                    for field in ("request_total", "request_successful"):
                        assert result.get(field), (
                            f"Completed TLS benchmark {benchmark['id']} has "
                            f"empty {field}"
                        )

                with allure.step("Result points are readable over HTTPS"):
                    points = client.get_benchmark_results(benchmark["id"])
                    points = points if isinstance(points, list) else points.get("items")
                    assert points, (
                        f"Completed TLS benchmark {benchmark['id']} returned "
                        "no result points"
                    )
                    allure.attach(
                        json.dumps(points, indent=2, default=str),
                        name="benchmark result points (TLS)",
                        attachment_type=allure.attachment_type.JSON,
                    )
            finally:
                if e2e_config.test.cleanup:
                    with allure.step("Clean up the benchmark and test model"):
                        if benchmark is not None:
                            client.delete_benchmark(benchmark["id"])
                        client.delete_model(model["id"])
