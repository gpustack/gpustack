"""GPU Service instance lifecycle tests (P0: G-E1 and G-E2).

G-E1 walks an instance from creation to Ready on a CPU-only or mock GPU
instance type, verifies the externally visible readiness fields and the
access address, then deletes it and waits for the row to converge. G-E2
exercises the stop/start cycle, the phase gates around it, and the
edit-while-stopped-takes-effect-on-start contract.

Environment (gpu_service config section):
- provision "helm": install the full chart stack on the Helm suite's k3s
  cluster, then register that same cluster for GPU Service through the
  product's registration flow (cluster API + bootstrap manifests).
- provision "existing": attach to the configured server, whose
  GPU-Service cluster is already registered.

Run with: uv run pytest -c e2e/pytest.ini e2e/tests/gpu_service/test_lifecycle.py -m gpu_service
"""

import logging
from typing import Generator, Optional

import allure
import httpx
import pytest

from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.helm import BOOTSTRAP_RELEASE, HelmCluster
from e2e.utils.wait import (
    wait_for_condition,
    wait_for_gpu_instance_deleted,
    wait_for_gpu_instance_phase,
    wait_for_server_healthy,
)
from e2e.tests.helm_stack import attach_failure_evidence, install_chart_release

logger = logging.getLogger(__name__)

GPU_SERVICE_CLUSTER_NAME = "e2e-gpu-service"


def _register_gpu_service_cluster(
    helm_cluster: HelmCluster, client: GPUStackClient
) -> dict:
    """Register the k3s cluster for GPU Service through the product flow.

    Creates the cluster row with gpu_instance_options (the purpose
    switch), applies the server-rendered bootstrap manifests and waits
    until the cluster's worker is ready and instance types are projected.
    """
    with allure.step("Create the GPU-Service cluster"):
        cluster = client.create_cluster(
            name=GPU_SERVICE_CLUSTER_NAME,
            provider="Kubernetes",
            k8s_options={
                "gpuInstanceOptions": {},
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
                ],
            },
        )

    try:
        with allure.step("Apply the server-rendered bootstrap manifests"):
            # The runtime list decides which worker DaemonSets the manifest
            # renders; without the host's GPU vendor only the CPU worker
            # renders, which schedules nothing on an acceleratable node
            vendors = [
                vendor.strip()
                for vendor in helm_cluster.config.gpu_vendors.split(",")
                if vendor.strip()
            ]
            manifests = client.get_k8s_manifests(cluster["id"], runtime=vendors)
            helm_cluster.kubectl(["apply", "-f", "-"], input=manifests, timeout=300)

        with allure.step("Wait for the GPU-Service cluster worker to register"):
            wait_for_condition(
                lambda: any(
                    worker.get("cluster_id") == cluster["id"]
                    and worker.get("state") == "ready"
                    for worker in client.list_workers().get("items", [])
                ),
                timeout=900,
                interval=15,
                description=f"worker of cluster {cluster['id']} ready",
            )

        with allure.step("Wait for instance types to be projected"):
            wait_for_condition(
                lambda: bool(
                    client.list_gpu_instance_types(
                        cluster_id=cluster["id"], purpose="gpu_service"
                    ).get("items")
                ),
                timeout=900,
                interval=15,
                description=f"instance types of cluster {cluster['id']}",
            )
    except Exception:
        attach_failure_evidence(helm_cluster)
        raise
    return cluster


def _deregister_gpu_service_cluster(
    helm_cluster: HelmCluster,
    e2e_config: E2EConfig,
    client: GPUStackClient,
    cluster_id: int,
) -> None:
    """Best-effort removal of the registration and its bootstrap release."""
    try:
        client.delete_cluster(cluster_id)
    except Exception as e:  # noqa: BLE001 - teardown must not mask results
        logger.warning(f"Failed to delete the GPU-Service cluster row: {e}")
    try:
        helm_cluster.helm(
            ["uninstall", BOOTSTRAP_RELEASE, "-n", e2e_config.helm.namespace],
            timeout=300,
            check=False,
        )
    except Exception as e:  # noqa: BLE001 - teardown must not mask results
        logger.warning(f"Failed to uninstall the bootstrap release: {e}")


def _pick_instance_type(client: GPUStackClient, cluster_id: int, wanted: str) -> dict:
    """Select the instance type to run the lifecycle on.

    An explicit gpu_service.instance_type wins; otherwise a CPU-only type
    is preferred (the P0 baseline deliberately avoids consuming a real
    GPU), falling back to the first type the cluster offers.
    """
    types = client.list_gpu_instance_types(
        cluster_id=cluster_id, purpose="gpu_service"
    ).get("items", [])
    assert types, f"No GPU instance types available on cluster {cluster_id}"

    if wanted:
        for item in types:
            if item.get("name") == wanted:
                return item
        raise AssertionError(f"Instance type {wanted!r} not found on cluster")

    for item in types:
        if not (item.get("spec") or {}).get("acceleratable", False):
            logger.info(f"Using CPU-only instance type {item['name']}")
            return item
    logger.info(
        f"No CPU-only instance type; using {types[0]['name']} "
        "(a real accelerator will be allocated)"
    )
    return types[0]


def _instance_payload(
    cluster_id: int, instance_type: str, image: str, marker: str
) -> dict:
    """Create payload for a web-serving instance with a marker env var."""
    return {
        "name": f"e2e-gs-{marker}",
        "cluster_id": cluster_id,
        "spec": {
            "type": instance_type,
            "image": image,
            "imagePullPolicy": "IfNotPresent",
            "ports": [{"name": "http", "port": 80, "protocol": "TCP"}],
            "env": [{"name": "E2E_MARKER", "value": marker}],
            "volume": {"ephemeral": {"capacity": "1Gi"}},
        },
    }


def _create_ready_instance(env: dict, marker: str) -> dict:
    """Create an instance and wait for it to reach Ready."""
    client: GPUStackClient = env["client"]
    payload = _instance_payload(
        env["cluster_id"], env["instance_type"], env["image"], marker
    )
    with allure.step(f"Create instance {payload['name']}"):
        instance = client.create_gpu_instance(payload)
        # Creation returns immediately; phase is empty until the
        # controller starts provisioning
        assert not (instance.get("status") or {}).get("phase"), (
            f"Freshly created instance already has phase "
            f"{(instance.get('status') or {}).get('phase')!r}"
        )

    with allure.step("Wait for the instance to become Ready"):
        return wait_for_gpu_instance_phase(
            client, instance["id"], ("Ready",), timeout=env["create_timeout"]
        )


def _delete_instance_quietly(env: dict, instance_id: int) -> None:
    """Delete an instance and wait for the row to converge, best-effort."""
    try:
        env["client"].delete_gpu_instance(instance_id)
        wait_for_gpu_instance_deleted(env["client"], instance_id, timeout=300)
    except Exception as e:  # noqa: BLE001 - teardown must not mask results
        logger.warning(f"Failed to delete gpu instance {instance_id}: {e}")


def _sweep_cluster_instances(env: dict) -> None:
    """Delete every instance the run left on the GPU-Service cluster."""
    try:
        items = (
            env["client"]
            .list_gpu_instances(cluster_id=env["cluster_id"])
            .get("items", [])
        )
    except Exception as e:  # noqa: BLE001 - teardown must not mask results
        logger.warning(f"Failed to list gpu instances for the sweep: {e}")
        return
    for item in items:
        if item.get("status", {}).get("phase") != "Deleting":
            _delete_instance_quietly(env, item["id"])


@pytest.fixture(scope="module")
def gpu_service_env(
    request: pytest.FixtureRequest, e2e_config: E2EConfig
) -> Generator[dict, None, None]:
    """Server client plus a GPU-Service cluster to run instances on.

    Helm provisioning installs the full chart stack, registers the cluster
    through the product flow and tears both down afterwards; existing mode
    only attaches (the cluster and server are then not this suite's to
    remove).
    """
    cfg = e2e_config.gpu_service
    if not cfg.enabled:
        pytest.skip(
            "gpu_service suite not enabled (set gpu_service.enabled in the e2e config)"
        )

    if cfg.provision == "helm":
        helm_cluster: HelmCluster = request.getfixturevalue("helm_cluster")
        cluster_id = None
        client = None
        try:
            # Server-only stack: the registration flow's bootstrap release
            # provides the worker. Installing workers here as well would put
            # two releases in one namespace both owning the fixed-name worker
            # objects (worker Service, registration-token), and the bootstrap
            # install would collide and never register.
            install_chart_release(helm_cluster, e2e_config, enable_worker=False)
            password = helm_cluster.initial_admin_password()
            server_url = helm_cluster.server_url()
            # Stays open for the whole module: the tests and the teardown
            # below reuse it, so it must not be closed after setup
            client = GPUStackClient(base_url=server_url, admin_password=password)
            wait_for_server_healthy(client, timeout=600)
            cluster = _register_gpu_service_cluster(helm_cluster, client)
            cluster_id = cluster["id"]
            env = {
                "client": client,
                "server_url": server_url,
                "password": password,
                "cluster_id": cluster_id,
                "helm_cluster": helm_cluster,
            }
            _finalize_env(e2e_config, env)
            yield env
        finally:
            if cluster_id is not None:
                sweep_env = {"client": client, "cluster_id": cluster_id}
                _sweep_cluster_instances(sweep_env)
                _deregister_gpu_service_cluster(
                    helm_cluster, e2e_config, client, cluster_id
                )
            if client is not None:
                client.close()
            # Runs after setup failures too: leftover releases from a failed
            # setup poison the next suite's install with ownership conflicts
            if e2e_config.test.cleanup:
                helm_cluster.cleanup_release()
        return

    server_url = cfg.server_url or e2e_config.server.url
    client = GPUStackClient(
        base_url=server_url, admin_password=e2e_config.server.admin_password
    )
    try:
        cluster = _discover_gpu_service_cluster(client, cfg.cluster_id)
        env = {
            "client": client,
            "server_url": server_url,
            "password": e2e_config.server.admin_password,
            "cluster_id": cluster["id"],
            "helm_cluster": None,
        }
        _finalize_env(e2e_config, env)
        yield env
    finally:
        client.close()


def _finalize_env(e2e_config: E2EConfig, env: dict) -> None:
    """Resolve the instance type and timeouts onto the environment."""
    cfg = e2e_config.gpu_service
    instance_type = _pick_instance_type(
        env["client"], env["cluster_id"], cfg.instance_type
    )
    env["instance_type"] = instance_type["name"]
    env["acceleratable"] = bool(
        (instance_type.get("spec") or {}).get("acceleratable", False)
    )
    env["image"] = cfg.instance_image
    env["create_timeout"] = cfg.create_timeout
    env["transition_timeout"] = cfg.transition_timeout


def _discover_gpu_service_cluster(
    client: GPUStackClient, cluster_id: int
) -> Optional[dict]:
    """Find the GPU-Service cluster: the configured id, or the first one."""
    if cluster_id:
        cluster = client.get_cluster(cluster_id)
        assert (cluster.get("k8s_options") or {}).get(
            "gpuInstanceOptions"
        ) is not None, f"Cluster {cluster_id} is not registered for GPU Service"
        return cluster
    for cluster in client.list_clusters().get("items", []):
        options = cluster.get("k8s_options") or {}
        if options.get("gpuInstanceOptions") is not None:
            return cluster
    pytest.skip(
        "No GPU-Service cluster found on the server; register one or set "
        "gpu_service.cluster_id"
    )


@pytest.mark.gpu_service
@pytest.mark.slow
class TestGPUInstanceLifecycle:
    """G-E1: creation to Ready, access and deletion convergence."""

    @allure.feature("GPU Service")
    @allure.story("Instance Lifecycle")
    @allure.title("GPU instance: create to Ready, access address, delete converges")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_create_ready_access_delete(self, gpu_service_env: dict):
        env = gpu_service_env
        instance = _create_ready_instance(env, "lifecycle")
        instance_id = instance["id"]

        try:
            with allure.step("Verify the readiness fields are populated"):
                status = instance.get("status") or {}
                allure.attach(
                    str(status),
                    name="instance status at Ready",
                    attachment_type=allure.attachment_type.TEXT,
                )
                addresses = status.get("accessAddresses") or []
                assert addresses, "Ready instance has no accessAddresses"
                assert status.get("nodeName"), "Ready instance has no nodeName"
                ports = status.get("ports") or []
                node_ports = [port.get("nodePort") for port in ports]
                assert node_ports and all(
                    node_port and 30000 <= node_port <= 32767
                    for node_port in node_ports
                ), f"Unexpected nodePorts: {node_ports}"
                # allocations carry the per-device allocation ledger; a
                # CPU-only type has no device group to report
                acceleratable = env["acceleratable"]
                if acceleratable:
                    assert status.get(
                        "allocations"
                    ), "Ready accelerator instance has no allocations"

            with allure.step("Reach the instance through its access address"):
                # accessAddresses carry the node address only; the exposed
                # port is the spec port's nodePort from the status
                address = addresses[0]
                node_port = node_ports[0]
                url = f"http://{address}:{node_port}"
                response = httpx.get(url, timeout=30)
                assert (
                    response.status_code == 200
                ), f"Access address {url} returned {response.status_code}"
                assert (
                    "nginx" in response.text.lower()
                ), f"Access address {url} did not serve the expected workload"
        finally:
            with allure.step("Delete the instance and wait for convergence"):
                _delete_instance_quietly(env, instance_id)


@pytest.mark.gpu_service
@pytest.mark.slow
class TestGPUInstanceStopStart:
    """G-E2: stop/start cycle, phase gates, edit-while-stopped."""

    @allure.feature("GPU Service")
    @allure.story("Instance Lifecycle")
    @allure.title("GPU instance: stop/start cycle with phase gates and edits")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_stop_start_cycle(self, gpu_service_env: dict):
        env = gpu_service_env
        client: GPUStackClient = env["client"]
        instance = _create_ready_instance(env, "stopstart")
        instance_id = instance["id"]

        try:
            with allure.step("Phase gates reject edits and start while Ready"):
                spec = instance["spec"]
                with pytest.raises(GPUStackClientError) as excinfo:
                    client.update_gpu_instance(
                        instance_id, spec={**spec, "image": "nginx:1.27"}
                    )
                assert 400 <= excinfo.value.status_code < 500
                assert "sshPublicKeys" in str(excinfo.value)
                with pytest.raises(GPUStackClientError) as excinfo:
                    client.start_gpu_instance(instance_id)
                assert 400 <= excinfo.value.status_code < 500

            with allure.step("Stop the instance and wait for Stopped"):
                stopped = client.stop_gpu_instance(instance_id)
                assert (stopped.get("status") or {}).get("phase") == "Stopping"
                wait_for_gpu_instance_phase(
                    client,
                    instance_id,
                    ("Stopped",),
                    timeout=env["transition_timeout"],
                )

            with allure.step("Phase gates reject a second stop while Stopped"):
                with pytest.raises(GPUStackClientError) as excinfo:
                    client.stop_gpu_instance(instance_id)
                assert 400 <= excinfo.value.status_code < 500

            with allure.step("Edit the spec while Stopped"):
                spec = client.get_gpu_instance(instance_id)["spec"]
                envs = [
                    entry
                    for entry in spec.get("env", [])
                    if entry.get("name") != "E2E_MARKER"
                ]
                envs.append({"name": "E2E_MARKER", "value": "stopped-edit"})
                updated = client.update_gpu_instance(
                    instance_id, spec={**spec, "env": envs}
                )
                assert updated["id"] == instance_id

            with allure.step("Start the instance and wait for Ready"):
                started = client.start_gpu_instance(instance_id)
                assert (started.get("status") or {}).get("phase") == "Starting"
                ready = wait_for_gpu_instance_phase(
                    client,
                    instance_id,
                    ("Ready",),
                    timeout=env["create_timeout"],
                )

            with allure.step("Verify the stopped edit took effect on start"):
                markers = {
                    entry.get("name"): entry.get("value")
                    for entry in (ready["spec"].get("env") or [])
                }
                assert (
                    markers.get("E2E_MARKER") == "stopped-edit"
                ), f"Edited env not persisted: {markers}"
                helm_cluster: Optional[HelmCluster] = env["helm_cluster"]
                if helm_cluster is not None:
                    # The worker CR carries the spec start re-applies, so
                    # the edit must also be visible cluster-side
                    namespace = (ready.get("status") or {}).get("namespace")
                    rendered = helm_cluster.get_instance_env(ready["name"], namespace)
                    assert (
                        "stopped-edit" in rendered
                    ), f"Edited env missing from the worker CR: {rendered}"
        finally:
            _delete_instance_quietly(env, instance_id)
