"""
Test Case 3: Add Worker via DigitalOcean, deploy/delete model
Test Case 4: Add Worker via K8s, deploy/delete model
"""

import time
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper
from e2e.utils.k8s import K8sManager


@pytest.mark.worker
@pytest.mark.do_worker
class TestDigitalOceanWorker:
    """DigitalOcean Worker tests"""

    @pytest.fixture
    def do_enabled(self, e2e_config: E2EConfig):
        """Check if DigitalOcean is enabled"""
        if not e2e_config.worker.digitalocean.enabled:
            pytest.skip("DigitalOcean worker not enabled in config")
        if not e2e_config.worker.digitalocean.api_token:
            pytest.skip("DigitalOcean API token not configured")

    def test_create_do_cluster(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        do_enabled,
    ):
        """Create a DigitalOcean Cluster"""
        # First create cloud credential
        credential = gpustack_client.create_cloud_credential(
            name="e2e-do-credential",
            provider="DigitalOcean",
            config={
                "api_token": e2e_config.worker.digitalocean.api_token,
            },
        )

        try:
            # Create Cluster
            cluster = gpustack_client.create_cluster(
                name="e2e-do-cluster",
                provider="DigitalOcean",
                credential_id=credential["id"],
                region=e2e_config.worker.digitalocean.region,
            )

            assert cluster["id"] > 0
            assert cluster["provider"] == "DigitalOcean"

        finally:
            # Cleanup
            if e2e_config.test.cleanup:
                try:
                    gpustack_client.delete_cluster(cluster["id"])
                except Exception:
                    pass
                gpustack_client.delete_cloud_credential(credential["id"])

    def test_add_do_worker_and_deploy_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        do_enabled,
        cleanup_models,
    ):
        """Add a DO Worker and deploy a model"""
        # This is a full integration test that requires a real DO environment
        pytest.skip("Full DO integration test - requires manual setup")

    def test_delete_do_worker(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
        do_enabled,
    ):
        """Delete a DO Worker"""
        pytest.skip("Full DO integration test - requires manual setup")


@pytest.mark.worker
@pytest.mark.k8s_worker
class TestKubernetesWorker:
    """Kubernetes Worker tests"""

    @pytest.fixture(scope="class")
    def k8s_enabled(self, e2e_config: E2EConfig):
        """Check if K8s is enabled"""
        if not e2e_config.worker.kubernetes.enabled:
            pytest.skip("Kubernetes worker not enabled in config")

    @pytest.fixture(scope="class")
    def k8s_worker(
        self,
        gpustack_client: GPUStackClient,
        k8s_manager: K8sManager,
        e2e_config: E2EConfig,
        k8s_enabled,
    ):
        """Deploy one Kubernetes worker shared by the whole class.

        A per-case deploy would tear the namespace down after its own
        case, leaving the model cases to skip for lack of a worker and
        the class silently reduced to a registration check. The
        class-scoped worker keeps every case on the same real
        environment and removes the dependency on case ordering.
        """
        default_cluster = gpustack_client.get_default_cluster()
        # Without the vendor list the manifest renders only the CPU worker
        # DaemonSet, which schedules nothing on a GPU-only node
        gpu_type = (e2e_config.gpu.type or "").strip().lower()
        render_options = {"runtime": [gpu_type]} if gpu_type else {}
        manifests = gpustack_client.get_k8s_manifests(
            default_cluster["id"], **render_options
        )

        k8s_manager.create_namespace()
        k8s_manager.apply_manifest(manifests)

        # Registration completes once the worker DaemonSet's pod is up and
        # heartbeating; poll the server rather than a workload name, which
        # is the chart's internal detail (a DaemonSet in the operator
        # namespace, not a Deployment in the test namespace). The first
        # pull of the worker image dominates this budget.
        deadline = time.time() + 900
        registered = []
        while time.time() < deadline:
            workers = gpustack_client.list_workers().get("items", [])
            registered = [w for w in workers if w.get("provider") == "Kubernetes"]
            if registered:
                break
            time.sleep(15)
        assert registered, "Kubernetes worker did not register after deploy"

        yield registered[0]

        if e2e_config.test.cleanup:
            k8s_manager.cleanup_all()

    def test_create_k8s_cluster(
        self,
        gpustack_client: GPUStackClient,
        k8s_enabled,
    ):
        """Create a Kubernetes Cluster"""
        # Get the default cluster
        default_cluster = gpustack_client.get_default_cluster()
        assert default_cluster is not None

        # Get registration token
        token_info = gpustack_client.get_registration_token(default_cluster["id"])
        assert "token" in token_info

        # Get K8s deployment manifests
        manifests = gpustack_client.get_k8s_manifests(default_cluster["id"])
        assert manifests, "Empty K8s manifests"
        assert "kind:" in manifests.lower(), "Invalid K8s manifest format"

    def test_deploy_k8s_worker(
        self,
        gpustack_client: GPUStackClient,
        k8s_worker,
    ):
        """The class-scoped K8s worker registered and is ready"""
        workers = gpustack_client.list_workers().get("items", [])
        k8s_workers = [w for w in workers if w.get("provider") == "Kubernetes"]
        assert k8s_workers, "No Kubernetes worker registered"

        not_ready = [w.get("state") for w in k8s_workers if w.get("state") != "ready"]
        assert not not_ready, f"Kubernetes workers not ready: {not_ready}"

    def test_k8s_worker_model_deploy(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        k8s_worker,
        cleanup_models,
    ):
        """Deploy a model on a K8s Worker"""
        # Ensure there is a K8s worker. Filtering on the provider is the
        # point: any-ready-worker would also pass in a mixed fleet where
        # the model silently landed on a Docker worker.
        result = gpustack_client.list_workers()
        workers = result.get("items", [])
        k8s_workers = [
            w
            for w in workers
            if w.get("provider") == "Kubernetes" and w.get("state") == "ready"
        ]

        if not k8s_workers:
            pytest.skip("No ready Kubernetes workers available")

        # Deploy model
        model = model_helper.deploy_huggingface_model(
            repo_id=e2e_config.models.default_model,
            name="e2e-test-k8s-model",
            backend="vLLM",
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )

        cleanup_models.append(model["id"])

        # Verify the model actually runs on a Kubernetes worker
        k8s_worker_ids = {w["id"] for w in k8s_workers}
        instances = gpustack_client.list_model_instances(model_id=model["id"])
        items = instances.get("items", [])
        assert items, "Model deployed without any instance"
        assert items[0]["worker_id"] in k8s_worker_ids, (
            f"Model '{model['name']}' landed on worker "
            f"{items[0]['worker_id']} which is not a Kubernetes worker"
        )

        # Verify model inference
        response = model_helper.verify_model_inference(model_name=model["name"])
        assert response["choices"][0]["message"]["content"]

    def test_k8s_worker_model_delete(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        k8s_worker,
    ):
        """Delete a model on a K8s Worker"""
        # Without a Kubernetes worker the case would exercise nothing
        # but a Docker-worker deployment and deletion.
        result = gpustack_client.list_workers()
        workers = result.get("items", [])
        k8s_workers = [
            w
            for w in workers
            if w.get("provider") == "Kubernetes" and w.get("state") == "ready"
        ]

        if not k8s_workers:
            pytest.skip("No ready Kubernetes workers available")

        # Deploy model
        model = model_helper.deploy_huggingface_model(
            repo_id=e2e_config.models.default_model,
            name="e2e-test-k8s-delete",
            backend="vLLM",
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )

        # Verify the deletion target really sits on a Kubernetes worker
        k8s_worker_ids = {w["id"] for w in k8s_workers}
        instances = gpustack_client.list_model_instances(model_id=model["id"])
        items = instances.get("items", [])
        assert items, "Model deployed without any instance"
        assert items[0]["worker_id"] in k8s_worker_ids, (
            f"Model '{model['name']}' landed on worker "
            f"{items[0]['worker_id']} which is not a Kubernetes worker"
        )

        # Delete model
        deleted = model_helper.delete_model_and_wait(model["id"])
        assert deleted, "Model deletion failed"

        # Verify model no longer exists
        try:
            gpustack_client.get_model(model["id"])
            pytest.fail("Model should not exist after deletion")
        except Exception as e:
            assert "404" in str(e) or "not found" in str(e).lower()


@pytest.mark.worker
class TestWorkerOperations:
    """General Worker operations tests"""

    def test_list_workers(self, gpustack_client: GPUStackClient):
        """List all Workers"""
        result = gpustack_client.list_workers()

        assert "items" in result
        assert "pagination" in result

    def test_worker_status(self, gpustack_client: GPUStackClient):
        """Verify Worker status information"""
        result = gpustack_client.list_workers()
        workers = result.get("items", [])

        if not workers:
            pytest.skip("No workers available")

        worker = workers[0]

        # Verify required fields
        assert "id" in worker
        assert "name" in worker
        assert "state" in worker
        assert "status" in worker

        # Verify status information
        status = worker["status"]
        if status:
            assert "cpu" in status or "memory" in status

    def test_worker_maintenance_mode(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        """Test Worker maintenance mode"""
        result = gpustack_client.list_workers()
        workers = result.get("items", [])

        if not workers:
            pytest.skip("No workers available")

        worker = workers[0]
        worker_id = worker["id"]

        try:
            # Enable maintenance mode
            updated = gpustack_client.set_worker_maintenance(
                worker_id,
                enabled=True,
                message="E2E test maintenance",
            )

            assert updated["maintenance"]["enabled"] is True

            # Disable maintenance mode
            updated = gpustack_client.set_worker_maintenance(
                worker_id,
                enabled=False,
            )

            assert updated["maintenance"]["enabled"] is False

        finally:
            # Ensure recovery
            gpustack_client.set_worker_maintenance(worker_id, enabled=False)
