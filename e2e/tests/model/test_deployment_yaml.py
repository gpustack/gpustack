"""Deployment YAML export/import round-trip.

An exported deployment document must re-import into an equivalent,
deployable model: the export carries the configuration, the import plan
describes what it will do, and the written row actually comes back up.
"""

import logging

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_model_ready, wait_for_model_serving
from ..route.helpers import free_gpu_for

logger = logging.getLogger(__name__)


@allure.feature("Model")
@allure.story("Deployment YAML")
@pytest.mark.model
@pytest.mark.vllm
@pytest.mark.regression
@pytest.mark.slow
class TestDeploymentYamlRoundtrip:
    """Export → import restores a deleted deployment in working order."""

    @pytest.fixture(scope="class")
    def yaml_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ):
        """A dedicated model whose document travels through export/import."""
        name = model_name(e2e_config, "e2e-yaml-roundtrip")
        free_gpu_for(gpustack_client, model_helper, [name])
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=name,
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )
        assert not created or model["id"] > 0

        yield model

        if e2e_config.test.cleanup:
            # The import test recreates the row under the same name; stop
            # and delete whatever row currently carries it.
            current = gpustack_client.get_model_by_name(name)
            if current:
                model_helper.stop_model(current["id"], wait=True)
                model_helper.delete_model_and_wait(current["id"])

    @allure.title("Exported deployment re-imports after deletion and serves")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_export_import_roundtrip(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        yaml_model: dict,
    ):
        name = yaml_model["name"]

        with allure.step("Export the deployment document"):
            response = gpustack_client._request(
                "POST", "/v2/models/export", json={"ids": [yaml_model["id"]]}
            )
            assert response.status_code == 200
            document = response.text
            assert name in document, "Export does not mention the model"
            allure.attach(
                document,
                name="deployment.yaml",
                attachment_type=allure.attachment_type.TEXT,
            )

        with allure.step("Delete the deployment"):
            model_helper.stop_model(yaml_model["id"], wait=True)
            model_helper.delete_model_and_wait(yaml_model["id"])
            assert gpustack_client.get_model_by_name(name) is None

        with allure.step("Dry-run import plans the recreation only"):
            plan = gpustack_client._post(
                "/v2/models/import", json={"content": document, "dry_run": True}
            )
            assert plan.get("valid") is True, f"Import plan invalid: {plan}"
            assert not plan.get("items"), "Dry run must not write any rows"
            recreated = gpustack_client.get_model_by_name(name)
            assert recreated is None, "Dry-run import created the model"

        with allure.step("Import the document"):
            result = gpustack_client._post(
                "/v2/models/import", json={"content": document, "dry_run": False}
            )
            assert result.get("valid") is True, f"Import failed: {result}"
            assert result.get("items"), "Import wrote no rows"

        with allure.step("The re-imported deployment comes back up"):
            imported = gpustack_client.get_model_by_name(name)
            assert imported, "Imported model not found by name"
            assert imported.get("backend") == yaml_model.get("backend")
            wait_for_model_ready(gpustack_client, imported["id"], timeout=600)
            response = wait_for_model_serving(gpustack_client, name)
            assert response["choices"][0]["message"]["content"]
