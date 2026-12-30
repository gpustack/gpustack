"""Route context length derives from the deployment target (ref #7213).

A model's --max-model-len flows into its route's meta.max_model_len, and
editing the parameter refreshes the derived value within the route
resync window (1afada4f, backport of #7217) — so a client reading the
route always sees the context length the backing deployment actually
enforces. The derivation only exists on v2.3-dev/v2.3.2+ servers, which
is a registered version gate tied to that commit, recorded in plan
table D row D11.
"""

import logging

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_condition, wait_for_model_ready

from .helpers import (
    LOW_GPU_UTILIZATION,
    delete_route_if_exists,
    free_gpu_for,
    get_or_create_route,
)

logger = logging.getLogger(__name__)

INITIAL_MAX_MODEL_LEN = 8192
UPDATED_MAX_MODEL_LEN = 4096
# The route meta refresh rides the destination resync (default 300s)
# plus the margin for the model restart the edit triggers.
ROUTE_META_REFRESH_TIMEOUT = 420


def _route_meta(gpustack_client: GPUStackClient, route_id: int) -> dict:
    return gpustack_client.get_model_route(route_id).get("meta") or {}


@pytest.mark.route
@pytest.mark.nvidia
@pytest.mark.slow
@allure.feature("Route")
@allure.story("Derived metadata")
class TestRouteContextLength:
    """meta.max_model_len tracks the target deployment's context length."""

    ROUTE = "e2e-route-ctx-length"

    @allure.title("Route meta.max_model_len follows --max-model-len edits")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_route_meta_tracks_model_context_length(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        version = gpustack_client.get_version().get("version", "")
        if "-dev" not in version and "2.3.2" not in version:
            pytest.skip(
                f"Route context-length derivation (1afada4f) is not in "
                f"server version {version}"
            )

        name = model_name(e2e_config, "e2e-route-ctx")
        free_gpu_for(gpustack_client, model_helper, [name])

        def _backend_parameters(context_length: int) -> list:
            return [
                "--gpu-memory-utilization",
                LOW_GPU_UTILIZATION,
                "--max-model-len",
                str(context_length),
            ]

        with allure.step(f"Deploy model with max-model-len={INITIAL_MAX_MODEL_LEN}"):
            model = model_helper.deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="vLLM",
                backend_version=resolve_backend_version(e2e_config, "vLLM"),
                backend_parameters=_backend_parameters(INITIAL_MAX_MODEL_LEN),
                replicas=1,
                wait=True,
            )
            cleanup_models.append(model["id"])

        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE,
            categories=["llm"],
            targets=[{"model_id": model["id"]}],
        )
        assert route, "Failed to create the context-length route"

        try:
            with allure.step("Route meta carries the deployed context length"):
                wait_for_condition(
                    lambda: _route_meta(gpustack_client, route["id"]).get(
                        "max_model_len"
                    )
                    == INITIAL_MAX_MODEL_LEN,
                    timeout=120,
                    interval=10,
                    description="route meta to derive the initial context length",
                )

            with allure.step(
                f"Edit the model to max-model-len={UPDATED_MAX_MODEL_LEN}"
            ):
                # PUT must carry name+source and the source field
                # (create/update field asymmetry), or the update is rejected.
                gpustack_client.update_model(
                    model["id"],
                    name=model["name"],
                    source=e2e_config.models.source,
                    huggingface_repo_id=e2e_config.models.default_model,
                    backend_parameters=_backend_parameters(UPDATED_MAX_MODEL_LEN),
                )
                wait_for_model_ready(
                    gpustack_client,
                    model["id"],
                    timeout=e2e_config.models.deploy_timeout,
                )

            with allure.step("Route meta refreshes to the new context length"):
                wait_for_condition(
                    lambda: _route_meta(gpustack_client, route["id"]).get(
                        "max_model_len"
                    )
                    == UPDATED_MAX_MODEL_LEN,
                    timeout=ROUTE_META_REFRESH_TIMEOUT,
                    interval=15,
                    description="route meta to refresh after the edit",
                )
        finally:
            if e2e_config.test.cleanup:
                delete_route_if_exists(gpustack_client, self.ROUTE)
