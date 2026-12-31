"""Model evaluation (scheduler resource estimation) tests.

The /v2/model-evaluations endpoint is the pre-deploy estimate a user
reads in the UI: it must refuse what cannot fit and say by how much,
and it must recognize a supported engine version as deployable.
"""

import json
import logging
import re

import allure
import pytest

from e2e.utils.attach import attach_json
from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig

pytestmark = [
    pytest.mark.regression,
    pytest.mark.vllm,
]

logger = logging.getLogger(__name__)


def _default_model_spec(
    e2e_config: E2EConfig, repo_id: str = None, **overrides
) -> dict:
    source_key = (
        "huggingface_repo_id"
        if e2e_config.models.source == "huggingface"
        else "model_scope_model_id"
    )
    spec = {
        "name": "e2e-eval-model",
        "source": e2e_config.models.source,
        source_key: repo_id or e2e_config.models.default_model,
        "backend": "vLLM",
        "backend_version": resolve_backend_version(e2e_config, "vLLM"),
        "replicas": 1,
    }
    spec.update(overrides)
    return spec


@allure.feature("Model evaluation")
class TestModelEvaluation:
    @allure.title("A model that cannot fit is refused with the resource gap stated")
    def test_oversized_model_refusal_states_resource_gap(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        with allure.step("Evaluate a model far beyond cluster capacity"):
            cluster = gpustack_client.get_default_cluster()
            assert cluster, "No default cluster to evaluate against"
            # A 235B model needs an order of magnitude more VRAM than any
            # worker here can offer, so the refusal is deterministic.
            spec = _default_model_spec(e2e_config, repo_id="Qwen/Qwen3-235B-A22B")
            response = gpustack_client.create_model_evaluation(
                [spec], cluster_id=cluster["id"]
            )
            results = response.get("results", [])
            assert len(results) == 1
            result = results[0]
            attach_json(result, "Oversized model evaluation verdict")

        with allure.step("The verdict refuses and quantifies the gap"):
            assert result["compatible"] is False, (
                f"A 235B model evaluated as compatible on this cluster: "
                f"{json.dumps(result)[:500]}"
            )
            messages = (result.get("scheduling_messages") or []) + (
                result.get("compatibility_messages") or []
            )
            assert messages, (
                "The refusal carries no message at all — a user gets a "
                "bare 'no' with nothing to act on"
            )
            text = "\n".join(messages)
            attach_json({"messages": messages}, "Refusal messages")
            demand = re.search(r"requires approximately ([\d.]+)\s*(GiB|GB)", text)
            available = re.search(r"available[^\n]*?([\d.]+)\s*(GiB|GB)", text)
            assert demand, (
                f"The refusal does not state how much VRAM the model "
                f"requires: {text}"
            )
            assert available, (
                f"The refusal does not state how much VRAM is available: " f"{text}"
            )
            assert float(demand.group(1)) > float(available.group(1)), (
                f"The quantified refusal is inconsistent: demand "
                f"{demand.group(1)} GiB <= available {available.group(1)} GiB"
            )

    @allure.title("A supported engine version evaluates as deployable with a claim")
    def test_supported_engine_version_evaluates_deployable(
        self,
        gpustack_client: GPUStackClient,
        e2e_config: E2EConfig,
    ):
        with allure.step("Evaluate the default model on the engine under test"):
            cluster = gpustack_client.get_default_cluster()
            assert cluster, "No default cluster to evaluate against"
            spec = _default_model_spec(e2e_config)
            response = gpustack_client.create_model_evaluation(
                [spec], cluster_id=cluster["id"]
            )
            results = response.get("results", [])
            assert len(results) == 1
            result = results[0]
            attach_json(result, "Default model evaluation verdict")

        with allure.step("The verdict is deployable with a quantified claim"):
            assert result.get("error") in (
                None,
                False,
            ), f"Evaluation errored: {result.get('error_message')}"
            assert result["compatible"] is True, (
                f"The engine version under test "
                f"({spec['backend']} {spec['backend_version']}) was not "
                f"recognized as deployable: "
                f"{result.get('compatibility_messages')}"
            )
            claim = result.get("resource_claim") or {}
            by_cluster = result.get("resource_claim_by_cluster_id") or {}
            assert claim.get("vram", 0) > 0 or any(
                (cluster_claim or {}).get("vram", 0) > 0
                for cluster_claim in by_cluster.values()
            ), (
                f"A compatible verdict carries no vram estimate — the "
                f"resource estimation is not doing its job: {result}"
            )
