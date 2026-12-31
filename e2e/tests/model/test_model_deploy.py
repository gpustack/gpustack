"""
Test Case 2: Deploy model (vLLM/SGLang/MindIE)
Test Case 15: Community inference backend deployment

Feature deployment tests, each covered for both the vLLM and the SGLang
backend inside TestVLLMDeploy / TestSGLangDeploy:

- Extended KV cache: deployment with the extended KV cache (local
  in-process cache)
- Speculative decoding: deployment with speculative decoding (ngram)
- Quantized model: quantized model deployment (Qwen3-8B-FP8)

The platform under test comes from gpu.type (--gpu-type / E2E_GPU_TYPE /
config.yaml), not from the test code: a backend the platform does not
support is skipped at collection time per
e2e.utils.backends.BACKEND_PLATFORMS, so the same classes run on CUDA,
ROCm and CANN environments unchanged. Release validation instead generates
supported execution targets from e2e/release_matrix.yaml and deselects
explicitly unsupported cases without recording ordinary skips.

The model source of a deployment comes from models.source
(--model-source / E2E_MODEL_SOURCE / config.yaml): the configured model
is pulled from HuggingFace or ModelScope, and a model left over from a
run against another source fails the reuse check instead of silently
passing.
"""

import json
import logging
import time
from typing import Dict, List, Optional

import allure
import pytest

from e2e.utils.backends import parse_gpu_types, resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.verify import (
    verify_model_embedding,
    verify_model_inference,
    verify_model_rerank,
    verify_model_streaming,
)
from e2e.utils.wait import wait_for_model_ready, wait_for_model_servable

logger = logging.getLogger(__name__)


def _deploy_shared_model(
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    name: str,
    backend: str,
) -> tuple[dict, bool]:
    """Deploy the default model with the given backend for a test class.

    A model left over from a previous run is reused instead of redeployed.
    Returns (model, created); callers should only delete models they created.
    """
    name = model_name(e2e_config, name)
    source = e2e_config.models.source
    with allure.step(
        f"Deploy model {e2e_config.models.default_model} with {backend} "
        f"from {source} on {e2e_config.gpu.type}"
    ):
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=source,
            name=name,
            backend=backend,
            backend_version=resolve_backend_version(e2e_config, backend),
            replicas=1,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )
        wait_for_model_servable(model_helper.client, model["name"])
        return model, created


def _deploy_catalog_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    catalog_name: str,
    name: str,
    cleanup_models,
    backend: str = "vLLM",
) -> dict:
    """Stop models holding the GPU, then deploy a catalog model.

    A model left over from a previous run is reused instead of recreated;
    only a model created here is registered for cleanup, so reused models
    survive the test teardown.

    Args:
        cleanup_models: List that receives the created model ID right
            after creation, so the model is cleaned up even when the
            readiness wait fails.

    Returns:
        Ready model info.
    """
    name = model_name(e2e_config, name)
    existing = gpustack_client.get_model_by_name(name)

    with allure.step("Stop other models to free GPU resources"):
        stopped = model_helper.stop_running_models(
            exclude_ids=[existing["id"]] if existing else None
        )
        allure.attach(
            "\n".join(stopped) if stopped else "no running models",
            name="Stopped models",
            attachment_type=allure.attachment_type.TEXT,
        )

    with allure.step(f"Deploy model {catalog_name} from catalog"):
        model, created = model_helper.get_or_deploy_catalog_model(
            catalog_name=catalog_name,
            name=name,
            backend_version=resolve_backend_version(e2e_config, backend),
            timeout=e2e_config.models.deploy_timeout,
        )
        if created:
            cleanup_models.append(model["id"])

    return model


def _cleanup_model(
    gpustack_client: GPUStackClient,
    e2e_config: E2EConfig,
    model: dict,
    created: bool,
):
    """Delete the shared model after the test class when cleanup is enabled."""
    if created and e2e_config.test.cleanup:
        try:
            gpustack_client.delete_model(model["id"])
        except Exception:
            pass


def _verify_model_ready(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    model: dict,
    timeout: int,
):
    if model.get("replicas", 0) == 0:
        with allure.step("Model is stopped, scale it back to 1 replica"):
            model = model_helper.scale_model(
                model["id"], replicas=1, wait=True, timeout=timeout
            )

    with allure.step("Verify the model is deployed and ready"):
        allure.attach(
            json.dumps(model, indent=2, default=str),
            name="Deployed model",
            attachment_type=allure.attachment_type.JSON,
        )
        assert model["ready_replicas"] >= 1, "Model not ready"

    with allure.step("Verify all model instances are running"):
        instances = gpustack_client.list_model_instances(model_id=model["id"]).get(
            "items", []
        )
        allure.attach(
            json.dumps(instances, indent=2, default=str),
            name="Model instances",
            attachment_type=allure.attachment_type.JSON,
        )
        assert instances, "No model instances found"
        not_running = [
            f"{instance['id']}({instance.get('state')})"
            for instance in instances
            if instance.get("state") != "running"
        ]
        assert not not_running, f"Model instances not running: {not_running}"


def _deploy_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    repo_id: str,
    name: str,
    backend: str,
    categories: Optional[List[str]] = None,
    source: Optional[str] = None,
    cleanup_models: Optional[List[int]] = None,
    model_kwargs: Optional[Dict] = None,
    expect_model_fields: Optional[Dict[str, Dict]] = None,
) -> dict:
    """Stop models holding the GPU, then deploy a model and wait for it.

    A model left over from a previous run is reused instead of recreated:
    when it is stopped (replicas == 0) it is scaled back to one replica
    first. Only a model created here is registered for cleanup, so reused
    models survive the test teardown.

    The model source comes from models.source (--model-source /
    E2E_MODEL_SOURCE / config.yaml) and defaults to HuggingFace; the
    backend version is taken from the models.backend_versions section of
    the config ("<platform>_<backend>" keys), with a backend without an
    entry using the server default.

    Args:
        source: Model source override; defaults to the configured
            models.source.
        cleanup_models: Optional list that receives the created model ID
            right after creation, so the model is cleaned up even when the
            readiness wait fails.
        model_kwargs: Extra create_model fields (e.g. extended_kv_cache,
            speculative_config) merged into the creation payload.
        expect_model_fields: Feature fields a reused leftover model must
            carry, as {field: {subkey: value}}; a mismatch means the
            leftover was deployed without the feature under test, so the
            test fails fast instead of silently passing on a plain model.

    Returns:
        Ready model info.
    """
    source = source or e2e_config.models.source
    backend_version = resolve_backend_version(e2e_config, backend)
    name = model_name(e2e_config, name)
    existing = gpustack_client.get_model_by_name(name)
    expected = dict(model_kwargs or {})
    for field, values in (expect_model_fields or {}).items():
        expected[field] = {**(expected.get(field) or {}), **values}

    with allure.step("Stop other models to free GPU resources"):
        stopped = model_helper.stop_running_models(
            exclude_ids=[existing["id"]] if existing else None
        )
        allure.attach(
            "\n".join(stopped) if stopped else "no running models",
            name="Stopped models",
            attachment_type=allure.attachment_type.TEXT,
        )

    version_label = f" {backend_version}" if backend_version else ""
    with allure.step(
        f"Deploy model {repo_id} from {source} " f"(backend: {backend}{version_label})"
    ):
        model, created = model_helper.get_or_deploy_model(
            repo_id=repo_id,
            source=source,
            name=name,
            backend=backend,
            backend_version=backend_version,
            categories=categories or ["llm"],
            replicas=1,
            wait=False,
            timeout=e2e_config.models.deploy_timeout,
            **expected,
        )
        if created and cleanup_models is not None:
            cleanup_models.append(model["id"])

    with allure.step(f"Wait for model {name} to be ready"):
        model = wait_for_model_ready(
            gpustack_client,
            model["id"],
            timeout=e2e_config.models.deploy_timeout,
        )
        model_helper.validate_ready_model(model)
        logger.info(
            f"Model {name} is ready: state={model.get('state')}, "
            f"ready_replicas={model['ready_replicas']}, "
            f"backend={model.get('backend')}, "
            f"backend_version={model.get('backend_version')}"
        )
        allure.attach(
            json.dumps(model, indent=2),
            name="Ready model",
            attachment_type=allure.attachment_type.JSON,
        )
        assert model["ready_replicas"] >= 1
        if "llm" in (categories or ["llm"]):
            # Readiness does not mean servable yet; embedding and
            # reranker models do not serve chat completions and are
            # verified by their own inference checks instead.
            wait_for_model_servable(gpustack_client, model["name"])

    return model


def _fp8_gpu_selector(
    gpustack_client: GPUStackClient, e2e_config: E2EConfig
) -> Optional[Dict]:
    """GPU selector for the FP8 quantized model, or None when not needed.

    Qwen3-8B-FP8 does not fit a single ROCm GPU, so on amd the model is
    pinned to every GPU of a worker holding at least two; elsewhere one
    GPU is enough and the scheduler picks it freely.
    """
    if "amd" not in parse_gpu_types(e2e_config.gpu.type):
        return None
    by_worker: Dict[str, List[str]] = {}
    for gpu in gpustack_client.list_gpu_devices().get("items", []):
        by_worker.setdefault(gpu.get("worker_name"), []).append(gpu["id"])
    for worker, ids in sorted(by_worker.items()):
        if len(ids) >= 2:
            logger.info(f"FP8 model pinned to worker {worker}: {ids}")
            return {"gpu_ids": ids}
    pytest.skip("FP8 deployment on amd needs a worker with at least 2 GPUs")


def _require_fp8_capable_gpu(
    gpustack_client: GPUStackClient, min_capability: float
) -> None:
    """Skip the FP8 deployment when no GPU can run FP8 kernels.

    A card below the threshold (e.g. T4 at 7.5) fails in the engine, not
    in the harness, so ordinary local runs skip cleanly; release runs are
    excluded earlier by the matrix's compute-capability rules.
    """
    best = 0.0
    cuda_devices = 0
    for worker in gpustack_client.list_workers().get("items", []):
        for device in (worker.get("status") or {}).get("gpu_devices") or []:
            dtype = (device.get("type") or "").lower()
            vendor = (device.get("vendor") or "").lower()
            if dtype in ("rocm", "cann") or vendor in ("amd", "ascend"):
                # Non-CUDA devices do not use NVIDIA's compute capability
                # scale (AMD reports gfx... here); ROCm FP8 is gated by
                # the matrix rules and the multi-GPU selector above.
                continue
            try:
                value = float(device.get("compute_capability") or 0)
            except (TypeError, ValueError):
                continue
            cuda_devices += 1
            best = max(best, value)
    if cuda_devices == 0:
        return
    if best < min_capability:
        pytest.skip(
            f"FP8 requires compute capability >= {min_capability}, "
            f"highest available is {best}"
        )


def _verify_feature_config(model: dict, field: str, expected: Dict) -> None:
    """Verify a feature config on the ready model record.

    Compares only the keys given in ``expected`` (subset match), so fields
    the server fills with defaults do not break the assertion.

    Args:
        model: Ready model info.
        field: Model field holding the config, e.g. "extended_kv_cache".
        expected: Expected {subkey: value} pairs.
    """
    with allure.step(f"Verify the {field} configuration of model {model['name']}"):
        actual = model.get(field) or {}
        allure.attach(
            json.dumps(actual, indent=2),
            name=f"Model {field}",
            attachment_type=allure.attachment_type.JSON,
        )
        mismatches = {
            key: {"expected": value, "actual": actual.get(key)}
            for key, value in expected.items()
            if actual.get(key) != value
        }
        assert not mismatches, (
            f"Unexpected {field} on model {model['name']}: " f"{json.dumps(mismatches)}"
        )


def _verify_chat_inference(
    gpustack_client: GPUStackClient,
    model_name: str,
    prompt: str,
    step_label: str = "Run chat completion",
) -> dict:
    """Run a chat completion and verify the response content.

    Records the latency, token usage and finish reason alongside the raw
    response so feature tests can compare runs (e.g. cold vs warm cache).

    Returns:
        Chat completion response.
    """
    with allure.step(f"{step_label} on model {model_name}"):
        started = time.monotonic()
        response = gpustack_client.chat_completion(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=64,
        )
        elapsed = time.monotonic() - started

        message = response["choices"][0]["message"]
        # Reasoning models can exhaust max_tokens on the reasoning trace
        # and return null content; the output then lives in
        # reasoning_content.
        content = message.get("content") or message.get("reasoning_content")
        finish_reason = response["choices"][0].get("finish_reason")
        usage = response.get("usage") or {}
        logger.info(
            f"Chat completion on {model_name} finished in {elapsed:.2f}s "
            f"(finish_reason={finish_reason}, usage={usage})"
        )
        allure.attach(
            json.dumps(response, indent=2, ensure_ascii=False),
            name="Chat completion response",
            attachment_type=allure.attachment_type.JSON,
        )
        allure.attach(
            json.dumps(
                {
                    "latency_seconds": round(elapsed, 2),
                    "finish_reason": finish_reason,
                    "usage": usage,
                },
                indent=2,
            ),
            name="Inference key metrics",
            attachment_type=allure.attachment_type.JSON,
        )
        assert content, "Empty chat completion response"
        return response


@allure.feature("Model Deployment")
@allure.story("vLLM Backend")
@pytest.mark.model
@pytest.mark.vllm
@pytest.mark.runner
@pytest.mark.runner_release
class TestVLLMDeploy:
    """vLLM backend deployment tests.

    Uses the shared vLLM model (kept serving by the class-scoped
    live_shared_vllm_model fixture) to avoid redundant deployments
    across tests.
    """

    @allure.title("Deploy LLM model with vLLM backend and verify inference")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.smoke
    def test_vllm_model_deploy_and_inference(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        live_shared_vllm_model,
    ):
        _verify_model_ready(
            gpustack_client,
            model_helper,
            live_shared_vllm_model,
            timeout=e2e_config.models.deploy_timeout,
        )
        verify_model_inference(model_helper, live_shared_vllm_model["name"])
        verify_model_streaming(gpustack_client, live_shared_vllm_model["name"])

    @allure.title("Deploy embedding model (Qwen3-Embedding-0.6B) from catalog")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.smoke
    def test_vllm_catalog_embedding_deploy(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        model = _deploy_catalog_model(
            gpustack_client,
            model_helper,
            e2e_config,
            catalog_name=e2e_config.models.catalog_embedding_model,
            name="e2e-test-qwen3-embedding-0.6b",
            cleanup_models=cleanup_models,
        )
        _verify_model_ready(
            gpustack_client,
            model_helper,
            model,
            timeout=e2e_config.models.deploy_timeout,
        )
        verify_model_embedding(model_helper, model["name"])

    @allure.title("Deploy reranker model (BGE-Reranker-V2-M3) from catalog")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.smoke
    def test_vllm_catalog_reranker_deploy(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        model = _deploy_catalog_model(
            gpustack_client,
            model_helper,
            e2e_config,
            catalog_name=e2e_config.models.catalog_reranker_model,
            name="e2e-test-bge-reranker-v2-m3",
            cleanup_models=cleanup_models,
        )
        _verify_model_ready(
            gpustack_client,
            model_helper,
            model,
            timeout=e2e_config.models.deploy_timeout,
        )
        verify_model_rerank(model_helper, model["name"])

    @allure.title("Deploy model with extended KV cache (local in-process cache)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    def test_vllm_deploy_with_local_extended_kv_cache(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """Extended KV cache in local mode.

        Each instance keeps an in-process KV cache offloaded to CPU
        memory (LMCache); the shared cache-service mode needs a
        separately deployed cache service and is not covered here.
        """
        repo_id = e2e_config.models.default_model
        extended_kv_cache = {
            "enabled": True,
            "mode": "local",
            # Cap the CPU memory held by the cache instead of sizing it
            # from the default RAM-to-VRAM ratio.
            "ram_size": 2,
        }
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-vllm-kvcache",
            backend="vLLM",
            cleanup_models=cleanup_models,
            model_kwargs={"extended_kv_cache": extended_kv_cache},
            expect_model_fields={"extended_kv_cache": extended_kv_cache},
        )
        _verify_feature_config(model, "extended_kv_cache", extended_kv_cache)

        # The same prompt twice: the first run populates the extended
        # cache, the second should reuse it. A cache hit is not directly
        # observable over the API, so both runs are recorded for
        # comparison in the report.
        prompt = "Introduce the GPUStack project and its main features."
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            prompt,
            step_label="First chat completion (cold cache)",
        )
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            prompt,
            step_label="Second chat completion (warm extended KV cache)",
        )

    @allure.title("Deploy model with speculative decoding (ngram)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    def test_vllm_deploy_with_ngram_speculative_decoding(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """Speculative decoding with the ngram algorithm.

        ngram speculates from the prompt itself and therefore needs no
        separate draft model download.
        """
        repo_id = e2e_config.models.default_model
        speculative_config = {
            "enabled": True,
            "algorithm": "ngram",
            "num_draft_tokens": 4,
            "ngram_min_match_length": 2,
            "ngram_max_match_length": 4,
        }
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-vllm-speculative",
            backend="vLLM",
            cleanup_models=cleanup_models,
            model_kwargs={"speculative_config": speculative_config},
            expect_model_fields={"speculative_config": speculative_config},
        )
        _verify_feature_config(model, "speculative_config", speculative_config)
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            "Write a short poem about GPUs.",
        )

    @allure.title("Deploy FP8 quantized model (Qwen3-8B-FP8)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    @pytest.mark.skip_gpu_types("ascend")  # FP8 checkpoints are not supported on Ascend
    def test_vllm_deploy_fp8_quantized_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = e2e_config.models.quantized_model
        gpu_selector = _fp8_gpu_selector(gpustack_client, e2e_config)
        _require_fp8_capable_gpu(gpustack_client, min_capability=8.0)
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-vllm",
            backend="vLLM",
            cleanup_models=cleanup_models,
            model_kwargs={"gpu_selector": gpu_selector} if gpu_selector else None,
            expect_model_fields=(
                {"gpu_selector": {"gpus_per_replica": 2}} if gpu_selector else None
            ),
        )
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            "What is model quantization? Answer briefly.",
        )


@allure.feature("Model Deployment")
@allure.story("SGLang Backend")
@pytest.mark.model
@pytest.mark.sglang
@pytest.mark.runner
@pytest.mark.runner_release
class TestSGLangDeploy:
    """SGLang backend deployment tests."""

    @pytest.fixture(scope="class")
    def shared_sglang_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ):
        """Class-scoped shared SGLang model."""
        model, created = _deploy_shared_model(
            model_helper, e2e_config, "e2e-test-qwen-sglang", "SGLang"
        )
        yield model
        _cleanup_model(gpustack_client, e2e_config, model, created)

    @allure.title("Deploy LLM model with SGLang backend and verify inference")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.smoke
    def test_sglang_model_deploy_and_inference(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        shared_sglang_model,
    ):
        _verify_model_ready(
            gpustack_client,
            model_helper,
            shared_sglang_model,
            timeout=e2e_config.models.deploy_timeout,
        )
        verify_model_inference(
            model_helper,
            shared_sglang_model["name"],
            prompt="What is the capital of France?",
        )
        verify_model_streaming(gpustack_client, shared_sglang_model["name"])

    @allure.title("Deploy embedding model (Qwen3-Embedding-0.6B)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.smoke
    def test_sglang_deploy_embedding_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = "Qwen/Qwen3-Embedding-0.6B"
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-sglang",
            backend="SGLang",
            categories=["embedding"],
            cleanup_models=cleanup_models,
            model_kwargs={"backend_parameters": ["--is-embedding"]},
        )
        verify_model_embedding(model_helper, model["name"])

    @allure.title("Deploy reranker model (BGE-Reranker-V2-M3)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.smoke
    def test_sglang_deploy_reranker_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = "BAAI/bge-reranker-v2-m3"
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-sglang",
            backend="SGLang",
            categories=["reranker"],
            cleanup_models=cleanup_models,
            model_kwargs={
                "backend_parameters": [
                    "--attention-backend=triton",
                    "--chunked-prefill-size=-1",
                    "--disable-radix-cache",
                ]
            },
        )
        verify_model_rerank(model_helper, model["name"])

    @allure.title("Deploy model with extended KV cache (local in-process cache)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    def test_sglang_deploy_with_local_extended_kv_cache(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """Extended KV cache in local mode.

        Each instance offloads its KV cache to CPU memory (hierarchical
        cache); the shared cache-service mode needs a separately deployed
        cache service and is not covered here.
        """
        repo_id = e2e_config.models.default_model
        extended_kv_cache = {
            "enabled": True,
            "mode": "local",
            # Cap the CPU memory held by the cache instead of sizing it
            # from the default RAM-to-VRAM ratio.
            "ram_size": 2,
        }
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-sglang-kvcache",
            backend="SGLang",
            cleanup_models=cleanup_models,
            model_kwargs={"extended_kv_cache": extended_kv_cache},
            expect_model_fields={"extended_kv_cache": extended_kv_cache},
        )
        _verify_feature_config(model, "extended_kv_cache", extended_kv_cache)

        # The same prompt twice: the first run populates the extended
        # cache, the second should reuse it. A cache hit is not directly
        # observable over the API, so both runs are recorded for
        # comparison in the report.
        prompt = "Introduce the GPUStack project and its main features."
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            prompt,
            step_label="First chat completion (cold cache)",
        )
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            prompt,
            step_label="Second chat completion (warm extended KV cache)",
        )

    @allure.title("Deploy model with speculative decoding (ngram)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    def test_sglang_deploy_with_ngram_speculative_decoding(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        """Speculative decoding with the ngram algorithm.

        ngram speculates from the prompt itself and therefore needs no
        separate draft model download.
        """
        repo_id = e2e_config.models.default_model
        speculative_config = {
            "enabled": True,
            "algorithm": "ngram",
            "num_draft_tokens": 4,
            "ngram_min_match_length": 2,
            "ngram_max_match_length": 4,
        }
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-sglang-speculative",
            backend="SGLang",
            cleanup_models=cleanup_models,
            model_kwargs={"speculative_config": speculative_config},
            expect_model_fields={"speculative_config": speculative_config},
        )
        _verify_feature_config(model, "speculative_config", speculative_config)
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            "Write a short poem about GPUs.",
        )

    @allure.title("Deploy FP8 quantized model (Qwen3-8B-FP8)")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.slow
    @pytest.mark.skip_gpu_types("ascend")  # FP8 checkpoints are not supported on Ascend
    def test_sglang_deploy_fp8_quantized_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        repo_id = e2e_config.models.quantized_model
        gpu_selector = _fp8_gpu_selector(gpustack_client, e2e_config)
        _require_fp8_capable_gpu(gpustack_client, min_capability=8.9)
        model = _deploy_model(
            gpustack_client,
            model_helper,
            e2e_config,
            repo_id=repo_id,
            name=f"e2e-test-{repo_id.split('/')[-1]}-sglang",
            backend="SGLang",
            cleanup_models=cleanup_models,
            model_kwargs={"gpu_selector": gpu_selector} if gpu_selector else None,
            expect_model_fields=(
                {"gpu_selector": {"gpus_per_replica": 2}} if gpu_selector else None
            ),
        )
        _verify_chat_inference(
            gpustack_client,
            model["name"],
            "What is model quantization? Answer briefly.",
        )


@allure.feature("Model Deployment")
@allure.story("MindIE Backend")
@pytest.mark.smoke
@pytest.mark.model
@pytest.mark.mindie
@pytest.mark.runner_release
class TestMindIEDeploy:
    """MindIE backend deployment tests."""

    @pytest.fixture(scope="class")
    def shared_mindie_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ):
        """Class-scoped shared MindIE model."""
        model, created = _deploy_shared_model(
            model_helper, e2e_config, "e2e-test-qwen-mindie", "MindIE"
        )
        yield model
        _cleanup_model(gpustack_client, e2e_config, model, created)

    @allure.title("Deploy LLM model with MindIE backend and verify inference")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_mindie_model_deploy_and_inference(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        shared_mindie_model,
    ):
        _verify_model_ready(
            gpustack_client,
            model_helper,
            shared_mindie_model,
            timeout=e2e_config.models.deploy_timeout,
        )
        verify_model_inference(
            model_helper,
            shared_mindie_model["name"],
            prompt="What is the capital of France?",
        )
        verify_model_streaming(gpustack_client, shared_mindie_model["name"])


_MOCK_ENGINE_PY = '''
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/v1/models':
            self._json({'object': 'list', 'data': [
                {'id': 'e2e-mock', 'object': 'model',
                 'created': 0, 'owned_by': 'e2e'}]})
        else:
            self._json({'status': 'ok'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length) if length else b'{}'
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {}
        self._json({'id': 'mock-1', 'object': 'chat.completion',
                    'model': payload.get('model', ''),
                    'choices': [{'index': 0, 'message': {
                        'role': 'assistant',
                        'content': 'e2e-mock-answer'},
                        'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 1, 'completion_tokens': 1,
                              'total_tokens': 2}})


HTTPServer(('0.0.0.0', {{port}}), Handler).serve_forever()
'''

# The mock engine needs nothing but the Python standard library, so any
# stock python image on the worker hosts it. The deployment's run_command
# renders {{port}} to the assigned service port.
MOCK_ENGINE_IMAGE = "python:3.12-slim"


@allure.feature("Model Deployment")
@allure.story("Custom Backend")
@pytest.mark.model
@pytest.mark.custom_backend
class TestCustomBackendDeploy:
    """Test Case 15: Community inference backend deployment tests."""

    @allure.title("Add a community inference backend and deploy a model with it")
    @allure.severity(allure.severity_level.NORMAL)
    def test_custom_backend_deploy(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        with allure.step("Deploy a model on a Custom backend from a local image"):
            name = model_name(e2e_config, "e2e-custom-backend")
            model = model_helper.deploy_model(
                repo_id=e2e_config.models.default_model,
                source=e2e_config.models.source,
                name=name,
                backend="Custom",
                image_name=MOCK_ENGINE_IMAGE,
                run_command=f'python3 -c "{_MOCK_ENGINE_PY}"',
                replicas=1,
                wait=True,
                timeout=e2e_config.models.deploy_timeout,
            )
            cleanup_models.append(model["id"])

        with allure.step("The custom backend answers through the gateway"):
            response = model_helper.verify_model_inference(
                name,
                prompt="Say anything",
            )
            content = response["choices"][0]["message"].get("content") or ""
            assert content == "e2e-mock-answer", (
                f"The response did not come from the mock engine of the "
                f"custom backend: {content!r}"
            )
