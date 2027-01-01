"""Distributed deployment tests, organized by inference backend and topology.

- TestMultiReplicaVLLM / TestMultiReplicaSGLang: multi-replica deployment,
  including scale down/up regression
- TestDistributedVLLM / TestDistributedSGLang / TestDistributedMindIE:
  tensor-parallel distributed inference across GPUs and workers; not
  supported on AMD (ROCm) workers, so these classes are excluded from
  "amd" runs via @pytest.mark.skip_gpu_types at collection time

Prefill/decode disaggregated deployment tests live in test_pd.py.

The platform under test comes from gpu.type (--gpu-type / E2E_GPU_TYPE /
config.yaml), not from the test code: a backend the platform does not
support is skipped at collection time per
e2e.utils.backends.BACKEND_PLATFORMS, so the same classes run on CUDA,
ROCm and CANN environments unchanged.

The inference backend version of a deployment comes from the
models.backend_versions section of config.yaml, keyed by
"<platform>_<backend>" (e.g. cuda_vLLM), or from the
--backend-version BACKEND=VERSION CLI override; a backend without an
entry is deployed with the server default version.

A distributed deployment typically needs most of the GPUs in the
environment, so every deployment first stops any other model still
holding replicas before its own model is created.
"""

import json
import logging
import time
from typing import List, Optional

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import (
    WaitTimeoutError,
    wait_for_model_ready,
    wait_for_model_serving,
)

from .helpers import (
    require_gpus,
    stop_running_models,
    verify_chat_inference,
    verify_instance_logs,
)

logger = logging.getLogger(__name__)


def _deploy_distributed_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    name: str,
    backend: str,
    replicas: int = 1,
    cleanup_models: Optional[List[int]] = None,
    timeout: Optional[int] = None,
    **create_kwargs,
) -> dict:
    """Stop models holding the GPUs, then deploy a model and wait for it.

    A model left over from a previous run is reused instead of recreated:
    when it is stopped (replicas == 0) or holds a different replica count
    it is scaled to the target count first. Only a model created here is
    registered for cleanup, so reused models survive the test teardown.

    Args:
        cleanup_models: Optional list that receives the created model ID
            right after creation, so the model is cleaned up even when the
            readiness wait fails.
        timeout: Readiness wait timeout; defaults to twice the configured
            deploy timeout because a multi-instance deployment starts
            several backends.
        **create_kwargs: Extra model creation parameters (gpu_selector,
            distributed_inference_across_workers, ...).

    Returns:
        Ready model info.
    """
    backend_version = resolve_backend_version(e2e_config, backend)
    timeout = timeout or e2e_config.models.deploy_timeout * 2
    name = model_name(e2e_config, name)
    existing = gpustack_client.get_model_by_name(name)

    with allure.step("Stop other models to free GPU resources"):
        stop_running_models(
            model_helper, exclude_ids=[existing["id"]] if existing else None
        )

    version_label = f" {backend_version}" if backend_version else ""
    with allure.step(f"Deploy model {name} (backend: {backend}{version_label})"):
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source="huggingface",
            name=name,
            backend=backend,
            backend_version=backend_version,
            replicas=replicas,
            cluster_id=model_helper._get_default_cluster_id(),
            wait=False,
            timeout=timeout,
            **create_kwargs,
        )
        if created and cleanup_models is not None:
            cleanup_models.append(model["id"])
        if not created and model.get("replicas") not in (0, replicas):
            logger.info(
                f"Model {name} holds {model.get('replicas')} replicas, "
                f"scaling to {replicas}"
            )
            model_helper.scale_model(model["id"], replicas=replicas, wait=False)

    with allure.step(f"Wait for model {name} to be ready"):
        model = wait_for_model_ready(gpustack_client, model["id"], timeout=timeout)
        model_helper.validate_ready_model(model)
        logger.info(
            f"Model {name} is ready: state={model.get('state')}, "
            f"ready_replicas={model['ready_replicas']}/{model.get('replicas')}, "
            f"backend={model.get('backend')}, "
            f"backend_version={model.get('backend_version')}"
        )
        allure.attach(
            json.dumps(model, indent=2, default=str),
            name="Ready model",
            attachment_type=allure.attachment_type.JSON,
        )
        assert (
            model["ready_replicas"] >= replicas
        ), f"Expected >= {replicas} ready replicas, got {model['ready_replicas']}"

    return model


def _wait_replica_converged(
    gpustack_client: GPUStackClient,
    model_id: int,
    replicas: int,
    timeout: int = 600,
    interval: int = 5,
) -> dict:
    """Wait until a model runs exactly `replicas` instances, all ready.

    `wait_for_model_ready` alone passes a scale-down immediately because
    ready_replicas >= target while the extra instance is still draining;
    converging on the instance count makes the asserted state real.
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        model = gpustack_client.get_model(model_id)
        instances = gpustack_client.list_model_instances(model_id=model_id).get(
            "items", []
        )
        running = [i for i in instances if i.get("state") == "running"]
        logger.info(
            f"Model {model_id} convergence: {len(running)}/{replicas} "
            f"instances running, ready_replicas={model.get('ready_replicas')}"
        )
        if len(instances) == replicas and len(running) == replicas:
            return model
        for instance in instances:
            if instance.get("state") == "error":
                raise Exception(
                    f"Model instance {instance['id']} failed: "
                    f"{instance.get('state_message', 'Unknown error')}"
                )
        time.sleep(interval)
    raise WaitTimeoutError(
        f"Timeout waiting for model {model_id} to converge to "
        f"{replicas} running instances after {timeout}s"
    )


@allure.story("Multi-Replica Deployment with vLLM")
@pytest.mark.distributed
@pytest.mark.vllm
class TestMultiReplicaVLLM:
    """vLLM multi-replica deployment tests."""

    @allure.title("Deploy a 2-replica model with vLLM and verify serving")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_multi_replica_deployment(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        require_gpus(gpustack_client, 2, "multi-replica test")
        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-multi-replica-vllm",
            backend="vLLM",
            replicas=2,
            cleanup_models=cleanup_models,
        )
        verify_instance_logs(model_helper, model["id"], min_instances=2)

        with allure.step("Wait for the model to serve through the gateway"):
            wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=e2e_config.models.inference_timeout * 2,
            )

        with allure.step("Verify inference is served across replicas"):
            for i in range(5):
                response = model_helper.verify_model_inference(
                    model_name=model["name"], prompt=f"Count to {i + 1}"
                )
                message = response["choices"][0]["message"]
                assert message.get("content") or message.get(
                    "reasoning_content"
                ), "Empty inference response"
            allure.attach(
                "5/5 inference requests succeeded",
                name="Load balancing check",
                attachment_type=allure.attachment_type.TEXT,
            )

    @allure.title("Scale a multi-replica model down and back up")
    @allure.severity(allure.severity_level.NORMAL)
    def test_multi_replica_scaling(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        require_gpus(gpustack_client, 2, "multi-replica scaling test")
        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-multi-replica-vllm",
            backend="vLLM",
            replicas=2,
            cleanup_models=cleanup_models,
        )

        with allure.step("Scale model from 2 replicas down to 1"):
            model_helper.scale_model(model["id"], replicas=1, wait=False)
            _wait_replica_converged(
                gpustack_client,
                model["id"],
                replicas=1,
                timeout=e2e_config.models.deploy_timeout,
            )
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
            prompt="Hello",
        )

        with allure.step("Scale model from 1 replica back up to 2"):
            model_helper.scale_model(model["id"], replicas=2, wait=False)
            model = _wait_replica_converged(
                gpustack_client,
                model["id"],
                replicas=2,
                timeout=e2e_config.models.deploy_timeout,
            )
            allure.attach(
                json.dumps(model, indent=2, default=str),
                name="Scaled model",
                attachment_type=allure.attachment_type.JSON,
            )
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
            prompt="Hello again",
        )


@allure.story("Multi-Replica Deployment with SGLang")
@pytest.mark.distributed
@pytest.mark.sglang
class TestMultiReplicaSGLang:
    """SGLang multi-replica deployment tests."""

    @allure.title("Deploy a 2-replica model with SGLang and verify serving")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_multi_replica_deployment(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        require_gpus(gpustack_client, 2, "multi-replica test")
        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-multi-replica-sglang",
            backend="SGLang",
            replicas=2,
            cleanup_models=cleanup_models,
        )
        verify_instance_logs(model_helper, model["id"], min_instances=2)
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
        )


@allure.story("Tensor-Parallel Distributed Inference with vLLM")
@pytest.mark.distributed
@pytest.mark.vllm
@pytest.mark.slow
@pytest.mark.runner
@pytest.mark.skip_gpu_types("amd")  # cross-worker TP is not supported on ROCm
class TestDistributedVLLM:
    """vLLM distributed inference tests (tensor parallel across GPUs)."""

    @allure.title("Deploy vLLM with tensor parallelism on 2 GPUs")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_tensor_parallel(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        gpu_ids = require_gpus(gpustack_client, 2, "tensor parallel test")
        with allure.step(f"Pin tensor-parallel GPUs: {gpu_ids[:2]}"):
            gpu_selector = {
                "gpu_ids": gpu_ids[:2],
                "gpus_per_replica": 2,
            }
            allure.attach(
                json.dumps(gpu_selector, indent=2),
                name="GPU selector",
                attachment_type=allure.attachment_type.JSON,
            )

        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-vllm-tp",
            backend="vLLM",
            replicas=1,
            cleanup_models=cleanup_models,
            gpu_selector=gpu_selector,
            distributed_inference_across_workers=True,
        )
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
        )


@allure.story("Tensor-Parallel Distributed Inference with SGLang")
@pytest.mark.distributed
@pytest.mark.sglang
@pytest.mark.slow
@pytest.mark.runner
@pytest.mark.skip_gpu_types("amd")  # cross-worker TP is not supported on ROCm
class TestDistributedSGLang:
    """SGLang distributed inference tests (tensor parallel across GPUs)."""

    @allure.title("Deploy SGLang with tensor parallelism on 2 GPUs")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_tensor_parallel(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        gpu_ids = require_gpus(gpustack_client, 2, "tensor parallel test")
        with allure.step(f"Pin tensor-parallel GPUs: {gpu_ids[:2]}"):
            gpu_selector = {
                "gpu_ids": gpu_ids[:2],
                "gpus_per_replica": 2,
            }
            allure.attach(
                json.dumps(gpu_selector, indent=2),
                name="GPU selector",
                attachment_type=allure.attachment_type.JSON,
            )

        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-sglang-tp",
            backend="SGLang",
            replicas=1,
            cleanup_models=cleanup_models,
            gpu_selector=gpu_selector,
            distributed_inference_across_workers=True,
        )
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
        )


@allure.story("Distributed Inference with MindIE")
@pytest.mark.distributed
@pytest.mark.mindie
@pytest.mark.slow
@pytest.mark.runner
@pytest.mark.skip_gpu_types("amd")  # cross-worker TP is not supported on ROCm
class TestDistributedMindIE:
    """MindIE distributed inference tests (Ascend)."""

    @allure.title("Deploy MindIE distributed inference on 2 NPUs")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_distributed(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        gpu_ids = require_gpus(gpustack_client, 2, "MindIE distributed test")
        with allure.step(f"Pin distributed NPUs: {gpu_ids[:2]}"):
            gpu_selector = {
                "gpu_ids": gpu_ids[:2],
                "gpus_per_replica": 2,
            }
            allure.attach(
                json.dumps(gpu_selector, indent=2),
                name="GPU selector",
                attachment_type=allure.attachment_type.JSON,
            )

        model = _deploy_distributed_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-mindie-distributed",
            backend="MindIE",
            replicas=1,
            cleanup_models=cleanup_models,
            gpu_selector=gpu_selector,
            distributed_inference_across_workers=True,
        )
        verify_chat_inference(
            gpustack_client,
            model["name"],
            timeout=e2e_config.models.inference_timeout * 2,
        )
