"""Prefill/decode disaggregated deployment tests, organized by backend.

- TestPDDisaggregationVLLM / TestPDDisaggregationSGLang: an xPyD group of
  prefill, decode and router roles serving through the group's router —
  deployment and serving, role scale up/down, and rejection of invalid
  deployment specifications

PD disaggregation is not supported on AMD (ROCm) workers, so every test
in this module is excluded from "amd" runs via
@pytest.mark.skip_gpu_types at collection time. Release validation uses
e2e/release_matrix.yaml for this exclusion and for its GPU-count preflight.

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

A PD group typically needs most of the GPUs in the environment, so every
deployment first stops any other model still holding replicas before its
own group is created.
"""

import json
import logging
import time
from typing import Dict, List, Optional

import allure
import pytest

from e2e.utils.backends import platforms_for_gpu_types, resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import WaitTimeoutError, wait_for_model_serving

from .helpers import require_gpus, stop_running_models, verify_instance_logs

logger = logging.getLogger(__name__)

# PD disaggregation has no ROCm recipe in the e2e environments.
pytestmark = pytest.mark.skip_gpu_types("amd")

# PD mode (engine + KV connector + router recipe) per backend and platform.
# A backend/platform pair without an entry skips the PD class for it.
PD_MODE_BY_BACKEND_PLATFORM = {
    "vLLM": {
        "cuda": "vllm-nixl",
        "rocm": "vllm-nixl",
        "cann": "vllm-ascend-mooncake",
    },
    # The SGLang PD recipes ship for NVIDIA only.
    "SGLang": {
        "cuda": "sglang-mooncake",
    },
}

# Card fraction for a PD group's engine roles, per platform. Most platforms
# keep it low so a scaled 2P1D group's three engine members stay co-locatable
# on the two GPUs of a dual-card environment. On Ascend the mooncake KV
# connector has no same-device transport — the NPU driver rejects enabling
# P2P from a device to itself — so two engine members sharing an NPU fail
# every KV transfer at request time; there the fraction is a full-card budget
# that doubles as a placement constraint: a second engine cannot fit beside
# the first, which forces the scheduler onto separate NPUs.
PD_GPU_MEMORY_UTILIZATION_BY_PLATFORM = {
    "cuda": 0.2,
    "rocm": 0.2,
    "cann": 0.9,
}

# Each engine spells that card fraction differently; a vLLM flag handed to
# sglang serve is rejected as an unrecognized argument.
PD_MEMORY_UTILIZATION_FLAG_BY_BACKEND = {
    "vLLM": "--gpu-memory-utilization",
    "SGLang": "--mem-fraction-static",
}


def _wait_group_ready(
    gpustack_client: GPUStackClient,
    model_id: int,
    role_ready: Optional[Dict[str, int]] = None,
    timeout: int = 1200,
    interval: int = 10,
) -> dict:
    """Wait until a role-bearing (PD) model can serve.

    A group reports RUNNING only when every role has at least one ready
    member and the router upstream is registered, so this waits on the
    model state and per-role readiness rather than on ready_replicas,
    which counts members without regard for roles.

    Args:
        role_ready: Required ready (and desired) members per role, e.g.
            {"prefill": 1} after scaling prefill down to 1. A role not
            listed needs one ready member. When given, the wait also holds
            until no role has a member left in its scale-down drain window,
            so a scale-down has fully converged before the caller asserts.
    """
    expected = role_ready or {}
    start_time = time.time()
    last_status = None
    while time.time() - start_time < timeout:
        model = gpustack_client.get_model(model_id)
        role_status = model.get("role_status") or {}
        status = (model.get("state"), json.dumps(role_status, sort_keys=True))
        if status != last_status:
            logger.info(
                f"Model {model_id} group state: {status[0]}, "
                f"role_status={status[1]}"
            )
            last_status = status

        if model.get("state") == "error":
            raise Exception(
                f"Model {model_id} failed: "
                f"{model.get('state_message', 'Unknown error')}"
            )
        instances = gpustack_client.list_model_instances(model_id=model_id).get(
            "items", []
        )
        for instance in instances:
            if instance.get("state") == "error":
                raise Exception(
                    f"Model instance {instance['id']} (role "
                    f"{instance.get('role')}) failed: "
                    f"{instance.get('state_message', 'Unknown error')}"
                )

        if model.get("state") == "running" and role_status:
            counts_met = all(
                (
                    (
                        r.get("ready") == expected[name]
                        and r.get("desired") == expected[name]
                    )
                    if name in expected
                    else r.get("ready", 0) >= 1
                )
                for name, r in role_status.items()
            )
            settled = not expected or all(
                r.get("draining", 0) == 0 for r in role_status.values()
            )
            if counts_met and settled:
                logger.info(f"Model {model_id} group is ready")
                return model
        time.sleep(interval)

    raise WaitTimeoutError(
        f"Timeout waiting for model {model_id} group to be ready after {timeout}s"
    )


def _pd_mode(e2e_config: E2EConfig, backend: str) -> str:
    """PD mode for a backend on the configured platforms.

    Skips the test when the backend has no PD recipe for any of the
    configured platforms.
    """
    modes = PD_MODE_BY_BACKEND_PLATFORM.get(backend, {})
    for platform in platforms_for_gpu_types(e2e_config.gpu.type):
        mode = modes.get(platform)
        if mode is not None:
            return mode
    pytest.skip(f"No PD mode for backend {backend} on GPU type {e2e_config.gpu.type}")


def _pd_gpu_memory_utilization(e2e_config: E2EConfig) -> float:
    """Engine-role card fraction for the configured platforms.

    Mixed-type clusters take the largest configured fraction so the
    strictest platform's no-co-location guarantee still holds. Skips when
    no configured platform has a PD recipe at all.
    """
    fractions = [
        PD_GPU_MEMORY_UTILIZATION_BY_PLATFORM.get(platform)
        for platform in platforms_for_gpu_types(e2e_config.gpu.type)
    ]
    defined = [f for f in fractions if f is not None]
    if not defined:
        pytest.skip(f"No PD memory utilization for GPU type {e2e_config.gpu.type}")
    return max(defined)


def _pd_scaling_min_gpus(e2e_config: E2EConfig) -> int:
    """GPUs a scaled 2P1D group needs on the configured platforms.

    Two wherever engine members can share a card; three on Ascend, whose
    full-card PD memory budget puts every engine member on its own NPU.
    """
    platforms = platforms_for_gpu_types(e2e_config.gpu.type)
    return 3 if "cann" in platforms else 2


def _scaled_roles(model: dict, role_name: str, replicas: int) -> List[dict]:
    """Scale one role off the model's stored roles, preserving every
    per-role field.

    The role list is part of the model spec digest: rebuilding it by hand
    drops fields the group was created with (role-level backend_parameters),
    and the server then reads the edit as a new generation whose members
    must not run beside the old ones. Changing a replica count is not a
    spec edit, so scale the stored roles instead of re-declaring them.
    """
    roles = [dict(role) for role in (model.get("roles") or [])]
    if not roles:
        raise AssertionError(f"Model {model.get('id')} returned no roles to scale")
    for role in roles:
        if role.get("name") == role_name:
            role["replicas"] = replicas
            break
    else:
        raise AssertionError(f"Model {model.get('id')} has no role {role_name!r}")
    return roles


def _deploy_pd_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    name: str,
    backend: str,
    cleanup_models: Optional[List[int]] = None,
) -> dict:
    """Stop models holding the GPUs, then deploy a 1P1D PD group.

    The group is one prefill member, one decode member and a managed
    router; its mode (engine + KV connector + router recipe) comes from
    the backend and the platform under test. A group left over from a
    previous run is reused regardless of its current xPyD ratio, and only
    a group created here is registered for cleanup.

    Returns:
        Ready model info.
    """
    mode = _pd_mode(e2e_config, backend)
    backend_version = resolve_backend_version(e2e_config, backend)
    gpu_memory_utilization = _pd_gpu_memory_utilization(e2e_config)
    timeout = e2e_config.models.deploy_timeout * 2
    name = model_name(e2e_config, name)
    existing = gpustack_client.get_model_by_name(name)

    with allure.step("Stop other models to free GPU resources"):
        stop_running_models(
            model_helper, exclude_ids=[existing["id"]] if existing else None
        )

    version_label = f" {backend_version}" if backend_version else ""
    with allure.step(f"Deploy PD group {name} (1P1D, mode: {mode}{version_label})"):
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=name,
            backend=backend,
            backend_version=backend_version,
            replicas=1,
            # The card-fraction flag belongs to the engine roles only: a
            # model-level backend parameter is forwarded to the managed
            # router as well, and sgl-router rejects unknown flags at
            # startup. Role-level backend_parameters replace the model's
            # list wholesale, so the router role gets none.
            roles=[
                {
                    "name": "prefill",
                    "replicas": 1,
                    "backend_parameters": [
                        f"{PD_MEMORY_UTILIZATION_FLAG_BY_BACKEND[backend]}"
                        f"={gpu_memory_utilization}"
                    ],
                },
                {
                    "name": "decode",
                    "replicas": 1,
                    "backend_parameters": [
                        f"{PD_MEMORY_UTILIZATION_FLAG_BY_BACKEND[backend]}"
                        f"={gpu_memory_utilization}"
                    ],
                },
                {"name": "router", "replicas": 1},
            ],
            disaggregation={"mode": mode},
            cluster_id=model_helper._get_default_cluster_id(),
            wait=False,
            timeout=timeout,
        )
        if created and cleanup_models is not None:
            cleanup_models.append(model["id"])

    with allure.step(f"Wait for PD group {name} to be ready"):
        model = _wait_group_ready(gpustack_client, model["id"], timeout=timeout)
        model_helper.validate_ready_model(model)
        logger.info(
            f"PD group {name} is ready: state={model.get('state')}, "
            f"role_status={json.dumps(model.get('role_status'))}"
        )
        allure.attach(
            json.dumps(model, indent=2, default=str),
            name="Ready PD group",
            attachment_type=allure.attachment_type.JSON,
        )

    return model


@allure.story("PD Disaggregation with vLLM")
@pytest.mark.distributed
@pytest.mark.vllm
@pytest.mark.slow
@pytest.mark.runner_release
class TestPDDisaggregationVLLM:
    """vLLM prefill/decode disaggregated deployment tests.

    A PD group is one prefill role, one decode role and a managed router;
    requests reach it through the router, which carries each request
    across the two engine roles.
    """

    @allure.title("Deploy a 1P1D disaggregated model and verify serving")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.runner
    def test_pd_deploy_and_inference(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        require_gpus(gpustack_client, 2, "PD disaggregation test")
        model = _deploy_pd_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-vllm-pd",
            backend="vLLM",
            cleanup_models=cleanup_models,
        )

        with allure.step("Verify the group's roles and members"):
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status",
                attachment_type=allure.attachment_type.JSON,
            )
            for role in ("prefill", "decode", "router"):
                assert role in role_status, f"Role {role} missing from role_status"
                assert (
                    role_status[role].get("ready", 0) >= 1
                ), f"Role {role} has no ready member"

            instances = model_helper.get_model_instances(model["id"])
            roles_seen = {i.get("role") for i in instances}
            assert {
                "prefill",
                "decode",
                "router",
            } <= roles_seen, f"Expected prefill/decode/router members, got {roles_seen}"

        verify_instance_logs(model_helper, model["id"], min_instances=3)

        with allure.step("Verify inference through the group's router"):
            response = wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=e2e_config.models.inference_timeout * 2,
            )
            allure.attach(
                json.dumps(response, indent=2, ensure_ascii=False, default=str),
                name="Inference response",
                attachment_type=allure.attachment_type.JSON,
            )
            message = response["choices"][0]["message"]
            assert message.get("content") or message.get(
                "reasoning_content"
            ), "Empty inference response"

    @allure.title("Scale a disaggregated group from 1P1D to 2P1D")
    @allure.severity(allure.severity_level.NORMAL)
    def test_pd_role_scaling(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        # Three engine members: co-locatable on two GPUs everywhere but
        # Ascend, where each member needs its own NPU.
        require_gpus(
            gpustack_client,
            _pd_scaling_min_gpus(e2e_config),
            "PD role scaling test",
        )
        model = _deploy_pd_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-vllm-pd",
            backend="vLLM",
            cleanup_models=cleanup_models,
        )
        timeout = e2e_config.models.deploy_timeout

        with allure.step("Scale the prefill role from 1 to 2 replicas"):
            roles = _scaled_roles(model, "prefill", 2)
            gpustack_client.update_model(model["id"], roles=roles)
            model = _wait_group_ready(
                gpustack_client,
                model["id"],
                role_ready={"prefill": 2},
                timeout=timeout,
            )
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status after scale-up",
                attachment_type=allure.attachment_type.JSON,
            )
            prefill = role_status.get("prefill", {})
            assert (
                prefill.get("ready", 0) >= 2
            ), f"Expected 2 ready prefill members, got {prefill.get('ready')}"

        with allure.step("Verify inference on the 2P1D group"):
            response = wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=e2e_config.models.inference_timeout * 2,
            )
            message = response["choices"][0]["message"]
            assert message.get("content") or message.get(
                "reasoning_content"
            ), "Empty inference response"

        with allure.step("Scale the prefill role back down to 1 replica"):
            roles = _scaled_roles(model, "prefill", 1)
            gpustack_client.update_model(model["id"], roles=roles)
            model = _wait_group_ready(
                gpustack_client,
                model["id"],
                role_ready={"prefill": 1},
                timeout=timeout,
            )
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status after scale-down",
                attachment_type=allure.attachment_type.JSON,
            )
            prefill = role_status.get("prefill", {})
            assert (
                prefill.get("desired") == 1
            ), f"Expected desired prefill replicas 1, got {prefill.get('desired')}"
            assert (
                prefill.get("ready") == 1
            ), f"Expected exactly 1 ready prefill member, got {prefill.get('ready')}"
            assert (
                prefill.get("draining", 0) == 0
            ), f"Expected no draining prefill members, got {prefill.get('draining')}"
            prefill_instances = [
                i
                for i in model_helper.get_model_instances(model["id"])
                if i.get("role") == "prefill"
            ]
            assert len(prefill_instances) == 1, (
                "Expected exactly one remaining prefill instance, got "
                f"{len(prefill_instances)}"
            )

    @allure.title("Reject invalid disaggregated deployment specifications")
    @allure.severity(allure.severity_level.NORMAL)
    @pytest.mark.parametrize(
        "extra_kwargs,expected_message",
        [
            (
                {"disaggregation": {"mode": "vllm-nixl"}},
                "disaggregation requires roles",
            ),
            (
                {
                    "roles": [{"name": "prefill", "replicas": 1}],
                    "disaggregation": {"mode": "vllm-nixl"},
                },
                "exactly one decode role",
            ),
            (
                {
                    "roles": [
                        {"name": "prefill", "replicas": 1},
                        {"name": "decode", "replicas": 1},
                    ],
                    "disaggregation": {"mode": "vllm-nixl"},
                    "replicas": 2,
                },
                "on/off switch",
            ),
        ],
        ids=["no-roles", "no-decode-role", "model-level-replicas"],
    )
    def test_pd_deployment_validation(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        extra_kwargs: Dict,
        expected_message: str,
    ):
        replicas = extra_kwargs.pop("replicas", 1)
        with allure.step(f"Submit invalid PD spec ({expected_message})"):
            allure.attach(
                json.dumps(extra_kwargs, indent=2),
                name="Invalid spec",
                attachment_type=allure.attachment_type.JSON,
            )
            with pytest.raises(GPUStackClientError) as exc_info:
                gpustack_client.create_model(
                    name="e2e-test-pd-invalid",
                    source="huggingface",
                    huggingface_repo_id="Qwen/Qwen3-0.6B",
                    backend="vLLM",
                    replicas=replicas,
                    cluster_id=model_helper._get_default_cluster_id(),
                    **extra_kwargs,
                )

        with allure.step("Verify the rejection"):
            error = exc_info.value
            allure.attach(
                str(error),
                name="Rejection response",
                attachment_type=allure.attachment_type.TEXT,
            )
            assert (
                error.status_code == 400
            ), f"Expected 400, got {error.status_code}: {error}"
            assert expected_message in str(error)


@allure.story("PD Disaggregation with SGLang")
@pytest.mark.distributed
@pytest.mark.sglang
@pytest.mark.slow
@pytest.mark.runner_release
class TestPDDisaggregationSGLang:
    """SGLang prefill/decode disaggregated deployment tests.

    Same group shape as the vLLM PD tests — one prefill role, one decode
    role and a managed router (sglang_router) — running the platform's
    SGLang recipe (sglang-mooncake). The SGLang PD recipes ship for NVIDIA
    only, so these tests skip on ROCm and CANN environments.
    """

    @allure.title("Deploy a 1P1D disaggregated model and verify serving")
    @allure.severity(allure.severity_level.CRITICAL)
    @pytest.mark.runner
    def test_pd_deploy_and_inference(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        require_gpus(gpustack_client, 2, "PD disaggregation test")
        model = _deploy_pd_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-sglang-pd",
            backend="SGLang",
            cleanup_models=cleanup_models,
        )

        with allure.step("Verify the group's roles and members"):
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status",
                attachment_type=allure.attachment_type.JSON,
            )
            for role in ("prefill", "decode", "router"):
                assert role in role_status, f"Role {role} missing from role_status"
                assert (
                    role_status[role].get("ready", 0) >= 1
                ), f"Role {role} has no ready member"

            instances = model_helper.get_model_instances(model["id"])
            roles_seen = {i.get("role") for i in instances}
            assert {
                "prefill",
                "decode",
                "router",
            } <= roles_seen, f"Expected prefill/decode/router members, got {roles_seen}"

        verify_instance_logs(model_helper, model["id"], min_instances=3)

        with allure.step("Verify inference through the group's router"):
            response = wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=e2e_config.models.inference_timeout * 2,
            )
            allure.attach(
                json.dumps(response, indent=2, ensure_ascii=False, default=str),
                name="Inference response",
                attachment_type=allure.attachment_type.JSON,
            )
            message = response["choices"][0]["message"]
            assert message.get("content") or message.get(
                "reasoning_content"
            ), "Empty inference response"

    @allure.title("Scale a disaggregated group from 1P1D to 2P1D")
    @allure.severity(allure.severity_level.NORMAL)
    def test_pd_role_scaling(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        cleanup_models,
    ):
        # Three engine members: co-locatable on two GPUs everywhere but
        # Ascend, where each member needs its own NPU.
        require_gpus(
            gpustack_client,
            _pd_scaling_min_gpus(e2e_config),
            "PD role scaling test",
        )
        model = _deploy_pd_model(
            gpustack_client,
            model_helper,
            e2e_config,
            name="e2e-test-sglang-pd",
            backend="SGLang",
            cleanup_models=cleanup_models,
        )
        timeout = e2e_config.models.deploy_timeout

        with allure.step("Scale the prefill role from 1 to 2 replicas"):
            roles = _scaled_roles(model, "prefill", 2)
            gpustack_client.update_model(model["id"], roles=roles)
            model = _wait_group_ready(
                gpustack_client,
                model["id"],
                role_ready={"prefill": 2},
                timeout=timeout,
            )
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status after scale-up",
                attachment_type=allure.attachment_type.JSON,
            )
            prefill = role_status.get("prefill", {})
            assert (
                prefill.get("ready", 0) >= 2
            ), f"Expected 2 ready prefill members, got {prefill.get('ready')}"

        with allure.step("Verify inference on the 2P1D group"):
            response = wait_for_model_serving(
                gpustack_client,
                model["name"],
                timeout=e2e_config.models.inference_timeout * 2,
            )
            message = response["choices"][0]["message"]
            assert message.get("content") or message.get(
                "reasoning_content"
            ), "Empty inference response"

        with allure.step("Scale the prefill role back down to 1 replica"):
            roles = _scaled_roles(model, "prefill", 1)
            gpustack_client.update_model(model["id"], roles=roles)
            model = _wait_group_ready(
                gpustack_client,
                model["id"],
                role_ready={"prefill": 1},
                timeout=timeout,
            )
            role_status = model.get("role_status") or {}
            allure.attach(
                json.dumps(role_status, indent=2, default=str),
                name="Role status after scale-down",
                attachment_type=allure.attachment_type.JSON,
            )
            prefill = role_status.get("prefill", {})
            assert (
                prefill.get("desired") == 1
            ), f"Expected desired prefill replicas 1, got {prefill.get('desired')}"
            assert (
                prefill.get("ready") == 1
            ), f"Expected exactly 1 ready prefill member, got {prefill.get('ready')}"
            assert (
                prefill.get("draining", 0) == 0
            ), f"Expected no draining prefill members, got {prefill.get('draining')}"
            prefill_instances = [
                i
                for i in model_helper.get_model_instances(model["id"])
                if i.get("role") == "prefill"
            ]
            assert len(prefill_instances) == 1, (
                "Expected exactly one remaining prefill instance, got "
                f"{len(prefill_instances)}"
            )

    @allure.title("Reject invalid disaggregated deployment specifications")
    @allure.severity(allure.severity_level.NORMAL)
    @pytest.mark.parametrize(
        "extra_kwargs,expected_message",
        [
            (
                {"disaggregation": {"mode": "sglang-mooncake"}},
                "disaggregation requires roles",
            ),
            (
                {
                    "roles": [{"name": "prefill", "replicas": 1}],
                    "disaggregation": {"mode": "sglang-mooncake"},
                },
                "exactly one decode role",
            ),
            (
                {
                    "roles": [
                        {"name": "prefill", "replicas": 1},
                        {"name": "decode", "replicas": 1},
                    ],
                    "disaggregation": {"mode": "sglang-mooncake"},
                    "replicas": 2,
                },
                "on/off switch",
            ),
        ],
        ids=["no-roles", "no-decode-role", "model-level-replicas"],
    )
    def test_pd_deployment_validation(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        extra_kwargs: Dict,
        expected_message: str,
    ):
        replicas = extra_kwargs.pop("replicas", 1)
        with allure.step(f"Submit invalid PD spec ({expected_message})"):
            allure.attach(
                json.dumps(extra_kwargs, indent=2),
                name="Invalid spec",
                attachment_type=allure.attachment_type.JSON,
            )
            with pytest.raises(GPUStackClientError) as exc_info:
                gpustack_client.create_model(
                    name="e2e-test-pd-invalid",
                    source="huggingface",
                    huggingface_repo_id="Qwen/Qwen3-0.6B",
                    backend="SGLang",
                    replicas=replicas,
                    cluster_id=model_helper._get_default_cluster_id(),
                    **extra_kwargs,
                )

        with allure.step("Verify the rejection"):
            error = exc_info.value
            allure.attach(
                str(error),
                name="Rejection response",
                attachment_type=allure.attachment_type.TEXT,
            )
            assert (
                error.status_code == 400
            ), f"Expected 400, got {error.status_code}: {error}"
            assert expected_message in str(error)
