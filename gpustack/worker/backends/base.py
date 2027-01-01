import logging
import math
import os
import re
import sys
import shlex
import json
import threading
from functools import cached_property
from pathlib import Path
from typing import Dict, Optional, List, Tuple, Union
from abc import ABC, abstractmethod
from transformers import PretrainedConfig

from gpustack_runner.runner import BackendVersionedRunner
from gpustack_runtime.deployer import (
    ContainerFile,
    ContainerResources,
    ContainerMount,
    ContainerMountModeEnum,
    ContainerMountVolume,
    ContainerPort,
)
from gpustack_runtime.deployer.__utils__ import compare_versions
from gpustack_runtime.detector import (
    ManufacturerEnum,
    available_backends,
)
from gpustack_runtime.detector.ascend import get_ascend_cann_variant
from gpustack_runtime import envs as runtime_envs
from gpustack_runtime.envs import (
    to_bool,
)
from gpustack_runtime.logging import setup_logging as setup_runtime_logging
from gpustack_runtime.deployer.docker import DockerWorkloadPlan
from gpustack_runtime.deployer import WorkloadPlan

from gpustack.api.exceptions import NotFoundException
from gpustack.client.generated_clientset import ClientSet
from gpustack import envs
from gpustack.config.config import Config, set_global_config
from gpustack.logging import setup_logging
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    ContainerEnvConfig,
    ParameterFormatEnum,
)
from gpustack.schemas.runner_source import (
    RunnerOverrideEntriesPublic,
    RunnerOverrideEntryPublic,
    merged_backend_runners,
)
from gpustack.schemas.models import (
    member_worker_ids,
    frozen_backend_family,
    get_backend,
    role_container_resources,
    role_takes_no_accelerator,
    BackendEnum,
    instance_gpu_type_selector,
    ComputedResourceClaim,
    Model,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstanceLaunchIdentity,
    ModelInstanceUpdate,
    ModelInstanceStateEnum,
    ModelUpdate,
    ModelInstanceDeploymentMetadata,
    PDModeEnum,
    RoleNameEnum,
    role_effective_model,
)
from gpustack.schemas.cache_providers import CACHE_ENV_RUNTIME_VARIABLES
from gpustack.schemas.workers import GPUDevicesStatus
from gpustack.server.bus import Event, EventType
from gpustack.utils.command import (
    build_pypi_packages_install_script,
    flatten_to_argv,
    format_backend_parameters,
    is_parameter_key,
    safe_split,
    trust_remote_code_enabled,
)
from gpustack.utils.model_instance_workers import (
    get_model_instance_workloads,
    managed_instance_update,
    requires_group_recovery,
    calculate_group_recovery_policy,
    needs_recovery_launch_check,
    independent_recovery_backend,
    build_member_state_report,
    model_instance_legacy_stop,
)
from gpustack.utils.config import apply_registry_override_to_image
from gpustack.utils.envs import filter_env_vars, launch_added_env
from gpustack.utils.redaction import (
    credential_env_values,
    mask_env_values,
    redact_parameters,
)
from gpustack.utils.template import (
    command_variables,
    deployment_variables,
    render,
    render_values,
)
from gpustack.utils.hub import get_pretrained_config
from gpustack.utils.context_length import distributed_ray_or_sglang_parallelism
from gpustack.utils.model_config import (
    get_hf_text_config,
    get_max_model_len,
    safe_pretrained_config_from_dict,
)
from gpustack.utils.profiling import time_decorator
from gpustack.utils.resource_usage import parse_quantity_to_mib
from gpustack.utils.unit import BYTES_TO_GIB, BYTES_TO_MIB, byte_to_gib
from gpustack.utils import platform
from gpustack.observability.trace_proxy import configure_engine_trace_proxy_env
from gpustack.utils.version import pick_runtime_version
from gpustack.utils.inference_backend import (
    backend_family_for_launch,
    versioned_run_command,
)
from gpustack.utils.runtime import transform_workload_plan
from gpustack.validation.pd.effective import NIXL_DEVICE_ENV, suppressed_environment
from gpustack.utils.engine_sleep import (
    POOL_OBSTACLE_ACCELERATOR,
    UNSUPPORTED_MULTI_GPU,
    non_pool_sleep_obstacle,
    pool_sleep_obstacle,
    sleep_enabled,
    sleeps_in_pool,
)
from gpustack.worker import gpu_memory
from gpustack.worker.compile_cache import writable_by
from gpustack.worker.instance_watch import follow_model_instance, read_model_instance
from gpustack.worker.log_export import pod_log_labels
from gpustack.worker.workload_cleaner import pool_replica_labels
from gpustack.worker.pd_execution import read_model_for_instance
from gpustack.worker.port_reservations import _is_kubernetes_deployer
from gpustack.worker.pd_injection import (
    PDInjection,
    PDInjectionError,
    render_pd_injection,
)

logger = logging.getLogger(__name__)

# On a Pod: the only accelerators the operator may hand it.
REQUIRED_ACCELERATOR_ANNOTATION = "device.gpustack.ai/accelerator.required-id"
REQUIRED_ACCELERATOR_INDEX = "device.gpustack.ai/accelerator.required-index"

PD_CONFIGURATION_CHANGED_MESSAGE = (
    "Configuration changed; stop the deployment, wait for all instances to be "
    "removed, then start it to rebuild the whole group."
)

# Distinguishes "the caller said nothing" from "the caller said None". A
# managed router legitimately has no backend row of its own, and passing None
# has to mean that rather than falling back to this server's.
_INHERIT = object()
lock = threading.Lock()

DEFAULT_SHM_SIZE_GIB = 10.0
DEFAULT_SHM_SIZE_RAM_RATIO = 0.5


def _is_finite_number(value: object) -> bool:
    """Return True for finite int/float values, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_positive_shm_size_gib(raw: Optional[str]) -> Optional[float]:
    """Parse a positive finite GiB value that converts to at least one byte."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
    except (ValueError, TypeError):
        return None
    if math.isfinite(value) and value > 0 and int(value * BYTES_TO_GIB) > 0:
        return value
    return None


class ModelInstanceStateError(Exception):
    pass


def _parse_runtime_id(env: Dict[str, str], variable: str) -> Optional[int]:
    """The user or group ID a model's env asks its container to run as, if any."""
    value = env.get(variable)
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        logger.warning(f"Invalid {variable} value: {value}, ignoring")
        return None


def _in_container() -> bool:
    """Whether the worker itself runs in a container."""
    return "KUBERNETES_SERVICE_HOST" in os.environ or any(
        os.path.exists(marker) for marker in ("/.dockerenv", "/run/.containerenv")
    )


def _uses_builtin_nixl_device(model, instance) -> bool:
    mode = getattr(getattr(model, "disaggregation", None), "mode", None)
    return mode in (PDModeEnum.VLLM_NIXL, PDModeEnum.SGLANG_NIXL) and getattr(
        instance, "role", None
    ) in ("prefill", "decode")


def _pd_runner_image_spec(model, role: Optional[str]):
    spec = role_effective_model(model, role) if role else model
    if (
        role != RoleNameEnum.ROUTER
        or not spec.disaggregation
        or getattr(model, "_frozen_pd_mode", None) is not None
        or spec.image_name
        or (spec.backend_version or "").strip()
    ):
        return spec

    from gpustack.schemas.pd_modes import pd_model_backend_selection
    from gpustack.server.pd.mode_catalog import get_pd_mode

    mode = get_pd_mode(spec.disaggregation.mode.value)
    if mode and mode.router_variants:
        # Resolve the runner against the same version/image that selected
        # its command, including a fallback supplied by an engine role.
        version, image = pd_model_backend_selection(model)
        if version is not None:
            return spec.model_copy(
                update={"backend_version": version, "image_name": image}
            )
    return spec


def _normalize_param_format(
    tokens: List[str], target: ParameterFormatEnum
) -> List[str]:
    """
    Walk an argv-style token stream, regroup each ``--key [value...]`` cluster,
    and emit each cluster in ``target`` format. The key's leading dashes are
    preserved verbatim — ``-n`` / ``-ngl`` / ``-m`` are real llama.cpp short
    options and must not be coerced into ``--n`` / ``--ngl`` / ``--m``.

    Multi-value clusters (``--lora-modules v1 v2``) always stay in space form —
    ``--key=v1 --key=v2`` would change argparse semantics (the later value
    overwrites the earlier one), so equal form is unsafe to use for them.

    Stray positional tokens that do not follow a key (rare; only happens on
    malformed input) pass through verbatim — let the inference server reject
    them rather than guessing.
    """
    result: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not is_parameter_key(tok):
            result.append(tok)
            i += 1
            continue

        if "=" in tok:
            head_key, _, head_val = tok.partition("=")
            values = [head_val]
            i += 1
        else:
            head_key = tok
            values = []
            i += 1
            while i < n and not is_parameter_key(tokens[i]):
                values.append(tokens[i])
                i += 1

        if not values:
            result.append(head_key)
        elif len(values) == 1 and target == ParameterFormatEnum.EQUAL:
            result.append(f"{head_key}={values[0]}")
        elif len(values) == 1:
            result.extend([head_key, values[0]])
        else:
            result.append(head_key)
            result.extend(values)

    return result


# Reference: requirements for `usage.prompt_tokens_details.cached_tokens` to
# appear in OpenAI-compatible responses, per backend.
#
# Tracked in https://github.com/gpustack/gpustack/issues/5189.
#
# vLLM
# ----
#   - Prefix caching must be on. V1 enables it by default; V0 requires
#     `--enable-prefix-caching`. *User responsibility.*
#   - `--enable-prompt-tokens-details` is required to populate the field.
#     Broken in V1 prior to v0.9.0.1
#     (https://github.com/vllm-project/vllm/pull/18149).
#   - GPUStack auto-injects `--enable-prompt-tokens-details` for vLLM
#     >= 0.9.0.1. See `gpustack.worker.backends.vllm.get_cache_report_arguments`.
#
# SGLang
# ------
#   - RadixAttention prefix caching is on by default; no extra flag.
#   - `--enable-cache-report` is required to populate the field (since v0.3.4).
#   - GPUStack auto-injects `--enable-cache-report` for SGLang >= 0.3.4. See
#     `gpustack.worker.backends.sglang.get_cache_report_arguments`.
#
# Ascend MindIE
# -------------
#   - Prefix caching must be on. *User responsibility:* add
#     `--enable-prefix-caching` to the model's backend parameters. Conflicts
#     with `--rope-scaling` and `--data-parallel-size > 1` (validated by
#     `AscendMindIEParameters._validate`).
#   - Cache token details require MindIE >= 2.3.0, GPUStack does not auto-inject any cache-related flag for MindIE.


def _reporting_worker_id(server) -> Optional[int]:
    """Whose member entry a state report from this server owns.

    The constructor records the launch worker before anything that can raise,
    so a report still has an owner when resolving `worker` from the Server did
    not succeed.
    """
    launch_worker_id = getattr(server, "_launch_worker_id", None)
    if launch_worker_id is not None:
        return launch_worker_id
    worker = getattr(server, "_worker", None)
    return getattr(worker, "id", None)


class InferenceServer(ABC):
    _backend_family: Optional[str] = None
    _model_path: Optional[str] = None
    _draft_model_path: Optional[str] = None
    """
    The absolute path to the model files.
    This is set when the model instance state changes to STARTING.
    """

    _pretrained_config: Optional[PretrainedConfig] = None
    """The model configuration, if available."""
    _pretrained_config_initialized: bool = False
    """Whether pretrained config loading has been attempted."""

    _fallback_registry: Optional[str] = None
    """The fallback container registry to use if needed."""

    _runner_overrides: Optional[List[RunnerOverrideEntryPublic]] = None
    """The runner overrides this deploy resolved images against, fetched once."""

    _compile_cache_dirs: Tuple[str, ...] = ()
    """The persistent directory the engine keeps its compiled kernels in."""

    _native_sleep_enabled: bool = False
    """Whether the container is started with its sleep control."""

    _model_spec = None
    """The model as the server holds it, before the role's overrides are
    projected onto it. `self._model` is the projection and is what everything
    reads; this is only for the one path that writes the model back, which must
    not push a role's values up to the Model-level spec."""

    _pd_injection_cache: Optional[PDInjection] = None
    _pd_injection_resolved: bool = False
    """Rendered once per deploy: three seams read it (env, files, arguments)
    and rendering logs every unresolved placeholder, so doing it three times
    would triple the warnings for one fact."""

    @time_decorator
    def __init__(
        self,
        clientset: ClientSet,
        mi: ModelInstance,
        cfg: Config,
        worker_id: int,
        inference_backend: InferenceBackend,
        fallback_registry: Optional[str] = None,
    ):
        setup_logging(debug=cfg.debug)
        setup_runtime_logging()
        set_global_config(cfg)

        # The launch worker id is recorded before anything that can raise, so a
        # failure report still knows whose member entry it owns. `self._worker`
        # is resolved from the Server and may not be available yet.
        self._launch_worker_id = worker_id

        try:
            self._clientset = clientset
            self._model_instance = mi
            self._config = cfg
            self._fallback_registry = fallback_registry
            self._worker = self._clientset.workers.get(worker_id)
            if not self._worker:
                raise KeyError(f"Worker {worker_id} not found")

            self.inference_backend = inference_backend
            self.get_model()

            # A managed router's image and command come from the catalog and
            # its peers' live addresses, so they are materialised rather than
            # stored — the addresses change on every scale.
            #
            # Placed exactly here, between two things that both constrain it.
            # It must come after `inference_backend` is assigned, because
            # resolving the runner image reads it; doing this inside
            # `get_model()` left the image as the literal `{{runner_image}}`,
            # which Kubernetes rejected as an invalid reference. And it must
            # come before the fallback below, because what that fallback needs
            # in order to synthesise a custom backend — an image and a run
            # command — is precisely what this produces.
            self._model = self._apply_managed_router(self._model)

            if (
                not inference_backend
                and self._model.image_name
                and self._model.run_command
            ):
                # Any deployment that directly specifies an image and command is treated as a Custom backend.
                # A basic InferenceBackend object is created to prevent exceptions in subsequent workflows.
                self.inference_backend = InferenceBackend(
                    backend_name=BackendEnum.CUSTOM.value,
                    run_command=self._model.run_command,
                )
            if not self.inference_backend:
                raise KeyError(
                    f"Inference backend {self._model.backend} not specified or not found"
                )

            logger.info("Preparing model files...")

            self._until_model_instance_starting()

            if self._model_instance.worker_id == worker_id:
                try:
                    self._model_config_snapshot.injected_trust_remote_code = False
                    self._model_config_snapshot.launch_identity = (
                        ModelInstanceLaunchIdentity(
                            instance_id=self._model_instance.id,
                            worker_id=worker_id,
                            pid=os.getpid(),
                            restart_count=self._model_instance.restart_count or 0,
                        )
                    )
                    self._update_model_instance(
                        self._model_instance.id,
                        model_config_snapshot=self._model_config_snapshot,
                    )
                except Exception as e:
                    # Snapshot metadata is optional for serving. Exception text
                    # can contain configuration values, so log only its type.
                    logger.warning(
                        "Failed to persist model configuration snapshot for %s (%s); "
                        "continuing inference startup",
                        self._model_instance.name,
                        type(e).__name__,
                    )

            logger.info("Model files are ready.")
        except ModelInstanceStateError:
            sys.exit(1)
        except Exception as e:
            error_message = f"Failed to initialize: {e}"
            logger.error(error_message)
            try:
                # A follower owns only its own entry in `distributed_servers`.
                # Writing the shared instance row instead would fail the whole
                # group and name the wrong owner. The worker id comes from this
                # constructor's argument, which is set before anything above
                # can raise; `self._worker` is read from the Server and may not
                # be resolved yet.
                if mi.worker_id == worker_id:
                    patch_dict = {
                        "state_message": error_message,
                        "state": ModelInstanceStateEnum.ERROR,
                    }
                    self._update_model_instance(mi.id, **patch_dict)
                else:
                    self._update_subordinate_worker_error(error_message)
            except Exception as ue:
                logger.error(f"Failed to update model instance: {ue}")
            sys.exit(1)

    def _stop_when_starting(self, event: Event) -> bool:
        if event.type == EventType.DELETED:
            # Its data may be no more than the id.
            logger.info(
                "Model instance %s was deleted. Skipping provisioning.",
                self._model_instance.name,
            )
            raise ModelInstanceStateError()
        data = event.data
        launch = self._model_instance
        router = getattr(launch, 'role', None) == RoleNameEnum.ROUTER.value
        group = needs_recovery_launch_check(launch)
        if router or group:
            current = ModelInstance.model_validate(data)
            if (
                (current.restart_count or 0) != (launch.restart_count or 0)
                or (router and current.worker_id != launch.worker_id)
                or model_instance_legacy_stop(current) is not None
                or current.draining_since is not None
            ):
                raise ModelInstanceStateError()
            if group:
                policy = launch.distributed_servers.group_recovery
                if current.distributed_servers.group_recovery not in (None, policy):
                    raise ModelInstanceStateError()
                current.distributed_servers.group_recovery = policy
                data = current.model_dump()
        state = data["state"]
        if state == ModelInstanceStateEnum.ERROR:
            # Record the reason the wait stopped; the raised error carries no
            # message, so without this line the exit is unexplained in the log.
            logger.warning(
                "Model instance %s is ERROR while waiting for STARTING on worker %s: %s",
                self._model_instance.name,
                self._worker.id,
                data.get("state_message") or "no message",
            )
            raise ModelInstanceStateError()
        # The instance is already past STARTING, which it will not re-enter
        # without a new launch. While this process is alive the worker skips
        # state sync for the instance, so waiting here would block its recovery.
        # A follower may be relaunched under a running main worker, so the state
        # only speaks for the main worker's own launch.
        elif (
            state
            in (ModelInstanceStateEnum.RUNNING, ModelInstanceStateEnum.UNREACHABLE)
            and self._model_instance.worker_id == self._worker.id
        ):
            logger.info(
                f"Model instance {self._model_instance.name} is already {state}. "
                "Skipping provisioning."
            )
            raise ModelInstanceStateError()
        elif state == ModelInstanceStateEnum.STARTING:
            from gpustack.utils.pd_router_launch import standalone_router_model_files

            resolved_path = data["resolved_path"]
            if (
                not resolved_path
                and standalone_router_model_files(
                    getattr(self, "_model_spec", None), self._model_instance.role
                )
                != "none"
            ):
                raise ValueError(
                    "Model instance reached STARTING without a resolved model path"
                )
            self._model_path = (
                str(Path(resolved_path).absolute()) if resolved_path else None
            )
            if data["draft_model_resolved_path"]:
                self._draft_model_path = str(
                    Path(data["draft_model_resolved_path"]).absolute()
                )
            self._model_instance = ModelInstance.model_validate(data)
            return True

        return False

    @abstractmethod
    def start(self):
        pass

    def get_model(self):
        managed = get_model_instance_workloads(self._model_instance) is not None
        model = read_model_for_instance(
            self._clientset,
            self._model_instance,
            use_cache=not bool(self._model_instance.group_id or managed),
        )
        # The subprocess reads configuration independently of the manager;
        # an edit after its launch decision must not reach the container.
        if (
            self._model_instance.group_id
            and getattr(self._model_instance, "pd_revision_id", None) is None
            and getattr(model, "stale", None) is True
        ):
            raise RuntimeError(PD_CONFIGURATION_CHANGED_MESSAGE)
        # Keep the model as the server holds it, for the one path that writes
        # back: a projection must never be persisted, and a PUT built from one
        # would push a role's overrides up to the Model-level spec.
        self._model_spec = model
        definition = getattr(self, "inference_backend", None)
        # Apply the role's overrides before anything reads the model. This is
        # the only place the worker does it: everything below reads
        # `self._model.<field>` and knows nothing about roles. Projecting
        # first also means a role's own `backend_parameters` get the
        # `{data_dir}` substitution, which they would miss the other way
        # round.
        model = role_effective_model(model, self._model_instance.role)
        self._backend_family = backend_family_for_launch(
            model, definition, role=self._model_instance.role
        )
        if needs_recovery_launch_check(
            self._model_instance, self._model_spec, backend_family=self._backend_family
        ):
            policy = calculate_group_recovery_policy(
                self._model_instance, model, backend_family=self._backend_family
            )
            current = self._clientset.model_instances.get(
                id=self._model_instance.id, use_cache=False
            )
            if (current.restart_count or 0) != (
                self._model_instance.restart_count or 0
            ):
                raise ModelInstanceStateError()
            self._model_instance = ModelInstance.model_validate(current.model_dump())
            recorded = current.distributed_servers.recovery_backend
            if recorded is not None and recorded != independent_recovery_backend(
                current, self._model_spec, backend_family=self._backend_family
            ):
                raise RuntimeError(
                    "The backend family changed after placement. Restart the deployment to apply it."
                )
            if current.distributed_servers.group_recovery != policy:
                raise RuntimeError('Launch configuration differs from recovery policy')
        # Freeze user inputs before substitutions and command builders mutate
        # the effective model. Reports must describe this launch's inputs.
        self._model_config_snapshot = ModelConfigSnapshot.model_validate(
            model, from_attributes=True
        ).model_copy(deep=True)
        data_dir = self._config.data_dir
        for i, param in enumerate(model.backend_parameters or []):
            model.backend_parameters[i] = param.replace("{data_dir}", data_dir)

        self._model = model
        _warn_removed_model_env(model)

    def _until_model_instance_starting(self):
        """Wait until the Server says the replica may start."""
        try:
            follow_model_instance(
                self._clientset,
                self._model_instance.id,
                self._model_instance.name,
                self._stop_when_starting,
            )
        except NotFoundException:
            logger.info(
                "Model instance %s was deleted. Skipping provisioning.",
                self._model_instance.name,
            )
            raise ModelInstanceStateError() from None

    def _update_model_instance(self, id: int, **kwargs):
        if requires_group_recovery(
            self._model_instance,
            getattr(self, '_model', None),
            backend_family=self._backend_family,
        ):
            return self._clientset.model_instances.report_workloads(
                id=id,
                report=build_member_state_report(
                    self._model_instance, _reporting_worker_id(self), **kwargs
                ),
            )
        mi_public = self._clientset.model_instances.get(id=id)
        if get_model_instance_workloads(mi_public) is not None:
            current = self._clientset.model_instances.get(id=id, use_cache=False)
            if (current.restart_count or 0) != (
                self._model_instance.restart_count or 0
            ):
                raise RuntimeError("Instance generation changed during preparation")
            return self._clientset.model_instances.report_workloads(
                id=id,
                report=managed_instance_update(current, **kwargs),
            )

        mi = ModelInstanceUpdate(**mi_public.model_dump())
        if getattr(self._model_instance, 'role', None) == RoleNameEnum.ROUTER.value:
            mi.restart_count = self._model_instance.restart_count or 0
        for key, value in kwargs.items():
            setattr(mi, key, value)

        self._clientset.model_instances.update(id=id, model_update=mi)

    def _handle_error(self, error: Exception):
        """
        Handle errors during backend server startup in a unified way.
        Updates model instance state and re-raises the original error.
        """
        cause = getattr(error, "__cause__", None)
        cause_text = f": {cause}" if cause else ""
        error_message = f"Failed to run {self._model.backend}: {error}{cause_text}"

        try:
            is_main_worker = self._model_instance.worker_id == self._worker.id
            if is_main_worker:
                patch_dict = {
                    "state_message": error_message,
                    "state": ModelInstanceStateEnum.ERROR,
                }
                self._update_model_instance(self._model_instance.id, **patch_dict)
            else:
                # For subordinate workers, update sw.state instead of mi.state
                # to avoid race conditions with the main worker's state management.
                self._update_subordinate_worker_error(error_message)
        except Exception as ue:
            logger.error(f"Failed to update model instance: {ue}")

        raise error

    def _update_subordinate_worker_error(self, error_message: str):
        """
        Update the subordinate worker's state to ERROR.
        Fetches the latest model instance to get the current subordinate worker state,
        then updates only this worker's entry.
        """
        if get_model_instance_workloads(
            self._model_instance
        ) is not None or requires_group_recovery(
            self._model_instance,
            getattr(self, '_model', None),
            backend_family=self._backend_family,
        ):
            return self._update_model_instance(
                self._model_instance.id,
                state=ModelInstanceStateEnum.ERROR,
                state_message=error_message,
            )
        mi_public = self._clientset.model_instances.get(id=self._model_instance.id)
        mi = ModelInstanceUpdate(**mi_public.model_dump())
        sw_pos = next(
            (
                i
                for i, sw in enumerate(mi.distributed_servers.subordinate_workers)
                if sw.worker_id == _reporting_worker_id(self)
            ),
        )
        mi.distributed_servers.subordinate_workers[sw_pos].state = (
            ModelInstanceStateEnum.ERROR
        )
        mi.distributed_servers.subordinate_workers[sw_pos].state_message = error_message
        self._clientset.model_instances.update(
            id=self._model_instance.id, model_update=mi
        )

    def _get_deployment_metadata(self) -> ModelInstanceDeploymentMetadata:
        """
        Get the deployment metadata for the model instance.

        Returns:
            The deployment metadata.

        Raises:
            RuntimeError:
                If the model instance is not handling by the current worker.
        """
        deployment_metadata = self._model_instance.get_deployment_metadata(
            self._worker.id
        )
        if not deployment_metadata:
            raise RuntimeError(
                "Failed to get deployment metadata: model instance is not handling by the current worker"
            )
        return deployment_metadata

    def _get_pretrained_config(self) -> Optional[PretrainedConfig]:
        """
        Get the pretrained model configuration, if available.

        Returns:
            The pretrained model configuration object, or None if not available.
        """
        if self._pretrained_config_initialized:
            return self._pretrained_config

        config_load_error: Optional[Exception] = None
        try:
            pretrained_config = get_pretrained_config(self._model)
            if isinstance(pretrained_config, dict):
                # Ensure we have a PretrainedConfig object, not a dict, for consistency.
                pretrained_config = safe_pretrained_config_from_dict(pretrained_config)

            self._pretrained_config = pretrained_config
            self._pretrained_config_initialized = True

            return pretrained_config
        except Exception as e:
            logger.debug(
                f"Failed to read model configuration metadata, falling back to local config.json. Error: {e}"
            )
            config_load_error = e

        try:
            fallback_config = self._load_pretrained_config_from_local_config_json()
            self._pretrained_config = fallback_config
            self._pretrained_config_initialized = True
            return fallback_config
        except Exception as e:
            raise RuntimeError(
                "Failed to load pretrained config. "
                f"Configuration metadata error: {config_load_error}. "
                f"Local config.json fallback error: {e}."
            ) from e

    def _load_pretrained_config_from_local_config_json(
        self,
    ) -> Optional[PretrainedConfig]:
        """
        Load PretrainedConfig from local config.json under resolved model path.
        """
        if not self._model_path:
            return None

        config_path = os.path.join(self._model_path, "config.json")
        if not os.path.isfile(config_path):
            return None

        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        if isinstance(config_dict, dict):
            return safe_pretrained_config_from_dict(config_dict)

        return None

    def _derive_max_model_len(self, default: Optional[int] = None) -> Optional[int]:
        """
        Derive max model length from model config.
        Returns default value if unavailable.

        Args:
            default:
                The default max model length to return if unable to derive from config.

        Returns:
            The derived max model length, or the default value if derivation fails.
        """
        try:
            pretrained_config = self._get_pretrained_config()
            pretrained_or_hf_text_config = get_hf_text_config(pretrained_config)
            return get_max_model_len(
                pretrained_or_hf_text_config, fallback_config=pretrained_config
            )
        except Exception as e:
            logger.warning(
                f"Failed to derive max model length: {e}, continuing with default"
            )

        return default

    def _get_model_architecture(self) -> List[str]:
        """
        Get model architecture from model config.

        Returns:
            A list of model architecture strings.
        """
        try:
            pretrained_config = self._get_pretrained_config()
            if pretrained_config and hasattr(pretrained_config, "architectures"):
                return pretrained_config.architectures
        except Exception as e:
            logger.warning(
                f"Failed to derive model architecture: {e}, continuing with empty list"
            )

        return []

    def _template_variables(self, **overrides) -> Dict[str, object]:
        """The `{{name}}` values this instance can resolve.

        One builder for both rendering paths — the run command and the env
        values — so the two cannot drift into resolving different things.

        Every source is read tolerantly, on purpose. Rendering enriches an env
        value; it must not gain the power to end a start. A source that isn't
        resolvable yet — the device list before scheduling, the instance on a
        caller that only set the model — should leave its placeholder
        unresolved and logged, which is a diagnosable outcome, rather than
        raise from underneath `_get_configured_env`.
        """
        try:
            gpu_indexes = sorted(d.index for d in self._get_selected_gpu_devices())
        except Exception:
            gpu_indexes = None

        instance = getattr(self, "_model_instance", None)
        worker = getattr(self, "_worker", None)

        variables = deployment_variables(
            model_path=self._model_path,
            port=getattr(instance, "port", None),
            worker_ip=getattr(worker, "ip", None),
            model_name=getattr(instance, "model_name", None),
            gpu_count=len(gpu_indexes) if gpu_indexes is not None else None,
            gpu_ids=gpu_indexes,
            role=getattr(instance, "role", None),
            group_id=getattr(instance, "group_id", None),
        )
        if getattr(getattr(self, "_model_spec", None), "_frozen_pd_mode", None):
            for name, band in (getattr(instance, "named_ports", None) or {}).items():
                variables[f"ports.{name}"] = band.base
                variables[f"ports.{name}.count"] = band.count
        variables.update(overrides)
        return variables

    def _pd_injection(
        self, *, dp_rank: Optional[int] = None, port: Optional[int] = None
    ) -> Optional[PDInjection]:
        """What this instance's PD role adds to its launch, or None when the
        deployment is not disaggregated — in which case every seam below falls
        through to the path it takes today, byte for byte.

        The *unprojected* model is what goes in. A projection has already
        pushed this role's overrides up to the Model level, so a cross-role
        reference read off one — `{{roles.decode.tensor_parallel_size}}` while
        prefill is starting — would resolve decode's inherited parameters
        against prefill's values and produce a wrong number instead of a
        failure. The injector re-derives the running role's own effective
        values itself.
        """
        model = self._model_spec or getattr(self, "_model", None)
        instance = getattr(self, "_model_instance", None)
        uses_nixl = _uses_builtin_nixl_device(model, instance)
        uses_nixl_device = uses_nixl
        frozen = getattr(model, "_frozen_pd_mode", None)
        if uses_nixl_device and frozen is not None and frozen.name == "vllm-nixl":
            settings = frozen.role(instance.role)
            uses_nixl_device = bool(settings and NIXL_DEVICE_ENV in settings.env)
        if uses_nixl_device:
            from gpustack.schemas.models import find_role

            if NIXL_DEVICE_ENV in suppressed_environment(
                find_role(model, instance.role)
            ):
                uses_nixl_device = False
        # A managed NIXL endpoint can reference its own port in the device template.
        cacheable = dp_rank is None and (port is None or not uses_nixl)
        if cacheable and self._pd_injection_resolved:
            return self._pd_injection_cache

        # Cheap pre-check on the same conditions the injector returns None
        # for, so a non-PD deploy does not pay for the PD context (an image
        # resolution among other things).
        if getattr(model, "disaggregation", None) is None or not getattr(
            instance, "role", None
        ):
            self._pd_injection_resolved = True
            return None

        variables = self._template_variables(**self._pd_template_variables())
        if dp_rank is not None:
            variables.update(dp_rank=dp_rank, port=port)
        elif uses_nixl and port is not None:
            variables["port"] = port
        if uses_nixl_device and "net_device" not in variables:
            net_device = self._resolve_nixl_device(variables)
            if net_device:
                variables["net_device"] = net_device

        # Marked resolved only once it is: a refused injection raises, and
        # caching "nothing to inject" for the seams that come after would turn
        # that hard failure into the silent aggregated start it exists to stop.
        injection = render_pd_injection(
            model,
            instance,
            variables,
            dp_rank=dp_rank,
            backend_family=self._backend_family,
        )
        if cacheable:
            self._pd_injection_cache = injection
            self._pd_injection_resolved = True
        return injection

    def _apply_managed_router(self, model):
        """Materialise this instance's role if it is a router the catalog
        assembles. A no-op for every other role and every non-PD deployment.

        Peers are read from the instance's own generation, which is what makes
        a cross-generation router impossible rather than unlikely: the
        `group_id` filter cannot resolve a member of another generation even
        if one is running beside it.
        """
        from gpustack.worker.pd_router import (
            RouterPeersUnavailable,
            apply_managed_router,
            group_peer_addresses,
            is_managed_router,
            static_hybrid_router_variables,
        )

        from gpustack.utils.pd_router_command import (
            is_router_command_template,
            router_command_management,
        )

        source_model = getattr(self, "_model_spec", None) or model
        from gpustack.utils.pd_router_launch import resolve_router_launch

        launch = resolve_router_launch(source_model)
        declared_command = launch.command
        instance = self._model_instance
        if not is_managed_router(source_model, instance.role):
            if instance.role == 'router' and getattr(
                source_model, 'disaggregation', None
            ):
                raise ValueError("Router requires a command from its role or PD recipe")
            return model
        self._router_launch = launch

        siblings = self._clientset.model_instances.list(
            params={"model_id": instance.model_id}
        )
        members = getattr(siblings, "items", siblings) or []
        worker_ips = {}
        for worker_id in sorted(
            {owner_id for member in members for owner_id in member_worker_ids(member)}
        ):
            try:
                worker = self._clientset.workers.get(id=worker_id)
                if worker and worker.ip:
                    worker_ips[worker_id] = worker.ip
            except Exception as e:
                logger.warning(
                    f"Failed to resolve worker {worker_id} "
                    f"while rendering the router: {e}"
                )

        peers = group_peer_addresses(members, instance.group_id, worker_ips)
        from gpustack.schemas.pd_modes import PDPeerStyleEnum
        from gpustack.server.pd.mode_catalog import pd_mode_for_model

        mode = pd_mode_for_model(source_model)
        requires_sglang_events = bool(
            mode and mode.router and mode.router.sglang_kv_events
        )
        if (
            not declared_command
            and mode
            and mode.router
            and mode.router.peers
            and mode.router.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS
        ):
            from gpustack.worker.sglang_pd_router import (
                SGLangPeerNotReady,
                validate_sglang_peer_readiness,
            )

            try:
                validate_sglang_peer_readiness(
                    peers, require_kv_events=requires_sglang_events
                )
            except SGLangPeerNotReady as exc:
                raise RouterPeersUnavailable(str(exc)) from exc
        from gpustack.schemas.models import find_role
        from gpustack.validation.pd.effective import overridden_parameters

        prefill_arguments = overridden_parameters(find_role(source_model, "prefill"))
        router_arguments = overridden_parameters(find_role(source_model, "router"))
        if (
            mode
            and mode.router
            and mode.router.peers
            and "--ec-transfer-config" not in prefill_arguments
            and "--epd-config" not in router_arguments
            and any(
                argument.flag == "--epd-config"
                for argument in mode.router.peers.json_args
            )
        ):
            from gpustack.worker.epd_readiness import require_prefill_ec_ready

            require_prefill_ec_ready(peers)
        variables = self._template_variables(**self._pd_template_variables())
        if not launch.command:
            variables.update(
                static_hybrid_router_variables(
                    getattr(self, "_model_spec", None) or model,
                    members,
                    instance.group_id,
                )
            )
        # A router's own named bands. The engine roles get these from the
        # injector, which builds its own context; the router does not go
        # through the injector at all, so without this its
        # `--prometheus-port {{ports.prometheus}}` reached the container
        # verbatim — the band was allocated and declared as a host port, and
        # the process was told to bind a string.
        for name, band in (instance.named_ports or {}).items():
            variables[f"ports.{name}"] = band.base
            variables[f"ports.{name}.count"] = band.count
        rendered = apply_managed_router(
            model,
            instance.role,
            peers=peers,
            variables=variables,
        )
        _refuse_unrendered_router(
            rendered,
            instance,
            command_rendered=is_router_command_template(declared_command),
            allow_sglang_tokenizer=requires_sglang_events,
        )
        from gpustack.utils.pd_router_membership import (
            router_peer_snapshot,
            startup_router_tracks_encoder,
        )

        if (
            router_command_management(
                declared_command, env=getattr(rendered, "env", None)
            )
            != "manual"
        ):
            self._update_model_instance(
                instance.id,
                router_peer_snapshot=router_peer_snapshot(
                    members,
                    instance.group_id,
                    worker_ips,
                    include_encoder=startup_router_tracks_encoder(
                        mode, declared_command
                    ),
                ),
            )
        # Router launch settings come from its selected backend or recipe;
        # their parameters replace inherited engine arguments.
        self._model_config_snapshot = ModelConfigSnapshot.model_validate(
            rendered, from_attributes=True
        ).model_copy(deep=True)
        return rendered

    def _net_device_plane(self):
        """Which plane this deployment's `{{net_device}}` rides, read off the
        recipe.

        The judgement is the catalog's (`PDMode.net_device_plane`), not this
        layer's: `{{net_device}}` lands on `UCX_NET_DEVICES` in one recipe and
        on `HCCL_SOCKET_IFNAME` in another, and only the recipe knows which.
        Deciding it here by mode name would be an if-else the next Ascend-family
        recipe silently falls off.

        Every failure to answer degrades to `data`, the stricter plane: an
        unreadable catalog then costs an operator one `kv_transfer_ifname` on a
        multi-NIC host, where the reverse default would put KV bytes on the
        management NIC without saying so.
        """
        from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum

        try:
            from gpustack.server.pd.mode_catalog import get_pd_mode

            model = self._model_spec or getattr(self, "_model", None)
            disaggregation = getattr(model, "disaggregation", None)
            mode_name = getattr(disaggregation, "mode", None)
            mode_name = getattr(mode_name, "value", mode_name)
            mode = get_pd_mode(str(mode_name)) if mode_name else None
            if mode is not None:
                return mode.net_device_plane
        except Exception as e:
            logger.warning(
                f"Failed to read the PD recipe's network-device plane ({e}); "
                "treating it as the data plane."
            )
        return PDNetDevicePlaneEnum.DATA

    @cached_property
    def _launch_kv_transfer_ifname(self) -> Optional[str]:
        """Read the Worker settings when this backend first renders its launch."""
        from gpustack.worker.net_device import resolve_kv_transfer_ifname

        worker_id = self._worker.id
        error_message = f"Cannot read KV transfer settings for worker {worker_id}."
        try:
            worker = self._clientset.workers.get(worker_id, use_cache=False)
        except Exception as e:
            raise PDInjectionError(error_message) from e
        if worker is None:
            raise PDInjectionError(error_message)
        return resolve_kv_transfer_ifname(worker, self._config)

    def _resolve_nixl_device(self, variables: Dict[str, object]) -> Optional[str]:
        """Resolve the effective role's device for a built-in NIXL launch."""
        model_env = self._model.env or {}
        configured = model_env.get("UCX_NET_DEVICES")
        if configured is None or configured.strip() in ("", "{{net_device}}"):
            device = self._launch_kv_transfer_ifname
        else:
            device = render(configured, variables, context="env UCX_NET_DEVICES")
        return (
            ",".join(entry.strip() for entry in device.split(",")) if device else None
        )

    def _pd_template_variables(self) -> Dict[str, object]:
        """Collect the runner image and the interface for other PD recipes.

        Built-in NIXL engine roles resolve their device in `_pd_injection`
        using the complete launch context.
        """
        variables: Dict[str, object] = {}

        net_device = None
        try:
            # Imported where it is used: only a PD member ever needs a
            # `{{net_device}}` value, and every other backend start on this
            # worker should be unaffected by whether this module resolves.
            from gpustack.worker.net_device import derive_net_device

            model = self._model_spec or getattr(self, "_model", None)
            instance = getattr(self, "_model_instance", None)
            if not _uses_builtin_nixl_device(model, instance):
                net_device = derive_net_device(
                    self._worker, self._config, self._net_device_plane()
                )
        except PDInjectionError:
            raise
        except Exception as e:
            # Named for the placeholder rather than for what rides it. The
            # plane is the mode's to declare: on a `control` recipe the NIC
            # this resolves carries the handshake only, and the KV bytes go
            # over the cards' own RoCE ports, which the host stack never
            # sees. Calling it the KV NIC there names the one thing it is not.
            logger.warning(f"Failed to derive the {{net_device}} interface: {e}")
        if net_device:
            variables["net_device"] = net_device

        try:
            # Resolve the selected backend before the router's executor is
            # projected to Custom. The role may select its own runner version;
            # an inherited role continues to use the deployment's selection.
            spec = self._model_spec or self._model
            instance = getattr(self, "_model_instance", None)
            spec = _pd_runner_image_spec(spec, getattr(instance, "role", None))
            runner_image, _ = self._resolve_image(
                backend=get_backend(spec),
                spec=spec,
                inference_backend=self._engine_inference_backend(spec),
            )
            if runner_image:
                variables["runner_image"] = runner_image
        except Exception as e:
            # Warning, not debug. A router's image in the catalog is
            # `{{runner_image}}` and nothing else can supply it, so losing this
            # value does not degrade the launch — it sends the literal
            # placeholder to the container runtime, which rejects it as an
            # invalid reference several layers from anything that names the
            # cause.
            logger.warning(f"Failed to resolve the runner image for templating: {e}")

        return variables

    def _engine_inference_backend(self, spec) -> Optional[InferenceBackend]:
        """Resolve the selected image backend in the deployment owner's scope.

        An independent Router may already carry this row. An inheriting Router
        needs the parent backend's row to resolve its image, even though its
        executor is Custom and its command comes from the PD recipe.
        """
        name = get_backend(spec)
        if self.inference_backend and self.inference_backend.backend_name == name:
            return self.inference_backend

        # Built here rather than passed down: the row is needed by one role of
        # one deployment shape, and threading it through the fork boundary
        # would put it in every backend's constructor.
        from gpustack.worker.inference_backend_manager import InferenceBackendManager

        return InferenceBackendManager(self._clientset).get_backend_by_name(
            name, getattr(spec, "owner_principal_id", None)
        )

    def _pd_arguments(self) -> List[str]:
        """The PD role's engine arguments, or an empty list."""
        injection = self._pd_injection()
        return list(injection.args) if injection else []

    def _parameter_format(self) -> Optional[ParameterFormatEnum]:
        """The shape this backend wants `--key value` clusters written in."""
        if not self.inference_backend:
            return None
        return getattr(self.inference_backend, "parameter_format", None)

    def _model_env_for_launch(self, injection: Optional[PDInjection]) -> Dict[str, str]:
        """Apply deployment environment overrides and keep resolved NIXL values."""
        env = {**self._family_backend_env(), **(self._model.env or {})}
        model = getattr(self, "_model_spec", None) or self._model
        if injection and _uses_builtin_nixl_device(model, self._model_instance):
            managed = {NIXL_DEVICE_ENV}
            if overridden := managed & env.keys() & injection.env.keys():
                env = {
                    key: value for key, value in env.items() if key not in overridden
                }
        return env

    def _set_engine_trace_headers(self, env: Dict[str, str]) -> None:
        if self._config._local_trace_proxy_endpoint:
            configure_engine_trace_proxy_env(
                env,
                self._clientset.headers,
                self._model_instance.model_id,
                self._model_instance.id,
            )

    def _engine_trace_endpoint(self) -> Optional[str]:
        # A PD role may replace its environment. Read the deployment's intent
        # before role projection so every managed engine and Router honors it.
        deployment = self._model_spec or self._model
        disabled = (deployment.env or {}).get("GPUSTACK_DISABLE_ENGINE_TRACING", "")
        if disabled.strip().lower() in {"1", "true"}:
            return None

        config = self._config
        endpoint = config.effective_trace_otlp_endpoint
        if (
            endpoint
            and not config._local_trace_proxy_endpoint
            and config.get_trace_tls_dir()
        ):
            logger.warning(
                "Skipping automatic engine tracing for instance %s because the "
                "collector requires TLS and no local OTLP trace proxy endpoint is "
                "available. Restart the instance after the proxy recovers to enable "
                "automatic engine tracing.",
                self._model_instance.name,
            )
            return None
        return endpoint

    def _uses_backend_family(self) -> bool:
        """Check whether this engine is using an independent backend definition."""
        name = getattr(self._model, "backend", None)
        if frozen_backend_family(self._model):
            return True
        definition = getattr(self, "inference_backend", None)
        return bool(
            getattr(definition, "backend_family", None)
            and definition.backend_name == name
        )

    def _family_backend_env(self) -> Dict[str, str]:
        # A bound plan has already applied version defaults and role suppressions.
        if getattr(getattr(self, "_model_spec", None), "_frozen_pd_mode", None):
            return {}
        if not self._uses_backend_family():
            return {}
        definition = self.inference_backend
        version = definition.resolve_target_version(self._model.backend_version)
        return definition.get_backend_env(version)

    def _get_configured_env(self, **kwargs) -> Dict[str, str]:
        """
        Get the environment variables for the model instance.
        Merge the model's env with the system env.
        If there are conflicts, the model's env takes precedence.

        Returns:
            A dictionary of environment variables for the model instance.
        """

        env = {}
        if not runtime_envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT:
            env = filter_env_vars(os.environ)
        # What the launch was given, kept so the variables it adds itself can
        # be told apart and reported (`_record_injected_env`).
        self._inherited_launch_env = dict(env)

        pd_injection = self._pd_injection()
        model_env = self._model_env_for_launch(pd_injection)
        if pd_injection and pd_injection.env:
            # Before the model's own env, so a deliberate per-model or
            # per-role override still wins — but never silently: a shadowed
            # side-channel host is a wrong address the group hands its peers,
            # not a setting that fails to apply.
            shadowed = sorted(set(pd_injection.env) & set(model_env))
            if shadowed:
                logger.warning(
                    "The model's env overrides PD connection variables: "
                    f"{', '.join(shadowed)}. The overriding values are what the "
                    "engine advertises to its peers."
                )
            env.update(pd_injection.env)

        variables = None
        rendered = {}
        if model_env:
            # Render the *values*. This is the point of gpustack.utils.template
            # existing at all: `replace_command_param` is gated on a version
            # config that has a run_command and no built_in_frameworks, so no
            # built-in backend reaches it, and without this call a connector
            # variable would reach the engine verbatim (`ZMQError: No such
            # device (addr='tcp://{{worker_ip}}:5600')`).
            variables = self._template_variables()
            if pd_injection:
                variables.update(pd_injection.variables)
            rendered = render_values(model_env, variables)
            env.update(rendered)
        self._configured_launch_env = self._configured_env_as_rendered(
            rendered, variables, pd_injection
        )

        # Skip the container toolkit's NVIDIA_REQUIRE_CUDA check so a newer-minor
        # image starts on an older host driver. setdefault keeps user overrides.
        if self._should_disable_cuda_compat():
            env.setdefault("NVIDIA_DISABLE_REQUIRE", "1")

        return env

    def _configured_env_as_rendered(
        self,
        rendered: Dict[str, str],
        variables: Optional[Dict[str, object]],
        pd_injection: Optional[PDInjection],
    ) -> Dict[str, str]:
        """
        The user's own variables with their values as rendered for this launch.

        The launch renders `model_env`, which leaves out the variables a
        built-in connector resolves itself (`_model_env_for_launch`); those are
        rendered here on their own, so the record still knows the user set them.
        Only the launch record reads the result, so a value that fails to render
        is kept as written rather than failing the launch.

        Args:
            rendered: The launch's rendered `model_env`.
            variables: The template variables it was rendered with, if any.
            pd_injection: This member's PD injection, for its variables.

        Returns:
            The user's variables and their rendered values.
        """
        configured = self._model.env or {}
        result = {key: rendered[key] for key in configured if key in rendered}
        unrendered = {
            key: value for key, value in configured.items() if key not in rendered
        }
        if unrendered:
            try:
                if variables is None:
                    variables = self._template_variables()
                    if pd_injection:
                        variables.update(pd_injection.variables)
                result.update(render_values(unrendered, variables) or {})
            except Exception:
                result.update(unrendered)
        return result

    def _set_cache_env(self, env: Dict[str, str], variable: str, subdirectory: str):
        """
        Point a backend's cache-root variable at a persistent directory under
        gpustack's data dir so compiled kernel caches survive container restarts.

        A mirrored deployment shows the container that directory, because
        gpustack-runtime replicates the worker's data-dir mount onto it.
        Otherwise `_get_configured_mounts` has to mount it.

        An engine that cannot write to its cache root does not start, so it is
        left to its own default wherever the directory is not usable.
        """
        if variable in env:
            return
        if variable in os.environ:
            # Set on the worker itself, for all of its engines.
            env[variable] = os.environ[variable]
            return
        root = getattr(getattr(self, "_config", None), "cache_dir", None)
        if not root:
            return
        cache_dir = os.path.join(root, subdirectory)
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError as e:
            logger.warning(
                f"Failed to create cache dir {cache_dir}: {e}. "
                f"{variable} will not be set and caches will not be persisted."
            )
            return
        uid = _parse_runtime_id(env, "GPUSTACK_MODEL_RUNTIME_UID")
        gid = _parse_runtime_id(env, "GPUSTACK_MODEL_RUNTIME_GID")
        if not writable_by(cache_dir, uid, gid):
            logger.warning(
                f"Cache dir {cache_dir} is not writable for the inference engine. "
                f"{variable} will not be set and caches will not be persisted."
            )
            return
        env[variable] = cache_dir
        if cache_dir not in self._compile_cache_dirs:
            self._compile_cache_dirs += (cache_dir,)

    def _set_distributed_env(self, env: Dict[str, str]):
        """
        Set up common network interface environment variables for distributed execution.
        """
        if is_ascend(self._get_selected_gpu_devices()):
            # See https://vllm-ascend.readthedocs.io/en/latest/tutorials/multi-node_dsv3.2.html.
            if "HCCL_SOCKET_IFNAME" not in env:
                if self._worker.ip:
                    env.setdefault("HCCL_IF_IP", self._worker.ip)
                if self._worker.ifname:
                    env["HCCL_SOCKET_IFNAME"] = f"={self._worker.ifname}"
                    env.setdefault("GLOO_SOCKET_IFNAME", self._worker.ifname)
                    env.setdefault("TP_SOCKET_IFNAME", self._worker.ifname)
            return

        if "NCCL_SOCKET_IFNAME" not in env and self._worker.ifname:
            env["NCCL_SOCKET_IFNAME"] = f"={self._worker.ifname}"
            env.setdefault("GLOO_SOCKET_IFNAME", self._worker.ifname)

    def _set_ascend_env(self, env: Dict[str, str]):
        """
        Set up environment variables for Ascend devices.
        """

        for variable, subdirectory in (
            ("TRITON_CACHE_DIR", "triton"),
            ("ASCEND_CACHE_PATH", "ascend"),
            ("TORCHAIR_CACHE_HOME", "torchair"),
        ):
            self._set_cache_env(env, variable, subdirectory)

        # -- Optimize Pytorch NPU operations delivery performance.
        env.setdefault("TASK_QUEUE_ENABLE", "1")
        # -- Enable NUMA coarse-grained binding.
        env.setdefault("CPU_AFFINITY_CONF", "1")
        # -- Reuse memory in multi-streams.
        env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        # -- Increase HCCL connection timeout to avoid issues in large clusters.
        env.setdefault("HCCL_CONNECT_TIMEOUT", "7200")
        # -- Enable RDMA PCIe direct post with no strict mode for better performance.
        env.setdefault("HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT", "TRUE")
        selected_devices = self._get_selected_gpu_devices()
        if not is_ascend_310p(selected_devices):
            # -- Disable HCCL execution timeout for better stability.
            env.setdefault("HCCL_EXEC_TIMEOUT", "0")
            if not is_ascend_a5(selected_devices):
                # -- Schedule communication by AI Vector directly with ROCE
                # instead of AI CPU.
                env.setdefault("HCCL_OP_EXPANSION_MODE", "AIV")

    def _get_selected_gpu_devices(self) -> GPUDevicesStatus:
        """
        Get the GPU devices assigned to the model instance.

        Returns:
            A list of GPU device information assigned to the model instance.
        """
        cached = getattr(self, "_selected_gpu_devices_cache", None)
        if cached is not None:
            return cached
        minstance = self._model_instance
        dservers = minstance.distributed_servers
        gpu_type = None
        if (
            dservers
            and dservers.subordinate_workers
            and minstance.worker_id != self._worker.id
        ):
            subworker = next(
                (
                    w
                    for w in dservers.subordinate_workers
                    if w.worker_id == self._worker.id
                ),
                None,
            )
            gpu_indexes = sorted(subworker.gpu_indexes or [])
            gpu_type = subworker.gpu_type
        else:
            gpu_indexes = sorted(self._model_instance.gpu_indexes or [])
            gpu_type = self._model_instance.gpu_type

        gpu_devices: GPUDevicesStatus = []
        if gpu_indexes and self._worker.status.gpu_devices:
            for index in gpu_indexes:
                gpu_device = next(
                    (
                        d
                        for d in self._worker.status.gpu_devices
                        if d.index == index and (gpu_type is None or d.type == gpu_type)
                    ),
                    None,
                )
                if gpu_device:
                    gpu_devices.append(gpu_device)
        self._selected_gpu_devices_cache = gpu_devices
        return gpu_devices

    def _get_device_info(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Get the device information for the serving.
        If not found, retrieve from the first device of the worker.

        Returns:
            A tuple of (type, runtime_version, arch_family).
        """
        gpu_devices = self._get_selected_gpu_devices()
        if gpu_devices:
            gpu_device = gpu_devices[0]
            return (
                gpu_device.type,
                gpu_device.runtime_version,
                gpu_device.arch_family,
            )
        elif self._worker.status.gpu_devices:
            gpu_device = self._worker.status.gpu_devices[0]
            return (
                gpu_device.type,
                gpu_device.runtime_version,
                gpu_device.arch_family,
            )
        return None, None, None

    def _host_ipc_enabled(self) -> bool:
        """Whether the workload joins the host IPC namespace. Only a
        deployment attached to a shared cache service needs it — the
        CUDA-IPC zero-copy transfer path imports KV buffers across the
        engine and cache containers — so it follows the attachment; a
        ``GPUSTACK_HOST_IPC`` env (per-model, or global on the worker)
        overrides the derivation either way. Everything else keeps its
        private /dev/shm: Docker ignores shm_size under host IPC, and
        Kubernetes PodSecurity baseline rejects hostIPC pods."""
        model_env = self._model.env or {}
        if envs.HOST_IPC_ENV in model_env:
            return to_bool(model_env[envs.HOST_IPC_ENV])
        if envs.HOST_IPC is not None:
            return to_bool(envs.HOST_IPC)
        cache_config = getattr(self._model_instance, "cache_config", None)
        derived = bool(cache_config and cache_config.injected)
        if derived:
            self._warn_host_ipc_trade_off()
        return derived

    def _warn_host_ipc_trade_off(self) -> None:
        """Say out loud that a disaggregated member with a shared cache is a
        choice, not a default.

        The two want opposite things and only one can be had. A shared cache
        wants the host IPC namespace, because that is what lets the engine and
        the cache container pass KV buffers by CUDA-IPC handle instead of
        copying. A KV connector wants a private /dev/shm, and joining the host
        namespace replaces the container's with the host's — which drops the
        `shm_size` the workload was given.

        Neither is wrong, and both run, so this does not refuse: measured, the
        connector's actual /dev/shm use was two orders of magnitude under the
        allotment, so the lost guarantee is a risk rather than a failure. What
        would be wrong is deciding it silently, because the person who cares
        about the answer cannot see that the question was asked. Both
        directions are reachable per model with GPUSTACK_HOST_IPC.
        """
        if getattr(self, "_host_ipc_trade_off_warned", False):
            return
        instance = getattr(self, "_model_instance", None)
        model = self._model_spec or getattr(self, "_model", None)
        if not getattr(instance, "role", None) or not getattr(
            model, "disaggregation", None
        ):
            return
        self._host_ipc_trade_off_warned = True
        logger.warning(
            "Role '%s' of %s attaches a shared KV cache, so its workload joins "
            "the host IPC namespace for the cache's zero-copy path — which "
            "replaces its private /dev/shm with the host's and drops the "
            "shm_size it was allocated. The KV connector uses /dev/shm too. "
            "Set %s=false in the model's env to keep the private /dev/shm "
            "instead, at the cost of the cache falling back to host copies.",
            getattr(instance, "role", "?"),
            getattr(model, "name", "?"),
            envs.HOST_IPC_ENV,
        )

    def _cuda_minor_version_compatibility_enabled(self) -> bool:
        """Resolve the switch: a per-model
        ``GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`` in the model's env
        overrides the global default (``gpustack.envs``); off by default."""
        model_env = self._model.env or {}
        if envs.ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY_ENV in model_env:
            return to_bool(model_env[envs.ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY_ENV])
        return envs.ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY

    def _should_disable_cuda_compat(self) -> bool:
        """Whether to disable the image's cuda-compat and rely on the host driver.

        True when enabled and the runner image targets a newer CUDA minor than the
        host driver (same major) -- there cuda-compat would break consumer GPUs.
        """
        if not self._cuda_minor_version_compatibility_enabled():
            return False
        backend, host_runtime_version, _ = self._get_device_info()
        if backend != "cuda" or not host_runtime_version:
            return False
        # Resolve the raw image (no registry override / version write-back side
        # effect); the tag still carries the cudaX.Y we parse.
        resolved_image, _ = self._resolve_image()
        image_cuda_version = _parse_image_cuda_version(resolved_image)
        if not image_cuda_version:
            return False
        return (
            _major_version(image_cuda_version) == _major_version(host_runtime_version)
            and compare_versions(image_cuda_version, host_runtime_version) > 0
        )

    def _get_configured_resources(
        self, mount_all_devices: bool = False
    ) -> ContainerResources:
        """
        Get the resource requests for the model instance.

        Args:
            mount_all_devices:
                Whether to mount all available GPU devices.
                If true, ignores the GPUs assigned to the model instance and try to mount all available GPUs.

        Returns:
            A ContainerResources object representing the resource requests for the model instance.

        Raises:
            If the GPUs assigned to the model instance are of different types.
        """
        resources = ContainerResources()
        instance = self._model_instance
        role = getattr(instance, "role", None)
        claim = getattr(instance, "computed_resource_claim", None)
        recorded_non_model_workload = (
            claim.non_model_workload if claim is not None else None
        )
        # Ahead of both device paths, because this role declares CPU and memory
        # *instead of* any device key and that is true on either one: with
        # `gpu_type_selector` it must not claim a slice, without one it has no
        # devices to mount. Checking it inside the selector branch only left
        # the commoner path — a group with no explicit card type — handing the
        # router an empty request.
        #
        # `gpu_type_selector` is a Model-level field every role inherits by
        # projection, which is why the slice case needs saying rather than
        # catching. Measured on a live cluster: the scheduler correctly placed
        # a managed router with no VRAM claim, the container asked for one
        # anyway, and the device plugin handed it 40% of a card that its own
        # prefill and decode were sharing. Nothing failed — the group ran.
        if role is None and recorded_non_model_workload is not None:
            # The placement owns its mode and limits across in-place restarts.
            # An explicit false keeps ordinary CPU/GPU resources even when
            # the desired backend or non-model workload flag changes.
            if recorded_non_model_workload:
                return ContainerResources(
                    **{
                        key: value
                        for key, value in (("cpu", claim.cpu), ("memory", claim.ram))
                        if value is not None
                    }
                )
        elif role_takes_no_accelerator(
            self._model_spec or self._model,
            role,
        ) and (role is not None or not self._has_allocated_accelerators()):
            return self._get_accelerator_free_resources(resources)
        if instance_gpu_type_selector(self._model_instance, self._model) is not None:
            return self._get_vgpu_configured_resources(resources)
        if (claim := self._device_pool_claim()) is not None:
            # The operator hands out the GPU named in the required-ID annotation. A sleeping
            # replica keeps its Pod, so the next one needs a share of its own, also
            # if that one cannot sleep.
            base = self._get_vgpu_resource_base()
            shared = claim.device_pool.shared or claim.pool_sleep
            resources[f"{base}.shared" if shared else base] = "1"
            return resources
        gpu_devices = self._get_selected_gpu_devices()
        if gpu_devices:
            gpu_type = gpu_devices[0].type
            for device in gpu_devices[1:]:
                if device.type != gpu_type:
                    raise RuntimeError(
                        "All GPUs assigned to the model instance must be of the same type."
                    )
            key = runtime_envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY.get(
                gpu_type
            )
            if key:
                resources[key] = (
                    ",".join(str(d.index) for d in gpu_devices)
                    if not mount_all_devices
                    else "all"
                )
        return resources

    def _has_allocated_accelerators(self) -> bool:
        """Keep legacy GPU placements distinct from accelerator-free services."""
        instance = self._model_instance
        members = [instance]
        if instance.distributed_servers is not None:
            members.extend(instance.distributed_servers.subordinate_workers or [])
        return any(
            member.gpu_indexes
            or member.gpu_addresses
            or member.gpu_type
            or (
                member.computed_resource_claim is not None
                and member.computed_resource_claim.vram
            )
            for member in members
        )

    def _should_enable_rdma(
        self, resources: Optional[ContainerResources] = None
    ) -> bool:
        """
        Return whether the workload container should declare RDMA device and
        locked-memory injection.
        """
        source_model = getattr(self, "_model_spec", None) or getattr(
            self, "_model", None
        )
        role_name = getattr(getattr(self, "_model_instance", None), "role", None)
        if (
            role_name is not None
            and source_model is not None
            and role_takes_no_accelerator(source_model, role_name)
        ):
            return False
        if resources is not None:
            return any(k not in ("cpu", "memory") for k in resources)
        if instance_gpu_type_selector(self._model_instance, self._model) is not None:
            return True
        return bool(self._get_selected_gpu_devices())

    def _get_accelerator_free_resources(
        self, resources: ContainerResources
    ) -> ContainerResources:
        """Declare CPU and memory without requesting accelerator devices.

        Routers use a CPU and memory floor. Non-model workloads default memory
        to 2 GiB, allow an explicit override, and declare CPU only when configured.
        """
        declared = role_container_resources(
            self._model_spec or self._model,
            getattr(self._model_instance, "role", None),
        )
        claim = getattr(self._model_instance, "computed_resource_claim", None)
        millicores = getattr(claim, "cpu_millicores", None)
        cpu = millicores / 1000 if millicores is not None else declared.cpu
        if cpu is not None:
            resources["cpu"] = cpu
        if declared.memory is not None:
            resources["memory"] = declared.memory
        return resources

    def _get_vgpu_configured_resources(
        self, resources: ContainerResources
    ) -> ContainerResources:
        """
        Translate the model's ``gpu_type_selector`` into the operator-recognized
        vGPU resource requests, INSTEAD of the whole-card device key:

        - whole card (both slice percentages 0): the bare exclusive resource
          ``<base>: 1`` — the operator webhook rejects percentage budgets
          outside (0,100], and an exclusive request also works on pools
          without slicing capability;
        - soft slice (any percentage > 0): ``<base>.sliced: 1`` plus the
          ``<base>.sliced.memory-percentage`` / ``<base>.sliced.cores-percentage``
          budgets;
        - hard partition (``accelerator_partitioned_profile`` set):
          ``<base>.partitioned: 1`` plus the per-profile key
          ``<base>.partitioned.mig-<profile>: 1``.

        ``<base>`` is the operator resource base of the GPU manufacturer
        (``nvidia.com/gpu``, ``amd.com/gpu``, ...). Key names mirror the
        operator's resource families (gpustack-operator ``pkg/nodefeature``);
        the runtime's Kubernetes deployer lands them verbatim in the
        container limits/requests.

        Raises:
            RuntimeError: if the operator resource base cannot be resolved —
                fail closed rather than deploy without isolation.
        """
        selector = instance_gpu_type_selector(self._model_instance, self._model)
        base = self._get_vgpu_resource_base()

        profile = selector.accelerator_partitioned_profile
        if profile:
            resources[f"{base}.partitioned"] = "1"
            resources[f"{base}.partitioned.mig-{profile}"] = "1"
            return resources

        memory = selector.accelerator_sliced_memory_percentage or 0
        cores = selector.accelerator_sliced_cores_percentage or 0
        if memory == 0 and cores == 0:
            # Whole-card exclusive: the bare base resource, no slicing keys.
            #
            # The count is the member's own card count, not a hard 1. A slice
            # is a fraction of one card so "1" is the only answer there, but a
            # whole-card claim for a tp=4 member needs four — and the
            # operator's resource model hands out several at once (its
            # `Accelerator` view is documented as "1", "4"). Writing 1 here
            # while the engine was told tp=4 is the shape of the bug: the pod
            # is admitted with one card and the engine then cannot start.
            resources[base] = str(self._whole_card_count())
            return resources
        resources[f"{base}.sliced"] = "1"
        resources[f"{base}.sliced.memory-percentage"] = str(memory)
        resources[f"{base}.sliced.cores-percentage"] = str(cores)
        return resources

    def _whole_card_count(self) -> int:
        """How many whole cards this member was scheduled with.

        Taken from the claim the scheduler already computed rather than
        re-derived from backend parameters: the claim is what the placement
        decision was made against, and a second derivation here could disagree
        with it — which would mean the pod asks for a different number of cards
        than the worker was chosen for.
        """
        claim = getattr(self._model_instance, "computed_resource_claim", None)
        vram = getattr(claim, "vram", None) if claim else None
        if vram:
            return max(len(vram), 1)
        return 1

    def _get_vgpu_resource_base(self) -> str:
        """
        Resolve the operator resource base (e.g. ``nvidia.com/gpu``) for the
        model instance's GPU type, reusing the runtime's existing mapping
        chain: backend type -> detect resource key (``nvidia.com/devices``)
        -> CDI / operator base (``nvidia.com/gpu``).

        Raises:
            RuntimeError: if the base cannot be resolved.
        """
        gpu_type = self._model_instance.gpu_type
        if gpu_type is None:
            gpu_type, _, _ = self._get_device_info()
        device_key = (
            runtime_envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY.get(gpu_type)
            if gpu_type
            else None
        )
        base = (
            runtime_envs.GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI.get(device_key)
            if device_key
            else None
        )
        if not base:
            raise RuntimeError(
                f"Cannot resolve the operator resource base for GPU type "
                f"'{gpu_type}': refusing to deploy with gpu_type_selector "
                f"without resource isolation."
            )
        return base

    def _get_configured_mounts(self) -> List[ContainerMount]:
        """
        Get the volume mounts for the model instance.
        If runtime mirrored deployment is enabled, the automatic model directory
        mount is skipped while explicit deployment and PD recipe mounts remain.

        Returns:
            A list of ContainerMount objects for the model instance.
        """
        import posixpath
        from gpustack.schemas.models import VolumeMountTypeEnum

        mounts: List[ContainerMount] = []
        declared = set()
        declared_explicit = set()

        # Deployment-level (or role-overridden) mounts apply even under mirrored
        # deployment and take precedence over automatic mounts at the same path.
        for vm in getattr(self._model, "volume_mounts", None) or []:
            mode = (
                ContainerMountModeEnum.ROX
                if vm.read_only
                else ContainerMountModeEnum.RWX
            )
            target = posixpath.normpath(vm.mount_path)
            if vm.type == VolumeMountTypeEnum.PVC:
                mounts.append(
                    ContainerMount(
                        path=vm.mount_path,
                        mode=mode,
                        volume=ContainerMountVolume(claim_name=vm.claim_name),
                        subpath=vm.sub_path,
                    ),
                )
            else:
                mounts.append(
                    ContainerMount(
                        path=vm.mount_path,
                        mode=mode,
                        volume=ContainerMountVolume(host_path=vm.host_path),
                    ),
                )
            declared.add(target)
            declared_explicit.add(target)

        pd_injection = self._pd_injection()
        if declared_explicit and pd_injection and pd_injection.host_files:
            from gpustack.validation.volume_mounts import (
                validate_mount_host_file_collisions,
            )

            validate_mount_host_file_collisions(
                list(declared_explicit),
                pd_injection.host_files,
            )

        if (
            self._model_path
            and not runtime_envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT
        ):
            model_dir = posixpath.normpath(os.path.dirname(self._model_path))
            if model_dir not in declared:
                mounts.append(
                    ContainerMount(
                        path=model_dir,
                    ),
                )
                declared.add(model_dir)
        cache_dirs = getattr(self, "_compile_cache_dirs", ())
        if (
            cache_dirs
            and not runtime_envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT
            and not _in_container()
        ):
            # A containerized worker cannot tell which host directories hold its
            # caches. Mounting a path that does not exist would fail startup.
            for cache_dir in cache_dirs:
                path = posixpath.normpath(cache_dir)
                if path not in declared:
                    mounts.append(ContainerMount(path=path))
                    declared.add(path)

        chat_templates_mount = _chat_templates_mount(self, declared)
        if chat_templates_mount is not None:
            mounts.append(chat_templates_mount)
            declared.add(chat_templates_mount.path)

        # Recipe directories are required even when the worker's own mounts
        # are mirrored. Explicit mounts take precedence over mirrored mounts.
        if pd_injection and pd_injection.host_mounts:
            for path in pd_injection.host_mounts:
                norm_path = posixpath.normpath(path)
                if norm_path in declared:
                    continue
                mounts.append(
                    ContainerMount(
                        path=path,
                        mode=ContainerMountModeEnum.ROX,
                    ),
                )
                declared.add(norm_path)
        return mounts

    def _enable_native_sleep(self) -> bool:
        """Check whether this engine can be launched with native Sleep enabled."""
        instance = self._model_instance
        claim = instance.computed_resource_claim
        if claim is not None and (
            claim.native_sleep_disabled or claim.pool_sleep is False
        ):
            return False
        pooled = sleeps_in_pool(instance)
        if not pooled and not sleep_enabled(self._model):
            return False
        devices = self._get_selected_gpu_devices()
        servers = instance.distributed_servers
        types = {device.type for device in devices or []}
        obstacle = (
            pool_sleep_obstacle(self._model, types)
            if pooled
            else non_pool_sleep_obstacle(self._model, types)
        ) or (
            "distributed"
            if get_model_instance_workloads(instance) is not None
            or (servers and servers.subordinate_workers)
            else (None if types else POOL_OBSTACLE_ACCELERATOR)
        )
        if (pooled or get_backend(self._model) == BackendEnum.SGLANG) and len(
            instance.gpu_indexes or []
        ) > 1:
            obstacle = obstacle or UNSUPPORTED_MULTI_GPU
        if obstacle:
            logger.warning(
                "Model instance %s cannot sleep (%s) and will stop when scaled down",
                instance.name,
                obstacle,
            )
            return False
        self._native_sleep_enabled = True
        return True

    def _get_configured_files(self) -> List[ContainerFile]:
        """Bind the PD role's host files read-only, including in mirrored deployments.

        Returns:
            Host file bindings without generated or copied contents.
        """
        injection = self._pd_injection()
        return [
            ContainerFile(path=path, mode=0o444)
            for path in (injection.host_files if injection else [])
        ]

    def _get_configured_ports(self) -> List[ContainerPort]:
        """
        Get the ports for the model instance.

        Returns:
            A list of ContainerPort objects for the model instance.
        """
        return [
            ContainerPort(
                internal=port,
            )
            for port in self._model_instance.ports or []
        ]

    def _get_default_shm_size_bytes(self) -> int:
        """Compute default /dev/shm size as 50% of worker allocatable RAM.

        Falls back to DEFAULT_SHM_SIZE_GIB when worker memory metadata is
        unavailable or non-positive.
        """
        worker = getattr(self, "_worker", None)
        status = getattr(worker, "status", None) if worker else None
        memory = getattr(status, "memory", None) if status else None
        total_ram = getattr(memory, "total", None) if memory else None
        if _is_finite_number(total_ram) and total_ram > 0:
            reserved = getattr(worker, "system_reserved", None)
            raw_reserved = getattr(reserved, "ram", None) if reserved else None
            reserved_ram = (
                max(int(raw_reserved), 0) if _is_finite_number(raw_reserved) else 0
            )
            allocatable_ram = max(int(total_ram) - reserved_ram, 0)
            if allocatable_ram > 0:
                return max(int(allocatable_ram * DEFAULT_SHM_SIZE_RAM_RATIO), 1)
        return int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB)

    def _get_container_env_config(self, env: Dict[str, str]) -> ContainerEnvConfig:
        """
        Read container configuration from environment variables passed to the container.

        Args:
            env: The environment variables dictionary passed to the container.

        Returns:
            A ContainerEnvConfig containing container configuration:
            - user: Run as specific UID (int)
            - group: Run as specific GID (int)
            - shm_size_gib: Shared memory size in GiB (float; defaults to 50% of
              worker allocatable RAM, or 10.0 GiB when unavailable)
            - shm_size_explicit: Whether shm_size_gib came from a valid env override
        """
        config = ContainerEnvConfig()

        config.user = _parse_runtime_id(env, "GPUSTACK_MODEL_RUNTIME_UID")
        config.group = _parse_runtime_id(env, "GPUSTACK_MODEL_RUNTIME_GID")

        # Read shared memory size in GiB
        default_shm_gib = self._get_default_shm_size_bytes() / BYTES_TO_GIB
        shm_str = env.get("GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB")
        if shm_str is not None and str(shm_str).strip() != "":
            parsed_shm = _parse_positive_shm_size_gib(shm_str)
            if parsed_shm is not None:
                config.shm_size_gib = parsed_shm
                config.shm_size_explicit = True
            else:
                logger.warning(
                    f"Invalid GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB value: {shm_str}, "
                    "falling back to automatic default"
                )
                config.shm_size_gib = default_shm_gib
        else:
            config.shm_size_gib = default_shm_gib

        return config

    def _resolve_shm_size(
        self,
        container_config: ContainerEnvConfig,
        resources: Optional[ContainerResources] = None,
        host_ipc: bool = False,
    ) -> int:
        """Resolve effective /dev/shm size in bytes for the workload.

        Honors an explicit GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB override. When
        using the automatic default and the container declares a memory limit,
        caps /dev/shm to 50% of that memory limit so tmpfs stays within the
        container's memory budget.
        """
        explicit_shm = bool(getattr(container_config, "shm_size_explicit", False))
        if host_ipc and explicit_shm:
            logger.warning(
                "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB is ignored when host_ipc is "
                "enabled; the container uses the host's /dev/shm."
            )

        shm_bytes = int(container_config.shm_size_gib * BYTES_TO_GIB)
        if not explicit_shm and resources:
            mem_limit_mib = parse_quantity_to_mib(resources.get("memory"))
            if mem_limit_mib > 0:
                mem_limit_shm = int(
                    mem_limit_mib * BYTES_TO_MIB * DEFAULT_SHM_SIZE_RAM_RATIO
                )
                if mem_limit_shm > 0:
                    shm_bytes = min(shm_bytes, mem_limit_shm)
        return shm_bytes

    @staticmethod
    def _format_shm_size_for_log(shm_size: int, host_ipc: bool) -> str:
        """Format /dev/shm sizing for workload launch logs."""
        if host_ipc:
            return "host (ignored under host_ipc)"
        return f"{byte_to_gib(shm_size)} GiB"

    def _get_serving_port(self) -> int:
        """
        Get the (main) serving port for the model instance.

        Returns:
            The (main) serving port for the model instance.
        """
        return (
            self._model_instance.ports[0]
            if self._model_instance.ports
            else self._model_instance.port
        )

    def _render_cache_injection_env(
        self, env: Optional[Dict[str, str]]
    ) -> Dict[str, str]:
        """Resolve cache env placeholders from the current worker's attributes."""
        variables = {
            name: getattr(self._worker, attribute)
            for name, attribute in CACHE_ENV_RUNTIME_VARIABLES.items()
        }
        return render_values(env, variables) or {}

    def _cache_injection_files(self) -> dict[str, str]:
        """Connector config files (container path -> contents) the serving
        script writes before the engine starts — for a connector that reads
        its settings from a path an env var points at (e.g. Mooncake's
        MOONCAKE_CONFIG_PATH JSON).

        Two declarations land here — the shared cache service's injection and
        the PD role's — because a connector that reads its transport config
        only from a file leaves no other way in. A path both declare is a
        genuine collision rather than a merge: the second write would silently
        replace the first, so it is logged as it happens.
        """
        files: dict[str, str] = {}
        cache_config = getattr(self._model_instance, "cache_config", None)
        if cache_config and cache_config.injected:
            files.update(cache_config.files or {})

        pd_injection = self._pd_injection()
        if (
            pd_injection
            and pd_injection.files
            and not (
                self._model_instance.role in ("prefill", "decode")
                and get_model_instance_workloads(self._model_instance) is not None
            )
        ):
            collisions = sorted(set(files) & set(pd_injection.files))
            if collisions:
                logger.warning(
                    "The PD role and the shared cache service both declare "
                    f"{', '.join(collisions)}; the PD contents win."
                )
            files.update(pd_injection.files)
        return files

    def _should_enable_shm_huge_advise(self, env: dict[str, str]) -> bool:
        """Whether to remount the workload's private /dev/shm with huge=advise.

        Ascend shared host-memory registration (e.g. Engram or PLE tables via
        aclrtHostRegisterV2) issues madvise(MADV_HUGEPAGE) on /dev/shm mappings.
        Container runtimes mount private /dev/shm without huge=advise, falling
        back to 4 KiB pages with high page-table overhead or rc=207001 failures.
        Skips host IPC workloads so host /dev/shm is never modified, and skips
        explicit non-root UIDs that cannot remount filesystems.
        """
        if (
            not getattr(self, "_worker", None)
            or not getattr(self, "_model_instance", None)
            or not getattr(self, "_model", None)
        ):
            return False
        if not is_ascend(self._get_selected_gpu_devices()):
            return False
        if self._host_ipc_enabled():
            return False
        uid_str = (env or {}).get("GPUSTACK_MODEL_RUNTIME_UID")
        if uid_str:
            try:
                if int(uid_str) != 0:
                    return False
            except ValueError:
                return False
        return True

    def _get_shm_huge_advise_command_script(self, env: dict[str, str]) -> Optional[str]:
        """Build a standalone serving command script that only remounts private
        /dev/shm with huge=advise, or return None when not applicable."""
        if env and to_bool(
            env.get("GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED", "0")
        ):
            return None
        if not self._should_enable_shm_huge_advise(env):
            return None
        return (
            """#!/bin/sh

#
# Prepare
#

"""
            + build_shm_huge_advise_script()
            + """#
# Execute
#

exec "$@"
"""
        )

    def _get_serving_command_script(self, env: dict[str, str]) -> Optional[str]:
        """
        Get the serving command script for the model instance.

        Return None if `GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED` is set, or
        no prep step (enabling shmem THP, installing PyPi packages, disabling
        cuda-compat, or writing cache connector files) is needed.

        Args:
            env:
                The environment variables for the model instance.

        Returns:
            The serving command script for the model instance, or None if not needed.

        """

        # Skip if explicitly disabled.
        if env and to_bool(
            env.get("GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED", "0")
        ):
            return None

        disable_cuda_compat = self._should_disable_cuda_compat()
        enable_shm_huge_advise = self._should_enable_shm_huge_advise(env)
        cache_files = self._cache_injection_files()

        # Skip if no prep step is needed.
        if (
            not disable_cuda_compat
            and not enable_shm_huge_advise
            and not cache_files
            and not (env and "PYPI_PACKAGES_INSTALL" in env)
        ):
            return None

        cache_files_step = ""
        for path, content in sorted(cache_files.items()):
            # A quoted heredoc keeps the rendered content verbatim (no
            # shell expansion of $ or backticks inside e.g. JSON).
            cache_files_step += (
                f'echo "Writing connector config {path}"\n'
                f"mkdir -p \"$(dirname '{path}')\"\n"
                f"cat > '{path}' <<'GPUSTACK_CACHE_FILE_EOF'\n"
                f"{content}\n"
                "GPUSTACK_CACHE_FILE_EOF\n\n"
            )

        cuda_compat_step = ""
        if disable_cuda_compat:
            cuda_compat_step = """if [ -d /usr/local/cuda/compat ]; then
    echo "Disabling bundled cuda-compat to run with the host driver (CUDA minor version compatibility)"
    rm -rf /usr/local/cuda/compat 2>/dev/null || true
    ldconfig 2>/dev/null || true
    if [ -d /usr/local/cuda/compat ]; then
        echo "Warning: failed to remove /usr/local/cuda/compat (needs a root container); the bundled cuda-compat may still be used"
    fi
fi

"""

        shm_huge_advise_step = (
            build_shm_huge_advise_script() if enable_shm_huge_advise else ""
        )

        return (
            """#!/bin/sh

#
# Prepare
#

"""
            + cache_files_step
            + cuda_compat_step
            + shm_huge_advise_step
            + build_pypi_packages_install_script()
            + """
#
# Execute
#

exec "$@"
"""
        )

    def _get_configured_entrypoint(
        self, default: Optional[List[str]] = None
    ) -> Optional[List[str]]:
        """Read a bound role's entrypoint or the backend's ordinary default."""
        frozen = getattr(
            getattr(self, "_model_spec", None), "_frozen_pd_entrypoints", {}
        )
        role = getattr(self._model_instance, "role", None)
        if role in frozen:
            return frozen[role] or default
        if self.inference_backend:
            return (
                self.inference_backend.get_container_entrypoint(
                    self._model.backend_version
                )
                or default
            )
        return default

    def _render_frozen_run_command(
        self,
        model_path: Optional[str] = None,
        port: Optional[int] = None,
    ) -> Optional[str]:
        resolved_model_path = model_path if model_path is not None else self._model_path
        resolved_port = port if port is not None else self._model_instance.port
        injection = self._pd_injection(port=port)
        variables = self._template_variables(
            **(self._pd_template_variables() if injection is None else {})
        )
        if injection is not None:
            variables.update(injection.variables)
        variables["model_path"] = resolved_model_path
        variables["port"] = resolved_port
        command = self._model.run_command
        return render(
            command,
            {
                **(injection.env if injection and injection.env else {}),
                **command_variables(command, self._model.env, variables),
            },
            context="run command",
        )

    def build_versioned_command_args(
        self,
        default_args: List[str],
        model_path: Optional[str] = None,
        port: Optional[int] = None,
    ) -> Tuple[List[str], bool]:
        """
        Seed startup arguments from a run_command on the model or a
        non-built-in version configuration. Callers append managed arguments.

        Args:
        - default_args: The default command argument list.
        - model_path: Path used to replace {{model_path}}; if None, fall back to self._model_path.
        - port: Port used to replace {{port}}; if None, fall back to self._model_instance.port.

        Returns:
            A tuple of initial command arguments and whether the default command
            was selected. Callers may then append managed arguments.
        """

        if getattr(getattr(self, "_model_spec", None), "_frozen_pd_mode", None):
            if not self._model.run_command:
                return default_args, True
            command = self._render_frozen_run_command(
                model_path=model_path,
                port=port,
            )
            if command:
                return safe_split(command), False
            return default_args, True

        if not self.inference_backend:
            return default_args, True

        version = self._model.backend_version
        family_backend = self._uses_backend_family()
        # A run_command on the model wins: it belongs to this deployment, while
        # a version config is shared by every deployment using that version.
        run_command = self._model.run_command
        if not run_command:
            run_command, version = versioned_run_command(
                self.inference_backend, version, family_backend=family_backend
            )
            if not run_command:
                return default_args, True

        resolved_model_path = model_path if model_path is not None else self._model_path
        resolved_port = port if port is not None else self._model_instance.port
        resolved_model_name = self._model_instance.model_name
        selected_gpu_indexes = sorted(d.index for d in self._get_selected_gpu_devices())

        command = self.inference_backend.replace_command_param(
            version=version,
            model_path=resolved_model_path,
            port=resolved_port,
            worker_ip=self._worker.ip,
            model_name=resolved_model_name,
            gpu_count=len(selected_gpu_indexes),
            gpu_ids=selected_gpu_indexes,
            command=run_command,
            env={**self._family_backend_env(), **(self._model.env or {})},
        )
        if command:
            return safe_split(command), False

        # Return original default_args by default
        return default_args, True

    @staticmethod
    def _override_entrypoint(
        command: Optional[List[str]],
        command_args: List[str],
        command_script: Optional[str],
    ) -> Tuple[Optional[List[str]], Optional[List[str]]]:
        """
        Map command / command_args / command_script onto the container's
        ENTRYPOINT/CMD override semantics.

        - command_script becomes the entrypoint, so the original command is
          prepended to its args.
        - Otherwise merge command and args into command to override the image
          ENTRYPOINT (args alone would be appended to ENTRYPOINT, not replace it).
        - When there is no command to override the ENTRYPOINT, leave the args
          appended as-is.
        """
        if command_script:
            return None, (command or []) + command_args
        if not command:
            return None, command_args
        return command + command_args, None

    @staticmethod
    def _get_backend_parameter_start_index(
        arguments: List[str],
        entrypoint: Optional[List[str]] = None,
    ) -> int:
        """
        Return where backend parameters start in `arguments`, skipping any
        command prefix or model path that may precede the first option.
        """
        if not arguments:
            return 0

        if not entrypoint:
            command = os.path.basename(arguments[0])
            if (
                len(arguments) >= 3
                and command.startswith("python")
                and arguments[1] == "-m"
            ):
                return 3

        for index, argument in enumerate(arguments):
            if argument.startswith("-"):
                return index

        return len(arguments)

    def _record_injected_parameters(
        self, injected_parameters: Optional[List[str]], env: Dict[str, str]
    ) -> bool:
        """
        Persist the backend parameters GPUStack added to this launch's command.

        The result lets launchers require the report for an isolated HTTP binding.

        Args:
            injected_parameters: Backend parameters GPUStack added to the command.
            env: Rendered launch environment including backend and version defaults.
        """
        try:
            updates = {}
            snapshot = getattr(self, "_model_config_snapshot", None)
            if snapshot is not None and snapshot.launch_identity is not None:
                snapshot = snapshot.model_copy(
                    update={
                        "injected_trust_remote_code": trust_remote_code_enabled(
                            injected_parameters, tokenized=True
                        )
                    }
                )
                updates["model_config_snapshot"] = snapshot
            secrets = credential_env_values(
                getattr(self, "_configured_launch_env", None) or {}, env
            )
            reported = redact_parameters(
                injected_parameters or [], secrets, tokenized=True
            )
            updates["injected_backend_parameters"] = (
                format_backend_parameters(reported) or None
            )
            self._update_model_instance(
                self._model_instance.id,
                **updates,
            )
            if "model_config_snapshot" in updates:
                self._model_config_snapshot = snapshot
            return True
        except Exception as e:
            # Exception text can contain configuration values; log only its type.
            logger.warning(
                "Failed to persist injected backend parameters for %s: %s",
                self._model_instance.name,
                type(e).__name__,
            )

    def _record_workload_env(
        self, workload: WorkloadPlan, env: Optional[Dict[str, str]] = None
    ) -> None:
        """
        Record the environment of the workload about to be created.

        Called with the finished plan, so every setting applied while building
        it is included. The main container's environment is the member's;
        per-task overlays of a supervised multi-rank workload differ by rank
        and are not part of it.

        Args:
            workload: The plan handed to the runtime.
            env: The main container's environment when the runtime receives it
                separately from the plan.
        """
        if env is None:
            env = {item.name: item.value for item in workload.containers[0].envs or []}
        self._record_injected_env(env)
        self._verify_local_pool_devices()

    def _record_injected_env(self, env: Dict[str, str]) -> None:
        """
        Record the variables this launch set itself on its configuration snapshot.

        The user's own `env` is already on the snapshot; this adds the rest of
        what the process starts with, so the two together describe the launch.
        The inherited host environment is left out: it is the Worker's, not a
        setting of the deployment. Credential values are masked before the
        record leaves the Worker.

        Only the main Worker of a launch holds a bound snapshot, and the record
        rides it so that it is discarded with a stale launch.
        """
        snapshot = getattr(self, "_model_config_snapshot", None)
        if snapshot is None or snapshot.launch_identity is None:
            return
        configured = getattr(self, "_configured_launch_env", None)
        added = launch_added_env(
            env,
            configured=configured,
            inherited=getattr(self, "_inherited_launch_env", None),
        )
        # Inherited credentials can also occur in added or configured values.
        secrets = credential_env_values(snapshot.env or {}, configured or {}, env)
        reported_env = mask_env_values(snapshot.env or {}, secrets)
        parameters = redact_parameters(snapshot.backend_parameters or [], secrets)
        updates = {
            "injected_env": mask_env_values(added, secrets) or None,
            "report_env": (
                reported_env if reported_env != (snapshot.env or {}) else None
            ),
            "report_backend_parameters": (
                parameters
                if parameters != (snapshot.backend_parameters or [])
                else None
            ),
        }
        if all(getattr(snapshot, key) == value for key, value in updates.items()):
            return
        try:
            reported = snapshot.model_copy(update=updates)
            self._update_model_instance(
                self._model_instance.id,
                model_config_snapshot=reported,
            )
            self._model_config_snapshot = reported
        except Exception as exc:
            # Exception text can contain configuration values; log only its type.
            logger.warning(
                "Could not record the injected environment: %s", type(exc).__name__
            )

    def _get_injected_backend_parameters(
        self,
        arguments: List[str],
        user_backend_parameters: List[str],
        entrypoint: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Derive injected backend parameters from the final command line.

        The final command is the source of truth: remove the command prefix (or
        separate container entrypoint) and the user-specified backend
        parameters, and the remaining backend parameters are injected by
        GPUStack.
        """
        start_index = self._get_backend_parameter_start_index(arguments, entrypoint)
        candidates = arguments[start_index:]

        # `_flatten_backend_param` prepends the PD role's arguments to what the
        # caller then hands back as "the user's parameters". Strip that prefix
        # off first, or connector state GPUStack injected is reported as the
        # user's own — and the deployment view is where a user goes to find out
        # what GPUStack added.
        # Through the same normalization the prefix went through on the way in.
        # `_flatten_backend_param` prepends these tokens and then reshapes the
        # whole stream to the backend's `parameter_format`, so under `EQUAL` the
        # pair `--kv-transfer-config {json}` reaching the caller is the single
        # token `--kv-transfer-config={json}` and the raw pair no longer matches
        # the head of it.
        pd_arguments = self._pd_arguments()
        parameter_format = self._parameter_format()
        if pd_arguments and parameter_format is not None:
            pd_arguments = _normalize_param_format(pd_arguments, parameter_format)
        if (
            pd_arguments
            and user_backend_parameters[: len(pd_arguments)] == pd_arguments
        ):
            user_backend_parameters = user_backend_parameters[len(pd_arguments) :]

        if not user_backend_parameters:
            return candidates

        user_param_len = len(user_backend_parameters)
        for start in range(len(candidates) - user_param_len, -1, -1):
            end = start + user_param_len
            if candidates[start:end] == user_backend_parameters:
                return candidates[:start] + candidates[end:]

        return candidates

    def _get_configured_image(
        self,
        backend: Optional[str] = None,
    ) -> Optional[str]:
        """
        Resolve the container image to use for the current backend, then apply
        registry override once if needed.

        See _resolve_image for resolution details.
        """
        image_name, target_version = self._resolve_image(backend)
        # Bundled programs are identified by the catalog reference before
        # a registry or namespace override rewrites the pull address.
        self._resolved_image_reference = image_name
        if image_name is None:
            return None
        # Update model backend service version at upper layer if we detected it
        if target_version:
            self._update_model_backend_service_version(target_version)
        image = apply_registry_override_to_image(
            self._config, image_name, self._fallback_registry
        )
        snapshot = getattr(self, "_model_config_snapshot", None)
        if (
            snapshot is not None
            and snapshot.launch_identity
            and image != snapshot.launch_image
        ):
            try:
                self._update_model_instance(
                    self._model_instance.id,
                    model_config_snapshot=snapshot.model_copy(
                        update={"launch_image": image}
                    ),
                )
                snapshot.launch_image = image
            except Exception as exc:
                logger.warning(
                    "Could not record the launch image: %s", type(exc).__name__
                )
        return image

    def _fetch_runner_overrides(self) -> List[RunnerOverrideEntryPublic]:
        """Fetch runner overrides fresh from the server at deploy time.

        Read directly (unpaginated) so the worker resolves images against the
        same DB-fresh override set the scheduler saw — no stale cache, so a
        version the scheduler allowed can't fail to resolve here.

        Held for the rest of this deploy: ``_resolve_image`` is reached three times
        (image, environment, serving command) and the whole set is one unpaginated
        response.

        A failure raises rather than degrading to an empty list: empty means "no
        custom source is configured, layer over the packaged catalog", and a
        custom source *replaces* that catalog — so degrading would deploy the
        very images an admin replaced, silently and with the wrong registry.
        Failing the deploy is recoverable; a running model on the wrong image is
        not.
        """
        if self._runner_overrides is not None:
            return self._runner_overrides
        try:
            resp = self._clientset.http_client.get_httpx_client().get(
                "/runner-override-entries", params={"page": -1}
            )
            resp.raise_for_status()
            self._runner_overrides = RunnerOverrideEntriesPublic.model_validate(
                resp.json()
            ).items
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch runner overrides from the server: {e}. "
                f"The image cannot be resolved without them"
            ) from e
        return self._runner_overrides

    def _resolve_image(  # noqa: C901
        self,
        backend: Optional[str] = None,
        spec: Optional[Model] = None,
        inference_backend: Optional["InferenceBackend"] = _INHERIT,
    ) -> (Optional[str], Optional[str]):
        """
        Resolve the container image to use for the current backend.

        This method returns the raw image name without applying any registry
        override. Callers should apply overrides as needed.

        `spec` and `inference_backend` answer the question for a model other
        than the one this server is starting. Exactly one caller needs that: a
        managed router asking which image its *engines* run, because that is
        what `{{runner_image}}` names. The router's own projected model says
        `backend=custom` — deliberately, so it launches a command rather than
        an engine — and custom is neither a runner service nor a backend row,
        so resolving against it returns nothing twice over.

        Precedence:
        1) Explicitly configured image on the model (model.image_name)
        2) Prefer image name from the user's config when using custom backend or built-in backend with a custom version
        3) Auto-detected image from gpustack-runner based on device vendor/arch and backend

        Return:
            image_name, backend_version

        """
        if spec is None:
            self._resolved_runner_image = False
        self._resolved_image_dependencies = None
        model = spec if spec is not None else self._model
        if inference_backend is _INHERIT:
            inference_backend = self.inference_backend

        # 1) Return directly if explicitly provided.
        if model.image_name:
            if spec is None:
                frozen_runners = getattr(
                    getattr(self, "_model_spec", None), "_frozen_pd_runner_roles", {}
                )
                role = getattr(getattr(self, "_model_instance", None), "role", None)
                frozen_runner = frozen_runners.get(role)
                if frozen_runner and frozen_runner.pull_reference == model.image_name:
                    self._resolved_runner_image = True
                    if frozen_runner.artifact:
                        self._resolved_image_dependencies = dict(
                            frozen_runner.artifact.dependencies
                        )
            return model.image_name, None

        # 2) Configuration takes priority when backend_version is set
        if model and inference_backend:
            image_name, target_version = inference_backend.get_image_name(
                model.backend_version
            )
            if image_name and target_version:
                return image_name, target_version
            if getattr(inference_backend, "backend_family", None):
                return None, None

        """
        Prepare queries for retrieving runners.
        """

        def get_docker_image(bvr: BackendVersionedRunner) -> str:
            selected = bvr.variants[0].services[0].versions[0].platforms[0]
            dependencies = getattr(selected, "dependencies", None)
            self._resolved_image_dependencies = (
                dict(dependencies) if dependencies is not None else None
            )
            if spec is None:
                self._resolved_runner_image = True
            return bvr.variants[0].services[0].versions[0].platforms[0].docker_image

        backend, runtime_version, arch_family = self._get_device_info()
        if not backend:
            # Return directly if there is not a valid device.
            # GPUStack-Runner does not provide CPU-only platform images.
            # To use a CPU-only version, user must configure in `Inference Backend` page.
            return None, None

        if backend not in available_backends():
            # Return directly if found backend is not within the available backends.
            return None, None

        """
        Retrieve runners by queries.

        For example, the queries of runners is as below.

        - backend: cuda
          backend_variant: None
          service: vllm
          service_version: 0.10.0
          platform: linux/amd64
        - backend: cann
          backend_variant: 910b
          service: vllm
          service_version: 0.10.0
          platform: linux/arm64
        """

        backend_variant = None
        service = get_backend(model).lower()
        # A blank backend version means "Auto", same as None. Legacy/migrated data
        # and API clients can store "", which would otherwise be used as an exact
        # version filter and match no runner at all.
        model_service_version = model.backend_version or None
        service_version = model_service_version

        # Default variant for some backends.
        if backend == "cann":
            if arch_family:
                backend_variant = get_ascend_cann_variant(arch_family)
            if not backend_variant:
                backend_variant = "910b"

        logger.info(
            f"_resolve_image query: backend={backend}, backend_variant={backend_variant}, service={service}, service_version={service_version}, platform={platform.system_arch()}, runtime_version={runtime_version}"
        )

        overrides = self._fetch_runner_overrides()
        runners = merged_backend_runners(
            overrides,
            backend=backend,
            backend_variant=backend_variant,
            service=service,
            service_version=model_service_version,
            platform=platform.system_arch(),
            with_deprecated=model_service_version is not None,
        )
        if not runners:
            # Return directly if there is not a valid runner.
            return None, None

        """
        Pick the appropriate backend version from among the multiple versions.

        For example, the content of runners is as below.

        [
            {
                "backend": "cuda",
                "versions": [
                    {
                        "version": "12.8",
                        ...
                    },
                    {
                        "version": "12.6",
                        ...
                    },
                    {
                        "version": "12.4",
                        ...
                    }
                ]
            }
        ]
        """

        backend_versioned_runners = runners[0].versions

        # Try to update backend version for server model.
        if backend_versioned_runners and len(backend_versioned_runners) > 0:
            service_version = _get_service_version_from_versioned_runner(
                backend_versioned_runners[0]
            )

        # Return directly if there is only one versioned backend.
        if len(backend_versioned_runners) == 1:
            return get_docker_image(backend_versioned_runners[0]), service_version

        # The runtime-match rule (newest <= host, same-major then oldest
        # fallbacks) is shared with cache-provider runtime_images.
        picked_version = pick_runtime_version(
            [candidate.version for candidate in backend_versioned_runners],
            runtime_version,
        )
        picked_runner = next(
            candidate
            for candidate in backend_versioned_runners
            if candidate.version == picked_version
        )
        service_version = _get_service_version_from_versioned_runner(picked_runner)
        return get_docker_image(picked_runner), service_version

    def _update_model_backend_service_version(
        self, service_version: Optional[str]
    ) -> None:
        """
        Update model backend (service) version back to server if not already set.

        This method is extracted from image resolution flow to be called from the upper
        layer after the version is detected.
        """
        if not service_version:
            return
        managed = get_model_instance_workloads(self._model_instance) is not None
        from gpustack.schemas.models import find_role

        spec = self._model_spec or self._model
        role = find_role(spec, getattr(self._model_instance, "role", None))
        independent_backend = role is not None and role.backend is not None
        try:
            if managed:
                self._update_model_instance(
                    self._model_instance.id, backend_version=service_version
                )
            if not self._model.backend_version:
                # A role's Auto resolution belongs on its instance. Writing
                # it onto the deployment would change the defaults its
                # siblings inherit, and would freeze this role's Auto choice.
                self._model.backend_version = service_version
                if (
                    not independent_backend
                    and not (role is not None and role.name == "router")
                    and getattr(self._model_instance, "pd_revision_id", None) is None
                ):
                    spec.backend_version = service_version
                    self._clientset.models.update(
                        spec.id, ModelUpdate(**spec.model_dump())
                    )
            if not managed and not self._model_instance.backend_version:
                self._update_model_instance(
                    self._model_instance.id, backend_version=service_version
                )
        except Exception as e:
            logger.error(
                f"Failed to update model service version {service_version}: {e}"
            )
            if managed:
                raise

    def _flatten_backend_param(self) -> List[str]:
        """
        Reduce ``backend_parameters`` to a flat argv-style token list.

        ``backend_parameters`` is semantically a concatenated argv: each element
        may be one token (``"--host"``, ``"0.0.0.0"``), one full
        ``--key value`` / ``--key=value`` string, or a whole pasted command line
        (``"--a 1 --b=2 --flag"``). ``flatten_to_argv`` recovers the underlying
        token stream uniformly.

        If the backend's ``parameter_format`` is set, each ``--key value(s)``
        cluster is normalized to that form (multi-value clusters always stay in
        space form — equal form can't safely express them).
        """
        rendered_router_parameters = getattr(
            self._model, "_rendered_router_parameters", None
        )
        if rendered_router_parameters is not None:
            return list(rendered_router_parameters)
        tokens = flatten_to_argv(self._model.backend_parameters or [])

        # Rendered, exactly as `env` values are (`_get_configured_env`). The
        # two halves of one deployment's configuration had different rules
        # until now: an env value could say `{{worker_ip}}` and get the
        # address, while the same placeholder in a parameter reached the engine
        # verbatim. Nothing justified the split — it was simply that `env` grew
        # the feature first.
        #
        # What makes it matter is the PD form. It seeds the recipe's own rows
        # into the role's parameter list so they can be edited like any other
        # row, and those rows are written in placeholders: a prefill's
        # connector carries `{{ports.kv_port}}`, a router's command carries
        # `{{worker_ip}}`. Submitting one unrendered puts
        # `{kv_connector:NixlConnector,...,{{kv_lease_duration}}}` on the
        # command line, and the launch fails to parse its own JSON.
        #
        # Token by token rather than over the joined string: `flatten_to_argv`
        # has already decided what a token is, and re-rendering the joined form
        # would give a value containing a space a second chance to be split.
        #
        # An unknown name survives verbatim with a warning (see `render`),
        # which is the right posture here: a user parameter may legitimately
        # contain `{{...}}` that is not ours, and blanking it would turn text
        # the user chose into a plausible-looking wrong value.
        injection = self._pd_injection()
        variables = self._template_variables()
        if injection is not None:
            variables.update(injection.variables)
        tokens = [
            render(token, variables, context="backend parameter") or token
            for token in tokens
        ]
        if injection is not None:
            tokens = injection.apply_kv_transfer_override(tokens)

        # PD defaults have already omitted options replaced or removed by the role.
        # Keep the rendered defaults tokenized, including connector JSON.
        pd_arguments = injection.args if injection else []
        if pd_arguments:
            tokens = pd_arguments + tokens

        parameter_format = self._parameter_format()
        if parameter_format is None or not tokens:
            return tokens

        return _normalize_param_format(tokens, parameter_format)

    def _leave_unless_wanted(self) -> None:
        """End this launch if the Server gave the replica up while it was prepared.

        That may take minutes, and with the network down nobody tells this process.
        Its GPU may be somebody else's by now, so this is asked right before the
        container is created. There is nothing to report: whoever gave the replica
        up knows.
        """
        launch = self._model_instance
        claim = getattr(launch, "computed_resource_claim", None)
        current = read_model_instance(
            self._clientset,
            launch.id,
            launch.name,
            # The GPUs of a pool go to somebody else as soon as they are given up.
            take_late=claim is None or not claim.gpu_uuids,
        )
        if (
            current is not None
            and (current.restart_count or 0) == (launch.restart_count or 0)
            and current.draining_since is None
            and model_instance_legacy_stop(current) is None
            and self._worker.id in member_worker_ids(current)
        ):
            return
        logger.info(
            "Model instance %s is not wanted here any more. Skipping its container.",
            launch.name,
        )
        sys.exit(1)

    def _transform_workload_plan(
        self, workload: WorkloadPlan, *, accelerator_free: bool = False
    ) -> Union[DockerWorkloadPlan, WorkloadPlan]:
        """
        If the deployer is docker, transform the generic WorkloadPlan to DockerWorkloadPlan,
        and fill the pause image and restart image with registry override.
        """
        if needs_recovery_launch_check(self._model_instance):
            current = self._clientset.model_instances.get(
                id=self._model_instance.id, use_cache=False
            )
            if (
                (current.restart_count or 0)
                != (self._model_instance.restart_count or 0)
                or current.state == ModelInstanceStateEnum.ERROR
                or current.draining_since is not None
                or model_instance_legacy_stop(current) is not None
                or self._worker.id not in member_worker_ids(current)
                or current.distributed_servers.group_recovery
                != self._model_instance.distributed_servers.group_recovery
            ):
                raise ModelInstanceStateError()
        elif (
            not accelerator_free
            and get_model_instance_workloads(self._model_instance) is None
        ):
            self._leave_unless_wanted()
        selector = instance_gpu_type_selector(self._model_instance, self._model)
        if selector is not None and not accelerator_free:
            # Hand the operator InstanceType name to the runtime; the
            # runtime's Kubernetes deployer owns queue admission from here.
            workload.instance_type = selector.type
            preferred = self._preferred_vgpu_indexes()
            if preferred:
                workload.annotations = {
                    **(workload.annotations or {}),
                    "device.gpustack.ai/accelerator.preferred-index": ",".join(
                        str(index) for index in preferred
                    ),
                }
        if not accelerator_free:
            self._set_required_accelerators(workload)
        if get_model_instance_workloads(self._model_instance) is None:
            labels = pod_log_labels(self._config, self._model_instance, self._worker.id)
            labels.update(pool_replica_labels(self._model_instance, self._config))
            if labels:
                workload.labels = {**(workload.labels or {}), **labels}
        return transform_workload_plan(self._config, workload, self._fallback_registry)

    def _local_gpu_assignment(self):
        instance = self._model_instance
        if getattr(instance, "worker_id", None) == self._worker.id:
            return instance
        servers = getattr(instance, "distributed_servers", None)
        return next(
            (
                member
                for member in getattr(servers, "subordinate_workers", None) or []
                if member.worker_id == self._worker.id
            ),
            None,
        )

    def _set_required_accelerators(self, plan: WorkloadPlan) -> None:
        """Kubernetes may allocate only the GPUs this Worker was assigned."""
        instance = self._model_instance
        claim = getattr(instance, "computed_resource_claim", None)
        if getattr(instance, "role", None) is None and getattr(
            claim, "non_model_workload", None
        ):
            # The recorded CPU-only placement wins even if an old binding
            # still lists GPU indexes.
            return
        pool_claim = self._device_pool_claim()
        if pool_claim is None and not _is_kubernetes_deployer():
            return
        assignment = self._local_gpu_assignment()
        claim = pool_claim or getattr(assignment, "computed_resource_claim", None)
        indexes = getattr(assignment, "gpu_indexes", None) or []
        uuids = (claim.gpu_uuids if claim else None) or {}
        annotations = dict(plan.annotations or {})
        allowed = getattr(claim, "operator_gpu_allowlist", None)
        if (
            pool_claim is None
            and allowed is None
            and getattr(self._model, "gpu_type_selector", None) is not None
        ):
            # A restarted gpu_type_selector Pod on an unpooled node should let
            # the operator pick any free GPU of the requested type instead of
            # refusing when another Pod took its previous card.
            return
        if pool_claim is None and allowed is not None:
            if indexes:
                uuids = {
                    index: uuids.get(index) or allowed.get(index) for index in indexes
                }
            else:
                if len(allowed) < max(1, len(claim.vram or {})):
                    raise RuntimeError(
                        "Not enough GPUs in the operator allocation allowlist."
                    )
                indexes = list(allowed)
                uuids = allowed
            annotations.pop("device.gpustack.ai/accelerator.preferred-index", None)
        if pool_claim or (indexes and all(uuids.get(index) for index in indexes)):
            selected = uuids.values() if pool_claim else (uuids[i] for i in indexes)
            annotations.pop(REQUIRED_ACCELERATOR_INDEX, None)
            annotations[REQUIRED_ACCELERATOR_ANNOTATION] = ",".join(sorted(selected))
        elif indexes:
            annotations.pop(REQUIRED_ACCELERATOR_ANNOTATION, None)
            annotations[REQUIRED_ACCELERATOR_INDEX] = ",".join(
                map(str, sorted(indexes))
            )
        else:
            return
        plan.annotations = annotations

    def _verify_local_pool_devices(self) -> None:
        if not getattr(getattr(self, "_model", None), "resource_pool_id", None):
            return
        assignment = self._local_gpu_assignment()
        claim = getattr(assignment, "computed_resource_claim", None)
        if getattr(claim, "device_pool", None) is not None:
            return
        if obstacle := gpu_memory.placement_obstacle(
            claim, getattr(assignment, "gpu_indexes", None) or []
        ):
            raise RuntimeError(obstacle)

    def _device_pool_claim(self) -> Optional[ComputedResourceClaim]:
        """The claim of a replica whose GPU the operator hands out of a pool."""
        instance = getattr(self, "_model_instance", None)
        claim = getattr(instance, "computed_resource_claim", None)
        if getattr(claim, "device_pool", None) is None:
            return None
        if not claim.gpu_uuids or not all(claim.gpu_uuids.values()):
            raise RuntimeError(
                "The GPU of a resource pool is not known by its UUID: refusing to "
                "deploy without naming it."
            )
        return claim

    def _preferred_vgpu_indexes(self) -> Optional[List[int]]:
        """Return healthy GPU indexes of the instance's GPU type when any matching
        GPU on this worker is in maintenance mode."""
        worker = getattr(self, "_worker", None)
        if worker is None:
            return None
        status = getattr(worker, "status", None)
        devices = (status and status.gpu_devices) or []
        if not devices:
            return None

        gpu_type = getattr(self._model_instance, "gpu_type", None)
        if gpu_type is None:
            distributed = getattr(self._model_instance, "distributed_servers", None)
            for sw in getattr(distributed, "subordinate_workers", None) or []:
                if sw.worker_id == worker.id and getattr(sw, "gpu_type", None):
                    gpu_type = sw.gpu_type
                    break

        if gpu_type is None:
            return None

        same_type = [gpu for gpu in devices if getattr(gpu, "type", None) == gpu_type]
        if not same_type:
            return None

        from gpustack.utils.gpu_config import is_gpu_in_maintenance

        eligible: List[int] = []
        has_maintenance = False
        for gpu in same_type:
            in_maintenance = is_gpu_in_maintenance(worker, gpu) or bool(
                getattr(gpu, "maintenance", None) and gpu.maintenance.enabled
            )
            if in_maintenance:
                has_maintenance = True
                continue
            if gpu.index is not None:
                eligible.append(gpu.index)

        if not has_maintenance or not eligible:
            return None
        return eligible


def _get_service_version_from_versioned_runner(
    backend_versioned_runner: BackendVersionedRunner,
) -> Optional[str]:
    """
    Get the service version from the backend versioned runner.

    Args:
        backend_versioned_runner:
            The backend versioned runner.
    Returns:
        The service version string, or None if not found.
    """
    try:
        return backend_versioned_runner.variants[0].services[0].versions[0].version
    except Exception as e:
        logger.error(
            f"Failed to get service version from backend versioned runner: {e}"
        )
        return None


def _major_version(version: Optional[str]) -> Optional[str]:
    """Extract the major version segment, e.g. '12' from 'v12.8'."""
    if not version:
        return None
    return version.removeprefix("v").split(".", 1)[0]


_CUDA_IMAGE_VERSION_PATTERN = re.compile(r"cuda(\d+)\.(\d+)")


def _parse_image_cuda_version(image: Optional[str]) -> Optional[str]:
    """Extract the CUDA ``major.minor`` from a runner image tag
    (``gpustack/runner:cuda12.9-...`` -> ``"12.9"``); None if the tag has none."""
    if not image:
        return None
    # Isolate the tag first so a registry/namespace segment carrying a cudaX.Y
    # (e.g. a mirror path) can't shadow the version in the actual tag.
    reference = image.split("/")[-1]
    if ":" not in reference:
        return None
    tag = reference.split(":", 1)[1]
    match = _CUDA_IMAGE_VERSION_PATTERN.search(tag)
    if not match:
        return None
    return f"{match.group(1)}.{match.group(2)}"


def build_shm_huge_advise_script() -> str:
    """Build a best-effort shell snippet to enable shmem THP (huge=advise)
    on a workload's private /dev/shm tmpfs mount."""
    return """if [ -d /dev/shm ] && command -v mount >/dev/null 2>&1; then
    if err=$(mount -o remount,huge=advise /dev/shm 2>&1); then
        echo "Enabled transparent huge pages (huge=advise) on /dev/shm"
    else
        echo "Warning: failed to remount /dev/shm with huge=advise: ${err}"
    fi
fi

"""


def is_ascend_310p(devices: GPUDevicesStatus) -> bool:
    """
    Check if the model instance is running on VLLM Ascend 310P.

    An empty device list is not a match: callers gate Ascend 310P specifics on
    this, and ``all()`` is vacuously true over nothing, so a model instance
    that named no device -- one scheduled by GPU type rather than by device
    index, for instance -- would be served as if it ran on 310P.
    """

    return bool(devices) and all(
        gpu.vendor == ManufacturerEnum.ASCEND.value
        and get_ascend_cann_variant(gpu.arch_family) == "310p"
        for gpu in devices
    )


def is_ascend_a5(devices: GPUDevicesStatus) -> bool:
    """
    Check if the model instance is running on Ascend A5 (Ascend 950).

    An empty device list is not a match, for the same reason as
    :func:`is_ascend_310p`.
    """

    return bool(devices) and all(
        gpu.vendor == ManufacturerEnum.ASCEND.value
        and get_ascend_cann_variant(gpu.arch_family) == "950"
        for gpu in devices
    )


def is_ascend(devices: GPUDevicesStatus) -> bool:
    """
    Check if all devices are Ascend.

    An empty device list is not a match, for the same reason as
    :func:`is_ascend_310p`.
    """

    return bool(devices) and all(
        getattr(gpu, "vendor", None) == ManufacturerEnum.ASCEND.value for gpu in devices
    )


def cal_distributed_parallelism_arguments(
    model_instance: ModelInstance,
) -> tuple[int, int]:
    counts = [len(model_instance.gpu_indexes or []) or 1]
    counts.extend(
        len(worker.gpu_indexes)
        for worker in model_instance.distributed_servers.subordinate_workers
    )
    tp, pp = distributed_ray_or_sglang_parallelism(counts)
    if len(set(counts)) > 1:
        logger.warning(
            "The number of GPUs selected for each worker is not equal (%s). "
            "Falling back to pipeline parallelism (TP=%s, PP=%s).",
            counts,
            tp,
            pp,
        )
    return tp, pp


def read_lora_max_rank(paths: List[str]) -> Optional[int]:
    """
    Read the max LoRA rank across adapter dirs' adapter_config.json.

    Returns the largest of each adapter's `r` and any `rank_pattern` values.
    Returns None when no readable rank is found, so callers can skip injecting
    --max-lora-rank and fall back to the engine default / user-provided value.
    """
    max_rank: Optional[int] = None
    for path in paths:
        if not path:
            continue
        config_path = os.path.join(path, "adapter_config.json")
        try:
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Skip reading LoRA rank from {config_path}: {e}")
            continue
        if not isinstance(data, dict):
            logger.warning(
                f"Skip reading LoRA rank from {config_path}: not a JSON object"
            )
            continue
        ranks = []
        if isinstance(data.get("r"), int):
            ranks.append(data["r"])
        # PEFT allows per-module overrides in rank_pattern that may exceed `r`.
        rank_pattern = data.get("rank_pattern")
        if isinstance(rank_pattern, dict):
            ranks.extend(
                value for value in rank_pattern.values() if isinstance(value, int)
            )
        if ranks:
            max_rank = max([max_rank, *ranks]) if max_rank is not None else max(ranks)
    return max_rank


def _refuse_unrendered_router(
    model, instance, *, command_rendered=False, allow_sglang_tokenizer=False
) -> None:
    """The same rule as `_refuse_unrendered`, at the second place it can break.

    A router does not go through the injector, so the injector's check never
    sees it. Its three rendered fields fail in three different ways, and only
    one of them is legible on its own:

      image_name   the container runtime rejects `{{runner_image}}` as an
                   invalid reference — an error that names the placeholder but
                   not why it has no value, several layers from the cause
      run_command  the router starts and forwards to the literal string as if
                   it were a host
      env          silent, exactly as on the engine side

    A custom backend version can resolve the engines' image correctly and still
    leave the router's unresolved, because `_resolve_image` reads
    `model.image_name` first and the catalog puts the placeholder there — the
    launch then fails at docker with `invalid reference format`.
    """
    from gpustack.worker.pd_injection import _ANY_PLACEHOLDER, PDInjectionError

    unrendered = []
    for field in ("image_name",) if command_rendered else ("image_name", "run_command"):
        value = str(getattr(model, field, "") or "")
        if field == "run_command":
            overrides = getattr(model, "_rendered_router_parameters", None) or []
            if overrides:
                value += " " + shlex.join(overrides)
        if field == 'run_command' and allow_sglang_tokenizer:
            from gpustack.worker.sglang_pd_router import TOKENIZER_TEMPLATE

            args = shlex.split(value)
            if args.count('--tokenizer-path') == 1:
                index = args.index('--tokenizer-path') + 1
                if index < len(args) and args[index] == TOKENIZER_TEMPLATE:
                    args[index] = ''
            value = shlex.join(args)
        for match in _ANY_PLACEHOLDER.finditer(value):
            unrendered.append(f"{field}={match.group(0)}")
    for name, value in sorted((getattr(model, "env", None) or {}).items()):
        for match in _ANY_PLACEHOLDER.finditer(str(value)):
            unrendered.append(f"{name}={match.group(0)}")

    if not unrendered:
        return

    raise PDInjectionError(
        f"The managed router for {instance.name} would start with "
        f"{len(unrendered)} unrendered value(s) — {', '.join(unrendered)}. "
        "`{{runner_image}}` in particular means the backend version in use "
        "has no image on this worker: check that the model's backend version "
        "exists and, if it is a custom one, that its image is pullable here."
    )


def _chat_templates_mount(server, declared: set) -> Optional[ContainerMount]:
    """Mount the worker's bundled chat_templates directory read-only in
    non-mirrored deployments when backend parameters reference it."""
    import posixpath

    if runtime_envs.GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT:
        return None
    config = getattr(server, "_config", None)
    data_dir = getattr(config, "data_dir", None)
    if not data_dir:
        return None
    raw_dir = f"{data_dir}/chat_templates"
    chat_templates_dir = posixpath.normpath(raw_dir)
    if chat_templates_dir in declared:
        return None
    model = getattr(server, "_model", None)
    params = getattr(model, "backend_parameters", None) or []
    if not any(chat_templates_dir in p or raw_dir in p for p in params):
        return None
    return ContainerMount(
        path=chat_templates_dir,
        mode=ContainerMountModeEnum.ROX,
    )


def _warn_removed_model_env(model: Model) -> None:
    model_env = getattr(model, "env", None) or {}
    if to_bool(model_env.get("GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES")):
        logger.warning(
            "Model %s sets GPUSTACK_APPLY_QWEN3_RERANKER_TEMPLATES, which is no "
            "longer supported and has no effect. Configure vLLM (>= 0.14.0) with "
            "--chat-template={data_dir}/chat_templates/qwen3_reranker.jinja "
            "(or qwen3_vl_reranker.jinja) instead.",
            getattr(model, "name", "<unknown>"),
        )
