"""Which deployments can put their engines to sleep, and how.

A sleeping engine keeps its process, its ports and its devices, and gives most
of its GPU memory back. vLLM and SGLang support that only when started for it,
and some configurations hold GPU memory they cannot take back and restore.

Where a sleeping engine keeps its weights is called its level: in host memory
(1), or nowhere, so that it reads them from disk again (2). vLLM is told each
time it goes to sleep. SGLang has to know when it starts.
"""

import hashlib
import json
import posixpath
import re
from typing import Any, Collection, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import unquote

from gpustack.schemas.inference_backend import is_built_in_backend_custom_version
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ModelInstance,
    ModelSpecBase,
    PoolSleepRefusal,
    ScalingStatus,
    get_backend,
    get_engine_version,
    is_image_or_video_model,
    is_omni_model,
)
from gpustack.utils.ascend_sleep import cannot_wake
from gpustack.utils.command import (
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    flatten_to_argv,
)
from gpustack.utils.gpu import is_whole_card_claim
from gpustack.utils.version import version_in_range
from gpustack.utils.vllm_topology import vllm_lb_mode

ENABLE_SLEEP_MODE = "--enable-sleep-mode"
VLLM_SLEEP_DEV_MODE_ENV = "VLLM_SERVER_DEV_MODE"
# These engine management APIs are called on the Worker-to-engine network.
ENGINE_SLEEP_MANAGEMENT_PATHS = frozenset(
    {
        "sleep",
        "wake_up",
        "is_sleeping",
        "collective_rpc",
        "reset_prefix_cache",
        "release_kv_cache_memory",
        "flush_cache",
        "release_memory_occupation",
        "resume_memory_occupation",
        "update_weights_from_disk",
    }
)


def is_engine_sleep_management_path(path: str) -> bool:
    """Identify management paths at model-proxy boundaries."""
    normalized = posixpath.normpath("/" + unquote(path.split("?", 1)[0]).lstrip("/"))
    return normalized.lower().split("/", 2)[1] in ENGINE_SLEEP_MANAGEMENT_PATHS


SGLANG_ENABLE_SLEEP = "--enable-memory-saver"
SGLANG_KEEP_WEIGHTS = "--enable-weights-cpu-backup"
SGLANG_ADMIN_API_KEY_ENV = "SGLANG_ADMIN_API_KEY"

# Minimum supported versions of the engines' Sleep APIs.
SLEEPING_ENGINES = {
    BackendEnum.VLLM.value: "0.10.0",
    BackendEnum.SGLANG.value: "0.5.12",
}
_SUPPORTED_ENGINES = {name: f">={first}" for name, first in SLEEPING_ENGINES.items()}

# Marks, in its ``adapter_state``, a replica created while its pool lets engines
# sleep. The scheduler passes that on to the Worker with the claim.
POOL_SLEEP_ADAPTER = "pool_sleep_v1"
# The vLLM releases that were seen on a real GPU to give their memory back for
# others to use, and to wake intact.
POOL_SLEEP_TESTED_VLLM_VERSIONS = frozenset({"0.34.0"})
_CUDA, _ASCEND = "cuda", "cann"
# The same for Ascend. vLLM 0.35.0 was not tried on GPUs of another kind.
POOL_SLEEP_TESTED_VLLM_VERSIONS_ASCEND = POOL_SLEEP_TESTED_VLLM_VERSIONS | {"0.35.0"}
# What SGLang releases its memory with exists for these only.
_SGLANG_DEVICE_TYPES = frozenset({_CUDA, "rocm"})
# How much longer an engine that has not answered anything yet may take on Ascend
# to answer before its sleep. It builds its graphs with the first answer: 19.67 s for a
# model of 0.6B, where the next one took 0.13 s.
FIRST_ANSWER_SECONDS = 120
# In the ``meta`` of a deployment: its model also reads images, video or audio.
TAKES_MEDIA = "takes_media"

# Each is more than one when several processes answer requests or share a replica.
_MULTI_PROCESS_PARAMETERS = {
    BackendEnum.VLLM: (
        ["data-parallel-size", "dp"],
        ["nnodes"],
        ["api-server-count"],
    ),
    BackendEnum.SGLANG: (
        ["data-parallel-size", "dp-size"],
        ["pipeline-parallel-size", "pp-size"],
        ["nnodes"],
        ["tokenizer-worker-num"],
    ),
}

_MULTI_GPU_PARAMETERS = (
    ["tensor-parallel-size", "tp"],
    ["pipeline-parallel-size", "pp"],
)

# What makes vLLM load an adapter or a draft model beside the model.
_VLLM_LORA_PARAMETERS = (
    "enable-lora",
    "lora-modules",
    "default-mm-loras",
    "qlora-adapter-name-or-path",
)
_VLLM_SPECULATIVE_PARAMETERS = (
    "speculative-config",
    "sc",
    "speculative-model",
    "spec-method",
    "spec-model",
    "spec-tokens",
)
_VLLM_ADAPTER_PARAMETERS = _VLLM_LORA_PARAMETERS + _VLLM_SPECULATIVE_PARAMETERS

# These replace the HTTP server the sleep control is part of, read what starts
# the engine from elsewhere, or share the weights with another process.
_SGLANG_INCOMPATIBLE_PARAMETERS = (
    "config",
    "elastic-ep-backend",
    "enable-http2",
    "encoder-only",
    "grpc-mode",
    "grpc-port",
    "smg-grpc-mode",
    "use-ray",
    "weight-cache-mode",
)
_SGLANG_INCOMPATIBLE_ENV = ("SGLANG_GRPC_PORT", "SGLANG_PLUGINS", "SGLANG_RUST_SERVER")
_SGLANG_KV_CACHE_PARAMETERS = (
    "enable-flexkv",
    "enable-hierarchical-cache",
    "enable-lmcache",
)
# SGLang reads the weights again with the loader for plain checkpoints only.
_SGLANG_READABLE_FORMATS = ("auto", "safetensors", "fastsafetensors", "pt")

UNSUPPORTED_BACKEND = "backend"
UNSUPPORTED_VERSION = "version"
UNSUPPORTED_SHARED_GPU = "shared_gpu"
UNSUPPORTED_DISTRIBUTED = "distributed"
UNSUPPORTED_COMMAND = "custom_command"
UNSUPPORTED_KV_CACHE = "extended_kv_cache"
UNSUPPORTED_DISABLED = "disabled_by_parameter"
UNSUPPORTED_MULTI_GPU = "multi_gpu"
UNSUPPORTED_PD = "disaggregation"
UNSUPPORTED_PARAMETER = "incompatible_parameter"
# Of a pool only. All but the first two of these turn out while an engine runs.
POOL_OBSTACLE_ACCELERATOR = "accelerator"
POOL_OBSTACLE_ANSWERS = "no_comparable_answers"
POOL_OBSTACLE_ADAPTERS = "adapters_look_like_base"
POOL_OBSTACLE_START = "does_not_start_with_sleep"
POOL_OBSTACLE_WAKING = "answers_change_after_waking"
# Of a Pod. These depend on how much its cluster lets it use, so an engine tries
# again each time.
POOL_OBSTACLE_POD_MEMORY = "pod_memory_limit"
POOL_OBSTACLE_POD_MEMORY_UNKNOWN = "pod_memory_unknown"
_TRIED_AGAIN = frozenset({POOL_OBSTACLE_POD_MEMORY, POOL_OBSTACLE_POD_MEMORY_UNKNOWN})

POOL_WARNING_ASCEND = "ascend"
POOL_WARNING_SGLANG = "sglang"
POOL_WARNING_ADAPTERS = "adapters"
POOL_WARNING_SPECULATIVE = "speculative"
POOL_WARNING_CONFIG = "config_file"
POOL_WARNING_IMAGE = "custom_image"
POOL_WARNING_ACCELERATOR = "untested_accelerator"
POOL_WARNING_VERSION = "untested_version"
POOL_WARNING_TEXT_ONLY = "only_text_checked"
# Of a pool that was set to let several engines sleep on one Ascend GPU, see
# ``limits_engines_on_gpu``.
POOL_WARNING_SEVERAL_ASLEEP = "several_asleep_on_ascend"


def vllm_supports_sleep_l2(version: Optional[str], device_type: Optional[str]) -> bool:
    """The engine can reload discarded weights using its collective RPC."""
    # The 0.10.2 endpoint can still use the V0 worker, which lacks reload_weights.
    # The Ascend worker needs the NPU implementation verified to reload weights.
    minimum = "0.35.0" if device_type == _ASCEND else "0.11.0"
    return version_in_range(version or "", f">={minimum}") is True


def vllm_reuses_sleep_backup(
    version: Optional[str], device_type: Optional[str]
) -> bool:
    """The CUDA allocator can reuse its CPU buffers after a level-1 wake."""
    # Older CUDA versions free those buffers in wake_up. Other versions and
    # devices reserve the full next offload unless reuse is known.
    return device_type == _CUDA and version_in_range(version or "", ">=0.34.0") is True


def sglang_sleep_keys(
    parameters: List[str],
    env: Optional[Dict[str, str]],
    version: Optional[str],
    *,
    tokenized: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """The ordinary API key and the separate key used by sleep management."""
    api = find_last_parameter(parameters, ["api-key"], tokenized=tokenized)
    admin = find_last_parameter(parameters, ["admin-api-key"], tokenized=tokenized)
    if admin is None and version_in_range(version or "", ">=1.0.0") is True:
        admin = (env or {}).get(SGLANG_ADMIN_API_KEY_ENV)
    return api, admin


def sglang_requires_sleep_admin_key(version: Optional[str]) -> bool:
    """Whether offloading itself requires an administrator key."""
    # Unknown versions may implement the 1.x admin_force policy.
    return version_in_range(version or "", "<1.0.0.dev0") is not True


def sleep_enabled(model: Any) -> bool:
    policy = getattr(model, "autoscaling_policy", None)
    return policy is not None and policy.sleep is not None and policy.sleep.enabled


def sleep_obstacle(
    model: ModelSpecBase, any_version_name: bool = False
) -> Optional[str]:
    """Why the engines of a deployment cannot sleep.

    Args:
        model: Its configuration. For one role of a PD deployment, the one
            ``role_effective_model`` returns.
        any_version_name: Whether to allow a version that is no number, like the
            name a user gave to an image.

    Returns:
        One of the ``UNSUPPORTED_*`` codes, None when they can.
    """
    backend = get_backend(model)
    if backend not in _SUPPORTED_ENGINES or (
        is_image_or_video_model(model)
        if backend == BackendEnum.SGLANG
        else is_omni_model(model)
    ):
        return UNSUPPORTED_BACKEND
    version = get_engine_version(model)
    known = version_in_range(version, _SUPPORTED_ENGINES[backend]) if version else True
    if known is False or (known is None and not any_version_name):
        return UNSUPPORTED_VERSION
    selector = model.gpu_type_selector
    if selector is not None and not is_whole_card_claim(selector):
        return UNSUPPORTED_SHARED_GPU
    parameters = model.backend_parameters or []
    if (backend == BackendEnum.VLLM and vllm_lb_mode(parameters) != "internal") or any(
        (find_last_int_parameter(parameters, names) or 1) > 1
        for names in _MULTI_PROCESS_PARAMETERS[backend]
    ):
        return UNSUPPORTED_DISTRIBUTED
    if model.run_command:
        return UNSUPPORTED_COMMAND
    if model.extended_kv_cache is not None and model.extended_kv_cache.enabled:
        return UNSUPPORTED_KV_CACHE
    if backend == BackendEnum.SGLANG:
        return _sglang_obstacle(model, parameters)
    if _is_switched_off(parameters):
        return UNSUPPORTED_DISABLED
    return None


def non_pool_sleep_obstacle(
    model: ModelSpecBase, device_types: Collection[str] = ()
) -> Optional[str]:
    """Validate standard Sleep against the accelerator types known so far."""
    types = set(device_types)
    ascend = types == {_ASCEND}
    if obstacle := sleep_obstacle(model, any_version_name=ascend):
        return obstacle
    if types and types != {_CUDA}:
        if not ascend or get_backend(model) != BackendEnum.VLLM:
            return POOL_OBSTACLE_ACCELERATOR
        if cannot_wake(
            model.backend_parameters or [], model.env, get_engine_version(model)
        ):
            return UNSUPPORTED_PARAMETER
    return None


def pool_sleep_obstacle(
    model: ModelSpecBase, device_types: Collection[str] = ()
) -> Optional[str]:
    """Why an engine of a resource pool has to stop instead of sleeping.

    Only what cannot work is an obstacle. What is known to go wrong at times is
    said by ``pool_sleep_warnings`` and left to the user, because an engine that
    does not sleep and wake as it should is stopped.

    Args:
        device_types: Of the GPUs it runs on, as far as they are known.

    Returns:
        One of the ``UNSUPPORTED_*`` or ``POOL_OBSTACLE_*`` codes, None when it
        can sleep.
    """
    if obstacle := sleep_obstacle(model, any_version_name=True):
        return obstacle
    if get_backend(model) == BackendEnum.SGLANG and not (
        _SGLANG_DEVICE_TYPES.issuperset(device_types)
    ):
        return POOL_OBSTACLE_ACCELERATOR
    if any(
        (find_last_int_parameter(model.backend_parameters or [], names) or 1) > 1
        for names in _MULTI_GPU_PARAMETERS
    ):
        # Each replica of a pool gets exactly one GPU.
        return UNSUPPORTED_MULTI_GPU
    if _ASCEND in device_types and cannot_wake(
        model.backend_parameters or [], model.env, get_engine_version(model)
    ):
        return UNSUPPORTED_PARAMETER
    if not has_comparable_answers(model):
        return POOL_OBSTACLE_ANSWERS
    return None


def answers_slowly_at_first(device_type: Optional[str]) -> bool:
    """Whether the first answer of an engine takes much longer than all others."""
    return device_type == _ASCEND


def limits_engines_on_gpu(device_type: Optional[str]) -> bool:
    """Whether engines that sleep on a GPU can keep another one from starting there,
    however much memory is free.

    An NPU has a fixed number of streams, and an engine keeps its own while it sleeps.
    With two of them asleep, a third one ends with EE1023, "Too many streams".
    """
    return device_type == _ASCEND


def gpu_warning(device_type: str) -> Optional[str]:
    """What to say about sleep on a type of GPU, whatever engine runs there."""
    if device_type == _CUDA:
        return None
    return POOL_WARNING_ASCEND if device_type == _ASCEND else POOL_WARNING_ACCELERATOR


def pool_sleep_warnings(
    model: ModelSpecBase, device_types: Collection[str] = ()
) -> List[str]:
    """What is known to go wrong when such an engine sleeps, the worst first.

    Args:
        device_types: Of the GPUs it may run on.

    Returns:
        ``POOL_WARNING_*`` codes. The documentation has the reports behind each.
    """
    of_gpus = {gpu_warning(kind) for kind in device_types}
    sglang = get_backend(model) == BackendEnum.SGLANG
    parameters = model.backend_parameters or []
    given = _vllm_options(parameters)
    version = get_engine_version(model)
    only_ascend = set(device_types) == {_ASCEND}
    speculative = model.speculative_config is not None and (
        model.speculative_config.enabled
    )
    found = {
        POOL_WARNING_ASCEND: POOL_WARNING_ASCEND in of_gpus,
        POOL_WARNING_SGLANG: sglang,
        POOL_WARNING_ADAPTERS: bool(model.lora_list)
        or not given.isdisjoint((*_VLLM_LORA_PARAMETERS, "lora-paths")),
        POOL_WARNING_SPECULATIVE: speculative
        or not given.isdisjoint(
            (*_VLLM_SPECULATIVE_PARAMETERS, "speculative-algorithm")
        ),
        POOL_WARNING_CONFIG: not sglang and "config" in given,
        POOL_WARNING_IMAGE: is_built_in_backend_custom_version(
            get_backend(model), version, model.image_name
        ),
        POOL_WARNING_ACCELERATOR: POOL_WARNING_ACCELERATOR in of_gpus,
        POOL_WARNING_VERSION: not sglang
        and not model.image_name
        and version is not None
        and version
        not in (
            POOL_SLEEP_TESTED_VLLM_VERSIONS_ASCEND
            if only_ascend
            else POOL_SLEEP_TESTED_VLLM_VERSIONS
        ),
        POOL_WARNING_TEXT_ONLY: _takes_media(model),
    }
    return [code for code, applies in found.items() if applies]


def _takes_media(model: ModelSpecBase) -> bool:
    meta = getattr(model, "meta", None) or {}
    kinds = meta.get("input_modalities")
    return bool(meta.get(TAKES_MEDIA)) or (
        isinstance(kinds, list) and any(kind != "text" for kind in kinds)
    )


def may_not_know_sleep(model: ModelSpecBase, device_types: Collection[str]) -> bool:
    """Whether an engine may turn out not to start with the options for sleep.

    That is so for an image GPUStack does not provide, and on GPUs for which it
    provides engines that were not seen to sleep.
    """
    return any(kind != _CUDA for kind in device_types) or (
        is_built_in_backend_custom_version(
            get_backend(model), get_engine_version(model), model.image_name
        )
    )


def refuse_pool_sleep(model: ModelSpecBase, code: str) -> PoolSleepRefusal:
    """Remember that the engines of a deployment turned out not to sleep.

    It holds until the deployment changes in a way that may make a difference:
    its image, version, model, parameters, environment variables, adapters,
    speculative decoding or pool.
    """
    return PoolSleepRefusal(
        code=code,
        version=get_engine_version(model) or None,
        spec=_pool_sleep_spec(model),
    )


def pool_sleep_mark(model: ModelSpecBase) -> Dict[str, Any]:
    """What to note at a replica, to tell later whether it was started with what
    the deployment says by then."""
    return {"spec": _pool_sleep_spec(model)}


def tells_of_pool_sleep(model: ModelSpecBase, instance: Any) -> bool:
    """Whether what a replica does is true of the deployment as it is now.

    One that was started before an edit goes on running as it was.
    """
    mark = (instance.adapter_state or {}).get(POOL_SLEEP_ADAPTER) or {}
    current = _pool_sleep_spec(model)
    if mark.get("spec", current) != current:
        return False
    # A deployment that named no version has the one that ran by the time it does.
    ran = instance.backend_version
    return not ran or ran == get_engine_version(model)


def drop_outdated_sleep(model: Any) -> Optional[ScalingStatus]:
    """The state of a deployment without what no longer holds of its engines.

    It has to be dropped, or it would hold again when an edit is taken back, or
    when the version of an unpinned engine is filled in.

    Returns:
        None if there is nothing to drop.
    """
    status = getattr(model, "scaling_status", None)
    if status is None:
        return None
    outdated = {
        name: None
        for name in ("pool_sleep_refusal", "pool_wake_mismatch")
        if getattr(status, name) is not None
        and not _still_holds(model, getattr(status, name))
    }
    return status.model_copy(update=outdated) if outdated else None


def answered_differently(model: Any) -> bool:
    """Whether the last engine of a deployment that woke gave another answer than
    before its sleep."""
    status = getattr(model, "scaling_status", None)
    return status is not None and _still_holds(model, status.pool_wake_mismatch)


def pool_sleep_refused(model: Any) -> Optional[str]:
    """The code of what was remembered, None if nothing is or if the image, the
    version, or whatever else it depends on is another one by now.

    What may go better the next time is no reason not to try, see
    ``pool_sleep_failed``.
    """
    code = _remembered(model)
    return None if code in _TRIED_AGAIN else code


def pool_sleep_failed(model: Any) -> Optional[str]:
    """Why an engine of a deployment stopped the last time instead of sleeping,
    None if it slept or if it is not to try again."""
    code = _remembered(model)
    return code if code in _TRIED_AGAIN else None


def _remembered(model: Any) -> Optional[str]:
    status = getattr(model, "scaling_status", None)
    refusal = status.pool_sleep_refusal if status is not None else None
    return refusal.code if _still_holds(model, refusal) else None


def _still_holds(model: Any, seen: Optional[PoolSleepRefusal]) -> bool:
    """Whether what was seen of a deployment is true of it as it is now."""
    return (
        seen is not None
        and seen.spec == _pool_sleep_spec(model)
        and seen.version == (get_engine_version(model) or None)
    )


def _pool_sleep_spec(model: ModelSpecBase) -> str:
    speculative = model.speculative_config
    env_hash = hashlib.sha256(
        json.dumps(sorted((model.env or {}).items()), default=str).encode()
    ).hexdigest()
    parts = [
        get_backend(model),
        model.image_name,
        model.backend_parameters or [],
        [
            item.model_dump(mode="json", exclude_none=True)
            for item in model.lora_list or []
        ],
        model.model_source_key,
        (
            speculative.model_dump(mode="json", exclude_none=True)
            if speculative is not None and speculative.enabled
            else None
        ),
        model.resource_pool_id,
        env_hash,
    ]
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def sleeps_in_pool(instance: Any) -> bool:
    """Whether a replica is started so that it can sleep for its pool."""
    claim = getattr(instance, "computed_resource_claim", None)
    return claim is not None and bool(claim.pool_sleep)


def _sglang_obstacle(model: ModelSpecBase, parameters: List[str]) -> Optional[str]:
    if model.roles:
        return UNSUPPORTED_PD
    selector = model.gpu_selector
    if (selector is not None and (selector.gpus_per_replica or 1) > 1) or (
        find_last_int_parameter(parameters, ["tensor-parallel-size", "tp-size"]) or 1
    ) > 1:
        # What the GPUs agreed on to exchange data does not survive the memory
        # being replaced, see fzyzcjy/torch_memory_saver#88.
        return UNSUPPORTED_MULTI_GPU
    if _has_any(parameters, _SGLANG_KV_CACHE_PARAMETERS):
        return UNSUPPORTED_KV_CACHE
    if _has_any(parameters, _SGLANG_INCOMPATIBLE_PARAMETERS) or any(
        (model.env or {}).get(name) for name in _SGLANG_INCOMPATIBLE_ENV
    ):
        return UNSUPPORTED_PARAMETER
    return None


def _has_any(parameters: List[str], names: Iterable[str]) -> bool:
    given = {
        token.partition("=")[0].lstrip("-").replace("_", "-")
        for token in flatten_to_argv(parameters)
        if token.startswith("--")
    }
    return not given.isdisjoint(names)


def _vllm_options(parameters: List[str]) -> Set[str]:
    """The options given, without dashes.

    vLLM has short names for some, and takes ``--option.key value`` for one field
    of an option that is an object.
    """
    return {
        re.split(r"[=.]", token, maxsplit=1)[0].lstrip("-").replace("_", "-")
        for token in flatten_to_argv(parameters)
        if token.startswith("-")
    }


def _is_switched_off(parameters: List[str]) -> bool:
    names = ["enable-sleep-mode"]
    negative = ["no-enable-sleep-mode"]
    return (
        find_parameter(parameters, names + negative) is not None
        or find_bool_parameter(parameters, negative)
    ) and not find_bool_parameter(
        parameters, names, last_wins=True, negative_param_names=negative
    )


def launched_for_sleep(instance: ModelInstance) -> bool:
    """Whether GPUStack injected a native Sleep flag at launch."""
    parameters = instance.injected_backend_parameters or []
    return any(
        find_bool_parameter(parameters, flag.removeprefix('--'), last_wins=True)
        for flag in (ENABLE_SLEEP_MODE, SGLANG_ENABLE_SLEEP)
    )


def reads_weights_twice(model: ModelSpecBase, instance: ModelInstance) -> bool:
    """Whether the engine loads all its weights again when asked to.

    It does so for the model only. An adapter or a draft model would come back
    empty, so such an engine has to keep its weights in host memory.
    """
    if instance.mounted_loras or (
        model.speculative_config is not None and model.speculative_config.enabled
    ):
        return False
    parameters = model.backend_parameters or []
    if get_backend(model) != BackendEnum.SGLANG:
        # A config file may name an adapter or a draft model as well.
        return _vllm_options(parameters).isdisjoint(
            (*_VLLM_ADAPTER_PARAMETERS, "config")
        )
    load_format = find_last_parameter(parameters, ["load-format", "load_format"])
    return (load_format or "auto") in _SGLANG_READABLE_FORMATS and not _has_any(
        parameters, ("lora-paths", "quantization", "speculative-algorithm")
    )


def has_comparable_answers(model: ModelSpecBase) -> bool:
    """Whether an answer tells that the engine still has its weights."""
    categories = set(model.categories or [])
    return not categories or not categories.isdisjoint(
        (CategoryEnum.LLM, CategoryEnum.EMBEDDING, CategoryEnum.RERANKER)
    )
