"""Import deployment recipes from vLLM recipes, the SGLang cookbook and the
Hygon inference cookbook.

Writes ``gpustack/assets/model-recipes.yaml``, the packaged recipe document the
server serves. Upstream configurations are reused as rendered: vLLM recipes'
JSON API already expands every hardware x strategy x checkpoint into a launch
command, the SGLang cookbook exports the command each of its cells renders for
`sglang serve`, and the Hygon cookbook documents verified `vllm serve` and
`sglang serve` launches for Hygon DCU hardware. The same build adds GPUStack
profiles and standalone models from ``recipes/``. Use ``--build-only`` to
refresh those profiles offline. For upstream configurations:

- the upstream hardware id becomes the GPU match in ``recipes/hardware.yaml``;
- the flags GPUStack sets itself (model, host, port, rendezvous) are dropped;
- a recipe's optional features are split out of the command, so they can be
  toggled;
- every checkpoint gets the ``config.json`` fingerprint the server identifies
  local models by.

Filtering, recorded per entry in the report:

- checkpoints in ``hack/recipes/excluded-checkpoints.yaml`` are omitted from
  both upstream imports and the configurations kept from previous syncs;
- hardware GPUStack does not run on, or not mapped, is skipped;
- configurations that need a nightly build or a non-release image are skipped:
  an image tag carries the version a GPUStack backend version stands in for, and
  ``latest`` the newest release when the upstream was read. A vLLM launch on a
  non-release image, as a model's first-day image, is taken when its recipe
  names the vLLM release it runs on (``min_vllm_version``), outside Ascend; it
  asks for that release, and GPUStack offers it where it ships one;
- a model not yet in the document is added only when its Hugging Face repository
  was created within ``--window-days`` (``--omni-window-days`` for an image,
  video or speech model), or when a ``--catalog`` names one of its
  checkpoints: the catalog's models are deployed through their recipes, so
  they take upstream configurations whatever their age. A model already in the
  document keeps updating whatever its age, and one upstream no longer carries
  is kept as last synced, as are an upstream's configurations of a model it no
  longer carries while another upstream still does.

Usage:
    python hack/import_recipes.py --sglang <checkout> --sglang-release VERSION
        [--output PATH]
"""

import argparse
import datetime
import hashlib
import io
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Union,
)

import httpx
import yaml
from packaging.specifiers import SpecifierSet
from PIL import Image, ImageOps
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    TypeAdapter,
    field_validator,
    model_validator,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gpustack.schemas.recipes import (  # noqa: E402
    RecipeContributor,
    RecipeDisaggregation,
    RecipeOrigin,
    RecipeVariant,
    public_env,
)
from gpustack.server.sources.core import MAX_SOURCE_BYTES  # noqa: E402
from gpustack.utils.recipes import (  # noqa: E402
    MAINTAINED_RECIPE_SOURCE as SOURCE_GPUSTACK,
    MODELSLIM_DESCRIPTION,
    declares_quantization,
    external_repos,
    model_fingerprint,
    model_stem,
    quantization_bases,
    quantization_key,
)
from gpustack.validation.recipe_disaggregation import (  # noqa: E402
    validate_recipe_disaggregation,
    validate_recipe_document,
)
from hack.recipe_tuning import (  # noqa: E402
    ENGINE_PARALLEL_FLAGS,
    PARALLEL_SWITCH,
    parallel_sizes,
    parallel_switch_enabled,
    required_gpus,
)

logger = logging.getLogger("import_recipes")

DEFAULT_OUTPUT = REPOSITORY_ROOT / "gpustack" / "assets" / "model-recipes.yaml"
PD_MODES_FILE = REPOSITORY_ROOT / "gpustack" / "assets" / "pd-modes.yaml"
HF_CATALOG = DEFAULT_OUTPUT.with_name("model-catalog.yaml")
MS_CATALOG = DEFAULT_OUTPUT.with_name("model-catalog-modelscope.yaml")
DEFAULT_CATALOGS = [HF_CATALOG, MS_CATALOG]
MAINTAINED_DIR = REPOSITORY_ROOT / "recipes"
HARDWARE_FILE = MAINTAINED_DIR / "hardware.yaml"
IMPORT_CONFIG = REPOSITORY_ROOT / "hack" / "recipes"
EXCLUDED_CHECKPOINTS_FILE = IMPORT_CONFIG / "excluded-checkpoints.yaml"
MODELSCOPE_FILE = IMPORT_CONFIG / "modelscope.yaml"
LOGOS_FILE = IMPORT_CONFIG / "logos.yaml"
# Served at /static/catalog_icons, like the catalog's own icons.
ICON_DIR = REPOSITORY_ROOT / "static" / "catalog_icons"
PROVIDER_ICONS = "providers"

VLLM_API = "https://recipes.vllm.ai"
SGLANG_REPO_URL = "https://github.com/sgl-project/sglang"
SGLANG_COOKBOOK_URL = "https://docs.sglang.io/cookbook/intro"
HYGON_REPO_URL = "https://github.com/HYGON-AI/inference-cookbook-das"
HF_ENDPOINT = "https://huggingface.co"
MODELSCOPE_ENDPOINT = "https://modelscope.cn"

SCHEMA_VERSION = 1

SOURCE_VLLM = "vllm-recipes"
SOURCE_VLLM_OMNI = "vllm-omni"
SOURCE_SGLANG = "sgl-cookbook"
SOURCE_HYGON = "hygon-cookbook"

VERIFIED = "upstream-verified"
SUPPORTED = "upstream-supported"
PROVIDED = "upstream-provided"

SINGLE_NODE = "single_node"
MULTI_NODE = "multi_node"
PD_CLUSTER = "pd_cluster"

# Upstream's KV connector and router, as the GPUStack PD mode that sets the
# same pair up itself.
PD_MODES = {
    ("nixl", "vllm"): "vllm-nixl",
    ("mooncake", "vllm"): "vllm-mooncake",
}

# What a PD mode wires up for each role: the KV connector, the ports and the
# side channel, and the cards the member sees.
PD_FLAGS = {"--kv-transfer-config", "--port", "--host"}
PD_ENV = {
    "VLLM_NIXL_SIDE_CHANNEL_HOST",
    "VLLM_NIXL_SIDE_CHANNEL_PORT",
    "UCX_NET_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "VLLM_MOONCAKE_BOOTSTRAP_PORT",
}

# Flags GPUStack sets for every deployment; a recipe's value would fight its own.
# Mapped to whether the flag takes a value.
PLATFORM_FLAGS = {
    "vLLM": {
        "--model": True,
        "--host": True,
        "--port": True,
        "--served-model-name": True,
        "--nnodes": True,
        "--node-rank": True,
        "--master-addr": True,
        "--master-port": True,
        "--headless": False,
        "--data-parallel-address": True,
        "--data-parallel-rpc-port": True,
        "--data-parallel-start-rank": True,
    },
    "SGLang": {
        "--model-path": True,
        "--model": True,
        "--host": True,
        "--port": True,
        "--served-model-name": True,
        "--nnodes": True,
        "--node-rank": True,
        "--dist-init-addr": True,
    },
}

# Env a multi-node or a host-specific launch wires to the local network.
PLATFORM_ENV = {
    "GLOO_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME",
    "HCCL_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "VLLM_HOST_IP",
}

# Release images only: the version in the tag is what a GPUStack backend
# version stands in for. Anything else (nightly, a model-named tag, another
# registry) runs code no GPUStack backend version carries.
RELEASE_IMAGES = (
    re.compile(
        r"^vllm/vllm-(?:openai|omni)(?:-rocm)?:(?:latest|v(?P<version>\d+\.\d+\.\d+\S*))$"
    ),
    re.compile(
        r"^quay\.io/ascend/vllm-ascend:v(?P<version>\d+\.\d+\.\d+(?:rc\d+)?)(?:-[A-Za-z0-9]+)?$"
    ),
    # A release's CUDA or ROCm build, e.g. v0.5.23-cu130, v0.5.23-rocm720-mi35x.
    re.compile(
        r"^lmsysorg/sglang(?:-rocm)?:(?:latest|v(?P<version>\d+\.\d+\.\d+(?:\.post\d+)?)"
        r"(?:-[\w.]+)*)$"
    ),
)


# The cookbook's modes, as the orientation and the strategy label they are.
SGLANG_MODES = {
    "balanced": "balanced",
    "low-latency": "latency",
    "high-throughput": "throughput",
}
SGLANG_MODE_LABELS = {
    "balanced": "Balanced",
    "low-latency": "Low Latency",
    "high-throughput": "High Throughput",
    "default": "Default",
}

TASK_CATEGORIES = {
    "text": "llm",
    "multimodal": "llm",
    "embedding": "embedding",
}

# What a vLLM-Omni task generates, as the GPUStack category serving it. One
# not listed, speech to speech (a2a), has none.
OMNI_TASK_CATEGORIES = {
    "t2i": "image",
    "i2i": "image",
    "t2v": "video",
    "i2v": "video",
    "ti2v": "video",
    "t2a": "text_to_speech",
}

# A task's name where upstream gives none.
OMNI_TASK_LABELS = {
    "t2i": "Text to Image",
    "i2i": "Image to Image",
    "t2v": "Text to Video",
    "i2v": "Image to Video",
    "ti2v": "Text and Image to Video",
    "t2a": "Text to Audio",
}

# A path upstream leaves to the operator, e.g. /path/to/MiniMax-H3.
PLACEHOLDER_PATH = "/path/to/"

# A deploy config named by its place in a vllm-omni checkout. vllm-omni finds
# one named by its file name alone in the package's own deploy directory,
# wherever it runs from.
OMNI_DEPLOY_CONFIG = re.compile(r"^(--deploy-config=)vllm_omni/deploy/([^/]+)$")


def is_omni(recipe: Dict[str, Any]) -> bool:
    return "omni" in ((recipe.get("meta") or {}).get("tasks") or [])


def omni_tasks(recipe: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The tasks of an omni recipe GPUStack serves, each with the ``key``
    upstream renders it by and its ``label``."""
    tasks = []
    for raw in (recipe.get("omni") or {}).get("tasks") or []:
        task = {"id": raw} if isinstance(raw, str) else dict(raw)
        if task.get("id") not in OMNI_TASK_CATEGORIES:
            continue
        task["key"] = task.get("key") or task["id"]
        task["label"] = task.get("label") or OMNI_TASK_LABELS[task["id"]]
        tasks.append(task)
    return tasks


def omni_images(
    recipe: Dict[str, Any],
    variant: Dict[str, Any],
    task: Dict[str, Any],
    hardware_id: Optional[str],
    vendor: Optional[str],
) -> List[str]:
    """The images an omni configuration may run in: the most specific of the
    task's, the variant's and the model's, on its hardware. An image named per
    vendor or per CUDA build is the hardware's vendor's, or, on any hardware,
    every one named; so is one named by anything else, e.g. a CUDA build."""
    model = recipe.get("model") or {}
    levels = (task, variant, model)
    declared = [
        ((level.get("hardware_overrides") or {}).get(hardware_id) or {}).get(
            "docker_image"
        )
        for level in levels
    ] + [level.get("docker_image") for level in levels]
    image = next((i for i in declared if i), None)
    if isinstance(image, dict):
        if vendor and image.get(vendor):
            return [str(image[vendor])]
        return [str(i) for i in image.values() if i]
    return [image] if image else []


def omni_floors() -> Dict[str, str]:
    """The lowest vLLM version GPUStack runs vLLM-Omni with, per vendor: that
    of the runner images that ship it. A vendor with none serves no omni
    model."""
    from gpustack_runner import list_runners
    from gpustack_runtime.detector import ManufacturerEnum, manufacturer_to_backend
    from packaging.version import Version

    versions: Dict[str, List[str]] = {}
    for runner in list_runners(service="vllm"):
        if any("omni" in name for name in (runner.dependencies or {})):
            versions.setdefault(runner.backend, []).append(runner.service_version)
    floors = {}
    for vendor in ManufacturerEnum:
        shipped = versions.get(manufacturer_to_backend(vendor)) or []
        if shipped:
            floors[vendor.value] = min(shipped, key=Version)
    return floors


# --- fetching ----------------------------------------------------------------


class Fetcher:
    """GET with retries and an optional on-disk cache, so a rerun is cheap."""

    def __init__(self, cache_dir: Optional[Path], hf_token: Optional[str]):
        self._cache_dir = cache_dir
        self._hf_token = hf_token
        self._client = httpx.Client(
            timeout=30, follow_redirects=True, headers={"User-Agent": "gpustack"}
        )

    def _cache_path(self, url: str) -> Optional[Path]:
        if not self._cache_dir:
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self._cache_dir / digest

    def get_bytes(self, url: str) -> Optional[bytes]:
        """The body at ``url``, or None when it does not exist or cannot be read."""
        cache = self._cache_path(url)
        if cache and cache.exists():
            return cache.read_bytes() or None

        headers = {}
        if self._hf_token and url.startswith(HF_ENDPOINT):
            headers["Authorization"] = f"Bearer {self._hf_token}"

        body = b""
        for attempt in range(4):
            try:
                response = self._client.get(url, headers=headers)
                if response.status_code in (401, 403, 404, 422):
                    break
                response.raise_for_status()
                body = response.content
                break
            except httpx.HTTPError as e:
                if attempt == 3:
                    logger.warning(f"giving up on {url}: {e}")
                    return None
                time.sleep(2**attempt)

        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
        return body or None

    def get_json(self, url: str) -> Optional[Any]:
        """The JSON at ``url``, or None when it does not exist or cannot be read."""
        body = self.get_bytes(url)
        try:
            return json.loads(body) if body else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def put_json(self, url: str, payload: Dict[str, Any]) -> Optional[Any]:
        """The JSON a PUT of ``payload`` to ``url`` answers, as a search API
        does; cached by URL and payload."""
        data = json.dumps(payload, sort_keys=True)
        cache = self._cache_path(f"PUT {url} {data}")
        if cache and cache.exists():
            body = cache.read_bytes()
        else:
            body = b""
            for attempt in range(4):
                try:
                    response = self._client.put(
                        url, content=data, headers={"Content-Type": "application/json"}
                    )
                    response.raise_for_status()
                    body = response.content
                    break
                except httpx.HTTPError as e:
                    if attempt == 3:
                        logger.warning(f"giving up on {url}: {e}")
                        return None
                    time.sleep(2**attempt)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(body)
        try:
            return json.loads(body) if body else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None


@dataclass
class HubInfo:
    created_at: Optional[datetime.date] = None
    fingerprint: Optional[str] = None
    quantization_key: Optional[str] = None
    licenses: List[str] = field(default_factory=list)
    parameters: Optional[int] = None
    base_repo_id: Optional[str] = None
    on_modelscope_only: bool = False


def fetch_hub_info(
    fetcher: Fetcher, repo_id: str, on_modelscope: bool = False
) -> HubInfo:
    """What the hub says of ``repo_id``. A checkpoint deployed from ModelScope
    has its metadata and files read there where Hugging Face does not serve
    them, its id being a ModelScope one; a config naming no quantization is
    read with the ModelSlim description beside it, if any."""
    if on_modelscope and repo_id.lower().startswith("hygon/"):
        info = HubInfo()
        config = None
    else:
        info = _hub_metadata(fetcher.get_json(f"{HF_ENDPOINT}/api/models/{repo_id}"))
        files = f"{HF_ENDPOINT}/{repo_id}/resolve/main"
        config = fetcher.get_json(f"{files}/config.json")
    if not isinstance(config, dict) and on_modelscope:
        files = f"{MODELSCOPE_ENDPOINT}/models/{repo_id}/resolve/master"
        config = fetcher.get_json(f"{files}/config.json")
        if isinstance(config, dict):
            info.on_modelscope_only = info.created_at is None
            if info.created_at is None:
                _fill_modelscope_metadata(info, fetcher, repo_id)
    if isinstance(config, dict):
        _read_checkpoint(info, config, fetcher, files)
    return info


def _fill_modelscope_metadata(info: HubInfo, fetcher: Fetcher, repo_id: str) -> None:
    """Populate creation date, license and size from ModelScope when Hugging
    Face does not host ``repo_id``."""
    found = fetcher.get_json(f"{MODELSCOPE_ENDPOINT}/api/v1/models/{repo_id}")
    data = found.get("Data") if isinstance(found, dict) else None
    if not isinstance(data, dict) or data.get("IsAccessible") != 1:
        return
    if data.get("CreatedTime"):
        info.created_at = datetime.datetime.fromtimestamp(
            int(data["CreatedTime"]), datetime.timezone.utc
        ).date()
    if not info.licenses and data.get("License"):
        info.licenses = [str(data["License"])]
    if info.parameters is None:
        tensors = (data.get("ModelInfos") or {}).get("safetensor") or {}
        count = str(tensors.get("model_size", ""))
        if count.isdecimal() and int(count):
            info.parameters = int(count)


def _hub_metadata(meta: Optional[dict]) -> HubInfo:
    info = HubInfo()
    if isinstance(meta, dict) and meta.get("createdAt"):
        info.created_at = datetime.date.fromisoformat(meta["createdAt"][:10])
    if isinstance(meta, dict):
        # A plain base_model also describes fine-tunes. Only a declared
        # quantization identifies the weights a catalog card can offer.
        prefix = "base_model:quantized:"
        bases = {
            tag[len(prefix) :]
            for tag in meta.get("tags") or []
            if isinstance(tag, str)
            and tag.startswith(prefix)
            and re.fullmatch(REPO_PATTERN, tag[len(prefix) :])
        }
        if len(bases) == 1:
            info.base_repo_id = bases.pop()
        license_ = (meta.get("cardData") or {}).get("license")
        info.licenses = [
            str(x)
            for x in (license_ if isinstance(license_, list) else [license_])
            if x
        ]
        info.parameters = (meta.get("safetensors") or {}).get("total")
    return info


def _read_checkpoint(info: HubInfo, config: dict, fetcher: Fetcher, files: str) -> None:
    info.fingerprint = model_fingerprint(config)
    description = (
        None
        if declares_quantization(config)
        else fetcher.get_json(f"{files}/{MODELSLIM_DESCRIPTION}")
    )
    info.quantization_key = quantization_key(config, description)


# --- normalization -------------------------------------------------------------


def _is_flag(token: str) -> bool:
    return token.startswith("-") and not re.match(r"^-\d", token)


def normalize_params(tokens: Iterable[str]) -> List[str]:
    """Pair each flag with its value as ``--flag=value``, the form GPUStack
    stores backend parameters in."""
    tokens = list(tokens)
    params: List[str] = []
    i = 0
    while i < len(tokens):
        token = str(tokens[i])
        if _is_flag(token) and "=" not in token and i + 1 < len(tokens):
            following = str(tokens[i + 1])
            if not _is_flag(following):
                params.append(f"{token}={following}")
                i += 2
                continue
        params.append(token)
        i += 1
    return params


def flag_name(param: str) -> str:
    return param.split("=", 1)[0]


def strip_platform_params(backend: str, params: List[str]) -> List[str]:
    owned = PLATFORM_FLAGS.get(backend, {})
    return [param for param in params if flag_name(param) not in owned]


def strip_platform_env(env: Dict[str, Any]) -> Dict[str, str]:
    return {
        str(key): str(value)
        for key, value in (env or {}).items()
        if key not in PLATFORM_ENV and "$" not in str(value)
    }


# The env a recipe sets to make a backend download its checkpoint from
# ModelScope; the repository it names is then a ModelScope id.
MODELSCOPE_ENV = ("VLLM_USE_MODELSCOPE", "SGLANG_USE_MODELSCOPE")


def deploys_from_modelscope(variant: Dict[str, Any]) -> bool:
    """Whether upstream downloads ``variant``'s checkpoint from ModelScope."""
    envs = [variant.get("env") or {}] + [
        role.get("env") or {}
        for role in (variant.get("disaggregation") or {}).get("roles") or []
    ]
    return any(
        str(env.get(key, "")).strip().lower() in ("1", "true", "yes", "on")
        for env in envs
        for key in MODELSCOPE_ENV
    )


def mark_modelscope_checkpoints(draft: "RecipeDraft") -> Set[str]:
    """Mark the variants upstream deploys from ModelScope as such, so they
    link to and download from there; the repositories they name, lower-cased."""
    repos = set()
    for i, variant in enumerate(draft.variants):
        if variant.get("source") == "model_scope":
            repos.add(variant["repo_id"].lower())
            continue
        if not deploys_from_modelscope(variant):
            continue
        marked: Dict[str, Any] = {}
        for key, value in variant.items():
            if key != "source":
                marked[key] = value
            if key == "repo_id":
                marked["source"] = "model_scope"
        draft.variants[i] = marked
        repos.add(variant["repo_id"].lower())
    return repos


def release_image_version(image: Optional[str]) -> Tuple[bool, Optional[str]]:
    """Whether ``image`` is a release image, and the version its tag names
    (None for ``latest``)."""
    if not image:
        return True, None
    for pattern in RELEASE_IMAGES:
        match = pattern.match(image)
        if match:
            return True, match.groupdict().get("version")
    return False, None


def engine_image(
    image: Optional[str], min_version: Optional[str], vendor: Optional[str]
) -> Tuple[bool, Optional[str]]:
    """Whether a vLLM launch on ``image`` is imported, and the version its tag
    names. A non-release image, as upstream may keep from a model's first days,
    is taken when the recipe names the vLLM release it runs on: the variant
    then asks for that release, and is offered where GPUStack ships a version
    of it. Not on Ascend, whose versions are vllm-ascend's, a line the core
    release does not name."""
    release, version = release_image_version(image)
    if release:
        return True, version
    return bool(min_version) and vendor != "ascend", None


def references_external_repo(params: Iterable[str]) -> bool:
    return bool(external_repos(params))


_PARALLEL_LABELS = {
    "tp": "Tensor Parallel",
    "pp": "Pipeline Parallel",
    "pcp": "Prefill Context Parallel",
    "dp": "Data Parallel",
    "dpa": "Data Parallel Attention",
    "ep": "Expert Parallel",
}


def maintained_strategy(
    backend: str, params: List[str], gpu_count: int = 1, worker_count: int = 1
) -> Dict[str, str]:
    """Describe the launch layout without assuming a performance objective."""
    sizes = parallel_sizes(backend, params)
    axes = [axis for axis, size in sizes.items() if size > 1]
    if not axes:
        if "--omni" in params and gpu_count > 1:
            return {"strategy": "multi_stage", "strategy_label": "Multi-stage"}
        return {"strategy": "single_gpu", "strategy_label": "Single GPU"}
    # vLLM enables expert parallelism without specifying a separate degree.
    if backend == "vLLM" and parallel_switch_enabled(backend, params):
        axes.append("ep")
    layout = MULTI_NODE if worker_count > 1 else SINGLE_NODE
    label = " + ".join(_PARALLEL_LABELS[axis] for axis in axes)
    return {
        "strategy": layout + "_" + "_".join(axes),
        "strategy_label": f"Multi-node {label}" if worker_count > 1 else label,
        "strategy_short": ", ".join(
            f"{axis.upper()}={sizes[axis]}" if axis in sizes else axis.upper()
            for axis in axes
        ),
    }


def max_version(*versions: Optional[str]) -> Optional[str]:
    from packaging.version import InvalidVersion, Version

    parsed = []
    for version in versions:
        if not version:
            continue
        try:
            parsed.append((Version(version), version))
        except InvalidVersion:
            continue
    return max(parsed)[1] if parsed else None


# --- features -----------------------------------------------------------------


def feature_from_upstream(name: str, raw: Dict[str, Any], backend: str, default: bool):
    modes = []
    for key, mode in (raw.get("modes") or {}).items():
        modes.append(
            {
                "name": key,
                "label": mode.get("label") or key,
                "description": mode.get("description") or "",
                "args": normalize_params(mode.get("args") or []),
                "env": strip_platform_env(mode.get("env") or {}),
            }
        )
    args = normalize_params(raw.get("args") or [])
    every_arg = args + [arg for mode in modes for arg in mode["args"]]
    return {
        "name": name,
        "backend": backend,
        "description": raw.get("description") or "",
        "default": default,
        "args": args,
        "env": strip_platform_env(raw.get("env") or {}),
        "modes": modes,
        "default_mode": raw.get("default_mode")
        or (modes[0]["name"] if modes else None),
        "requires_hf_access": references_external_repo(every_arg),
    }


RUST_FRONTEND = "rust_frontend"


def rust_frontend_feature(
    taxonomy: Dict[str, Any], default_frontend: Optional[str]
) -> Optional[Dict[str, Any]]:
    """vLLM's frontend choice as a feature: the Rust frontend is an env switch,
    on where upstream serves the model through it."""
    env = ((taxonomy.get("frontends") or {}).get("rust") or {}).get("env") or {}
    if not env:
        return None
    return {
        "name": RUST_FRONTEND,
        "backend": "vLLM",
        "description": "Serve through vLLM's experimental Rust frontend, which can "
        "improve throughput and latency under high concurrency. Turn it off if a "
        "feature is unsupported.",
        "default": default_frontend == "rust",
        "args": [],
        "env": dict(env),
        "modes": [],
        "default_mode": None,
        "requires_hf_access": False,
    }


def split_features(
    params: List[str], env: Dict[str, str], features: List[Dict[str, Any]]
) -> Tuple[List[str], Dict[str, str], List[str], Dict[str, str]]:
    """Take the features a rendered command carries back out of it.

    Returns:
        The base parameters and env, the names of the features that were on,
        and the mode each moded feature was on in.
    """
    on: List[str] = []
    modes_on: Dict[str, str] = {}
    remove: List[str] = []
    remove_env: List[str] = []
    for feature in features:
        candidates = (
            [(None, feature["args"], feature["env"])]
            if feature["args"] or feature["env"]
            else []
        )
        candidates += [
            (mode["name"], mode["args"], mode["env"]) for mode in feature["modes"]
        ]
        for mode_name, args, feature_env in candidates:
            if not args and not feature_env:
                continue
            if all(arg in params for arg in args) and all(
                env.get(key) == value for key, value in feature_env.items()
            ):
                on.append(feature["name"])
                if mode_name:
                    modes_on[feature["name"]] = mode_name
                remove.extend(args)
                remove_env.extend(feature_env)
                break
    base = [param for param in params if param not in remove]
    base_env = {key: value for key, value in env.items() if key not in remove_env}
    return base, base_env, on, modes_on


# --- hardware -------------------------------------------------------------------


def load_hardware(path: Path = HARDWARE_FILE) -> Dict[str, Dict[str, Any]]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_pd_modes(path: Path = PD_MODES_FILE) -> Dict[str, Dict[str, Any]]:
    """GPUStack's PD modes: the vendors each runs on and the lowest backend
    version it needs."""
    document = yaml.safe_load(path.read_text()) or {}
    modes = {}
    for mode in document.get("modes") or []:
        vendor = (mode.get("gpu_filters") or {}).get("vendor")
        modes[mode["name"]] = {
            "vendors": [vendor] if isinstance(vendor, str) else list(vendor or []),
            "version": str(mode.get("backend_versions") or "").lstrip(">=") or None,
        }
    return modes


def hardware_entry(
    hardware: Dict[str, Dict[str, Any]],
    hardware_id: str,
    gpu_count: int,
    worker_count: int = 1,
) -> Optional[Dict[str, Any]]:
    """The hardware a variant was written for. ``gpu_count`` is the cards it
    takes on each of its ``worker_count`` workers."""
    mapped = hardware.get(hardware_id)
    if not mapped:
        return None
    entry = {
        "id": hardware_id,
        "label": mapped["label"],
        "vendor": mapped["vendor"],
        "gpu_count": gpu_count,
    }
    if worker_count > 1:
        entry["worker_count"] = worker_count
    if mapped.get("vendor_variant"):
        entry["vendor_variant"] = str(mapped["vendor_variant"])
    if mapped.get("gpu_names"):
        entry["gpu_names"] = list(mapped["gpu_names"])
    if mapped.get("memory_gb"):
        entry["memory_gb"] = int(mapped["memory_gb"])
    return entry


def note_hardware(
    when: Dict[str, Any], taxonomy: Dict[str, Any], mapped: Iterable[str]
) -> Optional[List[str]]:
    """The mapped hardware ids a note's ``when.hardware`` selects ([] = all), or
    None when it selects none of them."""
    selectors = [str(s).lower() for s in (when or {}).get("hardware") or []]
    if not selectors:
        return []
    profiles = taxonomy.get("hardware_profiles") or {}
    selected = []
    for hardware_id in mapped:
        profile = profiles.get(hardware_id) or {}
        names = {
            hardware_id,
            str(profile.get("brand", "")).lower(),
            str(profile.get("generation", "")).lower(),
            f"arch:{str(profile.get('compute_arch', '')).lower()}",
        }
        if names & set(selectors):
            selected.append(hardware_id)
    return selected or None


# --- the document ------------------------------------------------------------------


@dataclass
class Report:
    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    kept: List[str] = field(default_factory=list)
    skipped: Dict[str, str] = field(default_factory=dict)

    def skip(self, key: str, reason: str) -> None:
        self.skipped[key] = reason


@dataclass
class RecipeDraft:
    """One model's recipe while it is assembled from the upstreams."""

    name: str
    title: str
    provider: str = ""
    description: str = ""
    categories: List[str] = field(default_factory=list)
    upstream: List[Dict[str, str]] = field(default_factory=list)
    repo_ids: List[str] = field(default_factory=list)
    features: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[Dict[str, Any]] = field(default_factory=list)
    variants: List[Dict[str, Any]] = field(default_factory=list)
    # Strategy id -> its description, kept once rather than on every variant.
    strategies: Dict[str, str] = field(default_factory=dict)
    # What the catalog card shows: parameter counts, context length, tasks.
    card: Dict[str, Any] = field(default_factory=dict)

    def add_repo(self, repo_id: str) -> None:
        if repo_id.lower() not in {r.lower() for r in self.repo_ids}:
            self.repo_ids.append(repo_id)

    def exclude_checkpoints(self, excluded: Set[str], report: Report) -> bool:
        """Keep deployable checkpoints and use the first survivor as primary
        if the upstream page is named after an excluded checkpoint."""
        removed = [r for r in self.repo_ids if r.lower() in excluded]
        if not removed:
            return True
        for repo in removed:
            report.skip(repo, "excluded checkpoint")
        self.repo_ids = [r for r in self.repo_ids if r.lower() not in excluded]
        self.variants = [
            v for v in self.variants if v["repo_id"].lower() not in excluded
        ]
        if not self.variants:
            return False
        if self.name.lower() in excluded:
            self.name = self.repo_ids[0]
            self.title = self.name.split("/")[-1]
        return True


def recipe_key(name: str) -> str:
    return name.lower()


# --- vLLM recipes ---------------------------------------------------------------------


class VLLMImporter:
    def __init__(
        self,
        fetcher: Fetcher,
        hardware: Dict[str, Dict[str, Any]],
        report: Report,
        api: str = VLLM_API,
        floors: Optional[Dict[str, str]] = None,
    ):
        self._fetcher = fetcher
        self._hardware = hardware
        self._report = report
        self._api = api.rstrip("/")
        self._pd_modes = load_pd_modes()
        # The lowest vLLM version serving vLLM-Omni, per vendor.
        self._omni_floors = omni_floors() if floors is None else floors
        self.refs: Dict[str, str] = {}
        # An alternative strategy's rendering carries no spec of its own.
        self._strategies: Dict[str, Any] = self._get("/strategies.json") or {}

    def _get(self, path: str) -> Optional[Any]:
        return self._fetcher.get_json(f"{self._api}{path}")

    def recipes(self) -> List[Dict[str, Any]]:
        """Every top-level recipe document. A checkpoint a recipe promotes to its
        own page is one of that recipe's variants, not a recipe of its own."""
        index = self._get("/models.json") or []
        with ThreadPoolExecutor(8) as pool:
            documents = list(pool.map(lambda e: self._get(e["json"]), index))
        documents = [d for d in documents if isinstance(d, dict)]
        promoted = {
            variant["model_id"].lower()
            for document in documents
            for variant in (document.get("variants") or {}).values()
            if variant.get("json") and variant.get("model_id")
        }
        return [d for d in documents if d["hf_id"].lower() not in promoted]

    def taxonomy(self) -> Dict[str, Any]:
        return self._get("/taxonomy.json") or {}

    def _declared_hardware(self, recipe: Dict[str, Any]) -> Dict[str, str]:
        declared = (recipe.get("meta") or {}).get("hardware") or {}
        statuses = {"verified": VERIFIED, "supported": SUPPORTED}
        return {
            hardware_id: statuses[status]
            for hardware_id, status in declared.items()
            if status in statuses and hardware_id in self._hardware
        }

    def skip_reason(self, recipe: Dict[str, Any]) -> Optional[str]:
        model = recipe.get("model") or {}
        if model.get("nightly_required"):
            return "needs a nightly build"
        if is_omni(recipe):
            # Most declare no hardware, and are taken for any (see _build_omni).
            if not omni_tasks(recipe):
                return "no omni task GPUStack serves"
            return None
        if not self._declared_hardware(recipe):
            return "no verified or supported hardware GPUStack runs on"
        return None

    def build(self, recipe: Dict[str, Any], taxonomy: Dict[str, Any]) -> RecipeDraft:
        hf_id = recipe["hf_id"]
        meta, model = recipe.get("meta") or {}, recipe.get("model") or {}
        source = recipe.get("source") or {}
        if source.get("sha"):
            self.refs[str(source.get("source") or "vllm")] = source["sha"]

        omni = is_omni(recipe)
        tasks = (
            [t["id"] for t in omni_tasks(recipe)] if omni else meta.get("tasks") or []
        )
        categories = OMNI_TASK_CATEGORIES if omni else TASK_CATEGORIES
        draft = RecipeDraft(
            name=hf_id,
            title=meta.get("title") or hf_id,
            provider=meta.get("provider") or "",
            description=meta.get("description") or "",
            categories=sorted({categories[t] for t in tasks if t in categories}),
            upstream=[
                {
                    "source": SOURCE_VLLM_OMNI if omni else SOURCE_VLLM,
                    "url": f"{self._api}/{hf_id}",
                }
            ],
            card={
                "parameter_count": model.get("parameter_count"),
                "active_parameters": model.get("active_parameters"),
                "context_length": model.get("context_length"),
                "tasks": list(dict.fromkeys(tasks)),
            },
        )
        draft.add_repo(hf_id)

        opt_in = set(recipe.get("opt_in_features") or [])
        draft.features = [
            feature_from_upstream(name, raw, "vLLM", name not in opt_in)
            for name, raw in (recipe.get("features") or {}).items()
        ]
        frontend = rust_frontend_feature(taxonomy, model.get("default_frontend"))
        if frontend:
            draft.features.append(frontend)

        declared = self._declared_hardware(recipe)
        if omni:
            self._build_omni(draft, recipe, declared, model, source)
        for variant_key, variant in (recipe.get("variants") or {}).items():
            if omni:
                break
            self._build_variant(
                draft, recipe, variant_key, variant, declared, model, source
            )

        for note in (recipe.get("notes") or []) + (recipe.get("troubleshooting") or []):
            selected = note_hardware(note.get("when") or {}, taxonomy, declared)
            if selected is None:
                continue
            draft.notes.append(
                {
                    "title": note.get("title") or "",
                    "body": note.get("body") or "",
                    "hardware": selected,
                    "backend": "vLLM",
                }
            )
        return draft

    def _build_variant(  # noqa: C901
        self, draft, recipe, variant_key, variant, declared, model, source
    ) -> None:
        hf_id = recipe["hf_id"]
        repo_id = variant.get("model_id") or hf_id
        if "*" in repo_id:
            self._report.skip(f"{hf_id}:{variant_key}", "variant names no repository")
            return
        document = recipe if not variant.get("json") else self._get(variant["json"])
        by_hardware = ((document or {}).get("recommended_command") or {}).get(
            "by_hardware"
        ) or {}
        hw_targets = [
            (hardware_id, verification, by_hardware[hardware_id])
            for hardware_id, verification in declared.items()
            if by_hardware.get(hardware_id)
        ]
        if not hw_targets:
            return
        with ThreadPoolExecutor(8) as pool:
            primary_docs = list(pool.map(lambda t: self._get(t[2]), hw_targets))
            alt_paths = [
                p
                for doc in primary_docs
                if isinstance(doc, dict)
                for p in (doc.get("alternatives") or {}).values()
            ]
            alt_docs = (
                dict(zip(alt_paths, pool.map(self._get, alt_paths)))
                if alt_paths
                else {}
            )
        for (hardware_id, verification, _), rendered in zip(hw_targets, primary_docs):
            if not isinstance(rendered, dict):
                continue
            renderings = [rendered] + [
                alt_docs.get(p) for p in (rendered.get("alternatives") or {}).values()
            ]
            renderings = [r for r in renderings if isinstance(r, dict)]
            spans_nodes = self._needs_nodes(rendered, renderings, variant, hardware_id)
            seen = set()
            for rendering in renderings:
                strategy = rendering.get("strategy")
                if strategy in seen:
                    continue
                seen.add(strategy)
                if rendering.get("deploy_type") == MULTI_NODE and not spans_nodes:
                    self._report.skip(
                        f"{hf_id}:{variant_key}:{hardware_id}:{strategy}",
                        "multi-node strategy for a model that fits one node",
                    )
                    continue
                built = self._variant_from_rendering(
                    draft, rendering, variant_key, variant, repo_id, model, source
                )
                if built is None:
                    continue
                built["verification"] = verification
                draft.variants.append(built)
                draft.add_repo(repo_id)

    def _needs_nodes(
        self,
        recommended: Dict[str, Any],
        renderings: List[Dict[str, Any]],
        variant: Dict[str, Any],
        hardware_id: str,
    ) -> bool:
        """Whether a checkpoint is one to spread over nodes of a card. Upstream
        offers its multi-node strategies for every model, the smallest ones
        too; they are kept where upstream recommends one, or where the
        checkpoint needs more memory than the largest single-node launch has."""
        if recommended.get("deploy_type") == MULTI_NODE:
            return True
        memory = (self._hardware.get(hardware_id) or {}).get("memory_gb")
        needed = variant.get("vram_minimum_gb")
        if not memory or not needed:
            return False
        node_gpus = max(
            (
                required_gpus("vLLM", normalize_params((r.get("argv") or [])[3:]))
                for r in renderings
                if r.get("deploy_type") == SINGLE_NODE
            ),
            default=0,
        )
        return needed > node_gpus * memory

    def _pd_roles(
        self, key: str, rendering: Dict[str, Any]
    ) -> Optional[List[Tuple[str, Dict[str, Any], List[str], Dict[str, str]]]]:
        """Each role's launch, without what the PD mode sets up itself."""
        roles = []
        for name in ("prefill", "decode"):
            side = rendering.get(name) or {}
            argv = list(side.get("argv") or [])
            # `vllm serve <model>`: the model is the deployment's own source.
            if argv[:2] == ["vllm", "serve"]:
                argv = argv[3:]
            params = [
                p
                for p in strip_platform_params("vLLM", normalize_params(argv))
                if flag_name(p) not in PD_FLAGS
            ]
            env = {
                k: v
                for k, v in strip_platform_env(side.get("env") or {}).items()
                if k not in PD_ENV
            }
            if not side.get("poolGpus"):
                self._report.skip(key, f"PD {name} role takes no cards")
                return None
            if required_gpus("vLLM", params) != int(side["poolGpus"]):
                self._report.skip(
                    key, f"PD {name} parallelism disagrees with its cards"
                )
                return None
            roles.append((name, side, params, env))
        return roles

    def _pd_layout(
        self,
        key: str,
        roles: List[Tuple[str, Dict[str, Any], List[str], Dict[str, str]]],
    ) -> Optional[Tuple[int, int, List[Tuple[int, int]]]]:
        """The cards per worker and the workers the group takes, and each
        role's cards per worker and workers. Upstream's ``nodes: 0`` puts both
        roles on one node, splitting its cards."""
        shapes = [
            (int(side.get("nodes") or 0), int(side["poolGpus"]))
            for _, side, _, _ in roles
        ]
        if all(nodes == 0 for nodes, _ in shapes):
            return sum(pool for _, pool in shapes), 1, [(pool, 1) for _, pool in shapes]
        per_node = {
            pool // nodes for nodes, pool in shapes if nodes and not pool % nodes
        }
        if len(per_node) != 1 or any(
            not nodes or pool % nodes for nodes, pool in shapes
        ):
            self._report.skip(key, "PD roles laid out on unlike nodes")
            return None
        (cards,) = per_node
        return cards, sum(nodes for nodes, _ in shapes), [(cards, n) for n, _ in shapes]

    def _pd_variant(  # noqa: C901
        self, draft, rendering, variant_key, variant, repo_id, model, source
    ) -> Optional[Dict[str, Any]]:
        """A prefill/decode configuration, as the GPUStack PD mode deploying
        the same connector and router, with the parameters both roles run on
        the variant and each role's own beside them."""
        hf_id = draft.name
        hardware_id = rendering.get("hardware")
        key = f"{hf_id}:{variant_key}:{hardware_id}:{PD_CLUSTER}"
        connector, router = rendering.get("pd_connector"), rendering.get("pd_router")
        mode = PD_MODES.get((connector, router))
        vendor = (self._hardware.get(hardware_id) or {}).get("vendor")
        if not mode or vendor not in self._pd_modes.get(mode, {}).get("vendors", []):
            self._report.skip(
                key,
                f"no GPUStack PD mode for {connector} with the {router} router on {vendor}",
            )
            return None
        release, image_version = engine_image(
            rendering.get("docker_image"), model.get("min_vllm_version"), vendor
        )
        if not release:
            self._report.skip(key, f"non-release image {rendering.get('docker_image')}")
            return None
        roles = self._pd_roles(key, rendering)
        layout = roles and self._pd_layout(key, roles)
        if not layout:
            return None
        cards, workers, members = layout

        (_, _, prefill_params, prefill_env), (_, _, decode_params, decode_env) = roles
        common = [p for p in prefill_params if p in decode_params]
        common_env = {k: v for k, v in prefill_env.items() if decode_env.get(k) == v}
        features = [f for f in draft.features if f["backend"] == "vLLM"]
        base, base_env, on, modes_on = split_features(common, common_env, features)
        role_entries = []
        for (name, _, params, env), (gpus, spans) in zip(roles, members):
            own = [p for p in params if p not in common]
            if any("$" in p for p in base + own):
                self._report.skip(key, "parameter left to the operator")
                return None
            entry = {
                "name": name,
                "gpu_count": gpus,
                "backend_parameters": own,
                "env": {k: v for k, v in env.items() if k not in common_env},
            }
            if spans > 1:
                entry["worker_count"] = spans
            role_entries.append(entry)

        hardware = hardware_entry(self._hardware, hardware_id, cards, workers)
        if hardware is None:
            return None
        version = max_version(
            model.get("min_vllm_version"),
            image_version,
            self._pd_modes[mode]["version"],
        )
        spec = rendering.get("strategy_spec") or self._strategies.get(PD_CLUSTER) or {}
        if spec.get("description"):
            draft.strategies[PD_CLUSTER] = spec["description"].strip()
        return {
            "name": f"vllm:{variant_key}:{hardware_id}:{PD_CLUSTER}",
            "backend": "vLLM",
            "backend_version": f">={version}" if version else None,
            "repo_id": repo_id,
            "quantization": variant.get("precision"),
            "label": variant.get("label") or variant_key,
            "description": variant.get("description") or "",
            "vram_gb": variant.get("vram_minimum_gb"),
            "mode": spec.get("orientation"),
            "strategy": PD_CLUSTER,
            "strategy_label": spec.get("display_name") or PD_CLUSTER,
            "hardware": hardware,
            "backend_parameters": base,
            "env": base_env,
            "disaggregation": {"mode": mode, "roles": role_entries},
            "features": [f["name"] for f in features],
            "default_features": on,
            "default_modes": modes_on,
            "requires_hf_access": references_external_repo(
                base + [p for r in role_entries for p in r["backend_parameters"]]
            ),
            "origin": {
                "source": SOURCE_VLLM,
                "url": f"{self._api}/{hf_id}",
                "ref": source.get("sha"),
                "hardware": hardware_id,
                "strategy": PD_CLUSTER,
                "variant": variant_key,
            },
        }

    def _variant_from_rendering(  # noqa: C901
        self, draft, rendering, variant_key, variant, repo_id, model, source
    ) -> Optional[Dict[str, Any]]:
        hf_id = draft.name
        hardware_id = rendering.get("hardware")
        strategy = rendering.get("strategy")
        key = f"{hf_id}:{variant_key}:{hardware_id}:{strategy}"
        deploy_type = rendering.get("deploy_type")
        if deploy_type == PD_CLUSTER:
            return self._pd_variant(
                draft, rendering, variant_key, variant, repo_id, model, source
            )
        if deploy_type not in (SINGLE_NODE, MULTI_NODE):
            self._report.skip(key, f"{deploy_type} strategy")
            return None
        # A multi-node launch is the head node's command: GPUStack starts the
        # other workers itself, from the same parameters.
        workers = int(rendering.get("node_count") or 1)
        if deploy_type == MULTI_NODE and workers < 2:
            self._report.skip(key, "multi-node strategy on one node")
            return None

        release, image_version = engine_image(
            rendering.get("docker_image"),
            model.get("min_vllm_version"),
            (self._hardware.get(hardware_id) or {}).get("vendor"),
        )
        if not release:
            self._report.skip(key, f"non-release image {rendering.get('docker_image')}")
            return None

        argv = list(rendering.get("argv") or rendering.get("head_argv") or [])
        # `vllm serve <model>`: the model is the deployment's own source.
        if argv[:2] == ["vllm", "serve"]:
            argv = argv[3:]
        params = strip_platform_params("vLLM", normalize_params(argv))
        env = strip_platform_env(rendering.get("env") or {})

        features = [f for f in draft.features if f["backend"] == "vLLM"]
        base, base_env, on, modes_on = split_features(params, env, features)
        # A value upstream leaves to the operator (`$HEAD_IP`) in a flag
        # GPUStack does not set itself.
        if any("$" in p for p in base):
            self._report.skip(key, "parameter left to the operator")
            return None

        gpus = required_gpus("vLLM", params)
        if gpus % workers:
            self._report.skip(key, f"{gpus} GPUs do not split over {workers} nodes")
            return None
        hardware = hardware_entry(self._hardware, hardware_id, gpus // workers, workers)
        if hardware is None:
            return None

        # An Ascend image carries vllm-ascend's version, which is what GPUStack's
        # vLLM versions on Ascend are numbered by; the core release the recipe
        # needs is a different line there.
        if hardware["vendor"] == "ascend":
            version = image_version
        else:
            version = max_version(model.get("min_vllm_version"), image_version)

        spec = rendering.get("strategy_spec") or self._strategies.get(strategy) or {}
        if spec.get("description"):
            draft.strategies[strategy] = spec["description"].strip()
        return {
            "name": f"vllm:{variant_key}:{hardware_id}:{strategy}",
            "backend": "vLLM",
            "backend_version": f">={version}" if version else None,
            "repo_id": repo_id,
            "quantization": variant.get("precision"),
            "label": variant.get("label") or variant_key,
            "description": variant.get("description") or "",
            "vram_gb": variant.get("vram_minimum_gb"),
            "mode": spec.get("orientation"),
            "strategy": strategy,
            "strategy_label": spec.get("display_name") or strategy,
            "hardware": hardware,
            "backend_parameters": base,
            "env": base_env,
            "features": [f["name"] for f in features],
            "default_features": on,
            "default_modes": modes_on,
            "requires_hf_access": references_external_repo(base),
            "origin": {
                "source": SOURCE_VLLM,
                "url": f"{self._api}/{hf_id}",
                "ref": source.get("sha"),
                "hardware": hardware_id,
                "strategy": strategy,
                "variant": variant_key,
            },
        }

    # --- vLLM-Omni ----------------------------------------------------------------

    def _render_omni(
        self,
        hf_id: str,
        hardware_id: Optional[str],
        variant_key: str,
        task_key: str,
    ) -> Optional[Dict[str, Any]]:
        """The site's rendering of one configuration, or None where it renders
        another: a hardware, variant or task it does not offer together falls
        back to its default."""
        query = {"variant": variant_key, "task": task_key}
        if hardware_id:
            query["hardware"] = hardware_id
        rendered = self._get(f"/{hf_id}.json?{urllib.parse.urlencode(query)}")
        if not isinstance(rendered, dict) or not rendered.get("command"):
            return None
        selection = rendered.get("selection") or {}
        if any(selection.get(name) != value for name, value in query.items()):
            return None
        return rendered

    def _build_omni(self, draft, recipe, declared, model, source) -> None:
        """An image, video or speech model's configurations: one per task the
        site renders for each variant, on each hardware the recipe declares;
        on any hardware, at the default rendering, where it declares none.
        Tasks one command serves alike are one configuration, and so are
        hardware profiles of one card that launch it alike (upstream's 8x
        profile of a card running the one-card command)."""
        hf_id = recipe["hf_id"]
        tasks = omni_tasks(recipe)
        targets = list(declared.items()) or [(None, PROVIDED)]
        jobs = [
            (variant_key, variant, hardware_id, verification, task)
            for variant_key, variant in (recipe.get("variants") or {}).items()
            for hardware_id, verification in targets
            for task in tasks
        ]
        with ThreadPoolExecutor(8) as pool:
            renderings = list(
                pool.map(
                    lambda job: self._render_omni(hf_id, job[2], job[0], job[4]["key"]),
                    jobs,
                )
            )

        built: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
        for (variant_key, variant, hardware_id, verification, task), rendered in zip(
            jobs, renderings
        ):
            key = f"{hf_id}:{variant_key}:{hardware_id or 'any'}:{task['key']}"
            if rendered is None:
                self._report.skip(key, "not rendered for this hardware")
                continue
            entry = self._omni_variant(
                key, recipe, rendered, variant_key, variant, hardware_id, task, source
            )
            if entry is None:
                continue
            entry["verification"] = verification
            alike = built.setdefault((variant_key, _card(entry["hardware"])), [])
            same = next((e for e in alike if _same_launch(e, entry)), None)
            if same:
                if task["key"] not in {t["key"] for t in same["tasks"]}:
                    same["tasks"].append(task)
                continue
            entry["tasks"] = [task]
            alike.append(entry)

        for entries in built.values():
            for entry in entries:
                served = entry.pop("tasks")
                # A configuration serving every task needs none named.
                if len(served) < len(tasks):
                    entry["strategy_short"] = " / ".join(t["label"] for t in served)
                    entry["strategy_label"] = entry["strategy_short"]
                else:
                    entry["strategy"] = entry["strategy_label"] = None
                entry["vram_gb"] = (
                    max(
                        (t.get("vram_minimum_gb") or 0 for t in served),
                        default=0,
                    )
                    or entry["vram_gb"]
                )
                draft.variants.append(entry)
                draft.add_repo(entry["repo_id"])

    def _omni_variant(  # noqa: C901
        self, key, recipe, rendered, variant_key, variant, hardware_id, task, source
    ) -> Optional[Dict[str, Any]]:
        hf_id = recipe["hf_id"]
        model = recipe.get("model") or {}
        argv = shlex.split(str(rendered["command"]).replace("\\\n", " "))
        if argv[:2] != ["vllm", "serve"] or len(argv) < 3:
            self._report.skip(key, "not a vllm serve command")
            return None
        # `vllm serve <model>`: the model is the deployment's own source; a
        # path left to the operator stands for the recipe's checkpoint.
        repo_id = argv[2] if PLACEHOLDER_PATH not in argv[2] else hf_id
        params = [
            OMNI_DEPLOY_CONFIG.sub(r"\1\2", param)
            for param in strip_platform_params("vLLM", normalize_params(argv[3:]))
        ]
        if any("$" in p or PLACEHOLDER_PATH in p for p in params):
            self._report.skip(key, "parameter left to the operator")
            return None
        env = strip_platform_env(rendered.get("env") or {})

        # vLLM-Omni takes the cards `--num-gpus` names; GPUStack schedules the
        # ones the parallelism flags multiply to, as for any vLLM model.
        gpus = required_gpus("vLLM", params)
        named = next(
            (
                int(value)
                for name, _, value in (p.partition("=") for p in params)
                if name == "--num-gpus" and value.isdigit()
            ),
            gpus,
        )
        if named != gpus:
            self._report.skip(
                key, f"{named} GPUs that its parallelism flags do not multiply to"
            )
            return None
        hardware = None
        vendor = (self._hardware.get(hardware_id) or {}).get("vendor")
        image_version = None
        for image in omni_images(recipe, variant, task, hardware_id, vendor):
            release, version = release_image_version(image)
            if not release:
                self._report.skip(key, f"non-release image {image}")
                return None
            image_version = max_version(image_version, version)
        if hardware_id:
            hardware = hardware_entry(self._hardware, hardware_id, gpus)
            if hardware is None:
                return None
            if vendor not in self._omni_floors:
                self._report.skip(
                    key, f"no GPUStack vLLM image with vLLM-Omni on {vendor}"
                )
                return None
            floor = self._omni_floors[vendor]
        else:
            # Any hardware: as recent as the vendor that ships it latest needs.
            floor = max_version(*self._omni_floors.values())
        # An Ascend image carries vllm-ascend's version, which is what GPUStack's
        # vLLM versions on Ascend are numbered by.
        if vendor == "ascend":
            version = max_version(image_version, floor)
        else:
            version = max_version(model.get("min_vllm_version"), image_version, floor)

        return {
            "name": f"vllm:{variant_key}:{hardware_id or 'any'}:{task['key']}",
            "backend": "vLLM",
            "backend_version": f">={version}" if version else None,
            "repo_id": repo_id,
            "quantization": variant.get("precision"),
            "label": variant.get("label") or variant_key,
            "description": task.get("description") or variant.get("description") or "",
            "vram_gb": variant.get("vram_minimum_gb"),
            "mode": None,
            "strategy": task["key"],
            "strategy_label": task["label"],
            "hardware": hardware,
            "backend_parameters": params,
            "env": env,
            "features": [],
            "default_features": [],
            "default_modes": {},
            "requires_hf_access": references_external_repo(params),
            "origin": {
                "source": SOURCE_VLLM_OMNI,
                "url": f"{self._api}/{hf_id}",
                "ref": source.get("sha"),
                "hardware": hardware_id,
                "strategy": task["key"],
                "variant": variant_key,
            },
        }


def _card(hardware: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, ...]]:
    """What a hardware entry matches: its card and how many it takes."""
    if not hardware:
        return None
    return (
        hardware["vendor"],
        hardware.get("vendor_variant"),
        tuple(hardware.get("gpu_names") or []),
        hardware["gpu_count"],
    )


def _same_launch(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return all(
        a[field] == b[field]
        for field in ("repo_id", "backend_parameters", "env", "backend_version")
    )


# --- SGLang cookbook ----------------------------------------------------------------------

# Where the cookbook lives in an sglang checkout: the launch commands its pages
# render, exported per checkpoint for `sglang serve`, and the pages and configs
# they come from.
SGLANG_COMMANDS = Path("python") / "sglang" / "cli" / "_commands"
SGLANG_PAGES = Path("docs")
SGLANG_CONFIGS = Path("docs") / "src" / "snippets" / "configs"
SGLANG_DOCS_URL = "https://docs.sglang.io/"
# The image a page's docker command falls back on when its config names none.
SGLANG_DEFAULT_IMAGE = "lmsysorg/sglang:dev"

# The cookbook's hardware ids where they differ from recipes/hardware.yaml's.
SGLANG_HARDWARE = {
    "dgx-spark": "dgx_spark_gb10",
    "rtxpro6000": "rtx_pro_6000",
    "rtx5090": "rtx_5090",
}


def js_string_map(source: str, name: str) -> Dict[str, str]:
    """The string entries of the object literal a config assigns to ``name``,
    read as text: a cookbook config is a module, and what it computes is not
    needed here. Entries whose value is not a string literal are left out."""
    match = re.search(r"\b" + re.escape(name) + r"\s*:\s*\{", source)
    if not match:
        return {}
    start = match.end()
    depth, i, quote = 1, start, None
    while i < len(source) and depth:
        char = source[i]
        if quote:
            if char == "\\":
                i += 1
            elif char == quote:
                quote = None
        elif source.startswith("//", i):
            i = source.find("\n", i)
            if i < 0:
                break
        elif source.startswith("/*", i):
            i = source.find("*/", i) + 1
        elif char in "\"'`":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        i += 1
    body = source[start : i - 1]
    entries = re.finditer(
        r"""(?:^|[,{\s])(?:"([^"]+)"|'([^']+)'|([A-Za-z_$][\w$]*))\s*:\s*"""
        r"""(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')\s*(?=,|$|//|/\*)""",
        body,
        re.MULTILINE,
    )
    return {
        (m.group(1) or m.group(2) or m.group(3)): (
            m.group(4) if m.group(4) is not None else m.group(5)
        )
        for m in entries
    }


def sglang_image(images: Dict[str, str], selection: Dict[str, str]) -> str:
    """The image a cookbook page's docker command runs a selection on, looked up
    as the page does."""
    hw, variant = selection.get("hw"), selection.get("variant")
    quant, strategy = selection.get("quant"), selection.get("strategy")
    for key in (
        f"{hw}|{variant}|{quant}",
        f"{variant}|{quant}",
        f"{hw}|{quant}|{strategy}",
        f"{hw}|{quant}",
        str(hw),
    ):
        if key in images:
            return images[key]
    return SGLANG_DEFAULT_IMAGE


def split_command(command: str) -> Tuple[Dict[str, str], List[str]]:
    """A rendered ``sglang serve`` command as its env and its arguments."""
    text = re.sub(r"^#.*$", "", command, flags=re.MULTILINE).replace("\\\n", " ")
    prefix, _, rest = text.partition("sglang serve")
    env = dict(token.split("=", 1) for token in shlex.split(prefix) if "=" in token)
    return env, shlex.split(rest)


@dataclass
class SGLangGroup:
    """A model's checkpoints in the cookbook: the commands of each repository,
    the model's own first."""

    name: str
    commands: Dict[str, List[Dict[str, Any]]]


class SGLangImporter:
    """The SGLang cookbook, read from an sglang checkout.

    The commands its pages render are exported per checkpoint for `sglang
    serve`, already narrowed to single-node launches on hardware a device name
    identifies. The image a command runs on is not exported; it is read from the
    page's config, and stands for the SGLang version the command needs.
    """

    def __init__(
        self,
        checkout: Path,
        hardware: Dict[str, Dict[str, Any]],
        report: Report,
        latest_release: Optional[str] = None,
    ):
        self._checkout = checkout
        self._hardware = hardware
        self._report = report
        # What ``latest`` stands for: the release current when the cookbook
        # was read.
        self._latest = latest_release
        self.ref = self._git_head()
        self._images: Dict[str, Dict[str, str]] = {}

    def _git_head(self) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(self._checkout), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def groups(self, excluded: Set[str]) -> List[SGLangGroup]:
        """Each model's checkpoints, a quantized one with the model it
        quantizes."""
        by_stem: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for path in sorted((self._checkout / SGLANG_COMMANDS).glob("*.json")):
            repo_id = path.stem.replace("--", "/", 1)
            if repo_id.lower() in excluded:
                self._report.skip(repo_id, "excluded checkpoint")
                continue
            entries = json.loads(path.read_text())
            if isinstance(entries, list) and entries:
                by_stem.setdefault(model_stem(repo_id), {})[repo_id] = entries
        groups = []
        for stem, commands in sorted(by_stem.items()):
            repos = sorted(
                commands,
                key=lambda r: (r.split("/")[-1].lower() != stem, len(r), r),
            )
            groups.append(
                SGLangGroup(name=repos[0], commands={r: commands[r] for r in repos})
            )
        return groups

    def _page_images(self, url: str) -> Dict[str, str]:
        """The images the config behind the cookbook page at ``url`` names."""
        page = url.split("#")[0][len(SGLANG_DOCS_URL) :]
        if page not in self._images:
            images: Dict[str, str] = {}
            mdx = self._checkout / SGLANG_PAGES / f"{page}.mdx"
            if mdx.exists():
                imported = re.search(
                    r'import\s*\{\s*config\s*\}\s*from\s*"/src/snippets/configs/'
                    r'([^"]+)"',
                    mdx.read_text(),
                )
                config = (
                    self._checkout / SGLANG_CONFIGS / imported.group(1)
                    if imported
                    else None
                )
                if config and config.exists():
                    images = js_string_map(config.read_text(), "dockerImages")
            self._images[page] = images
        return self._images[page]

    def build(self, group: SGLangGroup, draft: RecipeDraft) -> None:
        if "llm" not in draft.categories:
            draft.categories.append("llm")
        pages = sorted(
            {e["url"].split("#")[0] for es in group.commands.values() for e in es}
        )
        known = {u["url"] for u in draft.upstream}
        draft.upstream.extend(
            {"source": SOURCE_SGLANG, "url": page}
            for page in pages
            if page not in known
        )

        launches = []
        for repo_id, entries in group.commands.items():
            for entry in entries:
                launch = self._launch(repo_id, entry)
                if launch:
                    launches.append(launch)
        # A feature another of the model's checkpoints declared is shared when
        # it is the same flag; one that differs stays in these commands.
        declared = {(f["name"], f["backend"]): f for f in draft.features}
        features = []
        for feature in self._features([params for _, params, _ in launches]):
            existing = declared.get((feature["name"], feature["backend"]))
            if existing is None:
                draft.features.append(feature)
                features.append(feature)
            elif existing["args"] == feature["args"]:
                features.append(existing)

        taken = {v["name"] for v in draft.variants}
        for entry, params, version in launches:
            variant = self._variant(entry, params, version, features)
            base, n = variant["name"], 2
            while variant["name"] in taken:
                variant["name"], n = f"{base}-{n}", n + 1
            taken.add(variant["name"])
            draft.variants.append(variant)
            draft.add_repo(variant["repo_id"])

    def _launch(
        self, repo_id: str, entry: Dict[str, Any]
    ) -> Optional[Tuple[Dict[str, Any], List[str], Optional[str]]]:
        """An exported command as the entry, its parameters and the SGLang
        version it needs; None when GPUStack cannot run it as is."""
        key = f"{repo_id}:{entry.get('hw')}:{entry.get('mode') or 'default'}"
        if SGLANG_HARDWARE.get(entry["hw"], entry["hw"]) not in self._hardware:
            self._report.skip(key, "hardware not mapped")
            return None
        selection = dict(urllib.parse.parse_qsl(entry["url"].partition("#")[2]))
        image = sglang_image(self._page_images(entry["url"]), selection)
        release, version = release_image_version(image)
        if not release:
            self._report.skip(key, f"non-release image {image}")
            return None
        env, arguments = split_command(entry["command"])
        params = strip_platform_params("SGLang", normalize_params(arguments))
        entry = {
            **entry,
            "repo_id": repo_id,
            "selection": selection,
            "env": strip_platform_env({**env, **(entry.get("env") or {})}),
        }
        return entry, params, version or self._latest

    @staticmethod
    def _features(launches: List[List[str]]) -> List[Dict[str, Any]]:
        """The parsers the commands enable, as features: the one value a flag
        takes in every command that sets it."""
        features = []
        for name, flag, description in (
            (
                "tool_calling",
                "--tool-call-parser",
                "Parse tool calls out of responses with the {} parser.",
            ),
            (
                "reasoning",
                "--reasoning-parser",
                "Return the reasoning in its own field, parsed by the {} parser.",
            ),
        ):
            values = {
                p.split("=", 1)[1]
                for params in launches
                for p in params
                if flag_name(p) == flag and "=" in p
            }
            if len(values) != 1:
                continue
            (value,) = values
            features.append(
                {
                    "name": name,
                    "backend": "SGLang",
                    "description": description.format(value),
                    "default": True,
                    "args": [f"{flag}={value}"],
                    "env": {},
                    "modes": [],
                    "default_mode": None,
                    "requires_hf_access": False,
                }
            )
        return features

    def _variant(
        self,
        entry: Dict[str, Any],
        params: List[str],
        version: Optional[str],
        features: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        params, env, on, _ = split_features(params, entry["env"], features)
        hardware_id = SGLANG_HARDWARE.get(entry["hw"], entry["hw"])
        hardware = hardware_entry(self._hardware, hardware_id, int(entry["gpus"]))
        selection = entry["selection"]
        mode = entry.get("mode") or "default"
        checkpoint = entry["repo_id"].split("/")[-1].lower()
        return {
            "name": f"sglang:{checkpoint}:{hardware_id}:{mode}",
            "backend": "SGLang",
            "backend_version": f">={version}" if version else None,
            "repo_id": entry["repo_id"],
            "quantization": selection.get("quant"),
            # The cookbook names its checkpoints by ids of its own; the
            # repository's name is what tells them apart.
            "label": entry["repo_id"].split("/")[-1],
            "description": "",
            "mode": SGLANG_MODES.get(mode),
            "strategy": mode,
            "strategy_label": SGLANG_MODE_LABELS.get(mode, mode),
            "hardware": hardware,
            "backend_parameters": params,
            "env": env,
            "features": [f["name"] for f in features],
            "default_features": on,
            "default_modes": {},
            "requires_hf_access": references_external_repo(params),
            "verification": (
                VERIFIED if entry.get("verified") == "verified" else PROVIDED
            ),
            "origin": {
                "source": SOURCE_SGLANG,
                "url": entry["url"],
                "ref": self.ref,
                "hardware": entry["hw"],
                "strategy": entry.get("mode"),
                "variant": selection.get("variant"),
            },
        }


# --- Hygon inference cookbook ------------------------------------------------

HYGON_DOCS = Path("docs") / "model-deployment"
HYGON_DOCKER_IMAGES = HYGON_DOCS / "docker_images.md"

HYGON_HARDWARE = {
    "k100_ai": "k100_ai",
    "bw100": "bw100",
    "bw1000": "bw1000",
    "bw1100": "bw1100",
}

# Host- and device-specific environment variables that GPUStack manages or that
# tie a launch to one machine's NICs, visible device indices or profiler path.
HYGON_STRIP_ENV = PLATFORM_ENV | {
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "MC_ALLOWED_IBV_DEVICES",
    "ROCSHMEM_ALLOWED_IBV_DEVICES",
    "NCCL_IB_HCA",
    "UCX_NET_DEVICES",
    "SGLANG_HOST_IP",
    "SGLANG_TORCH_PROFILER_DIR",
    "VLLM_TORCH_PROFILER_DIR",
    *MODELSCOPE_ENV,
}

_HYGON_BASE_IMAGES = {
    "vLLM": re.compile(
        r"harbor\.sourcefind\.cn:\d+/hcu/admin/base/vllm:"
        r"(?P<version>\d+\.\d+\.\d+)-ubuntu[\d.]+-dtk[\d.]+-py[\d.]+$"
    ),
    "SGLang": re.compile(
        r"harbor\.sourcefind\.cn:\d+/hcu/admin/base/sglang:"
        r"(?P<version>\d+\.\d+\.\d+)(?:rc\d+)?-ubuntu[\d.]+-dtk[\d.]+-py[\d.]+$"
    ),
}

_HYGON_MODEL_LINK = re.compile(
    r"\[([^\]]+)\]\((https://(?:www\.)?"
    r"(modelscope\.cn/models|huggingface\.co)/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))/?\)"
)
_HYGON_VERSION_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HYGON_ANCHOR_LINK = re.compile(r"\(#([^)]+)\)")
_HYGON_LOCAL_PATH = re.compile(
    r"^(?:\.{0,2}/|configs/|docs/|/workspace/|~/?)"
    r"|^(?!\{).*\.(?:config|json|ya?ml)$",
    re.IGNORECASE,
)
_HYGON_IGNORED_PREAMBLE = ("sysctl ", "ulimit ", "unset ", "rm -rf ~/")

_HYGON_SHORT_FLAGS = {
    "vLLM": {
        "-tp": "--tensor-parallel-size",
        "--tp": "--tensor-parallel-size",
        "-pp": "--pipeline-parallel-size",
        "--pp": "--pipeline-parallel-size",
        "-dp": "--data-parallel-size",
        "--dp": "--data-parallel-size",
    },
    "SGLang": {
        "-tp": "--tp-size",
        "--tp": "--tp-size",
        "-pp": "--pp-size",
        "--pp": "--pp-size",
        "-dp": "--dp-size",
        "--dp": "--dp-size",
        "-ep": "--ep-size",
        "--ep": "--ep-size",
    },
}


def _github_anchor(heading: str) -> str:
    """GitHub Markdown heading anchor slug."""
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\-\s]", "", slug)
    return re.sub(r" ", "-", slug)


def _hygon_quantization(raw: str) -> Optional[str]:
    """Normalize a cookbook precision column to the vocabulary recipes use."""
    text = raw.strip().lower()
    if not text:
        return None
    for needle, canonical in (
        ("bf16", "bf16"),
        ("fp16", "fp16"),
        ("fp4", "fp4"),
        ("fp8", "fp8"),
        ("int4", "int4"),
        ("w4a", "int4"),
        ("int8", "int8"),
        ("w8a8", "int8"),
    ):
        if needle in text:
            return canonical
    return text


def _hygon_category(path: Path, repo_id: str) -> str:
    haystack = f"{path.stem} {repo_id}".lower()
    if "reranker" in haystack:
        return "reranker"
    if "-asr" in haystack or "forcedaligner" in haystack:
        return "speech_to_text"
    if "-tts" in haystack:
        return "text_to_speech"
    return "llm"


def _strip_export_line(line: str) -> Optional[Tuple[str, str]]:
    """Parse ``export KEY=VALUE`` (ignoring trailing comments)."""
    body = line[len("export ") :].strip()
    if "=" not in body:
        return None
    key, _, raw = body.partition("=")
    key = key.strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return None
    try:
        tokens = shlex.split(raw, comments=True)
    except ValueError:
        return None
    if len(tokens) != 1:
        return None
    return key, tokens[0]


def _extract_serve_tokens(
    backend: str, block: str
) -> Tuple[Optional[Dict[str, str]], Optional[List[str]], Optional[str]]:
    """Split a bash block into env vars and serve arguments, or an error reason."""
    lines = block.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    env: Dict[str, str] = {}
    serve_start: Optional[int] = None
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            key = line[len("export ") :].partition("=")[0].strip()
            if key in HYGON_STRIP_ENV:
                continue
            parsed = _strip_export_line(line)
            if parsed is None:
                return None, None, "unparseable export line"
            env[parsed[0]] = parsed[1]
            continue
        if line.startswith(_HYGON_IGNORED_PREAMBLE):
            continue
        if (
            line.startswith("vllm serve")
            or line.startswith("sglang serve")
            or re.match(r"^python3?\s+-m\s+sglang\.launch_server\b", line)
        ):
            serve_start = idx
            break
        return None, None, "command requires shell setup"

    if serve_start is None:
        return None, None, "no serve command in code block"

    command = "\n".join(lines[serve_start:])
    command = re.sub(r"\\\n", " ", command)
    try:
        tokens = shlex.split(command, comments=True)
    except ValueError:
        return None, None, "unparseable serve command"

    if backend == "vLLM":
        if tokens[:2] != ["vllm", "serve"] or len(tokens) < 3:
            return None, None, "not a vllm serve command"
        return env, tokens[3:], None

    if tokens[:2] == ["sglang", "serve"]:
        return env, tokens[2:], None
    if len(tokens) >= 3 and tokens[1:3] == ["-m", "sglang.launch_server"]:
        return env, tokens[3:], None
    return None, None, "not an sglang serve command"


def _clean_hygon_params(  # noqa: C901
    backend: str, tokens: List[str], repo_id: str = ""
) -> Tuple[List[str], Optional[int], Optional[str]]:
    """Normalize flags, strip machine-specific topology flags and validate."""
    short = _HYGON_SHORT_FLAGS[backend]
    cleaned: List[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--numa-node="):
            i += 1
            continue
        if token == "--numa-node":
            i += 1
            while i < len(tokens) and not _is_flag(tokens[i]):
                i += 1
            continue
        if token in short:
            token = short[token]
        cleaned.append(token)
        i += 1

    normalized = normalize_params(cleaned)
    nnodes: Optional[int] = None
    deduped: List[str] = []
    seen_flags: Set[str] = set()
    repo_key = repo_id.strip().rstrip("/").lower()
    for param in normalized:
        name, _, value = param.partition("=")
        if name == "--nnodes" and value.isdigit():
            nnodes = int(value)
        if name in ("--kv-transfer-config", "--disaggregation-mode"):
            return [], None, "PD disaggregation not supported"
        if name in ("--tokenizer", "--tokenizer-path") and value:
            val_key = value.strip().rstrip("/").lower()
            if repo_key and val_key == repo_key:
                continue
            if val_key.startswith("hygon/"):
                return [], None, "references external ModelScope tokenizer"
        if _is_flag(param):
            if param in seen_flags:
                continue
            seen_flags.add(param)
        deduped.append(param)

    params = strip_platform_params(backend, deduped)
    for param in params:
        _, _, value = param.partition("=")
        if "$" in param or "<" in param or PLACEHOLDER_PATH in param:
            return [], None, "parameter left to the operator"
        if value and _HYGON_LOCAL_PATH.search(value):
            return [], None, "references local config file"
    return params, nnodes, None


def _clean_hygon_env(
    env: Dict[str, str],
) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Strip host-specific env vars and reject local config file paths."""
    kept: Dict[str, str] = {}
    for k, v in env.items():
        if k in HYGON_STRIP_ENV or "$" in v or "<" in v or "/workspace/" in v:
            continue
        if PLACEHOLDER_PATH in v or _HYGON_LOCAL_PATH.search(v):
            return None, "references local config file"
        kept[k] = v
    return public_env(kept), None


@dataclass
class HygonGroup:
    """One model family's checkpoints from the Hygon cookbook."""

    name: str
    categories: Set[str] = field(default_factory=set)
    launches: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


class HygonImporter:
    """The Hygon inference cookbook, read from a checkout of
    ``HYGON-AI/inference-cookbook-das``.

    Each Markdown page under ``docs/model-deployment/{vllm,sglang}`` lists
    verified configurations in a table linking to ``###`` command sections.
    Only standard base images from ``docker_images.md`` on mapped Hygon cards
    are imported, keeping the highest standard version per
    ``(checkpoint, backend, hardware)``.
    """

    def __init__(
        self,
        checkout: Path,
        hardware: Dict[str, Dict[str, Any]],
        report: Report,
    ):
        self._checkout = checkout
        self._hardware = hardware
        self._report = report
        self.ref = self._git_head()
        self._release_versions = self._load_release_versions()

    def _git_head(self) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(self._checkout), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def _load_release_versions(self) -> Dict[Tuple[str, str], str]:
        """Standard ``(backend, table_version) -> semver`` from docker_images.md."""
        path = self._checkout / HYGON_DOCKER_IMAGES
        if not path.exists():
            return {}
        versions: Dict[Tuple[str, str], str] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            row = line.strip()
            if not row.startswith("|"):
                continue
            cols = [c.strip() for c in row.strip("|").split("|")]
            if len(cols) < 5 or cols[0] not in _HYGON_BASE_IMAGES:
                continue
            backend, label, _, nic, image_col = cols[:5]
            if "mlx" not in nic.lower():
                continue
            parts = image_col.strip("`").split()
            if not parts:
                continue
            image = parts[-1]
            match = _HYGON_BASE_IMAGES[backend].search(image)
            if not match:
                continue
            semver = match.group("version")
            versions[(backend, label)] = semver
            versions[(backend, semver)] = semver
        return versions

    def _parse_sections(self, text: str) -> Dict[str, Tuple[str, str]]:
        """Map GitHub heading anchors to ``(heading, section_body)``."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        matches = list(re.finditer(r"^###\s+(.+?)\s*$", normalized, re.MULTILINE))
        sections: Dict[str, Tuple[str, str]] = {}
        counts: Dict[str, int] = {}
        for idx, match in enumerate(matches):
            heading = match.group(1).strip()
            start = match.end()
            end = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
            )
            body = normalized[start:end]
            h2 = re.search(r"^##\s+", body, re.MULTILINE)
            if h2:
                body = body[: h2.start()]
            base = _github_anchor(heading)
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            anchor = base if seen == 0 else f"{base}-{seen}"
            sections[anchor] = (heading, body)
        return sections

    def _parse_doc(self, path: Path, backend: str) -> List[Dict[str, Any]]:
        text = path.read_text(encoding="utf-8", errors="replace")
        sections = self._parse_sections(text)
        rel_path = path.relative_to(self._checkout).as_posix()
        entries: List[Dict[str, Any]] = []
        in_table = False
        current_repo: Optional[str] = None
        current_source: str = "model_scope"

        for raw_line in text.replace("\r\n", "\n").splitlines():
            line = raw_line.strip()
            if re.match(r"^\|\s*模型\s*\|", line):
                in_table = True
                current_repo = None
                continue
            if not in_table:
                continue
            if not line.startswith("|"):
                in_table = False
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 3 and all(c and set(c) <= set("-: ") for c in cols[:3]):
                continue
            if len(cols) < 9:
                continue
            link = _HYGON_MODEL_LINK.search(cols[0])
            if link:
                current_repo = link.group(4)
                current_source = (
                    "model_scope"
                    if "modelscope" in link.group(3).lower()
                    else "huggingface"
                )
            elif cols[0]:
                current_repo = None
            if not current_repo:
                continue
            launch = self._parse_row(
                path,
                rel_path,
                backend,
                current_repo,
                current_source,
                cols,
                sections,
            )
            if launch is not None:
                entries.append(launch)
        return entries

    def _parse_row(  # noqa: C901
        self,
        path: Path,
        rel_path: str,
        backend: str,
        repo_id: str,
        source: str,
        cols: List[str],
        sections: Dict[str, Tuple[str, str]],
    ) -> Optional[Dict[str, Any]]:
        quant_raw, ver_col, hw_raw, mem_raw, gpus_raw, deploy, nic, cmd_col = cols[1:9]
        key = f"hygon:{backend}:{repo_id}:{hw_raw}:{ver_col}:{deploy}"

        hw_id = HYGON_HARDWARE.get(hw_raw.strip().lower())
        if not hw_id or hw_id not in self._hardware:
            self._report.skip(key, "hardware not mapped")
            return None
        if nic and ("mlx" not in nic.lower() or "shca" in nic.lower()):
            self._report.skip(key, "unsupported NIC variant")
            return None
        if "+" in deploy or "pd" in deploy.lower():
            self._report.skip(key, "PD disaggregation not supported")
            return None

        ver_match = _HYGON_VERSION_LINK.search(ver_col)
        ver_label = ver_match.group(1).strip() if ver_match else ver_col.strip()
        if ver_match and "custom_docker_images" in ver_match.group(2):
            self._report.skip(key, "custom docker image")
            return None
        semver = self._release_versions.get((backend, ver_label))
        if not semver:
            self._report.skip(key, f"non-release version {ver_label}")
            return None

        anchor_match = _HYGON_ANCHOR_LINK.search(cmd_col)
        if not anchor_match:
            self._report.skip(key, "no command anchor")
            return None
        anchor = anchor_match.group(1).lower()
        section = sections.get(anchor)
        if section is None:
            self._report.skip(key, "command anchor not found")
            return None

        _, body = section
        if re.search(r"^####\s*(?:prefill|decode|router)\b", body, re.I | re.M):
            self._report.skip(key, "PD disaggregation not supported")
            return None
        blocks = re.findall(r"```(?:bash|sh)?\s*\n(.*?)```", body, re.DOTALL)
        if not blocks:
            self._report.skip(key, "no code block in command section")
            return None

        env, tokens, err = _extract_serve_tokens(backend, blocks[0])
        if err or env is None or tokens is None:
            self._report.skip(key, err or "unparseable command")
            return None
        params, nnodes, err = _clean_hygon_params(backend, tokens, repo_id)
        if err:
            self._report.skip(key, err)
            return None

        clean_env, err = _clean_hygon_env(env)
        if err or clean_env is None:
            self._report.skip(key, err or "invalid env")
            return None

        gpu_match = re.match(r"^(\d+)", gpus_raw.strip())
        if not gpu_match:
            self._report.skip(key, "unparseable GPU count")
            return None
        table_gpus = int(gpu_match.group(1))
        gpus = required_gpus(backend, params)
        if gpus != table_gpus:
            self._report.skip(key, "parallelism disagrees with table card count")
            return None

        node_headers = re.findall(r"^####\s*(?:node|rank)\s+\d+", body, re.I | re.M)
        workers = nnodes or (len(node_headers) if len(node_headers) > 1 else 1)
        if workers < 1 or gpus % workers:
            self._report.skip(key, f"{gpus} GPUs do not split over {workers} nodes")
            return None

        mem_match = re.match(r"^(\d+)", mem_raw.strip())
        return {
            "backend": backend,
            "repo_id": repo_id,
            "source": source,
            "category": _hygon_category(path, repo_id),
            "version": semver,
            "hardware_id": hw_id,
            "raw_hardware": hw_raw.strip(),
            "memory_gb": int(mem_match.group(1)) if mem_match else None,
            "gpus_per_worker": gpus // workers,
            "workers": workers,
            "deploy_mode": deploy.strip(),
            "quantization": _hygon_quantization(quant_raw),
            "raw_quant": quant_raw.strip(),
            "params": params,
            "env": clean_env,
            "url": f"{HYGON_REPO_URL}/blob/{self.ref or 'main'}/{rel_path}#{anchor}",
            "page_url": f"{HYGON_REPO_URL}/blob/{self.ref or 'main'}/{rel_path}",
        }

    def _select_launches(
        self, raw_launches: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Keep only the highest standard version per (repo, backend, hardware)
        and collapse identical card layouts across memory tiers (e.g. BW1100
        96G vs 144G with the same card count)."""
        from packaging.version import Version

        by_slot: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for launch in raw_launches:
            slot = (
                launch["repo_id"].lower(),
                launch["backend"],
                launch["hardware_id"],
            )
            by_slot.setdefault(slot, []).append(launch)

        selected: List[Dict[str, Any]] = []
        for entries in by_slot.values():
            newest = max(entries, key=lambda e: Version(e["version"]))["version"]
            latest = [e for e in entries if e["version"] == newest]
            by_layout: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
            for entry in latest:
                strategy = maintained_strategy(
                    entry["backend"],
                    entry["params"],
                    entry["gpus_per_worker"] * entry["workers"],
                    entry["workers"],
                )["strategy"]
                layout = (entry["gpus_per_worker"], entry["workers"], strategy)
                existing = by_layout.get(layout)
                if existing is None or (entry["memory_gb"] or 9999) < (
                    existing["memory_gb"] or 9999
                ):
                    by_layout[layout] = entry
            selected.extend(by_layout.values())
        return selected

    def groups(self, excluded: Set[str]) -> List[HygonGroup]:
        """All importable launches grouped by model stem, with non-hygon
        official checkpoints ordered ahead of ``hygon/*`` quantizations."""
        raw: List[Dict[str, Any]] = []
        for subdir, backend in (("vllm", "vLLM"), ("sglang", "SGLang")):
            directory = self._checkout / HYGON_DOCS / subdir
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.md")):
                raw.extend(self._parse_doc(path, backend))

        selected = self._select_launches(raw)
        by_stem: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        categories: Dict[str, Set[str]] = {}
        for launch in selected:
            repo_id = launch["repo_id"]
            if repo_id.lower() in excluded:
                self._report.skip(repo_id, "excluded checkpoint")
                continue
            stem = model_stem(repo_id)
            by_stem.setdefault(stem, {}).setdefault(repo_id, []).append(launch)
            categories.setdefault(stem, set()).add(launch["category"])

        groups: List[HygonGroup] = []
        for stem, by_repo in sorted(by_stem.items()):
            repos = sorted(
                by_repo,
                key=lambda r: (
                    r.lower().startswith("hygon/"),
                    r.split("/")[-1].lower() != stem,
                    len(r),
                    r,
                ),
            )
            groups.append(
                HygonGroup(
                    name=repos[0],
                    categories=categories[stem],
                    launches={r: by_repo[r] for r in repos},
                )
            )
        return groups

    @staticmethod
    def _features(backend: str, launches: List[List[str]]) -> List[Dict[str, Any]]:
        """Extract consistent parser flags as toggleable recipe features."""
        features = []
        specs = [
            (
                "tool_calling",
                "--tool-call-parser",
                "Parse tool calls out of responses with the {} parser.",
                ["--enable-auto-tool-choice"] if backend == "vLLM" else [],
            ),
            (
                "reasoning",
                "--reasoning-parser",
                "Return the reasoning in its own field, parsed by the {} parser.",
                [],
            ),
        ]
        for name, flag, description, extra in specs:
            values = {
                p.split("=", 1)[1]
                for params in launches
                for p in params
                if flag_name(p) == flag and "=" in p
            }
            if len(values) != 1:
                continue
            (value,) = values
            args = [f"{flag}={value}"] + [
                a for a in extra if any(a in p for p in launches)
            ]
            features.append(
                {
                    "name": name,
                    "backend": backend,
                    "description": description.format(value),
                    "default": True,
                    "args": args,
                    "env": {},
                    "modes": [],
                    "default_mode": None,
                    "requires_hf_access": False,
                }
            )
        return features

    def build(
        self,
        group: HygonGroup,
        draft: RecipeDraft,
        canonical_repos: Optional[Dict[str, str]] = None,
    ) -> None:
        canonical_repos = canonical_repos or {}
        for category in sorted(group.categories):
            if category not in draft.categories:
                draft.categories.append(category)

        all_launches = [
            entry for entries in group.launches.values() for entry in entries
        ]
        known_urls = {u["url"] for u in draft.upstream}
        for page in sorted({e["page_url"] for e in all_launches}):
            if page not in known_urls:
                draft.upstream.append({"source": SOURCE_HYGON, "url": page})

        declared = {(f["name"], f["backend"]): f for f in draft.features}
        features_by_backend: Dict[str, List[Dict[str, Any]]] = {}
        for backend in ("vLLM", "SGLang"):
            backend_params = [
                e["params"] for e in all_launches if e["backend"] == backend
            ]
            if not backend_params:
                continue
            usable = []
            for feature in self._features(backend, backend_params):
                existing = declared.get((feature["name"], backend))
                if existing is None:
                    draft.features.append(feature)
                    declared[(feature["name"], backend)] = feature
                    usable.append(feature)
                elif set(existing["args"]) == set(feature["args"]):
                    usable.append(existing)
            features_by_backend[backend] = usable

        taken = {v["name"] for v in draft.variants}
        for entry in all_launches:
            repo_id = canonical_repos.get(entry["repo_id"].lower(), entry["repo_id"])
            source = (
                "huggingface"
                if entry["repo_id"].lower() in canonical_repos
                else entry["source"]
            )
            variant = self._variant(
                entry,
                repo_id,
                source,
                features_by_backend.get(entry["backend"], []),
            )
            base, n = variant["name"], 2
            while variant["name"] in taken:
                variant["name"], n = f"{base}-{n}", n + 1
            taken.add(variant["name"])
            draft.variants.append(variant)
            draft.add_repo(repo_id)

    def _variant(
        self,
        entry: Dict[str, Any],
        repo_id: str,
        source: str,
        features: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        params, env, on, _ = split_features(entry["params"], entry["env"], features)
        hardware = hardware_entry(
            self._hardware,
            entry["hardware_id"],
            entry["gpus_per_worker"],
            entry["workers"],
        )
        strategy_info = maintained_strategy(
            entry["backend"],
            entry["params"],
            entry["gpus_per_worker"] * entry["workers"],
            entry["workers"],
        )
        checkpoint = repo_id.split("/")[-1].lower()
        variant: Dict[str, Any] = {
            "name": (
                f"hygon:{entry['backend'].lower()}:{checkpoint}:"
                f"{entry['hardware_id']}:{strategy_info['strategy']}"
            ),
            "backend": entry["backend"],
            "backend_version": f">={entry['version']}",
            "repo_id": repo_id,
        }
        if source == "model_scope":
            variant["source"] = "model_scope"
        variant.update(
            {
                "quantization": entry["quantization"],
                "label": repo_id.split("/")[-1],
                "description": "",
                "mode": None,
                **strategy_info,
                "hardware": hardware,
                "backend_parameters": params,
                "env": env,
                "features": [f["name"] for f in features],
                "default_features": on,
                "default_modes": {},
                "requires_hf_access": references_external_repo(params),
                "verification": VERIFIED,
                "origin": {
                    "source": SOURCE_HYGON,
                    "url": entry["url"],
                    "ref": self.ref,
                    "hardware": entry["raw_hardware"],
                    "strategy": entry["deploy_mode"],
                    "variant": entry["raw_quant"],
                },
            }
        )
        return variant


# --- assembling -------------------------------------------------------------------------


def load_excluded_checkpoints() -> Set[str]:
    repos = yaml.safe_load(EXCLUDED_CHECKPOINTS_FILE.read_text()) or []
    return {repo.lower() for repo in repos}


def load_existing(
    path: Path, excluded: Set[str], report: Report
) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    with open(path) as f:
        document = yaml.safe_load(f) or {}
    strip_maintained(document)
    existing = {}
    for recipe in document.get("recipes") or []:
        draft = RecipeDraft(
            name=recipe["name"],
            title=recipe["title"],
            repo_ids=[m["repo_id"] for m in recipe["models"]],
            variants=recipe["variants"],
        )
        if not draft.exclude_checkpoints(excluded, report):
            continue
        if draft.name != recipe["name"]:
            recipe.update(
                name=draft.name,
                title=draft.title,
                home=f"{HF_ENDPOINT}/{draft.name}",
                model_created_at=None,
            )
        if len(draft.repo_ids) != len(recipe["models"]):
            recipe["models"] = [
                m for m in recipe["models"] if m["repo_id"] in draft.repo_ids
            ]
            recipe["variants"] = draft.variants
            if "modelscope_ids" in recipe:
                recipe = with_modelscope_ids(recipe, recipe["modelscope_ids"])
        existing[recipe_key(draft.name)] = recipe
    return existing


# --- ModelScope ---------------------------------------------------------------------------


class ModelScopeIds:
    """Where each Hugging Face repository a recipe names is on ModelScope, for
    a cluster that reaches ModelScope only.

    A model keeps its name there, but often not its organization's
    (``zai-org/GLM-5.3`` is ``ZhipuAI/GLM-5.3``), and others put up copies and
    quantizations under the same name. The same id is taken where it exists.
    Otherwise a repository of exactly that name is taken from the organization
    the Hugging Face one publishes under on ModelScope: one
    ``hack/recipes/modelscope.yaml`` aliases, else the one holding the most
    downloads of the organization's models, when it holds two of them or more.
    What the file maps by hand, or an agent maps for it, is taken once
    ModelScope is seen to have it, a null meaning ModelScope has no copy. The
    rest is left unresolved.
    """

    def __init__(self, fetcher: Fetcher, path: Path = MODELSCOPE_FILE):
        document = (yaml.safe_load(path.read_text()) if path.exists() else {}) or {}
        self._fetcher = fetcher
        self._models = {
            str(k).lower(): v for k, v in (document.get("models") or {}).items()
        }
        self._organizations = {
            str(k).lower(): {str(o).lower() for o in ([v] if isinstance(v, str) else v)}
            for k, v in (document.get("organizations") or {}).items()
        }
        # Repositories with no ModelScope copy found, for a person or an agent
        # to look into and map by hand.
        self.unresolved: List[str] = []

    def _existing(self, repo_id: str) -> Optional[str]:
        """``repo_id`` as ModelScope spells it, when it has the repository."""
        found = self._fetcher.get_json(f"{MODELSCOPE_ENDPOINT}/api/v1/models/{repo_id}")
        data = found.get("Data") if isinstance(found, dict) else None
        if found and found.get("Code") == 200 and isinstance(data, dict):
            return f"{data.get('Path')}/{data.get('Name')}"
        return None

    def _named(self, name: str) -> List[Tuple[str, int]]:
        """The repositories called ``name``, with their download counts."""
        found = self._fetcher.put_json(
            f"{MODELSCOPE_ENDPOINT}/api/v1/dolphin/models",
            {
                "PageSize": 50,
                "PageNumber": 1,
                "SortBy": "Default",
                "Target": "",
                "SingleCriterion": [],
                "Name": name,
            },
        )
        models = (((found or {}).get("Data") or {}).get("Model") or {}).get(
            "Models"
        ) or []
        return [
            (f"{m['Path']}/{m['Name']}", int(m.get("Downloads") or 0))
            for m in models
            if str(m.get("Name", "")).lower() == name.lower() and m.get("Path")
        ]

    def _lookup(self, repo_id: str) -> Tuple[bool, Optional[str], List]:
        """Whether ``repo_id`` is settled, its id if so, and otherwise the
        repositories of its name."""
        if repo_id.lower() in self._models:
            mapped = self._models[repo_id.lower()]
            existing = self._existing(mapped) if mapped else None
            if mapped and existing is None:
                logger.warning(f"{repo_id}: ModelScope has no {mapped}")
                self.unresolved.append(repo_id)
            return True, existing, []
        existing = self._existing(repo_id)
        if existing:
            return True, existing, []
        return False, None, self._named(repo_id.partition("/")[2])

    def resolve_all(self, repos: List[str]) -> Dict[str, Optional[str]]:
        with ThreadPoolExecutor(8) as pool:
            looked_up = dict(zip(repos, pool.map(self._lookup, repos)))
        ids = {
            repo: found for repo, (settled, found, _) in looked_up.items() if settled
        }
        named = {repo: n for repo, (settled, _, n) in looked_up.items() if not settled}

        # Downloads each ModelScope organization holds of a Hugging Face
        # organization's models, and how many of them it holds.
        held: Dict[str, Dict[str, List[int]]] = {}
        for repo, candidates in named.items():
            organization = repo.split("/")[0].lower()
            for candidate, downloads in candidates:
                counts = held.setdefault(organization, {}).setdefault(
                    candidate.split("/")[0].lower(), [0, 0]
                )
                counts[0] += downloads
                counts[1] += 1
        publishers: Dict[str, Set[str]] = {}
        for organization, orgs in held.items():
            top = max(orgs, key=lambda o: orgs[o][0])
            if orgs[top][1] >= 2:
                publishers[organization] = {top}

        for repo, candidates in named.items():
            organization = repo.split("/")[0].lower()
            aligned = self._organizations.get(organization, set()) | publishers.get(
                organization, set()
            )
            taken = [c for c in candidates if c[0].split("/")[0].lower() in aligned]
            ids[repo] = max(taken, key=lambda c: c[1])[0] if taken else None
            if not taken:
                self.unresolved.append(repo)
        return ids


# --- catalog cards ----------------------------------------------------------------------

# File signature -> extension. The site may serve another format than the
# URL names, so a logo is saved under the one it is.
_ICON_SIGNATURES = {
    b"\x89PNG": "png",
    b"\xff\xd8": "jpeg",
    b"RIFF": "webp",
    b"GIF8": "gif",
    b"<svg": "svg",
    b"<?xml": "svg",
}


def image_extension(body: bytes) -> Optional[str]:
    head = body.lstrip()[:8]
    return next(
        (ext for sig, ext in _ICON_SIGNATURES.items() if head.startswith(sig)), None
    )


# The mean lightness, 0 to 255, above which a transparent logo's mark is light.
_LIGHT_MARK = 200


def opaque_logo(body: bytes) -> Optional[bytes]:
    """A light mark on a transparent logo, made a dark mark on white as PNG.

    Catalog cards show icons as opaque squares on the page's own background, so
    a white-on-transparent logo vanishes on a light page. None when the logo
    needs no change or is not a raster image.
    """
    try:
        image = Image.open(io.BytesIO(body))
        image.load()
    except Exception:
        return None
    if "A" not in image.getbands() and "transparency" not in image.info:
        return None
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    ink = sum(alpha.getdata())
    if not ink:
        return None
    lightness = rgba.convert("L").getdata()
    mean = sum(v * a for v, a in zip(lightness, alpha.getdata())) / ink
    if mean < _LIGHT_MARK:
        return None
    mark = ImageOps.invert(rgba.convert("RGB"))
    flat = Image.new("RGB", rgba.size, "white")
    flat.paste(mark, mask=alpha)
    out = io.BytesIO()
    flat.save(out, format="PNG")
    return out.getvalue()


def _family_key(repo: str) -> str:
    org, name = repo.lower().split("/", 1)
    return org + "/" + re.split(r"[-_.]", name, maxsplit=1)[0]


def _catalog_logos(paths: List[Path]) -> Iterable[Tuple[str, str]]:
    for path in paths:
        if not path.exists():
            continue
        document = yaml.safe_load(path.read_text()) or {}
        for model_set in document.get("model_sets") or []:
            for spec in model_set.get("specs") or []:
                repo = spec.get("huggingface_repo_id") or spec.get(
                    "model_scope_model_id"
                )
                if model_set.get("icon") and repo and "/" in repo:
                    yield repo, model_set["icon"]


def load_catalog_icons(paths: List[Path], *, by_family: bool = False) -> Dict[str, str]:
    """Resolve published logos without assigning a reseller's first brand to all its models."""
    icons: Dict[str, str] = {}
    ambiguous = set()
    for repo, icon in _catalog_logos(paths):
        org = repo.split("/")[0].lower()
        for key in (org, _family_key(repo)) if by_family else (org,):
            if icons.setdefault(key, icon) != icon:
                ambiguous.add(key)
    if by_family:
        for key in ambiguous:
            del icons[key]
    return icons


class ProviderIcons:
    """Card icons by organization: the catalog's own where it has one, else
    the logo ``hack/recipes/logos.yaml`` names, else vLLM recipes' provider
    logo, else the organization's Hugging Face avatar, saved beside the
    catalog's icons so a release serves it without reaching out."""

    EXTENSIONS = ("png", "jpeg", "jpg", "webp", "svg")
    SAVED = ("png", "jpeg", "webp", "gif", "svg")

    def __init__(
        self,
        fetcher: Fetcher,
        catalog_icons: Dict[str, str],
        icon_dir: Optional[Path],
        vllm_api: str = VLLM_API,
        logos: Path = LOGOS_FILE,
    ):
        self._fetcher = fetcher
        self._catalog_icons = catalog_icons
        self._resolved: Dict[str, Optional[str]] = {}
        self._icon_dir = icon_dir
        self._api = vllm_api
        self._logos = {
            str(k).lower(): str(v)
            for k, v in (
                (yaml.safe_load(logos.read_text()) if logos.exists() else {}) or {}
            ).items()
        }

    def checkpoint_icon(self, repo: str) -> Optional[str]:
        family = self._catalog_icons.get(_family_key(repo))
        if family:
            return family
        org = repo.split("/")[0]
        if org.lower() not in self._resolved:
            self._resolved[org.lower()] = self.icon(org)
        return self._resolved[org.lower()]

    def icon(self, org: str) -> Optional[str]:
        if org.lower() in self._catalog_icons:
            return self._catalog_icons[org.lower()]
        if self._icon_dir is None:
            return None
        directory = self._icon_dir / PROVIDER_ICONS
        named = self._logos.get(org.lower())
        if named:
            return self._save(directory, org, [named])
        for ext in self.SAVED:
            if (directory / f"{org}.{ext}").exists():
                return f"/static/catalog_icons/{PROVIDER_ICONS}/{org}.{ext}"
        urls = [f"{self._api}/providers/{org}.{ext}" for ext in self.EXTENSIONS]
        for kind in ("organizations", "users"):
            avatar = self._fetcher.get_json(f"{HF_ENDPOINT}/api/{kind}/{org}/avatar")
            if isinstance(avatar, dict) and avatar.get("avatarUrl"):
                urls.append(avatar["avatarUrl"])
                break
        return self._save(directory, org, urls)

    def _save(self, directory: Path, org: str, urls: List[str]) -> Optional[str]:
        """Save the first image ``urls`` serve as ``org``'s logo."""
        for url in urls:
            body = self._fetcher.get_bytes(url)
            # The site answers an unknown path with its page, not a 404.
            saved = image_extension(body) if body else None
            if saved:
                flattened = opaque_logo(body)
                if flattened:
                    body, saved = flattened, "png"
                directory.mkdir(parents=True, exist_ok=True)
                for stale in directory.glob(f"{org}.*"):
                    stale.unlink()
                (directory / f"{org}.{saved}").write_bytes(body)
                return f"/static/catalog_icons/{PROVIDER_ICONS}/{org}.{saved}"
        return None


_SIZE = re.compile(r"^\s*([\d.]+)\s*([MBT])\s*$", re.IGNORECASE)


def parse_size(text: Any) -> Optional[Tuple[float, str]]:
    """``"35B"`` as ``(35.0, "B")``."""
    match = _SIZE.match(str(text or ""))
    if not match:
        return None
    return float(match.group(1)), match.group(2).upper()


def card_size(value: float, unit: str) -> Tuple[float, str]:
    """A parameter count as the catalog writes it: 1600B is 1.6T, and a count
    from 10 up has no decimals."""
    if unit == "B" and value >= 1000:
        value, unit = value / 1000, "T"
    return (round(value) if value >= 10 else round(value, 1)), unit


def context_label(tokens: int) -> str:
    """A context length as the catalog writes it: 262144 is "256K"."""
    if tokens < 1024:
        return str(tokens)
    if tokens >= 1_000_000:
        return f"{round(tokens / 2**20)}M"
    return f"{round(tokens / 1024)}K"


def card_fields(
    draft: RecipeDraft, hub: Dict[str, HubInfo], icon: Optional[str]
) -> Dict[str, Any]:
    """The catalog card's fields for a model only upstream recipes cover."""
    primary = hub.get(draft.name.lower(), HubInfo())
    size = parse_size(draft.card.get("parameter_count"))
    if size is None and primary.parameters:
        size = (round(primary.parameters / 1e9, 1), "B")
    if size:
        size = card_size(*size)
    active = parse_size(draft.card.get("active_parameters"))
    if active:
        active = card_size(*active)
    capabilities = []
    if draft.card.get("context_length"):
        capabilities.append(f"context/{context_label(draft.card['context_length'])}")
    capabilities.extend(draft.card.get("capabilities", []))
    # Tool calling and reasoning are left out: nearly every model has them.
    if "multimodal" in (draft.card.get("tasks") or []):
        capabilities.append("vision")
    # What an image or video model generates from, as the catalog names it,
    # e.g. TI2V.
    capabilities += [
        task.upper()
        for task in draft.card.get("tasks") or []
        if OMNI_TASK_CATEGORIES.get(task) in ("image", "video")
    ]
    home = (
        f"{MODELSCOPE_ENDPOINT}/models/{draft.name}"
        if primary.on_modelscope_only
        else f"{HF_ENDPOINT}/{draft.name}"
    )
    return {
        "icon": icon,
        "home": home,
        "licenses": primary.licenses,
        "size": size[0] if size else None,
        "activated_size": active[0] if active and active != size else None,
        "size_unit": size[1] if size and size[1] != "B" else None,
        "capabilities": capabilities,
    }


def finish(
    draft: RecipeDraft,
    hub: Dict[str, HubInfo],
    first_synced_at: datetime.date,
    icon: Optional[str] = None,
) -> Dict[str, Any]:
    quantization_by_repo = {
        repo.lower(): hub[repo.lower()].quantization_key
        for repo in draft.repo_ids
        if repo.lower() in hub
    }
    for variant in draft.variants:
        variant["quantization_key"] = quantization_by_repo.get(
            variant["repo_id"].lower()
        )
    created = hub.get(draft.name.lower(), HubInfo()).created_at
    variants = sorted(
        draft.variants,
        key=lambda v: (v["backend"], (v["hardware"] or {}).get("id", ""), v["name"]),
    )
    return {
        "name": draft.name,
        "title": draft.title,
        "provider": draft.provider,
        "description": draft.description,
        "categories": sorted(set(draft.categories)) or ["llm"],
        "first_synced_at": first_synced_at.isoformat(),
        "model_created_at": created.isoformat() if created else None,
        "upstream": draft.upstream,
        **card_fields(draft, hub, icon),
        "models": [
            {
                "repo_id": repo,
                "fingerprint": hub.get(repo.lower(), HubInfo()).fingerprint,
                "quantization_key": hub.get(repo.lower(), HubInfo()).quantization_key,
            }
            for repo in draft.repo_ids
        ],
        "features": draft.features,
        "notes": draft.notes,
        "strategies": dict(sorted(draft.strategies.items())),
        "variants": variants,
    }


SOURCE_BACKENDS = {
    SOURCE_VLLM: ("vLLM",),
    SOURCE_VLLM_OMNI: ("vLLM",),
    SOURCE_SGLANG: ("SGLang",),
    SOURCE_HYGON: ("vLLM", "SGLang"),
}


def _bare_maintained_checkpoints(directory: Path = MAINTAINED_DIR) -> Set[str]:
    """Checkpoints referenced by bare-list profile files under ``recipes/``."""
    if not directory.is_dir():
        return set()
    bare: Set[str] = set()
    for path in _profile_files(directory):
        data = yaml.safe_load(path.read_text())
        if isinstance(data, list):
            bare.add(path.relative_to(directory).with_suffix("").as_posix())
    return bare


def keep_unsynced_sources(draft: RecipeDraft, previous: Dict[str, Any]) -> None:
    """Keep what an upstream gave a recipe when it last carried it: its
    variants, features and link, for each upstream that gives the recipe
    nothing this time, as a model no upstream carries is kept whole."""
    synced = {u["source"] for u in draft.upstream} | {
        v["origin"]["source"] for v in draft.variants
    }
    for source, backends in SOURCE_BACKENDS.items():
        if source in synced:
            continue
        variants = [
            v for v in previous.get("variants") or [] if v["origin"]["source"] == source
        ]
        if not variants:
            continue
        draft.variants.extend(variants)
        for variant in variants:
            draft.add_repo(variant["repo_id"])
        declared = {(f["name"], f["backend"]) for f in draft.features}
        draft.features.extend(
            f
            for f in previous.get("features") or []
            if f["backend"] in backends and (f["name"], f["backend"]) not in declared
        )
        draft.upstream.extend(
            u for u in previous.get("upstream") or [] if u["source"] == source
        )
        for name, description in (previous.get("strategies") or {}).items():
            draft.strategies.setdefault(name, description)


def recipe_repos(recipe: Dict[str, Any]) -> List[str]:
    """Every repository a recipe deploys or makes the engine download."""
    repos = [m["repo_id"] for m in recipe.get("models") or []]
    params = [p for v in recipe.get("variants") or [] for p in v["backend_parameters"]]
    for feature in recipe.get("features") or []:
        params += feature["args"]
        params += [a for mode in feature.get("modes") or [] for a in mode["args"]]
    for repo in external_repos(params):
        if repo.lower() not in {r.lower() for r in repos}:
            repos.append(repo)
    return repos


def with_modelscope_ids(
    recipe: Dict[str, Any], ids: Dict[str, Optional[str]]
) -> Dict[str, Any]:
    """``recipe`` with the ModelScope id of each repository it names that has
    one, after its checkpoints."""
    found = {r: ids[r] for r in recipe_repos(recipe) if ids.get(r)}
    out: Dict[str, Any] = {}
    for key, value in recipe.items():
        if key == "modelscope_ids":
            continue
        out[key] = value
        if key == "models":
            out["modelscope_ids"] = found
    return out


def load_catalog_repos(paths: List[Path]) -> Set[str]:
    """The checkpoints the model catalogs at ``paths`` name, lower-cased."""
    repos: Set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        document = yaml.safe_load(path.read_text()) or {}
        for model_set in document.get("model_sets") or []:
            for spec in model_set.get("specs") or []:
                for key in ("huggingface_repo_id", "model_scope_model_id"):
                    if spec.get(key):
                        repos.add(str(spec[key]).lower())
    return repos


def _reverse_modelscope_orgs(path: Path = MODELSCOPE_FILE) -> Dict[str, str]:
    """Map ModelScope organization names back to their canonical Hugging Face
    organization names from ``hack/recipes/modelscope.yaml``."""
    if not path.exists():
        return {}
    document = yaml.safe_load(path.read_text()) or {}
    reverse: Dict[str, str] = {}
    for hf_org, ms_orgs in (document.get("organizations") or {}).items():
        if not ms_orgs:
            continue
        for ms_org in [ms_orgs] if isinstance(ms_orgs, str) else ms_orgs:
            reverse.setdefault(str(ms_org).lower(), str(hf_org))
    return reverse


def _canonicalize_org(repo_id: str, reverse_orgs: Dict[str, str]) -> str:
    org, sep, name = repo_id.partition("/")
    if not sep:
        return repo_id
    mapped = reverse_orgs.get(org.lower())
    return f"{mapped}/{name}" if mapped else repo_id


def _merge_hygon_groups(  # noqa: C901
    hygon: HygonImporter,
    excluded: Set[str],
    drafts: Dict[str, RecipeDraft],
    existing: Dict[str, Dict[str, Any]],
) -> None:
    """Merge Hygon cookbook launches into existing or newly created drafts,
    attaching ``hygon/*`` quantizations to their base model's recipe."""
    reverse_orgs = _reverse_modelscope_orgs()
    owners: Dict[str, str] = {}
    for key, draft in drafts.items():
        for repo in draft.repo_ids:
            owners.setdefault(repo.lower(), key)
            owners.setdefault(model_stem(repo), key)
    for key, prev in existing.items():
        for model in prev.get("models") or []:
            repo = model["repo_id"]
            owners.setdefault(repo.lower(), key)
            owners.setdefault(model_stem(repo), key)

    for group in hygon.groups(excluded):
        primary_name = _canonicalize_org(group.name, reverse_orgs)
        key = next(
            (
                owners[name]
                for repo in group.launches
                for cand in (repo, _canonicalize_org(repo, reverse_orgs))
                for name in (cand.lower(), model_stem(cand))
                if name in owners
            ),
            recipe_key(primary_name),
        )
        if key not in drafts:
            if key in existing:
                prev = existing[key]
                drafts[key] = RecipeDraft(
                    name=prev["name"],
                    title=prev["title"],
                    provider=prev.get("provider") or "",
                    description=prev.get("description") or "",
                    categories=list(prev.get("categories") or []),
                )
            else:
                drafts[key] = RecipeDraft(
                    name=primary_name, title=primary_name.split("/")[-1]
                )
        draft = drafts[key]
        hf_repos = list(draft.repo_ids)
        if key in existing:
            prev_ms = {
                v["repo_id"].lower()
                for v in existing[key].get("variants") or []
                if v.get("source") == "model_scope"
            }
            for model in existing[key].get("models") or []:
                repo = model["repo_id"]
                if repo.lower() not in prev_ms and repo not in hf_repos:
                    hf_repos.append(repo)
        by_id = {r.lower(): r for r in hf_repos}
        by_name: Dict[str, str] = {}
        for r in hf_repos:
            by_name.setdefault(r.split("/")[-1].lower(), r)
        canonical: Dict[str, str] = {}
        for repo in group.launches:
            if repo.lower().startswith("hygon/"):
                continue
            mapped = _canonicalize_org(repo, reverse_orgs)
            if mapped.lower() in by_id:
                canonical[repo.lower()] = by_id[mapped.lower()]
            elif mapped.split("/")[-1].lower() in by_name:
                canonical[repo.lower()] = by_name[mapped.split("/")[-1].lower()]
            elif mapped != repo:
                canonical[repo.lower()] = mapped
        hygon.build(group, draft, canonical)
        for repo in draft.repo_ids:
            owners.setdefault(repo.lower(), key)
            owners.setdefault(model_stem(repo), key)


def _draft_primary_on_modelscope(draft: RecipeDraft) -> bool:
    """Whether ``draft``'s primary checkpoint may need ModelScope fallback."""
    primary_variants = [
        v for v in draft.variants if v["repo_id"].lower() == draft.name.lower()
    ]
    return bool(primary_variants) and all(
        v.get("source") == "model_scope" or deploys_from_modelscope(v)
        for v in primary_variants
    )


def import_recipes(  # noqa: C901
    fetcher: Fetcher,
    output: Path,
    sglang_checkout: Optional[Path],
    today: datetime.date,
    window_days: int,
    vllm_api: str = VLLM_API,
    catalog_repos: Optional[Set[str]] = None,
    icons: Optional[ProviderIcons] = None,
    sglang_release: Optional[str] = None,
    modelscope: Optional[ModelScopeIds] = None,
    omni_window_days: Optional[int] = None,
    hygon_checkout: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Report]:
    report = Report()
    catalog_repos = catalog_repos or set()
    hardware = load_hardware()
    excluded = load_excluded_checkpoints()
    existing = load_existing(output, excluded, report)

    drafts: Dict[str, RecipeDraft] = {}
    vllm = VLLMImporter(fetcher, hardware, report, vllm_api)
    taxonomy = vllm.taxonomy()
    for recipe in vllm.recipes():
        reason = vllm.skip_reason(recipe)
        if reason:
            report.skip(recipe["hf_id"], reason)
            continue
        draft = vllm.build(recipe, taxonomy)
        if draft.exclude_checkpoints(excluded, report):
            drafts[recipe_key(draft.name)] = draft

    sglang = (
        SGLangImporter(sglang_checkout, hardware, report, sglang_release)
        if sglang_checkout
        else None
    )
    if sglang:
        # A cookbook model joins the recipe that names one of its checkpoints,
        # or one of the same model's.
        owners: Dict[str, str] = {}
        for key, draft in drafts.items():
            for repo in draft.repo_ids:
                owners.setdefault(repo.lower(), key)
                owners.setdefault(model_stem(repo), key)
        for group in sglang.groups(excluded):
            key = next(
                (
                    owners[name]
                    for repo in group.commands
                    for name in (repo.lower(), model_stem(repo))
                    if name in owners
                ),
                recipe_key(group.name),
            )
            if key not in drafts:
                drafts[key] = RecipeDraft(
                    name=group.name, title=group.name.split("/")[-1]
                )
            sglang.build(group, drafts[key])

    hygon = HygonImporter(hygon_checkout, hardware, report) if hygon_checkout else None
    if hygon:
        _merge_hygon_groups(hygon, excluded, drafts, existing)

    candidates = sorted(drafts)
    primary_ms = {
        key for key in candidates if _draft_primary_on_modelscope(drafts[key])
    }
    with ThreadPoolExecutor(8) as pool:
        primary = dict(
            zip(
                candidates,
                pool.map(
                    lambda key: fetch_hub_info(
                        fetcher, drafts[key].name, key in primary_ms
                    ),
                    candidates,
                ),
            )
        )

    bare_maintained = _bare_maintained_checkpoints()
    built: Dict[str, RecipeDraft] = {}
    for key in candidates:
        draft = drafts[key]
        # An image, video or speech model may be given a window of its own.
        days = window_days
        if omni_window_days is not None and any(
            u["source"] == SOURCE_VLLM_OMNI for u in draft.upstream
        ):
            days = omni_window_days
        # Why a new model would be left out, unless the catalog names it.
        outside: Optional[Tuple[str, str]] = None
        if key not in existing:
            created = primary[key].created_at
            if created is None:
                outside = (key, "creation date unknown (gated or unreachable)")
            elif created < today - datetime.timedelta(days=days):
                outside = (
                    f"{key} ({created})",
                    f"created before the {days}-day window",
                )
        if outside and not catalog_repos & {r.lower() for r in [key, *draft.repo_ids]}:
            report.skip(*outside)
            continue
        if key in existing:
            keep_unsynced_sources(draft, existing[key])
            for model in existing[key].get("models") or []:
                if model["repo_id"].lower() in bare_maintained:
                    draft.add_repo(model["repo_id"])
        if not draft.variants:
            report.skip(key, "no importable configuration")
            continue
        built[key] = draft

    on_modelscope: Set[str] = set()
    for draft in built.values():
        on_modelscope |= mark_modelscope_checkpoints(draft)
    repos = sorted(
        {r.lower() for d in built.values() for r in d.repo_ids} - set(primary)
    )
    with ThreadPoolExecutor(8) as pool:
        hub = dict(
            zip(
                repos,
                pool.map(
                    lambda r: fetch_hub_info(fetcher, r, r in on_modelscope), repos
                ),
            )
        )
    hub.update(primary)

    # A non-hygon checkpoint linked via ModelScope in the Hygon cookbook that
    # is also hosted publicly on Hugging Face stays on the default hub so both
    # Hugging Face and ModelScope catalogs can deploy it.
    for draft in built.values():
        for variant in draft.variants:
            if (
                variant.get("origin", {}).get("source") == SOURCE_HYGON
                and variant.get("source") == "model_scope"
                and not variant["repo_id"].lower().startswith("hygon/")
            ):
                info = hub.get(variant["repo_id"].lower())
                if info and not info.on_modelscope_only and info.fingerprint:
                    variant.pop("source", None)

    recipes: Dict[str, Dict[str, Any]] = {}
    for key, draft in built.items():
        previous = existing.get(key)
        first_synced = (
            datetime.date.fromisoformat(str(previous["first_synced_at"]))
            if previous
            else today
        )
        org = draft.name.split("/")[0]
        recipes[key] = finish(
            draft, hub, first_synced, icons.icon(org) if icons else None
        )
        (report.updated if previous else report.added).append(draft.name)
    for key, previous in existing.items():
        if key not in recipes:
            recipes[key] = previous
            report.kept.append(previous["name"])

    if modelscope:
        repos = sorted({r for recipe in recipes.values() for r in recipe_repos(recipe)})
        ids = modelscope.resolve_all(repos)
        recipes = {key: with_modelscope_ids(r, ids) for key, r in recipes.items()}

    attach_checkpoint_bases(recipes.values(), hub)

    sources = {SOURCE_VLLM: {"url": vllm_api, "refs": dict(sorted(vllm.refs.items()))}}
    if sglang:
        sources[SOURCE_SGLANG] = {
            "url": SGLANG_COOKBOOK_URL,
            "repository": SGLANG_REPO_URL,
            "ref": sglang.ref,
        }
    if hygon:
        sources[SOURCE_HYGON] = {
            "url": HYGON_REPO_URL,
            "repository": f"{HYGON_REPO_URL}.git",
            "ref": hygon.ref,
        }
    document = {
        "schema_version": SCHEMA_VERSION,
        "synced_at": today.isoformat(),
        "sources": sources,
        "recipes": [recipes[key] for key in sorted(recipes)],
    }
    return document, report


def strip_maintained(document: Dict[str, Any]) -> None:
    """Keep only the upstream snapshot, including when a local file was removed."""
    retained = []
    for recipe in document.get("recipes", []):
        variants = recipe["variants"]
        recipe["variants"] = [
            v for v in variants if v["origin"]["source"] != SOURCE_GPUSTACK
        ]
        if recipe["variants"] or not variants:
            retained.append(recipe)
    document["recipes"] = retained


def hardware_key(hardware: Dict[str, Any]) -> tuple:
    """Compare device matchers, ignoring card count and hardware id aliases."""
    return (
        hardware["vendor"],
        hardware.get("vendor_variant"),
        tuple(sorted(hardware.get("gpu_names", []))),
    )


# Managed groups get role identities, peer addresses and local device bindings
# from the target cluster. Policy and performance settings remain tunable.
_MANAGED_PD_FLAGS = PD_FLAGS | {
    "--kv-connector",
    "--pd-disaggregation",
    "--vllm-pd-disaggregation",
    "--ec-transfer-config",
    "--encoder-bootstrap-port",
    "--encoder-transfer-backend",
    "--encoder-only",
    "--language-only",
    "--prometheus-host",
    "--prometheus-port",
    "--prefill",
    "--decode",
    "--encoder",
    "--epd-config",
    "--worker-urls",
}
_MANAGED_PD_ENV = PD_ENV | {"HCCL_IF_IP", "ASCEND_RT_VISIBLE_DEVICES"}


def _check_launch_settings(
    backend: str, params: List[str], env: Dict[str, str], *, disaggregated: bool
) -> List[str]:
    """Validate portable settings and publish known flags in their runtime spelling."""
    flags = set()
    normalized = []
    for param in params:
        name, sep, value = param.partition("=")
        if not re.fullmatch(r"--[\w.-]+", name):
            raise ValueError("use --flag or --flag=value")
        flag = name.replace("_", "-")
        flags.add(flag)
        if flag in ENGINE_PARALLEL_FLAGS[backend]:
            if not re.fullmatch(r"[1-9][0-9]*", value):
                raise ValueError(f"{flag} requires a positive integer")
            name = flag
        elif flag == PARALLEL_SWITCH[backend]:
            if sep:
                raise ValueError(f"{flag} is a flag without a value")
            name = flag
        elif backend == "vLLM" and flag == "--deploy-config":
            name = flag
        normalized.append(name + sep + value)
    if flags.intersection(PLATFORM_FLAGS[backend]):
        raise ValueError("GPUStack sets the deployment flags")
    if public_env(env) != env:
        raise ValueError("Set credentials on the deployment, outside the recipe.")
    if strip_platform_env(env) != env or set(env).intersection(MODELSCOPE_ENV):
        raise ValueError("GPUStack sets the deployment environment")
    if references_external_repo(params):
        raise ValueError("a maintained profile cannot add another checkpoint")
    if disaggregated and (
        any(
            f.partition(".")[0] in _MANAGED_PD_FLAGS
            or f.startswith("--disaggregation-")
            for f in flags
        )
        or set(env).intersection(_MANAGED_PD_ENV)
    ):
        raise ValueError("GPUStack sets the disaggregation connection settings")
    return normalized


class MaintainedProfile(BaseModel):
    """A reviewed launch shared by one or more accelerator models."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    contributor: Optional[RecipeContributor] = None
    issue: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Submission issue number in gpustack/gpustack. "
            "Without contributor, show Community only."
        ),
    )
    contribution_url: Optional[HttpUrl] = Field(
        default=None,
        description="Public link to the contribution, overriding the issue.",
    )
    backend: Literal["vLLM", "SGLang"]
    backend_version: Optional[str] = Field(
        default=None,
        description="Optional PEP 440 constraint on the packaged Runner, e.g. >=0.23.0.",
    )
    quantization: Optional[str] = Field(
        default=None, description="Precision of this checkpoint, e.g. bf16 or fp8."
    )
    hardware: List[str] = Field(
        min_length=1, description="IDs from hardware.yaml that use this same launch."
    )
    gpu_count: Optional[int] = Field(
        default=None, ge=1, description="GPUs per worker. Inferred for P/D and E/P/D."
    )
    worker_count: Optional[int] = Field(
        default=None,
        ge=1,
        description="Workers per deployment. Defaults to one or the sum of engine workers.",
    )
    disaggregation: Optional[RecipeDisaggregation] = None
    backend_parameters: List[str] = Field(
        default_factory=list, description="One --flag or --flag=value per item."
    )
    env: Dict[str, str] = Field(
        default_factory=dict,
        description="Public environment settings without credentials.",
    )

    @field_validator("disaggregation", mode="before")
    @classmethod
    def validate_group(cls, value: Any) -> Optional[RecipeDisaggregation]:
        if value is None:
            return None
        return RecipeDisaggregation.model_validate(value, strict=True, extra="forbid")

    @model_validator(mode="after")
    def validate_credit(self) -> "MaintainedProfile":
        url = self.contribution_url
        if url and not self.contributor:
            raise ValueError("a contribution link requires a contributor")
        if url and (url.username or url.password):
            raise ValueError("a contribution link cannot contain credentials")
        return self

    def origin(self) -> RecipeOrigin:
        """Publish the reviewed link without adding attribution to launch settings."""
        url = None
        if self.contribution_url:
            url = str(self.contribution_url)
        elif self.issue and self.contributor:
            url = f"https://github.com/gpustack/gpustack/issues/{self.issue}"
        return RecipeOrigin(
            source=SOURCE_GPUSTACK,
            community=bool(self.issue or self.contributor),
            contributor=self.contributor,
            url=url,
        )

    @model_validator(mode="after")
    def validate_launch(self) -> "MaintainedProfile":
        if self.backend_version is not None and not SpecifierSet(self.backend_version):
            raise ValueError("specify a backend version")
        pd = self.disaggregation
        self.backend_parameters = _check_launch_settings(
            self.backend,
            self.backend_parameters,
            self.env,
            disaggregated=pd is not None,
        )
        if pd:
            for role in pd.roles:
                role.backend_parameters = _check_launch_settings(
                    self.backend, role.backend_parameters, role.env, disaggregated=True
                )
        self.layout()
        return self

    def layout(self) -> Tuple[int, int]:
        """Cards per worker and total workers, matching the recipe editor."""
        if self.disaggregation is None:
            if self.gpu_count is None:
                raise ValueError("gpu_count is required for an aggregated launch")
            return self.gpu_count, self.worker_count or 1

        members = self.disaggregation.members
        if not members:
            raise ValueError("disaggregation requires engine roles")
        if self.worker_count == 1:
            # Co-location is explicit. Each replica must fit on this worker.
            if any(r.worker_count != 1 for r in members):
                raise ValueError("a role spans more than the declared worker_count")
            cards = sum(r.gpu_count * r.replicas for r in members)
            workers = 1
        else:
            cards = max(r.gpu_count for r in members)
            workers = sum(r.worker_count * r.replicas for r in members)
        if self.gpu_count is not None and self.gpu_count != cards:
            raise ValueError("gpu_count disagrees with engine roles")
        if self.worker_count is not None and self.worker_count != workers:
            raise ValueError("worker_count disagrees with engine roles")
        return cards, workers


REPO_PATTERN = r"^[a-zA-Z0-9_][\w.-]*/[a-zA-Z0-9_][\w.-]*$"


def standalone_icons(
    fetcher: Fetcher, icon_dir: Optional[Path] = None, vllm_api: str = VLLM_API
) -> ProviderIcons:
    """Reuse packaged assets. Only an explicit staging directory enables downloads."""
    icons = load_catalog_icons(DEFAULT_CATALOGS, by_family=True)
    for path in sorted((ICON_DIR / PROVIDER_ICONS).glob("*")):
        if path.suffix[1:] in ProviderIcons.SAVED:
            icons.setdefault(
                path.stem.lower(), f"/static/catalog_icons/{PROVIDER_ICONS}/{path.name}"
            )
    return ProviderIcons(fetcher, icons, icon_dir, vllm_api)


# Checkpoint names often publish nominal sizes even when the hub counts
# quantization scales as parameters or supplies no tensor count.
_NAMED_SIZE = re.compile(
    r"(?:^|[-_])(\d+(?:\.\d+)?)([MBT])(?:-A(\d+(?:\.\d+)?)B)?(?=$|[-_])",
    re.IGNORECASE,
)


def _named_parameters(repo: str) -> Tuple[Optional[int], Optional[int]]:
    matches = _NAMED_SIZE.findall(repo.split("/")[-1])
    if len(matches) != 1:
        return None, None
    count, unit, active = matches[0]
    total = int(float(count) * {"M": 10**6, "B": 10**9, "T": 10**12}[unit.upper()])
    return total, int(float(active) * 10**9) if active else None


def _context_length(config: dict) -> Optional[int]:
    from gpustack.utils.model_config import get_max_model_len

    # Read only declared dimensions. Transformer defaults can invent a context
    # length when a repository publishes an incomplete text configuration.
    text = (
        config.get("text_config")
        or config.get("llm_config")
        or config.get("language_config")
    )
    if not isinstance(text, dict):
        text = {}
    length = get_max_model_len(
        SimpleNamespace(**text),
        default=None,
        fallback_config=SimpleNamespace(**config),
    )
    # Some tokenizers represent an unspecified maximum with a huge sentinel.
    return length if length and length < 2**31 else None


def _card_description(repo: str, category: str, vision: bool, config: dict) -> str:
    purpose = {
        "llm": "image and text inputs" if vision else "text generation",
        "embedding": "generating embeddings",
        "reranker": "ranking search results",
        "speech_to_text": "speech recognition",
        "text_to_speech": "speech synthesis",
    }[category]
    name = repo.split("/")[-1]
    architecture = config["architectures"][0]
    return f"{name} uses the {architecture} architecture for {purpose}."


def _small_model_size(parameters: Optional[int]) -> Optional[str]:
    # The default card formatter rounds billions to one decimal place.
    if parameters and parameters < 10**9 and parameters % 100_000_000:
        return f"{parameters / 1e6:.1f}M"
    return None


class StandaloneModel(BaseModel):
    """Reviewed hub metadata stored with the profiles for offline builds."""

    model_config = ConfigDict(extra="forbid")
    repo_id: str = Field(pattern=REPO_PATTERN)
    source: Literal["huggingface", "model_scope"]
    category: Literal[
        "llm", "embedding", "reranker", "speech_to_text", "text_to_speech"
    ]
    first_synced_at: datetime.date
    created_at: datetime.date
    fingerprint: str = Field(pattern=r"^[a-f0-9]{16}$")
    quantization_key: str = Field(min_length=1)
    licenses: List[str] = Field(default_factory=list)
    parameters: Optional[int] = Field(default=None, gt=0)
    base_repo_id: Optional[str] = Field(default=None, pattern=REPO_PATTERN)
    modelscope_id: Optional[str] = Field(default=None, pattern=REPO_PATTERN)
    title: Optional[str] = Field(default=None, min_length=1)
    description: str = ""
    icon: Optional[str] = Field(
        default=None,
        pattern=r"^/static/catalog_icons/(providers/)?[\w.-]+\.(png|jpe?g|svg|webp|gif)$",
    )
    active_parameters: Optional[int] = Field(default=None, gt=0)
    context_length: Optional[int] = Field(default=None, gt=0)
    capabilities: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_card(self) -> "StandaloneModel":
        if self.active_parameters and (
            not self.parameters or self.active_parameters >= self.parameters
        ):
            raise ValueError("active_parameters must be smaller than parameters")
        if any(
            not value or value != value.strip() or value.startswith("context/")
            for value in self.capabilities
        ):
            raise ValueError(
                "use context_length for context and nonempty capability tags"
            )
        if self.source == "model_scope" and self.modelscope_id:
            raise ValueError("a ModelScope checkpoint cannot have a mirror")
        return self

    def recipe(self, icons: Dict[str, str]) -> Dict[str, Any]:
        org, title = self.repo_id.split("/")
        draft = RecipeDraft(
            name=self.repo_id,
            title=self.title or title,
            description=self.description,
            provider=org,
            repo_ids=[self.repo_id],
            card={
                "parameter_count": _small_model_size(self.parameters),
                "active_parameters": (
                    f"{self.active_parameters / 1e9:g}B"
                    if self.active_parameters
                    else None
                ),
                "context_length": self.context_length,
                "capabilities": list(dict.fromkeys(self.capabilities)),
            },
            categories=[self.category],
        )
        info = HubInfo(
            created_at=self.created_at,
            fingerprint=self.fingerprint,
            quantization_key=self.quantization_key,
            licenses=self.licenses,
            parameters=self.parameters,
        )
        recipe = finish(
            draft,
            {self.repo_id.lower(): info},
            self.first_synced_at,
            self.icon or icons.get(_family_key(self.repo_id)) or icons.get(org.lower()),
        )
        if self.base_repo_id:
            recipe["models"][0]["base_repo_id"] = self.base_repo_id
        if self.source == "model_scope":
            recipe["home"] = f"{MODELSCOPE_ENDPOINT}/models/{self.repo_id}"
        elif self.modelscope_id:
            recipe["modelscope_ids"] = {self.repo_id: self.modelscope_id}
        return recipe


def _public_checkpoint(
    fetcher: Fetcher, repo: str, source: str
) -> Tuple[HubInfo, dict, Optional[str]]:
    """Check the requested hub directly without substituting a similarly named model."""
    if not re.fullmatch(REPO_PATTERN, repo):
        raise ValueError("expected publisher/checkpoint")
    if source == "model_scope":
        url = f"{MODELSCOPE_ENDPOINT}/api/v1/models/{repo}"
        meta = (fetcher.get_json(url) or {}).get("Data") or {}
        if meta.get("IsAccessible") != 1:
            raise ValueError("repository unavailable")
        name = f"{meta.get('Path')}/{meta.get('Name')}"
        listing = (
            fetcher.get_json(f"{url}/repo/files?Revision=master&Recursive=true") or {}
        )
        paths = [f["Path"] for f in (listing.get("Data") or {}).get("Files", [])]
        files = f"{MODELSCOPE_ENDPOINT}/models/{repo}/resolve/master"
        info = HubInfo(
            created_at=datetime.datetime.fromtimestamp(
                int(meta["CreatedTime"]), datetime.timezone.utc
            ).date(),
            licenses=[meta["License"]] if meta.get("License") else [],
        )
    else:
        meta = fetcher.get_json(f"{HF_ENDPOINT}/api/models/{repo}") or {}
        if not meta or meta.get("gated") or meta.get("private"):
            raise ValueError("repository unavailable or gated")
        name = meta.get("id", "")
        paths = [f["rfilename"] for f in meta.get("siblings", [])]
        files = f"{HF_ENDPOINT}/{repo}/resolve/main"
        info = _hub_metadata(meta)
    if name.casefold() != repo.casefold():
        raise ValueError(f"repository redirected to {name}")
    if not any(
        re.fullmatch(
            r"(?:model|quant_model_weight\w*|pytorch_model)(?:[.-].+)?\.(?:safetensors|bin)",
            path,
        )
        for path in paths
    ):
        raise ValueError("no weight files listed")
    config = fetcher.get_json(f"{files}/config.json")
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("architectures"), list)
        or not config["architectures"]
    ):
        raise ValueError("no identifiable config.json")
    _read_checkpoint(info, config, fetcher, files)
    if not info.fingerprint:
        raise ValueError("no identifiable config.json")
    if source == "model_scope":
        tensors = (meta.get("ModelInfos") or {}).get("safetensor") or {}
        # Packed tensor elements do not represent individual parameters.
        count = str(tensors.get("model_size", ""))
        if info.quantization_key == "none" and count.isdecimal() and int(count):
            info.parameters = int(count)
    return info, config, meta.get("pipeline_tag")


def inspect_model(
    fetcher: Fetcher,
    repo: str,
    source: str,
    today: datetime.date,
    modelscope_id: Optional[str] = None,
) -> StandaloneModel:
    """Propose a card only when public weights and model metadata are available."""
    from gpustack.scheduler.model_registry import detect_model_type

    info, config, task = _public_checkpoint(fetcher, repo, source)
    category = detect_model_type(config.get("architectures", [])).value
    if category == "unknown":
        raise ValueError("unrecognized model architecture")
    if modelscope_id:
        if source != "huggingface":
            raise ValueError("only Hugging Face checkpoints can have a mirror")
        mirror, _, _ = _public_checkpoint(fetcher, modelscope_id, "model_scope")
        if (info.fingerprint, info.quantization_key) != (
            mirror.fingerprint,
            mirror.quantization_key,
        ):
            raise ValueError("ModelScope architecture or quantization mismatch")
    if task in ("feature-extraction", "sentence-similarity") and category == "llm":
        category = "embedding"
    vision = task == "image-text-to-text" or any(
        config.get(key) for key in ("vision_config", "vit_config", "vision_lora")
    )
    nominal, active = _named_parameters(repo)
    info.parameters = nominal or info.parameters
    return StandaloneModel(
        description=_card_description(repo, category, vision, config),
        active_parameters=active,
        context_length=_context_length(config),
        capabilities=["vision"] if vision else [],
        modelscope_id=modelscope_id,
        repo_id=repo,
        source=source,
        category=category,
        first_synced_at=today,
        created_at=info.created_at,
        fingerprint=info.fingerprint,
        quantization_key=info.quantization_key,
        licenses=info.licenses,
        parameters=info.parameters,
        base_repo_id=info.base_repo_id,
    )


ProfileList = Annotated[List[MaintainedProfile], Field(min_length=1)]


class StandaloneProfiles(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StandaloneModel
    profiles: ProfileList


PROFILE_FILE = TypeAdapter(Union[ProfileList, StandaloneProfiles])


def profile_schema() -> dict:
    """Offer hardware completion from the same mapping the importer reads."""
    from gpustack.schemas.models import RoleNameEnum
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

    schema = PROFILE_FILE.json_schema()
    definitions = schema["$defs"]
    # Maintained files are reviewed against the current schema. Unknown fields
    # must fail here even when a deployed server can ignore newer API fields.
    for definition in definitions.values():
        if definition.get("type") == "object":
            definition["additionalProperties"] = False
    pd = definitions["RecipeDisaggregation"]
    pd["required"] = ["mode", "roles"]
    pd["properties"]["mode"]["enum"] = sorted(
        set(load_pd_mode_catalog().recipes) - {"custom"}
    )
    pd["properties"]["roles"]["minItems"] = 2
    definitions["RecipeRole"]["properties"]["name"]["enum"] = [
        role.value for role in RoleNameEnum
    ]
    profile = definitions["MaintainedProfile"]
    profile["anyOf"] = [
        {"required": [key], "properties": {key: {"type": kind}}}
        for key, kind in [("gpu_count", "integer"), ("disaggregation", "object")]
    ]
    hardware = profile["properties"]["hardware"]
    hardware["items"]["enum"] = sorted(load_hardware())
    hardware["uniqueItems"] = True
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "GPUStack deployment recipe",
        **schema,
    }


def catalog_checkpoints() -> Dict[str, Dict[str, Any]]:
    """Index existing catalog checkpoints that may have no upstream recipe."""
    hf = yaml.safe_load(HF_CATALOG.read_text())["model_sets"]
    ms = yaml.safe_load(MS_CATALOG.read_text())["model_sets"]
    mirrors = {
        card["name"]: {
            spec["model_scope_model_id"].lower(): spec["model_scope_model_id"]
            for spec in card["specs"]
            if spec.get("model_scope_model_id")
        }
        for card in ms
    }
    aliases = {
        repo.lower(): mirror
        for repo, mirror in (
            yaml.safe_load(MODELSCOPE_FILE.read_text()).get("models") or {}
        ).items()
    }
    checkpoints = {}
    for card in hf:
        for spec in card["specs"]:
            repo = spec.get("huggingface_repo_id")
            if not repo:
                continue
            mirror = mirrors.get(card["name"], {}).get(
                (aliases.get(repo.lower(), repo) or "").lower()
            )
            checkpoints[repo.lower()] = {
                "name": repo,
                "title": card["name"],
                "categories": card["categories"],
                "models": [{"repo_id": repo}],
                "modelscope_ids": {repo: mirror} if mirror else {},
                "variants": [],
            }
    return checkpoints


def profile_owners(document: Dict[str, Any]) -> Dict[str, tuple]:
    """An exact checkpoint takes its upstream metadata ahead of the catalog's."""
    owners = {}
    catalog = catalog_checkpoints()
    for recipe in document["recipes"]:
        for model in recipe["models"]:
            repo = model["repo_id"].lower()
            if repo in owners:
                raise ValueError(f"ambiguous checkpoint: {repo}")
            # Keep the catalog's Hugging Face default when both hubs serve a
            # checkpoint, even if every upstream launch selects ModelScope.
            source = "huggingface" if repo in catalog else _owner_source(recipe, repo)
            owners[repo] = (recipe, model, source)
    excluded = load_excluded_checkpoints()
    for repo, recipe in catalog.items():
        if repo in excluded:
            continue
        owners.setdefault(repo, (recipe, recipe["models"][0], "huggingface"))
    return owners


def _owner_source(recipe: dict, key: str) -> str:
    sources = {
        v.get("source", "huggingface")
        for v in recipe["variants"]
        if v["repo_id"].lower() == key
    }
    return "model_scope" if sources == {"model_scope"} else "huggingface"


def _profile_target(
    key: str, data: Any, owners: Dict[str, tuple], icons: Dict[str, str]
) -> Tuple[dict, dict, str, List[MaintainedProfile]]:
    content = PROFILE_FILE.validate_python(data)
    if isinstance(content, list):
        if key not in owners:
            raise ValueError(f"unknown checkpoint {key}")
        recipe, model, source = owners[key]
        return recipe, model, source, content

    card = content.model
    if card.repo_id.lower() != key:
        raise ValueError("model repository must match the profile path")
    if key in owners:
        # An upstream or catalog card takes ownership when it gains this checkpoint.
        recipe, model, source = owners[key]
        if card.source != source:
            raise ValueError("check the new owner's model hub before merging")
    else:
        recipe = card.recipe(icons)
        model = recipe["models"][0]
    return recipe, model, card.source, content.profiles


def _profile_topology(variant: dict) -> str:
    """A maintained profile supplements upstream coverage per deployment layout."""
    pd = variant.get("disaggregation")
    if pd:
        return f"{pd.get('topology', 'pd')}:{pd['mode']}"
    return MULTI_NODE if variant["hardware"].get("worker_count", 1) > 1 else SINGLE_NODE


def _profile_slot(variant: dict) -> tuple:
    return (
        variant["repo_id"].lower(),
        variant["backend"],
        hardware_key(variant["hardware"]),
        _profile_topology(variant),
    )


def _maintained_variant(
    profile: MaintainedProfile, entry: dict, model: dict, source: str
) -> dict:
    repo = model["repo_id"]
    variant = {
        "name": f"gpustack:{profile.backend.lower()}:{repo}:{entry['id']}",
        "repo_id": repo,
        **({"source": source} if source == "model_scope" else {}),
        "quantization_key": model.get("quantization_key"),
        **profile.model_dump(
            exclude={
                "hardware",
                "gpu_count",
                "worker_count",
                "contributor",
                "issue",
                "contribution_url",
            },
            exclude_defaults=True,
        ),
        "hardware": entry,
    }
    topology = _profile_topology(variant)
    if topology != SINGLE_NODE:
        variant["name"] += f":{topology}"
    if pd := profile.disaggregation:
        from gpustack.server.pd.mode_catalog import get_pd_mode

        mode = get_pd_mode(pd.mode)
        if not mode or pd.mode == "custom":
            raise ValueError(f"expected a managed PD mode, got {pd.mode}")
        variant.update(
            strategy=topology,
            label=mode.transport or pd.mode,
            strategy_label=mode.transport or pd.mode,
            strategy_short="E/P/D" if pd.topology == "epd" else "P/D",
        )
    else:
        variant.update(
            maintained_strategy(
                profile.backend,
                profile.backend_parameters,
                entry["gpu_count"],
                entry.get("worker_count", 1),
            )
        )
    variant["verification"] = PROVIDED
    variant["origin"] = profile.origin().model_dump(exclude_defaults=True)
    return variant


def _launch_gpu_count(
    backend: str, params: List[str], env: Dict[str, str], workers: int, entry: dict
) -> int:
    count = required_gpus(backend, params)
    if "--omni" not in params or not any(
        flag_name(p) == "--deploy-config" for p in params
    ):
        return count

    # Bundled stage devices are logical GPU slots local to one worker.
    if workers != 1:
        raise ValueError("a bundled Omni deploy config requires a single worker")
    from gpustack.policies.omni_profiles import (
        resolve_omni_memory_plan,
        resolve_omni_platform,
    )

    # Stage device assignments can span cards without tensor parallelism.
    plan = resolve_omni_memory_plan(
        SimpleNamespace(env=env, categories=[]),
        profile=None,
        platform=resolve_omni_platform(SimpleNamespace(vendor=entry["vendor"])),
        declared_arguments=params,
    )
    if not plan.has_explicit_topology:
        raise ValueError("use a bundled Omni deploy config with known devices")
    if count > 1 and count != plan.required_gpus:
        raise ValueError("parallelism flags conflict with the Omni deploy config")
    return plan.required_gpus


def _validate_gpu_count(profile: MaintainedProfile, entry: dict) -> None:
    """Check the launch topology for the target accelerator."""
    params = profile.backend_parameters
    if pd := profile.disaggregation:
        for role in pd.members:
            count = _launch_gpu_count(
                profile.backend,
                params + role.backend_parameters,
                {**profile.env, **role.env},
                role.worker_count,
                entry,
            )
            if count != role.gpu_count * role.worker_count:
                raise ValueError(
                    f"{role.name}: gpu_count * worker_count must match parallelism per replica"
                )
        return
    cards, workers = profile.layout()
    count = _launch_gpu_count(profile.backend, params, profile.env, workers, entry)
    if count != cards * workers:
        raise ValueError("gpu_count must match the launch topology")


def _require_runner(profile: MaintainedProfile, entry: dict) -> None:
    from gpustack.server.recipes import BackendCatalog, resolve_version

    versions = BackendCatalog([], []).platform_versions(
        profile.backend, entry["vendor"], entry.get("vendor_variant")
    )
    if not resolve_version(profile.backend_version, versions):
        constraint = profile.backend_version or "(any version)"
        raise ValueError(
            f"no runner for {profile.backend} {constraint} on {entry['id']}"
        )

    if profile.disaggregation:
        for role in profile.disaggregation.members:
            if (
                role.backend_version is not None
                and role.backend_version not in versions
            ):
                raise ValueError(
                    f"no runner for {role.name} {profile.backend} "
                    f"{role.backend_version} on {entry['id']}"
                )


def _profile_files(directory: Path) -> Iterable[Path]:
    """Catch misplaced recipes before a build can silently omit them."""
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".yaml", ".yml"} or not path.is_file():
            continue
        relative = path.relative_to(directory)
        if relative.as_posix() == HARDWARE_FILE.name:
            continue
        key = relative.with_suffix("").as_posix()
        if (
            path.suffix != ".yaml"
            or key != key.lower()
            or not re.fullmatch(REPO_PATTERN, key)
        ):
            raise ValueError(
                f"{path}: expected lowercase <publisher>/<checkpoint>.yaml"
            )
        yield path


def add_maintained(
    document: Dict[str, Any],
    directory: Path = MAINTAINED_DIR,
    icon_dir: Path = ICON_DIR,
) -> None:
    """Publish reviewed model cards and profiles, preferring upstream coverage."""
    hardware = load_hardware()
    owners = profile_owners(document)
    covered = {
        _profile_slot(v)
        for recipe in document["recipes"]
        for v in recipe["variants"]
        if v.get("hardware")
    }
    existing = {r["name"]: r for r in document["recipes"]}
    excluded = load_excluded_checkpoints()
    icons = load_catalog_icons(DEFAULT_CATALOGS, by_family=True)
    seen = set()
    for path in _profile_files(directory):
        checkpoint_key = path.relative_to(directory).with_suffix("").as_posix()
        if checkpoint_key in excluded:
            raise ValueError(f"{path}: excluded checkpoint")
        try:
            recipe, model, source, profiles = _profile_target(
                checkpoint_key, yaml.safe_load(path.read_text()), owners, icons
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if checkpoint_key not in owners and recipe.get("icon"):
            asset = recipe["icon"].removeprefix("/static/catalog_icons/")
            if not (icon_dir / asset).is_file() and not (ICON_DIR / asset).is_file():
                raise ValueError(f"{path}: missing catalog icon {asset}")
        repo = model["repo_id"]
        for profile in profiles:
            layout = profile.layout()
            for card in profile.hardware:
                entry = hardware_entry(hardware, card, *layout)
                if not entry:
                    raise ValueError(f"{path}: unknown hardware {card}")
                variant = _maintained_variant(profile, entry, model, source)
                slot = _profile_slot(variant)
                if slot in seen:
                    raise ValueError(
                        f"{path}: duplicate {profile.backend} profile "
                        f"for {card} ({_profile_topology(variant)})"
                    )
                seen.add(slot)
                _validate_gpu_count(profile, entry)
                if slot in covered:
                    # Shadowed profiles can return on the next upstream refresh.
                    validate_recipe_disaggregation(
                        RecipeVariant.model_validate(variant)
                    )
                    logger.info(
                        "%s: upstream covers %s on %s (%s)",
                        repo,
                        profile.backend,
                        card,
                        _profile_topology(variant),
                    )
                    continue
                _require_runner(profile, entry)
                if recipe["name"] not in existing:
                    document["recipes"].append(recipe)
                    existing[recipe["name"]] = recipe
                elif existing[recipe["name"]] is not recipe:
                    raise ValueError(f"{path}: conflicting recipe name {repo}")
                recipe["variants"].append(variant)
    validate_recipe_document(document)


HEADER = """\
# Generated by hack/import_recipes.py (make sync-recipes). Do not edit by hand:
# a rerun rewrites it. Upstream: vLLM recipes (https://recipes.vllm.ai) and the
# SGLang cookbook (https://docs.sglang.io/cookbook), Apache-2.0; Hygon
# inference cookbook (https://github.com/HYGON-AI/inference-cookbook-das), MIT.
"""


def attach_checkpoint_bases(
    recipes: Iterable[Dict[str, Any]], hub: Optional[Dict[str, HubInfo]] = None
) -> None:
    """Record quantization lineage for offline builds and catalog matching."""
    overrides = (
        yaml.safe_load((IMPORT_CONFIG / "quantization-bases.yaml").read_text()) or {}
    )
    overrides = {repo.lower(): base for repo, base in overrides.items()}
    for recipe in recipes:
        models = recipe.get("models", [])
        inferred = quantization_bases(
            (model["repo_id"] for model in models), recipe.get("modelscope_ids", {})
        )
        for model in models:
            repo = model["repo_id"]
            info = (hub or {}).get(repo.lower())
            base = (
                overrides.get(repo.lower())
                or (info and info.base_repo_id)
                or model.get("base_repo_id")
                or inferred.get(repo)
            )
            if base:
                model["base_repo_id"] = base


def write_document(document: Dict[str, Any], output: Path) -> None:
    attach_checkpoint_bases(document.get("recipes", []))
    text = yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100)
    # OTA serves these exact bytes. Keep the existing document if the server
    # would reject its replacement during refresh.
    raw = (HEADER + text).encode("utf-8")
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError(
            f"recipe document is {len(raw)} bytes, exceeding the "
            f"source download limit of {MAX_SOURCE_BYTES} bytes"
        )
    output.write_bytes(raw)
    if output == DEFAULT_OUTPUT:
        (MAINTAINED_DIR / "schema.json").write_text(
            json.dumps(profile_schema(), indent=2) + "\n"
        )


def print_report(report: Report) -> None:
    print(f"added ({len(report.added)}): {', '.join(sorted(report.added))}")
    print(f"updated ({len(report.updated)}): {', '.join(sorted(report.updated))}")
    print(
        f"kept as last synced ({len(report.kept)}): "
        f"{', '.join(sorted(report.kept))}"
    )
    reasons: Dict[str, List[str]] = {}
    for key, reason in report.skipped.items():
        reasons.setdefault(reason, []).append(key)
    print(f"skipped ({len(report.skipped)}):")
    for reason, keys in sorted(reasons.items(), key=lambda item: -len(item[1])):
        print(f"  {reason}: {len(keys)}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--inspect-model",
        metavar="ORG/MODEL",
        help="print a standalone profile template from public hub metadata",
    )
    parser.add_argument(
        "--model-source", choices=("huggingface", "model_scope"), default="huggingface"
    )
    action.add_argument(
        "--build-only",
        action="store_true",
        help="rebuild local profiles from the packaged upstream snapshot without fetching",
    )
    parser.add_argument(
        "--sglang", type=Path, help="an sglang checkout, which holds the cookbook"
    )
    parser.add_argument(
        "--sglang-release",
        help="the newest SGLang release, which an image tagged latest stands for",
    )
    parser.add_argument(
        "--hygon-cookbook",
        type=Path,
        help="a checkout of HYGON-AI/inference-cookbook-das",
    )
    parser.add_argument("--vllm-api", default=VLLM_API)
    parser.add_argument(
        "--modelscope-id",
        help="check a mirror when inspecting a public Hugging Face checkpoint",
    )
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument(
        "--omni-window-days",
        type=int,
        help="the window for new image, video and speech models (vLLM-Omni "
        "recipes); defaults to --window-days",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        action="append",
        help="a model catalog whose models are imported whatever their age; "
        "defaults to the packaged ones",
    )
    parser.add_argument("--today", type=datetime.date.fromisoformat)
    parser.add_argument("--cache-dir", type=Path, help="reuse HTTP responses here")
    parser.add_argument(
        "--modelscope-unresolved",
        type=Path,
        help="write the repositories no ModelScope copy was found for here, one "
        "per line, to be mapped by hand in hack/recipes/modelscope.yaml",
    )
    parser.add_argument(
        "--icon-dir",
        type=Path,
        help="stage provider logos here (inspection downloads only when specified)",
    )
    args = parser.parse_args(argv)
    if not args.inspect_model and (
        args.modelscope_id or args.model_source != "huggingface"
    ):
        parser.error("--model-source and --modelscope-id require --inspect-model")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.inspect_model:
        fetcher = Fetcher(args.cache_dir, None)
        model = inspect_model(
            fetcher,
            args.inspect_model,
            args.model_source,
            args.today or datetime.date.today(),
            args.modelscope_id,
        )
        # A native ModelScope publisher need not own the same Hugging Face name.
        icon_dir = args.icon_dir if model.source == "huggingface" else None
        icons = standalone_icons(fetcher, icon_dir, args.vllm_api)
        model.icon = icons.checkpoint_icon(model.repo_id)
        print("# yaml-language-server: $schema=../schema.json")
        print(
            yaml.safe_dump(
                {
                    "model": model.model_dump(mode="json", exclude_none=True),
                    "profiles": [],
                },
                sort_keys=False,
            )
        )
        return 0
    if args.build_only:
        document = yaml.safe_load(args.output.read_text())
        strip_maintained(document)
        add_maintained(document, icon_dir=args.icon_dir or ICON_DIR)
        write_document(document, args.output)
        return 0

    fetcher = Fetcher(args.cache_dir, os.environ.get("HF_TOKEN"))
    modelscope = ModelScopeIds(fetcher)
    document, report = import_recipes(
        fetcher,
        args.output,
        args.sglang,
        args.today or datetime.date.today(),
        args.window_days,
        args.vllm_api,
        load_catalog_repos(args.catalog or DEFAULT_CATALOGS),
        ProviderIcons(
            fetcher,
            load_catalog_icons(args.catalog or DEFAULT_CATALOGS),
            args.icon_dir or ICON_DIR,
            args.vllm_api,
        ),
        args.sglang_release,
        modelscope,
        args.omni_window_days,
        args.hygon_cookbook,
    )
    add_maintained(document, icon_dir=args.icon_dir or ICON_DIR)
    write_document(document, args.output)
    print_report(report)
    unresolved = sorted(set(modelscope.unresolved))
    print(f"not found on ModelScope ({len(unresolved)}): {', '.join(unresolved)}")
    if args.modelscope_unresolved:
        args.modelscope_unresolved.write_text("".join(f"{r}\n" for r in unresolved))
    print(f"wrote {len(document['recipes'])} recipes to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
