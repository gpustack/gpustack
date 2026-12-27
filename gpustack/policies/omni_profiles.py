"""vLLM-Omni stage memory profile loading, matching, and resolution.

Design goal
-----------
vLLM-Omni runs heterogeneous multi-stage pipelines (TTS, Omni-LLM, Hybrid
AR+Diffusion, Pure Diffusion Image/Video, and Omni STT). Unlike weight-only
diffusion runners or single-engine LLMs, vLLM-backed stages reserve fixed
whole-card ``gpu_memory_utilization`` fractions per stage (e.g. Qwen3-TTS runs
two 0.3 stages on GPU 0 = 60% of the card regardless of small weight size) and
may pin stages to specific logical devices across multiple GPUs or platforms.

This module resolves per-logical-GPU memory plans from a bundled upstream
snapshot (``gpustack/assets/vllm-omni-profiles.yaml``, refreshed via
``hack/sync_vllm_omni_profiles.py --ref <tag>``).

Scope and non-goals
-------------------
Modeled here:
- Bundled upstream model profiles, ``config_variants`` (e.g.
  ``enable_audio_output=False``), and official ``deploy_configs`` (with
  ``base_config`` inheritance and CUDA/NPU/ROCm/MUSA/XPU platform overrides).
- Common CLI overrides: ``--deploy-config`` / ``--stage-configs-path``,
  ``--stage-id``, ``--stage-overrides`` (``devices`` and
  ``gpu_memory_utilization``), ``--gpu-memory-utilization``, and
  ``GPUSTACK_MODEL_VRAM_CLAIM`` (zeroes card fractions while preserving
  topology GPU count).
- Modality defaults for unmatched models (TTS: 0.6, Omni-LLM/STT: 0.9, pure
  Image/Video diffusion: weight-based).

Intentionally NOT replicated here:
- Upstream vLLM-Omni's internal config compiler, parallel strategy formulas
  (HSDP, Ulysses/Ring/AllGather SP, CFG parallel, ``num_replicas``,
  ``step_replicas``, nested ``parallel_config`` precedence), and startup
  validation rules. Tracking those inside GPUStack creates tight version
  coupling and combinatorial maintenance overhead; upstream vLLM-Omni remains
  the source of truth for validating those options at launch.

Fallback policy for unmodeled configs
-------------------------------------
When ``has_unmodeled_omni_config`` detects custom unbundled deploy configs or
advanced diffusion/omni parallelism flags, scheduling preserves existing
auto-scheduling and weight-sharding compatibility (avoiding hard rejections or
forced full-weight over-allocation), emits a non-blocking notice that resource
estimation is approximate, and skips automatic worker ``--tensor-parallel-size``
injection so user-supplied launch flags are passed through intact.
"""

from dataclasses import dataclass, field
from importlib.resources import files
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gpustack_runtime.detector import ManufacturerEnum
import yaml

from gpustack.policies.utils import get_vram_claim_from_model_env
from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.schemas.models import CategoryEnum, Model, get_backend
from gpustack.utils.command import find_bool_parameter, find_last_parameter
from gpustack.utils.context_length import vllm_placement_arguments
from gpustack.utils.inference_backend import (
    cached_backend_definition,
    versioned_run_command,
)
from gpustack.utils.vllm_topology import parse_user_parallelism

logger = logging.getLogger(__name__)

_ASSET_NAME = "vllm-omni-profiles.yaml"

# Default card-fraction fallbacks for vLLM-Omni models that are not present in
# the bundled profile snapshot.
DEFAULT_OMNI_TTS_GPU_MEMORY_UTILIZATION = 0.6
DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION = 0.9

# When an LLM stage in a deploy profile omits gpu_memory_utilization, vLLM's
# engine default (0.9) applies.
_VLLM_STAGE_DEFAULT_GMU = 0.9

_TOKEN_SPLIT_RE = re.compile(r"[-_.]+")
_SHORT_KEY_MIN_LEN = 5


@dataclass(frozen=True)
class OmniStageSpec:
    stage_id: int
    stage_type: str  # "llm" or "diffusion"
    devices: str = "0"
    gpu_memory_utilization: Optional[float] = None


@dataclass(frozen=True)
class OmniConfigVariant:
    when: Dict[str, Any]
    stages: Tuple[OmniStageSpec, ...]
    platforms: Dict[str, Tuple[Dict[str, Any], ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class OmniDeployConfigEntry:
    name: str
    stages: Tuple[OmniStageSpec, ...]
    platforms: Dict[str, Tuple[Dict[str, Any], ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class OmniProfileEntry:
    model_type: str
    deploy_config: str
    stages: Tuple[OmniStageSpec, ...]
    hf_architectures: Tuple[str, ...] = ()
    model_arch: Optional[str] = None
    diffusers_classes: Tuple[str, ...] = ()
    platforms: Dict[str, Tuple[Dict[str, Any], ...]] = field(default_factory=dict)
    config_variants: Tuple[OmniConfigVariant, ...] = ()


@dataclass(frozen=True)
class ResolvedOmniMemoryPlan:
    """Resolved per-GPU-slot memory plan for a vLLM-Omni deployment.

    ``slot_fractions`` is ordered by logical device slot index (``0, 1, ...``)
    matching the order in which vLLM-Omni addresses ``CUDA_VISIBLE_DEVICES``
    (which GPUStack workers expose in ascending ``sorted(gpu_indexes)`` order).
    A slot fraction of ``0.0`` means that slot reserves VRAM by weight estimate
    rather than by whole-card fraction. Values above ``1.0`` are preserved so
    overcommitted stage layouts are rejected by fit checks.
    """

    slot_fractions: Tuple[float, ...]
    has_diffusion_stage: bool
    source: str
    stage_count: int = 1
    has_explicit_topology: bool = False
    active_slots: Tuple[bool, ...] = ()
    has_unbounded_stage: bool = False
    is_partial_stage: bool = False

    @property
    def required_gpus(self) -> int:
        return len(self.slot_fractions)

    @property
    def active_slot_flags(self) -> Tuple[bool, ...]:
        if len(self.active_slots) == len(self.slot_fractions):
            return self.active_slots
        return (True,) * len(self.slot_fractions)

    @property
    def active_slot_count(self) -> int:
        return sum(1 for active in self.active_slot_flags if active)

    @property
    def uses_card_fraction(self) -> bool:
        return any(f > 0 for f in self.slot_fractions)

    @property
    def is_fraction_capped(self) -> bool:
        """Whether full-model VRAM must fit inside the stage utilization budget."""
        return (
            self.uses_card_fraction
            and not self.has_unbounded_stage
            and not self.is_partial_stage
        )

    @property
    def has_overcommitted_slot(self) -> bool:
        return any(f > 1.0 for f in self.slot_fractions)

    @property
    def max_fraction(self) -> float:
        return max(self.slot_fractions) if self.slot_fractions else 0.0


_profiles_cache: Optional[Dict[str, OmniProfileEntry]] = None
_deploy_configs_cache: Optional[Dict[str, OmniDeployConfigEntry]] = None


def _parse_stage_specs(
    raw_stages: Any, default_type: str = "llm"
) -> Tuple[OmniStageSpec, ...]:
    stages: List[OmniStageSpec] = []
    for s in raw_stages or []:
        if not isinstance(s, dict) or "stage_id" not in s:
            continue
        gmu = s.get("gpu_memory_utilization")
        raw_type = s.get("type")
        stage_type = str(raw_type) if raw_type else default_type
        stages.append(
            OmniStageSpec(
                stage_id=int(s["stage_id"]),
                stage_type=stage_type,
                devices=str(s.get("devices", "0")),
                gpu_memory_utilization=(
                    float(gmu)
                    if isinstance(gmu, (int, float)) and not isinstance(gmu, bool)
                    else None
                ),
            )
        )
    return tuple(stages)


def _parse_platforms_map(raw_platforms: Any) -> Dict[str, Tuple[Dict[str, Any], ...]]:
    platforms: Dict[str, Tuple[Dict[str, Any], ...]] = {}
    if not isinstance(raw_platforms, dict):
        return platforms
    for plat, ovs in raw_platforms.items():
        if isinstance(ovs, list):
            platforms[str(plat).lower()] = tuple(
                ov for ov in ovs if isinstance(ov, dict)
            )
    return platforms


def _parse_config_variants(raw_variants: Any) -> Tuple[OmniConfigVariant, ...]:
    variants: List[OmniConfigVariant] = []
    for v in raw_variants or []:
        if not isinstance(v, dict) or not isinstance(v.get("when"), dict):
            continue
        stages = _parse_stage_specs(v.get("stages"))
        if not stages:
            continue
        variants.append(
            OmniConfigVariant(
                when=dict(v["when"]),
                stages=stages,
                platforms=_parse_platforms_map(v.get("platforms")),
            )
        )
    return tuple(variants)


def _load_asset_caches(reload: bool = False) -> None:
    global _profiles_cache, _deploy_configs_cache
    if _profiles_cache is not None and _deploy_configs_cache is not None and not reload:
        return

    raw_text = (
        files("gpustack.assets").joinpath(_ASSET_NAME).read_text(encoding="utf-8")
    )
    data = yaml.safe_load(raw_text) or {}

    parsed_models: Dict[str, OmniProfileEntry] = {}
    for model_type, entry in (data.get("models") or {}).items():
        if not isinstance(entry, dict):
            continue
        stages = _parse_stage_specs(entry.get("stages"))
        if not stages:
            continue
        parsed_models[str(model_type)] = OmniProfileEntry(
            model_type=str(model_type),
            deploy_config=str(entry.get("deploy_config", "")),
            stages=stages,
            hf_architectures=tuple(
                str(a) for a in (entry.get("hf_architectures") or []) if a
            ),
            model_arch=(str(entry["model_arch"]) if entry.get("model_arch") else None),
            diffusers_classes=tuple(
                str(c) for c in (entry.get("diffusers_classes") or []) if c
            ),
            platforms=_parse_platforms_map(entry.get("platforms")),
            config_variants=_parse_config_variants(entry.get("config_variants")),
        )

    parsed_deploys: Dict[str, OmniDeployConfigEntry] = {}
    for name, entry in (data.get("deploy_configs") or {}).items():
        if not isinstance(entry, dict):
            continue
        stages = _parse_stage_specs(entry.get("stages"), default_type="")
        if not stages:
            continue
        parsed_deploys[str(name)] = OmniDeployConfigEntry(
            name=str(name),
            stages=stages,
            platforms=_parse_platforms_map(entry.get("platforms")),
        )

    _profiles_cache = parsed_models
    _deploy_configs_cache = parsed_deploys


def load_omni_profiles(reload: bool = False) -> Dict[str, OmniProfileEntry]:
    """Load and cache bundled vLLM-Omni model profiles from gpustack/assets."""
    _load_asset_caches(reload=reload)
    return _profiles_cache or {}


def load_omni_deploy_configs(reload: bool = False) -> Dict[str, OmniDeployConfigEntry]:
    """Load and cache bundled vLLM-Omni deploy YAML configs from gpustack/assets."""
    _load_asset_caches(reload=reload)
    return _deploy_configs_cache or {}


def resolve_omni_platform(gpu_device: Any) -> str:
    """Map a GPUStack GPU device to a vLLM-Omni platform key."""
    vendor = (getattr(gpu_device, "vendor", None) or "").lower()
    gpu_type = (getattr(gpu_device, "type", None) or "").lower()
    if vendor == ManufacturerEnum.ASCEND.value or gpu_type == "cann":
        return "npu"
    if vendor == ManufacturerEnum.AMD.value or gpu_type == "rocm":
        return "rocm"
    if vendor == ManufacturerEnum.MTHREADS.value or gpu_type == "musa":
        return "musa"
    if vendor == ManufacturerEnum.INTEL.value or gpu_type == "xpu":
        return "xpu"
    return "cuda"


def resolve_worker_omni_platform(worker: Any, gpu_type: Optional[str] = None) -> str:
    """Resolve the vLLM-Omni platform key for a worker's GPU group."""
    devices = getattr(getattr(worker, "status", None), "gpu_devices", None) or []
    for dev in devices:
        if gpu_type is None or getattr(dev, "type", None) == gpu_type:
            return resolve_omni_platform(dev)
    if gpu_type:
        low = gpu_type.lower()
        if low == "cann":
            return "npu"
        if low in ("rocm", "musa", "xpu"):
            return low
    return "cuda"


def _model_basename(model: Model) -> str:
    source = (
        getattr(model, "huggingface_repo_id", None)
        or getattr(model, "model_scope_model_id", None)
        or getattr(model, "local_path", None)
        or getattr(model, "name", None)
        or ""
    )
    cleaned = str(source).rstrip("/\\")
    if "/" in cleaned:
        return cleaned.rsplit("/", 1)[-1]
    if "\\" in cleaned:
        return cleaned.rsplit("\\", 1)[-1]
    return cleaned


def _norm_alnum(text: str) -> str:
    return text.lower().replace("-", "").replace("_", "").replace(".", "")


def _token_subsequence_match(key: str, basename: str) -> bool:
    key_tokens = [t for t in _TOKEN_SPLIT_RE.split(key.lower()) if t]
    name_tokens = [t for t in _TOKEN_SPLIT_RE.split(basename.lower()) if t]
    if not key_tokens or len(key_tokens) > len(name_tokens):
        return False
    width = len(key_tokens)
    for i in range(len(name_tokens) - width + 1):
        if name_tokens[i : i + width] == key_tokens:
            return True
    return False


def _match_by_basename(
    basename: str,
    candidates: Sequence[OmniProfileEntry],
) -> Optional[OmniProfileEntry]:
    if not basename:
        return None
    norm_name = _norm_alnum(basename)
    best: Optional[OmniProfileEntry] = None
    best_len = 0
    for entry in candidates:
        norm_key = _norm_alnum(entry.model_type)
        if not norm_key:
            continue
        matched = (
            norm_key in norm_name
            if len(norm_key) >= _SHORT_KEY_MIN_LEN
            else _token_subsequence_match(entry.model_type, basename)
        )
        if matched and len(norm_key) > best_len:
            best = entry
            best_len = len(norm_key)
    return best


def _extract_config_metadata(
    pretrained_config: Optional[Any],
    declared_arguments: Sequence[str],
) -> Tuple[List[str], Optional[str]]:
    architectures: List[str] = []
    model_type: Optional[str] = None

    if pretrained_config is not None:
        raw_archs = getattr(pretrained_config, "architectures", None)
        if isinstance(raw_archs, (list, tuple)):
            architectures = [str(a) for a in raw_archs if a]
        mt = getattr(pretrained_config, "model_type", None) or getattr(
            pretrained_config, "architecture", None
        )
        if isinstance(mt, str) and mt:
            model_type = mt

    hf_overrides = find_last_parameter(
        list(declared_arguments), ["hf-overrides", "hf_overrides"], tokenized=True
    )
    if hf_overrides:
        try:
            parsed = json.loads(hf_overrides)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("architectures"), list):
                    architectures = [str(a) for a in parsed["architectures"] if a]
                if isinstance(parsed.get("model_type"), str) and parsed["model_type"]:
                    model_type = parsed["model_type"]
        except (TypeError, ValueError):
            pass

    return architectures, model_type


def _model_arch_matches_entry(entry: OmniProfileEntry, basename: str) -> bool:
    """Require an entry's primary token in its model_arch or repo basename.

    Prevents generic base architectures (e.g. Qwen3VLForConditionalGeneration
    reused as stage 0 of joyai_vl_interaction) from matching standard HF models.
    """
    primary_token = entry.model_type.split("_")[0].lower()
    if not primary_token:
        return True
    arch_lower = (entry.model_arch or "").lower()
    return primary_token in arch_lower or primary_token in basename.lower()


def _match_by_architecture(
    arch_set: set,
    basename: str,
    catalog: Dict[str, OmniProfileEntry],
    *,
    use_model_arch: bool = False,
) -> Optional[OmniProfileEntry]:
    if not arch_set:
        return None
    matches: List[OmniProfileEntry] = []
    for entry in catalog.values():
        if use_model_arch:
            if (
                entry.model_arch
                and entry.model_arch in arch_set
                and _model_arch_matches_entry(entry, basename)
            ):
                matches.append(entry)
        elif entry.hf_architectures and any(
            a in arch_set for a in entry.hf_architectures
        ):
            matches.append(entry)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    return _match_by_basename(basename, matches) or matches[0]


def _match_by_model_type(
    model_type: Optional[str], catalog: Dict[str, OmniProfileEntry]
) -> Optional[OmniProfileEntry]:
    if not model_type:
        return None
    if model_type in catalog:
        return catalog[model_type]
    low_mt = model_type.lower()
    for key, entry in catalog.items():
        if key.lower() == low_mt:
            return entry
    return None


def _match_by_diffusers_class(
    model_index: Optional[Dict[str, Any]],
    basename: str,
    catalog: Dict[str, OmniProfileEntry],
) -> Optional[OmniProfileEntry]:
    if not isinstance(model_index, dict):
        return None
    class_name = model_index.get("_class_name")
    if not isinstance(class_name, str) or not class_name:
        return None
    matches = [
        entry for entry in catalog.values() if class_name in entry.diffusers_classes
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return _match_by_basename(basename, matches) or matches[0]
    return None


def match_omni_profile(
    model: Model,
    pretrained_config: Optional[Any] = None,
    model_index: Optional[Dict[str, Any]] = None,
    declared_arguments: Sequence[str] = (),
    profiles: Optional[Dict[str, OmniProfileEntry]] = None,
) -> Optional[OmniProfileEntry]:
    """Match a model against the bundled vLLM-Omni profile catalog.

    Lookup follows vLLM-Omni's StageConfigFactory precedence:
    1. Exact ``config.json`` ``model_type`` (or ``architecture``) key in catalog
    2. Explicit ``hf_architectures`` (resolves generic ``model_type`` like ``qwen2``)
    3. Pipeline ``model_arch`` match against ``architectures``
    4. ``model_index.json`` ``_class_name`` match against ``diffusers_classes``
    5. Basename longest-key fallback (for repos without root ``config.json``)
    """
    catalog = profiles if profiles is not None else load_omni_profiles()
    if not catalog:
        return None

    architectures, model_type = _extract_config_metadata(
        pretrained_config, declared_arguments
    )
    arch_set = set(architectures)
    basename = _model_basename(model)

    return (
        _match_by_model_type(model_type, catalog)
        or _match_by_architecture(arch_set, basename, catalog, use_model_arch=False)
        or _match_by_architecture(arch_set, basename, catalog, use_model_arch=True)
        or _match_by_diffusers_class(model_index, basename, catalog)
        or _match_by_basename(basename, list(catalog.values()))
    )


def _parse_valid_fraction(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if 0 < val <= 1 else None


def _parse_deploy_config_arg(declared_arguments: Sequence[str]) -> Optional[str]:
    args = list(declared_arguments)
    stage_path = find_last_parameter(
        args, ["stage-configs-path", "stage_configs_path"], tokenized=True
    )
    deploy_cfg = find_last_parameter(
        args, ["deploy-config", "deploy_config"], tokenized=True
    )
    # Respect last-wins when both flags appear; explicit file paths (containing
    # path separators or passed via --stage-configs-path) must not collide with
    # same-named bundled deploy configs.
    raw = find_last_parameter(
        args,
        ["deploy-config", "deploy_config", "stage-configs-path", "stage_configs_path"],
        tokenized=True,
    )
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    is_stage_path = stage_path is not None and raw == stage_path and deploy_cfg != raw
    if is_stage_path or "/" in text or "\\" in text:
        return f"path:{text}"
    return Path(text).stem or None


def _parse_stage_overrides(
    declared_arguments: Sequence[str],
) -> Optional[Dict[int, Dict[str, Any]]]:
    raw = find_last_parameter(
        list(declared_arguments), ["stage-overrides", "stage_overrides"], tokenized=True
    )
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    result: Dict[int, Dict[str, Any]] = {}
    for k, v in parsed.items():
        if not isinstance(v, dict):
            continue
        try:
            sid = int(k)
        except (TypeError, ValueError):
            continue
        result[sid] = v
    return result if result else None


def _parse_stage_id_filter(declared_arguments: Sequence[str]) -> Optional[int]:
    raw = find_last_parameter(
        list(declared_arguments), ["stage-id", "stage_id"], tokenized=True
    )
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _parse_flat_gmu(declared_arguments: Sequence[str]) -> Optional[float]:
    raw = find_last_parameter(
        list(declared_arguments),
        ["gpu-memory-utilization", "gpu_memory_utilization"],
        tokenized=True,
    )
    return _parse_valid_fraction(raw)


def _canonicalize_device_token(token: str) -> str:
    stripped = token.strip()
    if not stripped:
        return ""
    try:
        idx = int(stripped)
        if idx >= 0:
            return str(idx)
    except ValueError:
        pass
    return stripped


def _normalize_devices_list(devices: Any) -> List[str]:
    if devices is None:
        return ["0"]
    if isinstance(devices, int):
        return [str(devices)]
    raw_tokens = (
        [str(x) for x in devices]
        if isinstance(devices, list)
        else str(devices).split(",")
    )
    tokens = [tok for raw in raw_tokens if (tok := _canonicalize_device_token(raw))]
    return tokens or ["0"]


def _device_slot_sort_key(dev: str) -> Tuple[int, int, str]:
    try:
        return (0, int(dev), dev)
    except ValueError:
        return (1, 0, dev)


def _select_profile_stages_and_platforms(
    profile: OmniProfileEntry,
    pretrained_config: Optional[Any],
) -> Tuple[Tuple[OmniStageSpec, ...], Dict[str, Tuple[Dict[str, Any], ...]]]:
    if pretrained_config is not None and profile.config_variants:
        for variant in profile.config_variants:
            matched = True
            for attr, expected in variant.when.items():
                actual = getattr(pretrained_config, attr, None)
                if actual is None or bool(actual) is not bool(expected):
                    matched = False
                    break
            if matched:
                return variant.stages, variant.platforms
    return profile.stages, profile.platforms


def _apply_platform_overrides_to_specs(
    stage_specs: Tuple[OmniStageSpec, ...],
    platforms: Dict[str, Tuple[Dict[str, Any], ...]],
    platform: str,
    fallback_types: Optional[Dict[int, str]] = None,
) -> List[Dict[str, Any]]:
    stages: Dict[int, Dict[str, Any]] = {}
    for s in stage_specs:
        stype = s.stage_type
        if not stype and fallback_types and s.stage_id in fallback_types:
            stype = fallback_types[s.stage_id]
        if not stype:
            stype = "llm" if s.gpu_memory_utilization is not None else "diffusion"
        stages[s.stage_id] = {
            "stage_id": s.stage_id,
            "type": stype,
            "devices": s.devices,
            "gpu_memory_utilization": s.gpu_memory_utilization,
        }

    for ov in platforms.get(platform.lower(), ()):
        sid = ov.get("stage_id")
        if sid is None or int(sid) not in stages:
            continue
        target = stages[int(sid)]
        if "devices" in ov and ov["devices"] is not None:
            target["devices"] = str(ov["devices"])
        if "gpu_memory_utilization" in ov:
            frac = _parse_valid_fraction(ov["gpu_memory_utilization"])
            if frac is not None:
                target["gpu_memory_utilization"] = frac
    return [stages[sid] for sid in sorted(stages.keys())]


def _modality_default_plan(model: Model) -> ResolvedOmniMemoryPlan:
    categories = set(model.categories or [])
    if CategoryEnum.TEXT_TO_SPEECH in categories:
        return ResolvedOmniMemoryPlan(
            slot_fractions=(DEFAULT_OMNI_TTS_GPU_MEMORY_UTILIZATION,),
            has_diffusion_stage=False,
            source="modality-default:tts",
            stage_count=1,
            has_explicit_topology=False,
        )
    if (
        CategoryEnum.IMAGE in categories or CategoryEnum.VIDEO in categories
    ) and CategoryEnum.LLM not in categories:
        return ResolvedOmniMemoryPlan(
            slot_fractions=(0.0,),
            has_diffusion_stage=True,
            source="modality-default:diffusion",
            stage_count=1,
            has_explicit_topology=False,
            has_unbounded_stage=True,
        )
    return ResolvedOmniMemoryPlan(
        slot_fractions=(DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION,),
        has_diffusion_stage=False,
        source="modality-default:omni-llm",
        stage_count=1,
        has_explicit_topology=False,
    )


def _build_logical_slots(
    slot_totals: Dict[str, float],
) -> Tuple[Tuple[float, ...], Tuple[bool, ...]]:
    int_slots: Dict[int, float] = {}
    all_non_negative_ints = True
    for dev, total in slot_totals.items():
        try:
            idx = int(dev)
            if idx < 0:
                all_non_negative_ints = False
                break
            int_slots[idx] = round(int_slots.get(idx, 0.0) + total, 6)
        except ValueError:
            all_non_negative_ints = False
            break

    if all_non_negative_ints and int_slots:
        max_idx = max(int_slots.keys())
        fractions = tuple(int_slots.get(i, 0.0) for i in range(max_idx + 1))
        active = tuple(i in int_slots for i in range(max_idx + 1))
        return fractions, active

    ordered_keys = sorted(slot_totals.keys(), key=_device_slot_sort_key)
    fractions = tuple(round(slot_totals[dev], 6) for dev in ordered_keys)
    active = (True,) * len(fractions)
    return fractions, active


def _aggregate_stage_slots(
    stages: List[Dict[str, Any]],
    source: str,
    *,
    has_explicit_topology: bool,
    is_partial_stage: bool = False,
) -> ResolvedOmniMemoryPlan:
    slot_totals: Dict[str, float] = {}
    has_diffusion = False
    has_unbounded = False

    for stage in stages:
        stype = stage.get("type", "llm")
        devices = _normalize_devices_list(stage.get("devices"))
        gmu = stage.get("gpu_memory_utilization")
        if stype == "diffusion":
            has_diffusion = True
            if gmu is None:
                has_unbounded = True
            frac = float(gmu) if gmu is not None else 0.0
        else:
            frac = float(gmu) if gmu is not None else _VLLM_STAGE_DEFAULT_GMU
        for dev in devices:
            slot_totals[dev] = slot_totals.get(dev, 0.0) + frac

    if not slot_totals:
        return ResolvedOmniMemoryPlan(
            slot_fractions=(0.0,),
            has_diffusion_stage=has_diffusion,
            source=source,
            stage_count=len(stages),
            has_explicit_topology=has_explicit_topology,
            active_slots=(True,),
            has_unbounded_stage=has_unbounded,
            is_partial_stage=is_partial_stage,
        )

    fractions, active = _build_logical_slots(slot_totals)
    return ResolvedOmniMemoryPlan(
        slot_fractions=fractions,
        has_diffusion_stage=has_diffusion,
        source=source,
        stage_count=len(stages),
        has_explicit_topology=has_explicit_topology,
        active_slots=active,
        has_unbounded_stage=has_unbounded,
        is_partial_stage=is_partial_stage,
    )


def _default_stage_spec_for_model(model: Model) -> Tuple[str, Optional[float]]:
    """Return ``(stage_type, default_gmu)`` for an unmatched omni model."""
    categories = set(model.categories or [])
    if CategoryEnum.TEXT_TO_SPEECH in categories:
        return "llm", DEFAULT_OMNI_TTS_GPU_MEMORY_UTILIZATION
    if (
        CategoryEnum.IMAGE in categories or CategoryEnum.VIDEO in categories
    ) and CategoryEnum.LLM not in categories:
        return "diffusion", None
    return "llm", DEFAULT_OMNI_LLM_GPU_MEMORY_UTILIZATION


_ADVANCED_OMNI_VALUE_FLAGS: Tuple[Tuple[str, ...], ...] = (
    ("ulysses-degree", "ulysses_degree"),
    ("ring-degree", "ring_degree"),
    ("allgather-degree", "allgather_degree"),
    ("sequence-parallel-size", "sequence_parallel_size"),
    ("cfg-parallel-size", "cfg_parallel_size"),
    ("hsdp-shard-size", "hsdp_shard_size"),
    ("hsdp-replicate-size", "hsdp_replicate_size"),
)
_ADVANCED_OMNI_BOOL_FLAGS = ("use-hsdp", "use_hsdp")
_ADVANCED_OMNI_BOOL_NEG_FLAGS = ("no-use-hsdp", "no_use_hsdp")


def declared_omni_arguments(model: Model) -> List[str]:
    """Return argv with static variables rendered and placement values unresolved.

    As on the Worker, packed backend parameters are split here. Profile readers
    must treat each resulting token as one argument, including quoted values.
    """
    return vllm_placement_arguments(model)


async def omni_placement_model(model: Model) -> Model:
    """Apply launch defaults for planning without writing them to the deployment."""
    name = get_backend(model)
    if getattr(model, "_frozen_pd_mode", None) or (
        is_built_in_backend(name) and (model.run_command or not model.backend_version)
    ):
        return model

    definition = await cached_backend_definition(
        name, getattr(model, "owner_principal_id", None)
    )
    if definition is None:
        return model

    family_backend = bool(definition.backend_family)
    command = model.run_command
    if not command:
        command, _ = versioned_run_command(
            definition, model.backend_version, family_backend=family_backend
        )
    if not command:
        return model

    env = model.env
    if family_backend:
        version = definition.resolve_target_version(model.backend_version)
        env = {**definition.get_backend_env(version), **(env or {})}
    return model.model_copy(update={"run_command": command, "env": env})


def parse_explicit_omni_parallelism(
    declared_arguments: Sequence[str] = (),
) -> Tuple[Optional[int], Optional[int], int]:
    """Parse and validate explicit flat parallelism from combined launch args.

    Returns ``(world_size, model_shards, weight_replicas)`` where ``model_shards``
    is ``TP * PP`` and ``weight_replicas`` is ``DP * PCP`` when any flat parallel
    dimension is explicitly set, or ``(None, None, 1)`` otherwise.
    """
    parallelism = parse_user_parallelism(
        list(declared_arguments or []), last_wins=True, tokenized=True
    )
    for name, value in (
        ("tensor-parallel-size", parallelism.tp),
        ("pipeline-parallel-size", parallelism.pp),
        ("prefill-context-parallel-size", parallelism.pcp),
        ("data-parallel-size", parallelism.dp),
        ("data-parallel-size-local", parallelism.dpl),
    ):
        if value is not None and value <= 0:
            raise ValueError(f"vLLM: --{name} {value} must be positive.")

    has_explicit = any(
        v is not None
        for v in (parallelism.tp, parallelism.pp, parallelism.dp, parallelism.pcp)
    )
    if not has_explicit:
        return None, None, 1

    model_shards = (parallelism.tp or 1) * (parallelism.pp or 1)
    weight_replicas = (parallelism.dp or 1) * (parallelism.pcp or 1)
    world_size = model_shards * weight_replicas
    return world_size, model_shards, weight_replicas


def has_advanced_omni_parallel_flags(declared_arguments: Sequence[str] = ()) -> bool:
    """Return True when diffusion/omni-specific parallelism flags are present."""
    args = list(declared_arguments or [])
    if find_bool_parameter(
        args,
        _ADVANCED_OMNI_BOOL_FLAGS,
        last_wins=True,
        negative_param_names=_ADVANCED_OMNI_BOOL_NEG_FLAGS,
        tokenized=True,
    ):
        return True
    return any(
        find_last_parameter(args, list(names), tokenized=True) is not None
        for names in _ADVANCED_OMNI_VALUE_FLAGS
    )


def has_unmodeled_omni_config(
    declared_arguments: Sequence[str] = (),
    *,
    deploy_configs: Optional[Dict[str, OmniDeployConfigEntry]] = None,
) -> bool:
    """Return True when CLI flags use custom configs or advanced parallelism not modeled here.

    Used to warn that resource estimation is approximate and to skip automatic
    worker ``--tensor-parallel-size`` injection without blocking deployment.
    """
    if has_advanced_omni_parallel_flags(declared_arguments):
        return True
    deploy_name = _parse_deploy_config_arg(declared_arguments)
    if deploy_name:
        catalog = (
            deploy_configs if deploy_configs is not None else load_omni_deploy_configs()
        )
        if deploy_name not in catalog:
            return True
    stage_overrides = _parse_stage_overrides(declared_arguments)
    if stage_overrides:
        for ov in stage_overrides.values():
            if any(
                k
                in (
                    "parallel_config",
                    "tensor_parallel_size",
                    "pipeline_parallel_size",
                    "data_parallel_size",
                    "prefill_context_parallel_size",
                    "ulysses_degree",
                    "ring_degree",
                    "allgather_degree",
                    "sequence_parallel_size",
                    "cfg_parallel_size",
                    "num_replicas",
                    "step_replicas",
                    "use_hsdp",
                    "hsdp_shard_size",
                    "hsdp_replicate_size",
                )
                for k in ov
            ):
                return True
    return False


def _apply_stage_overrides(
    stages: List[Dict[str, Any]],
    stage_overrides: Dict[int, Dict[str, Any]],
    stage_id_filter: Optional[int],
    *,
    default_stage_type: str = "llm",
    default_stage_gmu: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], set, bool]:
    overridden_sids = set()
    has_device_override = False
    by_id = {s["stage_id"]: s for s in stages}
    for sid, ov in stage_overrides.items():
        if stage_id_filter is not None and sid != stage_id_filter:
            continue
        target = by_id.get(sid)
        if target is None:
            target = {
                "stage_id": sid,
                "type": default_stage_type,
                "devices": "0",
                "gpu_memory_utilization": default_stage_gmu,
            }
            by_id[sid] = target
        if "devices" in ov and ov["devices"] is not None:
            target["devices"] = ov["devices"]
            has_device_override = True
        if "gpu_memory_utilization" in ov:
            frac = _parse_valid_fraction(ov["gpu_memory_utilization"])
            if frac is not None:
                target["gpu_memory_utilization"] = frac
                overridden_sids.add(sid)
    return (
        [by_id[sid] for sid in sorted(by_id.keys())],
        overridden_sids,
        has_device_override,
    )


def _apply_flat_gmu(
    stages: List[Dict[str, Any]],
    flat_gmu: float,
    overridden_sids: set,
) -> List[Dict[str, Any]]:
    if not stages:
        return [
            {
                "stage_id": 0,
                "type": "llm",
                "devices": "0",
                "gpu_memory_utilization": flat_gmu,
            }
        ]
    single_stage = len(stages) == 1
    for stage in stages:
        if stage["stage_id"] in overridden_sids:
            continue
        if (
            stage["type"] == "llm"
            or stage.get("gpu_memory_utilization") is not None
            or single_stage
        ):
            stage["gpu_memory_utilization"] = flat_gmu
    return stages


def _resolve_base_stages(
    profile: Optional[OmniProfileEntry],
    deploy_config_name: Optional[str],
    platform: str,
    pretrained_config: Optional[Any],
    deploy_configs: Optional[Dict[str, OmniDeployConfigEntry]] = None,
) -> Tuple[List[Dict[str, Any]], str, bool]:
    fallback_types = (
        {s.stage_id: s.stage_type for s in profile.stages}
        if profile is not None
        else None
    )
    if deploy_config_name:
        catalog = (
            deploy_configs if deploy_configs is not None else load_omni_deploy_configs()
        )
        matched_deploy = catalog.get(deploy_config_name)
        if matched_deploy is not None:
            stages = _apply_platform_overrides_to_specs(
                matched_deploy.stages,
                matched_deploy.platforms,
                platform,
                fallback_types=fallback_types,
            )
            return stages, f"deploy-config:{matched_deploy.name}", True
        # An explicit deploy config absent from the bundled catalog defines its
        # own custom topology; fall back to open-topology sizing rather than
        # enforcing the default model profile's fixed devices.
        return [], f"custom-deploy-config:{deploy_config_name}", False

    if profile is not None:
        specs, platforms = _select_profile_stages_and_platforms(
            profile, pretrained_config
        )
        stages = _apply_platform_overrides_to_specs(specs, platforms, platform)
        return stages, f"profile:{profile.model_type}", True

    return [], "cli-override", False


def resolve_omni_memory_plan(
    model: Model,
    profile: Optional[OmniProfileEntry],
    platform: str = "cuda",
    declared_arguments: Sequence[str] = (),
    *,
    pretrained_config: Optional[Any] = None,
    deploy_configs: Optional[Dict[str, OmniDeployConfigEntry]] = None,
) -> ResolvedOmniMemoryPlan:
    """Resolve logical per-GPU VRAM fraction slots for a vLLM-Omni deployment.

    Precedence:
    1. Explicit ``--deploy-config`` / ``--stage-configs-path`` (matched against
       bundled deploy configs), then bundled model profile (with config
       variants such as ``enable_audio_output=False`` and platform overrides).
    2. Explicit CLI flags (``--stage-id``, ``--stage-overrides``,
       ``--gpu-memory-utilization``) applied on top of resolved stages.
    3. ``GPUSTACK_MODEL_VRAM_CLAIM`` env var (when no explicit CLI utilization
       flag or stage ``gpu_memory_utilization`` override is set) zeroes default
       card fractions so the operator's explicit byte claim governs memory
       sizing, while still preserving the stage device-slot count required by
       the topology.
    4. Modality default fallback (TTS: 0.6, Omni-LLM/STT: 0.9, Image/Video:
       weight-based diffusion).
    """
    deploy_config_name = _parse_deploy_config_arg(declared_arguments)
    stage_overrides = _parse_stage_overrides(declared_arguments)
    stage_id_filter = _parse_stage_id_filter(declared_arguments)
    flat_gmu = _parse_flat_gmu(declared_arguments)
    has_env_claim = get_vram_claim_from_model_env(model) is not None

    stages, source, has_explicit_topology = _resolve_base_stages(
        profile,
        deploy_config_name,
        platform,
        pretrained_config,
        deploy_configs=deploy_configs,
    )

    if (
        not stages
        and stage_overrides is None
        and flat_gmu is None
        and stage_id_filter is None
    ):
        if has_env_claim:
            return ResolvedOmniMemoryPlan(
                slot_fractions=(0.0,),
                has_diffusion_stage=False,
                source="env-vram-claim",
                stage_count=1,
                has_explicit_topology=False,
            )
        return _modality_default_plan(model)

    default_stage_type, default_stage_gmu = _default_stage_spec_for_model(model)

    is_partial_stage = False
    if stage_id_filter is not None:
        base_stage_count = len(stages)
        filtered = [s for s in stages if s["stage_id"] == stage_id_filter]
        if base_stage_count > 1 and len(filtered) < base_stage_count:
            # --stage-id isolates a subset of stages while model weight sizing
            # still reflects the full repository; skip full-model budget caps
            # unless the caller supplied an explicit VRAM claim override.
            is_partial_stage = not has_env_claim
        stages = filtered or [
            {
                "stage_id": stage_id_filter,
                "type": default_stage_type,
                "devices": "0",
                "gpu_memory_utilization": (
                    flat_gmu if flat_gmu is not None else default_stage_gmu
                ),
            }
        ]
        has_explicit_topology = True

    overridden_sids = set()
    if stage_overrides is not None:
        stages, overridden_sids, has_device_override = _apply_stage_overrides(
            stages,
            stage_overrides,
            stage_id_filter,
            default_stage_type=default_stage_type,
            default_stage_gmu=default_stage_gmu,
        )
        source = "stage-overrides"
        if has_device_override or len(stages) > 1:
            has_explicit_topology = True

    if flat_gmu is not None:
        stages = _apply_flat_gmu(stages, flat_gmu, overridden_sids)
        if source != "stage-overrides":
            source = "cli-flag"

    plan = _aggregate_stage_slots(
        stages,
        source,
        has_explicit_topology=has_explicit_topology,
        is_partial_stage=is_partial_stage,
    )
    if (
        has_advanced_omni_parallel_flags(declared_arguments)
        and plan.has_explicit_topology
        and plan.required_gpus <= 1
    ):
        # Advanced diffusion/omni parallelism flags (e.g. --ulysses-degree,
        # --use-hsdp) expand single-GPU profiles across multiple GPUs; relax to
        # open-topology sizing so multi-GPU fallback and weight sharding work.
        plan = ResolvedOmniMemoryPlan(
            slot_fractions=plan.slot_fractions,
            has_diffusion_stage=plan.has_diffusion_stage,
            source=plan.source,
            stage_count=plan.stage_count,
            has_explicit_topology=False,
            active_slots=plan.active_slot_flags,
            has_unbounded_stage=plan.has_unbounded_stage,
            is_partial_stage=plan.is_partial_stage,
        )
    if has_env_claim and not overridden_sids and flat_gmu is None:
        return ResolvedOmniMemoryPlan(
            slot_fractions=(0.0,) * plan.required_gpus,
            has_diffusion_stage=plan.has_diffusion_stage,
            source="env-vram-claim",
            stage_count=plan.stage_count,
            has_explicit_topology=plan.has_explicit_topology,
            active_slots=plan.active_slot_flags,
        )
    return plan


def has_explicit_omni_stage_topology(
    model: Model,
    declared_arguments: Sequence[str] = (),
    *,
    pretrained_config: Optional[Any] = None,
    model_index: Optional[Dict[str, Any]] = None,
    platform: str = "cuda",
) -> bool:
    """Return True when the model resolves to a multi-stage or fixed stage topology."""
    profile = match_omni_profile(
        model,
        pretrained_config=pretrained_config,
        model_index=model_index,
        declared_arguments=declared_arguments,
    )
    plan = resolve_omni_memory_plan(
        model,
        profile,
        platform=platform,
        declared_arguments=declared_arguments,
        pretrained_config=pretrained_config,
    )
    return plan.stage_count > 1 or plan.has_explicit_topology


def should_skip_auto_omni_tp(
    model: Model,
    declared_arguments: Sequence[str] = (),
    *,
    pretrained_config: Optional[Any] = None,
    model_index: Optional[Dict[str, Any]] = None,
    platform: str = "cuda",
) -> bool:
    """Return True when auto ``--tensor-parallel-size`` injection must be skipped.

    Skips flat auto-TP injection for multi-stage pipelines, single-stage deploy
    configs with fixed devices (such as ``vibevoice``), custom deploy configs,
    and diffusion/omni-specific parallelism flags (such as ``--ulysses-degree``
    or ``--use-hsdp``) so GPUStack never conflicts with user-managed layouts.
    """
    if has_unmodeled_omni_config(declared_arguments):
        return True
    return has_explicit_omni_stage_topology(
        model,
        declared_arguments,
        pretrained_config=pretrained_config,
        model_index=model_index,
        platform=platform,
    )
