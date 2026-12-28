"""The names deployment recipe configurations are shown by.

A configuration is named by what a user chooses between: the checkpoint, the
hardware it was written for, the backend, what it is tuned for and how it lays
the model out, e.g. "DeepSeek-R1 · H200×8×2 nodes · vLLM · Throughput-oriented
· TP+PP". One an admin makes ends in the name it was given instead, e.g. "Any
model · Any hardware · vLLM · qwen-tuned". A variant's ``name`` stays the key
custom recipes and the API refer to it by.
"""

from typing import Callable, Dict, List, Optional, Tuple

from gpustack.schemas.custom_recipes import CUSTOM_RECIPE_SOURCE
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.recipes import RecipeVariant

# vLLM recipe strategies by their short names. Single- and multi-node
# strategies share one: the hardware part of a name tells them apart.
STRATEGY_SHORT = {
    "single_node_tp": "TP",
    "single_node_tep": "TEP",
    "single_node_dep": "DEP",
    "single_node_dpa_tp": "DPA+TP",
    "multi_node_tp": "TP",
    "multi_node_tep": "TEP",
    "multi_node_dep": "DEP",
    "multi_node_tp_pp": "TP+PP",
    "multi_node_tp_dp": "TP+DP",
    "pd_cluster": "PD",
}

MODE_TITLES = {
    "latency": "Latency-oriented",
    "balanced": "Balanced",
    "throughput": "Throughput-oriented",
    "production": "Production-oriented",
    "standard": "Standard",
}

# Every vendor the runtime reports a device of, by the value it reports.
VENDOR_TITLES = {
    "nvidia": "NVIDIA",
    "amd": "AMD",
    "ascend": "Ascend",
    "hygon": "Hygon",
    "mthreads": "Moore Threads",
    "iluvatar": "Iluvatar",
    "cambricon": "Cambricon",
    "metax": "MetaX",
    "thead": "PPU",
}

# NVIDIA compute capabilities by the architecture that introduced them.
_ARCHITECTURES = [
    (7.0, "Volta"),
    (7.5, "Turing"),
    (8.0, "Ampere"),
    (8.9, "Ada"),
    (9.0, "Hopper"),
    (10.0, "Blackwell"),
]

SEPARATOR = " · "

# What a configuration that names no checkpoint, or no hardware, is for.
ANY_MODEL = "Any model"
ANY_HARDWARE = "Any hardware"


def _architecture(capability: float) -> Optional[str]:
    found = [name for cc, name in _ARCHITECTURES if capability >= cc]
    return found[-1] if found else None


def capability_title(specifier: Optional[str]) -> Optional[str]:
    """A compute capability specifier as the architectures it admits:
    ">=9.0,<11.0" is "Hopper ~ Blackwell", ">=8.9" is "Ada+"."""
    if not specifier:
        return None
    low: Optional[float] = None
    high: Optional[float] = None
    for part in specifier.split(","):
        part = part.strip()
        op = next((o for o in (">=", "<=", "==", ">", "<") if part.startswith(o)), "")
        try:
            value = float(part[len(op) :].strip())
        except ValueError:
            continue
        if op.startswith(">"):
            low = value
        elif op == "<":
            high = value - 0.01
        elif op == "<=":
            high = value
        elif op == "==":
            low = high = value
    first = _architecture(low) if low is not None else None
    last = _architecture(high) if high is not None else None
    if first and last:
        return first if first == last else f"{first} ~ {last}"
    if first:
        return f"{first}+"
    return f"≤ {last}" if last else f"CC {specifier}"


def hardware_title(variant: RecipeVariant) -> Optional[str]:
    """The card and count it was written for, e.g. "H200×8" or
    "GB200×4×2 nodes"; a catalog spec's GPU filters; None for any hardware."""
    hardware = variant.hardware
    if hardware:
        title = f"{hardware.label}×{hardware.gpu_count}"
        if hardware.worker_count > 1:
            title += f"×{hardware.worker_count} nodes"
        return title
    filters = variant.gpu_filters
    if not filters:
        return None
    parts = [VENDOR_TITLES.get(v, v) for v in filters.vendor or []]
    parts += [v.upper() for v in filters.vendor_variant or []]
    parts.append(capability_title(filters.compute_capability))
    return " ".join(p for p in parts if p) or None


def _checkpoint(variant: RecipeVariant) -> str:
    name = variant.repo_id.rstrip("/").split("/")[-1]
    if name and variant.title_publisher:
        return f"{name} ({variant.title_publisher})"
    return name


def _own(variant: RecipeVariant) -> bool:
    return variant.origin.source == CUSTOM_RECIPE_SOURCE


def _parts(variant: RecipeVariant) -> List[str]:
    """The parts a variant is named by: its checkpoint, hardware and backend,
    then what it is tuned for and its strategy; or, for one of an admin's
    own, the name it was given."""
    head = [
        _checkpoint(variant) or ANY_MODEL,
        hardware_title(variant) or ANY_HARDWARE,
        variant.backend,
    ]
    if _own(variant):
        return head + [variant.name]
    mode = MODE_TITLES.get(variant.mode or "", variant.mode or "")
    return head + [p for p in (mode, variant.strategy_short) if p]


def _owner(variant: RecipeVariant) -> str:
    # A local copy's directory has no publisher.
    if variant.source == SourceEnum.LOCAL_PATH:
        return ""
    repo = variant.repo_id.strip("/")
    return repo.split("/")[0] if "/" in repo else ""


# What else may tell configurations named alike apart, in the order tried
# after the checkpoint's publisher: the upstream's name for the configuration
# (e.g. "W8A8 1M (Ascend A3)"), its precision, the upstream key, the
# variant's own.
_QUALIFIERS: Tuple[Callable[[RecipeVariant], str], ...] = (
    lambda v: v.label,
    lambda v: (v.quantization or "").upper(),
    lambda v: v.origin.variant or "",
    lambda v: v.name,
)


def title_variants(variants: List[RecipeVariant]) -> None:
    """Name each of a recipe's configurations, telling apart those the same
    parts would name alike. An admin's own, unique in the recipe by name, are
    apart already."""
    alike: Dict[str, List[RecipeVariant]] = {}
    for variant in variants:
        variant.strategy_short = variant.strategy_short or STRATEGY_SHORT.get(
            variant.strategy or ""
        )
        variant.title_publisher = None
        variant.title_qualifier = None
        base = SEPARATOR.join(_parts(variant))
        variant.title = base
        if not _own(variant):
            alike.setdefault(base, []).append(variant)
    for group in alike.values():
        if len(group) > 1:
            _tell_apart(group)


def _distinct(values: List[str]) -> bool:
    return all(values) and len(set(values)) == len(values)


def _tell_apart(group: List[RecipeVariant]) -> None:
    """Name configurations the parts would name alike apart: by publisher,
    after the checkpoint's name, where checkpoints of one name come from
    different publishers; else by what else differs, as the last part."""
    publishers = [_owner(v) for v in group]
    if _distinct(publishers):
        for variant, publisher in zip(group, publishers):
            variant.title_publisher = publisher
            variant.title = SEPARATOR.join(_parts(variant))
        return
    for qualifier in _QUALIFIERS:
        values = [qualifier(v) for v in group]
        if _distinct(values):
            break
    for variant, value in zip(group, values):
        variant.title_qualifier = value
        variant.title = f"{variant.title}{SEPARATOR}{value}"
