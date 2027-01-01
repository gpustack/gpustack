"""Resolve the CUDA Graph settings used by SGLang's static memory estimate."""

import json
from dataclasses import dataclass
from typing import List, Optional

from gpustack.utils.command import (
    find_last_int_parameter,
    find_last_parameter,
    is_parameter_key,
)
from gpustack.utils.version import version_in_range

_PHASE_OPTIONS = {
    f"--cuda-graph-{field}-{phase}"
    for field in ("max-bs", "bs", "backend")
    for phase in ("decode", "prefill")
} | {
    "--cuda-graph-config",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
}

_MEMORY_OPTIONS = _PHASE_OPTIONS | {
    "--cuda-graph-max-bs",
    "--cuda-graph-bs",
    "--disable-cuda-graph",
    "--enable-piecewise-cuda-graph",
    "--piecewise-cuda-graph-max-tokens",
    "--disaggregation-mode",
    "--mem-fraction-static",
    "--mem_fraction_static",
    "--context-length",
    "--context_length",
    "--kv-cache-dtype",
    "--kv_cache_dtype",
    "--config",
    "--chunked-prefill-size",
    "--max-prefill-tokens",
    "--max-running-requests",
    "--max-total-tokens",
    "--speculative-num-draft-tokens",
    "--moe-a2a-backend",
}


def _values(argv: List[str], index: int) -> List[str]:
    key, sep, value = argv[index].partition("=")
    if sep:
        return [value]
    if key.startswith(("--disable-", "--enable-")):
        return []
    # Only the capture lists consume multiple adjacent tokens.
    end = index + 1
    while end < len(argv) and not is_parameter_key(argv[end]):
        end += 1
        if not key.startswith("--cuda-graph-bs"):
            break
    return argv[index + 1 : end]


def sglang_memory_parameters(argv: List[str]) -> List[str]:
    """Project memory options in launch order, keeping JSON values opaque."""
    parameters = []
    for index, token in enumerate(argv):
        key = token.partition("=")[0]
        if key in _MEMORY_OPTIONS:
            parameters.append(key)
            parameters.extend(_values(argv, index))
    return parameters


def _batch_sizes(argv: List[str], names: List[str]) -> Optional[List[int]]:
    # The last occurrence replaces the whole list, including across aliases.
    for index in range(len(argv) - 1, -1, -1):
        if argv[index].partition("=")[0] in names:
            try:
                return [int(v) for v in _values(argv, index)] or None
            except ValueError:
                return None
    return None


def _prefill_bucket_count(limit: int) -> int:
    """Count SGLang capture shapes without allocating a user-sized token list."""
    # SGLang generate_prefill_cuda_graph_batch_sizes uses wider steps at larger sizes.
    intervals = (
        (4, 32, 4),
        (48, 256, 16),
        (288, 512, 32),
        (576, 1024, 64),
        (1280, 4096, 256),
        (4608, limit, 512),
    )
    return sum(
        (min(end, limit) - start) // step + 1
        for start, end, step in intervals
        if start <= limit
    )


@dataclass(frozen=True)
class CudaGraphPhase:
    backend: str
    max_bs: Optional[int] = None
    bs: Optional[List[int]] = None

    @classmethod
    def resolve(
        cls,
        argv: List[str],
        phase: str,
        default: str,
        config: dict,
        *,
        legacy: bool,
        phased: bool,
    ) -> "CudaGraphPhase":
        """Merge by field: JSON overrides phase flags, which override global flags."""
        maximum = ["cuda-graph-max-bs"] if legacy and phase == "decode" else []
        sizes = ["--cuda-graph-bs"] if legacy and phase == "decode" else []
        if phased:
            maximum.append(f"cuda-graph-max-bs-{phase}")
            sizes.append(f"--cuda-graph-bs-{phase}")
            if f"--disable-{phase}-cuda-graph" in argv:
                default = "disabled"
            default = (
                find_last_parameter(
                    argv, [f"cuda-graph-backend-{phase}"], tokenized=True
                )
                or default
            )
        fields = config.get(phase, {})
        if not isinstance(fields, dict):
            fields = {}
        max_bs = fields.get(
            "max_bs", find_last_int_parameter(argv, maximum, tokenized=True)
        )
        bs = fields.get("bs", _batch_sizes(argv, sizes))
        if not isinstance(bs, list) or not all(
            isinstance(n, int) and n > 0 for n in bs
        ):
            bs = None
        return cls(
            fields.get("backend", default),
            max_bs if isinstance(max_bs, int) and max_bs > 0 else None,
            bs,
        )

    def prefill_reserve(self, limit: int, mla: bool) -> int:
        """Prefill sizes count captured token shapes, not concurrent requests."""
        if self.backend == "disabled":
            return 0
        if mla:
            return 1536
        buckets = (
            len(self.bs) if self.bs else _prefill_bucket_count(self.max_bs or limit)
        )
        return buckets * 8


def resolve_cuda_graphs(
    argv: List[str], version: Optional[str], *, prefill_by_default: bool
) -> tuple[CudaGraphPhase, CudaGraphPhase]:
    """Read both generations of options when the image version is unknown."""
    phased = version_in_range(version, ">=0.5.14")
    legacy = version_in_range(version, ">=0.5.20") is not True
    if phased is None:
        # Auto and custom images keep the old defaults until a phase option is present.
        phased = any(arg.partition("=")[0] in _PHASE_OPTIONS for arg in argv)
    raw = find_last_parameter(argv, ["cuda-graph-config"], tokenized=True)
    try:
        config = json.loads(raw) if raw and phased else {}
    except ValueError:
        # Templates can still contain Worker-only variables during placement.
        config = {}
    if not isinstance(config, dict):
        config = {}
    disabled = "--disable-cuda-graph" in argv and not version_in_range(
        version, ">=1.0.0"
    )
    decode = CudaGraphPhase.resolve(
        argv,
        "decode",
        "disabled" if disabled else "full",
        config,
        legacy=legacy,
        phased=phased,
    )
    # The platform sets the default. An explicit phase backend still wins.
    prefill = CudaGraphPhase.resolve(
        argv,
        "prefill",
        "breakable" if phased and not disabled and prefill_by_default else "disabled",
        config,
        legacy=legacy,
        phased=phased,
    )
    return decode, prefill
