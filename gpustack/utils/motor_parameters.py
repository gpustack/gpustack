"""Validate Motor v1 flags and resolve the settings for one Router launch."""

import re
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, TypedDict

from gpustack.utils.command import flatten_to_argv

_LOG_LEVEL = '--log-level'
_HIT_RATE_THRESHOLD = '--kv-affinity-hit-rate-threshold'
MOTOR_TUNING_FLAGS = (_LOG_LEVEL, _HIT_RATE_THRESHOLD)
_LOG_LEVELS = {'DEBUG', 'INFO', 'WARNING', 'ERROR'}
_DECIMAL = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')


class MotorTuningArgs(TypedDict, total=False):
    log_level: str
    kv_affinity_hit_rate_threshold: float


def _parse_hit_rate_threshold(value: str) -> float:
    error = f'Motor {_HIT_RATE_THRESHOLD} requires a number between 0 and 1.'
    if not _DECIMAL.fullmatch(value):
        raise ValueError(error)
    try:
        threshold = Decimal(value)
    except InvalidOperation:
        raise ValueError(error) from None
    if not 0 <= threshold <= 1:
        raise ValueError(error)
    return float(threshold) or 0.0


def parse_motor_parameters(
    parameters: Optional[List[str]], *, tokenized: bool = False
) -> MotorTuningArgs:
    """Validate Motor flags from editable rows or an already resolved argv."""
    try:
        # Saved plans may contain padding around a value. Keep token boundaries.
        argv = (
            map(str.strip, parameters or [])
            if tokenized
            else iter(flatten_to_argv(parameters))
        )
    except ValueError:
        raise ValueError('Invalid Motor backend parameter syntax.') from None
    tuning: MotorTuningArgs = {}
    seen = set()
    for token in argv:
        flag, eq, inline = token.partition('=')
        if flag not in MOTOR_TUNING_FLAGS:
            raise ValueError(
                'Unsupported Motor argument. Supported arguments are '
                f'{_LOG_LEVEL} and {_HIT_RATE_THRESHOLD}.'
            )
        if flag in seen:
            raise ValueError(f'Duplicate Motor argument {flag}.')
        seen.add(flag)
        value = inline if eq else next(argv, '')
        if flag == _LOG_LEVEL:
            level = value.upper()
            if level not in _LOG_LEVELS:
                raise ValueError(
                    f'Motor {_LOG_LEVEL} requires DEBUG, INFO, WARNING, or ERROR.'
                )
            tuning['log_level'] = level
        else:
            tuning['kv_affinity_hit_rate_threshold'] = _parse_hit_rate_threshold(value)
    return tuning


def validate_motor_environment(env: Dict[str, str]) -> None:
    reserved = {
        "USER_CONFIG_PATH",
        "PYTHONUNBUFFERED",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PATH",
        "TORCH_DEVICE_BACKEND_AUTOLOAD",
        "TORCHINDUCTOR_CACHE_DIR",
    }
    prefixes = (
        "MOTOR_",
        "GPUSTACK_",
        "CUDA_",
        "NVIDIA_",
        "ASCEND_",
        "HIP_",
        "ROCR_",
        "HABANA_",
        "HCCL_",
        "NCCL_",
    )
    invalid = sorted(
        name for name in env if name in reserved or name.startswith(prefixes)
    )
    if invalid:
        raise ValueError(
            "Motor environment variables are platform managed: " + ", ".join(invalid)
        )


def validate_motor_engine_parameters(
    parameters: Optional[List[str]], *, tokenized: bool = False
) -> None:
    """Accept one engine endpoint on one Worker for each Motor member."""
    from gpustack.utils.command import find_last_parameter

    for names in (
        ["data-parallel-size", "data_parallel_size", "dp", "dp-size"],
        ["pipeline-parallel-size", "pipeline_parallel_size", "pp", "pp-size"],
    ):
        value = find_last_parameter(parameters or [], names, tokenized=tokenized)
        if value is not None and value != "1":
            raise ValueError("Motor requires DP1 and PP1 per engine.")
