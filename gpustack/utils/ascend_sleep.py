"""What a vLLM engine needs on Ascend so that it can sleep and wake.

vllm-ascend manages the memory of an engine that sleeps by itself. It does not
start with expandable segments then, and it refuses to wake with weights in the
FRACTAL_NZ format, which is its default. How that format is turned off depends on
its version:

- before 0.11.0 there is no switch, and it wakes with any format
- from 0.11.0 on by the environment variable ``VLLM_ASCEND_ENABLE_NZ``
- from 0.20.0 on by ``weight_nz_mode`` in ``--additional-config`` as well, which
  comes first
- from 0.27.0 on by that only

Versions before 0.27.0 ignore a field of ``--additional-config`` they do not know,
and all ignore the variable where they do not read it. So a version that is not
known gets both.
"""

import json
from typing import Any, Dict, List, Optional

from gpustack.utils.command import find_parameter, flatten_to_argv
from gpustack.utils.version import version_in_range
from gpustack.utils.vllm_json_option import (
    OptionOccurrence,
    option_occurrences,
    without_occurrences,
)

ALLOCATOR_ENV = "PYTORCH_NPU_ALLOC_CONF"
_EXPANDABLE_SEGMENTS = "expandable_segments"

ADDITIONAL_CONFIG = "--additional-config"
_WEIGHT_FORMAT = "weight_nz_mode"
_WEIGHT_FORMAT_ENV = "VLLM_ASCEND_ENABLE_NZ"
_READS_ENV = ">=0.11.0rc1,<0.27.0"
_READS_CONFIG = ">=0.20.0rc1"


def _reads(version: Optional[str], versions: str) -> bool:
    """Whether a version is in a range, or not known."""
    return not version or version_in_range(version, versions) is not False


def cannot_wake(
    parameters: List[str], env: Optional[Dict[str, str]], version: Optional[str]
) -> bool:
    """Whether what a user set keeps an engine from waking.

    That is so if it asks for the FRACTAL_NZ format, or if the plain one cannot be
    set without losing other settings.

    Args:
        parameters: The backend parameters of the deployment.
        env: Its environment variables.
        version: Of the engine, None if it is not known.
    """
    format_env = (env or {}).get(_WEIGHT_FORMAT_ENV)
    if (
        format_env is not None
        and str(format_env).strip() != "0"
        and _reads(version, _READS_ENV)
    ):
        return True
    if not _reads(version, _READS_CONFIG):
        return False
    found = option_occurrences(flatten_to_argv(parameters), ADDITIONAL_CONFIG)
    fields = [o for o in found if o.keys]
    if fields:
        formats = [o for o in fields if _sets_weight_format(o)]
        # With a "+" it is a list, which is no format.
        return bool(formats) and (
            formats[-1].keys != _WEIGHT_FORMAT or formats[-1].value.strip() != "0"
        )
    if found:
        config = _object(found[-1].value)
        # As a string it is wrong for some versions, so it is left to the user.
        return config is None or config.get(_WEIGHT_FORMAT, 0) != 0
    # The option would replace the one in that file, which cannot be read here.
    return find_parameter(parameters, ["config"]) is not None


def _sets_weight_format(field: OptionOccurrence) -> bool:
    return field.keys.rstrip("+") == _WEIGHT_FORMAT


def _object(value: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _switches_segments(setting: str) -> bool:
    return setting.partition(":")[0].strip().lower() == _EXPANDABLE_SEGMENTS


def without_expandable_segments(allocator: Optional[str]) -> str:
    """The settings of the allocator with expandable segments off.

    They are turned off instead of left out, because the engine image turns them on
    where the variable is not set.
    """
    others = [
        setting.strip()
        for setting in (allocator or "").split(",")
        if setting.strip() and not _switches_segments(setting)
    ]
    return ",".join([*others, f"{_EXPANDABLE_SEGMENTS}:False"])


def wants_expandable_segments(env: Optional[Dict[str, str]]) -> bool:
    """Whether a user turned them on in the environment variables of a deployment."""
    settings = str((env or {}).get(ALLOCATOR_ENV) or "").split(",")
    return any(
        _switches_segments(setting)
        and setting.partition(":")[2].strip().lower() == "true"
        for setting in settings
    )


def ascend_sleep_environment(
    env: Dict[str, str], version: Optional[str]
) -> Dict[str, str]:
    """The variables to set for an engine that may sleep.

    Args:
        env: What it is started with otherwise.
        version: Of the engine, None if it is not known.
    """
    changed = {ALLOCATOR_ENV: without_expandable_segments(env.get(ALLOCATOR_ENV))}
    if _reads(version, _READS_ENV):
        changed[_WEIGHT_FORMAT_ENV] = "0"
    return changed


def with_plain_weights(arguments: List[str], version: Optional[str]) -> List[str]:
    """An argv that has the engine keep its weights in the plain format.

    vLLM takes the last whole object only, and none if single fields are given: it
    makes one object of those. So the format goes where the engine looks.

    Args:
        arguments: Of an engine for which ``cannot_wake`` is not true.
        version: Of the engine, None if it is not known.

    Returns:
        A new argv without the objects vLLM would not take. ``arguments`` itself
        for a version without that option, or if its value is no JSON object.
    """
    if not _reads(version, _READS_CONFIG):
        return arguments
    found = option_occurrences(arguments, ADDITIONAL_CONFIG)
    fields = [o for o in found if o.keys]
    if fields:
        result = without_additional_config(arguments)
        if not any(map(_sets_weight_format, fields)):
            result.append(f"{ADDITIONAL_CONFIG}.{_WEIGHT_FORMAT}=0")
        return result
    if not found:
        return [*arguments, ADDITIONAL_CONFIG, json.dumps({_WEIGHT_FORMAT: 0})]
    config = _object(found[-1].value)
    if config is None:
        # The engine says what is wrong with it.
        return arguments
    merged = json.dumps({**config, _WEIGHT_FORMAT: 0}, ensure_ascii=False)
    # At the end, so that the user's other parameters stay next to each other. That
    # is how they are told from what GPUStack adds.
    return [*without_occurrences(arguments, found), ADDITIONAL_CONFIG, merged]


def without_additional_config(arguments: List[str]) -> List[str]:
    """``arguments`` without the whole objects given for ``--additional-config``."""
    found = option_occurrences(arguments, ADDITIONAL_CONFIG)
    return without_occurrences(arguments, [o for o in found if not o.keys])
