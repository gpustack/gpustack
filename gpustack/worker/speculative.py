"""One vLLM ``--speculative-config`` from the deployment's and the user's.

GPUStack writes the speculative config the deployment's ``speculative_config``
sets: its method, draft model and token count. The options it has no field
for are the user's backend parameters, as the whole JSON or as
``--speculative-config.<key>=<value>``. vLLM keeps the last of several
``--speculative-config`` values rather than merging them, and folds the dotted
form into one value it appends after the rest, so passed as they are, the
the deployment's would be lost to the user's. ``compose_speculative_config``
folds them into one, on every vLLM version, only then: the user's own flags
alone reach vLLM as written. Where both set a key, the user's applies, as the
backend parameters do over what GPUStack would set itself elsewhere.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SPECULATIVE_CONFIG_FLAG = "--speculative-config"


@dataclass
class _Occurrence:
    index: int
    # Tokens it takes: 1 written with "=", 2 with its value apart.
    width: int
    # The dotted key it sets, "" for the whole config.
    keys: str
    value: str


def _occurrences(arguments: List[str]) -> List[_Occurrence]:
    found: List[_Occurrence] = []
    index = 0
    while index < len(arguments):
        name, sep, value = arguments[index].partition("=")
        head, dot, keys = name.partition(".")
        if head.replace("_", "-") != SPECULATIVE_CONFIG_FLAG:
            index += 1
            continue
        width = 1
        if not sep:
            # A flag with no value is the engine's to report.
            if index + 1 >= len(arguments):
                break
            value = arguments[index + 1]
            width = 2
        found.append(_Occurrence(index, width, keys if dot else "", value))
        index += width
    return found


# A size vLLM reads with a unit, e.g. 64k (decimal) or 64K (binary).
_SIZE = re.compile(r"(\d+(?:\.\d+)?)([kmgtKMGT])")
_DECIMAL = {"k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12}
_BINARY = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


def _value(raw: str) -> Any:
    """A ``.<key>=`` value as vLLM reads it: JSON, else a size with a unit,
    else the text itself."""
    try:
        return json.loads(raw)
    except ValueError:
        pass
    match = _SIZE.fullmatch(raw.strip())
    if match:
        number, unit = match.groups()
        if unit in _DECIMAL:
            return int(float(number) * _DECIMAL[unit])
        if "." not in number:
            return int(number) * _BINARY[unit]
    return raw


def _set(config: Dict[str, Any], keys: str, raw: str):
    """Set ``keys`` from ``raw`` as vLLM does: a key ending in + takes a
    comma-separated list, added to one already there."""
    append = keys.endswith("+")
    keys = keys.rstrip("+")
    value: Any = raw.split(",") if append else _value(raw)
    *parents, last = keys.split(".")
    for key in parents:
        child = config.get(key)
        if not isinstance(child, dict):
            child = config[key] = {}
        config = child
    if append and isinstance(config.get(last), list):
        config[last] = config[last] + value
    else:
        config[last] = value


def _without(arguments: List[str], found: List[_Occurrence]) -> List[str]:
    dropped = {o.index + i for o in found for i in range(o.width)}
    return [a for i, a in enumerate(arguments) if i not in dropped]


def without_speculative_config(arguments: List[str]) -> List[str]:
    """``arguments`` without their ``--speculative-config`` flags."""
    return _without(arguments, _occurrences(arguments))


def compose_speculative_config(
    arguments: List[str], preferred: Optional[Dict[str, Any]] = None
) -> List[str]:
    """Collapse the deployment's ``--speculative-config`` and the user's into
    one.

    Args:
        arguments: The assembled argv: the one the deployment's
            ``speculative_config`` writes, if any, and the user's parameters.
        preferred: What the deployment's ``speculative_config`` writes; the
            user's keys win over it.

    Returns:
        A new argv with one flag where the first was: the values in the order
        written, a later one over an earlier as vLLM takes them, so the
        user's over the deployment's. ``arguments`` itself unless both the
        deployment and the user set one, or when a value is not a JSON
        object, which is left to vLLM to report.
    """
    found = _occurrences(arguments)
    # The deployment's own is one of them; without it, or without one of the
    # user's beside it, there is nothing of two sources to fold.
    if not preferred or len(found) < 2:
        return arguments

    merged: Dict[str, Any] = {}
    for occurrence in found:
        if occurrence.keys:
            _set(merged, occurrence.keys, occurrence.value)
            continue
        parsed = _value(occurrence.value)
        if not isinstance(parsed, dict):
            logger.warning(
                "Leaving %s unmerged: %r is not a JSON object.",
                SPECULATIVE_CONFIG_FLAG,
                occurrence.value,
            )
            return arguments
        merged.update(parsed)

    overridden = sorted(
        k for k in preferred if k in merged and merged[k] != preferred[k]
    )
    if overridden:
        logger.warning(
            "The backend parameters' %s set %s otherwise than the deployment's "
            "speculative decoding; the backend parameters' apply.",
            SPECULATIVE_CONFIG_FLAG,
            ", ".join(overridden),
        )
    composed = json.dumps(merged)
    result = _without(arguments, found)
    position = found[0].index
    result[position:position] = [SPECULATIVE_CONFIG_FLAG, composed]
    return result
