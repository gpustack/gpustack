"""Finds a vLLM option that holds an object, in every form vLLM takes it.

The whole object is one JSON value, after the option or behind a "=". A single
field is ``--option.key value`` or ``--option.key=value``. The name of the option
may have underscores.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class OptionOccurrence:
    index: int
    # Tokens it takes: 1 written with "=", 2 with its value apart.
    width: int
    # The dotted key it sets, "" for the whole object.
    keys: str
    value: str


def option_occurrences(arguments: List[str], option: str) -> List[OptionOccurrence]:
    """Where ``option`` is given in an argv.

    Args:
        option: With its dashes, like ``--speculative-config``.
    """
    found: List[OptionOccurrence] = []
    index = 0
    while index < len(arguments):
        name, sep, value = arguments[index].partition("=")
        head, dot, keys = name.partition(".")
        if head.replace("_", "-") != option:
            index += 1
            continue
        width = 1
        if not sep:
            # A flag with no value is the engine's to report.
            if index + 1 >= len(arguments):
                break
            value = arguments[index + 1]
            width = 2
        found.append(OptionOccurrence(index, width, keys if dot else "", value))
        index += width
    return found


def without_occurrences(
    arguments: List[str], found: List[OptionOccurrence]
) -> List[str]:
    dropped = {o.index + i for o in found for i in range(o.width)}
    return [a for i, a in enumerate(arguments) if i not in dropped]
