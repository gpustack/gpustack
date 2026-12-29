import re

import yaml

# PyYAML quotes the submitted name after these words in its messages.
_QUOTED_NAME = re.compile(r"\b(alias|anchor|tag handle|tag) ['\"].*", re.DOTALL)


def describe_yaml_error(exc: Exception) -> str:
    """Describe why PyYAML could not load a document, without its content.

    ``str(exc)`` prints the offending source lines, which can hold environment
    values, so only the parser's own wording and the marks are used.

    Args:
        exc: Any exception raised by a PyYAML load call.

    Returns:
        The reason, and the position when the parser reports one.
    """
    if isinstance(exc, RecursionError):
        return "the content is nested too deeply"
    if not isinstance(exc, yaml.YAMLError):
        # PyYAML lets the errors of the conversions it runs (int(), datetime(),
        # chr(), ...) through as they are. Their text can hold the value.
        return (
            "a date, number or explicitly tagged value is not valid. "
            "Put it in quotes if it is meant to be text."
        )
    if not isinstance(exc, yaml.MarkedYAMLError):
        # A ReaderError names a character code and its position, not the text.
        return str(exc)
    parts = []
    for text, mark in (
        (exc.context, exc.context_mark),
        (exc.problem, exc.problem_mark),
    ):
        if not text:
            continue
        text = _QUOTED_NAME.sub(r"\1", text)
        if mark is not None:
            text += f" at line {mark.line + 1}, column {mark.column + 1}"
        parts.append(text)
    return ": ".join(parts)
