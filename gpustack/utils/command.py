import json
import re
from dataclasses import dataclass, field
import sys
import sysconfig
from os.path import dirname, abspath, join
import shutil
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import shlex

from huggingface_hub.utils import HFValidationError, validate_repo_id

from gpustack_runtime.deployer.__utils__ import compare_versions

from gpustack.utils.template import deployment_variables, placeholders, render
from gpustack.utils.version import version_in_range

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on", "t", "y"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off", "f", "n"})

SGLANG_WEIGHT_OPTIONS = (
    "tensor-parallel-size",
    "tp-size",
    "tp",
    "pipeline-parallel-size",
    "pp-size",
    "data-parallel-size",
    "dp-size",
    "dp",
)

GGUF_GPU_LAYER_ALIASES = (
    "ngl",
    "gpu-layers",
    "gpu_layers",
    "n-gpu-layers",
    "n_gpu_layers",
    "n-gpu_layers",
    "n_gpu-layers",
)

REDACTED = "***"

# Flags whose value is a credential GPUStack injects itself, rather than
# something an operator typed. Only these are redacted: blanket-matching on
# substrings like "token" would also hit knobs whose value is a number an
# operator needs to see in the log (``--token-timeout``, ``--max-tokens``).
_SENSITIVE_PARAMETER_KEYS = frozenset({"--progress-auth"})


def sanitize_args(args: Sequence[Any]) -> List[str]:
    """Redact credential values in an argv list so it can be logged.

    The counterpart of ``sanitize_env``: same reason -- a log line that anyone
    who can read worker logs can read must not carry a secret -- for the other
    carrier. ``--progress-auth`` is the worker token, so the container command
    line printed at workload creation would otherwise hand it out verbatim.

    Handles both ``--flag value`` and ``--flag=value``. Elements are stringified
    on the way out, since ``_build_command_args`` does not stringify every value
    it appends. This only covers the log;
    the container still receives the real value, and it remains visible in the
    workload spec (``docker inspect`` / ``kubectl describe``).
    """
    sanitized: List[str] = []
    redact_next = False
    for arg in args:
        text = str(arg)
        if redact_next:
            sanitized.append(REDACTED)
            redact_next = False
            continue
        key, sep, _ = text.partition("=")
        if key in _SENSITIVE_PARAMETER_KEYS:
            if sep:
                sanitized.append(f"{key}={REDACTED}")
            else:
                # Value is the next element; redact it on the following pass.
                sanitized.append(text)
                redact_next = True
            continue
        sanitized.append(text)
    return sanitized


def is_command_available(command_name):
    """
    Use `shutil.which` to determine whether a command is available.

    Args:
    command_name (str): The name of the command to check.

    Returns:
    bool: True if the command is available, False otherwise.
    """

    return shutil.which(command_name) is not None


def _iter_param_pairs(parameters, *, tokenized=False):
    """
    Yield ``(key_without_dashes, value_or_None)`` over the argv stream produced
    by :func:`flatten_to_argv`.

    Bare flags yield ``(key, None)``. Multi-value parameters (``--lora-modules
    v1 v2``) yield ``(key, v1)`` only — present consumers only need to detect
    a key's presence or read its first value; nobody needs the value list.

    Set ``tokenized`` for an existing argv so quoted values are not split again.
    """
    tokens = (parameters or []) if tokenized else flatten_to_argv(parameters)
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not is_parameter_key(tok):
            i += 1
            continue
        if "=" in tok:
            key, _, value = tok.partition("=")
            yield key.lstrip("-"), value
            i += 1
            continue
        # Bare --key. The next token is its value iff it is not itself a key.
        if i + 1 < n and not is_parameter_key(tokens[i + 1]):
            yield tok.lstrip("-"), tokens[i + 1]
            i += 2
        else:
            yield tok.lstrip("-"), None
            i += 1


def _as_param_names(names: Sequence[str]) -> Sequence[str]:
    """Treat a single string as one name so membership tests match whole keys."""
    return (names,) if isinstance(names, str) else names


def find_parameter(
    parameters: List[str], param_names: Sequence[str], *, tokenized: bool = False
) -> Optional[str]:
    """
    Return the value of the first parameter whose key (without leading dashes)
    is in ``param_names``. ``None`` if not found or the key is flag-only.

    Set ``tokenized`` when ``parameters`` is already an argv token list.
    """
    if parameters is None:
        return None
    param_names = _as_param_names(param_names)
    for key, value in _iter_param_pairs(parameters, tokenized=tokenized):
        if key in param_names and value is not None:
            return value
    return None


def find_last_parameter(
    parameters: List[str], param_names: Sequence[str], *, tokenized: bool = False
) -> Optional[str]:
    """
    Return the value of the *last* parameter whose key is in ``param_names`` --
    the one argparse would end up with.

    A second reader rather than a change of mind about :func:`find_parameter`,
    whose first-wins answer three dozen call sites already depend on. The
    difference only shows when one argv names the same key twice, and there the
    two answers disagree about which value the process runs: argparse keeps the
    last, so ``--dtype auto --dtype float16`` runs float16 while the first-wins
    read reports ``auto``.

    That gap is harmless where a value is being *read* and load-bearing where
    two argvs are being *compared*: a pairing check that compares values
    neither engine will run can equally miss a real divergence and invent one.
    """
    if parameters is None:
        return None
    param_names = _as_param_names(param_names)
    found = None
    for key, value in _iter_param_pairs(parameters, tokenized=tokenized):
        if key in param_names and value is not None:
            found = value
    return found


def find_int_parameter(
    parameters: List[str], param_names: Sequence[str], *, tokenized: bool = False
) -> Optional[int]:
    """
    Find specified integer parameter by name from the parameters.
    Return the integer value of the parameter if found, otherwise return None.
    """
    value = find_parameter(parameters, param_names, tokenized=tokenized)
    if value is not None:
        try:
            return int(value)
        except ValueError:
            return None
    return None


def find_last_int_parameter(
    parameters: List[str], param_names: Sequence[str], *, tokenized: bool = False
) -> Optional[int]:
    """
    :func:`find_last_parameter` for an integer-valued key. ``None`` when the
    key is absent or its last value is not an integer -- the same fail-quiet
    :func:`find_int_parameter` takes, since a value the engine will reject is
    not a value to draw conclusions from.
    """
    value = find_last_parameter(parameters, param_names, tokenized=tokenized)
    if value is not None:
        try:
            return int(value)
        except ValueError:
            return None
    return None


def sglang_run_command_args(
    command: Optional[str], env: Optional[Dict[str, Any]]
) -> List[str]:
    """Read the command before placement, keeping Worker variables symbolic."""
    if not command:
        return []
    # An env entry named gpu_count cannot choose the size of its own allocation.
    variables = dict(env or {})
    for name in deployment_variables():
        variables[name] = "{{" + name + "}}"
    return safe_split(render(command, variables, warn_unresolved=False))


def sglang_command_parallelism(
    argv: List[str],
    backend_parameters: Optional[List[str]] = None,
    *,
    pd_role: bool = False,
) -> Dict[str, int]:
    """Read the command's weight layout, respecting later deployment overrides."""
    user = flatten_to_argv(backend_parameters)
    result = {}
    automatic = True
    for aliases in (
        ("tp-size", "tensor-parallel-size", "tp"),
        ("pp-size", "pipeline-parallel-size"),
        ("dp-size", "data-parallel-size", "dp"),
    ):
        if find_last_parameter(user, aliases, tokenized=True) is not None:
            automatic = False
            continue
        value = find_last_int_parameter(argv, aliases, tokenized=True)
        if value is not None:
            result[aliases[0]] = value
        elif placeholders(find_last_parameter(argv, aliases, tokenized=True)):
            # A partial layout (e.g. PP alone when TP is local GPU count)
            # would force the missing dimension to one before placement.
            return {}

    # PD Workers inject TP and PP after the role command unless the user
    # specified a weight dimension in backend_parameters. DP is never injected.
    if pd_role and automatic:
        result.pop("tp-size", None)
        result.pop("pp-size", None)
    if "dp-size" in result:
        effective = [*argv, *user]
        # Legacy DPA shares the TP group. With --attn-dp-size, --dp instead
        # counts independent copies. A template default of one permits auto TP.
        attention_dp = find_last_int_parameter(
            effective,
            ["attn-dp-size", "attention-data-parallel-size"],
            tokenized=True,
        )
        legacy_dpa = attention_dp in (None, 1) and find_bool_parameter(
            effective, ["enable-dp-attention"], last_wins=True, tokenized=True
        )
        if result["dp-size"] == 1 or legacy_dpa:
            del result["dp-size"]
    return result


_SGLANG_DIFFUSION_VALUE_PARALLELISM_OPTIONS = (
    "num-gpus",
    "tp-size",
    "tensor-parallel-size",
    "tp",
    "ulysses-degree",
    "ring-degree",
    "sp-degree",
    "cfg-parallel-size",
    "dit-tp-size",
    "pp-size",
    "pipeline-parallel-size",
    "dp-size",
    "data-parallel-size",
    "dp",
)


def sglang_diffusion_width(
    argv: Sequence[str], backend_parameters: Optional[Sequence[str]] = None
) -> Tuple[Optional[int], Optional[str]]:
    """Read SGLang diffusion GPU count, preferring ``--num-gpus`` over ``--tp-size``."""
    effective = [*argv, *flatten_to_argv(backend_parameters)]
    for flag in ("num-gpus", "tp-size"):
        raw = find_last_parameter(effective, (flag,), tokenized=True)
        if raw is None:
            continue
        if placeholders(raw):
            return None, None
        try:
            value = int(raw)
        except ValueError:
            return None, None
        if value <= 0:
            raise ValueError(f"SGLang {flag} must be positive.")
        return value, flag
    return None, None


def has_sglang_diffusion_parallelism(
    argv: Sequence[str], backend_parameters: Optional[Sequence[str]] = None
) -> bool:
    """Return True when launch args or backend parameters declare a diffusion layout."""
    effective = [*argv, *flatten_to_argv(backend_parameters)]
    if (
        find_parameter(
            effective, _SGLANG_DIFFUSION_VALUE_PARALLELISM_OPTIONS, tokenized=True
        )
        is not None
    ):
        return True
    return find_bool_parameter(
        effective, ("enable-cfg-parallel",), last_wins=True, tokenized=True
    )


def find_bool_parameter(
    parameters: List[str],
    param_names: Sequence[str],
    *,
    last_wins: bool = False,
    tokenized: bool = False,
    negative_param_names: Optional[Sequence[str]] = None,
) -> bool:
    """
    Return whether any parameter whose key is in ``param_names`` is "enabled".

    Enabling is interpreted permissively:
    - bare flag (``--foo``) -> True
    - common truthy values (``--foo true`` / ``--foo=1`` / ``--foo yes`` ...) -> True
    - common falsy values (``--foo false`` / ``--foo=0`` / ``--foo no`` ...) -> False
    - any other value -> True (the key was explicitly declared; the backend
      validates the value itself, GPUStack should not silently treat unrecognized
      values as "off")

    Values are matched case-insensitively. The first occurrence wins unless
    ``last_wins`` is set to follow argparse override semantics.
    Explicit ``negative_param_names`` disable the flag in the same order;
    negative spellings are only recognized when the caller declares them.
    """
    param_names = _as_param_names(param_names)
    negative_param_names = _as_param_names(negative_param_names or ())
    enabled = False
    for key, value in _iter_param_pairs(parameters, tokenized=tokenized):
        if key in negative_param_names:
            enabled = False
        elif key in param_names:
            enabled = value is None or value.lower() not in _FALSY_VALUES
        else:
            continue
        if not last_wins:
            return enabled
    return enabled


# The value words llama.cpp accepts for a boolean flag that takes a value,
# e.g. "--flash-attn on|off|auto".
_BOOL_FLAG_ON_VALUES = frozenset({"1", "true", "on", "enabled"})
_BOOL_FLAG_OFF_VALUES = frozenset({"0", "false", "off", "disabled"})
# "auto" leaves the decision to the backend. The estimate cannot tell whether
# the device runs the feature, and the backend turns the feature off when the
# device does not support it, so the estimate assumes the feature is off.
_BOOL_FLAG_AUTO_VALUES = frozenset({"auto", "-1"})


def parse_bool_flag_value(value: str) -> Optional[bool]:
    """
    Return the state a value-taking boolean flag stands for.

    "auto" counts as off. The backend decides whether it runs the feature, and
    it turns the feature off when the device does not support it, so the
    estimate takes the state that uses more memory.

    Returns None when the value is not one of the words llama.cpp accepts.
    """
    normalized = value.lower()
    if normalized in _BOOL_FLAG_ON_VALUES:
        return True
    if normalized in _BOOL_FLAG_OFF_VALUES or normalized in _BOOL_FLAG_AUTO_VALUES:
        return False
    return None


def rewrite_value_bool_flags(
    argv: List[str], flags: Dict[str, str]
) -> Tuple[List[str], List[str]]:
    """
    Rewrite boolean flags that carry a value into their ``--flag`` / ``--no-flag`` form.

    llama.cpp turned some boolean flags into flags that take a value, for
    example ``--flash-attn on``. A parser that models them as plain booleans
    cannot read the value, so it is folded into the flag spelling here.

    Args:
        argv: The argument vector, already flattened.
        flags: Maps every accepted spelling of a boolean flag to the spelling
            that turns the flag off, e.g. ``{"--flash-attn": "--no-flash-attn"}``.

    Returns:
        The rewritten argument vector and the values that could not be
        interpreted. A flag with an unrecognized value is dropped, so that it
        neither enables the feature nor aborts the parse of the other flags.
    """
    result: List[str] = []
    unrecognized: List[str] = []
    index = 0
    count = len(argv)
    while index < count:
        token = argv[index]
        key, separator, value = token.partition("=")
        if key not in flags:
            result.append(token)
            index += 1
            continue

        # "--flag value": the value is the next token, unless it is a flag itself.
        attached = False
        if not separator:
            if index + 1 < count and not is_parameter_key(argv[index + 1]):
                value = argv[index + 1]
                attached = True
            else:
                result.append(token)
                index += 1
                continue

        state = parse_bool_flag_value(value)
        if state is None:
            unrecognized.append(value)
        elif state:
            result.append(key)
        else:
            result.append(flags[key])
        index += 2 if attached else 1

    return result, unrecognized


def get_versioned_command(command_name: str, version: str) -> str:
    """
    Get the versioned command name.
    """
    if command_name.endswith(".exe"):
        return f"{command_name[:-4]}_{version}.exe"

    return f"{command_name}_{version}"


def get_command_path(command_name: str) -> str:
    """
    Return the full path of sepcified command. Supports both frozen and python base environments.
    """
    base_path = (
        dirname(sys.executable)
        if getattr(sys, 'frozen', False)
        else sysconfig.get_path("scripts")
    )
    return abspath(join(base_path, command_name))


def extend_args_no_exist(
    arguments: List[str], *args: Union[str, Tuple[str, str]]
) -> None:
    """
    Extend arguments list with key-value pairs only if the key is not already present.

    This function prevents duplicate parameters when user-defined backend parameters
    may conflict with system-generated ones.

    Args:
        arguments: The list of arguments to extend (modified in place)
        *args: Variable number of arguments, each can be:
               - A tuple of (key, value) like ("--host", "127.0.0.1")
               - A single string key like "--enable-metrics" (flag without value)

    Examples:
        extend_args_no_exist(args, ("--host", "127.0.0.1"), ("--port", "8080"))
        extend_args_no_exist(args, "--enable-metrics")
    """
    for arg in args:
        if isinstance(arg, tuple):
            key, value = arg
            if not any(
                existing_arg == key or existing_arg.startswith(f"{key}=")
                for existing_arg in arguments
            ):
                arguments.extend([key, value])
        else:
            # Single flag without value
            if arg not in arguments:
                arguments.append(arg)


def drop_empty_flag_values(arguments: List[str]) -> List[str]:
    """
    Remove flags whose value is an empty string from an argv token list.

    Handles the token shapes produced by rendering optional template
    placeholders that resolve to nothing:

    - a ``("--flag", "")`` pair is dropped entirely
    - a ``"--flag="`` token (empty inline value) is dropped
    - a standalone ``""`` token (empty positional) is dropped

    Bare flags followed by another flag (e.g. ``--verbose``) are kept.
    """
    result: List[str] = []
    i = 0
    n = len(arguments)
    while i < n:
        token = arguments[i]
        if is_parameter_key(token):
            key, sep, value = token.partition("=")
            if sep and not value:
                i += 1
                continue
            if not sep and i + 1 < n and arguments[i + 1] == "":
                i += 2
                continue
        elif token == "":
            i += 1
            continue
        result.append(token)
        i += 1
    return result


def merge_flag_arguments(base: List[str], overrides: List[str]) -> List[str]:
    """
    Merge user-supplied flag overrides into a base argv token list.

    Every flag named in ``overrides`` (recognized in both ``--key value`` and
    ``--key=value`` forms) is first removed from ``base`` together with its
    value tokens, then the override tokens are appended verbatim, so the
    user-specified form is what reaches the command line.

    Flag arity is unknowable from an argv alone, so every consecutive
    non-flag token after a removed flag is treated as its value. This
    requires positional arguments to precede the first flag in ``base``
    (the docker-CMD convention catalog run commands follow); a positional
    trailing a bare flag would be consumed with the flag's removal.
    """
    override_keys = {
        token.partition("=")[0].lstrip("-")
        for token in overrides
        if is_parameter_key(token)
    }

    result: List[str] = []
    i = 0
    n = len(base)
    while i < n:
        token = base[i]
        if is_parameter_key(token):
            key, sep, _ = token.partition("=")
            if key.lstrip("-") in override_keys:
                i += 1
                if not sep:
                    # Skip the flag's value tokens (multi-value flags carry
                    # several consecutive non-key tokens).
                    while i < n and not is_parameter_key(base[i]):
                        i += 1
                continue
        result.append(token)
        i += 1

    result.extend(overrides)
    return result


def extract_flag_arguments(args: List[str], flag: str) -> Tuple[List[str], List[str]]:
    """
    Split an argv token list into (remaining, extracted) around every
    occurrence of ``flag`` (recognized in both ``--key value`` and
    ``--key=value`` forms), preserving each list's original order.
    """
    flag_key = flag.lstrip("-").partition("=")[0]
    remaining: List[str] = []
    extracted: List[str] = []
    i = 0
    n = len(args)
    while i < n:
        token = args[i]
        if is_parameter_key(token):
            key, sep, _ = token.partition("=")
            if key.lstrip("-") == flag_key:
                extracted.append(token)
                i += 1
                if not sep:
                    while i < n and not is_parameter_key(args[i]):
                        extracted.append(args[i])
                        i += 1
                continue
        remaining.append(token)
        i += 1
    return remaining, extracted


def format_backend_parameters(parameters: Optional[List[str]]) -> List[str]:
    """
    Format flattened command-line tokens as backend parameter entries.

    Examples:
        ["--max-model-len", "8192", "--enable-prefix-caching"]
            -> ["--max-model-len=8192", "--enable-prefix-caching"]
        ["--dtype=float16"] -> ["--dtype=float16"]
        ["--lora-modules", "{a}", "{b}", "{c}"]
            -> ["--lora-modules", "{a}", "{b}", "{c}"]
    """
    if not parameters:
        return []

    formatted = []
    index = 0
    while index < len(parameters):
        parameter = parameters[index]
        if not parameter.startswith("-") or "=" in parameter:
            formatted.append(parameter)
            index += 1
            continue

        # Collect every consecutive non-flag token as a value of this flag.
        values: List[str] = []
        j = index + 1
        while j < len(parameters) and not _looks_like_parameter(parameters[j]):
            values.append(parameters[j])
            j += 1

        if len(values) == 0:
            formatted.append(parameter)
        elif len(values) == 1:
            formatted.append(f"{parameter}={values[0]}")
        else:
            # Multi-value flag: keep flag + values as separate tokens
            # (space-separated on the command line) so none get orphaned.
            formatted.append(parameter)
            formatted.extend(values)
        index = j

    return formatted


def _looks_like_parameter(value: str) -> bool:
    if not value.startswith("-"):
        return False

    # Negative numeric values are parameter values, not flags.
    try:
        float(value)
        return False
    except ValueError:
        return True


def _scan_json_segment_end(text: str, start: int) -> Optional[int]:
    """Return the exclusive end index of a JSON segment, or None if shell-escaped."""
    depth = 0  # Bracket nesting level
    in_string = False  # Whether we're inside a quoted string
    escape = False  # Whether previous char was backslash
    j = start
    n = len(text)

    while j < n:
        c = text[j]
        if escape:
            escape = False
        elif c == "\\":
            if not in_string:
                # A backslash outside a JSON string indicates shell escaping
                # (for example --c={\"a\":\"b\"}); leave it for shlex.split.
                return None
            escape = True
        elif c == '"':
            in_string = not in_string
        elif not in_string:
            if c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    return j + 1
        j += 1

    return j


def _mask_json_segments(text: str):
    """
    Replace JSON segments with placeholders before shlex.split.

    This prevents shlex from incorrectly splitting JSON values that contain
    spaces or special characters. For example:
        --config={"key": "value with spaces"}
    Without masking, shlex would split on the spaces inside the JSON.
    """

    result = []
    mapping = {}

    i = 0
    n = len(text)
    json_id = 0

    while i < n:
        separator = text[i]
        if (
            (separator == "=" or separator.isspace())
            and i + 1 < n
            and text[i + 1] in "{["
        ):
            start = i + 1
            j = _scan_json_segment_end(text, start)
            if j is None:
                result.append(separator)
                i += 1
                continue

            json_text = text[start:j]
            if separator != "=":
                # The space form also occurs in editable PD defaults. Only
                # mask JSON-shaped values to preserve ordinary shell syntax.
                candidate = json_text
                for name in placeholders(json_text):
                    candidate = candidate.replace("{{" + name + "}}", "null")
                try:
                    json.loads(candidate)
                except (ValueError, RecursionError):
                    result.append(separator)
                    i += 1
                    continue

            # Wrap the id in ASCII Unit Separator (\x1f) so the placeholder
            # cannot collide with any legitimate user input — \x1f is a control
            # character that does not appear in CLI parameter strings, while
            # shlex still preserves it intact within a token.
            placeholder = f"\x1fJSON_{json_id}\x1f"
            json_id += 1

            # Store mapping for later restoration
            mapping[placeholder] = json_text

            # Replace JSON with placeholder in result
            result.append(separator + placeholder)
            i = j
            continue

        # Copy non-JSON characters as-is
        result.append(text[i])
        i += 1

    return "".join(result), mapping


def _unmask_json(tokens, mapping):
    """Restore JSON placeholders back to original JSON text."""
    restored = []
    for t in tokens:
        # Replace all placeholders in this token with original JSON
        for k, v in mapping.items():
            if k in t:
                t = t.replace(k, v)
        restored.append(t)
    return restored


def _normalize_continuations(text: str) -> str:
    """
    Tolerate shell line-continuation backslashes that appear when users paste
    multi-line command snippets (e.g. vLLM recipes) into the parameters field.

    Without this, shlex.split raises ``ValueError: No escaped character`` on a
    trailing ``\\``.
    """
    text = re.sub(r'\\\r?\n', ' ', text)

    # Drop a single stray trailing backslash (odd-length run) that would
    # otherwise make shlex.split raise "No escaped character". Done with
    # string ops rather than a trailing-anchored regex to avoid quadratic
    # backtracking on inputs with many trailing backslashes.
    stripped = text.rstrip()
    trailing_backslashes = len(stripped) - len(stripped.rstrip('\\'))
    if trailing_backslashes % 2 == 1:
        text = stripped[:-1]

    return text


def safe_split(expr: str):
    """
    Split parameter string using shlex while preserving JSON values.

    Process:
    1. Mask JSON segments with placeholders
    2. Normalize shell line-continuations and stray trailing backslashes
    3. Use shlex.split (which respects quotes and escapes)
    4. Restore original JSON text
    """
    masked, mapping = _mask_json_segments(expr)
    masked = _normalize_continuations(masked)
    tokens = shlex.split(masked)
    return _unmask_json(tokens, mapping)


def is_parameter_key(token: str) -> bool:
    """
    Return True when ``token`` looks like a CLI flag/option key (e.g. ``--foo``).

    Numeric tokens like ``-1``, ``-0.5``, ``-.5`` are treated as values, not
    keys. The POSIX ``--`` end-of-options marker is also not a key.
    """
    if not token.startswith("-") or len(token) <= 1:
        return False
    if token == "--":
        return False
    try:
        float(token)
        return False
    except ValueError:
        return True


TRUST_REMOTE_CODE_PARAMS = ["trust-remote-code", "trust_remote_code"]


def is_model_path_operand(value: str) -> bool:
    """Recognize an explicit, unmasked positional model reference."""
    if any(mask in value for mask in ("••••••", "[redacted]", REDACTED)):
        return False
    if value.startswith(("/", "./", "../", "~/")) or value in (
        "{{model_path}}",
        "{{model_name}}",
    ):
        return True
    if value.count("/") != 1:
        return False
    try:
        validate_repo_id(value)
    except HFValidationError:
        return False
    return True


def trust_remote_code_enabled(
    parameters: Optional[List[str]], *, tokenized: bool = False
) -> bool:
    """Recognize an explicit tokenizer trust setting, including in old reports."""
    try:
        tokens = (parameters or []) if tokenized else flatten_to_argv(parameters)
    except ValueError:
        return False

    # The final explicit setting wins, including a negative alias.
    for index in reversed(range(len(tokens))):
        token = tokens[index]
        if not is_parameter_key(token):
            continue
        key, inline, value = token.lstrip("-").partition("=")
        if key.replace("_", "-") == "no-trust-remote-code":
            return False
        if key not in TRUST_REMOTE_CODE_PARAMS:
            continue
        if inline:
            return value.strip().lower() in _TRUTHY_VALUES
        if index + 1 == len(tokens) or is_parameter_key(tokens[index + 1]):
            return True
        # A standalone switch may precede a positional model path. Never
        # infer consent from an unknown or masked operand.
        operand = tokens[index + 1]
        return (
            operand == "--"
            or is_model_path_operand(operand)
            or operand.strip().lower() in _TRUTHY_VALUES
        )
    return False


def run_command_trust_remote_code(run_command: Optional[str]) -> bool:
    """Read the tokenizer trust flag without running the deployment command."""
    if not run_command or not run_command.strip():
        return False
    try:
        tokens = safe_split(run_command)
    except ValueError:
        try:
            tokens = shlex.split(run_command)
        except ValueError:
            return False
    return trust_remote_code_enabled(tokens, tokenized=True)


def flatten_to_argv(parameters: Optional[List[str]]) -> List[str]:
    """
    Reduce a ``backend_parameters`` list to its argv-equivalent flat token list.

    ``backend_parameters`` is semantically a concatenated argv. Each element is
    one of:

    - A bare argv token: ``"--host"`` / ``"0.0.0.0"`` / a JSON blob / a path
      with spaces. Treated as a single token; never re-split.
    - A full ``--key [value]`` / ``--key=value`` string or a whole pasted
      command line. Re-tokenized via :func:`safe_split` (shlex + JSON masking
      + line-continuation handling).

    The distinction is made by inspecting the element's leading word: if it
    looks like a CLI key, the element is re-tokenized; otherwise it passes
    through verbatim. This preserves opaque value tokens (multi-value lora
    JSON, paths with spaces, ``-0.5`` negatives) while still expanding pasted
    command lines.
    """
    if not parameters:
        return []

    tokens: List[str] = []
    for entry in parameters:
        if entry is None:
            continue
        stripped = entry.strip()
        if not stripped:
            continue
        first_word = stripped.split(None, 1)[0]
        if is_parameter_key(first_word):
            tokens.extend(safe_split(stripped))
        else:
            tokens.append(stripped)
    return tokens


ExecutorBackend = Literal["ray", "mp"]

# vLLM v0.18.0 removed Ray from its default dependencies. Only relevant for
# user-supplied custom images (see should_default_to_ray for the rationale).
_VLLM_RAY_DROPPED_FROM_DEFAULTS = "0.18.0"


def backend_version_in_range(
    backend_version: Optional[str], version_range: str
) -> bool:
    """Check the engine version while keeping the backend's lookup key intact."""
    version = (backend_version or "").lower()
    if version.endswith("-custom"):
        version = version.removesuffix("-custom")
        if "+" not in version:
            # A CUDA build tag such as 0.17.0-cu128 denotes the local build 0.17.0+cu128.
            version = re.sub(r"-(cu[0-9]+)$", r"+\1", version)
    return version_in_range(version, version_range) is True


# How vLLM spells its scheduling policy flag, both ways round.
VLLM_SCHEDULING_POLICY_FLAGS = ["scheduling-policy", "scheduling_policy"]
VLLM_DISTRIBUTED_EXECUTOR_BACKEND_FLAGS = (
    "distributed-executor-backend",
    "distributed_executor_backend",
)

# How SGLang spells the flag that turns priority scheduling on.
SGLANG_PRIORITY_SCHEDULING_FLAGS = [
    "enable-priority-scheduling",
    "enable_priority_scheduling",
]

# How SGLang spells the flag that inverts the direction of a priority.
SGLANG_LOW_PRIORITY_VALUES_FIRST_FLAGS = [
    "schedule-low-priority-values-first",
    "schedule_low_priority_values_first",
]


@dataclass(frozen=True)
class BackendSeed:
    """What a backend version seeds an engine with. The run command, where the
    deployment has none of its own, seeds any engine; the default parameters
    are the PD plan's to resolve into a role's own words, the defaults first,
    and no plain deployment's command line sees them. The entrypoint is the
    container override the worker prepends to the arguments, scheduling words
    and all. The gateway reads what the launcher applies, so the two cannot
    disagree about a scheduling policy."""

    run_command: Optional[str] = None
    parameters: List[str] = field(default_factory=list)
    entrypoint: List[str] = field(default_factory=list)


# The first engine versions that take the priority scheduling flags. The
# worker starts an engine on the flag only from these, and the gateway
# reads the same answer under AUTO, so the two cannot disagree.
VLLM_PRIORITY_SCHEDULING_MIN_VERSION = "0.9.2"
SGLANG_PRIORITY_SCHEDULING_MIN_VERSION = "0.5.3"
_PRIORITY_SCHEDULING_MIN_VERSIONS = {
    "vllm": VLLM_PRIORITY_SCHEDULING_MIN_VERSION,
    "sglang": SGLANG_PRIORITY_SCHEDULING_MIN_VERSION,
}


def engine_version_schedules_by_priority(
    family: str, backend_version: Optional[str]
) -> bool:
    """Whether an engine of ``family`` at ``backend_version`` knows the flag.

    False only where the version is known and predates the flag, which is
    where starting it with the flag would fail. A version that names no
    release -- ``auto``, an independent backend's own key, none -- is taken
    to be current: it is the catalog's latest, or not this family's version
    at all.
    """
    minimum = _PRIORITY_SCHEDULING_MIN_VERSIONS.get(family)
    if minimum is None:
        return True
    version = (backend_version or "").lower().removesuffix("-custom")
    if "+" not in version:
        # A CUDA build tag such as 0.9.1-cu128 denotes 0.9.1+cu128; left as
        # a hyphen it names no release, and an engine from before the flag
        # would pass as current.
        version = re.sub(r"-(cu[0-9]+)$", lambda m: "+" + m.group(1), version)
    return version_in_range(version, f">={minimum}") is not False


def _bool_flag_on(
    parameters: Optional[List[str]],
    argv: Optional[List[str]],
    flags: Sequence[str],
    *,
    tokenized: bool = False,
) -> Optional[bool]:
    """The state of a boolean flag, or ``None`` where neither source has it.

    The flag is read from the deployment's own parameters first, then from a
    command line already seeded with them -- the engine is started with the
    parameters after that command, so theirs is the value it runs with. Only
    the source that mentions the flag is consulted, and within it the last
    value wins: a bare flag turns it on, one set to a false value turns it
    off. Set ``tokenized`` for resolved parameters. The command is always argv.
    """
    flags = _as_param_names(flags)
    for source, is_argv in ((parameters, tokenized), (argv, True)):
        # The last mention is the one the engine runs with. A value that is
        # a template placeholder is not a value yet -- the worker substitutes
        # it before the engine sees it, and ``{{on}}`` may stand for
        # ``false`` -- so that mention makes the state unknown here rather
        # than falling back to an earlier one.
        values = [
            value
            for key, value in _iter_param_pairs(source or [], tokenized=is_argv)
            if key in flags
        ]
        if values:
            value = values[-1]
            if value and "{{" in value:
                return None
            return value is None or value.lower() not in _FALSY_VALUES
    return None


def sglang_low_priority_values_first(
    backend_parameters: Optional[List[str]],
    argv: Optional[List[str]] = None,
    *,
    tokenized: bool = False,
) -> bool:
    """Whether the deployment started SGLang scheduling the lower value first.

    With ``--schedule-low-priority-values-first`` a larger priority means
    less urgent -- vLLM's direction -- where the gateway's translation for
    SGLang assumes the engine's default, the opposite. Read like the flag
    that turns priority scheduling on; see :func:`_bool_flag_on`.
    Set ``tokenized`` when the backend parameters are already argv.
    """
    return (
        _bool_flag_on(
            backend_parameters,
            argv,
            SGLANG_LOW_PRIORITY_VALUES_FIRST_FLAGS,
            tokenized=tokenized,
        )
        is True
    )


def vllm_priority_scheduling_state(
    backend_parameters: Optional[List[str]],
    argv: Optional[List[str]] = None,
    *,
    tokenized: bool = False,
) -> Optional[bool]:
    """What the deployment's own parameters say about vLLM priority scheduling.

    ``None`` where neither source names ``--scheduling-policy``: nothing is
    said, and GPUStack starts the engine on ``priority`` itself; see
    :func:`extend_vllm_priority_scheduling_arguments`. ``True`` or ``False``
    where the deployment chose a policy, and that is what the engine runs
    with -- GPUStack does not override it.
    Set ``tokenized`` when the backend parameters are already argv.
    """
    policy = find_last_parameter(
        backend_parameters or [], VLLM_SCHEDULING_POLICY_FLAGS, tokenized=tokenized
    )
    if policy is None:
        policy = find_last_parameter(
            argv or [], VLLM_SCHEDULING_POLICY_FLAGS, tokenized=True
        )
    if policy is None:
        return None
    if "{{" in policy:
        # A placeholder the worker substitutes: not a policy that can be
        # read here.
        return None
    return policy.lower() == "priority"


def sglang_priority_scheduling_state(
    backend_parameters: Optional[List[str]],
    argv: Optional[List[str]] = None,
    *,
    tokenized: bool = False,
) -> Optional[bool]:
    """What the deployment's own parameters say about SGLang priority scheduling.

    ``None`` where nothing names the flag and GPUStack starts the engine with
    it on; see :func:`extend_sglang_priority_scheduling_arguments`. Otherwise
    the state the deployment set, which is what the engine runs with.
    Set ``tokenized`` when the backend parameters are already argv.
    """
    return _bool_flag_on(
        backend_parameters, argv, SGLANG_PRIORITY_SCHEDULING_FLAGS, tokenized=tokenized
    )


def request_priority_injection_enabled(model: Any) -> bool:
    """Whether ``model``'s ``request_priority_mode`` has the engine started on
    priority scheduling by GPUStack.

    Anything but ``OFF`` does: the mode is one switch for the whole chain --
    the engine's parameters here, the gateway's translation of a caller's
    priority there. A spec with no mode at all is off.
    """
    mode = getattr(model, "request_priority_mode", None)
    value = getattr(mode, "value", mode)
    # Spelled out rather than imported: ``schemas.models`` reads this module.
    return value is not None and str(value) != "OFF"


def extend_vllm_priority_scheduling_arguments(
    arguments: List[str], backend_parameters: Optional[List[str]]
) -> bool:
    """Start vLLM on priority scheduling, unless the deployment chose a policy.

    Added only where nothing else names ``--scheduling-policy``: a deployment
    that passed ``fcfs`` meant it, and a version's command that already sets
    one is left to it. Returns whether the parameter was added.
    """
    if vllm_priority_scheduling_state(backend_parameters, arguments) is not None:
        return False
    extend_args_no_exist(arguments, ("--scheduling-policy", "priority"))
    return True


def extend_sglang_priority_scheduling_arguments(
    arguments: List[str], backend_parameters: Optional[List[str]]
) -> bool:
    """Turn SGLang priority scheduling on, unless the deployment set the flag.

    Added only where nothing else names ``--enable-priority-scheduling``, so a
    deployment that passed it, or a version's command that carries it, is left
    alone. Returns whether the parameter was added.
    """
    if (
        _bool_flag_on(backend_parameters, arguments, SGLANG_PRIORITY_SCHEDULING_FLAGS)
        is not None
    ):
        return False
    extend_args_no_exist(arguments, "--enable-priority-scheduling")
    return True


def should_default_to_ray(
    backend_version: Optional[str], image_name: Optional[str] = None
) -> bool:
    """
    Whether GPUStack should default to the Ray executor backend when the user
    does not explicitly choose one.

    gpustack-runner images bundle Ray themselves regardless of vLLM version, so
    Ray is always available there. The only case where Ray may be absent is a
    user-supplied image, which reaches us two ways: pinned on the deployment as
    ``image_name``, or carried by a backend version keyed with a ``-custom``
    suffix. A pinned image takes priority because a version cannot establish
    whether that image bundles Ray. Without a pinned image, a ``-custom``
    version below vLLM 0.18.0 is assumed to bundle Ray; newer versions are not.
    """
    if image_name:
        return False
    version = (backend_version or "").lower()
    if not version.endswith("-custom"):
        return True
    version = version.removesuffix("-custom")
    if not version:
        return True
    if "+" not in version:
        version = re.sub(r"-(cu[0-9]+)$", r"+\1", version)
    try:
        return compare_versions(version, _VLLM_RAY_DROPPED_FROM_DEFAULTS) < 0
    except Exception:
        return True


def resolve_executor_backend(
    backend_parameters: Optional[List[str]],
    backend_version: Optional[str],
    image_name: Optional[str] = None,
    *,
    tokenized: bool = False,
) -> ExecutorBackend:
    """
    Resolve the dispatch branch for vLLM distributed execution.

    Returns ``"ray"`` if GPUStack should take the Ray sidecar path (legacy),
    ``"mp"`` for the MP multi-node headless path (current).

    Precedence:
    1. User-supplied ``--distributed-executor-backend`` wins. Any explicit value
       other than ``"mp"`` is routed to the ray branch — GPUStack does not inject
       its own MP topology arguments and leaves the choice to vLLM.
    2. Otherwise the default depends on whether the runtime is user-supplied,
       via :func:`should_default_to_ray`.
    """
    user_value = find_last_parameter(
        backend_parameters,
        VLLM_DISTRIBUTED_EXECUTOR_BACKEND_FLAGS,
        tokenized=tokenized,
    )
    if user_value is not None:
        return "mp" if user_value == "mp" else "ray"

    return "ray" if should_default_to_ray(backend_version, image_name) else "mp"


def build_pypi_packages_install_script(fail_fast: bool = False) -> str:
    """Return the POSIX shell snippet that installs `PYPI_PACKAGES_INSTALL` packages.

    Uses `uv pip install --system` when `uv` is available (bridging `PIP_INDEX_URL`
    and `PIP_EXTRA_INDEX_URL` into `UV_*`), falling back to `pip install`, and
    unsets `PYPI_PACKAGES_INSTALL` afterward.

    When `fail_fast` is True, exits non-zero if neither `uv` nor `pip` is found
    on `PATH`.
    """
    missing_tool_msg = (
        "Warning: neither uv nor pip found; cannot install PYPI_PACKAGES_INSTALL"
    )
    missing_tool_exit = "\n        exit 1" if fail_fast else ""
    return f"""if [ -n "${{PYPI_PACKAGES_INSTALL:-}}" ]; then
    if command -v uv >/dev/null 2>&1; then
        echo "Installing additional PyPI packages..."
        export UV_HTTP_TIMEOUT="${{UV_HTTP_TIMEOUT:-500}}"
        export UV_NO_CACHE="${{UV_NO_CACHE:-1}}"
        if [ -n "${{PIP_INDEX_URL:-}}" ]; then
            export UV_DEFAULT_INDEX="${{PIP_INDEX_URL}}"
            export UV_INDEX_URL="${{PIP_INDEX_URL}}"
        fi
        if [ -n "${{PIP_EXTRA_INDEX_URL:-}}" ]; then
            export UV_INDEX="${{PIP_EXTRA_INDEX_URL}}"
            export UV_EXTRA_INDEX_URL="${{PIP_EXTRA_INDEX_URL}}"
        fi
        set -f
        uv pip install --system ${{PYPI_PACKAGES_INSTALL}}
        set +f
        uv pip tree --system || true
    elif command -v pip >/dev/null 2>&1; then
        echo "Installing additional PyPI packages..."
        export PIP_DISABLE_PIP_VERSION_CHECK=1
        export PIP_ROOT_USER_ACTION=ignore
        export PIP_TIMEOUT="${{PIP_TIMEOUT:-500}}"
        export PIP_NO_CACHE_DIR="${{PIP_NO_CACHE_DIR:-1}}"
        set -f
        pip install ${{PYPI_PACKAGES_INSTALL}}
        set +f
        pip freeze || true
    else
        echo "{missing_tool_msg}" >&2{missing_tool_exit}
    fi
    unset PYPI_PACKAGES_INSTALL
fi
"""
