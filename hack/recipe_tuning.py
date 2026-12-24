"""Check launch settings in community recipe exports without exposing their values."""

import json
import math
import re
from typing import Dict, List, Optional

from gpustack.utils.command import flatten_to_argv
from gpustack.utils.redaction import redact_text

# The offline build and submission review use the same aliases for each axis.
_PARALLEL_FLAGS = {
    "--tensor-parallel-size": "tp",
    "--tp": "tp",
    "--pipeline-parallel-size": "pp",
    "--data-parallel-size": "dp",
    "--dp": "dp",
}
ENGINE_PARALLEL_FLAGS = {
    "vLLM": {
        **_PARALLEL_FLAGS,
        "--pp": "pp",
        "--prefill-context-parallel-size": "pcp",
        "--pcp": "pcp",
    },
    "SGLang": {
        **_PARALLEL_FLAGS,
        "--tp-size": "tp",
        "--pp-size": "pp",
        "--dp-size": "dp",
        "--attn-dp-size": "dpa",
        "--attention-data-parallel-size": "dpa",
        "--ep-size": "ep",
        "--ep": "ep",
        "--expert-parallel-size": "ep",
    },
}
PARALLEL_SWITCH = {
    "SGLang": "--enable-dp-attention",
    "vLLM": "--enable-expert-parallel",
}


def parallel_switch_enabled(backend: str, params: List[str]) -> bool:
    switch = PARALLEL_SWITCH[backend]
    return any(p.replace("_", "-") == switch for p in params if "=" not in p)


def parallel_sizes(backend: str, params: List[str]) -> Dict[str, int]:
    # Role arguments follow shared settings. The last spelling of an axis
    # wins, including when an engine accepts both short and long aliases.
    flags = ENGINE_PARALLEL_FLAGS[backend]
    sizes = dict.fromkeys(flags.values(), 1)
    explicit_attention = False
    for param in params:
        name, _, value = param.partition("=")
        axis = flags.get(name.replace("_", "-"))
        if axis and value.isdigit():
            sizes[axis] = int(value) or 1
            explicit_attention |= axis == "dpa"
    # Legacy DP attention reuses the TP group. An explicit attention degree
    # leaves --dp as the number of independent model replicas.
    if (
        backend == "SGLang"
        and not explicit_attention
        and parallel_switch_enabled(backend, params)
    ):
        sizes["dpa"] = sizes.pop("dp")
    return sizes


def required_gpus(backend: str, params: List[str]) -> int:
    """GPUs one replica takes, from the parallelism flags a recipe sets."""
    # Expert parallelism and DP attention share devices with other axes.
    sizes = parallel_sizes(backend, params)
    return math.prod(n for axis, n in sizes.items() if axis not in ("dpa", "ep"))


def explicit_gpu_count(backend: str, params: List[str]) -> Optional[int]:
    """Resolve split and inline degrees when an export sets its own layout."""
    flags = ENGINE_PARALLEL_FLAGS.get(backend)
    if not flags:
        return None
    try:
        argv = flatten_to_argv(params)
    except ValueError as exc:
        raise ValueError("Check quoting in the launch arguments.") from exc
    normalized = []
    for i, arg in enumerate(argv):
        name, sep, value = arg.partition("=")
        flag = name.replace("_", "-")
        if flag == PARALLEL_SWITCH[backend]:
            if sep:
                raise ValueError(f"{flag} does not take a value.")
            normalized.append(flag)
        if flag not in flags:
            continue
        if not sep and i + 1 < len(argv):
            value = argv[i + 1]
        if not re.fullmatch(r"[1-9][0-9]{0,8}", value):
            raise ValueError(f"{flag} needs a positive integer.")
        normalized.append(f"{flag}={value}")
    # Omni stage devices can span cards independently of the engine degrees.
    if not any("=" in arg for arg in normalized):
        return None
    count = required_gpus(backend, normalized)
    return None if "--omni" in argv and count == 1 else count


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_FLAG = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_.-]{0,126}")
_NEGATIVE_NUMBER = re.compile(r"-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# Match credential names without treating token counts or tokenizer settings as secrets.
_CREDENTIAL = re.compile(
    r"password|passwd|secret|credential|authorization|cookie|bearer|api[_-]?key|"
    r"(?:^|[._-])(?:key|auth|token(?![-_]threshold)|session|passphrase|signature|jwt)(?:$|[._-])|"
    r"(?:access|private|secret|client|signing)key|(?:access|refresh|auth|hf)token",
    re.I,
)
_ASSIGNMENT = re.compile(
    r"(?:^|[\s,;])(?:[\w.-]+[-_.])?(?:key|token|secret|auth|passwd|password)\s*[:=]",
    re.I,
)
_NETWORK = re.compile(
    r"(?:^|[._-])(?:proxy|endpoint|url|uri|host|hostname|addr|address|port|"
    r"ip|ifname|socket|rendezvous|rdzv|headers?)(?:$|[._-])",
    re.I,
)
_PATH = re.compile(
    r"(?:^|[._-])(?:path|paths|dir|directory|file|filename|home|mount)(?:$|[._-])",
    re.I,
)
_RUNTIME = re.compile(
    r"^(?:GPUSTACK_|.*_VISIBLE_DEVICES$|(?:VLLM|SGLANG)_USE_MODELSCOPE$|(?:LOCAL_)?RANK$|"
    r"WORLD_SIZE$|--(?:model|served-model-name|tokenizer|revision|chat-template|"
    r"nnodes|node-rank|headless|data-parallel-start-rank|lora-modules|middleware|worker-cls)$)",
    re.I,
)
_ADDRESS = re.compile(
    r"://|(?:^|[\s,=])(?:localhost\b|(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"[a-zA-Z0-9.-]+:\d{1,5}\b|[\w.-]+\.(?:local|internal|lan|svc)\b)|::|@",
    re.I,
)


# Free text may contain log fragments, screenshots or network and file locations.
# Drop the whole line instead of exposing the remainder of a sensitive value.
_PRIVATE_TEXT = re.compile(
    r"@|://|(?:^|[\s=:(\[\"'])(?:/\S|~[/a-z_]|\.\.?/)|\\|"
    r"\b(?!torch\.compile(?:[\s(),]|\.(?:\s|$)|$))(?:[a-z0-9-]+\.)+[a-z]{2,}\b|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:[a-f\d]{1,4}:){3}|::|"
    r"\blocalhost\b|\b(?:api[ -]?key|token|auth)\s*[:=]|"
    r"password|passwd|secret|credential|authorization|cookie|bearer|"
    r"(?:api|access|private|client|signing)[ _-]?key|(?:access|refresh|auth|hf)[ _-]?token|"
    r"(?:^|[._-])(?:key|auth|session|passphrase|signature|jwt)(?:$|[._-])|\w+_token\b|"
    r"(?-i:\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\s*=)",
    re.I,
)
_LONG_TOKEN = re.compile(r"[A-Za-z\d_-]{32,}")
# Long flags and hyphenated checkpoint names with a parameter count are
# common in performance reports. Keep filtering opaque strings of this length.
_TECHNICAL_NAME = re.compile(
    r"--[a-z]+(?:-[a-z]+)+|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*-\d+[Bb](?:-[A-Za-z0-9]+)*"
)


def private_text(text: str) -> bool:
    """Filter public prose independently of the more restrictive launch keys."""
    return bool(
        _PRIVATE_TEXT.search(text)
        or _ASSIGNMENT.search(text)
        or redact_text(text) != text
        or any(not _TECHNICAL_NAME.fullmatch(t) for t in _LONG_TOKEN.findall(text))
    )


def _object(pairs: list) -> dict:
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate option")
    return result


def _text_reason(value: str) -> Optional[str]:
    if not value.isprintable():
        return "unsupported"
    if _ADDRESS.search(value):
        return "network"
    if "/" in value or "\\" in value or "$" in value:
        return "path"
    return None


def _name_reason(name: str) -> Optional[str]:
    for pattern, reason in (
        (_CREDENTIAL, "credential"),
        (_NETWORK, "network"),
        (_PATH, "path"),
        (_RUNTIME, "runtime"),
    ):
        if pattern.search(name):
            return reason
    return None


def _reason(name: str, value, depth: int = 0) -> Optional[str]:
    """Reject the whole option if any nested value would need redaction."""
    if reason := _name_reason(name):
        return reason
    if depth > 12:
        return "unsupported"
    if isinstance(value, str):
        if (
            redact_text(value) != value
            or "PRIVATE KEY" in value
            or _ASSIGNMENT.search(value)
        ):
            return "credential"
        if value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value, object_pairs_hook=_object)
            except (ValueError, RecursionError):
                return "unsupported"
        else:
            return _text_reason(value)
    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else (("", v) for v in value)
        for key, item in items:
            if key and not re.fullmatch(r"[\w.-]{1,128}", key):
                return "unsupported"
            if reason := _reason(key, item, depth + 1):
                return reason
    return None


def setting_errors(parameters: List[str], env: Dict[str, str]) -> List[str]:
    """Report only categories, never user-supplied names or values."""
    errors = []
    index = 0
    while index < len(parameters):
        token = parameters[index].strip()
        index += 1
        flag, _, value = re.match(r"([^\s=]*)([=\s]?)(.*)", token, re.S).groups()
        if not _FLAG.fullmatch(flag):
            errors.append("unsupported")
            continue
        # A list option can start with --flag=value or a separate value.
        # Validate every element, including those after an inline first value.
        values = [value]
        while index < len(parameters):
            candidate = parameters[index].strip()
            if candidate.startswith("-") and not _NEGATIVE_NUMBER.fullmatch(candidate):
                break
            values.append(parameters[index])
            index += 1
        for item in values:
            if reason := _reason(flag, item):
                errors.append(reason)
                break
    for key, value in env.items():
        if not _ENV_NAME.fullmatch(key):
            errors.append("unsupported")
        elif reason := _reason(key, value):
            errors.append(reason)
    return errors
