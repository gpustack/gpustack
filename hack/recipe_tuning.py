"""Check launch settings in community recipe exports without exposing their values."""

import json
import re
from typing import Dict, List, Optional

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
