"""Protect credentials in diagnostic text and configuration previews.

Apply these helpers to projected output, before clipping it for display.
"""

import re
from typing import Any, Dict, Iterable, List, Tuple

from gpustack.utils.envs import redact_url_credentials, sanitize_env

_MASK = "••••••"
_SECRET_KEY = (
    r"(?:[\w-]{1,64}[-_])?(?:api[-_]?key|access[-_]?key|secret[-_]?key|password|passwd|secret"
    r"|credentials?|authorization|cookie|progress-auth|token|gpustack_session"
    r"|gpustack_oidc_state|gpustack_sso_login)"
)
_SECRET_FIELD = re.compile(_SECRET_KEY, re.I)
_SECRET_FLAG = re.compile(rf"--{_SECRET_KEY}", re.I)
_CREDENTIAL = re.compile(
    rf"""(?ix)
    (?P<key>\b{_SECRET_KEY}\b)["']?\s*[:=]\s*(?:(?:bearer|basic)\s+)?
        (?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}}\]]+)
    | (?P<flag>--{_SECRET_KEY})[ \t]+(?:"[^"]*"|'[^']*'|[^\s,;]+)
    | (?P<scheme>\b(?:bearer|basic))\s+[^\s"',;]+
    | \bgpustack_[a-z0-9-]+_[a-z0-9_-]+
    | \b(?-i:hf_|sk-|gh[pousr]_|github_pat_|xox[baprs]-)[a-z0-9_-]+
    | \b(?:postgres(?:ql)?|mysql|opengauss|redis)(?:\+[\w-]+)?://[^\s"'<>]+
    | \b(?:\w+_)?env["']?\s*[:=]\s*\{{[^}}]*\}}
    """
)


def _masked_match(match: re.Match) -> str:
    if key := match["key"]:
        return f"{key}={_MASK}"
    if label := match["flag"] or match["scheme"]:
        return f"{label} {_MASK}"
    return "[redacted]"


def redact_text(
    text: str, secrets: Iterable[str] = (), *, keep_keys: bool = True
) -> str:
    """Mask known values and recognizable credentials without truncating the text."""
    for secret in secrets:
        if not secret:
            continue
        if len(secret) < 4:
            text = re.sub(rf"(?<!\w){re.escape(secret)}(?!\w)", _MASK, text)
        else:
            text = text.replace(secret, _MASK)
    text = redact_url_credentials(text)
    return _CREDENTIAL.sub(_masked_match if keep_keys else "[redacted]", text)


def redact_parameters(
    parameters: List[str], secrets: Tuple[str, ...] = ()
) -> List[str]:
    """Handle both inline values and credentials in the next argument."""
    result = []
    separate_secret = False
    for row in parameters:
        result.append(_MASK if separate_secret else redact_text(row, secrets))
        separate_secret = bool(_SECRET_FLAG.fullmatch(row.strip()))
    return result


_DIAGNOSTIC_ENV_PREFIXES = (
    "CUDA_",
    "NVIDIA_",
    "ASCEND_",
    "HIP_",
    "ROCR_",
    "VLLM_",
    "SGLANG_",
    "NCCL_",
    "HCCL_",
    "GLOO_",
    "OMP_",
    "MKL_",
    "TORCH_",
    "PYTORCH_",
    "TRANSFORMERS_",
    "GGML_",
    "LLAMA_",
    "MINDIE_",
)
_DIAGNOSTIC_ENV_NAMES = {
    "HF_ENDPOINT",
    "HF_HUB_OFFLINE",
    "TOKENIZERS_PARALLELISM",
    "LOG_LEVEL",
    "TZ",
    "LANG",
}
_SECRET_ENV_KEY = re.compile(
    r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|BEARER",
    re.IGNORECASE,
)
# A bare `key` or `auth` field inside a value, such as `{"auth": ...}` or
# `?key=...`, which the credential patterns of `redact_text` do not cover.
_EMBEDDED_CREDENTIAL = re.compile(r"""(?i)\b(?:key|auth)["']?\s*[:=]""")


def mask_env_values(env: Dict[str, Any]) -> Dict[str, str]:
    """
    Keep every variable name visible and mask the values that may be credentials.

    For records of what a process ran with, where the presence of a variable is
    the information and its value is only shown when it cannot be a secret.

    Args:
        env: Environment variables to protect.

    Returns:
        A copy with credential-like values replaced by a mask.
    """
    return {
        key: (
            _MASK
            if not isinstance(value, str)
            # Every name the export sanitizer withholds (credential suffixes
            # such as `_PASS`, exporter headers, `GPUSTACK_*`), anything
            # naming a credential, and values carrying a `key`/`auth` field.
            or key not in sanitize_env({key: ""})
            or _SECRET_ENV_KEY.search(key)
            or _EMBEDDED_CREDENTIAL.search(value)
            else redact_text(value)
        )
        for key, value in env.items()
    }


def _visible_env(key: str, value: Any, secrets: Tuple[str, ...] = ()) -> bool:
    return (
        (key in _DIAGNOSTIC_ENV_NAMES or key.startswith(_DIAGNOSTIC_ENV_PREFIXES))
        and (key == "TOKENIZERS_PARALLELISM" or not _SECRET_ENV_KEY.search(key))
        and isinstance(value, str)
        and len(value) <= 200
        and (not value or value.isprintable())
        and not _EMBEDDED_CREDENTIAL.search(value)
        and redact_text(value, secrets) == value
    )


def redact_env(
    env: dict, secrets: Tuple[str, ...] = (), *, diagnostic: bool = False
) -> dict:
    """Only expose recognized runtime settings when diagnosing a deployment."""
    return {
        key: value if diagnostic and _visible_env(key, value, secrets) else _MASK
        for key, value in env.items()
    }


def _private_env_values(env: dict) -> Iterable[str]:
    for key, value in env.items():
        if not isinstance(value, str) or _visible_env(key, value):
            continue
        # Common switches and log levels should not become global replacement terms.
        if not _SECRET_ENV_KEY.search(key) and (
            value.isdecimal()
            or value.lower() in {"true", "false", "info", "debug", "error", "warning"}
        ):
            continue
        yield value


def collect_secrets(payload: Any, credentials: Iterable[str] = ()) -> Tuple[str, ...]:
    """Collect private environment values that can reappear in logs and arguments."""
    values = set(credentials)

    def visit(item):
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for key, child in item.items():
                if key == "env" and isinstance(child, dict):
                    values.update(_private_env_values(child))
                else:
                    visit(child)

    visit(payload)
    return tuple(sorted(values - {"", _MASK, "[redacted]"}, key=len, reverse=True))


def redact_config(
    value: Any, secrets: Tuple[str, ...] = (), *, diagnostic: bool = False
) -> Any:
    """Return a safe copy of a nested preview, keeping the executable input intact."""
    if isinstance(value, list):
        return [redact_config(item, secrets, diagnostic=diagnostic) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "env" and isinstance(item, dict):
                result[key] = redact_env(item, secrets, diagnostic=diagnostic)
            elif item and (key == "run_command" or _SECRET_FIELD.fullmatch(str(key))):
                result[key] = _MASK
            elif key == "backend_parameters" and isinstance(item, list):
                result[key] = redact_parameters(item, secrets)
            else:
                result[key] = redact_config(item, secrets, diagnostic=diagnostic)
        return result
    return redact_text(value, secrets) if isinstance(value, str) else value
