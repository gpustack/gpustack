"""Protect credentials in diagnostic text and configuration previews.

Apply these helpers to projected output, before clipping it for display.
"""

import json
import re
import shlex
from typing import Any, Dict, Iterable, List, Tuple

from gpustack.utils.command import flatten_to_argv, is_parameter_key
from gpustack.utils.envs import redact_url_credentials, sanitize_env

_MASK = "••••••"
_SECRET_KEY = (
    r"(?:[\w-]{1,64}[-_]pass|(?:[\w-]{1,64}[-_])?"
    r"(?:private[-_]?key|api[-_]?key|access[-_]?key|secret[-_]?key|password|passwd|secret"
    r"|client[-_]?secret|access[-_]?token|secret[-_]?access[-_]?key"
    r"|credentials?|authorization|cookie|progress-auth|token|gpustack_session"
    r"|gpustack_oidc_state|gpustack_sso_login))"
)
_SHORT_SECRET_KEY = r"(?:key|auth|pass)"
_SECRET_FIELD = re.compile(_SECRET_KEY, re.I)
# A single dash inside a name such as --cache-key is not a flag boundary.
_SECRET_FLAG_PATTERN = (
    rf"(?:--|(?<!\w)-)(?:[\w.-]+\.)?(?:{_SECRET_KEY}|{_SHORT_SECRET_KEY})"
)
_SECRET_FLAG = re.compile(_SECRET_FLAG_PATTERN, re.I)
_JSON_SECRET_FIELD = re.compile(rf"(?:{_SECRET_KEY}|{_SHORT_SECRET_KEY})", re.I)
_CREDENTIAL = re.compile(
    rf"""(?ix)
    (?:(?P<key>\b{_SECRET_KEY}\b)["']?\s*[:=]|(?P<inline_flag>{_SECRET_FLAG_PATTERN})=)
        \s*(?:(?:bearer|basic)\s+)?
        (?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}}\]]+)
    | (?P<flag>{_SECRET_FLAG_PATTERN})[ \t]+(?:"[^"]*"|'[^']*'|[^\s,;]+)
    | (?P<scheme>\b(?:bearer|basic))\s+[^\s"',;]+
    | \bgpustack_[a-z0-9-]+_[a-z0-9_-]+
    | \b(?-i:hf_|sk-|gh[pousr]_|github_pat_|xox[baprs]-)[a-z0-9_-]+
    | \b(?:postgres(?:ql)?|mysql|opengauss|redis)(?:\+[\w-]+)?://[^\s"'<>]+
    | \b(?:\w+_)?env["']?\s*[:=]\s*\{{[^}}]*\}}
    """
)
_SECRET_QUERY = re.compile(
    rf"""([?&](?:{_SECRET_KEY}|{_SHORT_SECRET_KEY})=)[^&#"<>\s]+""", re.I
)
# Opaque values do not have a safe delimiter for the end of a credential.
_EMBEDDED_CREDENTIAL = re.compile(
    rf"""(?ix)(?:\b(?:{_SECRET_KEY}|key|auth)|(?<=["'?&])pass)(?:\\?["'])?\s*[:=]
    | {_SECRET_FLAG_PATTERN}[= \t]
    | \b(?:bearer|basic)[ \t]+\S+"""
)


def _masked_match(match: re.Match) -> str:
    if key := match["key"] or match["inline_flag"]:
        return f"{key}={_MASK}"
    if label := match["flag"] or match["scheme"]:
        return f"{label} {_MASK}"
    return "[redacted]"


def _mask_known_values(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if not secret:
            continue
        if len(secret) < 4:
            text = re.sub(rf"(?<!\w){re.escape(secret)}(?!\w)", _MASK, text)
        else:
            text = text.replace(secret, _MASK)
    return text


def redact_text(
    text: str,
    secrets: Iterable[str] = (),
    *,
    keep_keys: bool = True,
) -> str:
    """Mask known values and recognizable credentials without truncating the text."""
    text = _mask_known_values(text, secrets)
    text = redact_url_credentials(text)
    return _CREDENTIAL.sub(_masked_match if keep_keys else "[redacted]", text)


def _redact_parameter_text(value: str, secrets: Tuple[str, ...]) -> str:
    parts = _SECRET_QUERY.split(_mask_known_values(value, secrets))
    if any(_EMBEDDED_CREDENTIAL.search(text) for text in parts[::2]):
        return _MASK
    return "".join(
        redact_text(part) if index % 2 == 0 else part + _MASK
        for index, part in enumerate(parts)
    )


def _is_json_credential_field(name: str) -> bool:
    field = name.rsplit(".", 1)[-1]
    return bool(_JSON_SECRET_FIELD.fullmatch(field)) or field not in sanitize_env(
        {field: ""}
    )


def _has_json_credential(value: str) -> bool:
    if not value.lstrip().startswith(("{", "[")):
        return False

    has_credential = False

    def inspect_object(pairs):
        nonlocal has_credential
        # Inspect decoded keys before duplicate entries can be discarded.
        has_credential |= any(_is_json_credential_field(key) for key, _ in pairs)

    try:
        json.loads(value, object_pairs_hook=inspect_object)
    except ValueError:
        pass
    except RecursionError:
        return True
    return has_credential


def _redact_parameter_json(value: Any, secrets: Tuple[str, ...]) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                _MASK
                if _is_json_credential_field(key)
                else _redact_parameter_json(item, secrets)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_parameter_json(item, secrets) for item in value]
    if isinstance(value, str):
        return _redact_parameter_text(value, secrets)
    if secrets:
        scalar = json.dumps(value)
        if _mask_known_values(scalar, secrets) != scalar:
            return _MASK
    return value


def _redact_parameter_value(value: str, secrets: Tuple[str, ...]) -> str:
    if value in secrets:
        return _MASK
    if value.lstrip().startswith(("{", "[")):
        has_duplicates = False

        def read_object(pairs):
            nonlocal has_duplicates
            obj = dict(pairs)
            has_duplicates |= len(obj) != len(pairs)
            return obj

        try:
            parsed = json.loads(value, object_pairs_hook=read_object)
            redacted = _redact_parameter_json(parsed, secrets)
            if has_duplicates or redacted != parsed:
                return json.dumps(redacted, ensure_ascii=False)
            return value
        except RecursionError:
            return _MASK
        except ValueError:
            pass
    return _redact_parameter_text(value, secrets)


def _quote_parameter_value(value: str) -> str:
    # safe_split protects complete JSON segments before processing shell quotes.
    # Shell escaping an apostrophe inside a segment would alter its contents.
    if value == _MASK:
        return value
    if value.startswith(("{", "[")):
        try:
            json.loads(value)
            return value
        except (ValueError, RecursionError):
            pass
    return shlex.quote(value)


def _quote_parameter(token: str) -> str:
    key, separator, value = token.partition("=")
    if is_parameter_key(key):
        # Keep the leading dash visible so flatten_to_argv recognizes shell rows.
        flag = "-" + shlex.quote(key[1:])
        return f"{flag}={_quote_parameter_value(value)}" if separator else flag
    return _quote_parameter_value(token)


def _render_parameter_row(row: str, tokens: List[str]) -> List[str]:
    if not is_parameter_key(row.split(None, 1)[0]):
        return tokens

    # A shell row must start with an option when parsed again. A masked first
    # operand and any other leading literals become separate entries.
    for index, token in enumerate(tokens):
        if is_parameter_key(token):
            return tokens[:index] + [" ".join(map(_quote_parameter, tokens[index:]))]
    return tokens


def redact_parameters(
    parameters: List[str], secrets: Tuple[str, ...] = ()
) -> List[str]:
    """Mask complete credential operands while preserving argv and row grouping."""
    result = []
    credential_option = False
    awaiting_credential = False
    for row in parameters:
        try:
            tokens = flatten_to_argv([row])
        except ValueError:
            # A malformed shell row can hide a credential flag and its operands.
            result.append(_MASK)
            credential_option = True
            awaiting_credential = False
            continue
        redacted = []
        for token in tokens:
            key, separator, value = token.partition("=")
            if token == "--":
                # A wrapper can pass the remaining arguments to a child command.
                credential_option = False
                awaiting_credential = False
            elif awaiting_credential or (credential_option and token in secrets):
                token = _MASK
                awaiting_credential = False
            elif is_parameter_key(key) and not any(char.isspace() for char in key):
                credential_option = (
                    _is_json_credential_field(key)
                    if "." in key
                    else bool(_SECRET_FLAG.fullmatch(key))
                )
                awaiting_credential = credential_option and not separator
                token = _mask_known_values(key, secrets)
                if separator:
                    value = (
                        _MASK
                        if credential_option
                        else _redact_parameter_value(value, secrets)
                    )
                    token = f"{token}={value}"
            else:
                token = (
                    _MASK
                    if credential_option
                    else _redact_parameter_value(token, secrets)
                )
            redacted.append(token)

        if redacted == tokens:
            result.append(row)
        else:
            result.extend(_render_parameter_row(row, redacted))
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
    r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|BEARER|\APASS\Z",
    re.IGNORECASE,
)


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
            # naming a credential, and values carrying an embedded credential.
            or key not in sanitize_env({key: ""})
            or (key != "TOKENIZERS_PARALLELISM" and _SECRET_ENV_KEY.search(key))
            or _EMBEDDED_CREDENTIAL.search(value)
            or _has_json_credential(value)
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
        and not _has_json_credential(value)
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
