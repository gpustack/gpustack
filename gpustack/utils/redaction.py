"""Protect credentials in diagnostic text and configuration previews.

Apply these helpers to projected output, before clipping it for display.
"""

import json
import re
import shlex
from typing import Any, Dict, Iterable, List, Tuple
from urllib.parse import unquote_plus

from gpustack.utils.command import (
    TRUST_REMOTE_CODE_PARAMS,
    flatten_to_argv,
    is_model_path_operand,
    is_parameter_key,
)
from gpustack.utils.envs import (
    iter_url_credentials,
    redact_url_credentials,
    sanitize_env,
)

_MASK = "••••••"
_SECRET_KEY = (
    r"(?:[\w-]{1,64}[-_]pass|(?:[\w-]{1,64}[-_])?"
    r"(?:private[-_]?key|api[-_]?key|access[-_]?key(?:[-_]?id)?|secret[-_]?key"
    r"|service[-_]?key|database[-_]?key"
    r"|password|passwd|secret"
    r"|client[-_]?secret|access[-_]?token|secret[-_]?access[-_]?key"
    r"|credentials?|authorization|cookie|progress-auth|token|gpustack_session"
    r"|gpustack_oidc_state|gpustack_sso_login))"
)
_SHORT_SECRET_KEY = r"(?:key|auth|pass)"
_SECRET_FIELD = re.compile(_SECRET_KEY, re.I)
# Do not restart the flag match at every dash within a long run of dashes.
_SECRET_FLAG_PATTERN = (
    rf"(?<![\w-])--?(?:[\w.-]{{1,64}}\.)?(?:{_SECRET_KEY}|{_SHORT_SECRET_KEY})"
)
_JSON_SECRET_FIELD = re.compile(rf"(?:{_SECRET_KEY}|{_SHORT_SECRET_KEY})", re.I)
_PUBLIC_CONFIG_FIELDS = frozenset(
    {
        "bos_token",
        "cls_token",
        "decoder_start_token",
        "eos_token",
        "forced_bos_token",
        "forced_eos_token",
        "fusion_pass",
        "hf_hub_disable_implicit_token",
        "mask_token",
        "pad_token",
        "sep_token",
        "unk_token",
    }
)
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
_QUERY_FIELD = re.compile(
    r"""(?P<prefix>[?&](?P<key>[^=?&#"'<>\s]+)=)(?P<value>[^&#"<>\s]+)"""
)
_SIGNED_QUERY_NAMES = frozenset({"sig", "x-amz-signature", "x-goog-signature"})
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_JSON_FIELD = re.compile(r'("(?:\\.|[^"\\])*")\s*:')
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


def _is_credential_name(name: str) -> bool:
    field = _CAMEL_BOUNDARY.sub("_", name.rsplit(".", 1)[-1]).replace("-", "_").lower()
    field = field.removesuffix("_base64").removesuffix("_b64")
    return field not in _PUBLIC_CONFIG_FIELDS and bool(
        _JSON_SECRET_FIELD.fullmatch(field)
    )


def _contains_embedded_credential(value: str) -> bool:
    key, separator, _ = value.partition("=")
    return bool(
        _EMBEDDED_CREDENTIAL.search(value)
        or (separator and _is_credential_name(key.strip()))
    )


def _is_credential_query_field(field: re.Match[str], secrets: Tuple[str, ...]) -> bool:
    name = unquote_plus(field["key"])
    value = unquote_plus(field["value"])
    return (
        name.lower() in _SIGNED_QUERY_NAMES
        or _is_credential_env_name(name)
        or _contains_embedded_credential(value)
        or (
            value.lstrip().startswith(("{", "["))
            and _redact_json(value, secrets) != value
        )
        or redact_url_credentials(value) != value
        or _mask_known_values(value, secrets) != value
    )


def _redact_parameter_text(value: str, secrets: Tuple[str, ...]) -> str:
    # Userinfo can itself contain query-like delimiters.
    value = redact_url_credentials(value)
    start = 0
    parts = []
    for field in _QUERY_FIELD.finditer(value):
        preceding = value[start : field.start()]
        if _contains_embedded_credential(preceding):
            return _MASK
        masked = (
            _MASK
            if _is_credential_query_field(field, secrets)
            else redact_text(field["value"], secrets)
        )
        parts.extend(
            (
                redact_text(preceding, secrets),
                _mask_known_values(field["prefix"], secrets),
                masked,
            )
        )
        start = field.end()
    remainder = value[start:]
    if _contains_embedded_credential(remainder):
        return _MASK
    parts.append(redact_text(remainder, secrets))
    return "".join(parts)


def _is_json_credential_field(name: str) -> bool:
    field = name.rsplit(".", 1)[-1]
    return _is_credential_env_name(field) or field.upper().startswith("GPUSTACK_")


def _redact_malformed_json(value: str, secrets: Tuple[str, ...]) -> str:
    # Templates can contain valid field names before they produce valid JSON.
    for match in _JSON_FIELD.finditer(value):
        try:
            if _is_json_credential_field(json.loads(match[1])):
                return _MASK
        except ValueError:
            continue
    return _redact_parameter_text(value, secrets)


def _redact_json(value: str, secrets: Tuple[str, ...]) -> str:
    changed = False

    def redact_leaf(item):
        if isinstance(item, list):
            return [redact_leaf(child) for child in item]
        if isinstance(item, str):
            return _redact_parameter_value(item, secrets)
        # Objects are handled by read_object, from the bottom up.
        if secrets and (item is None or isinstance(item, (int, float))):
            scalar = json.dumps(item)
            if _mask_known_values(scalar, secrets) != scalar:
                return _MASK
        return item

    def read_object(pairs):
        nonlocal changed
        result = {}
        # Inspect duplicate values before the last key wins in the JSON object.
        for key, item in pairs:
            redacted_key = _redact_parameter_text(key, secrets)
            redacted = _MASK if _is_json_credential_field(key) else redact_leaf(item)
            changed |= redacted_key != key or redacted != item
            result[redacted_key] = redacted
        return result

    def read_number(number):
        nonlocal changed
        if _mask_known_values(number, secrets) != number:
            changed = True
            return _MASK
        return json.loads(number)

    try:
        number_hooks = (
            {"parse_int": read_number, "parse_float": read_number} if secrets else {}
        )
        parsed = json.loads(
            value,
            object_pairs_hook=read_object,
            **number_hooks,
        )
        redacted = redact_leaf(parsed)
        if changed or redacted != parsed:
            return json.dumps(redacted, ensure_ascii=False)
        if _mask_known_values(value, secrets) != value:
            return _MASK
    except RecursionError:
        return _MASK
    except ValueError:
        return _redact_malformed_json(value, secrets)
    return value


def _redact_parameter_value(value: str, secrets: Tuple[str, ...]) -> str:
    if value in secrets:
        return _MASK
    if value.lstrip().startswith(("{", "[")):
        return _redact_json(value, secrets)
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
    # Break literal adjacency to an embedded JSON fragment before shell quoting.
    return "".join(
        shlex.quote(part) for part in re.split(r"(?<=[=\s])(?=[{\[])", value)
    )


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


def deny_legacy_trust_remote_code(parameters: List[str]) -> List[str]:
    """Keep a denied trust setting disabled for older permissive readers."""
    try:
        rows = [flatten_to_argv([entry]) for entry in parameters]
    except ValueError:
        return parameters

    positions = [
        (row, index, token)
        for row, tokens in enumerate(rows)
        for index, token in enumerate(tokens)
    ]
    changed_rows = set()
    # Rewrite every occurrence for both first- and last-wins readers. Work
    # backwards so removing an operand leaves earlier token indices intact.
    for offset in reversed(range(len(positions))):
        row, index, token = positions[offset]
        key, sep, _ = token.partition("=")
        if (
            not is_parameter_key(token)
            or key.lstrip("-") not in TRUST_REMOTE_CODE_PARAMS
        ):
            continue
        rows[row][index] = f"{key}=false"
        changed_rows.add(row)
        if not sep and offset + 1 < len(positions):
            next_row, next_index, operand = positions[offset + 1]
            if (
                operand != "--"
                and not is_parameter_key(operand)
                and not is_model_path_operand(operand)
            ):
                rows[next_row].pop(next_index)
                changed_rows.add(next_row)

    result = []
    for row, entry in enumerate(parameters):
        if row in changed_rows:
            result.extend(_render_parameter_row(entry, rows[row]))
        else:
            result.append(entry)
    return result


def redact_parameters(
    parameters: List[str], secrets: Tuple[str, ...] = (), *, tokenized: bool = False
) -> List[str]:
    """Mask complete credential operands while preserving argv and row grouping."""
    result = []
    credential_option = False
    awaiting_credential = False
    for row in parameters:
        try:
            tokens = [row] if tokenized else flatten_to_argv([row])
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
                name = key.lstrip("-")
                sensitive = (
                    _is_json_credential_field(name)
                    if "." in name
                    else _is_named_credential(name)
                )
                credential_option = sensitive and not separator
                # Short names can be toggles on custom backends. Their positional
                # values are screened without swallowing an adjacent real flag.
                awaiting_credential = credential_option and name.rsplit(".", 1)[
                    -1
                ].lower() not in {"key", "auth", "pass"}
                token = _mask_known_values(key, secrets)
                if separator:
                    value = (
                        _MASK if sensitive else _redact_parameter_value(value, secrets)
                    )
                    token = f"{token}={value}"
            else:
                token = (
                    _MASK
                    if credential_option
                    else _redact_parameter_value(token, secrets)
                )
            redacted.append(token)

        if tokenized:
            result.extend(redacted)
        elif redacted == tokens:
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
_CREDENTIAL_HEADER_ENV = frozenset(
    {"OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS"}
)
_CREDENTIAL_ENV_SUFFIX = re.compile(
    r"(?:^|[_-])(?:auth(?:[_-]headers?)?|bearer)(?:[_-](?:base64|b64))?$", re.I
)
_AUTH_HEADER_ENV_SUFFIX = re.compile(r"(?:^|[_-])auth[_-]headers?$", re.I)
_AUTH_SCHEME = re.compile(r"^(?:bearer|basic)\s+(?=\S)", re.I)


def _is_named_credential(key: str) -> bool:
    return (
        key.upper() in _CREDENTIAL_HEADER_ENV
        or bool(_CREDENTIAL_ENV_SUFFIX.search(key))
        or _is_credential_name(key)
    )


def _is_credential_env_name(key: str) -> bool:
    if _is_named_credential(key):
        return True
    # Export also withholds internal settings and generic environment key
    # names. Only credential-like names should seed masks in other fields.
    name = key.lower()
    return (
        not name.startswith("gpustack_")
        and not name.endswith(("cache_key", "lookup_key"))
        and name not in _PUBLIC_CONFIG_FIELDS
        and key not in sanitize_env({key: ""})
    )


def _is_withheld_env_name(key: str) -> bool:
    return key not in sanitize_env({key: ""}) or _is_credential_env_name(key)


# Settings of a deployment that change how its engine performs. A report has to
# tell their values, which are a number or a switch.
_REPORTED_SETTINGS = frozenset(
    {
        "GPUSTACK_DISABLE_METRICS",
        "GPUSTACK_HOST_IPC",
        "GPUSTACK_MANUAL_DP",
        "GPUSTACK_MODEL_RAM_CLAIM",
        "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB",
        "GPUSTACK_MODEL_VRAM_CLAIM",
    }
)
# No setting needs more digits. A longer number may be a credential.
_PLAIN_SETTING = re.compile(
    r"\s*(?:[0-9]{1,18}(?:\.[0-9]{1,6})?|true|false|yes|no|on|off)\s*", re.I
)


def _is_reported_setting(key: str, value: str) -> bool:
    return key in _REPORTED_SETTINGS and bool(_PLAIN_SETTING.fullmatch(value))


_REDACTION_PLACEHOLDERS = frozenset({"", _MASK, "[redacted]", "***"})
_COMMON_ENV_VALUES = _REDACTION_PLACEHOLDERS | frozenset(
    {
        "0",
        "1",
        "auto",
        "none",
        "null",
        "true",
        "false",
        "yes",
        "no",
        "on",
        "off",
        "info",
        "debug",
        "error",
        "warning",
        "warn",
        "trace",
        "critical",
        "fatal",
    }
)


def _can_seed_env_secret(value: str, *, explicit: bool = False) -> bool:
    stripped = value.strip()
    return (
        bool(stripped)
        and (explicit or len(stripped) >= 4)
        and stripped.lower() not in _COMMON_ENV_VALUES
    )


def _is_common_env_value(value: str) -> bool:
    value = value.strip().lower()
    if value in _COMMON_ENV_VALUES:
        return True
    try:
        float(value)
    except ValueError:
        return False
    return True


def _header_values(value: str) -> Iterable[str]:
    for entry in re.split(r"[,\n]", value):
        parts = re.split(r"[:=]", entry, maxsplit=1)
        if len(parts) != 2:
            continue
        raw = parts[1].strip()
        decoded = unquote_plus(raw)
        if _is_named_credential(parts[0].strip()) or _AUTH_SCHEME.match(decoded):
            yield raw
            yield decoded
            yield _AUTH_SCHEME.sub("", decoded)


def _embedded_values(value: str, key: str = "") -> Iterable[str]:
    if value.lstrip().startswith(("{", "[")):
        try:
            # Keep duplicate fields and the original spelling of numeric secrets.
            parsed = json.loads(
                value, object_pairs_hook=tuple, parse_int=str, parse_float=str
            )
        except ValueError:
            pass
        else:
            yield from _structured_values(parsed, _is_credential_env_name(key), key)
            return

    yield from iter_url_credentials(value)
    for field in _QUERY_FIELD.finditer(value):
        name = unquote_plus(field["key"])
        decoded = unquote_plus(field["value"])
        yield from iter_url_credentials(decoded)
        if name.lower() in _SIGNED_QUERY_NAMES or _is_credential_env_name(name):
            yield field["value"]
            yield decoded
        if decoded.lstrip().startswith(("{", "[")):
            yield from _embedded_values(decoded)

    yield from _header_values(value)
    if scheme := _AUTH_SCHEME.match(value):
        yield value[scheme.end() :]


def _structured_values(item: Any, sensitive: bool, name: str = "") -> Iterable[str]:
    if isinstance(item, tuple):
        inherited = sensitive and not (
            name.upper() in _CREDENTIAL_HEADER_ENV
            or _AUTH_HEADER_ENV_SUFFIX.search(name)
        )
        for key, child in item:
            field = key.rsplit(".", 1)[-1]
            yield from _structured_values(
                child, inherited or _is_credential_env_name(field), field
            )
    elif isinstance(item, list):
        for child in item:
            yield from _structured_values(child, sensitive, name)
    elif isinstance(item, str):
        if sensitive:
            yield item
        yield from _embedded_values(item, name)


def credential_env_values(*envs: Dict[str, Any]) -> Tuple[str, ...]:
    """Find explicit credentials, including numeric values, for cross-field masking."""
    values = set()
    for env in envs:
        for key, value in env.items():
            if not isinstance(value, str):
                continue
            # Short passwords and tokens are matched at word boundaries. Generic
            # auth switches and opaque settings still need the length guard.
            explicit = _is_credential_name(key) and key.lower() not in {"auth", "key"}
            if _is_credential_env_name(key) and _can_seed_env_secret(
                value, explicit=explicit
            ):
                values.add(value)
            try:
                values.update(
                    filter(_can_seed_env_secret, _embedded_values(value, key))
                )
            except RecursionError:
                # Keep deeply nested settings opaque, as in _redact_json.
                if _can_seed_env_secret(value):
                    values.add(value)
    return tuple(sorted(values, key=len, reverse=True))


def _has_embedded_env_credential(value: str, secrets: Tuple[str, ...]) -> bool:
    if value.lstrip().startswith(("{", "[")):
        return _redact_json(value, secrets) != value
    value = redact_url_credentials(value)
    return any(
        _is_credential_query_field(field, secrets)
        for field in _QUERY_FIELD.finditer(value)
    ) or _contains_embedded_credential(_QUERY_FIELD.sub("", value))


def mask_env_values(
    env: Dict[str, Any], secrets: Tuple[str, ...] = ()
) -> Dict[str, str]:
    """
    Keep every variable name visible and mask the values that may be credentials.

    For records of what a process ran with, where the presence of a variable is
    the information and its value is only shown when it cannot be a secret.

    Args:
        env: Environment variables to protect.
        secrets: Additional known sensitive values from related settings.

    Returns:
        A copy with credential-like values replaced by a mask.
    """
    secrets = credential_env_values(env) + secrets
    return {
        key: (
            _MASK
            if not isinstance(value, str)
            # Every name the export sanitizer withholds (credential suffixes
            # such as `_PASS`, exporter headers, `GPUSTACK_*`), anything
            # naming a credential, and values carrying an embedded credential.
            or (_is_withheld_env_name(key) and not _is_reported_setting(key, value))
            or _has_embedded_env_credential(value, secrets)
            else redact_text(value, secrets)
        )
        for key, value in env.items()
    }


def _visible_env(key: str, value: Any, secrets: Tuple[str, ...] = ()) -> bool:
    return (
        (key in _DIAGNOSTIC_ENV_NAMES or key.startswith(_DIAGNOSTIC_ENV_PREFIXES))
        and not _is_withheld_env_name(key)
        and isinstance(value, str)
        and len(value) <= 200
        and (not value or value.isprintable())
        and not _has_embedded_env_credential(value, secrets)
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
        if not _can_seed_env_secret(value):
            continue
        # Filter common values inferred from opaque settings, where a value such
        # as a boolean is likely an operational switch.
        if not _is_credential_env_name(key) and _is_common_env_value(value):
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
                    values.update(credential_env_values(child))
                else:
                    visit(child)

    visit(payload)
    return tuple(sorted(values - _REDACTION_PLACEHOLDERS, key=len, reverse=True))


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
