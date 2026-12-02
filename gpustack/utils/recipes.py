"""Model identity helpers shared by the recipe importer and the server.

A recipe names the checkpoints it was written for, but a local directory or a
fine-tune carries no repository id. What every copy of a model does carry is its
``config.json``, and the fields that decide the architecture and the size of a
model are the same in all of them. ``model_fingerprint`` hashes those fields, so
the importer and the server compute the same key from the same config;
``quantization_key`` names how the weights are stored, which is what narrows a
recipe down to the variants written for the checkpoint in hand. A checkpoint
ModelSlim quantized for Ascend says so in ``quant_model_description.json``
beside a ``config.json`` that reads as unquantized, so that file is read too.
``external_repos`` finds the other repositories a recipe's parameters download,
which the server points at ModelScope where Hugging Face is out of reach.
"""

import hashlib
import json
import re
from typing import Any, Callable, Dict, Iterable, List, Optional

from gpustack.utils.command import is_parameter_key, safe_split

# The fields that decide a model's shape. A fine-tune keeps all of them, a
# different size of the same family changes at least one.
FINGERPRINT_FIELDS = (
    "hidden_size",
    "num_hidden_layers",
    "intermediate_size",
    "moe_intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
)

# Multimodal configs nest the language model under one of these.
_TEXT_CONFIG_KEYS = ("text_config", "llm_config", "language_config")

UNQUANTIZED = "none"

# Where ModelSlim, which quantizes checkpoints for Ascend, records the scheme;
# its ``config.json`` names none.
MODELSLIM_DESCRIPTION = "quant_model_description.json"
MODELSLIM = "modelslim"


def _text_config(config: Dict[str, Any]) -> Dict[str, Any]:
    for key in _TEXT_CONFIG_KEYS:
        nested = config.get(key)
        if isinstance(nested, dict):
            return nested
    return config


def model_fingerprint(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """A stable key for a model's architecture and size.

    Args:
        config: The model's ``config.json`` as a dict.

    Returns:
        A 16-character hex digest, or None when the config names no
        architecture or none of the size fields: a key built from the
        architecture alone would match every size of a family.
    """
    if not isinstance(config, dict):
        return None
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        return None

    text = _text_config(config)
    data: Dict[str, Any] = {
        "architectures": sorted(str(name) for name in architectures),
        "model_type": config.get("model_type"),
    }
    for field in FINGERPRINT_FIELDS:
        value = text.get(field, config.get(field))
        if value is not None:
            data[field] = value
    if len(data) <= 2:
        return None

    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _compressed_tensors_key(quantization: Dict[str, Any]) -> Optional[str]:
    for group in (quantization.get("config_groups") or {}).values():
        weights = group.get("weights") if isinstance(group, dict) else None
        if isinstance(weights, dict) and weights.get("num_bits"):
            return f"{weights.get('type') or 'int'}{weights['num_bits']}"
    return None


def _quantization_config(config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    quantization = config.get("quantization_config") or _text_config(config).get(
        "quantization_config"
    )
    return quantization if isinstance(quantization, dict) and quantization else None


def declares_quantization(config: Optional[Dict[str, Any]]) -> bool:
    """Whether ``config.json`` says how its weights are quantized. One that does
    not may still be ModelSlim's, told by its ``MODELSLIM_DESCRIPTION``."""
    return isinstance(config, dict) and _quantization_config(config) is not None


def quantization_key(
    config: Optional[Dict[str, Any]],
    description: Optional[Dict[str, Any]] = None,
) -> str:
    """How a checkpoint's weights are stored.

    ``quant_method`` alone is too coarse for two common methods: ModelOpt
    covers both FP8 and NVFP4, and compressed-tensors both INT4 and FP8, so
    those carry the algorithm or the weight type as a suffix.

    Args:
        config: The model's ``config.json`` as a dict.
        description: Its ``MODELSLIM_DESCRIPTION``, read where ``config``
            declares no quantization.

    Returns:
        ``"none"`` for an unquantized checkpoint, otherwise the method,
        e.g. ``"fp8"``, ``"modelopt:nvfp4"``, ``"compressed-tensors:int4"``,
        ``"modelslim:w8a8_dynamic"``.
    """
    if not isinstance(config, dict):
        return UNQUANTIZED
    quantization = _quantization_config(config)
    if quantization is None:
        scheme = (description or {}).get("model_quant_type")
        if isinstance(scheme, str) and scheme and scheme.upper() != "FLOAT":
            return f"{MODELSLIM}:{scheme.lower()}"
        return UNQUANTIZED

    method = str(quantization.get("quant_method") or "").lower()
    suffix = None
    if method == "modelopt":
        algo = quantization.get("quant_algo") or (
            quantization.get("quantization") or {}
        ).get("quant_algo")
        suffix = str(algo).lower() if algo else None
    elif method == "compressed-tensors":
        suffix = _compressed_tensors_key(quantization)
    elif method in ("awq", "gptq"):
        bits = quantization.get("bits") or quantization.get("w_bit")
        suffix = f"int{bits}" if bits else None

    if not method:
        return "unknown"
    return f"{method}:{suffix}" if suffix else method


# A JSON value naming another repository, as a speculative config does.
_JSON_MODEL = re.compile(r'"model"\s*:\s*"([A-Za-z0-9][\w.-]*/[\w.-]+)"')
# Flags whose value is another repository the engine downloads itself.
_MODEL_FLAGS = (
    "--speculative-draft-model-path",
    "--speculative-draft-model",
)
_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def _flag_name(name: str) -> str:
    """A flag as the engines read it: ``_`` in its name as ``-``, as vLLM
    takes it; a dotted key after it as written."""
    head, dot, keys = name.partition(".")
    return head.replace("_", "-") + dot + keys


def _joined(params: Iterable[str], recognized: Callable[[str], bool]) -> List[str]:
    """``params`` with each flag ``recognized`` accepts written as one
    ``--flag=value``, however a command line writes it: as two items, as one
    with a space between, or with ``_`` in its name. Other parameters stay
    as they are."""
    joined: List[str] = []
    pending: Optional[str] = None
    for param in params:
        param = str(param)
        tokens = [param]
        words = param.split(None, 1)
        # One already ``--flag=value`` keeps its value whole, spaces and all.
        if len(words) > 1 and "=" not in words[0] and recognized(_flag_name(words[0])):
            try:
                tokens = safe_split(param.strip())
            except ValueError:
                # An unclosed quote: left as written, for the engine to report.
                pass
        for token in tokens:
            if pending is not None and not is_parameter_key(token):
                joined.append(f"{pending}={token}")
                pending = None
                continue
            if pending is not None:
                # A flag with no value is the engine's to report.
                joined.append(pending)
                pending = None
            name, sep, value = token.partition("=")
            if not recognized(_flag_name(name)):
                joined.append(token)
            elif sep:
                joined.append(f"{_flag_name(name)}={value}")
            else:
                pending = _flag_name(name)
    if pending is not None:
        joined.append(pending)
    return joined


def external_repos(params: Iterable[str]) -> List[str]:
    """The repositories a recipe's parameters make the engine download at
    startup, besides the model it serves: a draft model, for one."""
    repos: List[str] = []
    for param in _joined(params, lambda name: name in _MODEL_FLAGS):
        name, _, value = str(param).partition("=")
        found = _JSON_MODEL.findall(param)
        if name in _MODEL_FLAGS and _REPO_ID.match(value):
            found.append(value)
        repos.extend(r for r in found if r not in repos)
    return repos
