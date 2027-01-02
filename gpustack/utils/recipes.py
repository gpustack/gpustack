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
``split_speculative`` takes the speculative decoding a recipe's parameters set
out of them, as a deployment's ``speculative_config``.
"""

import hashlib
import json
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from gpustack.utils.command import is_parameter_key, safe_split

MAINTAINED_RECIPE_SOURCE = "gpustack-recipes"

# Match only known quantization suffixes. A release or task suffix after a
# precision marker can identify different weights and must not be stripped.
_QUANTIZED_SUFFIX = re.compile(
    r"-(?:(?:quark|channel|block|mixed)-)?(?:nvfp4|mxfp[48]|fp[48]|int[48]|bf16|fp16|"
    r"awq|gptq|w[48]a(?:4|8|16)(?:c8)?|qat-(?:mobile|w4a16)-ct)"
    r"(?:-(?:dynamic|block|channel|attn|v2(?:_\d+)?|mtp|mxfp|mxfp[48]|fp8|bf16|"
    r"int[48]|w[48]a(?:4|8|16)|moefp4|lmhead|quarot|gguf))*$",
    re.IGNORECASE,
)


def model_stem(repo_id: str) -> str:
    """The checkpoint name without its quantization, keeping release and task."""
    return _QUANTIZED_SUFFIX.sub("", repo_id.split("/")[-1]).lower()


def checkpoint_aliases(mirrors: Dict[str, str]) -> Dict[str, str]:
    """Map unambiguous mirrors back to their original spelling on Hugging Face.

    A native ModelScope entry may also map to itself in the same document.
    """
    originals = {}
    for hf, ms in mirrors.items():
        if hf.lower() != ms.lower():
            originals.setdefault(ms.lower(), {})[hf.lower()] = hf
    return {
        ms: next(iter(names.values()))
        for ms, names in originals.items()
        if len(names) == 1
    }


def quantization_bases(repos: Iterable[str], mirrors: Dict[str, str]) -> Dict[str, str]:
    """Infer only unambiguous quantizations within a single upstream document.

    Mirrors can be listed alongside their originals. Count the pair once, but
    never infer identity from architecture, precision or a shared display name.
    """
    aliases = checkpoint_aliases(mirrors)
    names = {}
    originals = {}
    for repo in repos:
        if repo.startswith("/"):
            continue
        original = aliases.get(repo.lower(), repo)
        originals[repo] = original
        name = original.split("/")[-1].lower()
        names.setdefault(name, {})[original.lower()] = original
    bases = {}
    for repo, original in originals.items():
        stem = model_stem(original)
        if stem == original.split("/")[-1].lower():
            continue
        candidates = names.get(stem) or names.get(stem + "-bf16", {})
        if len(candidates) == 1 and original.lower() not in candidates:
            bases[repo] = next(iter(candidates.values()))
    return bases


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
_VLLM_SPECULATIVE = "--speculative-config"
_MODEL_FLAGS = (
    _VLLM_SPECULATIVE + ".model",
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
            if pending is not None and not is_parameter_key(token.lstrip()):
                joined.append(f"{pending}={token}")
                pending = None
                continue
            if pending is not None:
                # A flag with no value is the engine's to report.
                joined.append(pending)
                pending = None
            name, sep, value = token.partition("=")
            flag = _flag_name(name.lstrip())
            if not recognized(flag):
                joined.append(token)
            elif sep:
                joined.append(f"{flag}={value}")
            else:
                pending = flag
    if pending is not None:
        joined.append(pending)
    return joined


def encoder_parameters(params: List[str]) -> List[str]:
    """Keep shared engine settings but omit P/D-only speculative options."""
    joined = _joined(params, lambda key: key.startswith("--speculative-"))
    return [
        arg
        for arg in joined
        if not arg.lstrip().startswith(("--speculative-", "--speculative_"))
    ]


def external_repo_parameters(params: Iterable[str]) -> Iterable[Tuple[str, List[str]]]:
    """Pair each argument with the repositories it downloads. Join split
    flags so discovery and rewriting see the same repository ids."""
    for param in _joined(params, lambda name: name in _MODEL_FLAGS):
        name, _, value = param.partition("=")
        found = _JSON_MODEL.findall(param)
        if name == _VLLM_SPECULATIVE + ".model":
            value = _flag_value(value)
        if name in _MODEL_FLAGS and isinstance(value, str) and names_repo(value):
            found.append(value)
        yield param, found


def external_repos(params: Iterable[str]) -> List[str]:
    """The repositories a recipe's parameters make the engine download at
    startup, besides the model it serves: a draft model, for one."""
    repos: List[str] = []
    for _, found in external_repo_parameters(params):
        repos.extend(r for r in found if r not in repos)
    return repos


# vLLM's speculative config keys GPUStack's speculative_config has fields for.
_VLLM_SPECULATIVE_FIELDS = {
    "method": "algorithm",
    "num_speculative_tokens": "num_draft_tokens",
    "model": "draft_model",
    "prompt_lookup_min": "ngram_min_match_length",
    "prompt_lookup_max": "ngram_max_match_length",
}
# SGLang's flags GPUStack's speculative_config has fields for; its tuning,
# such as --speculative-num-steps, stays among the parameters.
_SGLANG_SPECULATIVE = {
    "--speculative-algorithm": "algorithm",
    "--speculative-draft-model-path": "draft_model",
    "--speculative-draft-model": "draft_model",
    "--speculative-num-draft-tokens": "num_draft_tokens",
    "--speculative-ngram-min-match-window-size": "ngram_min_match_length",
    "--speculative-ngram-max-match-window-size": "ngram_max_match_length",
}
SPECULATIVE_ALGORITHM_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_SPECULATIVE_COUNTS = (
    "num_draft_tokens",
    "ngram_min_match_length",
    "ngram_max_match_length",
)


def _flag_value(value: str) -> Any:
    """A ``--speculative-config.<key>=`` value as the JSON form would hold it."""
    try:
        return json.loads(value)
    except ValueError:
        return value


def _flag_text(value: Any) -> str:
    """A value as ``--speculative-config.<key>=`` writes it: a string as it
    is, unless it would read back as another JSON value."""
    if isinstance(value, str) and _flag_value(value) == value:
        return value
    return json.dumps(value, separators=(",", ":"))


def _vllm_speculative(params: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    rest: List[str] = []
    config: Dict[str, Any] = {}
    position: Optional[int] = None
    flags = _joined(
        params,
        lambda name: name == _VLLM_SPECULATIVE
        or name.startswith(_VLLM_SPECULATIVE + "."),
    )
    for param in flags:
        name, _, value = str(param).partition("=")
        if name == _VLLM_SPECULATIVE:
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError(value)
            config.update(parsed)
        elif name.startswith(_VLLM_SPECULATIVE + "."):
            config[name[len(_VLLM_SPECULATIVE) + 1 :]] = _flag_value(value)
        else:
            rest.append(param)
            continue
        position = len(rest) if position is None else position
    spec: Dict[str, Any] = {}
    options: List[str] = []
    for key, value in config.items():
        if key in _VLLM_SPECULATIVE_FIELDS:
            spec[_VLLM_SPECULATIVE_FIELDS[key]] = value
        else:
            options.append(f"{_VLLM_SPECULATIVE}.{key}={_flag_text(value)}")
    if position is not None:
        rest[position:position] = options
    return rest, spec


def _valid_draft_model(draft: Any) -> bool:
    return draft is None or (
        isinstance(draft, str)
        and bool(draft)
        and "$" not in draft
        and "/path/to" not in draft
    )


def vllm_draft_model_override(
    params: List[str], *, method: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """Return whether to override the configured draft and which model to load.

    Prompt lookup uses the target model even if a draft name is retained.
    Otherwise an explicit null clears the draft and an absent key inherits it.
    """
    try:
        _, spec = _vllm_speculative(params)
    except ValueError:
        spec = {}
    method = spec.get("algorithm", method)
    draft = spec.get("draft_model")
    if method in ("ngram", "[ngram]", "ngram_gpu") or (
        method is None and draft in ("ngram", "[ngram]")
    ):
        return True, None
    if not _valid_draft_model(draft):
        return False, None
    return "draft_model" in spec, draft


def _sglang_speculative(params: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    rest: List[str] = []
    spec: Dict[str, Any] = {}
    for param in _joined(params, lambda name: name in _SGLANG_SPECULATIVE):
        name, _, value = str(param).partition("=")
        if name in _SGLANG_SPECULATIVE and value:
            spec[_SGLANG_SPECULATIVE[name]] = value
        else:
            rest.append(param)
    if "algorithm" not in spec:
        return params, {}
    # SGLang runs MTP as EAGLE on the model's own draft heads.
    if spec["algorithm"].upper() == "EAGLE" and "draft_model" not in spec:
        spec["algorithm"] = "mtp"
    return rest, spec


def split_speculative(
    backend: str, params: List[str]
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """``params`` without the speculative decoding they set, and that as a
    deployment's ``speculative_config``.

    vLLM's ``--speculative-config``, as JSON or as ``.<key>=`` flags, gives
    its method, token count, draft model and n-gram bounds the config's own
    fields; its other keys stay among the parameters as ``.<key>=`` flags,
    which the worker merges back in. SGLang's algorithm, draft model and
    draft token count are taken; its tuning stays among the parameters. ``params``
    are returned as they are, with None, where they set none, or set it in a
    way the config cannot hold: a draft model that is a placeholder, or a
    config that is not JSON.
    """
    try:
        if backend == "vLLM":
            rest, spec = _vllm_speculative(params)
        elif backend == "SGLang":
            rest, spec = _sglang_speculative(params)
        else:
            return params, None
    except ValueError:
        return params, None
    # Neither names what to run: the config would write nothing of its own.
    if "algorithm" not in spec and "draft_model" not in spec:
        return params, None
    if not _valid_draft_model(spec.get("draft_model")):
        return params, None
    for field in _SPECULATIVE_COUNTS:
        if field in spec:
            try:
                spec[field] = int(spec[field])
            except (TypeError, ValueError):
                return params, None
    if "algorithm" in spec:
        # Preserve the raw parameters if SpeculativeConfig cannot represent them.
        if not isinstance(spec["algorithm"], str):
            return params, None
        algorithm = spec["algorithm"].lower()
        if not SPECULATIVE_ALGORITHM_PATTERN.fullmatch(algorithm):
            return params, None
        spec["algorithm"] = algorithm
    return rest, {"enabled": True, **spec}


def names_repo(value: str) -> bool:
    """Whether ``value`` is a hub repository id, e.g. a draft model's."""
    return bool(_REPO_ID.match(value))
