"""Validate parameter and environment compatibility of a prefill/decode pair."""

import json

from typing import Any, List, Optional, Union, Mapping

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.inference_backend import is_built_in_backend_custom_version
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    Model,
    ModelCreate,
    ModelSpecBase,
    ModelUpdate,
    PDModeEnum,
    RoleNameEnum,
    RoleSpec,
    SpeculativeAlgorithmEnum,
    find_role,
    get_backend,
    get_backend_family,
    role_backend_field,
)
from gpustack.schemas.pd_modes import iter_placeholders
from gpustack.utils.command import find_last_parameter, flatten_to_argv
from gpustack.validation.scheduler import (
    EngineValidation,
    pair_validation,
    skip_legacy_pairing,
)
from gpustack.validation.pd.common import effective_model_spec, model_field
from gpustack.validation.pd.effective import argument_groups
from gpustack.validation.pd.environment import (
    environment_pairing_factors,
    modern_nixl_hma,
)
from gpustack.validation.pd.parameters import (
    DIFFER,
    UNDECIDABLE,
    PAIRING_MUST_MATCH,
    compare_max_model_len,
    compare_must_match,
    role_parameters,
)


def _validate_connector_json(parameters: List[str], role: str) -> None:
    """Validate JSON structure while leaving templated scalar values unresolved."""
    raw = find_last_parameter(parameters, ["kv-transfer-config", "kv_transfer_config"])
    if raw is None:
        return
    # Numeric launch placeholders may appear outside JSON strings.
    for placeholder in iter_placeholders(raw):
        raw = raw.replace(placeholder, "0")
    try:
        descriptor = json.loads(raw)
    except (TypeError, ValueError):
        descriptor = None
    if not isinstance(descriptor, dict):
        raise BadRequestException(
            message=f"--kv-transfer-config on role '{role}' must be a JSON object."
        )


def _toggle_enabled(toggle, parameters: List[str]) -> bool:
    """Where a role's parameters leave one boolean engine switch.

    Last spelling wins, matching argparse, so a role carrying both flags is
    read the way the engine would read it rather than the way the list happens
    to be ordered.
    """
    enabled = toggle.default_enabled
    for token in flatten_to_argv(parameters):
        name = token.split("=", 1)[0].replace("_", "-")
        if name == toggle.enable_flag:
            enabled = True
        elif name == toggle.disable_flag:
            enabled = False
    return enabled


def _mtp_enabled(model: ModelSpecBase, role: RoleSpec) -> Optional[bool]:
    """Read a managed vLLM role's MTP setting, leaving ambiguous launches unknown."""
    backend = get_backend(model, role)
    if backend != BackendEnum.VLLM or role_backend_field(
        role, "run_command", model.run_command
    ):
        return None
    if is_built_in_backend_custom_version(
        backend,
        role_backend_field(role, "backend_version", model.backend_version),
        role_backend_field(role, "image_name", model.image_name),
    ):
        return None

    argv = flatten_to_argv(role_parameters(role, model.backend_parameters))
    keys = {key for key, _ in argument_groups(argv, tokenized=True)}
    if {key.partition(".")[0] for key in keys} & {
        "--kv-transfer-config",
        "--hf-overrides",
        "--config",
    }:
        return None

    config = role.speculative_config or model.speculative_config
    structured = config.algorithm if config and config.enabled else None
    flags = ["speculative-config", "speculative_config"]
    has_object = "--speculative-config" in keys
    if any(key.startswith("--speculative-config.") for key in keys):
        # The worker emits the structured object before user CLI parameters.
        # How vLLM merges it with dotted overrides depends on the runtime.
        if has_object or structured is not None:
            return None
        method = find_last_parameter(
            argv, [f"{flag}.method" for flag in flags], tokenized=True
        )
    elif has_object:
        raw = find_last_parameter(argv, flags, tokenized=True)
        try:
            value = json.loads(raw) if raw is not None else None
        except ValueError:
            return None
        method = value.get("method") if isinstance(value, dict) else None
    elif structured is not None:
        method = structured
    else:
        # vLLM's worker emits no speculative arguments without an algorithm.
        return False

    if method in (
        SpeculativeAlgorithmEnum.MTP,
        "deepseek_mtp",
        "qwen3_next_mtp",
        "qwen3_5_mtp",
    ):
        return True
    if model.disaggregation.mode == PDModeEnum.VLLM_NIXL and method in (
        SpeculativeAlgorithmEnum.EAGLE3,
        SpeculativeAlgorithmEnum.NGRAM,
    ):
        return False
    return None


def one_sided_mtp_role(model: ModelSpecBase) -> Optional[str]:
    """Name the role using MTP only when both role settings are known."""
    if not model.disaggregation or model.disaggregation.mode not in (
        PDModeEnum.VLLM_NIXL,
        PDModeEnum.VLLM_MOONCAKE,
    ):
        return None
    prefill = find_role(model, RoleNameEnum.PREFILL)
    decode = find_role(model, RoleNameEnum.DECODE)
    if prefill is None or decode is None:
        return None
    left = _mtp_enabled(model, prefill)
    right = _mtp_enabled(model, decode)
    if left is None or right is None or left == right:
        return None
    return prefill.name if left else decode.name


def hybrid_mtp_error(model: ModelSpecBase, config) -> Optional[str]:
    from gpustack.utils.hybrid_attention import has_qwen3_gdn_state, is_hybrid_attention

    role = one_sided_mtp_role(model)
    if (
        role
        and is_hybrid_attention(config)
        and (
            model.disaggregation.mode == PDModeEnum.VLLM_NIXL
            or has_qwen3_gdn_state(config)
        )
    ):
        return (
            f"{model.disaggregation.mode} has MTP enabled only on {role}. "
            "For this hybrid model, the first KV transfer may fail if the roles "
            "use different cache layouts. Configure compatible MTP on both roles "
            "or disable it on both, unless your runtime supports this pairing."
        )
    return None


def _pairing_violation(validation: EngineValidation, message: str) -> None:
    if not validation.warn(message):
        raise BadRequestException(message=message)


def _check_pairing_toggles(
    backend,
    prefill_params,
    decode_params,
    *,
    validation: EngineValidation,
    resolve_hma: bool = False,
) -> None:
    """Refuse a pair whose two roles land a declared boolean switch differently.

    The switches are declared per backend in `pd-modes.yaml` under
    `pairing_toggles` rather than written here, for the same reason the
    value-carrying parameters live in `validation/pd/parameters.py`'s tables: which
    settings must match is a fact about the engine, and a fact kept in code is
    one nobody finds when adding the next engine.
    """
    from gpustack.server.pd.mode_catalog import get_pairing_toggles

    for toggle in get_pairing_toggles(backend):
        if resolve_hma and toggle.key == "hybrid_kv_cache_manager":
            # HMA-capable NIXL runtimes resolve this from flags, env and model shape.
            continue
        if _toggle_enabled(toggle, prefill_params) == _toggle_enabled(
            toggle, decode_params
        ):
            continue
        detail = toggle.description or f"the two roles disagree on {toggle.key}"
        _pairing_violation(
            validation,
            message=(
                f"prefill and decode disagree on {toggle.key}: {detail}. The "
                f"pair is then rejected on contact and the group never serves. "
                f"Note that a KV connector may set this on its own — the "
                f"divergence comes from one role carrying "
                f"{toggle.enable_flag} and the other not."
            ),
        )


def epd_image_input_supported(config: Optional[Any]) -> Optional[bool]:
    """Read explicit input modalities and known image architectures when available."""
    from gpustack.scheduler.model_registry import detect_model_type, is_multimodal_model

    if config is None:
        return None
    get = (
        config.get
        if isinstance(config, dict)
        else lambda key: getattr(config, key, None)
    )
    modalities = get("input_modalities")
    if isinstance(modalities, (list, tuple)) and modalities:
        return "image" in {
            value.lower() for value in modalities if isinstance(value, str)
        }
    if get("vision_config"):
        return True

    # The registry includes audio models in its broad multimodal set. A vision
    # architecture or a vision section in the source config supplies the image fact.
    architectures = get("architectures")
    if not isinstance(architectures, (list, tuple)):
        return None
    known = [name for name in architectures if isinstance(name, str)]
    image_markers = (
        "vl",
        "vision",
        "qwen3_5",
        "llava",
        "paligemma",
        "pixtral",
        "mllama",
        "idefics",
        "fuyu",
        "chameleon",
        "blip",
        "minicpmv",
    )
    if any(
        is_multimodal_model([name])
        and any(marker in name.lower() for marker in image_markers)
        for name in known
    ):
        return True
    if detect_model_type(known) in {
        CategoryEnum.SPEECH_TO_TEXT,
        CategoryEnum.TEXT_TO_SPEECH,
    }:
        return False
    if known and all(
        not is_multimodal_model([name])
        and detect_model_type([name]) == CategoryEnum.LLM
        for name in known
    ):
        return False
    return None


def _validate_epd_pair(field, roles, prefill, validation: EngineValidation) -> None:
    encoder = next((role for role in roles if role.name == RoleNameEnum.ENCODER), None)
    if encoder is None:
        return
    parent_version = field("backend_version")
    encoder_version = role_backend_field(encoder, "backend_version", parent_version)
    prefill_version = role_backend_field(prefill, "backend_version", parent_version)
    if encoder_version and prefill_version and encoder_version != prefill_version:
        mode = field("disaggregation").mode.value
        if mode.startswith("sglang-"):
            engine, connector = "SGLang", "encoder transfer"
        elif mode.startswith("vllm-"):
            engine, connector = "vLLM", "ECMooncake"
        else:
            engine, connector = "engine", "encoder transfer"
        _pairing_violation(
            validation,
            message=(
                f"Encoder and Prefill must run the same {engine} version for {connector}. "
                f"Received {encoder_version} and {prefill_version}."
            ),
        )


def validate_role_pairing(  # noqa: C901
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    stored: Optional[Model] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    pretrained_config: Optional[Any] = None,
    skip_compatibility: bool = False,
    stopping_only: bool = False,
    warnings: Optional[List[str]] = None,
    role: Optional[str] = None,
) -> None:
    """Reject provably incompatible parameter and environment configurations.

    Context lengths must agree even when the engine handshake accepts them.
    The engine and its connector check the parallel topology at startup or
    during KV transfer.
    Unknown effective values of pairing factors are reported through
    ``pairing_unverified``.

    Args:
        model_in: The submitted deployment specification.
        stored: The stored deployment supplying omitted update fields.
        pretrained_config: Source configuration for model-dependent rules.
        skip_compatibility: Limit legacy validation to connector configuration structure.
        stopping_only: Keep structural checks but skip engine compatibility on stop.
        warnings: Receives waived engine checks for the selected pair.
        role: Limit checks to pairs involving this scheduling member.
    """

    def field(name: str):
        return model_field(model_in, stored, name)

    roles = field("roles")
    disaggregation = field("disaggregation")
    if not roles or not disaggregation:
        return

    model_parameters = field("backend_parameters")
    prefill = next((r for r in roles if r.name == RoleNameEnum.PREFILL.value), None)
    decode = next((r for r in roles if r.name == RoleNameEnum.DECODE.value), None)
    if prefill is None or decode is None:
        return

    effective = effective_model_spec(model_in, stored)
    if (
        not stopping_only
        and role != RoleNameEnum.DECODE
        and disaggregation.topology == "epd"
        and disaggregation.mode.value.startswith(("vllm-", "sglang-"))
    ):
        validation = pair_validation(effective, "encoder", "prefill")
        _validate_epd_pair(field, roles, prefill, validation)
        if warnings is not None:
            warnings.extend(validation.warnings)

    if role == RoleNameEnum.ENCODER:
        return

    prefill_params = role_parameters(prefill, model_parameters)
    decode_params = role_parameters(decode, model_parameters)

    prefill_family = get_backend_family(effective, backend_families, prefill)
    decode_family = get_backend_family(effective, backend_families, decode)
    if prefill_family == BackendEnum.VLLM:
        _validate_connector_json(prefill_params, prefill.name)
    if decode_family == BackendEnum.VLLM:
        _validate_connector_json(decode_params, decode.name)

    if stopping_only or (skip_compatibility and skip_legacy_pairing(effective)):
        return

    verdict, prefill_len, decode_len = compare_max_model_len(
        prefill_params, decode_params
    )
    if verdict == DIFFER:
        raise BadRequestException(
            message=(
                f"prefill and decode declare different context lengths "
                f"({prefill_len} vs {decode_len}). No engine checks this: "
                f"the pair handshakes, transfers KV and answers short "
                f"prompts, and a prompt above "
                f"{min(prefill_len, decode_len)} tokens fails at decode "
                f"after prefill has already computed it. Give both roles "
                f"the same context length."
            )
        )

    validation = pair_validation(effective)
    if prefill_family == decode_family:
        _check_pairing_toggles(
            prefill_family,
            prefill_params,
            decode_params,
            validation=validation,
            resolve_hma=modern_nixl_hma(
                model_in, stored=stored, backend_families=backend_families
            ),
        )

    for label, names in PAIRING_MUST_MATCH.items():
        if compare_must_match(label, names, prefill_params, decode_params) != DIFFER:
            continue
        prefill_value = find_last_parameter(prefill_params, names)
        decode_value = find_last_parameter(decode_params, names)
        _pairing_violation(
            validation,
            message=(
                f"prefill and decode declare different {label} "
                f"('{prefill_value}' vs '{decode_value}'). The connector "
                f"rejects the pair on contact, so the group would never "
                f"serve; the roles must agree."
            ),
        )

    for factor in environment_pairing_factors(
        model_in,
        stored=stored,
        pretrained_config=pretrained_config,
        backend_families=backend_families,
    ):
        if factor.verdict == DIFFER:
            _pairing_violation(validation, factor.message)
    if warnings is not None:
        warnings.extend(validation.warnings)


def undecidable_factors(
    prefill,
    decode,
    model_parameters,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    model: Optional[Any] = None,
) -> List[str]:
    """The pairing factors where one side declared and the other went silent.

    These are the factors where GPUStack knows one side's value and cannot
    resolve the other's. Reporting them tells callers which comparisons
    require more information.

    Both sides silent is deliberately not on the list. Two roles taking the
    same default from the same engine on the same model agree whatever it
    resolves to, and marking them would put the badge on the ordinary way a
    group is deployed.
    """
    prefill_params = role_parameters(prefill, model_parameters)
    decode_params = role_parameters(decode, model_parameters)

    factors: List[str] = []
    if compare_max_model_len(prefill_params, decode_params)[0] == UNDECIDABLE:
        factors.append("context length")

    for label, names in PAIRING_MUST_MATCH.items():
        if (
            compare_must_match(label, names, prefill_params, decode_params)
            == UNDECIDABLE
        ):
            factors.append(label)

    if model is not None:
        for factor in environment_pairing_factors(
            model, backend_families=backend_families
        ):
            if factor.verdict == UNDECIDABLE and factor.label not in factors:
                factors.append(factor.label)

    return factors
