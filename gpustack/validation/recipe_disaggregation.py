"""Check portable disaggregation intent before publishing a deployment recipe."""

from math import isfinite
from typing import Optional, Set

from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.models import BackendEnum, canonical_builtin_backend_name
from gpustack.schemas.recipes import (
    CONDUCTOR_ROLE,
    CPU_ROLES,
    ENCODER_ROLE,
    RecipeDisaggregation,
    RecipeDocument,
    RecipeRole,
    RecipeVariant,
)
from gpustack.server.pd.mode_catalog import PDModeCatalogError, load_pd_mode_catalog
from gpustack.utils.recipes import encoder_parameters


def _check_role(role: RecipeRole, pd: RecipeDisaggregation, backend: str) -> None:
    if role.extended_kv_cache and role.name not in ("prefill", "decode"):
        raise ValueError("Only Prefill and Decode accept local KV cache settings.")
    if role.name not in CPU_ROLES:
        if role.resources is not None:
            raise ValueError("Only CPU services accept resource requests.")
        if role.backend and role.backend != backend:
            raise ValueError(f"{role.name} must use the recipe backend.")
        if (
            role.name == ENCODER_ROLE
            and encoder_parameters(role.backend_parameters) != role.backend_parameters
        ):
            raise ValueError("Encoder does not accept speculative decoding.")
        return

    if role.replicas != 1 or role.worker_count != 1 or role.gpu_count != 1:
        raise ValueError(f"{role.name} runs one replica without accelerator placement.")
    if role.resources and any(
        n is not None and (not isfinite(n) or n <= 0)
        for n in (role.resources.cpu, role.resources.memory)
    ):
        raise ValueError(f"{role.name} resource requests must be positive.")
    if role.name == CONDUCTOR_ROLE and not (
        pd.mode == "vllm-ascend-mooncake"
        and pd.topology == "pd"
        and pd.router
        and pd.router.backend == "MindIE-Motor"
        and "kv_event_routing" in pd.features
        and not role.backend
        and not role.backend_version
        and not role.image_name
        and not role.run_command
    ):
        raise ValueError("KV Conductor requires managed MindIE-Motor KV Event Routing.")


def _vendors(filters: Optional[GPUFilters]) -> Set[str]:
    return {v.lower() for v in filters.vendor or []} if filters else set()


def _check_hardware(
    variant: RecipeVariant, pd: RecipeDisaggregation, filters: Optional[GPUFilters]
) -> None:
    # Every specified constraint must admit the same vendor. An empty filter
    # leaves the selection to the other constraints and the target cluster.
    constraints = [_vendors(filters), _vendors(variant.gpu_filters)]
    if variant.hardware:
        constraints.append({variant.hardware.vendor.lower()})
    if pd.vendor:
        constraints.append({pd.vendor.lower()})
    declared = [vendors for vendors in constraints if vendors]
    if declared and not set.intersection(*declared):
        raise ValueError(
            f"{variant.name}: accelerator vendor conflicts with {pd.mode}."
        )


def validate_custom_backend(variant: RecipeVariant) -> None:
    """Require explicit image and run command when authoring a Custom backend variant."""
    if canonical_builtin_backend_name(variant.backend) != BackendEnum.CUSTOM.value:
        return
    image_name = (variant.deployment.get("image_name") or "").strip()
    run_command = (variant.deployment.get("run_command") or "").strip()
    if not image_name:
        raise ValueError(
            f"{variant.name}: Custom backend requires image_name in deployment."
        )
    if not run_command:
        raise ValueError(
            f"{variant.name}: Custom backend requires run_command in deployment."
        )


def validate_recipe_document(
    data: dict, *, strict_custom_backend: bool = True
) -> RecipeDocument:
    """Check a document against the local deployment catalog before publication."""
    document = RecipeDocument.model_validate(data)
    for recipe in document.recipes:
        for variant in recipe.variants:
            if strict_custom_backend:
                validate_custom_backend(variant)
            validate_recipe_disaggregation(variant)
    return document


def validate_recipe_disaggregation(variant: RecipeVariant) -> None:
    """Use the deployment catalog for topology, router and feature combinations.

    Version resolution, image availability and placement require the target cluster
    and remain part of deployment preview.
    """
    pd = variant.disaggregation
    if pd is None:
        return
    try:
        catalog = load_pd_mode_catalog()
    except PDModeCatalogError as exc:
        raise ValueError("The PD mode catalog is unavailable.") from exc
    recipes = catalog.recipes.get(pd.mode)
    if pd.mode == "custom":
        raise ValueError(f"{variant.name}: recipes require a managed PD mode.")
    if not recipes:
        raise ValueError(f"{variant.name}: unknown PD mode {pd.mode}.")
    names = [r.name for r in pd.roles]
    engines = {"prefill", "decode"}
    if pd.topology == "epd":
        engines.add(ENCODER_ROLE)
    if len(names) != len(set(names)) or set(names).difference(CPU_ROLES) != engines:
        encoder = "one encoder, " if pd.topology == "epd" else ""
        raise ValueError(
            f"{variant.name}: needs {encoder}one prefill and one decode role, "
            "and at most one router. Each role must be unique."
        )
    for role in pd.roles:
        _check_role(role, pd, variant.backend)

    router = pd.router.backend if pd.router else None
    selected = next(
        (
            r
            for r in recipes
            if r.topology == pd.topology
            and (r.router == router if router else r.default)
        ),
        None,
    )
    if not selected or (
        selected.mode_spec.backends
        and variant.backend not in selected.mode_spec.backends
    ):
        raise ValueError(
            f"{variant.name}: unsupported backend, topology or router for {pd.mode}."
        )
    _check_hardware(variant, pd, selected.mode_spec.gpu_filters)
    if len(set(pd.features)) != len(pd.features) or not set(pd.features).issubset(
        selected.features
    ):
        raise ValueError(
            f"{variant.name}: unsupported or duplicate disaggregation feature."
        )
    if pd.kv_load_failure_policy == "recompute" and not any(
        "kv_load_failure_policy" in (role.connector or {})
        for role in selected.mode_spec.roles.values()
    ):
        raise ValueError(f"{variant.name}: this mode cannot recompute failed KV loads.")
