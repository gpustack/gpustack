"""Check portable disaggregation intent before publishing a deployment recipe."""

from math import isfinite
from typing import Optional

from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.recipes import (
    CONDUCTOR_ROLE,
    CPU_ROLES,
    RecipeDisaggregation,
    RecipeRole,
    RecipeVariant,
)
from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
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
            role.name == "encoder"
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
    ):
        raise ValueError("KV Conductor requires managed MindIE-Motor KV Event Routing.")


def _check_hardware(
    variant: RecipeVariant, pd: RecipeDisaggregation, filters: Optional[GPUFilters]
) -> None:
    supported = {v.lower() for v in (filters.vendor if filters else []) or []}
    vendor = variant.hardware.vendor if variant.hardware else pd.vendor
    if (vendor and supported and vendor.lower() not in supported) or (
        pd.vendor and vendor and vendor.lower() != pd.vendor.lower()
    ):
        raise ValueError(
            f"{variant.name}: accelerator vendor conflicts with {pd.mode}."
        )


def validate_recipe_disaggregation(variant: RecipeVariant) -> None:
    """Use the deployment catalog for topology, router and feature combinations.

    Version resolution, image availability and placement require the target cluster
    and remain part of deployment preview.
    """
    pd = variant.disaggregation
    if pd is None:
        return
    catalog = load_pd_mode_catalog()
    recipes = catalog.recipes.get(pd.mode)
    if pd.mode == "custom":
        raise ValueError(f"{variant.name}: recipes require a managed PD mode.")
    if not recipes:
        raise ValueError(f"{variant.name}: unknown PD mode {pd.mode}.")
    names = [r.name for r in pd.roles]
    engines = {"prefill", "decode"}
    if pd.topology == "epd":
        engines.add("encoder")
    if len(names) != len(set(names)) or set(names).difference(CPU_ROLES) != engines:
        encoder = "one encoder, " if pd.topology == "epd" else ""
        raise ValueError(
            f"{variant.name}: needs {encoder}one prefill and one decode role, "
            "and at most one router. Each role must be unique."
        )
    for role in pd.roles:
        _check_role(role, pd, variant.backend)
        if (
            role.extended_kv_cache
            and role.extended_kv_cache.enabled
            and not catalog.mode(pd.mode).in_process_cache_versions
        ):
            raise ValueError(f"{pd.mode} does not support in-process KV cache.")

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
