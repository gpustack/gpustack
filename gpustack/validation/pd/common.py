"""Resolve submitted PD fields without changing sparse-update semantics."""

from typing import Any, Mapping, Optional

from gpustack.schemas.models import (
    Model,
    ModelSpecBase,
    role_effective_model,
)
from gpustack.schemas.principals import _platform_principal_id
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.validation.scheduler import preserve_validation_preferences

OWNER_SCOPE_UNSET = object()


def pd_catalog_owner(
    model: ModelSpecBase, owner: Any, *, stored: Optional[Model] = None
) -> Optional[int]:
    """Resolve catalog scope while preserving an explicit Platform-only owner."""
    if stored is not None:
        return stored.owner_principal_id
    if owner is OWNER_SCOPE_UNSET:
        return getattr(model, "owner_principal_id", None)
    return owner


def saved_pd_role(pd_plan, name: str) -> Optional[PDResolvedRole]:
    """Read one resolved role from a confirmed plan or a stored revision."""
    roles = (
        pd_plan.get("roles")
        if isinstance(pd_plan, Mapping)
        else getattr(pd_plan, "roles", None)
    )
    resolved = (roles or {}).get(name)
    return PDResolvedRole.model_validate(resolved) if resolved is not None else None


def model_field(model: ModelSpecBase, stored: Optional[Model], name: str) -> Any:
    """Read a submitted field, falling back to storage only when omitted.

    Args:
        model: The submitted deployment specification.
        stored: The stored deployment supplying omitted fields.
        name: The field to read.

    Returns:
        The effective field value, including an explicitly submitted null.
    """
    if stored is not None and name not in model.model_fields_set:
        return getattr(stored, name, None)
    return getattr(model, name, None)


def effective_model_spec(
    model: ModelSpecBase, stored: Optional[Model]
) -> ModelSpecBase:
    """Build a read-only validation view without adding fields to the patch.

    Args:
        model: The submitted deployment specification.
        stored: The stored deployment supplying omitted update fields.

    Returns:
        The effective specification, retaining explicitly submitted nulls.
    """
    if stored is None:
        return model
    effective = model.model_copy(
        update={
            name: model_field(model, stored, name) for name in type(model).model_fields
        }
    )
    # Preserve omitted role controls before PD preview signing as well as at
    # persistence. Never mutate the request or the stored roles through a view.
    if effective.roles:
        effective.roles = [role.model_copy() for role in effective.roles]
    preserve_validation_preferences(effective, stored)
    return effective


def pairing_metadata_model(model: ModelSpecBase) -> ModelSpecBase:
    """Project metadata inputs without requiring a persisted deployment identity."""
    if not model.disaggregation:
        return model
    return validation_role_model(model, "prefill")


def validation_role_model(model: ModelSpecBase, role: str) -> ModelSpecBase:
    """Project a draft role using the same overrides as a scheduled instance."""
    return role_effective_model(
        model.model_copy(
            update={
                "name": getattr(model, "name", None) or "model-evaluation",
                "owner_principal_id": (
                    getattr(model, "owner_principal_id", None)
                    or _platform_principal_id()
                ),
            }
        ),
        role,
    )
