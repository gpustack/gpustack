from typing import Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelSource,
    SourceEnum,
    get_backend,
    require_backend_family,
)
from gpustack.server.catalog import catalog_on_modelscope, get_catalog_draft_models
from gpustack.utils.inference_backend import load_backend_definition


async def _engine_draft_hub(
    session: AsyncSession, model: Model, backend_family: Optional[str]
) -> SourceEnum:
    """Resolve the hub used by the engine for a repository passed via flags."""
    backend = get_backend(model)
    family = require_backend_family(backend, backend_family)
    key = f"{family.upper()}_USE_MODELSCOPE"
    env = model.env or {}
    # Bound PD plans already include version defaults and role suppressions.
    if (
        key not in env
        and not is_built_in_backend(backend)
        and not getattr(model, "_frozen_pd_mode", None)
    ):
        definition = await load_backend_definition(
            session, backend, getattr(model, "owner_principal_id", None), cached=True
        )
        if definition is not None:
            version = definition.resolve_target_version(model.backend_version)
            env = definition.get_backend_env(version)

    value = env.get(key, "").lower()
    if family == BackendEnum.SGLANG:
        use_modelscope = value in ("true", "1", "yes", "y", "on")
    else:
        use_modelscope = value.strip() in ("true", "1")
    return SourceEnum.MODEL_SCOPE if use_modelscope else SourceEnum.HUGGING_FACE


async def get_draft_model_source(
    session: AsyncSession,
    model: Model,
    *,
    draft_model_override: Optional[str] = None,
    backend_family: Optional[str] = None,
) -> Optional[ModelSource]:
    """
    Get the model source for the draft model.
    First check the catalog for the draft model.
    If not found, get the model source empirically to support custom draft models:
    a path is a local path, and a repository comes from the main model's hub, or
    for a main model from a local path, which has none, from the hub the catalog
    deploys from (ModelScope where Hugging Face is out of reach).

    A backend parameter overriding the deployment's draft goes straight to
    the engine, so it names a path or repository, not a catalog entry.
    """
    draft_model = draft_model_override
    if not draft_model:
        if model.speculative_config is None or not model.speculative_config.draft_model:
            return None
        draft_model = model.speculative_config.draft_model
        for entry in await get_catalog_draft_models(session):
            if entry.name == draft_model:
                return entry

    # If draft_model looks like a path, assume it's a local path.
    if draft_model.startswith("/"):
        return ModelSource(source=SourceEnum.LOCAL_PATH, local_path=draft_model)

    source = model.source
    if draft_model_override:
        source = await _engine_draft_hub(session, model, backend_family)
    elif source == SourceEnum.LOCAL_PATH:
        source = (
            SourceEnum.MODEL_SCOPE
            if await catalog_on_modelscope(session)
            else SourceEnum.HUGGING_FACE
        )

    if source == SourceEnum.HUGGING_FACE:
        return ModelSource(
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id=draft_model,
        )
    elif source == SourceEnum.MODEL_SCOPE:
        return ModelSource(
            source=SourceEnum.MODEL_SCOPE,
            model_scope_model_id=draft_model,
        )
    return None
