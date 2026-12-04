from typing import Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.models import Model, ModelSource, SourceEnum
from gpustack.server.catalog import catalog_on_modelscope, get_catalog_draft_models


async def get_draft_model_source(
    session: AsyncSession, model: Model
) -> Optional[ModelSource]:
    """
    Get the model source for the draft model.
    First check the catalog for the draft model.
    If not found, get the model source empirically to support custom draft models:
    a path is a local path, and a repository comes from the main model's hub, or
    for a main model from a local path, which has none, from the hub the catalog
    deploys from (ModelScope where Hugging Face is out of reach).
    """
    if model.speculative_config is None or not model.speculative_config.draft_model:
        return None

    draft_model = model.speculative_config.draft_model
    catalog_draft_models = await get_catalog_draft_models(session)
    for catalog_draft_model in catalog_draft_models:
        if catalog_draft_model.name == draft_model:
            return catalog_draft_model

    # If draft_model looks like a path, assume it's a local path.
    if draft_model.startswith("/"):
        return ModelSource(source=SourceEnum.LOCAL_PATH, local_path=draft_model)

    # Otherwise, assume it comes from the same source as the main model; a
    # local path has no hub, so the catalog's stands in for it.
    source = model.source
    if source == SourceEnum.LOCAL_PATH:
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
