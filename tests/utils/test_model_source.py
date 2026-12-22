from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.schemas.models import Model, SourceEnum, SpeculativeConfig
from gpustack.utils.model_source import get_draft_model_source


def model(source, draft, **fields):
    return Model(
        name="m",
        source=source,
        cluster_id=1,
        speculative_config=SpeculativeConfig(
            enabled=True, algorithm="eagle3", draft_model=draft
        ),
        **fields,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "catalog_on_modelscope, source, field",
    [
        (False, SourceEnum.HUGGING_FACE, "huggingface_repo_id"),
        (True, SourceEnum.MODEL_SCOPE, "model_scope_model_id"),
    ],
)
async def test_a_local_models_draft_comes_from_the_catalogs_hub(
    catalog_on_modelscope, source, field
):
    with (
        patch(
            "gpustack.utils.model_source.get_catalog_draft_models",
            AsyncMock(return_value=[]),
        ),
        patch(
            "gpustack.utils.model_source.catalog_on_modelscope",
            AsyncMock(return_value=catalog_on_modelscope),
        ),
    ):
        draft = await get_draft_model_source(
            MagicMock(),
            model(SourceEnum.LOCAL_PATH, "org/Draft", local_path="/models/m"),
        )

    assert draft.source == source
    assert getattr(draft, field) == "org/Draft"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "draft_name, expected",
    [
        ("/models/draft", (SourceEnum.LOCAL_PATH, "local_path", "/models/draft")),
        (
            "org/Draft",
            (SourceEnum.MODEL_SCOPE, "model_scope_model_id", "org/Draft"),
        ),
    ],
)
async def test_a_draft_follows_a_hub_models_own_source(draft_name, expected):
    on_modelscope = AsyncMock(return_value=False)
    with (
        patch(
            "gpustack.utils.model_source.get_catalog_draft_models",
            AsyncMock(return_value=[]),
        ),
        patch("gpustack.utils.model_source.catalog_on_modelscope", on_modelscope),
    ):
        draft = await get_draft_model_source(
            MagicMock(),
            model(SourceEnum.MODEL_SCOPE, draft_name, model_scope_model_id="o/m"),
        )

    source, field, value = expected
    assert draft.source == source
    assert getattr(draft, field) == value
    # A hub model's own source decides; the catalog is not read for it.
    on_modelscope.assert_not_called()
