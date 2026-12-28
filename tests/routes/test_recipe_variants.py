from unittest.mock import AsyncMock

import pytest

from gpustack.api.tenant import TenantContext
from gpustack.routes.recipes import list_recipe_variants
from gpustack.schemas.recipes import Recipe, RecipeVariantListParams
from gpustack.server import recipes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,origin,expected",
    [
        ("vllm", None, ["vllm-recipes", "vllm-omni"]),
        ("vllm", "vllm-omni", ["vllm-omni"]),
        ("sglang", "vllm-omni", []),
    ],
)
async def test_source_and_origin_filter_the_viewing_org_before_pagination(
    monkeypatch, source, origin, expected
):
    recipe = Recipe(
        name="org/Model",
        title="Model",
        variants=[
            dict(name=key, backend="vLLM", repo_id="org/Model", origin={"source": key})
            for key in ("vllm-recipes", "vllm-omni")
        ],
    )
    load = AsyncMock(return_value=recipes.RecipeIndex.build([recipe]))
    monkeypatch.setattr(recipes, "load_recipe_index", load)
    ctx = TenantContext(
        user=None, is_platform_admin=False, current_principal_id=42, org_role=None
    )
    page = await list_recipe_variants(
        None,
        ctx,
        RecipeVariantListParams(page=1, perPage=1),
        source=source,
        origin=origin,
    )
    load.assert_awaited_once_with(None, 42)
    assert page.pagination.total == len(expected)
    assert [row.variant.origin.source for row in page.items] == expected[:1]
