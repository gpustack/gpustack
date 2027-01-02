from unittest.mock import AsyncMock

import pytest

from gpustack.api.tenant import TenantContext
from gpustack.routes.recipes import list_recipe_hardware, list_recipe_variants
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vendor,hardware,expected",
    [
        (None, "H200", ["h200-a", "h200-b"]),
        (None, "K100_AI", ["k100"]),
        (None, "k100 ai", ["k100"]),
        ("hygon", "K100 AI", ["k100"]),
        ("nvidia", "K100 AI", []),
        (None, "nonexistent", []),
    ],
)
async def test_hardware_filter_matches_normalized_gpu_model_and_excludes_unspecified(
    monkeypatch, vendor, hardware, expected
):
    recipe = Recipe(
        name="org/Model",
        title="Model",
        variants=[
            dict(
                name="h200-a",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "h200", "label": "H200", "vendor": "nvidia"},
                origin={"source": "vllm-recipes"},
            ),
            dict(
                name="h200-b",
                backend="SGLang",
                repo_id="org/Model",
                hardware={"id": "h200", "label": "H200", "vendor": "nvidia"},
                origin={"source": "sgl-cookbook"},
            ),
            dict(
                name="k100",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "k100_ai", "label": "K100 AI", "vendor": "hygon"},
                origin={"source": "hygon-cookbook"},
            ),
            dict(
                name="any-hw",
                backend="vLLM",
                repo_id="org/Model",
                origin={"source": "custom"},
            ),
        ],
    )
    load = AsyncMock(return_value=recipes.RecipeIndex.build([recipe]))
    monkeypatch.setattr(recipes, "load_recipe_index", load)
    ctx = TenantContext(
        user=None, is_platform_admin=False, current_principal_id=7, org_role=None
    )
    page = await list_recipe_variants(
        None,
        ctx,
        RecipeVariantListParams(page=1, perPage=10),
        vendor=vendor,
        hardware=hardware,
    )
    load.assert_awaited_once_with(None, 7)
    assert [row.variant.name for row in page.items] == expected


@pytest.mark.asyncio
async def test_list_recipe_hardware_deduplicates_sorts_and_scopes_by_org(monkeypatch):
    recipe = Recipe(
        name="org/Model",
        title="Model",
        variants=[
            dict(
                name="h200-1",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "h200", "label": "H200", "vendor": "nvidia"},
                origin={"source": "vllm-recipes"},
            ),
            dict(
                name="h200-2",
                backend="SGLang",
                repo_id="org/Model",
                hardware={"id": "h200", "label": "H200", "vendor": "nvidia"},
                origin={"source": "sgl-cookbook"},
            ),
            dict(
                name="k100-1",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "k100_ai", "label": "K100 AI", "vendor": "hygon"},
                origin={"source": "hygon-cookbook"},
            ),
            dict(
                name="k100-2",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "k100_ai", "label": "K100 AI", "vendor": "hygon"},
                origin={"source": "hygon-cookbook"},
            ),
            dict(
                name="k100-custom",
                backend="vLLM",
                repo_id="org/Model",
                hardware={"id": "k100_ai", "label": "K100_AI", "vendor": "hygon"},
                origin={"source": "custom"},
            ),
            dict(
                name="any-hw",
                backend="vLLM",
                repo_id="org/Model",
                origin={"source": "custom"},
            ),
        ],
    )
    load = AsyncMock(return_value=recipes.RecipeIndex.build([recipe]))
    monkeypatch.setattr(recipes, "load_recipe_index", load)
    ctx = TenantContext(
        user=None, is_platform_admin=False, current_principal_id=9, org_role=None
    )

    all_hw = await list_recipe_hardware(None, ctx)
    load.assert_awaited_once_with(None, 9)
    assert [(item.label, item.vendor, item.count) for item in all_hw.items] == [
        ("K100 AI", "hygon", 3),
        ("H200", "nvidia", 2),
    ]

    hygon_hw = await list_recipe_hardware(None, ctx, vendor="hygon")
    assert [(item.label, item.vendor, item.count) for item in hygon_hw.items] == [
        ("K100 AI", "hygon", 3),
    ]
