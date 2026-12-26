"""``GET /v2/models?run_mode=`` and its watch-stream mirror."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.routes import models as routes
from gpustack.routes.model_common import (
    RunModeFilterEnum,
    ScalingModeFilterEnum,
    run_mode_stream_filter,
)
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ModelListParams,
    SourceEnum,
)
from gpustack.schemas.principals import PrincipalType

AUTO = AutoscalingPolicy(enabled=True, min_replicas=0, max_replicas=1)
ROWS = {
    "plain": (None, None),
    "auto": (AUTO, None),
    "pool-a": (AUTO, "pool-1"),
    "pool-b": (AUTO, "pool-2"),
}
STANDARD, POOL = RunModeFilterEnum.STANDARD, RunModeFilterEnum.POOL


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Model.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        for name, (policy, pool) in ROWS.items():
            s.add(
                Model(
                    name=name,
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/repo",
                    owner_principal_id=1,
                    autoscaling_policy=policy,
                    resource_pool_id=pool,
                )
            )
        await s.commit()
        opened = AsyncMock()
        opened.__aenter__.return_value = s
        monkeypatch.setattr(routes, "async_session", lambda: opened)
        yield s
    await engine.dispose()


def _ctx():
    return TenantContext(
        user=SimpleNamespace(id=9, kind=PrincipalType.USER, is_admin=True, name="u"),
        is_platform_admin=True,
        current_principal_id=1,
        org_role=None,
        accessible_cluster_ids=None,
    )


async def _list(run_mode, scaling_mode, **page):
    return await routes.get_models(
        _ctx(),
        ModelListParams(**page),
        state=None,
        categories=None,
        backend=None,
        scaling_mode=scaling_mode,
        run_mode=run_mode,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run_mode, scaling_mode, expected",
    [
        (None, None, set(ROWS)),
        (STANDARD, None, {"plain", "auto"}),
        (POOL, None, {"pool-a", "pool-b"}),
        (STANDARD, ScalingModeFilterEnum.AUTOSCALING, {"auto"}),
        (POOL, ScalingModeFilterEnum.AUTOSCALING, {"pool-a", "pool-b"}),
        # No pool deployment has a manual count: an empty list, not an error.
        (POOL, ScalingModeFilterEnum.MANUAL, set()),
        (POOL, ScalingModeFilterEnum.SCHEDULED, set()),
    ],
)
async def test_run_mode_combines_with_scaling_mode(
    session, run_mode, scaling_mode, expected
):
    result = await _list(run_mode, scaling_mode)
    assert {row.name for row in result.items} == expected
    assert result.pagination.total == len(expected)


@pytest.mark.asyncio
async def test_the_total_and_the_pages_count_matches_only(session):
    result = await _list(POOL, None, page=2, perPage=1)
    assert len(result.items) == 1
    assert (result.pagination.total, result.pagination.totalPage) == (2, 2)


@pytest.mark.parametrize("mode", [None, STANDARD, POOL])
def test_the_stream_admits_what_the_list_does(mode):
    streamed = {
        name
        for name, (_, pool) in ROWS.items()
        if run_mode_stream_filter(SimpleNamespace(resource_pool_id=pool), mode)
    }
    assert streamed == {
        name
        for name, (_, pool) in ROWS.items()
        if mode is None or (pool is not None) == (mode == POOL)
    }
    assert run_mode_stream_filter(SimpleNamespace(id=1), mode)
