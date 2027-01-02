"""Verify replica scale-down scoring reuses the caller's AsyncSession."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401
from gpustack.policies.scorers import placement_scorer as placement_scorer_mod
from gpustack.policies.scorers import status_scorer as status_scorer_mod
from gpustack.schemas.models import (
    AutoscalingPolicy,
    ComputedResourceClaim,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    PlacementStrategyEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import controllers
from gpustack.server.replicas import replica_drain_ops


async def _make_scale_down_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    table
                    for name, table in SQLModel.metadata.tables.items()
                    if name
                    in (
                        "models",
                        "model_instances",
                        "workers",
                        "cache_services",
                        "cache_service_instances",
                        "model_files",
                        "modelinstancemodelfilelink",
                        "modelinstancedraftmodelfilelink",
                        "model_route_targets",
                        "model_routes",
                        "principals",
                    )
                ],
            )
        )
    return engine


def _worker(worker_id: int, name: str) -> Worker:
    return Worker(
        id=worker_id,
        name=name,
        hostname=name,
        cluster_id=1,
        worker_uuid=f"uuid-{worker_id}",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        port=10150,
        metrics_port=10151,
        state=WorkerStateEnum.READY,
        status=WorkerStatus(
            memory=MemoryInfo(total=64 * 1024**3, used=0),
            gpu_devices=[
                GPUDeviceStatus(
                    vendor="NVIDIA",
                    type="cuda",
                    index=0,
                    name="A100",
                    memory=MemoryInfo(total=80 * 1024**3, used=0),
                )
            ],
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy",
    [PlacementStrategyEnum.SPREAD, PlacementStrategyEnum.BINPACK],
)
async def test_find_scale_down_candidates_reuses_caller_session(monkeypatch, strategy):
    engine = await _make_scale_down_engine()
    try:
        async with AsyncSession(engine, expire_on_commit=False) as caller_session:
            w1 = _worker(1, "w1")
            w2 = _worker(2, "w2")
            model = Model(
                id=1,
                name="m-scale",
                replicas=1,
                placement_strategy=strategy,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )
            i1 = ModelInstance(
                id=11,
                name="m-scale-1",
                model_id=1,
                model_name="m-scale",
                worker_id=1,
                gpu_indexes=[0],
                state=ModelInstanceStateEnum.RUNNING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                computed_resource_claim=ComputedResourceClaim(
                    ram=1024, vram={0: 10 * 1024**3}
                ),
            )
            i2 = ModelInstance(
                id=12,
                name="m-scale-2",
                model_id=1,
                model_name="m-scale",
                worker_id=2,
                gpu_indexes=[0],
                state=ModelInstanceStateEnum.PENDING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                computed_resource_claim=ComputedResourceClaim(
                    ram=1024, vram={0: 10 * 1024**3}
                ),
            )
            caller_session.add_all([w1, w2, model, i1, i2])
            await caller_session.commit()

            def forbid_extra_session():
                raise AssertionError(
                    "Nested async_session() must not be opened when caller passes session"
                )

            monkeypatch.setattr(controllers, "async_session", forbid_extra_session)
            monkeypatch.setattr(
                placement_scorer_mod, "async_session", forbid_extra_session
            )
            monkeypatch.setattr(
                status_scorer_mod, "async_session", forbid_extra_session
            )

            ranked = await controllers.find_scale_down_candidates(
                [i1, i2], model, session=caller_session
            )
            assert [c.model_instance.id for c in ranked] == [12, 11]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_find_scale_down_candidates_without_session_opens_single_session(
    monkeypatch,
):
    engine = await _make_scale_down_engine()
    opened_count = 0

    @asynccontextmanager
    async def counted_session():
        nonlocal opened_count
        opened_count += 1
        async with AsyncSession(engine, expire_on_commit=False) as s:
            yield s

    try:
        async with AsyncSession(engine, expire_on_commit=False) as setup_session:
            w1 = _worker(1, "w1")
            model = Model(
                id=1,
                name="m-standalone",
                replicas=1,
                placement_strategy=PlacementStrategyEnum.BINPACK,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )
            i1 = ModelInstance(
                id=21,
                name="m-standalone-1",
                model_id=1,
                model_name="m-standalone",
                worker_id=1,
                gpu_indexes=[0],
                state=ModelInstanceStateEnum.RUNNING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                computed_resource_claim=ComputedResourceClaim(
                    ram=1024, vram={0: 10 * 1024**3}
                ),
            )
            setup_session.add_all([w1, model, i1])
            await setup_session.commit()

        monkeypatch.setattr(controllers, "async_session", counted_session)
        monkeypatch.setattr(placement_scorer_mod, "async_session", counted_session)
        monkeypatch.setattr(status_scorer_mod, "async_session", counted_session)

        ranked = await controllers.find_scale_down_candidates([i1], model)
        assert len(ranked) == 1
        assert opened_count == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_scale_down_callers_forward_session_to_find_scale_down_candidates(
    monkeypatch,
):
    engine = await _make_scale_down_engine()
    captured_sessions = []

    async def capture_candidates(instances, model, **kwargs):
        captured_sessions.append(kwargs.get("session"))
        return [
            controllers.ModelInstanceScore(model_instance=inst, score=float(idx))
            for idx, inst in enumerate(instances)
        ]

    monkeypatch.setattr(controllers, "find_scale_down_candidates", capture_candidates)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as caller_session:
            role_model = Model(
                id=1,
                name="m-role",
                replicas=1,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                roles=[RoleSpec(name="prefill", replicas=1)],
            )
            inst_a = SimpleNamespace(
                id=1,
                name="p1",
                role="prefill",
                draining_since=None,
                update=AsyncMock(),
            )
            inst_b = SimpleNamespace(
                id=2,
                name="p2",
                role="prefill",
                draining_since=None,
                update=AsyncMock(),
            )
            monkeypatch.setattr(
                controllers, "_lock_replica_sync_intent", AsyncMock(return_value=True)
            )
            await controllers._scale_down_role(
                caller_session,
                role_model,
                SimpleNamespace(name="prefill", replicas=1),
                [inst_a, inst_b],
                [inst_a, inst_b],
            )
            assert captured_sessions[-1] is caller_session

            auto_model = Model(
                id=2,
                name="m-auto",
                replicas=1,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                autoscaling_policy=AutoscalingPolicy(min_replicas=1, max_replicas=4),
            )
            mi_a = ModelInstance(
                id=31,
                name="m-auto-1",
                model_id=2,
                model_name="m-auto",
                state=ModelInstanceStateEnum.PENDING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )
            mi_b = ModelInstance(
                id=32,
                name="m-auto-2",
                model_id=2,
                model_name="m-auto",
                state=ModelInstanceStateEnum.PENDING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )
            caller_session.add_all([auto_model, mi_a, mi_b])
            await caller_session.commit()

            await replica_drain_ops._drain_surplus_replicas(
                caller_session, auto_model, intent={}
            )
            assert captured_sessions[-1] is caller_session
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_find_scale_down_candidates_reraises_on_caller_session_error(monkeypatch):
    engine = await _make_scale_down_engine()
    try:
        async with AsyncSession(engine, expire_on_commit=False) as caller_session:
            model = Model(
                id=1,
                name="m-err",
                replicas=1,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )
            i1 = ModelInstance(
                id=41,
                name="m-err-1",
                model_id=1,
                model_name="m-err",
                worker_id=1,
                state=ModelInstanceStateEnum.RUNNING,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
            )

            async def boom(*_args, **_kwargs):
                raise RuntimeError("db failure on caller session")

            monkeypatch.setattr(controllers, "load_resource_view", boom)

            with pytest.raises(RuntimeError, match="db failure on caller session"):
                await controllers.find_scale_down_candidates(
                    [i1], model, session=caller_session
                )
    finally:
        await engine.dispose()
