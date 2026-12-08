"""Docker GPU allocation and retirement with an in-memory database."""

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.docker_slice import slice_candidate
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas import Model, ModelInstance, Worker
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DockerGPUSlice,
    DistributedServers,
    GPUSelector,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceStopReport,
    SourceEnum,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.stmt import worker_after_create_view_stmt_sqlite
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    SystemReserved,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.model_instance_workers import (
    model_instance_legacy_stop,
    model_instance_workloads_stopped,
)

GIB = 1024**3


@pytest_asyncio.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(
                SQLModel.metadata.create_all,
                tables=[
                    t
                    for t in SQLModel.metadata.tables.values()
                    if t is not GPUDevice.__table__
                ],
            )
            await connection.execute(text(worker_after_create_view_stmt_sqlite))
        yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    finally:
        await engine.dispose()


async def _seed_competing_models(sessions, policies):
    async with sessions() as session:
        org = Principal(name="test-org", kind=PrincipalType.ORG)
        system = Principal(name="test-worker", kind=PrincipalType.SYSTEM)
        session.add_all([org, system])
        await session.flush()
        cluster = Cluster(
            name="test-cluster",
            provider=ClusterProvider.Docker,
            owner_principal_id=org.id,
        )
        session.add(cluster)
        await session.flush()
        worker = Worker(
            name="test-worker",
            hostname="test-worker",
            ip="127.0.0.1",
            ifname="lo",
            port=10150,
            worker_uuid=str(uuid4()),
            cluster_id=cluster.id,
            owner_principal_id=org.id,
            system_principal_id=system.id,
            state=WorkerStateEnum.READY,
            heartbeat_time=datetime.now(timezone.utc),
            status=WorkerStatus(
                docker_daemon_id="original-engine",
                memory=MemoryInfo(total=64 * GIB),
                gpu_devices=[
                    GPUDeviceStatus(
                        name="NVIDIA RTX 4090",
                        type="cuda",
                        index=0,
                        uuid=f"GPU-{uuid4()}",
                        memory=MemoryInfo(total=24 * GIB),
                        docker_slice_supported=True,
                    )
                ],
            ),
            system_reserved=SystemReserved(ram=0, vram=0),
        )
        session.add(worker)
        await session.flush()

        models, instances = [], []
        for index, policy in enumerate(policies):
            model = Model(
                name=f"model-{index}",
                cluster_id=cluster.id,
                owner_principal_id=org.id,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="test/llm",
                backend=BackendEnum.VLLM,
                replicas=1,
                gpu_selector=GPUSelector(
                    gpu_ids=[make_gpu_id(worker.name, "cuda", 0)],
                    docker_slice=(
                        DockerGPUSlice(
                            memory_percent=policy[0], compute_percent=policy[1]
                        )
                        if policy is not None
                        else None
                    ),
                ),
            )
            session.add(model)
            await session.flush()
            instance = ModelInstance(
                name=f"instance-{index}",
                model_id=model.id,
                model_name=model.name,
                cluster_id=cluster.id,
                owner_principal_id=org.id,
                source=model.source,
                huggingface_repo_id=model.huggingface_repo_id,
                state=ModelInstanceStateEnum.PENDING,
            )
            session.add(instance)
            models.append(model)
            instances.append(instance)
        await session.commit()
        return worker, models, instances


def _candidate(worker, model):
    if model.gpu_selector.docker_slice is None:
        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_type="cuda",
            gpu_indexes=[0],
            computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 4 * GIB}),
        )
    candidate, reason = slice_candidate(model, [worker], [], ResourceView([]), 0, 0)
    assert candidate is not None, reason
    return candidate


async def _admit(session, model, instance, candidate):
    from gpustack.scheduler.scheduler import _lock_scheduling_admission

    return await _lock_scheduling_admission(
        session, model, [instance], {instance.id: candidate}
    )


async def _assign(session, worker, model, instance):
    from gpustack.scheduler.scheduler import apply_candidate_to_instance

    candidate = _candidate(worker, model)
    admission = await _admit(session, model, instance, candidate)
    assert admission is not None
    assert await apply_candidate_to_instance(
        session, model, instance, candidate, commit=False, admission=admission
    )
    await session.flush()


@pytest.mark.asyncio
async def test_whole_card_binding_survives_cuda_device_renumbering(sessions):
    worker, (whole, sliced), (running, waiting) = await _seed_competing_models(
        sessions, (None, (25, 50))
    )
    card = worker.status.gpu_devices[0]
    async with sessions() as session:
        await _assign(session, worker, whole, running)
        await session.commit()
        bound = await ModelInstance.one_by_id(session, running.id, refresh=True)
        assert bound.computed_resource_claim.docker_gpu_uuids == {0: card.uuid}
        current = await Worker.one_by_id(session, worker.id, refresh=True)
        current_model = await Model.one_by_id(session, sliced.id, refresh=True)
        current.status = current.status.model_copy(
            update={
                "gpu_devices": [
                    card.model_copy(update={"index": 0, "uuid": f"GPU-{uuid4()}"}),
                    card.model_copy(update={"index": 1}),
                ]
            }
        )
        selector = current_model.gpu_selector.model_copy(deep=True)
        selector.docker_slice.gpu_uuid = card.uuid
        current_model.gpu_selector = selector
        await session.commit()
        attempt = _candidate(current, current_model)
        assert attempt.gpu_indexes == [1]
        assert await _admit(session, current_model, waiting, attempt) is None


@pytest.mark.asyncio
async def test_whole_card_binding_blocks_slice_after_worker_reregistration(
    sessions,
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes.model_instances import confirm_model_instance_stop
    from gpustack.server.services import ModelInstanceService

    old_worker, (whole, sliced), (running, waiting) = await _seed_competing_models(
        sessions, (None, (25, 50))
    )
    card = old_worker.status.gpu_devices[0]
    async with sessions() as session:
        await _assign(session, old_worker, whole, running)
        bound = await ModelInstance.one_by_id(session, running.id, refresh=True)
        assert bound.computed_resource_claim.docker_gpu_uuids == {0: card.uuid}
        bound.state = ModelInstanceStateEnum.RUNNING

        original = await Worker.one_by_id(session, old_worker.id)
        original.status = original.status.model_copy(update={"gpu_devices": []})
        identity = Principal(name="replacement-worker", kind=PrincipalType.SYSTEM)
        session.add(identity)
        await session.flush()
        replacement = Worker(
            name="replacement-worker",
            hostname="replacement-worker",
            ip="127.0.0.2",
            ifname="lo",
            port=10150,
            worker_uuid=str(uuid4()),
            cluster_id=old_worker.cluster_id,
            owner_principal_id=old_worker.owner_principal_id,
            system_principal_id=identity.id,
            state=WorkerStateEnum.READY,
            heartbeat_time=datetime.now(timezone.utc),
            status=old_worker.status.model_copy(
                update={"gpu_devices": [card.model_copy(update={"index": 1})]}
            ),
            system_reserved=old_worker.system_reserved,
        )
        session.add(replacement)
        current_model = await Model.one_by_id(session, sliced.id)
        selector = current_model.gpu_selector.model_copy(deep=True)
        selector.gpu_ids = [make_gpu_id(replacement.name, "cuda", 1)]
        selector.docker_slice.gpu_uuid = card.uuid
        current_model.gpu_selector = selector
        await session.commit()

    attempt = _candidate(replacement, current_model)
    assert attempt.gpu_indexes == [1]
    async with sessions() as session:
        assert await _admit(session, current_model, waiting, attempt) is None

        bound = await ModelInstance.one_by_id(session, running.id, refresh=True)
        assert not await ModelInstanceService(session).delete(bound)
        guard = model_instance_legacy_stop(bound)
        assert guard.worker_ids == [old_worker.id]

    async with sessions() as session:
        assert await _admit(session, current_model, waiting, attempt) is None

    async with sessions() as session:
        ctx = TenantContext(
            user=SimpleNamespace(
                kind=PrincipalType.SYSTEM,
                id=old_worker.system_principal_id,
                worker=old_worker,
            ),
            is_platform_admin=False,
            current_principal_id=None,
            org_role=None,
            scoped_cluster_id=old_worker.cluster_id,
            scoped_cluster_owner_id=old_worker.owner_principal_id,
        )
        confirmed = await confirm_model_instance_stop(
            session,
            ctx,
            running.id,
            ModelInstanceStopReport(
                token=guard.token,
                restart_count=guard.restart_count,
                docker_daemon_id="original-engine",
            ),
        )
        assert await ModelInstanceService(session).delete(confirmed)

    async with sessions() as session:
        await _assign(session, replacement, current_model, waiting)
        await session.commit()
        adopted = await ModelInstance.one_by_id(session, waiting.id, refresh=True)
        assert adopted.worker_id == replacement.id
        assert adopted.computed_resource_claim.docker_slice.gpu_uuid == card.uuid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policies",
    [
        pytest.param(((60, 40), (60, 40)), id="vram-budget"),
        pytest.param(((40, 60), (40, 60)), id="sm-budget"),
        pytest.param(((60, 40), None), id="slice-first"),
        pytest.param((None, (60, 40)), id="whole-card-first"),
    ],
)
async def test_admission_rechecks_claims_for_stale_candidates(sessions, policies):
    worker, (first_model, second_model), (first_instance, second_instance) = (
        await _seed_competing_models(sessions, policies)
    )
    stale_candidate = _candidate(worker, second_model)
    async with sessions() as first:
        await _assign(first, worker, first_model, first_instance)
        await first.commit()
    async with sessions() as second:
        assert (
            await _admit(second, second_model, second_instance, stale_candidate) is None
        )


@pytest.mark.asyncio
async def test_missing_inventory_uuid_does_not_hide_existing_slice(sessions):
    worker, (sliced, whole), (existing, pending) = await _seed_competing_models(
        sessions, ((60, 40), None)
    )
    async with sessions() as session:
        await _assign(session, worker, sliced, existing)
        await session.commit()
    async with sessions() as session:
        current = await Worker.one_by_id(session, worker.id)
        gpu = current.status.gpu_devices[0].model_copy(
            update={"uuid": "", "docker_slice_supported": False}
        )
        current.status = current.status.model_copy(update={"gpu_devices": [gpu]})
        session.add(current)
        await session.commit()
        assert await _admit(session, whole, pending, _candidate(current, whole)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("on_subordinate", [False, True])
async def test_bound_whole_gpu_cannot_be_assigned_twice(sessions, on_subordinate):
    worker, (_, whole), (running, waiting) = await _seed_competing_models(
        sessions, (None, None)
    )
    gpu = worker.status.gpu_devices[0]
    claim = ComputedResourceClaim(vram={5: GIB}, docker_gpu_uuids={5: gpu.uuid})
    async with sessions() as session:
        row = await ModelInstance.one_by_id(session, running.id)
        row.worker_id = worker.id + 10
        row.gpu_type = "cuda"
        row.gpu_indexes = [5]
        if on_subordinate:
            row.distributed_servers = DistributedServers(
                subordinate_workers=[
                    ModelInstanceSubordinateWorker(
                        worker_id=worker.id + 11,
                        gpu_type="cuda",
                        gpu_indexes=[5],
                        computed_resource_claim=claim,
                    )
                ]
            )
            row.computed_resource_claim = ComputedResourceClaim(
                docker_slice_exclusive=True
            )
        else:
            claim.docker_slice_exclusive = True
            row.computed_resource_claim = claim
        await session.commit()
        assert await _admit(session, whole, waiting, _candidate(worker, whole)) is None


@pytest.mark.asyncio
async def test_group_admission_rejects_all_members_if_one_card_is_claimed(sessions):
    from gpustack.scheduler.scheduler import _lock_scheduling_admission

    worker, (sliced, group), (existing, template) = await _seed_competing_models(
        sessions, ((25, 50), None)
    )
    async with sessions() as session:
        await _assign(session, worker, sliced, existing)
        current = await Worker.one_by_id(session, worker.id)
        card = current.status.gpu_devices[0]
        current.status = current.status.model_copy(
            update={
                "gpu_devices": [
                    card,
                    card.model_copy(update={"index": 1, "uuid": f"GPU-{uuid4()}"}),
                ]
            }
        )
        members = [
            ModelInstance.model_validate(
                {
                    **template.model_dump(exclude={"id"}),
                    "name": name,
                    "group_id": "group",
                }
            )
            for name in ("first", "second")
        ]
        session.add_all(members)
        await session.commit()
        ids = [member.id for member in members]
        candidates = {member.id: _candidate(current, group) for member in members}
        candidates[ids[0]].gpu_indexes = [1]
        candidates[ids[0]].computed_resource_claim.vram = {1: GIB}
        assert (
            await _lock_scheduling_admission(session, group, members, candidates)
            is None
        )
    async with sessions() as session:
        members = await ModelInstance.all_by_ids(session, ids)
        assert len(members) == 2
        assert all(
            row.worker_id is None and row.state == ModelInstanceStateEnum.PENDING
            for row in members
        )


@pytest.mark.asyncio
async def test_binpack_selects_the_free_card_when_partial_vram_is_exclusive(sessions):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        VLLMResourceFitSelector,
    )
    from gpustack.policies.docker_slice import DockerGPUFilter
    from gpustack.policies.scorers.placement_scorer import PlacementScorer
    from gpustack.schemas.models import PlacementStrategyEnum
    from gpustack.scheduler.scheduler import pick_highest_score_candidate

    worker, (first, second), (running, waiting) = await _seed_competing_models(
        sessions, (None, None)
    )
    async with sessions() as session:
        current = await Worker.one_by_id(session, worker.id)
        card = current.status.gpu_devices[0]
        spare = card.model_copy(
            update={
                "index": 1,
                "uuid": f"GPU-{uuid4()}",
                "docker_slice_supported": False,
            }
        )
        current.status = current.status.model_copy(
            update={"gpu_devices": [card, spare]}
        )
        second = await Model.one_by_id(session, second.id)
        second.gpu_selector = None
        second.placement_strategy = PlacementStrategyEnum.BINPACK
        second.backend_parameters = ["--gpu-memory-utilization=0.4"]
        await session.commit()
        await _assign(session, current, first, running)
        await session.commit()

        rows = await ModelInstance.all(session)
        resources = ResourceView(rows)
        workers, _ = await DockerGPUFilter(second, rows, False).filter([current])
        selector = VLLMResourceFitSelector(None, second, rows, resource_view=resources)
        selector._set_gpu_memory_utilization()
        candidates = selector.find_single_worker_single_gpu_full_offloading_candidates(
            workers
        )
        ranked = await PlacementScorer(second, rows, resource_view=resources).score(
            candidates
        )
        chosen = pick_highest_score_candidate(ranked)
        assert chosen.gpu_indexes == [1]
        assert await _admit(session, second, waiting, chosen) is not None


@pytest.mark.asyncio
async def test_unprotected_whole_gpu_keeps_ordinary_resource_packing(sessions):
    worker, (first, second), (existing, waiting) = await _seed_competing_models(
        sessions, (None, None)
    )
    async with sessions() as session:
        current = await Worker.one_by_id(session, worker.id)
        card = current.status.gpu_devices[0].model_copy(
            update={"docker_slice_supported": False}
        )
        current.status = current.status.model_copy(update={"gpu_devices": [card]})
        await session.commit()
        await _assign(session, current, first, existing)
        await session.commit()
        await _assign(session, current, second, waiting)


@pytest.mark.asyncio
async def test_distributed_candidate_without_a_bound_worker_is_rejected(sessions):
    worker, (whole,), (waiting,) = await _seed_competing_models(sessions, (None,))
    candidate = _candidate(worker, whole)
    candidate.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=None, gpu_type="cuda", gpu_indexes=[0])
    ]
    async with sessions() as session:
        assert await _admit(session, whole, waiting, candidate) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, (25, 50)], ids=["whole", "slice"])
async def test_admission_checks_live_registrations_across_clusters(sessions, policy):
    worker, (model,), (pending,) = await _seed_competing_models(sessions, (policy,))
    async with sessions() as session:
        cluster = Cluster(
            name="other-cluster",
            provider=ClusterProvider.Docker,
            owner_principal_id=worker.owner_principal_id,
        )
        session.add(cluster)
        await session.flush()
        unrelated = worker.status.gpu_devices[0].model_copy(
            update={"uuid": "GPU-other"}
        )
        other = Worker.model_validate(
            {
                **worker.model_dump(),
                "id": None,
                "worker_uuid": str(uuid4()),
                "name": "other",
                "cluster_id": cluster.id,
                "system_principal_id": None,
                "status": worker.status.model_copy(update={"gpu_devices": [unrelated]}),
            }
        )
        session.add(other)
        await session.commit()
        other_id = other.id

    async with sessions() as session:
        loaded_workers = []

        @event.listens_for(session.sync_session, "loaded_as_persistent")
        def track_workers(_, row):
            if isinstance(row, Worker):
                loaded_workers.append(row.id)

        assert (
            await _admit(session, model, pending, _candidate(worker, model)) is not None
        )
        assert other_id not in loaded_workers

    async with sessions() as session:
        other = await Worker.one_by_id(session, other_id)
        other.status = worker.status
        await session.commit()
        assert await _admit(session, model, pending, _candidate(worker, model)) is None
        other = await Worker.one_by_id(session, other_id)
        other.deleted_at = datetime.now(timezone.utc)
        await session.commit()
        assert (
            await _admit(session, model, pending, _candidate(worker, model)) is not None
        )


@pytest.mark.asyncio
async def test_registration_must_match_the_locked_worker_inventory(sessions):
    from gpustack.scheduler.scheduler import _docker_gpu_admitted

    worker, (model,), (pending,) = await _seed_competing_models(sessions, (None,))
    card = worker.status.gpu_devices[0].model_copy(update={"uuid": "GPU-new"})
    worker.status = worker.status.model_copy(update={"gpu_devices": [card]})
    async with sessions() as session:
        assert not await _docker_gpu_admitted(
            session, model, {pending.id: _candidate(worker, model)}, {worker.id: worker}
        )


@pytest.mark.asyncio
async def test_exclusive_whole_card_records_every_participating_daemon(
    sessions,
):
    worker, (whole, _), (pending, _) = await _seed_competing_models(
        sessions, (None, (60, 40))
    )
    async with sessions() as session:
        principal = Principal(name="second-worker", kind=PrincipalType.SYSTEM)
        session.add(principal)
        await session.flush()
        gpu = worker.status.gpu_devices[0].model_copy(
            update={"uuid": f"GPU-{uuid4()}", "docker_slice_supported": False}
        )
        peer = Worker.model_validate(
            {
                **worker.model_dump(),
                "id": None,
                "name": "second-worker",
                "worker_uuid": str(uuid4()),
                "system_principal_id": principal.id,
                "status": worker.status.model_copy(
                    update={"gpu_devices": [gpu], "docker_daemon_id": None}
                ),
            }
        )
        session.add(peer)
        await session.commit()

    candidate = _candidate(worker, whole)
    candidate.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=peer.id,
            gpu_type="cuda",
            gpu_indexes=[0],
            computed_resource_claim=ComputedResourceClaim(vram={0: GIB}),
        )
    ]
    async with sessions() as session:
        assert await _admit(session, whole, pending, candidate) is None
    async with sessions() as session:
        current = await Worker.one_by_id(session, peer.id)
        current.status = current.status.model_copy(
            update={"docker_daemon_id": "second-engine"}
        )
        session.add(current)
        await session.commit()
        assert await _admit(session, whole, pending, candidate) is not None
        assert candidate.computed_resource_claim.docker_daemon_ids == {
            worker.id: "original-engine",
            peer.id: "second-engine",
        }


@pytest.mark.asyncio
async def test_legacy_gpu_claim_cannot_adopt_the_current_daemon(sessions):
    from gpustack.api.exceptions import ConflictException
    from gpustack.api.tenant import TenantContext
    from gpustack.routes.model_instances import confirm_model_instance_stop
    from gpustack.server.services import ModelInstanceService

    worker, (model, _), (instance, _) = await _seed_competing_models(
        sessions, ((60, 40), None)
    )
    async with sessions() as session:
        await _assign(session, worker, model, instance)
        current = await ModelInstance.one_by_id(session, instance.id)
        current.computed_resource_claim = current.computed_resource_claim.model_copy(
            update={"docker_daemon_ids": None}
        )
        await session.commit()
        assert not await ModelInstanceService(session).delete(current)
        guard = model_instance_legacy_stop(current)
        ctx = TenantContext(
            user=SimpleNamespace(
                kind=PrincipalType.SYSTEM, id=worker.system_principal_id, worker=worker
            ),
            is_platform_admin=False,
            current_principal_id=None,
            org_role=None,
            scoped_cluster_id=worker.cluster_id,
            scoped_cluster_owner_id=worker.owner_principal_id,
        )
        with pytest.raises(ConflictException):
            await confirm_model_instance_stop(
                session,
                ctx,
                instance.id,
                ModelInstanceStopReport(
                    token=guard.token,
                    restart_count=guard.restart_count,
                    docker_daemon_id=worker.status.docker_daemon_id,
                ),
            )
        await session.rollback()
        current = await ModelInstance.one_by_id(session, instance.id)
        assert not model_instance_workloads_stopped(current)


@pytest.mark.asyncio
async def test_stop_confirmation_holds_the_gpu_until_the_claim_is_removed(
    sessions,
):
    from gpustack.api.exceptions import ConflictException
    from gpustack.api.tenant import TenantContext
    from gpustack.routes.model_instances import confirm_model_instance_stop
    from gpustack.server.services import ModelInstanceService

    worker, (first_model, second_model), (first_instance, second_instance) = (
        await _seed_competing_models(sessions, ((60, 40), None))
    )
    contender = _candidate(worker, second_model)
    async with sessions() as session:
        await _assign(session, worker, first_model, first_instance)
        await session.commit()
        current = await ModelInstance.one_by_id(
            session, first_instance.id, refresh=True
        )
        assert not await ModelInstanceService(session).delete(current)
        guard = model_instance_legacy_stop(current)
        assert guard is not None and not model_instance_workloads_stopped(current)

    async with sessions() as session:
        assert await _admit(session, second_model, second_instance, contender) is None

    ctx = TenantContext(
        user=SimpleNamespace(
            kind=PrincipalType.SYSTEM, id=worker.system_principal_id, worker=worker
        ),
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=worker.cluster_id,
        scoped_cluster_owner_id=worker.owner_principal_id,
    )
    async with sessions() as session:
        with pytest.raises(ConflictException):
            await confirm_model_instance_stop(
                session,
                ctx,
                first_instance.id,
                ModelInstanceStopReport(
                    token=uuid4(), restart_count=guard.restart_count
                ),
            )
        await session.rollback()
        with pytest.raises(ConflictException):
            await confirm_model_instance_stop(
                session,
                ctx,
                first_instance.id,
                ModelInstanceStopReport(
                    token=guard.token, restart_count=guard.restart_count
                ),
            )
        await session.rollback()
        with pytest.raises(ConflictException):
            await confirm_model_instance_stop(
                session,
                ctx,
                first_instance.id,
                ModelInstanceStopReport(
                    token=guard.token,
                    restart_count=guard.restart_count,
                    docker_daemon_id="rebound-engine",
                ),
            )
        await session.rollback()
        confirmed = await confirm_model_instance_stop(
            session,
            ctx,
            first_instance.id,
            ModelInstanceStopReport(
                token=guard.token,
                restart_count=guard.restart_count,
                docker_daemon_id="original-engine",
            ),
        )
        assert model_instance_workloads_stopped(confirmed)

    async with sessions() as session:
        assert await _admit(session, second_model, second_instance, contender) is None
        current = await ModelInstance.one_by_id(
            session, first_instance.id, refresh=True
        )
        assert await ModelInstanceService(session).delete(current)

    async with sessions() as session:
        await _assign(session, worker, second_model, second_instance)
        await session.commit()
