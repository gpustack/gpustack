from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, ForbiddenException
from gpustack.routes import model_instances as routes
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import (
    ModelInstance,
    ModelInstanceCreate,
    ModelInstancePublic,
    ModelInstanceUpdate,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import (
    PD_CONFIGURED_KV_CONDUCTOR,
    PD_FROZEN_BACKEND_FAMILY,
    Worker,
    WorkerStatus,
)
from gpustack.server.cache import delete_cache_by_key
from gpustack.server.services import UserService

load_worker = Worker.one_by_id


@pytest.fixture
def launch_config(monkeypatch):
    instance = ModelInstance(
        id=2,
        model_id=8,
        name="prefill",
        model_name="model",
        worker_id=9,
        cluster_id=5,
        pd_revision_id=12,
        group_id="8-execution1",
        role="prefill",
    )
    revision = ModelRevision(
        id=12,
        model_id=8,
        revision=3,
        spec={"backend_version": None},
        plan={
            "schema_version": 1,
            "mode": "vllm-nixl",
            "mode_spec": {"name": "vllm-nixl"},
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "sha256:fixture",
            "roles": {
                "prefill": {"backend_version": "0.33", "command_source": "recipe"}
            },
        },
    )
    session = SimpleNamespace()
    worker = SimpleNamespace(
        id=9, cluster_id=5, system_principal_id=77, deleted_at=None
    )
    reader = AsyncMock(return_value=revision)
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=worker))
    monkeypatch.setattr(routes, "model_revision_by_id", reader)
    monkeypatch.setattr(routes, "assert_resource_visible", lambda *args, **kwargs: None)
    return SimpleNamespace(
        ctx=SimpleNamespace(
            user=SimpleNamespace(id=77, kind=PrincipalType.SYSTEM, worker=worker)
        ),
        session=session,
        instance=instance,
        revision=revision,
        reader=reader,
    )


@pytest.mark.asyncio
async def test_frozen_config_is_the_assigned_members_revision(launch_config):
    result = await routes.get_pd_execution_config(
        launch_config.session, launch_config.ctx, launch_config.instance.id
    )
    launch_config.reader.assert_awaited_once_with(launch_config.session, 8, 12)
    assert result.revision == 3
    assert result.plan.roles["prefill"].backend_version == "0.33"
    assert result.spec == launch_config.revision.spec
    role = result.plan.roles["prefill"].model_dump(mode="json")
    assert "backend_family" not in role
    assert "backend_frameworks" not in role


@pytest.mark.asyncio
async def test_execution_config_accepts_legacy_parameter_hints_in_other_roles(
    launch_config,
):
    hints = [
        "--prefill-policy",
        {"flag": "--decode-policy", "options": ["round_robin"]},
    ]
    launch_config.revision.plan["roles"]["router"] = {
        "command_source": "recipe",
        "common_parameters": hints,
    }

    result = await routes.get_pd_execution_config(
        launch_config.session, launch_config.ctx, launch_config.instance.id
    )

    assert result.plan.roles["router"].common_parameters == [
        "--prefill-policy",
        "--decode-policy",
    ]
    assert launch_config.revision.plan["roles"]["router"]["common_parameters"] == hints


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid", ["user", "unassigned", "wrong_cluster", "deleted", "rebound"]
)
async def test_execution_config_requires_the_assigned_bound_worker(
    launch_config, invalid
):
    from datetime import datetime, timezone

    if invalid == "user":
        launch_config.ctx.user.kind = PrincipalType.USER
    elif invalid == "unassigned":
        launch_config.ctx.user.worker.id = 10
    elif invalid == "wrong_cluster":
        launch_config.ctx.user.worker.cluster_id = 6
    elif invalid == "deleted":
        launch_config.ctx.user.worker.deleted_at = datetime.now(timezone.utc)
    else:
        launch_config.ctx.user.worker.system_principal_id = 999

    with pytest.raises(ForbiddenException):
        await routes.get_pd_execution_config(
            launch_config.session, launch_config.ctx, launch_config.instance.id
        )
    launch_config.reader.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
async def test_execution_config_requires_a_worker_that_still_exists(
    launch_config, monkeypatch, deleted
):
    stored = SimpleNamespace(id=9, deleted_at=1) if deleted else None
    monkeypatch.setattr(Worker, "one_by_id", AsyncMock(return_value=stored))

    with pytest.raises(ForbiddenException):
        await routes.get_pd_execution_config(
            launch_config.session, launch_config.ctx, launch_config.instance.id
        )
    launch_config.reader.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_family", [None, "vLLM"])
async def test_execution_config_with_the_cached_principal(
    launch_config, monkeypatch, backend_family
):
    """Authentication caches the Worker detached and without its status."""
    monkeypatch.setattr(Worker, "one_by_id", load_worker)
    if backend_family:
        launch_config.revision.plan["roles"]["prefill"].update(
            backend="vendor", backend_family=backend_family
        )

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            for table in (Principal, Cluster, Worker):
                await conn.run_sync(table.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(Principal(id=77, kind=PrincipalType.SYSTEM, name="worker"))
            session.add(
                Worker(
                    id=9,
                    name="worker",
                    cluster_id=5,
                    worker_uuid="uuid",
                    hostname="host",
                    ip="192.0.2.1",
                    ifname="eth0",
                    port=10150,
                    system_principal_id=77,
                    status=WorkerStatus(
                        pd_execution_features=[PD_FROZEN_BACKEND_FAMILY]
                    ),
                )
            )
            await session.commit()
        async with AsyncSession(engine) as session:
            user = await UserService(session).get_by_id(77)
        async with AsyncSession(engine) as session:
            result = await routes.get_pd_execution_config(
                session, SimpleNamespace(user=user), launch_config.instance.id
            )
    finally:
        await delete_cache_by_key(UserService.get_by_id, 77, sync_coordinator=False)
        await engine.dispose()

    assert result.plan.roles["prefill"].backend_family == backend_family


@pytest.mark.asyncio
async def test_unknown_plan_schema_cannot_start(launch_config):
    launch_config.revision.plan["schema_version"] = 99
    with pytest.raises(ConflictException):
        await routes.get_pd_execution_config(
            launch_config.session, launch_config.ctx, launch_config.instance.id
        )


@pytest.mark.asyncio
async def test_bound_family_requires_support_only_on_the_engine_worker(launch_config):
    worker = launch_config.ctx.user.worker
    worker.status = SimpleNamespace(pd_execution_features=[])
    roles = launch_config.revision.plan["roles"]
    roles["prefill"].update(backend="vendor", backend_family="vLLM")
    roles["router"] = {"command_source": "recipe"}

    async def call():
        return await routes.get_pd_execution_config(
            launch_config.session, launch_config.ctx, launch_config.instance.id
        )

    with pytest.raises(ConflictException):
        await call()
    launch_config.instance.role = "router"
    assert "router" in (await call()).plan.roles
    launch_config.instance.role = "prefill"
    worker.status.pd_execution_features = ["frozen_backend_family"]
    assert (await call()).plan.roles["prefill"].backend_family == "vLLM"
    roles["prefill"]["backend_frameworks"] = ["cuda"]
    worker.status.gpu_devices = [SimpleNamespace(type="rocm")]
    with pytest.raises(ConflictException):
        await call()
    worker.status.gpu_devices = [SimpleNamespace(type="cuda")]
    assert (await call()).plan.roles["prefill"].backend_frameworks == ["cuda"]


@pytest.mark.asyncio
async def test_only_configured_conductor_requires_the_worker_feature(launch_config):
    role = "kv-conductor"
    worker = launch_config.ctx.user.worker
    worker.status = SimpleNamespace(pd_execution_features=[])
    launch_config.instance.role = role
    launch_config.revision.plan["roles"][role] = {"command_source": "recipe"}

    async def call():
        return await routes.get_pd_execution_config(
            launch_config.session, launch_config.ctx, launch_config.instance.id
        )

    assert role in (await call()).plan.roles

    launch_config.revision.spec["roles"] = [{"name": role}]
    with pytest.raises(ConflictException):
        await call()

    launch_config.instance.role = "prefill"
    assert (await call()).spec["roles"] == []
    assert launch_config.revision.spec["roles"] == [{"name": role}]

    launch_config.instance.role = role
    worker.status.pd_execution_features = [PD_CONFIGURED_KV_CONDUCTOR]
    assert role in (await call()).plan.roles


def test_adapter_state_is_internal_to_the_instance(launch_config):
    instance = launch_config.instance
    instance.adapter_state = {"motor_v1": {"next_id": 2}}
    assert "adapter_state" in ModelInstance.model_fields
    assert "adapter_state" not in instance.model_dump()
    for schema in (ModelInstanceCreate, ModelInstanceUpdate, ModelInstancePublic):
        assert "adapter_state" not in schema.model_fields


def test_public_instance_image_is_observed_in_this_launch(launch_config):
    from datetime import datetime, timezone

    from gpustack.schemas.models import (
        ModelConfigSnapshot,
        ModelInstanceLaunchIdentity,
        ModelInstanceStateEnum,
    )

    instance = launch_config.instance
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    instance.source = "local_path"
    instance.local_path = "/model"
    instance.state = ModelInstanceStateEnum.RUNNING
    instance.restart_count = 2
    instance.model_config_snapshot = ModelConfigSnapshot(
        image_name="example/desired:tag",
        launch_image="registry.local/example/real@sha256:abc",
        launch_identity=ModelInstanceLaunchIdentity(
            instance_id=instance.id,
            worker_id=instance.worker_id,
            pid=123,
            restart_count=2,
        ),
    )
    assert ModelInstancePublic.model_validate(instance).image_name.endswith(
        "sha256:abc"
    )
    instance.restart_count += 1
    assert ModelInstancePublic.model_validate(instance).image_name is None
