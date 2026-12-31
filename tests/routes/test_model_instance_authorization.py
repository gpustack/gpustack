from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from gpustack.api.exceptions import ConflictException, register_handlers
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_instances as routes
from gpustack.routes.routes import model_routers
from gpustack.schemas.models import (
    DistributedServers,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstancePublic,
    ModelInstanceUpdate,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.deps import get_session, get_tenant_context
from gpustack.server.bus import Event, EventType


@pytest.fixture
def api(monkeypatch):
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=10,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={1},
    )
    parent = SimpleNamespace(id=100, owner_principal_id=10, cluster_id=1)
    payload = {
        "name": "test-instance",
        "model_name": "test-model",
        "model_id": parent.id,
        "source": "huggingface",
        "huggingface_repo_id": "test/model",
        "state": "running",
    }
    now = datetime.now(timezone.utc)
    instance = ModelInstance(
        **payload,
        id=1,
        owner_principal_id=parent.owner_principal_id,
        cluster_id=parent.cluster_id,
        created_at=now,
        updated_at=now,
    )
    session = MagicMock(info={})
    parent_lookup = AsyncMock(return_value=parent)
    monkeypatch.setattr(routes.Model, "one_by_id", parent_lookup)
    monkeypatch.setattr(
        routes.ModelInstance, "one_by_id", AsyncMock(return_value=instance)
    )

    async def create(session, source):
        return ModelInstancePublic(
            **source.model_dump(), id=2, created_at=now, updated_at=now
        )

    create_mock = AsyncMock(side_effect=create)
    monkeypatch.setattr(routes.ModelInstance, "create", create_mock)
    save = AsyncMock()
    monkeypatch.setattr(routes.ModelInstance, "save", save)

    async def update(current, source):
        await current.update(session, source)

    service = MagicMock()
    service.update = AsyncMock(side_effect=update)
    monkeypatch.setattr(routes, "ModelInstanceService", lambda session: service)
    app = FastAPI()
    router_config = next(r for r in model_routers if r["router"] is routes.router)
    app.include_router(
        routes.router,
        prefix="/v2" + router_config["prefix"],
        dependencies=router_config["dependencies"],
    )
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    register_handlers(app)
    return SimpleNamespace(
        app=app,
        ctx=ctx,
        parent=parent,
        parent_lookup=parent_lookup,
        instance=instance,
        payload=payload,
        create=create_mock,
        update=service.update,
        save=save,
    )


def test_vllm_executor_binding_is_server_owned(api):
    api.instance.distributed_servers = DistributedServers(vllm_executor_backend="ray")

    partial = ModelInstanceUpdate(**api.payload, distributed_servers={})
    routes._preserve_managed_fields(api.instance, partial)
    assert partial.distributed_servers.vllm_executor_backend == "ray"

    conflicting = ModelInstanceUpdate(
        **api.payload, distributed_servers={"vllm_executor_backend": "mp"}
    )
    with pytest.raises(ConflictException) as exc_info:
        routes._preserve_managed_fields(api.instance, conflicting)
    assert exc_info.value.message == "vLLM executor is server-owned"


async def _request(api, method, **fields):
    path = "/v2/model-instances" + ("/1" if method == "PUT" else "")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        return await client.request(method, path, json={**api.payload, **fields})


@pytest.mark.asyncio
@pytest.mark.parametrize("executor", ["ray", "mp"])
@pytest.mark.parametrize("method", ["POST", "PUT"])
async def test_org_owner_cannot_set_scheduled_vllm_executor(api, method, executor):
    if method == "PUT":
        api.instance.distributed_servers = DistributedServers(
            vllm_executor_backend="mp" if executor == "ray" else "ray"
        )
    response = await _request(
        api, method, distributed_servers={"vllm_executor_backend": executor}
    )
    assert response.status_code == (400 if method == "POST" else 409)
    assert response.json()["message"] == (
        "Managed workloads are initialized by the Server"
        if method == "POST"
        else "vLLM executor is server-owned"
    )
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["other_tenant", "missing", "missing_id"])
async def test_create_rejects_inaccessible_parent(api, case):
    if case == "other_tenant":
        api.parent.owner_principal_id = 20
    elif case == "missing":
        api.parent_lookup.return_value = None
    else:
        api.payload.pop("model_id")
    response = await _request(api, "POST")
    assert response.status_code == 404
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_binding", [False, True])
@pytest.mark.parametrize("cluster_id", [1, None])
async def test_create_inherits_parent_binding(api, explicit_binding, cluster_id):
    api.parent.cluster_id = cluster_id
    fields = (
        {"owner_principal_id": 10, "cluster_id": cluster_id} if explicit_binding else {}
    )
    response = await _request(api, "POST", **fields)
    assert response.status_code == 200
    assert response.json()["owner_principal_id"] == 10
    assert response.json()["cluster_id"] == cluster_id
    api.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [{"owner_principal_id": 20}, {"cluster_id": 2}, {"cluster_id": None}],
)
async def test_create_rejects_conflicting_binding(api, fields):
    response = await _request(api, "POST", **fields)
    assert response.status_code == 422
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
async def test_org_member_cannot_write_instances(api, method):
    api.ctx.org_role = OrgRole.MEMBER
    response = await _request(api, method)
    assert response.status_code == 403
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identity, method, expected",
    [
        ("admin", "POST", 200),
        ("admin", "PUT", 200),
        ("admin_act_as", "POST", 404),
        ("admin_act_as", "PUT", 404),
        ("legacy_system", "POST", 200),
        ("legacy_system", "PUT", 200),
        ("same_cluster_worker", "POST", 403),
        ("same_cluster_worker", "PUT", 200),
        ("other_worker_same_cluster", "POST", 403),
        ("other_worker_same_cluster", "PUT", 409),
        ("cluster_system", "POST", 403),
        ("cluster_system", "PUT", 403),
        ("other_cluster_worker", "POST", 403),
        ("other_cluster_worker", "PUT", 404),
    ],
)
async def test_privileged_identity_scope(api, monkeypatch, identity, method, expected):
    from gpustack.schemas.workers import WorkerStateEnum

    api.parent.owner_principal_id = 20
    api.instance.owner_principal_id = 20
    api.instance.worker_id = 11
    worker_rows = {
        11: SimpleNamespace(
            id=11,
            name="worker-11",
            ip="10.0.0.11",
            advertise_address=None,
            ifname="eth0",
            cluster_id=1,
            system_principal_id=7,
            deleted_at=None,
            state=WorkerStateEnum.READY,
            unreachable=False,
        ),
        12: SimpleNamespace(
            id=12,
            name="worker-12",
            ip="10.0.0.12",
            advertise_address=None,
            ifname="eth0",
            cluster_id=1,
            system_principal_id=8,
            deleted_at=None,
            state=WorkerStateEnum.READY,
            unreachable=False,
        ),
        13: SimpleNamespace(
            id=13,
            name="worker-13",
            ip="10.0.0.13",
            advertise_address=None,
            ifname="eth0",
            cluster_id=2,
            system_principal_id=10,
            deleted_at=None,
            state=WorkerStateEnum.READY,
            unreachable=False,
        ),
    }
    monkeypatch.setattr(
        routes.Worker,
        "one_by_id",
        AsyncMock(side_effect=lambda _s, wid, **_kw: worker_rows.get(wid)),
    )
    monkeypatch.setattr(
        routes.Worker,
        "all_by_fields",
        AsyncMock(return_value=[worker_rows[11]]),
    )
    if identity.startswith("admin"):
        api.ctx.is_platform_admin = True
        if identity == "admin":
            api.ctx.current_principal_id = None
    elif identity == "legacy_system":
        api.ctx.user = SimpleNamespace(
            id=None, name="system/worker/server", kind=PrincipalType.SYSTEM
        )
        api.ctx.current_principal_id = None
    else:
        api.ctx.current_principal_id = None
        if identity == "same_cluster_worker":
            api.ctx.user = SimpleNamespace(
                id=7,
                name="system/worker/w1",
                kind=PrincipalType.SYSTEM,
                worker=SimpleNamespace(id=11, cluster_id=1),
            )
            api.ctx.scoped_cluster_id = 1
        elif identity == "other_worker_same_cluster":
            api.ctx.user = SimpleNamespace(
                id=8,
                name="system/worker/w2",
                kind=PrincipalType.SYSTEM,
                worker=SimpleNamespace(id=12, cluster_id=1),
            )
            api.ctx.scoped_cluster_id = 1
        elif identity == "cluster_system":
            api.ctx.user = SimpleNamespace(
                id=9,
                name="system/cluster/c1",
                kind=PrincipalType.SYSTEM,
                worker=None,
                cluster=SimpleNamespace(id=1),
            )
            api.ctx.scoped_cluster_id = 1
        else:
            api.ctx.user = SimpleNamespace(
                id=10,
                name="system/worker/w3",
                kind=PrincipalType.SYSTEM,
                worker=SimpleNamespace(id=13, cluster_id=2),
            )
            api.ctx.scoped_cluster_id = 2
        api.ctx.scoped_cluster_owner_id = 20
    response = await _request(api, method)
    assert response.status_code == expected
    if expected != 200:
        api.create.assert_not_awaited()
        api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"model_id": 200},
        {"owner_principal_id": 20},
        {"cluster_id": 2},
        {"cluster_id": None},
    ],
)
async def test_update_rejects_binding_changes(api, fields):
    response = await _request(api, "PUT", **fields)
    assert response.status_code == 422
    api.save.assert_not_awaited()
    assert api.instance.model_id == 100
    assert api.instance.owner_principal_id == 10
    assert api.instance.cluster_id == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("full_report", [False, True])
async def test_update_accepts_unchanged_or_omitted_binding(
    api, monkeypatch, full_report
):
    if full_report:
        api.instance.worker_id = 11
        live_worker = SimpleNamespace(
            id=11, cluster_id=1, system_principal_id=7, deleted_at=None
        )
        monkeypatch.setattr(
            routes.Worker, "one_by_id", AsyncMock(return_value=live_worker)
        )
        api.ctx.user = SimpleNamespace(
            id=7,
            name="system/worker/w1",
            kind=PrincipalType.SYSTEM,
            worker=live_worker,
        )
        api.ctx.scoped_cluster_id = 1
        api.ctx.scoped_cluster_owner_id = 10
        api.payload = ModelInstancePublic.model_validate(api.instance).model_dump(
            mode="json"
        )
    else:
        api.payload.pop("model_id")
    response = await _request(api, "PUT", state="error", state_message="test error")
    assert response.status_code == 200
    assert response.json()["model_id"] == 100
    assert response.json()["owner_principal_id"] == 10
    assert response.json()["cluster_id"] == 1
    assert response.json()["state"] == "error"
    api.update.assert_awaited_once()
    api.save.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_rejects_other_tenants_instance(api):
    api.instance.owner_principal_id = 20
    response = await _request(api, "PUT", owner_principal_id=10)
    assert response.status_code == 404
    api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("snapshot", [{}, {"env": {"TOKEN": "forged"}}])
async def test_user_cannot_forge_startup_configuration(api, admin, snapshot):
    api.ctx.is_platform_admin = admin
    response = await _request(api, "PUT", model_config_snapshot=snapshot)
    assert response.status_code == 403
    assert "forged" not in response.text
    api.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_status_update_preserves_private_snapshot(api):
    recorded = ModelConfigSnapshot(env={"TOKEN": "private-config-value"})
    api.instance.model_config_snapshot = recorded
    response = await _request(api, "PUT", model_config_snapshot=None, state="error")
    assert response.status_code == 200
    assert api.instance.model_config_snapshot == recorded
    assert "private-config-value" not in response.text


@pytest.mark.asyncio
async def test_cluster_system_can_write_snapshot_without_exposing_it(api, monkeypatch):
    from gpustack.schemas.workers import WorkerStateEnum

    api.instance.worker_id = 11
    live_worker = SimpleNamespace(
        id=11,
        cluster_id=1,
        system_principal_id=7,
        deleted_at=None,
        state=WorkerStateEnum.READY,
        unreachable=False,
    )
    monkeypatch.setattr(routes.Worker, "one_by_id", AsyncMock(return_value=live_worker))
    api.ctx.user = SimpleNamespace(
        id=7,
        name="system/worker/w1",
        kind=PrincipalType.SYSTEM,
        worker=live_worker,
    )
    api.ctx.current_principal_id = None
    api.ctx.scoped_cluster_id = 1
    api.ctx.scoped_cluster_owner_id = 10
    response = await _request(
        api, "PUT", model_config_snapshot={"env": {"TOKEN": "private-config-value"}}
    )
    assert response.status_code == 200
    assert api.instance.model_config_snapshot.env == {"TOKEN": "private-config-value"}
    assert "model_config_snapshot" not in response.json()
    assert "private-config-value" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("target_state", ["running", "starting"])
@pytest.mark.parametrize(
    "caller_worker_id, deleted, expected",
    [
        (10, False, 200),
        (11, False, 200),
        (12, False, 409),
        (10, True, 403),
        (None, False, 403),
    ],
)
async def test_multi_node_worker_update_allows_primary_and_subordinate_only(
    api, monkeypatch, target_state, caller_worker_id, deleted, expected
):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.schemas.workers import WorkerStateEnum

    api.instance.worker_id = 10
    api.instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=11)]
    )
    worker = (
        SimpleNamespace(
            id=caller_worker_id,
            cluster_id=1,
            system_principal_id=7,
            deleted_at=datetime.now(timezone.utc) if deleted else None,
            state=WorkerStateEnum.READY,
            unreachable=False,
        )
        if caller_worker_id is not None
        else None
    )
    monkeypatch.setattr(routes.Worker, "one_by_id", AsyncMock(return_value=worker))
    api.ctx.user = SimpleNamespace(
        id=7,
        name="system/worker/test" if worker is not None else "system/cluster/c1",
        kind=PrincipalType.SYSTEM,
        worker=worker,
        cluster=None if worker is not None else SimpleNamespace(id=1),
    )
    api.ctx.current_principal_id = None
    api.ctx.scoped_cluster_id = 1
    api.ctx.scoped_cluster_owner_id = 10

    response = await _request(api, "PUT", state=target_state)
    assert response.status_code == expected
    assert api.update.await_count == int(expected == 200)


def test_is_scoped_system_principal_handles_stubs_without_id():
    stub_without_id = SimpleNamespace(
        kind=PrincipalType.SYSTEM, name="system/worker/stub"
    )
    server_token = SimpleNamespace(
        id=None, kind=PrincipalType.SYSTEM, name="system/worker/server"
    )
    assert routes._is_scoped_system_principal(stub_without_id) is True
    assert routes._is_scoped_system_principal(server_token) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instance_worker_id, instance_ip, params, expected",
    [
        # Rescheduled to another worker or unassigned after listing: 412.
        (
            11,
            "192.0.2.5",
            {"worker_id": 10, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"},
            412,
        ),
        (
            None,
            None,
            {"worker_id": 10, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"},
            412,
        ),
        # Still on caller worker, but IP changed: 412.
        (
            10,
            "192.0.2.5",
            {"worker_id": 10, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"},
            412,
        ),
        # Still on caller worker with matching placement: 200.
        (
            10,
            "192.0.2.4",
            {"worker_id": 10, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"},
            200,
        ),
        # Unconditional delete or targeting another worker's instance: 403.
        (11, "192.0.2.5", {}, 403),
        (
            11,
            "192.0.2.5",
            {"worker_id": 11, "worker_ip": "192.0.2.5", "worker_ifname": "eth0"},
            403,
        ),
    ],
)
async def test_worker_conditional_delete_preserves_412_on_reschedule(
    api, monkeypatch, instance_worker_id, instance_ip, params, expected
):
    api.instance.worker_id = instance_worker_id
    api.instance.worker_ip = instance_ip
    api.instance.worker_ifname = "eth0" if instance_ip else None
    api.ctx.user = SimpleNamespace(
        id=7,
        name="system/worker/w10",
        kind=PrincipalType.SYSTEM,
        worker=SimpleNamespace(id=10, cluster_id=1, deleted_at=None),
    )
    api.ctx.current_principal_id = None
    api.ctx.scoped_cluster_id = 1
    api.ctx.scoped_cluster_owner_id = 10
    service = MagicMock(delete=AsyncMock(return_value=True))
    monkeypatch.setattr(routes, "ModelInstanceService", lambda session: service)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        response = await client.delete("/v2/model-instances/1", params=params)

    assert response.status_code == expected
    assert service.delete.await_count == int(expected == 200)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_worker_id, deleted, instance_worker_id, expected",
    [
        (10, False, 10, 200),
        (11, False, 10, 403),
        (12, False, 10, 403),
        (10, False, None, 403),
        (10, True, 10, 403),
        (None, False, 10, 403),
    ],
)
async def test_worker_delete_requires_own_assignment(
    api, monkeypatch, caller_worker_id, deleted, instance_worker_id, expected
):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )

    api.instance.worker_id = instance_worker_id
    api.instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=11)]
    )
    worker = (
        SimpleNamespace(
            id=caller_worker_id,
            cluster_id=1,
            deleted_at=datetime.now(timezone.utc) if deleted else None,
        )
        if caller_worker_id is not None
        else None
    )
    api.ctx.user = SimpleNamespace(
        id=7,
        name="system/worker/test" if worker is not None else "system/cluster/c1",
        kind=PrincipalType.SYSTEM,
        worker=worker,
        cluster=None if worker is not None else SimpleNamespace(id=1),
    )
    api.ctx.current_principal_id = None
    api.ctx.scoped_cluster_id = 1
    api.ctx.scoped_cluster_owner_id = 10
    service = MagicMock(delete=AsyncMock(return_value=True))
    monkeypatch.setattr(routes, "ModelInstanceService", lambda session: service)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        response = await client.delete("/v2/model-instances/1")

    assert response.status_code == expected
    assert service.delete.await_count == int(expected == 200)


@pytest.mark.asyncio
async def test_other_cluster_system_cannot_write_snapshot(api):
    api.ctx.user.kind = PrincipalType.SYSTEM
    api.ctx.current_principal_id = None
    api.ctx.scoped_cluster_id = 2
    api.ctx.scoped_cluster_owner_id = 10
    response = await _request(
        api, "PUT", model_config_snapshot={"backend_parameters": ["--forged"]}
    )
    assert response.status_code == 404
    api.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_does_not_accept_user_supplied_startup_snapshot(api):
    response = await _request(
        api, "POST", model_config_snapshot={"env": {"TOKEN": "forged"}}
    )
    assert response.status_code == 200
    assert "model_config_snapshot" not in api.create.await_args.args[1].model_dump()
    assert "forged" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("list_response", [False, True])
async def test_instance_read_responses_do_not_expose_startup_config(
    api, monkeypatch, list_response
):
    api.instance.model_config_snapshot = ModelConfigSnapshot(
        env={"TOKEN": "private-config-value"}
    )
    if list_response:
        monkeypatch.setattr(
            routes.ModelInstance,
            "paginated_by_query",
            AsyncMock(
                return_value={
                    "items": [api.instance],
                    "pagination": {
                        "page": 1,
                        "perPage": 20,
                        "total": 1,
                        "totalPage": 1,
                    },
                }
            ),
        )
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(return_value=MagicMock())
        manager.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(routes, "async_session", lambda: manager)
    path = "/v2/model-instances" + ("" if list_response else "/1")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        response = await client.get(path)
    assert response.status_code == 200
    assert "model_config_snapshot" not in response.text
    assert "private-config-value" not in response.text


@pytest.mark.asyncio
async def test_instance_watch_hides_private_configuration_and_change_values(
    api, monkeypatch
):
    api.instance.model_config_snapshot = ModelConfigSnapshot(
        env={"TOKEN": "private-config-value"}
    )
    changes = {
        "model_config_snapshot": (
            None,
            api.instance.model_config_snapshot.model_dump(),
        ),
        "state": ("starting", "running"),
    }

    async def events():
        yield Event(type=EventType.UPDATED, data=api.instance, changed_fields=changes)

    monkeypatch.setattr(routes.ModelInstance, "subscribe", lambda **kwargs: events())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        response = await client.get("/v2/model-instances", params={"watch": "true"})
    assert response.status_code == 200
    assert "model_config_snapshot" not in response.text
    assert "private-config-value" not in response.text
    assert '"changed_fields":{"state":' in response.text
    assert "model_config_snapshot" in changes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change', [None, 'sibling', 'instance', 'missing_model', 'other_tenant']
)
async def test_checked_get_validates_visible_instance_configuration(
    api, monkeypatch, change
):
    from gpustack.schemas.models import Model
    from gpustack.server.controllers import model_spec_digest, model_members_stale

    session = MagicMock(info={})
    model = Model(
        id=api.instance.model_id,
        name='test-model',
        source='huggingface',
        huggingface_repo_id='test/model',
        backend='SGLang',
        backend_parameters=['--dp=2'],
    )
    api.instance.spec_digest = await model_spec_digest(session, model)
    if change == 'instance':
        model.backend_parameters.append('--policy=random')
        session.info.clear()
    members = [api.instance]
    if change == 'sibling':
        members.append(api.instance.model_copy(update={'id': 2, 'spec_digest': 'old'}))
    model.stale = await model_members_stale(session, model, members)
    if change == 'other_tenant':
        api.instance.owner_principal_id = 20
    lookup = AsyncMock(return_value=None if change == 'missing_model' else model)
    monkeypatch.setattr(routes.Model, 'one_by_id', lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url='http://server'
    ) as client:
        response = await client.get(
            '/v2/model-instances/1', params={'check_configuration': True}
        )
    expected = (
        404
        if change == 'other_tenant'
        else 409 if change in ('instance', 'missing_model') else 200
    )
    assert response.status_code == expected
    if change == 'other_tenant':
        lookup.assert_not_awaited()
    else:
        lookup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, deleted",
    [
        # Placed on another worker after the caller listed the instance.
        ({"worker_id": 2, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"}, False),
        ({"worker_id": 2**31}, False),
        # Placed again on the same worker with its new address.
        ({"worker_id": 1, "worker_ip": "192.0.2.5", "worker_ifname": "eth0"}, False),
        ({"worker_id": 1, "worker_ip": "192.0.2.4", "worker_ifname": "eth1"}, False),
        ({"worker_id": 1, "worker_ip": "192.0.2.4", "worker_ifname": "eth0"}, True),
        ({}, True),
    ],
)
async def test_conditional_delete_requires_the_expected_placement(
    api, monkeypatch, params, deleted
):
    api.instance.worker_id = 1
    api.instance.worker_ip = "192.0.2.4"
    api.instance.worker_ifname = "eth0"
    service = MagicMock(delete=AsyncMock(return_value=True))
    monkeypatch.setattr(routes, "ModelInstanceService", lambda session: service)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(api.app), base_url="http://server"
    ) as client:
        response = await client.delete("/v2/model-instances/1", params=params)

    assert response.status_code == (200 if deleted else 412)
    assert service.delete.await_count == int(deleted)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize(
    ("fields", "cluster_id", "active_same_cluster_ids"),
    [
        # Primary worker belongs to another cluster or is missing/deleted.
        ({"worker_id": 20}, 1, set()),
        # Subordinate worker belongs to another cluster with no primary worker.
        (
            {
                "distributed_servers": {
                    "download_model_files": True,
                    "subordinate_workers": [{"worker_id": 20}],
                }
            },
            1,
            set(),
        ),
        # Valid primary worker combined with a cross-cluster subordinate worker.
        (
            {
                "worker_id": 10,
                "distributed_servers": {
                    "download_model_files": True,
                    "subordinate_workers": [{"worker_id": 20}],
                },
            },
            1,
            {10},
        ),
        # Worker assignment on an unclustered instance.
        ({"worker_id": 10}, None, {10}),
    ],
)
async def test_write_rejects_workers_outside_instance_cluster(
    api, monkeypatch, method, fields, cluster_id, active_same_cluster_ids
):
    api.parent.cluster_id = cluster_id
    api.instance.cluster_id = cluster_id

    async def fake_workers(_session, query_fields, extra_conditions=None):
        assert query_fields == {"deleted_at": None, "cluster_id": cluster_id}
        return [SimpleNamespace(id=wid) for wid in active_same_cluster_ids]

    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(side_effect=fake_workers)
    )
    response = await _request(api, method, **fields)

    assert response.status_code == 422
    assert (
        response.json()["message"]
        == "Assigned workers must belong to the model instance's cluster"
    )
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
async def test_write_allows_active_workers_in_instance_cluster(
    api, monkeypatch, method
):
    async def fake_workers(_session, query_fields, extra_conditions=None):
        assert query_fields == {"deleted_at": None, "cluster_id": 1}
        return [
            SimpleNamespace(
                id=10,
                name="worker-10",
                ip="10.0.0.10",
                advertise_address="198.51.100.10",
                ifname="eth0",
            ),
            SimpleNamespace(
                id=11,
                name="worker-11",
                ip="10.0.0.11",
                advertise_address=None,
                ifname="eth1",
            ),
        ]

    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(side_effect=fake_workers)
    )
    response = await _request(
        api,
        method,
        worker_id=10,
        worker_name="forged-worker",
        worker_ip="10.2.0.20",
        worker_advertise_address="127.0.0.1",
        worker_ifname="lo",
        distributed_servers={
            "download_model_files": True,
            "subordinate_workers": [
                {
                    "worker_id": 11,
                    "worker_name": "forged-sub",
                    "worker_ip": "10.2.0.21",
                    "worker_ifname": "lo",
                }
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["worker_name"] == "worker-10"
    assert body["worker_ip"] == "10.0.0.10"
    assert body["worker_advertise_address"] == "198.51.100.10"
    assert body["worker_ifname"] == "eth0"
    sub = body["distributed_servers"]["subordinate_workers"][0]
    assert sub["worker_name"] == "worker-11"
    assert sub["worker_ip"] == "10.0.0.11"
    assert sub["worker_ifname"] == "eth1"
    if method == "POST":
        api.create.assert_awaited_once()
    else:
        api.update.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize(
    "fields",
    [
        {"worker_ip": "10.2.0.20"},
        {"worker_advertise_address": "127.0.0.1"},
        {"worker_name": "victim-worker"},
        {"worker_ifname": "eth0"},
        {
            "distributed_servers": {
                "download_model_files": True,
                "subordinate_workers": [{"worker_ip": "10.2.0.20"}],
            }
        },
    ],
)
async def test_write_rejects_worker_addresses_without_worker_id(api, method, fields):
    response = await _request(api, method, **fields)

    assert response.status_code == 422
    assert (
        response.json()["message"] == "Worker address fields require a valid worker_id"
    )
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_put_overwrites_forged_address_when_worker_id_unchanged(api, monkeypatch):
    api.instance.worker_id = 10
    api.instance.worker_name = "worker-10"
    api.instance.worker_ip = "10.0.0.10"
    api.instance.worker_advertise_address = "198.51.100.10"
    api.instance.worker_ifname = "eth0"

    async def fake_workers(_session, query_fields, extra_conditions=None):
        assert query_fields == {"deleted_at": None, "cluster_id": 1}
        return [
            SimpleNamespace(
                id=10,
                name="worker-10",
                ip="10.0.0.10",
                advertise_address="198.51.100.10",
                ifname="eth0",
            )
        ]

    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(side_effect=fake_workers)
    )
    response = await _request(
        api,
        "PUT",
        worker_ip="10.2.0.20",
        worker_advertise_address="10.2.0.20",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["worker_ip"] == "10.0.0.10"
    assert body["worker_advertise_address"] == "198.51.100.10"
    api.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_put_clearing_worker_id_clears_worker_address_fields(api):
    api.instance.worker_id = 10
    api.instance.worker_name = "worker-10"
    api.instance.worker_ip = "10.0.0.10"
    api.instance.worker_advertise_address = "198.51.100.10"
    api.instance.worker_ifname = "eth0"

    response = await _request(api, "PUT", worker_id=None)

    assert response.status_code == 200
    body = response.json()
    assert body["worker_id"] is None
    assert body["worker_name"] is None
    assert body["worker_ip"] is None
    assert body["worker_advertise_address"] is None
    assert body["worker_ifname"] is None
    api.update.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize(
    "fields",
    [
        {"worker_id": 2**31},
        {"worker_id": 2**40},
        {"worker_id": 0},
        {"worker_id": -1},
        {
            "distributed_servers": {
                "download_model_files": True,
                "subordinate_workers": [{"worker_id": 2**31}],
            }
        },
    ],
)
async def test_write_rejects_out_of_range_worker_ids_before_db_query(
    api, monkeypatch, method, fields
):
    lookup = AsyncMock(side_effect=AssertionError("DB must not be queried"))
    monkeypatch.setattr(routes.Worker, "all_by_fields", lookup)

    response = await _request(api, method, **fields)

    assert response.status_code == 422
    assert (
        response.json()["message"]
        == "Assigned workers must belong to the model instance's cluster"
    )
    lookup.assert_not_awaited()
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_put_activating_instance_revalidates_stale_addresses_and_cross_cluster_worker(
    api, monkeypatch
):
    # Case 1: valid worker in cluster, stale worker_ip on stored row; PUT only
    # updates state to "running" without touching worker fields -> refreshes IP.
    api.instance.state = "stopped"
    api.instance.worker_id = 10
    api.instance.worker_name = "stale-name"
    api.instance.worker_ip = "10.2.0.20"
    api.instance.worker_advertise_address = "10.2.0.20"
    api.instance.worker_ifname = "lo"

    async def fake_workers(_session, query_fields, extra_conditions=None):
        assert query_fields == {"deleted_at": None, "cluster_id": 1}
        return [
            SimpleNamespace(
                id=10,
                name="worker-10",
                ip="10.0.0.10",
                advertise_address="198.51.100.10",
                ifname="eth0",
            )
        ]

    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(side_effect=fake_workers)
    )
    response = await _request(api, "PUT", state="running")
    assert response.status_code == 200
    body = response.json()
    assert body["worker_name"] == "worker-10"
    assert body["worker_ip"] == "10.0.0.10"
    assert body["worker_advertise_address"] == "198.51.100.10"
    assert body["worker_ifname"] == "eth0"

    # Case 2: stored row references a worker outside the instance's cluster;
    # activating via PUT state="running" must reject with 422.
    api.update.reset_mock()
    api.instance.state = "stopped"
    api.instance.worker_id = 20
    monkeypatch.setattr(routes.Worker, "all_by_fields", AsyncMock(return_value=[]))
    response = await _request(api, "PUT", state="running")
    assert response.status_code == 422
    api.update.assert_not_awaited()

    # Case 3: stored row has worker_id=None with stale worker_ip; activating
    # via PUT state="running" must reject with 422.
    api.instance.state = "stopped"
    api.instance.worker_id = None
    api.instance.worker_ip = "10.2.0.20"
    response = await _request(api, "PUT", state="running")
    assert response.status_code == 422
    api.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_put_explicit_null_worker_id_clears_stale_addresses_when_already_unassigned(
    api,
):
    api.instance.state = "stopped"
    api.instance.worker_id = None
    api.instance.worker_name = "stale-worker"
    api.instance.worker_ip = "10.2.0.20"
    api.instance.worker_advertise_address = "10.2.0.20"
    api.instance.worker_ifname = "lo"

    response = await _request(api, "PUT", worker_id=None, state="running")

    assert response.status_code == 200
    body = response.json()
    assert body["worker_id"] is None
    assert body["worker_name"] is None
    assert body["worker_ip"] is None
    assert body["worker_advertise_address"] is None
    assert body["worker_ifname"] is None
    api.update.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target_state",
    ["scheduled", "initializing", "downloading", "starting", "running"],
)
async def test_put_activating_states_refresh_stale_addresses(
    api, monkeypatch, target_state
):
    api.instance.state = "stopped"
    api.instance.worker_id = 10
    api.instance.worker_name = "stale-name"
    api.instance.worker_ip = "10.2.0.20"
    api.instance.worker_advertise_address = "10.2.0.20"
    api.instance.worker_ifname = "lo"

    async def fake_workers(_session, query_fields, extra_conditions=None):
        assert query_fields == {"deleted_at": None, "cluster_id": 1}
        return [
            SimpleNamespace(
                id=10,
                name="worker-10",
                ip="10.0.0.10",
                advertise_address="198.51.100.10",
                ifname="eth0",
            )
        ]

    monkeypatch.setattr(
        routes.Worker, "all_by_fields", AsyncMock(side_effect=fake_workers)
    )
    response = await _request(api, "PUT", state=target_state)
    assert response.status_code == 200
    body = response.json()
    assert body["worker_name"] == "worker-10"
    assert body["worker_ip"] == "10.0.0.10"
    assert body["worker_advertise_address"] == "198.51.100.10"
    assert body["worker_ifname"] == "eth0"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize(
    "fields",
    [
        {"worker_id": True},
        {"worker_id": False},
        {
            "distributed_servers": {
                "download_model_files": True,
                "subordinate_workers": [{"worker_id": True}],
            }
        },
        {
            "distributed_servers": {
                "download_model_files": True,
                "subordinate_workers": [{"worker_id": False}],
            }
        },
    ],
)
async def test_write_rejects_boolean_worker_ids(api, monkeypatch, method, fields):
    lookup = AsyncMock(side_effect=AssertionError("DB must not be queried"))
    monkeypatch.setattr(routes.Worker, "all_by_fields", lookup)

    response = await _request(api, method, **fields)

    assert response.status_code == 422
    lookup.assert_not_awaited()
    api.create.assert_not_awaited()
    api.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["managed", "group_recovery"])
async def test_put_subordinate_refresh_persists_in_sqlalchemy_for_managed_instances(
    monkeypatch, mode
):
    from sqlalchemy import event
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.orm import sessionmaker
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.models import (
        DistributedServers,
        DPRankPlacement,
        ModelInstance,
        ModelInstanceStateEnum,
        ModelInstanceSubordinateWorker,
        ModelInstanceUpdate,
        ModelInstanceWorkload,
        ModelInstanceWorkloadStateEnum,
        SourceEnum,
    )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements: list[str] = []

    def capture_sql(_conn, _cursor, statement, *_args):
        statements.append(statement)

    try:
        async with engine.begin() as conn:
            await conn.run_sync(
                lambda sync_conn: ModelInstance.__table__.create(
                    sync_conn, checkfirst=True
                )
            )

        session_factory = sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )

        workloads = (
            [
                ModelInstanceWorkload(
                    name="worker-10-primary",
                    worker_id=10,
                    state=ModelInstanceWorkloadStateEnum.RUNNING,
                    dp_rank_placements=[
                        DPRankPlacement(
                            dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                        )
                    ],
                )
            ]
            if mode == "managed"
            else None
        )
        async with session_factory() as session:
            instance = ModelInstance(
                name=f"inst-{mode}",
                model_id=1,
                model_name="qwen",
                cluster_id=1,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/qwen",
                state=ModelInstanceStateEnum.RUNNING,
                worker_id=10,
                worker_name="worker-10",
                worker_ip="10.0.0.10",
                worker_ifname="eth0",
                distributed_servers=DistributedServers(
                    download_model_files=True,
                    workloads=workloads,
                    subordinate_workers=[
                        ModelInstanceSubordinateWorker(
                            worker_id=11,
                            worker_name="stale-sub",
                            worker_ip="10.2.0.21",
                            worker_ifname="lo",
                        )
                    ],
                ),
            )
            session.add(instance)
            await session.commit()
            instance_id = instance.id

        workers = [
            SimpleNamespace(
                id=10,
                name="worker-10",
                ip="10.0.0.10",
                advertise_address=None,
                ifname="eth0",
            ),
            SimpleNamespace(
                id=11,
                name="worker-11",
                ip="10.0.0.11",
                advertise_address=None,
                ifname="eth1",
            ),
        ]
        monkeypatch.setattr(
            routes.Worker, "all_by_fields", AsyncMock(return_value=workers)
        )

        event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
        try:
            async with session_factory() as session:
                db_instance = await session.get(ModelInstance, instance_id)
                update = ModelInstanceUpdate.model_validate(
                    {
                        "name": db_instance.name,
                        "model_id": db_instance.model_id,
                        "model_name": db_instance.model_name,
                        "source": db_instance.source,
                        "huggingface_repo_id": db_instance.huggingface_repo_id,
                        "state": ModelInstanceStateEnum.RUNNING,
                    }
                )
                routes._preserve_managed_fields(
                    db_instance,
                    update,
                    legacy=(mode == "group_recovery"),
                )
                # Confirm _preserve_managed_fields aliased the stored JSON object.
                assert update.distributed_servers is db_instance.distributed_servers

                await routes._validate_and_sync_non_worker_update(
                    session, db_instance, update
                )
                assert update.distributed_servers is not db_instance.distributed_servers

                statements.clear()
                await db_instance.update(session, update, auto_commit=False)
                await session.flush()
                await session.commit()

            assert any(
                "UPDATE model_instances" in stmt and "distributed_servers" in stmt
                for stmt in statements
            )

            async with session_factory() as verify_session:
                persisted = await verify_session.get(ModelInstance, instance_id)
                sub = persisted.distributed_servers.subordinate_workers[0]
                assert sub.worker_name == "worker-11"
                assert sub.worker_ip == "10.0.0.11"
                assert sub.worker_ifname == "eth1"
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)
    finally:
        await engine.dispose()
