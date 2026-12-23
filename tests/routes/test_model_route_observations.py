"""Management reads must not inherit model catalog grants or expose gateway payloads."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import OperationalError

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import model_provider, model_routes
from gpustack.routes.routes import management_router
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session
from gpustack.server.route_observations import usage
from gpustack.server.route_observations.control import (
    describe_control,
    management_control,
)

BASE = "/v2/model-route-observations"
STABLE_SINCE = datetime.now(timezone.utc) - timedelta(hours=1)


def _target(
    route=1, *, active=True, provider=False, backup=False, owner=9, model_id=11
):
    return SimpleNamespace(
        id=5 if backup else 4,
        name="reserve" if backup else "main",
        route_id=route,
        owner_principal_id=owner,
        model_id=None if provider else model_id,
        deployment_id=None if provider else model_id,
        replicas=3,
        ready_replicas=2,
        roles=None,
        role_status=None,
        provider_id=21 if provider else None,
        visible_provider_id=21 if provider else None,
        created_at=STABLE_SINCE,
        assignment_at=None,
        overridden_model_name=None,
        state="active" if active else "unavailable",
        fallback_status_codes=["5xx"] if backup else [],
    )


@pytest.mark.parametrize(
    "targets,flags",
    [
        ([], ["empty"]),
        ([_target()], []),
        ([_target(provider=True)], ["external_unverified"]),
        ([_target(backup=True)], ["no_primary"]),
        ([_target(), _target(backup=True, active=False)], ["backup_unready"]),
        ([_target(active=False), _target(backup=True)], ["primary_unready"]),
        ([_target(active=False), _target()], ["primary_partial"]),
        (
            [_target(active=False), _target(backup=True, active=False)],
            ["no_ready_target", "primary_unready", "backup_unready"],
        ),
        ([_target(), _target(backup=True), _target(backup=True)], ["invalid"]),
    ],
)
def test_control_flags(targets, flags):
    assert describe_control(targets).flags == flags


def test_local_and_external_counts_are_never_merged():
    control = describe_control(
        [_target(active=False), _target(provider=True), _target(backup=True)]
    )
    assert control.flags == ["primary_partial", "external_unverified"]
    assert control.primary.model_dump() == dict(
        local_total=1, local_ready=0, external_total=1, external_enabled=1
    )
    assert control.backup.local_ready == 1


def test_deployments_deduplicate_per_pool_without_changing_eligibility():
    rows = [
        _target(),
        _target(),
        _target(model_id=8),
        _target(provider=True),
        _target(backup=True),
    ]
    managed = management_control(rows)
    assert managed.primary.local_total == 3
    assert [d.model_id for d in managed.primary.deployments] == [8, 11]
    assert [d.model_id for d in managed.backup.deployments] == [11]
    rows[0].ready_replicas = 1
    assert management_control(rows).primary.local_ready == 3
    assert management_control([_target(provider=True)]).primary.deployments == []
    assert management_control([]).backup.deployments == []


@pytest.mark.parametrize(
    "status,expected",
    [
        (None, (2, 6)),
        ({}, (0, 0)),
        (
            {
                "prefill": SimpleNamespace(ready=1, desired=2),
                "decode": SimpleNamespace(ready=2, desired=2),
                "router": SimpleNamespace(ready=1, desired=1),
            },
            (4, 5),
        ),
    ],
)
def test_role_replica_counts_use_live_group_or_spec(status, expected):
    row = _target()
    row.replicas = 1
    row.roles = [SimpleNamespace(replicas=n) for n in (2, 3, 1)]
    row.role_status = status
    (deployed,) = management_control([row]).primary.deployments
    assert (deployed.ready_replicas, deployed.replicas) == expected


@pytest.mark.parametrize("both", [False, True])
def test_unknown_source_is_invalid(both):
    target = _target()
    if both:
        target.provider_id = 3
    else:
        target.model_id = None
    assert describe_control([target]).flags == ["invalid"]


def _route(route_id=1, owner=9, deleted=False):
    now = datetime.now(timezone.utc)
    return ModelRoute(
        id=route_id,
        owner_principal_id=owner,
        name=f"route-{route_id}",
        created_at=STABLE_SINCE,
        updated_at=STABLE_SINCE,
        deleted_at=now if deleted else None,
        meta={"lb": {"private": "hide me"}},
    )


def _result(*items):
    return SimpleNamespace(
        all=lambda: list(items), first=lambda: items[0] if items else None
    )


def _sql(call):
    return str(call.args[0].compile(compile_kwargs={"literal_binds": True}))


@pytest.fixture(scope="module")
def app():
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    return app


@pytest.fixture
def api(app, monkeypatch):
    usage._details.clear()
    usage._recent.clear()
    session = AsyncMock()
    user = SimpleNamespace(
        id=7, name="system/worker/test", kind=PrincipalType.USER, is_admin=False
    )
    ctx = TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=9,
        org_role=OrgRole.OWNER,
    )

    @asynccontextmanager
    async def open_session():
        yield session

    monkeypatch.setattr(model_routes, "async_session", open_session)
    monkeypatch.setattr(model_provider, "async_session", open_session)
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    with TestClient(app) as client:
        yield SimpleNamespace(ctx=ctx, session=session, client=client)
    app.dependency_overrides.clear()
    usage._details.clear()
    usage._recent.clear()


@pytest.mark.parametrize("credential", ["member", "system", "worker"])
def test_operational_endpoints_deny_non_managers(api, credential):
    if credential == "member":
        api.ctx.org_role = OrgRole.MEMBER
    else:
        api.ctx.user.kind = PrincipalType.SYSTEM
        api.ctx.user.id = None if credential == "system" else 7
        api.ctx.current_principal_id = None
        api.ctx.scoped_cluster_id = 2 if credential == "worker" else None
    for path in ("?route_id=1", "/1", "/attention"):
        assert api.client.get(BASE + path).status_code == 403
    api.session.exec.assert_not_awaited()


@pytest.mark.parametrize(
    "route", [None, _route(owner=2), _route(owner=None), _route(deleted=True)]
)
def test_invisible_route_cannot_expose_usage(api, route):
    api.session.exec.return_value = _result(route)
    assert api.client.get(BASE + "/1").status_code == 404
    api.session.exec.assert_awaited_once()


@pytest.mark.parametrize("ids", [[], [0], [-1], [2**31], list(range(1, 102))])
def test_batch_requires_bounded_positive_ids(api, ids):
    response = api.client.get(BASE, params={"route_id": ids})
    assert response.status_code == 422
    api.session.exec.assert_not_awaited()


def test_batch_scopes_parents_deduplicates_and_keeps_empty_routes(api):
    api.session.exec.side_effect = [
        _result((1, 9), (3, 9)),
        _result(_target(), _target(3, owner=10)),
    ]
    response = api.client.get(BASE, params={"route_id": [3, 1, 2, 1]})
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [i["route_id"] for i in items] == [3, 1]
    assert items[0]["control"]["flags"] == ["empty"]
    assert items[1]["control"]["primary"]["local_ready"] == 1
    assert items[1]["control"]["primary"]["deployments"] == [
        {"model_id": 11, "ready_replicas": 2, "replicas": 3}
    ]
    assert set(items[1]) == {"route_id", "control", "usage"}
    assert items[1]["usage"] is None
    parent, target = map(_sql, api.session.exec.await_args_list)
    assert "model_routes.owner_principal_id = 9" in parent
    assert "model_routes.deleted_at IS NULL" in parent
    assert "model_route_targets.deleted_at IS NULL" in target
    assert "target_assignment_changed_at" in target
    assert "updated_at" not in target
    assert "LEFT OUTER JOIN models" in target
    assert "models.deleted_at IS NULL" in target
    assert "models.owner_principal_id = model_routes.owner_principal_id" in target
    assert "models.owner_principal_id = 9" in target
    assert "model_route_targets.route_id IN (3, 1)" in target
    assert "LEFT OUTER JOIN model_providers" in target
    assert "model_providers.deleted_at IS NULL" in target
    assert (
        "model_providers.owner_principal_id = model_routes.owner_principal_id" in target
    )
    assert "model_providers.owner_principal_id = 9" in target


def test_batch_omits_usage_if_control_only_requested(api):
    api.session.exec.side_effect = [
        _result((1, 9)),
        _result(_target(), _target(backup=True, model_id=12)),
    ]
    response = api.client.get(BASE, params={"route_id": 1, "include_usage": False})
    assert response.status_code == 200, response.text
    (item,) = response.json()["items"]
    assert item["control"]["backup"]["local_ready"] == 1
    assert item["usage"] is None
    assert api.session.exec.await_count == 2
    assert "target_assignment_changed_at" not in _sql(api.session.exec.await_args)


def test_batch_reads_usage_once_for_authorized_backup_routes_only(api):
    at = datetime.now(timezone.utc) - timedelta(minutes=2)
    api.session.exec.side_effect = [
        _result((31, 9), (32, 9), (33, 9)),
        _result(
            _target(31),
            _target(31, backup=True, model_id=12),
            _target(32),
            _target(32, backup=True, model_id=12),
            _target(33),
        ),
        _result(
            SimpleNamespace(
                model_route_id=31,
                model_id=12,
                provider_id=None,
                last_at=at,
                has_failure=0,
                invalid_time=0,
                first_start=at,
            )
        ),
    ]
    response = api.client.get(BASE, params={"route_id": [31, 32, 33, 34]})
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [item["route_id"] for item in items] == [31, 32, 33]
    assert datetime.fromisoformat(items[0]["usage"]["last_backup_at"]) == at
    evidence = items[0]["usage"]
    assert datetime.fromisoformat(evidence["end"]) - datetime.fromisoformat(
        evidence["start"]
    ) == timedelta(minutes=15)
    assert items[1]["usage"]["last_backup_at"] is None
    assert all("window" not in item for item in items)
    assert items[2]["usage"] is None
    assert api.session.exec.await_count == 3
    query = _sql(api.session.exec.await_args)
    assert "model_usage_details.model_route_id IN (31, 32)" in query
    assert "model_usage_details.owner_principal_id = 9" in query
    assert "model_usage_details.completed_at" in query
    assert "model_usage_details.api_key_id" not in query
    assert "model_usage_details.request_id" not in query
    api.session.commit.assert_not_awaited()


@pytest.mark.parametrize("unscoped", [True, False])
@pytest.mark.parametrize("provider", [False, True])
def test_invisible_resource_has_no_detail_link(api, unscoped, provider):
    if unscoped:
        api.ctx.current_principal_id = None
        api.ctx.is_platform_admin = True
    missing = _target(route=22, model_id=987665, provider=provider)
    missing.name = "private-target"
    if provider:
        missing.provider_id = 987665
        missing.visible_provider_id = None
    else:
        missing.deployment_id = None
    api.session.exec.side_effect = [
        _result(_route(22)),
        _result(missing, _target(22, backup=True, model_id=12)),
        _result(),
    ]
    response = api.client.get(BASE + "/22")
    assert response.status_code == 200, response.text
    assert "987665" not in response.text
    assert "private-target" not in response.text
    assert response.json()["usage"]["status"] == "partial"
    control = response.json()["control"]
    if not provider:
        assert control["primary"]["deployments"] is None
    assert control["backup"]["deployments"][0]["model_id"] == 12
    table = "model_providers" if provider else "models"
    assert f"{table}.owner_principal_id = model_routes.owner_principal_id" in _sql(
        api.session.exec.await_args_list[1]
    )


def test_storage_failure_is_not_zero_traffic(api):
    api.session.exec.side_effect = OperationalError("", {}, Exception("secret"))
    response = api.client.get(BASE + "?route_id=1")
    assert response.status_code == 503
    assert "secret" not in response.text


@pytest.mark.parametrize("window_minutes", [0, -1, 2, 10, 60, "1.5", "", "all"])
def test_detail_rejects_unsupported_windows_before_querying(api, window_minutes):
    response = api.client.get(BASE + "/49", params={"window_minutes": window_minutes})
    assert response.status_code == 422
    api.session.exec.assert_not_awaited()


@pytest.mark.parametrize("window_minutes", [None, 1, 5, 15])
def test_detail_deduplicates_fallback_without_exposing_identifiers(api, window_minutes):
    at = datetime.now(timezone.utc) - timedelta(seconds=30)
    common = dict(
        request_id="private-request",
        user_id=19,
        api_key_id=17,
        operation="chat",
        provider_id=None,
        started_at=at,
        completed_at=at,
    )
    api.session.exec.side_effect = [
        _result(_route(49)),
        _result(_target(49), _target(49, backup=True, model_id=12)),
        _result(
            SimpleNamespace(**common, model_id=11, status_code=500),
            SimpleNamespace(**common, model_id=12, status_code=200),
        ),
    ]
    params = {} if window_minutes is None else {"window_minutes": window_minutes}
    response = api.client.get(BASE + "/49", params=params)
    assert response.status_code == 200, response.text
    detail = response.json()
    assert set(detail) == {
        "route_id",
        "as_of",
        "control",
        "usage",
        "window",
        "minutes",
        "targets",
    }
    assert detail["window"] == {
        "requests": 1,
        "backup_requests": 1,
        "backup_success": 1,
        "primary_success": 0,
        "no_success": 0,
        "unknown": 0,
    }
    length = window_minutes or 15
    assert len(detail["minutes"]) == length
    start = datetime.fromisoformat(detail["usage"]["start"])
    end = datetime.fromisoformat(detail["usage"]["end"])
    assert end - start == timedelta(minutes=length)
    assert detail["usage"]["limit_reason"] is None
    assert [target["model_id"] for target in detail["targets"]] == [11, 12]
    assert [target["success"] for target in detail["targets"]] == [0, 1]
    assert datetime.fromisoformat(detail["usage"]["last_backup_at"]) == at
    assert datetime.fromisoformat(detail["usage"]["last_primary_at"]) == at
    for secret in ("private-request", "request_id", "api_key_id", "user_id"):
        assert secret not in response.text
    assert api.session.exec.await_count == 3
    query = _sql(api.session.exec.await_args)
    assert "model_usage_details.model_route_id" in query
    assert "model_usage_details.owner_principal_id = 9" in query
    assert "LIMIT 30001" in query
    for name in (
        "user_name",
        "access_key",
        "api_key_name",
        "consumer_name",
    ):
        assert f"model_usage_details.{name}" not in query
    api.session.commit.assert_not_awaited()


@pytest.mark.parametrize("reason", ["volume", "timeout"])
def test_detail_explains_limit_without_reporting_zero_requests(
    api, monkeypatch, reason
):
    monkeypatch.setattr(usage, "_MAX_REPORTS", 1)
    api.session.exec.side_effect = [
        _result(_route(49)),
        _result(_target(49)),
        _result(object(), object()) if reason == "volume" else TimeoutError(),
    ]
    response = api.client.get(BASE + "/49", params={"window_minutes": 5})
    assert response.status_code == 200, response.text
    detail = response.json()
    assert detail["usage"]["status"] == "limited"
    assert detail["usage"]["limit_reason"] == reason
    assert detail["control"]["primary"]["local_ready"] == 1
    assert detail["window"] is None
    assert not detail["minutes"] and not detail["targets"]


def test_attention_counts_cover_all_authorized_routes_and_cursor_rechecks_scope(api):
    keys = _result((2, 9), (1, 9), (3, 9), (4, 9))
    targets = _result(
        _target(1, active=False),
        _target(1, backup=True, model_id=12),
        _target(2, active=False),
        _target(3, provider=True),
        _target(4),
    )
    api.session.exec.side_effect = [
        keys,
        targets,
        _result(_route(1)),
        keys,
        targets,
        _result(_route(2)),
        keys,
        targets,
    ]
    response = api.client.get(BASE + "/attention?limit=1")
    assert response.status_code == 200, response.text
    first = response.json()
    assert first["counts"] == {"total": 2, "control": 2}
    assert first["items"][0]["summary"]["usage"] is None
    assert len(first["items"]) == 1
    assert first["items"][0]["route"]["id"] == 1
    assert (
        first["items"][0]["summary"]["control"]["primary"]["deployments"][0]["model_id"]
        == 11
    )
    assert "hide me" not in response.text
    params = {"limit": 1, "cursor": first["next_cursor"]}
    second = api.client.get(BASE + "/attention", params=params)
    assert second.json()["items"][0]["kind"] == "control"
    assert second.json()["items"][0]["route"]["id"] == 2
    for call in api.session.exec.await_args_list:
        assert "model_usage_details" not in _sql(call)
    api.ctx.current_principal_id = 99
    assert api.client.get(BASE + "/attention", params=params).status_code == 409


def test_attention_page_is_filtered_after_ranking_with_global_counts(api):
    route = _route(2)
    route.created_model_id = 987665
    api.session.exec.side_effect = [
        _result((1, 9), (2, 9), (3, 9)),
        _result(_target(1, active=False), _target(2, active=False), _target(3)),
        _result(route),
    ]
    response = api.client.get(
        BASE + "/attention?kind=control&page=2&perPage=1&model_id=11"
    )
    assert response.status_code == 200, response.text
    assert "model_route_targets.model_id = 11" in _sql(
        api.session.exec.await_args_list[0]
    )
    assert response.json()["counts"]["total"] == 2
    assert response.json()["counts"]["control"] == 2
    assert [i["route"]["id"] for i in response.json()["items"]] == [2]
    assert "987665" not in response.text


def test_linked_route_filters_precede_pagination(api, monkeypatch):
    response = SimpleNamespace(
        items=[], pagination=dict(page=1, perPage=20, total=0, totalPage=0)
    )
    query = AsyncMock(return_value=response)
    monkeypatch.setattr(ModelRoute, "paginated_by_query", query)
    params = {"route_id": 1, "model_id": 11, "provider_id": 21}
    result = api.client.get("/v2/model-routes", params=params)
    assert result.status_code == 200, result.text
    args = query.await_args.kwargs
    assert args["fields"]["id"] == 1
    filters = " ".join(
        str(f.compile(compile_kwargs={"literal_binds": True}))
        for f in args["extra_conditions"]
    )
    assert filters.count("EXISTS") == 2
    assert "model_route_targets.model_id = 11" in filters
    assert "model_route_targets.provider_id = 21" in filters
    assert "model_route_targets.deleted_at IS NULL" in filters
    assert "model_routes.owner_principal_id = 9" in filters
    result = api.client.get("/v2/model-routes", params={**params, "watch": "true"})
    assert result.status_code == 422


def test_provider_deep_link_preserves_tenant_and_deletion_checks(api, monkeypatch):
    query = AsyncMock(
        return_value=SimpleNamespace(
            items=[], pagination=dict(page=1, perPage=20, total=0, totalPage=0)
        )
    )
    monkeypatch.setattr(model_provider.ModelProvider, "paginated_by_query", query)
    response = api.client.get("/v2/model-providers?provider_id=21&name=demo")
    assert response.status_code == 200, response.text
    args = query.await_args.kwargs
    assert args["fields"] == {"id": 21, "name": "demo", "deleted_at": None}
    assert "owner_principal_id" in str(args["extra_conditions"][0])
