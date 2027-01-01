from copy import deepcopy
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    InternalServerErrorException,
    NotFoundException,
    register_handlers,
)
from gpustack.routes import model_revisions as routes
from gpustack.routes import models as model_routes
from gpustack.schemas.model_revisions import ModelRevision, ModelRollbackRequest
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    RequestPriorityModeEnum,
    ModelUpdate,
    PDRevisionState,
    PDRevisionStatus,
    RoleSpec,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.model_revisions import deployment_spec
from gpustack.server.deps import get_session, get_tenant_context


@pytest.fixture
def setup(monkeypatch):
    model = Model(
        id=1,
        name="current-name",
        source="huggingface",
        huggingface_repo_id="org/current",
        backend="vLLM",
        owner_principal_id=5,
        cluster_id=7,
        revision_history_limit=2,
        description="current description",
        env={"EXAMPLE": "current"},
    )
    session = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
        execute=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(first=lambda: None)),
    )
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))
    latest = ModelRevision(id=3, model_id=1, revision=3, spec=deployment_spec(model))
    target = ModelRevision(
        id=1,
        model_id=1,
        revision=1,
        spec={**deployment_spec(model), "env": {"EXAMPLE": "historical"}},
    )
    monkeypatch.setattr(routes, "lock_model", AsyncMock(return_value=model))
    monkeypatch.setattr(routes, "prepare_history_read", AsyncMock())
    monkeypatch.setattr(routes, "ensure_baseline", AsyncMock(return_value=latest))
    monkeypatch.setattr(routes, "_find_revision", AsyncMock(return_value=target))
    return SimpleNamespace(
        model=model, session=session, ctx=ctx, latest=latest, target=target
    )


@pytest.mark.asyncio
async def test_preview_only_compares_configuration(setup, monkeypatch):
    validate = AsyncMock(
        side_effect=AssertionError("preview must not validate deployment")
    )
    monkeypatch.setattr(model_routes, "validate_model_in", validate)
    result = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert result.changed
    assert [change.field for change in result.changes] == ["env"]
    assert result.current_revision == 3
    assert result.target_revision == 1
    validate.assert_not_awaited()
    assert "valid" not in result.model_dump()
    assert "errors" not in result.model_dump()


@pytest.mark.asyncio
async def test_rollback_compares_frozen_plans_without_exposing_them(setup):
    setup.target.spec = deepcopy(setup.latest.spec)
    setup.target.plan = {"schema_version": 1, "env": {"TOKEN": "fixture-secret"}}
    setup.latest.plan = {"schema_version": 1, "env": {"TOKEN": "replacement-secret"}}
    body = ModelRollbackRequest(target_revision=1)
    preview = await routes.preview_model_rollback(setup.session, setup.ctx, 1, body)
    detail = await routes.get_model_revision(setup.session, setup.ctx, 1, 1)

    assert preview.changed and preview.plan_changed
    assert not preview.changes
    assert "fixture-secret" not in preview.model_dump_json()
    assert "fixture-secret" not in detail.model_dump_json()


@pytest.mark.asyncio
async def test_rollback_rejects_changed_apply_state(setup, monkeypatch):
    setup.model.pd_revision_state = PDRevisionState()
    read_status = AsyncMock(
        side_effect=[
            PDRevisionStatus(saved_revision=3, running_revision=2),
            PDRevisionStatus(saved_revision=3, running_revision=2, target_revision=3),
        ]
    )
    monkeypatch.setattr(routes, "pd_revision_status", read_status)
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.running_revision == 2
    assert preview.apply_target_revision is None

    with pytest.raises(ConflictException) as changed:
        await routes.rollback_model(
            setup.session,
            setup.ctx,
            1,
            ModelRollbackRequest(
                target_revision=preview.target_revision,
                expected_saved_revision=preview.current_revision,
                expected_running_revision=preview.running_revision,
                expected_target_revision=preview.apply_target_revision,
            ),
        )
    assert "Refresh the rollback preview" in changed.value.message


@pytest.mark.asyncio
async def test_versioned_pd_rollback_requires_a_historical_plan(setup):
    setup.latest.plan = {}
    setup.target.spec["disaggregation"] = {"mode": "vllm-nixl"}
    with pytest.raises(ConflictException) as missing:
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    assert "no recorded execution plan" in missing.value.message


@pytest.mark.asyncio
async def test_display_omits_nulls_but_rollback_clears_from_stored_snapshot(
    setup, monkeypatch
):
    setup.target.spec["env"] = None
    original = deepcopy(setup.target.spec)
    detail = await routes.get_model_revision(setup.session, setup.ctx, 1, 1)
    assert "env" not in detail.spec
    assert "image_name" not in detail.spec
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.current["env"] == {"EXAMPLE": "current"}
    assert "env" not in preview.desired
    assert [(change.field, change.desired) for change in preview.changes] == [
        ("env", None)
    ]
    assert preview.changed
    assert setup.target.spec == original

    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert save.await_args.args[3].env is None
    assert setup.target.spec == original


@pytest.mark.asyncio
async def test_rollback_uses_stored_spec_preserving_live_identity(setup, monkeypatch):
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    update = save.await_args.args[3]
    assert update.env == {"EXAMPLE": "historical"}
    assert update.name == "current-name"
    assert update.owner_principal_id == 5
    assert update.cluster_id == 7
    assert update.description == "current description"
    assert update.revision_history_limit == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["generic_proxy", "env", "replicas", "backend"])
async def test_missing_snapshot_field_preserves_live_value_in_preview_and_rollback(
    setup, monkeypatch, missing
):
    setup.model.generic_proxy = True
    setup.model.replicas = 3
    setup.target.spec = deployment_spec(setup.model)
    setup.target.spec.pop(missing)
    original = deepcopy(setup.target.spec)
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert not preview.changed
    assert preview.current == preview.desired
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert getattr(save.await_args.args[3], missing) == getattr(setup.model, missing)
    assert setup.target.spec == original


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, ""])
@pytest.mark.parametrize("filename,expected", [(None, "vLLM"), ("old.gguf", "Custom")])
async def test_rollback_restores_legacy_backend_from_target_source(
    setup, monkeypatch, backend, filename, expected
):
    setup.model.backend = "SGLang"
    setup.target.spec.update(backend=backend, huggingface_filename=filename)
    body = ModelRollbackRequest(target_revision=1)
    preview = await routes.preview_model_rollback(setup.session, setup.ctx, 1, body)
    assert preview.desired["backend"] == expected
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(setup.session, setup.ctx, 1, body)
    assert save.await_args.args[3].backend == expected
    assert setup.target.spec["backend"] == backend


@pytest.mark.asyncio
async def test_generic_proxy_is_previewed_and_restored(setup, monkeypatch):
    setup.target.spec["generic_proxy"] = True
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.desired["generic_proxy"] is True
    assert "generic_proxy" in {change.field for change in preview.changes}
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert save.await_args.args[3].generic_proxy is True


@pytest.mark.asyncio
async def test_direct_rollback_initializes_baseline_before_target_lookup(
    setup, monkeypatch
):
    setup.latest.revision = 1
    calls = []

    async def baseline(*args):
        calls.append("baseline")
        return setup.latest

    async def find(*args, **kwargs):
        assert calls == ["baseline"]
        assert kwargs == {"for_update": True}
        return setup.latest

    monkeypatch.setattr(routes, "ensure_baseline", baseline)
    monkeypatch.setattr(routes, "_find_revision", find)
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    save.assert_awaited_once()


@pytest.fixture
def history_app(setup):
    app = FastAPI()
    app.include_router(routes.router, prefix="/models")
    register_handlers(app)
    app.dependency_overrides[get_tenant_context] = lambda: setup.ctx
    app.dependency_overrides[get_session] = lambda: setup.session
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped_cluster_id", [None, 7])
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/models/1/revisions"),
        ("GET", "/models/1/revisions/1"),
        ("POST", "/models/1/rollback-preview"),
        ("POST", "/models/1/rollback"),
        ("DELETE", "/models/1/revisions/1"),
    ],
)
async def test_system_principals_cannot_access_history(
    setup, history_app, method, path, scoped_cluster_id
):
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.scoped_cluster_id = scoped_cluster_id
    async with AsyncClient(
        transport=ASGITransport(app=history_app), base_url="http://test"
    ) as client:
        response = await client.request(method, path, json={"target_revision": 1})
    assert response.status_code == 403
    routes.prepare_history_read.assert_not_awaited()
    routes.lock_model.assert_not_awaited()
    routes._find_revision.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorized_user_can_read_saved_configuration(setup, history_app):
    setup.target.created_by = 99
    setup.session.exec = AsyncMock()
    async with AsyncClient(
        transport=ASGITransport(app=history_app), base_url="http://test"
    ) as client:
        response = await client.get("/models/1/revisions/1")
    assert response.status_code == 200
    assert response.json()["spec"]["env"] == {"EXAMPLE": "historical"}
    assert response.json()["created_by"] == 99
    assert response.json()["plan"] is None
    assert set(response.json()) == {
        "id",
        "model_id",
        "revision",
        "created_at",
        "created_by",
        "spec",
        "plan",
    }
    setup.session.exec.assert_not_awaited()
    routes.prepare_history_read.assert_awaited_once_with(setup.session, setup.ctx, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    routes._find_revision.assert_awaited_once_with(setup.session, 1, 1)
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_reading_pruned_revision_returns_not_found(setup, monkeypatch):
    monkeypatch.setattr(
        routes, "_find_revision", AsyncMock(side_effect=NotFoundException())
    )
    with pytest.raises(NotFoundException):
        await routes.get_model_revision(setup.session, setup.ctx, 1, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("for_update", [False, True])
async def test_revision_lookup_locks_only_when_requested(for_update):
    from sqlalchemy.dialects import mysql, postgresql

    item = ModelRevision(model_id=1, revision=2, spec={})
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(one_or_none=lambda: item))
    )
    assert await routes._find_revision(session, 1, 2, for_update=for_update) is item
    statement = session.exec.await_args.args[0]
    for dialect in (mysql.dialect(), postgresql.dialect()):
        assert ("FOR UPDATE" in str(statement.compile(dialect=dialect))) == for_update


def test_history_is_mounted_only_in_user_management_routes():
    from gpustack.routes.routes import model_routers, tenant_routers

    assert all(item["router"] is not routes.router for item in model_routers)
    assert any(item["router"] is routes.router for item in tenant_routers)
    assert all(
        getattr(route, "endpoint", None)
        not in {item.endpoint for item in routes.router.routes}
        for route in model_routes.router.routes
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["backend", "roles"])
async def test_rollback_restarts_when_legacy_spelling_changes_the_engine(
    setup, save_boundary, monkeypatch, field
):
    setup.model.request_priority_mode = RequestPriorityModeEnum.AUTO
    setup.model.backend = "vLLM"
    if field == "roles":
        setup.model.roles = [RoleSpec(name="decode", backend="vLLM")]
    setup.target.spec = deployment_spec(setup.model)
    if field == "roles":
        setup.target.spec["roles"][0]["backend"] = "vllm"
    else:
        setup.target.spec["backend"] = "vllm"
    restart = AsyncMock()
    monkeypatch.setattr(model_routes, "_restart_after_save", restart)

    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )

    restart.assert_awaited_once()


@pytest.mark.asyncio
async def test_noop_rollback_still_uses_update_validation(setup, monkeypatch):
    setup.target.spec = deployment_spec(setup.model)
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    save.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_target_does_not_update(setup, monkeypatch):
    monkeypatch.setattr(
        routes, "_find_revision", AsyncMock(side_effect=NotFoundException())
    )
    save = AsyncMock()
    monkeypatch.setattr(model_routes, "save_model_update", save)
    with pytest.raises(NotFoundException):
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    save.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_malformed_snapshot_error_does_not_include_input(setup, monkeypatch):
    setup.target.spec["env"] = ["fixture-sensitive-input"]
    with pytest.raises(BadRequestException) as error:
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    assert "fixture-sensitive-input" not in error.value.message


@pytest.mark.asyncio
async def test_latest_cannot_be_deleted(setup, monkeypatch):
    monkeypatch.setattr(routes, "_find_revision", AsyncMock(return_value=setup.latest))
    with pytest.raises(ConflictException):
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 3)
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    ["running_revision_id", "target_revision_id", "last_successful_revision_id"],
)
async def test_referenced_revision_cannot_be_deleted(setup, field):
    setup.model.pd_revision_state = PDRevisionState(**{field: setup.target.id})
    with pytest.raises(ConflictException):
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_old_revision_is_deleted_and_committed(setup):
    result = await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)
    assert result.status_code == 204
    assert setup.session.execute.await_args.args[0].compile().params == {"id_1": 1}
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_revision_bound_to_a_live_instance_cannot_be_deleted(setup):
    setup.session.exec.return_value = SimpleNamespace(first=lambda: setup.target.id)

    with pytest.raises(ConflictException) as conflict:
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)

    assert "model instance" in conflict.value.message
    query = setup.session.exec.await_args.args[0]
    assert "model_instances.deleted_at IS NULL" in str(query)
    assert query.compile().params["model_id_1"] == setup.model.id
    assert query.compile().params["pd_revision_id_1"] == setup.target.id
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler,args",
    [
        (routes.list_model_revisions, {"page": 1, "perPage": 10}),
        (routes.get_model_revision, {"revision": 1}),
        (
            routes.preview_model_rollback,
            {"body": ModelRollbackRequest(target_revision=1)},
        ),
        (routes.rollback_model, {"body": ModelRollbackRequest(target_revision=1)}),
        (routes.delete_model_revision, {"revision": 1}),
    ],
)
async def test_every_history_endpoint_checks_parent_before_reading_history(
    setup, monkeypatch, handler, args
):
    monkeypatch.setattr(
        routes, "lock_model", AsyncMock(side_effect=NotFoundException())
    )
    monkeypatch.setattr(
        routes, "prepare_history_read", AsyncMock(side_effect=NotFoundException())
    )
    with pytest.raises(NotFoundException):
        await handler(setup.session, setup.ctx, 1, **args)
    routes.ensure_baseline.assert_not_awaited()
    routes._find_revision.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_uses_standard_pagination_without_spec_or_extra_metadata(
    setup, monkeypatch
):
    record = setup.latest.model_dump(exclude={"spec"})
    record["created_by"] = 99
    results = [
        SimpleNamespace(one=lambda: 1),
        SimpleNamespace(all=lambda: [SimpleNamespace(_mapping=record)]),
    ]
    setup.session.exec = AsyncMock(side_effect=results)
    result = await routes.list_model_revisions(
        setup.session, setup.ctx, 1, page=1, perPage=10
    )
    assert set(result.model_dump()) == {"items", "pagination"}
    assert set(result.items[0].model_dump()) == {
        "id",
        "model_id",
        "revision",
        "created_at",
        "created_by",
    }
    assert result.pagination.total == 1
    assert result.items[0].created_by == 99
    assert "model_revisions.spec" not in str(setup.session.exec.await_args.args[0])
    assert "principals" not in str(setup.session.exec.await_args.args[0])
    routes.prepare_history_read.assert_awaited_once_with(setup.session, setup.ctx, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    setup.session.commit.assert_not_awaited()
    for call in setup.session.exec.await_args_list:
        assert "FOR UPDATE" not in str(call.args[0])


@pytest.fixture
def save_boundary(setup, monkeypatch):
    monkeypatch.setattr(
        model_routes, "ensure_baseline", AsyncMock(return_value=setup.latest)
    )
    monkeypatch.setattr(
        model_routes, "_apply_model_update", AsyncMock(return_value=setup.model)
    )
    monkeypatch.setattr(
        model_routes, "record_update", AsyncMock(return_value=setup.latest)
    )
    monkeypatch.setattr(model_routes, "revoke_model_access_cache", AsyncMock())
    return ModelUpdate.model_validate(setup.model.model_dump())


@pytest.mark.asyncio
async def test_save_records_history_before_commit(setup, save_boundary, monkeypatch):
    calls = []

    async def record(*args):
        calls.append("history")

    async def commit():
        calls.append("commit")

    monkeypatch.setattr(model_routes, "record_update", record)
    setup.session.commit.side_effect = commit
    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )
    assert calls == ["history", "commit"]
    setup.session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 1])
async def test_bound_pd_cannot_change_clusters_without_new_preview(
    setup,
    save_boundary,
    replicas,
):
    setup.model.replicas = replicas
    setup.model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    setup.model.pd_revision_state = PDRevisionState(last_successful_revision_id=2)
    save_boundary.disaggregation = setup.model.disaggregation
    save_boundary.cluster_id = setup.model.cluster_id + 1

    with pytest.raises(ConflictException) as conflict:
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, save_boundary
        )

    assert "before changing its cluster" in conflict.value.message
    model_routes._apply_model_update.assert_not_awaited()
    setup.session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_rollback_audits_the_actual_commit(setup, save_boundary, caplog):
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")

    async def commit():
        assert not caplog.records

    setup.session.commit.side_effect = commit
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )

    setup.session.commit.assert_awaited_once()
    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "gpustack.api.management_audit"
    ]
    assert len(events) == 1
    event = events[0]
    assert event["action"] == "model.rollback"
    assert event["result"] == "committed"
    assert event["actor_id"] == 99
    assert event["tenant_id"] == 5
    assert event["resource_id"] == 1
    assert event["target_revision"] == 1
    assert "historical" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_stage", ["validation", "history", "commit"])
async def test_failed_update_rolls_back_without_logging_payload(
    setup, save_boundary, monkeypatch, failing_stage, caplog
):
    failure = ValueError("fixture-sensitive-input")
    if failing_stage == "validation":
        model_routes._apply_model_update.side_effect = BadRequestException(
            message="Invalid configuration"
        )
        expected = BadRequestException
    elif failing_stage == "history":
        model_routes.record_update.side_effect = failure
        expected = InternalServerErrorException
    else:
        setup.session.commit.side_effect = failure
        expected = InternalServerErrorException
    with pytest.raises(expected) as error:
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, save_boundary
        )
    setup.session.rollback.assert_awaited_once()
    model_routes.revoke_model_access_cache.assert_not_awaited()
    assert "fixture-sensitive-input" not in error.value.message
    assert "fixture-sensitive-input" not in caplog.text
    if failing_stage == "validation":
        model_routes.record_update.assert_not_awaited()
    else:
        assert "in save_model_update" in caplog.text
        assert "ValueError" in caplog.text


@pytest.mark.asyncio
async def test_create_failure_logs_stack_without_payload(setup, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    monkeypatch.setattr(
        model_routes, "_resolve_target_org", AsyncMock(return_value=(5, None))
    )
    monkeypatch.setattr(model_routes, "_check_model_create", AsyncMock())
    monkeypatch.setattr(model_routes, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(
        model_routes,
        "_persist_model_create",
        AsyncMock(side_effect=ValueError("fixture-sensitive-input")),
    )
    with pytest.raises(InternalServerErrorException) as error:
        await model_routes.create_model(
            setup.session,
            setup.ctx,
            ModelCreate.model_validate(setup.model.model_dump()),
        )
    setup.session.rollback.assert_awaited_once()
    assert "fixture-sensitive-input" not in caplog.text
    assert "fixture-sensitive-input" not in error.value.message
    assert "in create_model" in caplog.text
    assert "ValueError" in caplog.text
    event = json.loads(
        next(
            record.getMessage()
            for record in caplog.records
            if record.name == "gpustack.api.management_audit"
        )
    )
    assert event["action"] == "model.create"
    assert event["result"] == "failed"
    assert event["status_code"] == 500


@pytest.mark.asyncio
async def test_rollback_passes_the_stored_plan_to_transactional_write(
    setup, save_boundary, monkeypatch
):
    setup.target.spec = deepcopy(setup.latest.spec)
    setup.target.spec["disaggregation"] = {"mode": "vllm-nixl"}
    setup.target.plan = {"schema_version": 1, "recipe_revision": 1}
    from gpustack.schemas.models import PDRevisionState

    setup.latest.plan = {"schema_version": 1, "recipe_revision": 2}
    setup.model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    setup.model.pd_revision_state = PDRevisionState()
    monkeypatch.setattr(routes, "_assert_rollback_plan_executable", lambda *_: None)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    commit_plan = model_routes.record_update.await_args.kwargs
    assert commit_plan["plan"] == setup.target.plan
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_runtime_write_does_not_create_history(
    setup, save_boundary, monkeypatch
):
    from gpustack.schemas.models import ModelInstance

    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(id=5, cluster_id=setup.model.cluster_id)
    save_boundary.meta = {"max_model_len": 8192}
    monkeypatch.setattr(
        ModelInstance,
        "all_by_fields",
        AsyncMock(
            return_value=[SimpleNamespace(worker_id=5, distributed_servers=None)]
        ),
    )
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(model_routes, "ModelService", lambda session: service)
    projection = AsyncMock(
        side_effect=AssertionError("runtime writes need no snapshot")
    )
    monkeypatch.setattr(model_routes, "deployment_spec", projection)
    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )
    service.update.assert_awaited_once_with(
        setup.model, {"meta": save_boundary.meta}, auto_commit=False
    )
    model_routes.ensure_baseline.assert_not_awaited()
    model_routes.record_update.assert_not_awaited()
    projection.assert_not_called()
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_id, deleted, allowed",
    [
        (5, False, True),
        (6, False, True),
        (7, False, False),
        (5, True, False),
    ],
)
async def test_non_pd_worker_metadata_requires_active_instance_membership(
    setup, save_boundary, monkeypatch, worker_id, deleted, allowed
):
    from datetime import datetime, timezone
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstance,
        ModelInstanceSubordinateWorker,
    )

    setup.model.backend_version = None
    setup.model.image_name = None
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(
        id=worker_id,
        cluster_id=setup.model.cluster_id,
        deleted_at=datetime.now(timezone.utc) if deleted else None,
    )
    save_boundary.meta = {"max_model_len": 8192}
    save_boundary.backend_version = "0.9.1"
    member = SimpleNamespace(
        worker_id=5,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=6)]
        ),
    )
    monkeypatch.setattr(
        ModelInstance, "all_by_fields", AsyncMock(return_value=[member])
    )
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(model_routes, "ModelService", lambda session: service)

    if allowed:
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, save_boundary
        )
        service.update.assert_awaited_once_with(
            setup.model,
            {"meta": save_boundary.meta, "backend_version": "0.9.1"},
            auto_commit=False,
        )
        setup.session.commit.assert_awaited_once()
    else:
        with pytest.raises(ForbiddenException):
            await model_routes.save_model_update(
                setup.session, setup.ctx, setup.model, save_boundary
            )
        service.update.assert_not_awaited()
        setup.session.commit.assert_not_awaited()
        setup.session.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mandate", [None, "strict"])
async def test_import_update_records_before_route_side_effects(
    config, setup, monkeypatch, mandate
):
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    setup.model.scheduler_validation = "warn"
    setup.model.roles = [
        RoleSpec(name="prefill", scheduler_validation="warn"),
        RoleSpec(name="decode", scheduler_validation="strict"),
    ]
    monkeypatch.setattr(
        model_routes, "ensure_baseline", AsyncMock(return_value=setup.latest)
    )
    record = AsyncMock()
    monkeypatch.setattr(model_routes, "record_update", record)

    async def update(model, source, **kwargs):
        for key, value in source.items():
            setattr(model, key, value)

    service = SimpleNamespace(update=AsyncMock(side_effect=update))
    monkeypatch.setattr(model_routes, "ModelService", lambda _: service)
    monkeypatch.setattr(model_routes, "_own_model_routes", AsyncMock(return_value=[]))
    entry = setup.model.model_dump(exclude={"scheduler_validation"})
    entry.update(
        env={"EXAMPLE": "new"},
        roles=[
            {"name": "decode", "scheduler_validation": None},
            {"name": "prefill"},
            {"name": "encoder", "scheduler_validation": "warn"},
        ],
    )
    request = ModelCreate.model_validate(entry)
    before = deepcopy(deployment_spec(setup.model))
    await model_routes._persist_model_update(setup.session, setup.model, request, 99)
    assert record.await_args.args[2] == before
    assert record.await_args.args[4] == 99
    assert setup.model.env == {"EXAMPLE": "new"}
    assert setup.model.scheduler_validation == ("warn" if mandate else None)
    assert [role.scheduler_validation for role in setup.model.roles] == (
        ["strict", "warn", None] if mandate else [None, None, "warn"]
    )
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("member_revision", [2, 3, 1, None])
async def test_worker_report_on_bound_plan_only_updates_metadata(
    setup, monkeypatch, member_revision
):
    from gpustack.schemas.models import (
        DECISION_IMAGE_INPUT_META_KEY,
        ModelInstance,
        PDRevisionState,
    )

    setup.model.pd_revision_state = PDRevisionState(
        running_revision_id=2, target_revision_id=3, execution_id="qa"
    )
    setup.model.scheduler_validation = "warn"
    setup.model.roles = [RoleSpec(name="prefill", scheduler_validation="warn")]
    setup.model.meta = {
        'user_note': 'saved after the worker read the model',
        DECISION_IMAGE_INPUT_META_KEY: 'images',
        'max_model_len': 1024,
    }
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(id=5, cluster_id=setup.model.cluster_id)
    member = SimpleNamespace(pd_revision_id=member_revision)
    members = AsyncMock(return_value=[member])
    monkeypatch.setattr(ModelInstance, "all_by_fields", members)
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(model_routes, "ModelService", lambda session: service)
    payload = ModelUpdate.model_validate(
        {
            **setup.model.model_dump(),
            "backend_version": "reported",
            "scheduler_validation": "strict",
            "roles": [{"name": "prefill", "scheduler_validation": None}],
            "meta": {"max_model_len": 2048, DECISION_IMAGE_INPUT_META_KEY: "assets"},
        }
    )

    if member_revision in (2, 3):
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, payload
        )
        service.update.assert_awaited_once_with(
            setup.model,
            {"meta": {**setup.model.meta, "max_model_len": 2048}},
            auto_commit=False,
        )
        assert setup.model.scheduler_validation == "warn"
        assert setup.model.roles[0].scheduler_validation == "warn"
        setup.session.commit.assert_awaited_once()
    else:
        with pytest.raises(ForbiddenException) as forbidden:
            await model_routes.save_model_update(
                setup.session, setup.ctx, setup.model, payload
            )
        assert "no member" in forbidden.value.message
        service.update.assert_not_awaited()
        setup.session.commit.assert_not_awaited()
        setup.session.rollback.assert_awaited_once()
    members.assert_awaited_once_with(
        setup.session,
        fields={"model_id": setup.model.id, "worker_id": 5, "deleted_at": None},
    )


@pytest.mark.asyncio
async def test_pd_worker_metadata_rejects_deleted_worker(setup, monkeypatch):
    from datetime import datetime, timezone
    from gpustack.schemas.models import ModelInstance, PDRevisionState

    setup.model.pd_revision_state = PDRevisionState(
        running_revision_id=2, execution_id="qa"
    )
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(
        id=5,
        cluster_id=setup.model.cluster_id,
        deleted_at=datetime.now(timezone.utc),
    )
    members = AsyncMock()
    monkeypatch.setattr(ModelInstance, "all_by_fields", members)
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(model_routes, "ModelService", lambda session: service)
    payload = ModelUpdate.model_validate(
        {**setup.model.model_dump(), "meta": {"max_model_len": 2048}}
    )

    with pytest.raises(ForbiddenException):
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, payload
        )
    members.assert_not_awaited()
    service.update.assert_not_awaited()
    setup.session.commit.assert_not_awaited()
    setup.session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_metadata_merges_serialize_on_sqlite_without_lost_update(
    setup, monkeypatch
):
    import asyncio
    from gpustack.schemas.models import ModelInstance, PDRevisionState

    setup.model.pd_revision_state = PDRevisionState(
        running_revision_id=2, target_revision_id=None, execution_id="qa"
    )
    setup.model.meta = {"initial": 1}
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(id=5, cluster_id=setup.model.cluster_id)
    monkeypatch.setattr(
        ModelInstance,
        "all_by_fields",
        AsyncMock(return_value=[SimpleNamespace(pd_revision_id=2)]),
    )

    committed = {"meta": dict(setup.model.meta)}

    def make_session():
        sess = SimpleNamespace(
            bind=SimpleNamespace(dialect=SimpleNamespace(name="sqlite")),
            rollback=AsyncMock(),
            commit=AsyncMock(),
        )

        async def exec_select(_stmt):
            fresh = setup.model.model_copy(update={"meta": dict(committed["meta"])})
            return SimpleNamespace(one_or_none=lambda: fresh)

        sess.exec = AsyncMock(side_effect=exec_select)
        return sess

    class FakeModelService:
        def __init__(self, _session):
            pass

        async def update(self, model, values, auto_commit=False):
            await asyncio.sleep(0.01)
            committed["meta"] = dict(values["meta"])
            model.meta = dict(values["meta"])

    monkeypatch.setattr(model_routes, "ModelService", FakeModelService)

    p1 = ModelUpdate.model_validate(
        {**setup.model.model_dump(), "meta": {"worker_a": "ok"}}
    )
    p2 = ModelUpdate.model_validate(
        {**setup.model.model_dump(), "meta": {"worker_b": "ok"}}
    )

    await asyncio.gather(
        model_routes.save_model_update(make_session(), setup.ctx, setup.model, p1),
        model_routes.save_model_update(make_session(), setup.ctx, setup.model, p2),
    )

    assert committed["meta"] == {"initial": 1, "worker_a": "ok", "worker_b": "ok"}


@pytest.mark.asyncio
async def test_update_model_rolls_back_pre_lock_probe_snapshot_before_locking(
    setup, monkeypatch
):
    from gpustack.schemas.models import PDPlanCommit
    from gpustack.server.pd.mode_resolver import PDModelProbe

    events = []
    pre_probe = PDModelProbe(
        image_input_checked=True,
        image_input_supported=True,
        layout_config_checked=True,
    )

    async def fake_probe(session, ctx, model_id, incoming):
        events.append("probe")
        return pre_probe if incoming.pd_plan_commit is not None else None

    async def fake_rollback():
        events.append("rollback")

    async def fake_lock(session, ctx, model_id):
        events.append("lock_model")
        return setup.model

    async def fake_save(session, ctx, model, incoming, **kwargs):
        events.append("save_model_update")
        return model

    setup.session.rollback = AsyncMock(side_effect=fake_rollback)
    monkeypatch.setattr(model_routes, "_prepare_model_update_pd_probe", fake_probe)
    monkeypatch.setattr(model_routes, "lock_model", fake_lock)
    monkeypatch.setattr(model_routes, "save_model_update", fake_save)

    # With pd_plan_commit: rolls back pre-lock read transaction before lock_model.
    with_commit = ModelUpdate.model_validate(
        {
            **setup.model.model_dump(),
            "pd_plan_commit": PDPlanCommit(preview_token="tok"),
        }
    )
    await model_routes.update_model(setup.session, setup.ctx, 1, with_commit)
    assert events == ["probe", "rollback", "lock_model", "save_model_update"]

    # Without pd_plan_commit: no pre-lock read ran, so rollback is not called.
    events.clear()
    without_commit = ModelUpdate.model_validate(setup.model.model_dump())
    await model_routes.update_model(setup.session, setup.ctx, 1, without_commit)
    assert events == ["probe", "lock_model", "save_model_update"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_mode, after_mode, restarts",
    [
        (RequestPriorityModeEnum.OFF, RequestPriorityModeEnum.AUTO, True),
        (RequestPriorityModeEnum.AUTO, RequestPriorityModeEnum.OFF, True),
        # Not named by the edit, or named as it stands: nothing to restart for.
        (RequestPriorityModeEnum.OFF, None, False),
        (RequestPriorityModeEnum.AUTO, RequestPriorityModeEnum.AUTO, False),
    ],
)
async def test_a_changed_request_priority_mode_restarts_the_deployment(
    setup, save_boundary, monkeypatch, before_mode, after_mode, restarts
):
    """The mode reaches the engine's command. An instance started under the
    old mode and a gateway translating under the new one disagree in a way
    that fails requests, so the change restarts rather than waiting for the
    stale members to be retired in turn."""
    setup.model.replicas = 1
    setup.model.request_priority_mode = before_mode
    if after_mode is not None:
        save_boundary.request_priority_mode = after_mode
    restart_after_save = AsyncMock()
    monkeypatch.setattr(model_routes, "_restart_after_save", restart_after_save)

    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )

    assert restart_after_save.await_count == (1 if restarts else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, edit, restarts",
    [
        # With the mode on, an edit to the engine's command may turn
        # priority scheduling on or off while the gateway begins translating
        # from the saved words.
        (RequestPriorityModeEnum.AUTO, ["--scheduling-policy", "priority"], True),
        # Off, the gateway translates nothing, so the edit is an ordinary one.
        (RequestPriorityModeEnum.OFF, ["--scheduling-policy", "priority"], False),
        # Named as it stands: nothing changed in the command.
        (RequestPriorityModeEnum.AUTO, None, False),
    ],
)
async def test_an_edit_to_the_engine_command_restarts_with_the_mode_on(
    setup, save_boundary, monkeypatch, mode, edit, restarts
):
    setup.model.replicas = 1
    setup.model.request_priority_mode = mode
    save_boundary.request_priority_mode = mode
    setup.model.backend_parameters = ["--scheduling-policy", "fcfs"].copy()
    save_boundary.backend_parameters = (
        edit if edit is not None else list(setup.model.backend_parameters)
    )
    restart_after_save = AsyncMock()
    monkeypatch.setattr(model_routes, "_restart_after_save", restart_after_save)

    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )

    assert restart_after_save.await_count == (1 if restarts else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, edit, restarts",
    [
        # A disaggregated deployment is entered through its router, which
        # only forwards, so a role's own words start its own engine: an edit
        # to them is an edit to the engine's command.
        (RequestPriorityModeEnum.AUTO, ["--scheduling-policy", "priority"], True),
        # An override removed by the wholesale rewrite changes the engine's
        # command too -- the role falls back to the deployment's words.
        (RequestPriorityModeEnum.AUTO, [], True),
        # Off, the gateway translates nothing, so the edit is an ordinary one.
        (RequestPriorityModeEnum.OFF, ["--scheduling-policy", "priority"], False),
        # Named as it stands: nothing changed in any role's command.
        (RequestPriorityModeEnum.AUTO, None, False),
    ],
)
async def test_an_edit_to_a_roles_engine_command_restarts_with_the_mode_on(
    setup, save_boundary, monkeypatch, mode, edit, restarts
):
    from gpustack.schemas.models import RoleSpec

    setup.model.replicas = 1
    setup.model.request_priority_mode = mode
    save_boundary.request_priority_mode = mode
    setup.model.roles = [
        RoleSpec(name="prefill", backend_parameters=["--scheduling-policy", "fcfs"]),
        RoleSpec(name="decode", backend_parameters=["--scheduling-policy", "fcfs"]),
    ]
    roles = [role.model_copy(deep=True) for role in setup.model.roles]
    if edit is not None:
        for role in roles:
            role.backend_parameters = list(edit)
    save_boundary.roles = roles
    restart_after_save = AsyncMock()
    monkeypatch.setattr(model_routes, "_restart_after_save", restart_after_save)

    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )

    assert restart_after_save.await_count == (1 if restarts else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters, restarts",
    [
        # A role that never wrote parameters inherits the deployment's own,
        # the FCFS policy included. An empty list does not inherit: it
        # clears, the engine loses fcfs, GPUStack's injection takes over,
        # and the gateway follows -- the command changed, so restart.
        ([], True),
        # Naming the absence as it stands keeps the inheritance.
        (None, False),
    ],
)
async def test_a_role_clearing_its_inherited_parameters_restarts(
    setup, save_boundary, monkeypatch, parameters, restarts
):
    """The two spellings of nothing on a role differ where the deployment
    says something: unset inherits the deployment's parameters and an empty
    list opts out of them, which is an edit to the engine's command."""
    from gpustack.schemas.models import RoleSpec

    setup.model.replicas = 1
    setup.model.request_priority_mode = RequestPriorityModeEnum.AUTO
    setup.model.backend_parameters = ["--scheduling-policy", "fcfs"]
    setup.model.roles = [RoleSpec(name="prefill"), RoleSpec(name="decode")]
    save_boundary.request_priority_mode = RequestPriorityModeEnum.AUTO
    save_boundary.backend_parameters = list(setup.model.backend_parameters)
    save_boundary.roles = [
        RoleSpec(name="prefill", backend_parameters=parameters),
        RoleSpec(name="decode", backend_parameters=parameters),
    ]
    restart_after_save = AsyncMock()
    monkeypatch.setattr(model_routes, "_restart_after_save", restart_after_save)

    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )

    assert restart_after_save.await_count == (1 if restarts else 0)


@pytest.mark.asyncio
async def test_list_model_revisions_skips_row_query_for_oversized_page(setup):
    setup.session.exec = AsyncMock(return_value=SimpleNamespace(one=lambda: 3))

    result = await routes.list_model_revisions(
        setup.session,
        setup.ctx,
        1,
        page=999_999_999_999_999_999,
        perPage=20,
    )

    assert result.items == []
    assert result.pagination.page == 999_999_999_999_999_999
    assert result.pagination.perPage == 20
    assert result.pagination.total == 3
    assert result.pagination.totalPage == 1
    assert setup.session.exec.await_count == 1
