"""Every path that writes a deployment refuses a policy nothing can enforce."""

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    HTTPException,
    InternalServerErrorException,
    InvalidException,
)
from gpustack.api.tenant import TenantContext
from gpustack.extension import Plugin, PluginContext
from gpustack.routes import model_revisions as revision_routes
from gpustack.routes import models as routes
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.deployment_document import DeploymentImportRequest
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_revisions import ModelRevision, ModelRollbackRequest
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ModelCreate,
    ModelInstance,
    ModelPublic,
    ModelUpdate,
    RoleSpec,
    ScalingSchedule,
    ScalingScheduleRule,
    ScalingStatus,
    ScalingSummary,
)
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalType,
    platform_principal_id,
)
from gpustack.server import model_write_hooks
from gpustack.server.bus import Event, EventType
from gpustack.server.model_write_hooks import (
    keep_autoscaled_replicas,
    require_autoscaling_available,
)
from gpustack.server.services import ModelService

ORG_ID = platform_principal_id()
POLICY = {"enabled": True, "min_replicas": 1, "max_replicas": 4}
SPEC = {
    "name": "qwen",
    "source": "huggingface",
    "huggingface_repo_id": "org/qwen",
    "backend": "custom",
    "cluster_id": 1,
}
TABLES = [
    table.__table__
    for table in (
        Principal,
        Cluster,
        Model,
        ModelInstance,
        ModelRevision,
        ModelRoute,
        ModelRouteTarget,
        ModelRoutePrincipalLink,
        CapabilityPolicy,
    )
]


class _AutoscalingPlugin(Plugin):
    """Completes a submitted policy and refuses one marked invalid."""

    calls = []

    @classmethod
    async def validate_model_write(cls, ctx, session, model_in, stored_model):
        cls.calls.append((model_in, stored_model))
        policy = model_in.autoscaling_policy
        if policy is None:
            return
        if policy.max_replicas == 99:
            raise InvalidException(message="refused by plugin")
        if policy.max_replicas == 98:
            raise RuntimeError("bug")
        if policy.min_replicas is None:
            policy.min_replicas = stored_model.replicas if stored_model else 1

    @classmethod
    async def enrich_models(cls, ctx, session, models):
        for model in models:
            model.scaling_summary = ScalingSummary(primary_badge=f"M{model.id}")


class _Provider(_AutoscalingPlugin):
    @classmethod
    def capabilities(cls):
        return frozenset({"autoscaling", "resource_pools"})


class _PoolsOnly(_AutoscalingPlugin):
    @classmethod
    def capabilities(cls):
        return frozenset({"resource_pools"})


class _BuiltBeforeCapabilities(_AutoscalingPlugin):
    @classmethod
    def cold_start_gate(cls, ctx):
        return None


def _request(*plugins):
    contexts = {
        name: PluginContext(name=name, app=None, cfg=None, plugin_cls=plugin_cls)
        for name, plugin_cls in plugins
    }
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(plugin_contexts=contexts)),
        headers={},
    )


WITHOUT_PLUGIN = _request()
THIRD_PARTY = _request(("other", _AutoscalingPlugin))
WITH_PLUGIN = _request(("any", _Provider))


def _ctx(kind=PrincipalType.USER):
    return TenantContext(
        user=SimpleNamespace(
            id=9,
            kind=kind,
            is_admin=True,
            name="user",
            worker=SimpleNamespace(id=7, cluster_id=1),
        ),
        is_platform_admin=True,
        current_principal_id=ORG_ID,
        org_role=None,
        accessible_cluster_ids=None,
    )


@pytest_asyncio.fixture
async def session(monkeypatch):
    _AutoscalingPlugin.calls = []
    monkeypatch.setattr(routes, "revoke_model_access_cache", AsyncMock())
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in TABLES:
            await conn.run_sync(table.create)
    async with AsyncSession(engine, expire_on_commit=False) as db:
        db.add(Cluster(id=1, name="c1", owner_principal_id=ORG_ID))
        await db.commit()
        yield db
    await engine.dispose()


async def _stored(session, **values):
    model = Model(id=1, owner_principal_id=ORG_ID, **{**SPEC, **values})
    session.add(model)
    await session.commit()
    return model


async def _row(session):
    statement = select(Model).execution_options(populate_existing=True)
    return (await session.exec(statement)).one_or_none()


async def _reporting_worker(session):
    ctx = _ctx(PrincipalType.SYSTEM)
    session.add(
        ModelInstance(
            name="qwen-1",
            source=SPEC["source"],
            huggingface_repo_id=SPEC["huggingface_repo_id"],
            model_id=1,
            model_name=SPEC["name"],
            cluster_id=SPEC["cluster_id"],
            worker_id=ctx.user.worker.id,
        )
    )
    await session.commit()
    return ctx


def _assert_feature_required(error):
    assert error.value.status_code == 403
    assert error.value.reason == "FEATURE_NOT_AVAILABLE"


def _document(policy="", replicas=0):
    return (
        "- name: qwen\n  source: huggingface\n"
        "  huggingface_repo_id: org/qwen\n  backend: custom\n"
        f"  replicas: {replicas}\n{policy}"
    )


DOCUMENT_POLICY = "  autoscaling_policy:\n    enabled: true\n    max_replicas: 4\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [None, WITHOUT_PLUGIN, THIRD_PARTY])
# An inert policy is refused as well: the field itself is the capability.
@pytest.mark.parametrize("policy", [POLICY, {"enabled": False}, {}])
async def test_create_refuses_a_policy_without_the_plugin(session, request_, policy):
    with pytest.raises(HTTPException) as error:
        await routes.create_model(
            session,
            _ctx(),
            ModelCreate(**SPEC, autoscaling_policy=policy),
            request_,
        )
    _assert_feature_required(error)
    assert await _row(session) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [{}, {"autoscaling_policy": None}])
async def test_create_accepts_a_null_policy_without_the_plugin(session, values):
    await routes.create_model(
        session, _ctx(), ModelCreate(**SPEC, **values), WITHOUT_PLUGIN
    )
    row = await _row(session)
    assert row.autoscaling_policy is None
    assert row.scaling_status is None


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [None, WITHOUT_PLUGIN, THIRD_PARTY])
async def test_update_refuses_a_policy_without_the_plugin(session, request_):
    await _stored(session, replicas=2)
    for update in (
        ModelUpdate(**SPEC, replicas=2, autoscaling_policy=POLICY),
        ModelUpdate(**SPEC, replicas=0, autoscaling_policy={"enabled": False}),
    ):
        with pytest.raises(HTTPException) as error:
            await routes.update_model(session, _ctx(), 1, update, request_)
        _assert_feature_required(error)
    row = await _row(session)
    assert (row.replicas, row.autoscaling_policy) == (2, None)


OFF = {**POLICY, "enabled": False}
PAUSED = {**POLICY, "paused": True}
OBSERVED = {**POLICY, "dry_run": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, submitted, request_, replicas, expected",
    [
        # The form was opened when autoscaling was at 2 replicas.
        (POLICY, POLICY, WITH_PLUGIN, 2, 3),
        (POLICY, {**POLICY, "max_replicas": 8}, WITH_PLUGIN, 2, 3),
        # An explicit stop, and turning autoscaling off.
        (POLICY, POLICY, WITH_PLUGIN, 0, 0),
        (POLICY, OFF, WITH_PLUGIN, 2, 2),
        (POLICY, None, WITH_PLUGIN, 2, 2),
        (None, POLICY, WITH_PLUGIN, 2, 2),
        (OFF, OFF, WITH_PLUGIN, 2, 2),
        # A pause leaves the deployment as it is, unless the edit stops it.
        (POLICY, PAUSED, WITH_PLUGIN, 2, 3),
        (POLICY, PAUSED, WITH_PLUGIN, 5, 3),
        (POLICY, PAUSED, WITH_PLUGIN, 0, 0),
        # An edit that turns autoscaling off does not pause it.
        (POLICY, {**OFF, "paused": True}, WITH_PLUGIN, 2, 2),
        # Nobody else moves the count while autoscaling is paused: during the
        # pause, and with the edit that ends it.
        (PAUSED, PAUSED, WITH_PLUGIN, 2, 2),
        (PAUSED, POLICY, WITH_PLUGIN, 2, 2),
        # The same goes while its decisions are only recorded.
        (OBSERVED, OBSERVED, WITH_PLUGIN, 2, 2),
        (POLICY, OBSERVED, WITH_PLUGIN, 2, 3),
        (POLICY, OBSERVED, WITH_PLUGIN, 0, 0),
        (OBSERVED, POLICY, WITH_PLUGIN, 2, 2),
        # Nothing is installed that would scale it.
        (POLICY, POLICY, WITHOUT_PLUGIN, 2, 2),
    ],
)
async def test_an_edit_does_not_undo_autoscaling(
    session, stored, submitted, request_, replicas, expected
):
    policy = AutoscalingPolicy(**stored) if stored else None
    await _stored(session, replicas=3, autoscaling_policy=policy)
    update = ModelUpdate(
        **SPEC, description="x", replicas=replicas, autoscaling_policy=submitted
    )
    await routes.update_model(session, _ctx(), 1, update, request_)
    row = await _row(session)
    assert (row.description, row.replicas) == ("x", expected)


@pytest.mark.asyncio
async def test_a_stopped_autoscaled_deployment_can_be_started(session):
    policy = AutoscalingPolicy(**POLICY)
    await _stored(session, replicas=0, autoscaling_policy=policy)
    update = ModelUpdate(**SPEC, replicas=2, autoscaling_policy=POLICY)
    await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
    assert (await _row(session)).replicas == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [PAUSED, OBSERVED])
async def test_a_pause_does_not_start_a_deployment_at_zero(session, policy):
    await _stored(session, replicas=0, autoscaling_policy=AutoscalingPolicy(**POLICY))
    update = ModelUpdate(**SPEC, replicas=2, autoscaling_policy=policy)
    await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
    row = await _row(session)
    assert (row.replicas, row.autoscaling_policy.model_dump()) == (
        0,
        AutoscalingPolicy(**policy).model_dump(),
    )


@pytest.mark.asyncio
async def test_autoscaling_resumes_at_the_current_count_when_none_is_submitted(session):
    """A client that only ends the pause leaves ``replicas`` out of the edit, so
    the number its form was opened with cannot replace the current one."""
    await _stored(session, replicas=3, autoscaling_policy=AutoscalingPolicy(**PAUSED))
    update = ModelUpdate(**SPEC, autoscaling_policy=POLICY)
    await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
    row = await _row(session)
    assert (row.replicas, row.autoscaling_policy.paused) == (3, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [True, False])
async def test_a_count_set_while_scaling_is_observed_is_an_edit(session, observed):
    """It is the user's then, so a form opened before must not undo it."""
    policy = AutoscalingPolicy(**(OBSERVED if observed else POLICY))
    await _stored(session, replicas=1, autoscaling_policy=policy)
    await session.execute(text("UPDATE models SET updated_at = '2025-06-01 12:00:00'"))
    await session.commit()
    session.expire_all()
    row = await _row(session)
    before = row.updated_at
    row.replicas = 3
    session.add(row)
    await session.commit()
    session.expire_all()
    assert ((await _row(session)).updated_at != before) is observed


@pytest.mark.asyncio
async def test_a_policy_stored_without_the_mode_is_carried_out(session):
    """Saving it as it is read changes neither the row nor when it was edited."""
    await _stored(session, replicas=1, autoscaling_policy=AutoscalingPolicy(**POLICY))
    old = json.dumps({"enabled": True, "min_replicas": 1, "max_replicas": 4})
    await session.execute(
        text(
            "UPDATE models SET autoscaling_policy = :old, "
            "updated_at = '2025-06-01 12:00:00'"
        ),
        {"old": old},
    )
    await session.commit()
    session.expire_all()
    row = await _row(session)
    assert row.autoscaling_policy.dry_run is False
    before = row.updated_at
    same = AutoscalingPolicy(**row.autoscaling_policy.model_dump())
    update = ModelUpdate(**SPEC, replicas=1, autoscaling_policy=same)
    await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
    session.expire_all()
    assert (await _row(session)).updated_at == before
    stored = await session.execute(text("SELECT autoscaling_policy FROM models"))
    assert stored.scalar_one() == old


def _role_policies(*roles, **values):
    policies = {name: {"min_replicas": 1, "max_replicas": 8} for name in roles}
    return {"enabled": True, "role_policies": policies, **values}


def _role_counts(prefill, decode):
    return [
        RoleSpec(name="prefill", replicas=prefill),
        RoleSpec(name="decode", replicas=decode),
        RoleSpec(name="router", replicas=1),
    ]


BOTH = _role_policies("prefill", "decode")
PREFILL = _role_policies("prefill")


@pytest.mark.parametrize(
    "stored, submitted, expected",
    [
        (BOTH, BOTH, (3, 5)),
        # Decode is not autoscaled, so its count is the operator's to set.
        (PREFILL, PREFILL, (3, 2)),
        # The edit hands one role over to autoscaling, or takes it back.
        (PREFILL, BOTH, (3, 2)),
        (BOTH, PREFILL, (3, 2)),
        # A pause keeps the roles it covers; one it drops is the operator's.
        (BOTH, {**BOTH, "paused": True}, (3, 5)),
        (BOTH, {**PREFILL, "paused": True}, (3, 2)),
        ({**BOTH, "paused": True}, BOTH, (1, 2)),
        (BOTH, {**BOTH, "dry_run": True}, (3, 5)),
        ({**BOTH, "dry_run": True}, BOTH, (1, 2)),
        (BOTH, None, (1, 2)),
        (None, BOTH, (1, 2)),
    ],
)
def test_an_edit_keeps_the_count_of_autoscaled_roles(stored, submitted, expected):
    policy = AutoscalingPolicy(**stored) if stored else None
    model = Model(
        id=1, **SPEC, replicas=1, roles=_role_counts(3, 5), autoscaling_policy=policy
    )
    form = _role_counts(1, 2)
    form[0].backend_parameters = ["--edited"]
    update = ModelUpdate(**SPEC, replicas=1, roles=form, autoscaling_policy=submitted)
    keep_autoscaled_replicas(WITH_PLUGIN, update, model)
    assert tuple(role.replicas for role in update.roles) == (*expected, 1)
    assert update.roles[0].backend_parameters == ["--edited"]


@pytest.mark.asyncio
async def test_a_pd_preview_is_confirmed_with_the_submitted_role_counts(
    session, monkeypatch
):
    """The preview token covers the submitted counts; replacing them earlier
    would make every edit of an autoscaled group fail its confirmation."""
    policy = AutoscalingPolicy(**BOTH)
    await _stored(
        session, replicas=1, roles=_role_counts(3, 5), autoscaling_policy=policy
    )
    seen = {}

    async def confirm(session, ctx, model, model_in, **options):
        seen["confirmed"] = [role.replicas for role in model_in.roles]

    async def apply(session, ctx, model, model_in, **options):
        seen["applied"] = [role.replicas for role in model_in.roles]

    monkeypatch.setattr(routes, "_confirm_pd_model_update", confirm)
    monkeypatch.setattr(routes, "_apply_model_update", apply)
    update = ModelUpdate(
        **SPEC, replicas=1, roles=_role_counts(1, 2), autoscaling_policy=BOTH
    )
    await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
    assert seen == {"confirmed": [1, 2, 1], "applied": [3, 5, 1]}


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 2])
@pytest.mark.parametrize("policy", [POLICY, PAUSED])
async def test_a_worker_report_never_changes_an_autoscaled_count(
    session, policy, replicas
):
    """A Worker's report is built from an earlier read."""
    await _stored(session, replicas=3, autoscaling_policy=AutoscalingPolicy(**policy))
    report = ModelUpdate(**SPEC, replicas=replicas, backend_version="1.2.3")
    await routes.update_model(
        session, await _reporting_worker(session), 1, report, WITH_PLUGIN
    )
    row = await _row(session)
    assert (row.replicas, row.backend_version) == (3, "1.2.3")


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [BOTH, {**BOTH, "paused": True}])
async def test_a_worker_report_never_changes_the_count_of_autoscaled_roles(
    session, policy
):
    await _stored(
        session,
        replicas=1,
        roles=_role_counts(3, 5),
        autoscaling_policy=AutoscalingPolicy(**policy),
    )
    report = ModelUpdate(
        **SPEC, replicas=1, roles=_role_counts(1, 2), backend_version="1.2.3"
    )
    await routes.update_model(
        session, await _reporting_worker(session), 1, report, WITH_PLUGIN
    )
    row = await _row(session)
    assert [role.replicas for role in row.roles] == [3, 5, 1]
    assert row.backend_version == "1.2.3"


@pytest.mark.asyncio
async def test_a_stored_policy_can_be_repeated_but_not_changed(session):
    """A policy that outlived the plugin does not lock the rest of the row."""
    policy = AutoscalingPolicy(**POLICY, triggers=[])
    stored = await _stored(session, replicas=2, autoscaling_policy=policy)
    echo = ModelPublic.model_validate(stored).model_dump(mode="json")
    update = ModelUpdate.model_validate({**echo, "description": "new"})
    await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    row = await _row(session)
    assert (row.description, row.autoscaling_policy) == ("new", policy)

    changed = {**echo["autoscaling_policy"], "max_replicas": 5}
    update = ModelUpdate.model_validate({**echo, "autoscaling_policy": changed})
    with pytest.raises(HTTPException) as error:
        await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    _assert_feature_required(error)

    update = ModelUpdate.model_validate({**echo, "autoscaling_policy": None})
    await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    assert (await _row(session)).autoscaling_policy is None


@pytest.mark.asyncio
async def test_whole_object_update_echoing_null_succeeds_without_the_plugin(session):
    stored = await _stored(session, replicas=2)
    echo = ModelPublic.model_validate(stored).model_dump()
    assert echo["autoscaling_policy"] is None and echo["scaling_summary"] is None
    update = ModelUpdate.model_validate({**echo, "replicas": 3})
    assert "autoscaling_policy" in update.model_fields_set
    await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    row = await _row(session)
    assert (row.replicas, row.autoscaling_policy) == (3, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("existing", [True, False])
async def test_import_refuses_a_policy_without_the_plugin(session, dry_run, existing):
    if existing:
        await _stored(session, replicas=0)
    with pytest.raises(HTTPException) as error:
        await routes.import_models(
            session,
            _ctx(),
            DeploymentImportRequest(
                content=_document(DOCUMENT_POLICY),
                cluster_id=1,
                dry_run=dry_run,
                overwrite=["qwen"],
            ),
            WITHOUT_PLUGIN,
        )
    _assert_feature_required(error)
    row = await _row(session)
    assert row is None or row.autoscaling_policy is None


@pytest.mark.asyncio
async def test_import_without_a_policy_is_unaffected(session):
    result = await routes.import_models(
        session,
        _ctx(),
        DeploymentImportRequest(
            content=_document("  autoscaling_policy: null\n"), cluster_id=1
        ),
        WITHOUT_PLUGIN,
    )
    assert result.valid and not result.dry_run
    assert (await _row(session)).autoscaling_policy is None


@pytest.mark.asyncio
async def test_rollback_to_a_revision_with_a_policy_needs_the_plugin(session):
    """History recorded under the plugin must not bring the policy back."""
    ctx = _ctx()
    stored = await _stored(session, replicas=0)
    policy = AutoscalingPolicy(**POLICY, triggers=[])
    for value, request in ((policy, WITH_PLUGIN), (None, WITHOUT_PLUGIN)):
        await routes.update_model(
            session,
            ctx,
            1,
            ModelUpdate.model_validate(
                {**stored.model_dump(), "autoscaling_policy": value}
            ),
            request,
        )
    body = ModelRollbackRequest(target_revision=2)
    with pytest.raises(HTTPException) as error:
        await revision_routes.rollback_model(session, ctx, 1, body, WITHOUT_PLUGIN)
    _assert_feature_required(error)
    assert (await _row(session)).autoscaling_policy is None

    await revision_routes.rollback_model(session, ctx, 1, body, WITH_PLUGIN)
    assert (await _row(session)).autoscaling_policy.max_replicas == 4


@pytest.mark.asyncio
async def test_plugin_hook_completes_and_refuses_writes(session):
    ctx = _ctx()
    await routes.create_model(
        session,
        ctx,
        ModelCreate(**SPEC, autoscaling_policy={"enabled": True}),
        WITH_PLUGIN,
    )
    assert (await _row(session)).autoscaling_policy.min_replicas == 1
    assert _AutoscalingPlugin.calls[0][1] is None

    with pytest.raises(InvalidException):
        await routes.update_model(
            session,
            ctx,
            1,
            ModelUpdate(**SPEC, autoscaling_policy={"max_replicas": 99}),
            WITH_PLUGIN,
        )
    # A crashing validator must not let the unchecked policy through.
    with pytest.raises(InternalServerErrorException):
        await routes.update_model(
            session,
            ctx,
            1,
            ModelUpdate(**SPEC, autoscaling_policy={"max_replicas": 98}),
            WITH_PLUGIN,
        )
    assert (await _row(session)).autoscaling_policy.max_replicas is None

    # A write that says nothing about the policy still reaches the hook, which
    # alone can see it conflict with the stored one.
    _AutoscalingPlugin.calls = []
    await routes.update_model(
        session, ctx, 1, ModelUpdate(**SPEC, description="x"), WITH_PLUGIN
    )
    model_in, stored = _AutoscalingPlugin.calls[0]
    assert "autoscaling_policy" not in model_in.model_fields_set
    assert stored.autoscaling_policy.enabled is True
    assert (await _row(session)).autoscaling_policy.enabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [True, False])
async def test_a_plugin_is_told_when_an_import_is_only_previewed(session, dry_run):
    """It must not lock rows for what nobody is going to write."""
    told = []

    class Asks(Plugin):
        @classmethod
        async def validate_model_write(
            cls, ctx, session, model_in, stored_model, *, dry_run=False
        ):
            told.append(dry_run)

    class Older(Plugin):
        @classmethod
        async def validate_model_write(cls, ctx, session, model_in, stored_model):
            told.append("not asked")

    await routes.import_models(
        session,
        _ctx(),
        DeploymentImportRequest(content=_document(), cluster_id=1, dry_run=dry_run),
        _request(("a", Asks), ("b", Older)),
    )
    assert told == [dry_run, "not asked"]


@pytest.mark.asyncio
async def test_import_reports_a_plugin_refusal_on_its_entry(session):
    content = _document(DOCUMENT_POLICY.replace("4", "99"))
    result = await routes.import_models(
        session,
        _ctx(),
        DeploymentImportRequest(content=content, cluster_id=1, dry_run=True),
        WITH_PLUGIN,
    )
    assert result.valid is False
    assert result.entries[0].errors == ["refused by plugin"]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [WITHOUT_PLUGIN, WITH_PLUGIN])
async def test_worker_snapshot_cannot_change_the_policy(session, request_):
    """Workers report runtime values by echoing a row they read earlier."""
    stored = await _stored(session, autoscaling_policy=AutoscalingPolicy(**POLICY))
    snapshot = {
        **stored.model_dump(),
        "autoscaling_policy": {"enabled": False, "max_replicas": 9},
        "backend_version": "1.2.3",
    }
    await routes.update_model(
        session,
        await _reporting_worker(session),
        1,
        ModelUpdate.model_validate(snapshot),
        request_,
    )
    row = await _row(session)
    assert row.backend_version == "1.2.3"
    assert row.autoscaling_policy == AutoscalingPolicy(**POLICY)


@pytest.mark.parametrize(
    "plugin, field, admitted",
    [
        (_Provider, "autoscaling_policy", True),
        (_Provider, "resource_pool_id", True),
        (_PoolsOnly, "autoscaling_policy", False),
        (_PoolsOnly, "resource_pool_id", True),
        (_BuiltBeforeCapabilities, "autoscaling_policy", True),
        (_BuiltBeforeCapabilities, "resource_pool_id", True),
        (_AutoscalingPlugin, "autoscaling_policy", False),
        (_AutoscalingPlugin, "resource_pool_id", False),
    ],
)
def test_a_setting_needs_a_plugin_that_provides_it(plugin, field, admitted):
    value = {"autoscaling_policy": POLICY, "resource_pool_id": "7"}[field]
    model_in = ModelUpdate(**SPEC, **{field: value})
    request = _request(("any", plugin))
    if admitted:
        require_autoscaling_available(request, model_in)
        return
    with pytest.raises(HTTPException) as error:
        require_autoscaling_available(request, model_in)
    assert error.value.status_code == 403
    assert error.value.reason == "FEATURE_NOT_AVAILABLE"


@pytest.mark.asyncio
async def test_stale_precondition_refuses_a_policy_update(session):
    await _stored(session)
    request = _request(("any", _Provider))
    request.headers = {"x-gpustack-expected-updated-at": "2001-01-01T00:00:00+00:00"}
    with pytest.raises(HTTPException) as error:
        await routes.update_model(
            session, _ctx(), 1, ModelUpdate(**SPEC, autoscaling_policy=POLICY), request
        )
    assert error.value.status_code == 409
    assert error.value.reason == "Conflict"
    assert error.value.details == {"code": "model_updated_at_conflict"}
    assert "proposal" not in error.value.message
    assert (await _row(session)).autoscaling_policy is None


class _SlowProvider(_Provider):
    """Looks at something slow before the deployment is locked."""

    async def meanwhile():
        return None

    @classmethod
    async def prepare_model_update(cls, ctx, request, model_id, model_in):
        # The write itself is not the hook's to change.
        model_in.description = "changed"
        await cls.meanwhile()


@pytest.mark.asyncio
@pytest.mark.parametrize("states_what_it_opened", [True, False])
async def test_another_write_gets_the_row_while_a_plugin_prepares(
    session, monkeypatch, states_what_it_opened
):
    """The first writer locks the row afterwards, and finds what the second left."""
    await _stored(session, replicas=1)
    opened = (await _row(session)).updated_at.isoformat()
    lock, order = routes.lock_model, []

    async def locked(*args):
        order.append("lock")
        return await lock(*args)

    async def second():
        order.append("prepare")
        async with AsyncSession(session.bind, expire_on_commit=False) as other:
            write = ModelUpdate(**SPEC, replicas=3)
            await routes.update_model(other, _ctx(), 1, write, _request())

    monkeypatch.setattr(routes, "lock_model", locked)
    monkeypatch.setattr(_SlowProvider, "meanwhile", second)
    request = _request(("any", _SlowProvider))
    if states_what_it_opened:
        request.headers = {"x-gpustack-expected-updated-at": opened}
    write = ModelUpdate(**SPEC, description="first")
    if states_what_it_opened:
        with pytest.raises(HTTPException) as error:
            await routes.update_model(session, _ctx(), 1, write, request)
        assert error.value.details == {"code": "model_updated_at_conflict"}
    else:
        await routes.update_model(session, _ctx(), 1, write, request)
        _, stored = _AutoscalingPlugin.calls[-1]
        assert stored.replicas == 3
    assert order == ["prepare", "lock", "lock"]
    row = await _row(session)
    assert row.description == (None if states_what_it_opened else "first")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [HTTPException(409, "Conflict", "no"), RuntimeError("crash")]
)
async def test_preparing_a_write_cannot_refuse_it(session, monkeypatch, error):
    await _stored(session)
    prepare = AsyncMock(side_effect=error)
    monkeypatch.setattr(_SlowProvider, "meanwhile", prepare)
    request = _request(("any", _SlowProvider))
    write = ModelUpdate(**SPEC, description="x")
    await routes.update_model(session, _ctx(), 1, write, request)
    prepare.assert_awaited_once()
    assert (await _row(session)).description == "x"


@pytest.mark.asyncio
async def test_a_write_of_a_worker_is_not_prepared(session, monkeypatch):
    await _stored(session)
    prepare = AsyncMock()
    monkeypatch.setattr(_SlowProvider, "meanwhile", prepare)
    request = _request(("any", _SlowProvider))
    ctx = await _reporting_worker(session)
    await routes.update_model(session, ctx, 1, ModelUpdate(**SPEC), request)
    prepare.assert_not_awaited()


@pytest.mark.asyncio
async def test_console_of_an_earlier_release_knows_the_conflict(session):
    """It has no code to go by: every 409 is this conflict to it, except for
    those whose text has one of these phrases."""
    await _stored(session)
    request = _request()
    request.headers = {"x-gpustack-expected-updated-at": "2001-01-01T00:00:00+00:00"}
    with pytest.raises(HTTPException) as error:
        await routes.update_model(session, _ctx(), 1, ModelUpdate(**SPEC), request)
    assert not re.search(
        "before changing its cluster|confirm the changed PD|already in progress"
        "|being deleted|execution plan is unavailable",
        error.value.message,
        re.IGNORECASE,
    )


@pytest.mark.asyncio
async def test_stale_save_does_not_stop_a_deployment_started_since(session):
    """The form was opened on a stopped deployment and sends its zero back."""
    await _stored(session, replicas=0, autoscaling_policy=AutoscalingPolicy(**POLICY))
    opened = (await _row(session)).updated_at.isoformat()
    request = _request(("any", _Provider))
    request.headers = {}
    await routes.update_model(
        session, _ctx(), 1, ModelUpdate(**SPEC, replicas=1), request
    )
    request.headers = {"x-gpustack-expected-updated-at": opened}
    edit = ModelUpdate(**SPEC, description="A", replicas=0, autoscaling_policy=POLICY)
    with pytest.raises(HTTPException) as error:
        await routes.update_model(session, _ctx(), 1, edit, request)
    assert error.value.status_code == 409
    row = await _row(session)
    assert (row.replicas, row.description) == (1, None)


@pytest.mark.asyncio
async def test_summary_is_null_without_a_provider_and_filled_with_one(
    session, monkeypatch
):
    await _stored(session)
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=False))
    ctx = _ctx()
    assert (
        await routes.get_model(session, ctx, 1, WITHOUT_PLUGIN)
    ).scaling_summary is None
    enriched = await routes.get_model(session, ctx, 1, WITH_PLUGIN)
    assert enriched.scaling_summary.primary_badge == "M1"


@pytest.mark.asyncio
async def test_existing_rows_read_as_null(session):
    """A row written before the columns existed holds SQL NULL in both."""
    await _stored(session)
    await session.exec(
        text("UPDATE models SET autoscaling_policy = NULL, scaling_status = NULL")
    )
    await session.commit()
    row = await _row(session)
    assert (row.autoscaling_policy, row.scaling_status) == (None, None)


@pytest.mark.asyncio
async def test_enrich_models_requests_evaluations_only_for_single_detail(
    session, monkeypatch
):
    seen = []

    class _EvalAwarePlugin(Plugin):
        @classmethod
        async def enrich_models(
            cls, ctx, session, models, *, include_evaluations: bool = False
        ):
            seen.append(([m.id for m in models], include_evaluations))

    req = _request(("any", _EvalAwarePlugin))
    await _stored(session)
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=False))

    await routes.get_model(session, _ctx(), 1, req)
    assert seen[-1] == ([1], True)

    class _CtxSession:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(model_write_hooks, "async_session", lambda: _CtxSession())
    transform = routes._watch_event_transform(req)
    public = ModelPublic.model_validate(await _row(session), from_attributes=True)
    await transform(Event(type=EventType.UPDATED, data=public))
    assert seen[-1] == ([1], False)


@pytest.mark.asyncio
async def test_timed_out_enrichment_rolls_back_and_discards_partial_fields(
    session, monkeypatch, caplog
):
    ended = False

    class _Stalled(Plugin):
        @classmethod
        async def enrich_models(cls, ctx, session, models):
            nonlocal ended
            models[0].description = "partial description"
            stored = await _row(session)
            stored.description = "uncommitted change"
            session.add(stored)
            await session.flush()
            try:
                await asyncio.Event().wait()
            finally:
                ended = True

    class _Next(Plugin):
        @classmethod
        async def enrich_models(cls, ctx, session, models):
            stored = await _row(session)
            assert stored.description == "original description"
            models[0].scaling_summary = ScalingSummary(primary_badge="next")

    monkeypatch.setattr(model_write_hooks, "ENRICH_MODELS_TIMEOUT_SECONDS", 0.15)
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=False))
    await _stored(session, description="original description")
    req = _request(("stalled", _Stalled), ("next", _Next))

    model = await routes.get_model(session, _ctx(), 1, req)

    assert ended
    assert "enrich_models hook of plugin stalled timed out" in caplog.text
    assert model.description == "original description"
    assert model.scaling_summary.primary_badge == "next"


@pytest.mark.asyncio
async def test_open_watches_share_the_sessions_that_enrich_their_events(monkeypatch):
    sessions = []

    class _Session:
        async def __aenter__(self):
            sessions.append(self)
            await asyncio.sleep(0.001)

        async def __aexit__(self, *args):
            return False

    class _Names(Plugin):
        @classmethod
        async def enrich_models(cls, ctx, session, models):
            await asyncio.sleep(0.001)
            for model in models:
                model.description = f"enriched {model.id}"

    monkeypatch.setattr(model_write_hooks, "async_session", _Session)
    request = _request(("any", _Names))
    now = datetime.now(timezone.utc)

    async def watch():
        transform = routes._watch_event_transform(request)
        for id in range(1, 11):
            public = ModelPublic(**SPEC, id=id, created_at=now, updated_at=now)
            await transform(Event(type=EventType.CREATED, data=public))
            assert public.description == f"enriched {id}"

    closed = asyncio.create_task(watch())
    watches = [asyncio.create_task(watch()) for _ in range(20)]
    await asyncio.sleep(0)
    closed.cancel()
    await asyncio.wait_for(asyncio.gather(*watches), 10)
    assert len(sessions) <= 20


@pytest.mark.asyncio
async def test_a_watch_goes_on_without_the_derived_fields(monkeypatch):
    class _NoSession:
        async def __aenter__(self):
            raise ConnectionError("no database")

        async def __aexit__(self, *args):
            return False

    class _Any(Plugin):
        @classmethod
        async def enrich_models(cls, ctx, session, models):
            raise AssertionError("not reached")

    monkeypatch.setattr(model_write_hooks, "async_session", _NoSession)
    transform = routes._watch_event_transform(_request(("any", _Any)))
    now = datetime.now(timezone.utc)
    public = ModelPublic(**SPEC, id=1, created_at=now, updated_at=now)
    await transform(Event(type=EventType.UPDATED, data=public))


@pytest.mark.asyncio
async def test_a_slow_watch_does_not_put_an_older_copy_last(monkeypatch):
    pages = []

    class _Session:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    class _Pages(Plugin):
        @classmethod
        async def enrich_models(cls, ctx, session, models):
            pages.append([model.replicas for model in models])

    monkeypatch.setattr(model_write_hooks, "async_session", _Session)
    transform = routes._watch_event_transform(_request(("any", _Pages)))
    now = datetime.now(timezone.utc)
    newer, older = (
        ModelPublic(
            **{**SPEC, "replicas": replicas}, id=1, created_at=now, updated_at=at
        )
        for replicas, at in (
            (2, now.replace(tzinfo=None)),
            (1, now - timedelta(seconds=5)),
        )
    )
    await asyncio.gather(
        *(transform(Event(type=EventType.UPDATED, data=m)) for m in (newer, older))
    )
    assert pages == [[1, 2]]


@pytest.mark.parametrize("scope", [None, "total", "output"])
def test_a_metric_keeps_which_tokens_it_counts(scope):
    trigger = {"type": "token_throughput", "target_per_replica": 5000}
    stated = trigger if scope is None else {**trigger, "token_scope": scope}
    policy = AutoscalingPolicy(**POLICY, triggers=[stated])
    stored = AutoscalingPolicy.model_validate_json(policy.model_dump_json())
    assert stored.triggers[0].token_scope == scope


def test_a_metric_counts_no_other_tokens():
    with pytest.raises(ValueError):
        AutoscalingPolicy(triggers=[{"type": "token_throughput", "token_scope": "x"}])


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [None, WITHOUT_PLUGIN, THIRD_PARTY])
async def test_a_pool_is_refused_without_the_plugin(session, request_):
    with pytest.raises(HTTPException) as error:
        await routes.create_model(
            session, _ctx(), ModelCreate(**SPEC, resource_pool_id="pool-1"), request_
        )
    _assert_feature_required(error)
    await _stored(session)
    update = ModelUpdate(**SPEC, resource_pool_id="pool-1")
    with pytest.raises(HTTPException) as error:
        await routes.update_model(session, _ctx(), 1, update, request_)
    _assert_feature_required(error)
    assert (await _row(session)).resource_pool_id is None


@pytest.mark.asyncio
async def test_a_null_pool_changes_nothing_without_the_plugin(session):
    await _stored(session)
    update = ModelUpdate(**SPEC, resource_pool_id=None)
    await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    assert (await _row(session)).resource_pool_id is None


@pytest.mark.asyncio
async def test_import_refuses_a_pool_without_the_plugin(session):
    with pytest.raises(HTTPException) as error:
        await routes.import_models(
            session,
            _ctx(),
            DeploymentImportRequest(
                content=_document("  resource_pool_id: pool-1\n"), cluster_id=1
            ),
            WITHOUT_PLUGIN,
        )
    _assert_feature_required(error)


@pytest.mark.asyncio
async def test_only_an_explicit_null_takes_a_deployment_out_of_its_pool(session):
    await _stored(session, autoscaling_policy=AutoscalingPolicy(**POLICY))
    for fields, expected in (
        ({"resource_pool_id": "pool-1"}, "pool-1"),
        ({"description": "edited"}, "pool-1"),
        ({"resource_pool_id": None}, None),
    ):
        update = ModelUpdate(**SPEC, **fields)
        await routes.update_model(session, _ctx(), 1, update, WITH_PLUGIN)
        assert (await _row(session)).resource_pool_id == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [WITHOUT_PLUGIN, WITH_PLUGIN])
async def test_worker_snapshot_cannot_change_the_pool(session, request_):
    stored = await _stored(session, resource_pool_id="pool-1")
    snapshot = {**stored.model_dump(), "resource_pool_id": None}
    await routes.update_model(
        session,
        await _reporting_worker(session),
        1,
        ModelUpdate.model_validate(snapshot),
        request_,
    )
    assert (await _row(session)).resource_pool_id == "pool-1"


def test_policy_schema_publishes_only_the_priority_tiers():
    qos_tier = AutoscalingPolicy.model_json_schema()["properties"]["qos_tier"]
    assert qos_tier["enum"] == ["high", "normal", "low", "none"]
    assert qos_tier["default"] == AutoscalingPolicy().qos_tier == "none"


@pytest.mark.asyncio
async def test_a_policy_without_a_peak_percentile_counts_the_highest_peak(session):
    """As written by a Server or a client that does not know the field."""
    await _stored(session, autoscaling_policy=POLICY)
    raw = "SELECT autoscaling_policy FROM models"
    await session.execute(
        text("UPDATE models SET autoscaling_policy = :policy"),
        {"policy": json.dumps(POLICY)},
    )
    await session.commit()
    assert "percentile" not in (await session.execute(text(raw))).scalar_one()
    session.expire_all()
    stored = (await session.exec(select(Model))).one()
    assert stored.autoscaling_policy.scale_down_peak_percentile == 1.0
    assert stored.autoscaling_policy == AutoscalingPolicy(**POLICY)


@pytest.mark.parametrize("value", [0.89, 1.01, 95, "high", None, True, False])
def test_a_peak_percentile_is_a_share_close_to_one(value):
    with pytest.raises(ValidationError):
        AutoscalingPolicy(**POLICY, scale_down_peak_percentile=value)
    kept = AutoscalingPolicy(**POLICY, scale_down_peak_percentile=0.95)
    assert kept.model_dump()["scale_down_peak_percentile"] == 0.95


@pytest.mark.parametrize(
    "field, accepted, refused",
    [
        ("pool_min_serve_sec", (None, 15, 300), (0, 14, 301, "long")),
        ("pool_idle_grace_sec", (None, 0, 30), (-1, 31, "long")),
    ],
)
def test_the_times_in_a_pool_have_a_range(field, accepted, refused):
    assert getattr(AutoscalingPolicy(**POLICY), field) is None
    for value in accepted:
        assert getattr(AutoscalingPolicy(**POLICY, **{field: value}), field) == value
    for value in refused:
        with pytest.raises(ValidationError):
            AutoscalingPolicy(**POLICY, **{field: value})


def test_a_request_may_be_held_for_a_quarter_of_an_hour():
    assert AutoscalingPolicy(cold_start={}).cold_start.max_hold_sec == 60
    for value in (0, 900):
        policy = AutoscalingPolicy(cold_start={"max_hold_sec": value})
        assert policy.cold_start.max_hold_sec == value
    for value in (-1, 901):
        with pytest.raises(ValidationError):
            AutoscalingPolicy(cold_start={"max_hold_sec": value})


@pytest.mark.asyncio
async def test_an_untouched_save_leaves_a_stored_policy_as_it_is(session):
    """Also one that was written before a setting existed."""
    await _stored(session, replicas=2, autoscaling_policy=POLICY)
    raw = text("SELECT autoscaling_policy FROM models")
    before = json.dumps(POLICY)
    await session.execute(
        text("UPDATE models SET autoscaling_policy = :policy"), {"policy": before}
    )
    await session.commit()
    session.expire_all()
    stored = await _row(session)
    echo = ModelPublic.model_validate(stored).model_dump(mode="json")
    update = ModelUpdate.model_validate({**echo, "description": "new"})
    await routes.update_model(session, _ctx(), 1, update, WITHOUT_PLUGIN)
    assert (await _row(session)).description == "new"
    assert (await session.execute(raw)).scalar_one() == before


@pytest.mark.asyncio
async def test_background_runtime_writes_do_not_conflict_with_pending_user_edit(
    session,
):
    """Status-only writes and positive autoscaled replica changes preserve
    updated_at via SQL self-assignment so an open edit form does not receive a
    spurious 409 model_updated_at_conflict."""
    from datetime import datetime, timezone

    import sqlalchemy as sa
    from gpustack.schemas.models import (
        ModelStateEnum,
        ScalingRunIntentEnum,
        ScalingStatus,
    )
    from gpustack.server.services import ModelService

    sql_statements = []

    def _capture_sql(conn, cursor, statement, params, ctx, executemany):
        if statement.lstrip().upper().startswith("UPDATE MODELS"):
            sql_statements.append(statement)

    sa.event.listen(session.bind.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        stored = await _stored(
            session, replicas=1, autoscaling_policy=AutoscalingPolicy(**POLICY)
        )
        earlier = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        await session.execute(
            text("UPDATE models SET updated_at = :ts WHERE id = :id"),
            {"ts": earlier.replace(tzinfo=None), "id": stored.id},
        )
        await session.commit()
        session.expire_all()
        opened = (await _row(session)).updated_at.isoformat()

        sql_statements.clear()
        model = await _row(session)
        await ModelService(session).update(
            model,
            {
                "replicas": 3,
                "scaling_status": ScalingStatus(
                    run_intent=ScalingRunIntentEnum.ACTIVE,
                    last_reason_code="SCALE_UP",
                    last_reason="Scaled up in background.",
                ),
            },
        )
        assert any("updated_at=models.updated_at" in s for s in sql_statements)
        session.expire_all()
        after_bg = await _row(session)
        assert after_bg.replicas == 3
        assert after_bg.scaling_status.last_reason_code == "SCALE_UP"
        assert after_bg.updated_at.isoformat() == opened

        sql_statements.clear()
        after_bg.state = ModelStateEnum.RUNNING
        after_bg.ready_replicas = 3
        await ModelService(session).update(after_bg)
        assert any("updated_at=models.updated_at" in s for s in sql_statements)
        session.expire_all()
        assert (await _row(session)).updated_at.isoformat() == opened

        request = _request(("any", _Provider))
        request.headers = {"x-gpustack-expected-updated-at": opened}
        await routes.update_model(
            session,
            _ctx(),
            stored.id,
            ModelUpdate(
                **SPEC,
                description="saved after background tick",
                replicas=1,
                autoscaling_policy=POLICY,
            ),
            request,
        )
        session.expire_all()
        saved = await _row(session)
        assert saved.description == "saved after background tick"
        # keep_autoscaled_replicas retains the autoscaled count (3) on save.
        assert saved.replicas == 3
        assert saved.updated_at.isoformat() != opened

        # A second concurrent user edit still sending the pre-save timestamp conflicts.
        with pytest.raises(HTTPException) as error:
            await routes.update_model(
                session,
                _ctx(),
                stored.id,
                ModelUpdate(
                    **SPEC,
                    description="stale concurrent edit",
                    replicas=3,
                    autoscaling_policy=POLICY,
                ),
                request,
            )
        assert error.value.status_code == 409
        assert error.value.details == {"code": "model_updated_at_conflict"}
        assert (await _row(session)).description == "saved after background tick"
    finally:
        sa.event.remove(session.bind.sync_engine, "before_cursor_execute", _capture_sql)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frm, to, autoscaled, expect_409",
    [
        (1, 3, True, False),
        (0, 1, True, True),
        (1, 0, True, True),
        (1, 3, False, True),
    ],
)
async def test_replica_transitions_only_preserve_updated_at_when_autoscaled_and_positive(
    session, frm, to, autoscaled, expect_409
):
    """Only strictly positive (>0 -> >0) replica changes on an actively autoscaled
    deployment preserve updated_at; 0 <-> >0 and non-autoscaled transitions
    advance updated_at so a stale form gets 409 instead of undoing a start/stop."""
    from datetime import datetime, timezone

    from gpustack.schemas.models import ScalingRunIntentEnum, ScalingStatus
    from gpustack.server.services import ModelService

    policy = (
        AutoscalingPolicy(enabled=True, min_replicas=0, max_replicas=4)
        if autoscaled
        else None
    )
    stored = await _stored(session, replicas=frm, autoscaling_policy=policy)
    earlier = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    await session.execute(
        text("UPDATE models SET updated_at = :ts WHERE id = :id"),
        {"ts": earlier.replace(tzinfo=None), "id": stored.id},
    )
    await session.commit()
    session.expire_all()
    opened = (await _row(session)).updated_at.isoformat()

    model = await _row(session)
    await ModelService(session).update(
        model,
        {
            "replicas": to,
            "scaling_status": ScalingStatus(run_intent=ScalingRunIntentEnum.ACTIVE),
        },
    )
    session.expire_all()
    after = await _row(session)
    assert (after.updated_at.isoformat() != opened) is expect_409

    request = _request(("any", _Provider))
    request.headers = {"x-gpustack-expected-updated-at": opened}
    edit = ModelUpdate(
        **SPEC, description="form save", replicas=frm, autoscaling_policy=policy
    )
    if expect_409:
        with pytest.raises(HTTPException) as error:
            await routes.update_model(session, _ctx(), stored.id, edit, request)
        assert error.value.status_code == 409
        assert (await _row(session)).replicas == to
    else:
        await routes.update_model(session, _ctx(), stored.id, edit, request)
        assert (await _row(session)).replicas == to


@pytest.mark.asyncio
async def test_autoscaled_pd_role_count_rules_for_updated_at(session):
    """Positive count changes on roles covered by role_policies preserve
    updated_at; zero-boundary, uncovered role, or non-replica role changes
    advance it."""
    from datetime import datetime, timezone

    from gpustack.schemas.models import AutoscalingRolePolicy, RoleSpec
    from gpustack.server.services import ModelService

    pd_policy = AutoscalingPolicy(
        enabled=True,
        min_replicas=1,
        max_replicas=1,
        role_policies={
            "decode": AutoscalingRolePolicy(min_replicas=0, max_replicas=4),
        },
    )
    roles = [
        RoleSpec(name="prefill", replicas=1, backend="vLLM"),
        RoleSpec(name="decode", replicas=1, backend="vLLM"),
    ]
    stored = await _stored(
        session, replicas=1, roles=roles, autoscaling_policy=pd_policy
    )
    earlier = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    async def pin():
        await session.execute(
            text("UPDATE models SET updated_at = :ts WHERE id = :id"),
            {"ts": earlier.replace(tzinfo=None), "id": stored.id},
        )
        await session.commit()
        session.expire_all()
        return (await _row(session)).updated_at.isoformat()

    # Covered role 1 -> 2 preserves updated_at.
    opened = await pin()
    model = await _row(session)
    await ModelService(session).update(
        model,
        {
            "roles": [
                RoleSpec(name="prefill", replicas=1, backend="vLLM"),
                RoleSpec(name="decode", replicas=2, backend="vLLM"),
            ]
        },
    )
    session.expire_all()
    assert (await _row(session)).updated_at.isoformat() == opened

    # Uncovered role (prefill) 1 -> 2 advances updated_at.
    opened = await pin()
    model = await _row(session)
    await ModelService(session).update(
        model,
        {
            "roles": [
                RoleSpec(name="prefill", replicas=2, backend="vLLM"),
                RoleSpec(name="decode", replicas=2, backend="vLLM"),
            ]
        },
    )
    session.expire_all()
    assert (await _row(session)).updated_at.isoformat() != opened

    # Non-replica change on covered role (decode) advances updated_at.
    opened = await pin()
    model = await _row(session)
    await ModelService(session).update(
        model,
        {
            "roles": [
                RoleSpec(name="prefill", replicas=2, backend="vLLM"),
                RoleSpec(
                    name="decode",
                    replicas=2,
                    backend="vLLM",
                    backend_parameters=["--max-model-len=4096"],
                ),
            ]
        },
    )
    session.expire_all()
    assert (await _row(session)).updated_at.isoformat() != opened

    # Covered role count change while model replicas == 0 advances updated_at.
    await ModelService(session).update(await _row(session), {"replicas": 0})
    opened = await pin()
    model = await _row(session)
    await ModelService(session).update(
        model,
        {
            "roles": [
                RoleSpec(name="prefill", replicas=2, backend="vLLM"),
                RoleSpec(
                    name="decode",
                    replicas=3,
                    backend="vLLM",
                    backend_parameters=["--max-model-len=4096"],
                ),
            ]
        },
    )
    session.expire_all()
    assert (await _row(session)).updated_at.isoformat() != opened


@pytest.mark.asyncio
async def test_metadata_and_run_intent_changes_advance_updated_at(session):
    """Changes to categories, meta, backend_version, or scaling_status.run_intent
    advance updated_at so a stale form gets 409 instead of overwriting them."""
    from datetime import datetime, timezone

    from gpustack.schemas.models import (
        ScalingRunIntentEnum,
        ScalingStatus,
        ScalingStoppedByEnum,
    )
    from gpustack.server.services import ModelService

    stored = await _stored(session, replicas=1)
    earlier = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    async def pin():
        await session.execute(
            text("UPDATE models SET updated_at = :ts WHERE id = :id"),
            {"ts": earlier.replace(tzinfo=None), "id": stored.id},
        )
        await session.commit()
        session.expire_all()
        return (await _row(session)).updated_at.isoformat()

    for patch in (
        {"categories": ["llm"]},
        {"meta": {"n_ctx": 4096}},
        {"backend_version": "1.2"},
        {
            "scaling_status": ScalingStatus(
                run_intent=ScalingRunIntentEnum.SLEEP_HELD,
                stopped_by=ScalingStoppedByEnum.USER,
            )
        },
    ):
        opened = await pin()
        model = await _row(session)
        await ModelService(session).update(model, patch)
        session.expire_all()
        assert (await _row(session)).updated_at.isoformat() != opened

        request = _request(("any", _Provider))
        request.headers = {"x-gpustack-expected-updated-at": opened}
        with pytest.raises(HTTPException) as error:
            await routes.update_model(
                session,
                _ctx(),
                stored.id,
                ModelUpdate(
                    **SPEC,
                    description="stale form",
                    replicas=1,
                    categories=[],
                    meta={},
                    backend_version=None,
                ),
                request,
            )
        assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_unlocked_background_writes_never_revert_newer_updated_at(
    tmp_path, monkeypatch
):
    """Two-session race: neither sync_model_status (preserving DB updated_at in
    SQL) nor an unlocked metadata write (advancing updated_at) can revert a newer
    committed updated_at to an older in-memory value."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.clusters import Cluster
    from gpustack.server import controllers
    from gpustack.server.services import ModelService

    monkeypatch.setattr(routes, "revoke_model_access_cache", AsyncMock())
    db_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/race.db")
    async with db_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    try:
        async with (
            AsyncSession(db_engine, expire_on_commit=False) as user_session,
            AsyncSession(db_engine, expire_on_commit=False) as bg_session,
        ):
            user_session.add(Cluster(id=1, name="c1", owner_principal_id=ORG_ID))
            await user_session.commit()
            await _stored(user_session, replicas=1)

            # Part 1: real sync_model_status racing with a concurrent user save.
            await user_session.execute(
                text("UPDATE models SET updated_at = '2025-06-01 12:00:00.000000'")
            )
            await user_session.commit()
            user_session.expire_all()
            opened = (await _row(user_session)).updated_at.isoformat()

            bg = await _row(bg_session)
            bg.state_message = "old"
            await bg_session.commit()
            await user_session.execute(
                text("UPDATE models SET updated_at = '2025-06-01 12:00:00.000000'")
            )
            await user_session.commit()
            await bg_session.refresh(bg)
            await bg_session.commit()

            real_degradations = controllers._degradation_reasons

            async def _interleave_user_save(*args, **kwargs):
                result = await real_degradations(*args, **kwargs)
                await bg_session.commit()
                req = _request(("any", _Provider))
                req.headers = {"x-gpustack-expected-updated-at": opened}
                await routes.update_model(
                    user_session,
                    _ctx(),
                    1,
                    ModelUpdate(**SPEC, description="first user", replicas=1),
                    req,
                )
                return result

            monkeypatch.setattr(
                controllers, "_degradation_reasons", _interleave_user_save
            )
            assert await controllers.sync_model_status(bg_session, bg) is True

            user_session.expire_all()
            current = await _row(user_session)
            assert current.updated_at.isoformat() != opened
            assert current.description == "first user"

            stale_req = _request(("any", _Provider))
            stale_req.headers = {"x-gpustack-expected-updated-at": opened}
            with pytest.raises(HTTPException) as error:
                await routes.update_model(
                    user_session,
                    _ctx(),
                    1,
                    ModelUpdate(**SPEC, description="second user stale", replicas=1),
                    stale_req,
                )
            assert error.value.status_code == 409
            assert (await _row(user_session)).description == "first user"

            # Part 2: unlocked scheduler metadata write (categories) also cannot revert.
            await user_session.execute(
                text("UPDATE models SET updated_at = '2025-06-01 12:00:00.000000'")
            )
            await user_session.commit()
            user_session.expire_all()
            opened2 = (await _row(user_session)).updated_at.isoformat()
            bg2 = await _row(bg_session)
            await bg_session.commit()

            req2 = _request(("any", _Provider))
            req2.headers = {"x-gpustack-expected-updated-at": opened2}
            await routes.update_model(
                user_session,
                _ctx(),
                1,
                ModelUpdate(**SPEC, description="saved before scheduler", replicas=1),
                req2,
            )

            bg2.categories = ["llm"]
            await ModelService(bg_session).update(bg2)

            user_session.expire_all()
            after_sched = await _row(user_session)
            assert after_sched.updated_at.isoformat() != opened2
            stale_req2 = _request(("any", _Provider))
            stale_req2.headers = {"x-gpustack-expected-updated-at": opened2}
            with pytest.raises(HTTPException) as error2:
                await routes.update_model(
                    user_session,
                    _ctx(),
                    1,
                    ModelUpdate(**SPEC, description="second stale", replicas=1),
                    stale_req2,
                )
            assert error2.value.status_code == 409
    finally:
        await db_engine.dispose()


async def _save_opened(session, opened, **edit):
    """Save a form opened at ``opened`` and return the row afterwards."""
    request = _request(("any", _Provider))
    request.headers = {"x-gpustack-expected-updated-at": opened}
    await routes.update_model(session, _ctx(), 1, ModelUpdate(**SPEC, **edit), request)
    session.expire_all()
    return await _row(session)


async def _opened_before_scaling(session, change):
    """The ``updated_at`` of a form opened before autoscaling made ``change``."""
    opened = (await _row(session)).updated_at.isoformat()
    await ModelService(session).update(await _row(session), change)
    session.expire_all()
    assert (await _row(session)).updated_at.isoformat() == opened
    return opened


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy, edit, expected",
    [
        # The form shows 1, autoscaling is at 3.
        (PAUSED, {"replicas": 1}, 3),
        (PAUSED, {}, 3),
        (OBSERVED, {"replicas": 1}, 3),
        (PAUSED, {"replicas": 0}, 0),
        (OFF, {"replicas": 1}, 1),
        (None, {"replicas": 1}, 1),
        (OFF, {}, 3),
        (None, {}, 3),
    ],
)
async def test_a_form_opened_before_scaling_can_end_autoscaling(
    session, policy, edit, expected
):
    """A pause keeps the current count. Turning autoscaling off or removing it
    takes the count of the form, which the user sees while saving."""
    await _stored(session, replicas=1, autoscaling_policy=AutoscalingPolicy(**POLICY))
    opened = await _opened_before_scaling(session, {"replicas": 3})
    row = await _save_opened(session, opened, autoscaling_policy=policy, **edit)
    assert row.replicas == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [OFF, None])
@pytest.mark.parametrize("replicas", [5, 2, 0])
async def test_a_new_count_is_saved_with_the_edit_that_ends_autoscaling(
    session, policy, replicas
):
    await _stored(session, replicas=3, autoscaling_policy=AutoscalingPolicy(**POLICY))
    opened = (await _row(session)).updated_at.isoformat()
    row = await _save_opened(
        session, opened, autoscaling_policy=policy, replicas=replicas
    )
    assert row.replicas == replicas


@pytest.mark.asyncio
async def test_autoscaling_can_be_replaced_by_a_schedule_in_one_edit(session):
    await _stored(session, replicas=3, autoscaling_policy=AutoscalingPolicy(**POLICY))
    opened = (await _row(session)).updated_at.isoformat()
    rule = ScalingScheduleRule(
        name="day", start_cron="0 8 * * *", duration_seconds=3600, replicas=1
    )
    schedule = ScalingSchedule(
        enabled=True, baseline_replicas=1, timezone="UTC", rules=[rule]
    )
    row = await _save_opened(
        session,
        opened,
        replicas=1,
        autoscaling_policy=None,
        scaling_schedule=schedule,
    )
    assert (row.replicas, row.autoscaling_policy) == (1, None)
    assert row.scaling_schedule.baseline_replicas == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy, decode, expected",
    [
        # The form shows 1 Decode, autoscaling is at 3.
        (BOTH, 1, 3),
        ({**BOTH, "paused": True}, 1, 3),
        ({**BOTH, "enabled": False}, 1, 1),
        (None, 1, 1),
        ({**BOTH, "role_policies": None}, 1, 1),
        (PREFILL, 2, 2),
        # Without the roles in the edit their counts stay.
        ({**BOTH, "paused": True}, None, 3),
        (PREFILL, None, 3),
        (None, None, 3),
    ],
)
async def test_a_form_opened_before_scaling_can_end_the_scaling_of_a_role(
    session, monkeypatch, policy, decode, expected
):
    monkeypatch.setattr(
        routes, "_confirm_pd_model_update", AsyncMock(return_value=None)
    )

    def roles(count):
        return [
            RoleSpec(name="prefill", replicas=1, backend="vLLM"),
            RoleSpec(name="decode", replicas=count, backend="vLLM"),
        ]

    await _stored(
        session,
        replicas=1,
        roles=roles(1),
        autoscaling_policy=AutoscalingPolicy(**BOTH),
    )
    opened = await _opened_before_scaling(session, {"roles": roles(3)})
    edit = {} if decode is None else {"replicas": 1, "roles": roles(decode)}
    row = await _save_opened(session, opened, autoscaling_policy=policy, **edit)
    assert [role.replicas for role in row.roles] == [1, expected]


def _all_day(replicas, paused=False):
    rule = ScalingScheduleRule(
        start_cron="0 0 * * *", duration_seconds=86400, replicas=replicas
    )
    return ScalingSchedule(
        enabled=True, baseline_replicas=0, timezone="UTC", rules=[rule], paused=paused
    )


def _stop(by):
    return ScalingStatus(run_intent="STOPPED", stopped_by=by)


async def _set_policy(session, policy, kind=PrincipalType.USER):
    """Change nothing but the policy, as a client of the API may."""
    edit = ModelUpdate(**SPEC, autoscaling_policy=policy)
    await routes.update_model(session, _ctx(kind), 1, edit, WITH_PLUGIN)
    session.expire_all()
    return await _row(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [POLICY, OBSERVED, PAUSED])
@pytest.mark.parametrize("before", [None, OFF])
async def test_autoscaling_takes_over_what_its_schedule_stopped(
    session, policy, before
):
    """At rest it is started by a request, a window or a minimum. Without that
    record nothing would start it."""
    before = before and AutoscalingPolicy(**before)
    await _stored(
        session,
        replicas=0,
        autoscaling_policy=before,
        scaling_schedule=_all_day(0),
        scaling_status=_stop("SCHEDULE"),
    )
    row = await _set_policy(session, policy)
    status = row.scaling_status
    assert (row.replicas, status.run_intent, status.stopped_by) == (0, "ACTIVE", None)
    assert status.scaled_to_zero_at is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replicas, status, paused",
    [(0, _stop("USER"), True), (0, _stop("USER"), False), (2, None, False)],
)
async def test_autoscaling_leaves_the_rest_as_it_is_beside_a_schedule(
    session, replicas, status, paused
):
    """Pausing a schedule is a stop by the user, which outlasts it."""
    await _stored(
        session,
        replicas=replicas,
        scaling_schedule=_all_day(2, paused=paused),
        scaling_status=status,
    )
    row = await _set_policy(session, POLICY)
    assert (row.replicas, row.scaling_status) == (replicas, status)


@pytest.mark.asyncio
@pytest.mark.parametrize("before", [POLICY, OBSERVED, PAUSED])
@pytest.mark.parametrize("policy", [OFF, None])
@pytest.mark.parametrize(
    "schedule, replicas, intent, stopped_by",
    [
        (_all_day(2), 2, "ACTIVE", None),
        (_all_day(0), 0, "STOPPED", "SCHEDULE"),
        (_all_day(2, paused=True), 0, "STOPPED", "USER"),
    ],
)
async def test_a_schedule_takes_over_when_autoscaling_ends(
    session, before, policy, schedule, replicas, intent, stopped_by
):
    await _stored(
        session,
        replicas=4,
        autoscaling_policy=AutoscalingPolicy(**before),
        scaling_schedule=schedule,
    )
    row = await _set_policy(session, policy)
    status = row.scaling_status
    assert (row.replicas, status.run_intent) == (replicas, intent)
    assert status.stopped_by == stopped_by
    assert row.scaling_schedule == schedule


@pytest.mark.asyncio
async def test_an_edit_of_the_policy_alone_keeps_the_count_beside_a_schedule(session):
    await _stored(
        session,
        replicas=4,
        autoscaling_policy=AutoscalingPolicy(**POLICY),
        scaling_schedule=_all_day(2),
    )
    row = await _set_policy(session, {**POLICY, "max_replicas": 6})
    assert (row.replicas, row.scaling_status) == (4, None)


async def _write(session, how, ctx, cluster_id):
    if how == "create":
        write = ModelCreate(**{**SPEC, "cluster_id": cluster_id})
        await routes.create_model(session, ctx, write, WITH_PLUGIN)
    elif how == "update":
        write = ModelUpdate(**{**SPEC, "cluster_id": cluster_id})
        await routes.update_model(session, ctx, 1, write, WITH_PLUGIN)
    else:
        document = DeploymentImportRequest(
            content=_document(), cluster_id=cluster_id, dry_run=how == "import preview"
        )
        await routes.import_models(session, ctx, document, WITH_PLUGIN)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["create", "update", "import", "import preview"])
@pytest.mark.parametrize(
    "cluster, status", [("private", 404), ("missing", 404), ("shared", 403)]
)
async def test_the_cluster_is_checked_before_a_plugin_is_asked(
    session, how, cluster, status
):
    """What a plugin answers may depend on the cluster, so only an organization
    that owns it gets that far."""
    other_org = ORG_ID + 1
    session.add(Cluster(id=2, name="c2", owner_principal_id=other_org))
    await session.commit()
    if how == "update":
        await _stored(session)
    ctx = _ctx()
    ctx.is_platform_admin = ctx.user.is_admin = False
    ctx.org_role = OrgRole.OWNER
    ctx.accessible_cluster_ids = {2} if cluster == "shared" else set()
    cluster_id = 99 if cluster == "missing" else 2
    with pytest.raises(HTTPException) as refused:
        await _write(session, how, ctx, cluster_id)
    assert refused.value.status_code == status
    if status == 404:
        assert refused.value.message == f"Cluster {cluster_id} not found"
    assert _AutoscalingPlugin.calls == []
