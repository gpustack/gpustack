from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy import event, func
from sqlalchemy.engine.result import IteratorResult, SimpleResultMetaData
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import Session
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import NotFoundException
from gpustack.api.tenant import TenantContext
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelInstance,
    ModelUpdate,
    PDRevisionState,
    RoleSpec,
    ScalingSchedule,
    ScalingScheduleRule,
    RequestPriorityModeEnum,
    LoraListEntry,
)
from gpustack.server import model_revisions
from gpustack.server.model_revisions import (
    REVISION_FIELDS,
    append_revision,
    build_rollback_preview,
    deployment_spec,
    ensure_baseline,
    execution_spec,
    latest_revision,
    pd_revision_status,
    lock_model,
    prepare_history_read,
    prune_revisions,
    public_pd_plan,
    record_update,
    rollback_spec,
)


def model(**values):
    return Model(
        **dict(
            {
                "id": 1,
                "name": "qwen",
                "source": "huggingface",
                "huggingface_repo_id": "org/qwen",
                "owner_principal_id": 5,
            },
            **values,
        )
    )


@pytest.mark.parametrize(
    "image_name",
    [None, "example/router:1", "example/router@sha256:" + "b" * 64],
)
def test_public_pd_plan_keeps_enabled_features_and_redacts_runtime_inputs(image_name):
    digest = "sha256:" + "a" * 64
    summary = public_pd_plan(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 2,
            "router": "vLLM Router",
            "features": ["kv_event_routing"],
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {
                "router": {
                    "command_source": "backend",
                    "image_name": image_name,
                    "artifact": {
                        "image_name": "example/router:1",
                        "manifest_digest": digest,
                    },
                    "run_command": "--secret fixture-sensitive",
                    "env": {"TEST_TOKEN": "fixture-sensitive"},
                }
            },
        }
    )
    assert summary.features == ["kv_event_routing"]
    assert summary.roles["router"].image_name == (image_name or "example/router:1")
    assert summary.roles["router"].manifest_digest == digest
    assert "fixture-sensitive" not in summary.model_dump_json()


class HistorySession:
    """In-memory client boundary for revision queries, without a database."""

    def __init__(self):
        self.rows = []
        self.statements = []
        self.flush = AsyncMock()
        self.commit = AsyncMock()
        self.rollback = AsyncMock()

    def add(self, row):
        row.id = len(self.rows) + 1
        self.rows.append(row)

    async def exec(self, statement):
        self.statements.append(statement)
        params = statement.compile().params
        rows = sorted(
            [r for r in self.rows if r.model_id == params['model_id_1']],
            key=lambda r: r.revision,
            reverse=True,
        )
        offset = (
            statement._offset_clause.value
            if statement._offset_clause is not None
            else 0
        )
        limit = statement._limit_clause.value
        rows = rows[offset : offset + limit]
        scalar = len(statement.selected_columns) == 1
        value = (rows[0].revision if scalar else rows[0]) if rows else None
        return SimpleNamespace(first=lambda: value)

    async def execute(self, statement):
        self.statements.append(statement)
        params = statement.compile().params
        self.rows = [
            r
            for r in self.rows
            if not (
                r.model_id == params['model_id_1']
                and r.revision < params['revision_1']
                and r.id not in params.get('id_1', [])
            )
        ]


def test_revision_fields_explicitly_classify_model_update_fields():
    fields = set(ModelUpdate.model_fields)
    recorded = set(REVISION_FIELDS)
    excluded = {
        # Resource identity, ownership and access remain attached to the live model.
        "name",
        "owner_principal_id",
        "cluster_id",
        "access_policy",
        # Annotations and history policy do not change deployment configuration.
        "description",
        "revision_history_limit",
        "pd_plan_commit",
        # Runtime observations and derived model capabilities are not user intent.
        "ready_replicas",
        "meta",
        "distributable",
    }
    assert len(recorded) == len(REVISION_FIELDS), "Duplicate revision fields"
    assert not recorded - fields, f"Unknown revision fields: {recorded - fields}"
    assert not excluded - fields, f"Unknown exclusions: {excluded - fields}"
    assert not recorded & excluded, f"Conflicting exclusions: {recorded & excluded}"
    missing = fields - recorded - excluded
    assert not missing, f"Classify new fields as recorded or excluded: {missing}"


def test_projection_excludes_identity_status_and_retention():
    current = model(
        revision_history_limit=0,
        ready_replicas=8,
        description="text",
        meta={"n_params": 123},
        env={"EXAMPLE_TOKEN": "fixture-value"},
    )
    spec = deployment_spec(current)
    for key in (
        "name",
        "owner_principal_id",
        "cluster_id",
        "revision_history_limit",
        "ready_replicas",
        "meta",
        "description",
        "id",
        "state",
    ):
        assert key not in spec
    assert spec["env"] == {"EXAMPLE_TOKEN": "fixture-value"}
    spec["env"]["EXAMPLE_TOKEN"] = "changed"
    assert current.env["EXAMPLE_TOKEN"] == "fixture-value"


def test_lora_snapshot_uses_portable_names_without_runtime_files():
    current = model(
        lora_list=[
            LoraListEntry(
                lora_name="qwen:adapter",
                lora_repo_name="org/adapter",
                path="/runtime",
                model_file_id=9,
            )
        ]
    )
    adapter = deployment_spec(current)["lora_list"][0]
    assert adapter["lora_name"] == "adapter"
    assert "path" not in adapter and "model_file_id" not in adapter
    assert current.lora_list[0].lora_name == "qwen:adapter"


def test_role_empty_override_is_distinct_from_inheritance():
    inherited = model(roles=[RoleSpec(name="worker", env=None)])
    empty = model(roles=[RoleSpec(name="worker", env={})])
    assert deployment_spec(inherited) != deployment_spec(empty)


@pytest.mark.parametrize(
    "mandate,legacy,changed",
    [
        ("strict", False, False),
        ("warn", False, False),
        (None, True, False),
        (None, False, True),
    ],
)
def test_rollback_preview_only_reports_writable_validation_preferences(
    config, monkeypatch, mandate, legacy, changed
):
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    current = model(
        scheduler_validation="warn",
        roles=[RoleSpec(name="prefill", scheduler_validation="strict")],
    )
    latest = ModelRevision(model_id=1, revision=2, spec=deployment_spec(current))
    spec = deployment_spec(current)
    if legacy:
        del spec["scheduler_validation"]
        del spec["roles"][0]["scheduler_validation"]
    else:
        spec["scheduler_validation"] = "strict"
        spec["roles"][0]["scheduler_validation"] = None
    target = ModelRevision(model_id=1, revision=1, spec=deepcopy(spec))

    preview = build_rollback_preview(current, latest, target, None)

    assert preview.changed is changed
    assert [change.field for change in preview.changes] == (
        ["scheduler_validation", "roles"] if changed else []
    )
    if changed:
        assert preview.desired["scheduler_validation"] == "strict"
        assert "scheduler_validation" not in preview.desired["roles"][0]
    else:
        assert preview.desired == preview.current
    assert target.spec == spec


def test_locked_rollback_restores_role_settings_but_keeps_preferences_by_name(
    config, monkeypatch
):
    monkeypatch.setattr(config, "scheduler_validation", "strict")
    current = deployment_spec(
        model(roles=[RoleSpec(name="prefill", scheduler_validation="warn")])
    )
    target = deployment_spec(
        model(
            roles=[
                RoleSpec(name="decode", scheduler_validation="strict"),
                RoleSpec(name="prefill", replicas=2),
            ],
        )
    )
    desired = rollback_spec(current, deepcopy(target))
    assert desired["roles"] == [
        {**target["roles"][0], "scheduler_validation": None},
        {**target["roles"][1], "scheduler_validation": "warn"},
    ]


def test_schedule_snapshot_uses_baseline_instead_of_live_replica_count():
    current = model(
        replicas=9,
        scaling_schedule=ScalingSchedule(
            enabled=True,
            baseline_replicas=2,
            rules=[
                ScalingScheduleRule(
                    start_cron="0 8 * * *", duration_seconds=60, replicas=9
                )
            ],
        ),
    )
    before = deployment_spec(current)
    current.replicas = 0
    current.scaling_schedule.paused = True
    assert deployment_spec(current) == before
    assert before["replicas"] == 2
    assert "paused" not in before["scaling_schedule"]


@pytest.mark.parametrize("value", [-1, -10])
def test_retention_rejects_negative_values(value):
    with pytest.raises(ValidationError):
        ModelUpdate(
            name="qwen",
            source="huggingface",
            huggingface_repo_id="org/qwen",
            revision_history_limit=value,
        )


@pytest.mark.asyncio
async def test_baseline_is_idempotent_and_records_no_actor():
    session = HistorySession()
    current = model()
    first = await ensure_baseline(session, current)
    assert await ensure_baseline(session, current) is first
    assert len(session.rows) == 1
    assert first.created_by is None
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 1, 10])
async def test_retention_keeps_latest_and_versions_continue_increasing(limit):
    session = HistorySession()
    current = model(revision_history_limit=limit)
    latest = await append_revision(session, current, 1, 99)
    for number in range(2, 16):
        before = deployment_spec(current)
        current.backend_parameters = [f"--max-model-len={number}"]
        await record_update(session, current, before, latest, 99)
        latest = await latest_revision(session, current.id)
    assert [row.revision for row in session.rows] == list(range(15 - limit, 16))
    assert len(session.rows) == limit + 1
    assert latest.revision == 15
    assert latest.created_by == 99
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_pd_revision_status_projects_numbers_without_loading_configuration():
    current = model()
    current.pd_revision_state = PDRevisionState(
        running_revision_id=25, target_revision_id=26, last_successful_revision_id=25
    )
    session = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(all=lambda: [(25, 12), (26, 13), (28, 14)])
        )
    )

    view = await pd_revision_status(session, current)

    assert view.model_dump() == {
        "saved_revision": 14,
        "running_revision": 12,
        "target_revision": 13,
        "last_successful_revision": 12,
    }
    statement = session.exec.await_args.args[0]
    assert "model_revisions.spec" not in str(statement)
    assert "model_revisions.plan" not in str(statement)
    assert "model_revisions.model_id" in str(statement)


@pytest.mark.asyncio
async def test_unbound_pd_status_exposes_newly_saved_plan():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(ModelRevision.__table__.create)
        current = model(
            replicas=1,
            disaggregation=DisaggregationSpec(mode="vllm-nixl"),
            pd_revision_state=None,
        )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            latest = await ensure_baseline(session, current)
            before = deployment_spec(current)
            current.description = "Updated description"
            latest = await record_update(session, current, before, latest)
            assert latest.plan is None
            assert await pd_revision_status(session, current) is None
            assert await model_revisions.list_pd_revision_status(
                session, [current]
            ) == ({}, {})

            saved = await record_update(
                session, current, before, latest, plan={"recipe_revision": 2}
            )
            current.pd_revision_state = PDRevisionState()
            view = await pd_revision_status(session, current)

            assert view is not None
            assert view.saved_revision == saved.revision
            assert view.running_revision is None
            assert view.target_revision is None
            heads, statuses = await model_revisions.list_pd_revision_status(
                session, [current]
            )
            assert heads[current.id].id == saved.id
            assert statuses == {current.id: view}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pruning_keeps_referenced_revisions_beyond_history_limit():
    session = HistorySession()
    current = model(revision_history_limit=0)
    first = await append_revision(session, current, 1)
    await append_revision(session, current, 2)
    target = await append_revision(session, current, 3)
    successful = await append_revision(session, current, 4)
    await append_revision(session, current, 5)
    current.pd_revision_state = PDRevisionState(
        running_revision_id=first.id,
        target_revision_id=target.id,
        last_successful_revision_id=successful.id,
    )
    await prune_revisions(session, current)
    assert [row.revision for row in session.rows] == [1, 3, 4, 5]


@pytest.mark.asyncio
async def test_pruning_preserves_revision_bound_to_a_live_model_instance():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(ModelRevision.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)
        current = model(revision_history_limit=0)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            active, deleted, foreign, newest = [
                await append_revision(session, current, number)
                for number in range(1, 5)
            ]
            for revision, model_id, deleted_at in (
                (active, current.id, None),
                (deleted, current.id, datetime.now(timezone.utc)),
                (foreign, current.id + 1, None),
            ):
                session.add(
                    ModelInstance(
                        name=f"member-{revision.id}",
                        model_id=model_id,
                        model_name=current.name,
                        source=current.source,
                        huggingface_repo_id=current.huggingface_repo_id,
                        pd_revision_id=revision.id,
                        deleted_at=deleted_at,
                    )
                )
            await session.flush()

            await prune_revisions(session, current)

            remaining = await session.exec(
                select(ModelRevision.id).order_by(ModelRevision.id)
            )
            assert remaining.all() == [active.id, newest.id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_noop_and_status_changes_do_not_add_versions():
    session = HistorySession()
    current = model()
    latest = await ensure_baseline(session, current)
    before = deployment_spec(current)
    current.ready_replicas = 1
    current.state_message = "ready"
    current.meta = {"runtime": "value"}
    current.description = "edited description"
    await record_update(session, current, before, latest, 99)
    assert len(session.rows) == 1


@pytest.mark.asyncio
async def test_explicit_plan_change_creates_a_detached_revision_without_spec_edits():
    session = HistorySession()
    current = model()
    before = deployment_spec(current)
    plan = {"schema_version": 1, "roles": {"router": {"backend_version": "1.2"}}}
    latest = await append_revision(session, current, 1, plan=plan)
    assert latest.plan == plan

    plan["roles"]["router"]["backend_version"] = "1.3"
    assert latest.plan["roles"]["router"]["backend_version"] == "1.2"
    await record_update(session, current, before, latest, plan=plan)
    assert len(session.rows) == 2
    assert session.rows[-1].plan == plan
    assert session.rows[-1].spec == latest.spec
    session.commit.assert_not_awaited()

    await record_update(session, current, before, session.rows[-1], plan=plan)
    assert len(session.rows) == 2


@pytest.mark.asyncio
async def test_omitted_and_explicit_empty_plans_are_distinct():
    session = HistorySession()
    current = model()
    plan = {"schema_version": 1}
    latest = await append_revision(session, current, 1, plan=plan)
    before = deployment_spec(current)

    await record_update(session, current, before, latest)
    assert len(session.rows) == 1
    await record_update(session, current, before, latest, plan=None)
    assert len(session.rows) == 2
    assert session.rows[-1].plan is None


@pytest.mark.asyncio
async def test_generic_proxy_change_creates_revision():
    session = HistorySession()
    current = model(generic_proxy=False)
    latest = await ensure_baseline(session, current)
    before = deployment_spec(current)
    current.generic_proxy = True
    await record_update(session, current, before, latest, 99)
    assert [row.spec["generic_proxy"] for row in session.rows] == [False, True]


@pytest.mark.asyncio
async def test_request_priority_mode_change_is_recorded_and_restarts():
    """Recorded, and an execution field: with the mode on, the worker starts
    the engine on priority scheduling, so a change has to reach the
    instances rather than leave the gateway translating a priority into an
    engine started without it."""
    session = HistorySession()
    current = model(request_priority_mode=RequestPriorityModeEnum.AUTO)
    latest = await ensure_baseline(session, current)
    before = deployment_spec(current)
    current.request_priority_mode = RequestPriorityModeEnum.DECREASE
    await record_update(session, current, before, latest, 99)

    modes = [row.spec["request_priority_mode"] for row in session.rows]
    assert modes == [
        RequestPriorityModeEnum.AUTO.value,
        RequestPriorityModeEnum.DECREASE.value,
    ]

    turned = dict(deployment_spec(current))
    turned["request_priority_mode"] = RequestPriorityModeEnum.OFF.value
    assert execution_spec(turned) != execution_spec(deployment_spec(current))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "statement,value",
    [
        (select(func.count()).select_from(ModelRevision), 5),
        (select(ModelRevision.revision), 3),
    ],
)
async def test_sqlmodel_single_column_queries_return_scalars(
    monkeypatch, statement, value
):
    # The driver boundary returns rows; SQLModel performs scalar unwrapping.
    monkeypatch.setattr(
        Session,
        "execute",
        lambda *args, **kwargs: IteratorResult(
            SimpleResultMetaData(["value"]), iter([(value,)])
        ),
    )
    async with AsyncSession() as session:
        assert (await session.exec(statement)).one() == value


@pytest.mark.asyncio
async def test_list_batches_revision_heads_and_references_without_cross_model_state():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(ModelRevision.__table__.create)
        first = model(
            id=1,
            pd_revision_state=PDRevisionState(
                running_revision_id=11,
                target_revision_id=12,
                last_successful_revision_id=10,
            ),
        )
        second = model(
            id=2,
            pd_revision_state=PDRevisionState(
                running_revision_id=21, last_successful_revision_id=11
            ),
        )
        unbound = model(id=4)
        page = [first, second, unbound]
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add_all(
                [
                    ModelRevision(
                        id=id, model_id=owner, revision=revision, spec={}, plan=plan
                    )
                    for id, owner, revision, plan in [
                        (10, 1, 1, None),
                        (11, 1, 2, None),
                        (12, 1, 3, None),
                        (13, 1, 4, {"recipe_revision": 5}),
                        (21, 2, 1, {"recipe_revision": 2}),
                        (30, 3, 1, None),
                        (40, 4, 1, None),
                        (50, 5, 1, None),
                    ]
                ]
            )
            await session.commit()
            expected = {
                item.id: await pd_revision_status(session, item) for item in page
            }
            queries = []

            @event.listens_for(engine.sync_engine, "before_cursor_execute")
            def count_queries(_, __, statement, *args):
                queries.append(statement)

            heads, statuses = await model_revisions.list_pd_revision_status(
                session, page
            )
            assert statuses == {key: value for key, value in expected.items() if value}
            assert statuses[2].last_successful_revision is None
            assert {key: item.id for key, item in heads.items()} == {1: 13, 2: 21}
            assert heads[1].plan == {"recipe_revision": 5}
            assert len(queries) == 2
            assert "model_revisions.spec" not in " ".join(queries)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_retention_change_prunes_only_this_deployment_without_new_version():
    session = HistorySession()
    current = model()
    for number in range(1, 8):
        await append_revision(session, current, number)
    await append_revision(session, model(id=2), 1)
    before = deployment_spec(current)
    current.revision_history_limit = 0
    await record_update(session, current, before, await latest_revision(session, 1))
    assert [(r.model_id, r.revision) for r in session.rows] == [(1, 7), (2, 1)]
    current.revision_history_limit = 10
    await prune_revisions(session, current)
    assert len(session.rows) == 2


@pytest.mark.asyncio
async def test_rollback_snapshot_creates_new_version_even_if_target_is_pruned():
    session = HistorySession()
    current = model(revision_history_limit=1, backend_parameters=["--a"])
    first = await append_revision(session, current, 1)
    before = deployment_spec(current)
    current.backend_parameters = ["--b"]
    await record_update(session, current, before, first)
    before = deployment_spec(current)
    current.backend_parameters = first.spec["backend_parameters"]
    await record_update(session, current, before, await latest_revision(session, 1))
    assert [r.revision for r in session.rows] == [2, 3]
    assert session.rows[-1].spec == first.spec


@pytest.mark.asyncio
async def test_lock_refreshes_parent_and_denies_other_tenant():
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(one_or_none=lambda: model()))
    )
    ctx = TenantContext(
        user=None, is_platform_admin=False, current_principal_id=8, org_role=None
    )
    with pytest.raises(NotFoundException):
        await lock_model(session, ctx, 1)
    statement = session.exec.await_args.args[0]
    assert statement.get_execution_options()["populate_existing"]
    for dialect in (mysql.dialect(), postgresql.dialect()):
        assert "FOR UPDATE" in str(statement.compile(dialect=dialect))


@pytest.mark.asyncio
async def test_history_queries_use_current_reads_under_repeatable_read():
    session = HistorySession()
    await ensure_baseline(session, model())
    await prune_revisions(session, model())
    for statement in session.statements:
        assert "FOR UPDATE" in str(statement.compile(dialect=mysql.dialect()))


@pytest.fixture
def read_ctx():
    return TenantContext(
        user=None, is_platform_admin=False, current_principal_id=5, org_role=None
    )


def read_session(*values):
    return SimpleNamespace(
        exec=AsyncMock(
            side_effect=[
                SimpleNamespace(
                    first=lambda value=value: value,
                    one_or_none=lambda value=value: value,
                )
                for value in values
            ]
        ),
        add=Mock(),
        flush=AsyncMock(),
        commit=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_existing_history_is_read_without_locks_or_writes(read_ctx):
    session = read_session(model(), 7)
    await prepare_history_read(session, read_ctx, 1)
    assert session.exec.await_count == 2
    for call in session.exec.await_args_list:
        for dialect in (mysql.dialect(), postgresql.dialect()):
            assert "FOR UPDATE" not in str(call.args[0].compile(dialect=dialect))
    assert "model_revisions.spec" not in str(session.exec.await_args.args[0])
    session.add.assert_not_called()
    session.flush.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("parent", [None, model(owner_principal_id=8)])
async def test_history_read_checks_parent_before_querying_revisions(read_ctx, parent):
    session = read_session(parent)
    with pytest.raises(NotFoundException):
        await prepare_history_read(session, read_ctx, 1)
    assert session.exec.await_count == 1
    assert "model_revisions" not in str(session.exec.await_args.args[0])
    session.add.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("initialized_by_another_request", [False, True])
async def test_missing_history_rechecks_under_lock_and_ends_read_snapshot(
    read_ctx, initialized_by_another_request
):
    current = model(replicas=3)
    concurrent_revision = (
        ModelRevision(model_id=1, revision=2, spec=deployment_spec(current))
        if initialized_by_another_request
        else None
    )
    session = read_session(model(replicas=1), None, current, concurrent_revision)
    await prepare_history_read(session, read_ctx, 1)
    calls = session.exec.await_args_list
    assert len(calls) == 4
    assert calls[2].args[0].get_execution_options()["populate_existing"]
    for index, call in enumerate(calls):
        for dialect in (mysql.dialect(), postgresql.dialect()):
            sql = str(call.args[0].compile(dialect=dialect))
            assert ("FOR UPDATE" in sql) == (index >= 2)
    if initialized_by_another_request:
        session.add.assert_not_called()
        session.flush.assert_not_awaited()
    else:
        session.add.assert_called_once()
        baseline = session.add.call_args.args[0]
        assert baseline.revision == 1
        assert baseline.spec["replicas"] == 3
        assert baseline.created_by is None
        session.flush.assert_awaited_once()
    # A fresh transaction must see the baseline even when the initial read
    # snapshot predates another request's committed initialization.
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("parent", [None, model(owner_principal_id=8)])
async def test_baseline_initialization_rechecks_parent_visibility(read_ctx, parent):
    session = read_session(model(), None, parent)
    with pytest.raises(NotFoundException):
        await prepare_history_read(session, read_ctx, 1)
    assert session.exec.await_count == 3
    session.add.assert_not_called()
    session.commit.assert_not_awaited()
