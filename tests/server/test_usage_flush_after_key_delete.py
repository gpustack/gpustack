"""Usage flush after the API key was deleted.

The key leaves ``api_keys`` when it is deleted, and ``deleted_api_keys``
keeps its identity. The flush loads both by ``access_key`` and feeds them
to the same grouping, so the report resolves to the tombstone: its id, name
and owner land on the rollup and the audit row, and an Org's usage is
billed to the Org rather than to the caller's personal principal. A report
naming the key by id gets that row among any sharing the access key; one
without an id gets the live row first, then the tombstone. Run against a
real database, because what is checked is that the resolved fields survive
the whole ingest path.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes import organizations
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.metrics_collector import ModelUsageMetrics, store_usage_metrics

NOW = datetime(2026, 9, 11, 12, 0, 0)
DELETED_AT = datetime(2026, 9, 11, 12, 0, 1)
# 1757548800000 ms = 2026-09-11 UTC.
COMPLETED_AT_MS = 1757548800000

USER_ID = 7
ORG_A_ID = 10
ORG_B_ID = 11


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    # The model's ``owner_principal_id`` foreign key cascades like the
    # migration's; SQLite enforces it only with the pragma on.
    event.listen(engine.sync_engine, "connect", _pragma("PRAGMA foreign_keys=ON"))
    async with engine.begin() as conn:
        for table in (
            Model,
            ModelProvider,
            Principal,
            ApiKey,
            DeletedApiKey,
            ModelRoute,
            Cluster,
            ModelUsage,
            ModelUsageDetails,
        ):
            await conn.run_sync(table.__table__.create)

    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Principal(
                id=USER_ID,
                kind=PrincipalType.USER,
                name="alice",
                source="local",
                is_admin=False,
                is_active=True,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        for org_id, org_name in ((ORG_A_ID, "org-a"), (ORG_B_ID, "org-b")):
            s.add(
                Principal(
                    id=org_id,
                    kind=PrincipalType.ORG,
                    name=org_name,
                    is_admin=False,
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
        # The model's owner defaults to the platform principal, and the
        # foreign key is enforced here.
        s.add(
            Principal(
                id=1,
                kind=PrincipalType.ORG,
                name="platform",
                is_admin=False,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await s.commit()
        # The model names the platform principal, which now exists.
        s.add(
            Model(
                id=1,
                name="qwen3-0.6b",
                source="huggingface",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await s.commit()

        @asynccontextmanager
        async def _session(bind=None):
            yield s

        monkeypatch.setattr("gpustack.server.metrics_collector.async_session", _session)
        yield s
    await engine.dispose()


def _pragma(statement):
    def _execute(dbapi_connection, _record):
        dbapi_connection.execute(statement)

    return _execute


async def _key(
    session,
    *,
    id,
    name,
    access_key,
    owner_principal_id,
    deleted=False,
    deleted_at=DELETED_AT,
):
    identity = dict(
        id=id,
        name=name,
        user_id=USER_ID,
        owner_principal_id=owner_principal_id,
        access_key=access_key,
        is_custom=True,
    )
    if deleted:
        # What ``DeletedApiKeyService.record`` leaves behind.
        session.add(DeletedApiKey(deleted_at=deleted_at, **identity))
    else:
        session.add(
            ApiKey(
                hashed_secret_key=f"hash-{id}",
                created_at=NOW,
                updated_at=NOW,
                **identity,
            )
        )
    await session.commit()


def _metric(**overrides):
    fields = {
        "model": "qwen3-0.6b",
        "model_id": 1,
        "user_id": USER_ID,
        "input_token": 10,
        "output_token": 20,
        "completed": True,
        "completed_at": COMPLETED_AT_MS,
    }
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


async def _stored(session):
    rollups = (await session.exec(select(ModelUsage))).all()
    details = (await session.exec(select(ModelUsageDetails))).all()
    return rollups, details


def _attribution(row):
    return (row.api_key_id, row.api_key_name, row.consumer_principal_id)


@pytest.mark.asyncio
async def test_a_direct_report_resolves_the_deleted_org_key_from_its_tombstone(
    session,
):
    """The direct path stamps ``api_key_id`` at request time; the key is an
    Org's and was deleted before the flush."""
    await _key(
        session,
        id=3,
        name="org-key",
        access_key="ak-org-direct",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )

    await store_usage_metrics(
        [_metric(access_key="ak-org-direct", api_key_id=3)],
        [_metric(access_key="ak-org-direct", api_key_id=3)],
    )

    (rollup,), (detail,) = await _stored(session)
    for row in (rollup, detail):
        assert _attribution(row) == (3, "org-key", ORG_A_ID)
        assert row.consumer_name == "org-a"


@pytest.mark.asyncio
async def test_a_gateway_report_naming_only_the_access_key_resolves_the_tombstone(
    session,
):
    """A plugin that does not send ``api_key_id`` yet: the tombstone is the
    only row under the access key, and it is what the report resolves to."""
    await _key(
        session,
        id=3,
        name="org-key",
        access_key="ak-org-gateway",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )

    await store_usage_metrics([_metric(access_key="ak-org-gateway")])

    (rollup,), _ = await _stored(session)
    assert _attribution(rollup) == (3, "org-key", ORG_A_ID)


@pytest.mark.asyncio
async def test_a_tombstone_and_its_replacement_each_keep_their_own_reports(
    session,
):
    """A custom key recreated under the same value shares ``access_key``
    with its tombstone. Each report names its key by id and lands on that
    key -- and that key's owner -- never on the other."""
    await _key(
        session,
        id=3,
        name="old-key",
        access_key="ak-shared",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )
    await _key(
        session,
        id=4,
        name="new-key",
        access_key="ak-shared",
        owner_principal_id=ORG_B_ID,
    )

    await store_usage_metrics(
        [
            _metric(access_key="ak-shared", api_key_id=3),
            _metric(access_key="ak-shared", api_key_id=4),
        ],
        [
            _metric(access_key="ak-shared", api_key_id=3, request_id="old"),
            _metric(access_key="ak-shared", api_key_id=4, request_id="new"),
        ],
    )

    rollups, details = await _stored(session)
    assert {_attribution(row) for row in rollups} == {
        (3, "old-key", ORG_A_ID),
        (4, "new-key", ORG_B_ID),
    }
    assert {_attribution(row) for row in details} == {
        (3, "old-key", ORG_A_ID),
        (4, "new-key", ORG_B_ID),
    }


@pytest.mark.asyncio
async def test_a_report_without_an_id_takes_the_live_row(session):
    """Without an id to go by, the live key is the one that was used: a
    request cannot have authenticated with a key that was already deleted."""
    await _key(
        session,
        id=3,
        name="old-key",
        access_key="ak-shared-legacy",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )
    await _key(
        session,
        id=4,
        name="new-key",
        access_key="ak-shared-legacy",
        owner_principal_id=ORG_B_ID,
    )

    await store_usage_metrics([_metric(access_key="ak-shared-legacy")])

    (rollup,), _ = await _stored(session)
    assert _attribution(rollup) == (4, "new-key", ORG_B_ID)


@pytest.mark.asyncio
async def test_a_report_without_an_id_lands_on_the_tombstone_deleted_last(session):
    """Org A's key is deleted, the same value is recreated under Org B, used
    and deleted again before the flush. No live row is left, and the report
    names no id: the tombstone deleted last is the key that was live when
    the request ran, and the one billed. The oldest tombstone would bill
    Org B's usage to Org A."""
    await _key(
        session,
        id=3,
        name="key-a",
        access_key="ak-twice",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )
    await _key(
        session,
        id=4,
        name="key-b",
        access_key="ak-twice",
        owner_principal_id=ORG_B_ID,
        deleted=True,
        deleted_at=DELETED_AT + timedelta(seconds=30),
    )

    await store_usage_metrics([_metric(access_key="ak-twice")])

    (rollup,), _ = await _stored(session)
    assert _attribution(rollup) == (4, "key-b", ORG_B_ID)
    assert rollup.consumer_name == "org-b"


@pytest.mark.asyncio
async def test_a_deleted_key_and_its_recreation_in_one_org_keep_separate_rollups(
    session,
):
    """A key deleted and recreated under the same value in the same Org: the
    reports share ``access_key`` and ``consumer_principal_id`` with it, so
    only ``api_key_id`` in the rollup lookup keeps their rows apart."""
    await _key(
        session,
        id=3,
        name="old-key",
        access_key="ak-recreated",
        owner_principal_id=ORG_A_ID,
        deleted=True,
    )
    await _key(
        session,
        id=4,
        name="new-key",
        access_key="ak-recreated",
        owner_principal_id=ORG_A_ID,
        deleted=True,
        deleted_at=DELETED_AT + timedelta(seconds=30),
    )

    await store_usage_metrics(
        [
            _metric(access_key="ak-recreated", api_key_id=3),
            _metric(access_key="ak-recreated", api_key_id=4),
        ]
    )

    rollups, _ = await _stored(session)
    assert {
        (row.api_key_id, row.api_key_name, row.request_count) for row in rollups
    } == {
        (3, "old-key", 1),
        (4, "new-key", 1),
    }


@pytest.mark.asyncio
async def test_reports_without_an_id_accumulate_into_the_rollup_without_one(
    session,
):
    """Cookie traffic names no key, and a report whose key row is gone keeps
    its ``access_key`` with no id. Both roll up under a NULL ``api_key_id``,
    and the lookup keeps matching that row: ``None`` compares as ``IS NULL``
    rather than as a value nothing equals."""
    for request_id in ("cookie-a", "cookie-b"):
        await store_usage_metrics([_metric(request_id=request_id)])
    for request_id in ("gone-a", "gone-b"):
        await store_usage_metrics(
            [_metric(access_key="ak-gone", request_id=request_id)]
        )

    rollups, _ = await _stored(session)
    by_access_key = {row.access_key: row for row in rollups}
    assert set(by_access_key) == {None, "ak-gone"}
    for row in rollups:
        assert row.api_key_id is None
        assert row.request_count == 2


@pytest.mark.asyncio
async def test_a_deleted_all_scope_key_falls_back_to_the_callers_personal_domain(
    session,
):
    """An admin "All"-scope key has no owner, live or deleted: its usage is
    the caller's own, as it was before the delete."""
    await _key(
        session,
        id=3,
        name="admin-key",
        access_key="ak-admin",
        owner_principal_id=None,
        deleted=True,
    )

    await store_usage_metrics(
        [_metric(access_key="ak-admin", api_key_id=3, organization_id="99")]
    )

    (rollup,), _ = await _stored(session)
    assert _attribution(rollup) == (3, "admin-key", USER_ID)
    assert rollup.consumer_principal_kind == "user"


@pytest.mark.asyncio
async def test_the_organization_header_is_ignored_once_the_report_names_a_key(
    session,
):
    """The header is honoured only for a report that names no key at all.
    With an ``access_key`` that has neither a live row nor a tombstone -- one
    purged, or deleted before tombstones existed -- the usage falls to the
    caller, not to the header."""
    await store_usage_metrics(
        [
            _metric(access_key="ak-gone", organization_id=str(ORG_A_ID)),
            _metric(organization_id=str(ORG_A_ID), request_id="cookie"),
        ]
    )

    rollups, _ = await _stored(session)
    assert len(rollups) == 2
    by_access_key = {row.access_key: row for row in rollups}
    assert by_access_key["ak-gone"].consumer_principal_id == USER_ID
    assert by_access_key[None].consumer_principal_id == ORG_A_ID


@pytest.mark.asyncio
async def test_an_org_deletion_tombstones_its_keys_and_a_later_flush_attributes(
    session, monkeypatch
):
    """Deleting an Org cascades the keys that name it as owner at the
    database level. They are tombstoned first, so a report from the user
    who created them -- who still exists -- keeps billing the Org."""
    await _key(
        session,
        id=5,
        name="org-key",
        access_key="ak-org-deleted",
        owner_principal_id=ORG_A_ID,
    )
    monkeypatch.setattr(organizations, "_has_resources", _no_blockers)
    await organizations.delete_organization(session, ORG_A_ID)

    # The cascade took the row; the tombstone is what is left.
    live_ids = (await session.exec(select(ApiKey.id))).all()
    tombstones = (await session.exec(select(DeletedApiKey))).all()
    assert live_ids == [] and [row.id for row in tombstones] == [5]

    await store_usage_metrics(
        [_metric(access_key="ak-org-deleted", api_key_id=5)],
        [_metric(access_key="ak-org-deleted", api_key_id=5)],
    )

    (rollup,), (detail,) = await _stored(session)
    for row in (rollup, detail):
        assert _attribution(row) == (5, "org-key", ORG_A_ID)
        # The Org is gone too, so only its id is left to attribute by.
        assert row.consumer_name is None


async def _no_blockers(session, owner_principal_id):
    return []
