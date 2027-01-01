"""End-to-end audit-list tests against a real database and a real ASGI app.

The unit tests compile statements; these prove the SQL actually runs across
the hot table AND the archive table — the UNION, the ordering, the paging,
the summary and the CSV stream — and that a tenant-scoped caller never sees
another tenant's rows through any of the four endpoints.
"""

import csv
import io
from contextlib import asynccontextmanager
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.routes import usage_details as usage_details_routes
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails,
    ModelUsageDetailsArchive,
)
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.server.deps import get_current_user, get_session, get_tenant_context

NOW = datetime(2026, 12, 1, 0, 0, 0)
FULL_RANGE = {"start_date": "2026-04-01", "end_date": "2026-11-30"}
HOT_RANGE = {"start_date": "2026-06-01", "end_date": "2026-11-30"}


def _user(user_id, name, is_admin=False):
    return SimpleNamespace(
        id=user_id, name=name, is_admin=is_admin, kind=PrincipalType.USER
    )


def _ctx(user_id, name, *, is_admin=False, principal_id, org_role=None, personal=False):
    """A TenantContext stand-in; only the fields the route reads."""
    return SimpleNamespace(
        user=_user(user_id, name, is_admin=is_admin),
        is_platform_admin=is_admin,
        current_principal_id=principal_id,
        org_role=org_role,
        current_is_personal_scope=personal,
    )


def _admin_ctx():
    """Platform admin acting without a pinned Org: the cross-tenant view."""
    return _ctx(1, "admin", is_admin=True, principal_id=None)


def _org_owner_ctx(user_id, name, org_id):
    return _ctx(user_id, name, principal_id=org_id, org_role=OrgRole.OWNER)


def _personal_ctx(user_id, name):
    return _ctx(user_id, name, principal_id=user_id)


def _detail(
    row_id,
    *,
    day,
    user_id,
    user_name,
    consumer_id,
    key_id,
    route_id,
    status,
    tokens,
    tags=None,
    request_path=None,
    request_method=None,
    provider_id=None,
    cluster_id=None,
    provider_name=None,
    cluster_name=None,
    operation="chat_completion",
    media_count=0,
    media_pixels=0,
    completed=None,
):
    stamp = datetime(2026, day.month, day.day, 12)
    return dict(
        id=row_id,
        date=day,
        user_id=user_id,
        user_name=user_name,
        model_id=route_id,
        model_name=f"model-{route_id}",
        model_route_id=route_id,
        model_route_name=f"route-{route_id}",
        provider_id=provider_id,
        provider_name=provider_name,
        cluster_id=cluster_id,
        cluster_name=cluster_name,
        owner_principal_id=99,
        consumer_principal_id=consumer_id,
        api_key_id=key_id,
        api_key_name=f"key-{key_id}",
        access_key=f"ak{key_id}",
        api_key_is_custom=False,
        prompt_token_count=tokens,
        completion_token_count=tokens * 2,
        prompt_cached_token_count=0,
        completed=(status == 200) if completed is None else completed,
        status_code=status,
        operation=operation,
        media_count=media_count,
        media_pixels=media_pixels,
        started_at=stamp,
        completed_at=stamp,
        ttft_ms=100,
        request_id=f"req-{row_id}",
        tags=tags,
        request_path=request_path,
        request_method=request_method,
        created_at=stamp,
        updated_at=stamp,
    )


def _principal(principal_id, kind, name):
    return Principal(
        id=principal_id,
        kind=kind,
        name=name,
        display_name=name.title(),
        source="local",
        is_admin=False,
        is_active=True,
        created_at=NOW,
        updated_at=NOW,
    )


@pytest_asyncio.fixture
async def app_and_engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            ModelUsageDetails,
            ModelUsageDetailsArchive,
            Principal,
            ModelRoute,
            ApiKey,
            Cluster,
            ModelProvider,
        ):
            await conn.run_sync(table.__table__.create)

    async with AsyncSession(engine) as seed:
        seed.add_all(
            [
                _principal(1, PrincipalType.USER, "alice"),
                _principal(2, PrincipalType.USER, "bob"),
                _principal(10, PrincipalType.ORG, "acme"),
                # Route 100 still exists; 101 was deleted and keeps its id on
                # the row (FK-less) — the option must be flagged, not dropped.
                ModelRoute(id=100, name="route-100", created_at=NOW, updated_at=NOW),
                ModelUsageDetails(
                    **_detail(
                        1,
                        day=date(2026, 11, 2),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=200,
                        provider_id=300,
                        provider_name="OpenAI",
                        tokens=10,
                        tags={"user-agent": "curl/8.4.0", "app_id": "web"},
                        request_path="/v1/chat/completions",
                        request_method="POST",
                    )
                ),
                ModelUsageDetails(
                    **_detail(
                        2,
                        day=date(2026, 11, 1),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=201,
                        route_id=101,
                        status=500,
                        cluster_id=400,
                        cluster_name="gpu-cluster",
                        tokens=0,
                    )
                ),
                ModelUsageDetailsArchive(
                    **_detail(
                        3,
                        day=date(2026, 5, 10),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=200,
                        provider_id=300,
                        provider_name="OpenAI",
                        # An archived image generation: no tokens, metered in
                        # the images it produced and the pixels they cover.
                        tokens=0,
                        operation="image_generation",
                        media_count=4,
                        media_pixels=4 * 1024 * 1024,
                        request_path="/v1/images/generations",
                    )
                ),
                # An archived failure carrying Envoy's 503 for an offline
                # worker; read alongside the hot row 8 in the January range.
                ModelUsageDetailsArchive(
                    **_detail(
                        9,
                        day=date(2026, 1, 20),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=503,
                        completed=False,
                        tokens=0,
                    )
                ),
                # Bob's personal-scope traffic: a different tenant entirely.
                ModelUsageDetails(
                    **_detail(
                        4,
                        day=date(2026, 11, 3),
                        user_id=2,
                        user_name="bob",
                        consumer_id=2,
                        key_id=300,
                        route_id=100,
                        status=200,
                        tokens=50,
                    )
                ),
                # Two rows a replica on the previous release wrote during a
                # rolling upgrade: no outcome recorded, one completed and one
                # not. Outside every other test's range.
                ModelUsageDetails(
                    **_detail(
                        6,
                        day=date(2026, 2, 1),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=None,
                        completed=True,
                        tokens=5,
                    )
                ),
                ModelUsageDetails(
                    **_detail(
                        7,
                        day=date(2026, 2, 2),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=None,
                        completed=False,
                        tokens=0,
                    )
                ),
                # A failure carrying the gateway's own status: the worker was
                # offline, so Envoy answered 503. Outside every other test's
                # range.
                ModelUsageDetails(
                    **_detail(
                        8,
                        day=date(2026, 1, 15),
                        user_id=1,
                        user_name="alice",
                        consumer_id=10,
                        key_id=200,
                        route_id=100,
                        status=503,
                        completed=False,
                        tokens=0,
                    )
                ),
            ]
        )
        await seed.commit()

    app = FastAPI()
    register_handlers(app)
    app.include_router(usage_details_routes.router, prefix="/usage")

    state = {"ctx": _admin_ctx()}

    async def _session_dep():
        async with AsyncSession(engine) as session:
            yield session

    app.dependency_overrides[get_session] = _session_dep
    app.dependency_overrides[get_current_user] = lambda: state["ctx"].user
    app.dependency_overrides[get_tenant_context] = lambda: state["ctx"]

    @asynccontextmanager
    async def _enrichment_session():
        # Stands in for the app-wide session factory: the export resolves
        # tenant names on a connection of its own while its cursor is open.
        async with AsyncSession(engine) as session:
            yield session

    with patch.object(usage_details_routes, "async_session", _enrichment_session):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, state
    await engine.dispose()


@pytest.mark.asyncio
async def test_a_range_reads_hot_and_archive_without_duplicates(
    app_and_engine,
):
    client, _ = app_and_engine

    page1 = (
        await client.get("/usage/details", params={**FULL_RANGE, "perPage": 2})
    ).json()
    page2 = (
        await client.get(
            "/usage/details", params={**FULL_RANGE, "perPage": 2, "page": 2}
        )
    ).json()

    ids = [item["id"] for item in page1["items"]] + [
        item["id"] for item in page2["items"]
    ]
    # Newest first across BOTH tables: the archived May row sorts by its own
    # completion time, not pushed around by which table it came from.
    assert ids == [4, 1, 2, 3]
    assert page1["pagination"]["total"] == 4
    assert page1["pagination"]["totalPage"] == 2
    assert [item["archived"] for item in page2["items"]] == [False, True]
    assert page1["summary"]["requests"] == 4

    assert page1["summary"] == {
        "requests": 4,
        "failed_requests": 1,
        "input_tokens": 60,
        "input_cached_tokens": 0,
        "output_tokens": 120,
        "total_tokens": 180,
        "image_count": 4,
        "image_pixels": 4 * 1024 * 1024,
        "video_count": 0,
        "video_seconds": 0.0,
        "video_unknown_duration_requests": 0,
        "audio_characters": 0,
        "audio_seconds": 0.0,
        "audio_unknown_duration_requests": 0,
    }
    # The archived row is the image request; its units survive the archive.
    archived = page2["items"][1]
    assert archived["operation"] == "image_generation"
    assert archived["image_count"] == 4
    assert archived["image_pixels"] == 4 * 1024 * 1024
    assert [item["image_count"] for item in page1["items"]] == [0, 0]


@pytest.mark.asyncio
async def test_a_range_inside_the_window_shows_only_the_rows_in_it(app_and_engine):
    client, _ = app_and_engine

    body = (await client.get("/usage/details", params=HOT_RANGE)).json()

    assert [item["id"] for item in body["items"]] == [4, 1, 2]
    assert body["pagination"]["total"] == 3


@pytest.mark.asyncio
async def test_items_carry_the_audit_fields_the_page_shows(app_and_engine):
    client, _ = app_and_engine

    body = (
        await client.get("/usage/details", params={**FULL_RANGE, "status_code": 500})
    ).json()

    (item,) = body["items"]
    assert item["id"] == 2
    assert item["status_code"] == 500 and item["completed"] is False
    assert item["duration_ms"] == 0 and item["ttft_ms"] == 100
    assert item["time"].startswith("2026-11-01T12:00:00")
    assert item["input_tokens"] == 0 and item["total_tokens"] == 0
    assert item["route"]["id"] == 101 and item["route"]["deleted"] is True
    assert item["api_key"]["id"] == 201 and item["api_key"]["name"] == "key-201"
    assert "access_key" not in item["api_key"]
    assert item["organization"]["id"] == 10
    assert item["organization"]["name"] == "acme"


@pytest.mark.asyncio
async def test_an_org_owner_sees_only_their_consumer_rows(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details", params=FULL_RANGE)).json()

    assert sorted(item["id"] for item in body["items"]) == [1, 2, 3]
    assert {item["organization"]["id"] for item in body["items"]} == {10}
    assert body["summary"]["requests"] == 3


@pytest.mark.asyncio
async def test_an_ordinary_user_is_refused_by_every_details_endpoint(app_and_engine):
    # The per-request trail is a management view: whoever cannot see a whole
    # Org's usage gets nothing — not a personal slice of it.
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(2, "bob")

    for scope in ("all", "self"):
        response = await client.get(
            "/usage/details", params={**FULL_RANGE, "scope": scope}
        )
        assert response.status_code == 403
    response = await client.get("/usage/details/meta", params=FULL_RANGE)
    assert response.status_code == 403
    response = await client.post(
        "/usage/details/export/estimate", json={**FULL_RANGE, "scope": "self"}
    )
    assert response.status_code == 403
    response = await client.post(
        "/usage/details/export",
        json={**FULL_RANGE, "format": "csv", "scope": "self"},
    )
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_meta_lists_only_the_visible_entities_and_flags_deleted_ones(
    app_and_engine,
):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details/meta", params=FULL_RANGE)).json()

    routes = {option["id"]: option for option in body["routes"]}
    assert set(routes) == {100, 101}
    assert routes[100]["deleted"] is False and routes[101]["deleted"] is True
    keys = {option["id"]: option for option in body["api_keys"]}
    assert set(keys) == {200, 201}
    assert keys[200]["user_name"] == "alice"
    assert [option["id"] for option in body["users"]] == [1]
    assert body["status_codes"] == [200, 500]
    assert body["models"] == ["model-100", "model-101"]
    # No live provider or cluster rows exist in this fixture, so both are
    # offered and tagged deleted rather than dropped.
    assert [(o["id"], o["name"], o["deleted"]) for o in body["providers"]] == [
        (300, "OpenAI", True)
    ]
    assert [(o["id"], o["name"], o["deleted"]) for o in body["clusters"]] == [
        (400, "gpu-cluster", True)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters,expected_ids",
    [
        ({"model_name": "model-100"}, [1, 3]),
        ({"provider_id": 300}, [1, 3]),
        ({"cluster_id": 400}, [2]),
        # 2xx is success; everything from 4xx up is failure.
        ({"status": "success"}, [1, 3]),
        ({"status": "failure"}, [2]),
        ({"status": "success", "model_name": "model-101"}, []),
    ],
)
async def test_serving_side_and_status_filters_narrow_the_list(
    app_and_engine, filters, expected_ids
):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details", params={**FULL_RANGE, **filters})).json()

    assert [item["id"] for item in body["items"]] == expected_ids


@pytest.mark.asyncio
async def test_an_unknown_status_class_is_refused(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    response = await client.get(
        "/usage/details", params={**FULL_RANGE, "status": "pending"}
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_meta_hides_users_when_a_manager_narrows_to_self(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (
        await client.get("/usage/details/meta", params={**FULL_RANGE, "scope": "self"})
    ).json()

    assert body["users"] == []
    assert [option["id"] for option in body["api_keys"]] == [200, 201]


@pytest.mark.asyncio
async def test_estimate_reports_the_row_count_and_columns(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    response = await client.post("/usage/details/export/estimate", json=FULL_RANGE)

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3 and body["sheets"][0]["total"] == 3
    assert body["sheets"][0]["key"] == "details"
    assert {column["key"] for column in body["sheets"][0]["columns"]} >= {
        "time",
        "status_code",
        "input_tokens",
        "request_id",
        "organization_name",
        "image_count",
        "image_pixels",
    }


@pytest.mark.asyncio
async def test_csv_export_streams_every_visible_row_once(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    response = await client.post(
        "/usage/details/export", json={**FULL_RANGE, "format": "csv"}
    )

    assert response.status_code == 200
    assert (
        "usage_details_by_details_2026-04-01_2026-11-30.csv"
        in response.headers["content-disposition"]
    )
    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    header, rows, trailer = lines[0], lines[1:-1], lines[-1]
    assert header[:5] == [
        "Time",
        "Request ID",
        "Response ID",
        "Status Code",
        "Completed",
    ]
    assert [row[1] for row in rows] == ["req-1", "req-2", "req-3"]
    status_index = header.index("Status Code")
    assert [row[status_index] for row in rows] == ["200", "500", "200"]
    # The image units sit under the breakdown export's own column titles.
    images_index = header.index("Images Generated")
    pixels_index = header.index("Image Pixels")
    assert [row[images_index] for row in rows] == ["0", "0", "4"]
    assert [row[pixels_index] for row in rows] == ["0", "0", str(4 * 1024 * 1024)]
    assert trailer[0].startswith("# rows=3 scope=all organization=10")


@pytest.mark.asyncio
async def test_a_row_an_older_replica_wrote_without_an_outcome_is_classed_by_completed(
    app_and_engine,
):
    # During a rolling upgrade a replica on the previous release writes rows
    # without ``status_code``. Every read — the list, the totals, both status
    # filters, the options and the export — gives them the outcome ingest
    # would have: ``200`` when the request completed, ``500`` when it did not.
    client, _ = app_and_engine
    feb = {"start_date": "2026-02-01", "end_date": "2026-02-28"}

    async def ids(**params):
        body = (await client.get("/usage/details", params={**feb, **params})).json()
        return sorted(item["id"] for item in body["items"]), body

    item_ids, body = await ids()
    assert item_ids == [6, 7]
    assert {item["id"]: item["status_code"] for item in body["items"]} == {
        6: 200,
        7: 500,
    }
    assert body["summary"]["requests"] == 2
    assert body["summary"]["failed_requests"] == 1

    assert (await ids(status="success"))[0] == [6]
    assert (await ids(status="failure"))[0] == [7]
    assert (await ids(status_code=200))[0] == [6]
    assert (await ids(status_code=500))[0] == [7]

    meta = (await client.get("/usage/details/meta", params=feb)).json()
    assert meta["status_codes"] == [200, 500]

    response = await client.post("/usage/details/export", json={**feb, "format": "csv"})
    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    status_index = lines[0].index("Status Code")
    # Newest first: the failed request of the second day, then the completed.
    assert [row[status_index] for row in lines[1:-1]] == ["500", "200"]


@pytest.mark.asyncio
async def test_a_failed_request_keeps_its_reported_status(app_and_engine):
    # Envoy's 503 for an offline worker is stored and read back as 503, not
    # folded into 500: the list, the options, the summary and the status
    # filters all agree on the stored code.
    client, _ = app_and_engine
    jan = {"start_date": "2026-01-01", "end_date": "2026-01-31"}

    body = (
        await client.get("/usage/details", params={**jan, "status_code": 503})
    ).json()
    assert [item["id"] for item in body["items"]] == [9, 8]
    assert {item["id"]: item["status_code"] for item in body["items"]} == {
        9: 503,
        8: 503,
    }
    assert all(item["completed"] is False for item in body["items"])
    assert [item["archived"] for item in body["items"]] == [True, False]
    assert body["summary"]["requests"] == 2
    assert body["summary"]["failed_requests"] == 2

    meta = (await client.get("/usage/details/meta", params=jan)).json()
    assert meta["status_codes"] == [503]

    failure = (
        await client.get("/usage/details", params={**jan, "status": "failure"})
    ).json()
    assert [i["id"] for i in failure["items"]] == [9, 8]
    success = (
        await client.get("/usage/details", params={**jan, "status": "success"})
    ).json()
    assert success["items"] == []

    response = await client.post("/usage/details/export", json={**jan, "format": "csv"})
    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    status_index = lines[0].index("Status Code")
    assert [row[status_index] for row in lines[1:-1]] == ["503", "503"]

    refused = await client.get("/usage/details", params={**jan, "status_code": 600})
    assert refused.status_code == 422


@pytest.mark.asyncio
async def test_the_export_stops_at_the_row_count_it_was_planned_with(
    app_and_engine, monkeypatch
):
    # The count and the row cursor are two statements. A request committed in
    # between is in the cursor and not in the count; the list is newest first,
    # so it lands at the head. The file must still hold exactly the planned
    # rows — never more than the limit, and its trailer must be true.
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)
    planned = usage_details_routes._export_plan

    async def one_more_row_committed_after_the_count(session, user, ctx, request):
        query, summary = await planned(session, user, ctx, request)
        return query, summary.model_copy(update={"requests": summary.requests - 1})

    monkeypatch.setattr(
        usage_details_routes, "_export_plan", one_more_row_committed_after_the_count
    )

    response = await client.post(
        "/usage/details/export", json={**FULL_RANGE, "format": "csv"}
    )

    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    # The newest planned rows; the oldest was pushed out by the newer one.
    assert [row[1] for row in lines[1:-1]] == ["req-1", "req-2"]
    assert lines[-1][0].startswith("# rows=2 scope=all organization=10")


@pytest.mark.asyncio
async def test_meta_offers_every_distinct_tag_pair_and_the_tag_filter_narrows_to_it(
    app_and_engine,
):
    """The rows come back as one-column Rows; the meta has to unpack the JSON
    document out of the Row before iterating it (a Row's ``items`` is its own
    method, not the document's)."""
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details/meta", params=FULL_RANGE)).json()

    assert sorted((tag["key"], tag["value"]) for tag in body["tags"]) == [
        ("app_id", "web"),
        ("user-agent", "curl/8.4.0"),
    ]

    # The tag filter is a JSON key compared as text, over hot and archive alike.
    body = (
        await client.get(
            "/usage/details",
            params={**FULL_RANGE, "tag_key": "user-agent", "tag_value": "curl/8.4.0"},
        )
    ).json()
    assert [item["id"] for item in body["items"]] == [1]
    assert body["items"][0]["request_path"] == "/v1/chat/completions"


@pytest.mark.asyncio
async def test_tag_filter_accepts_a_glob_for_the_value(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (
        await client.get(
            "/usage/details",
            params={**FULL_RANGE, "tag_key": "user-agent", "tag_value": "curl/*"},
        )
    ).json()

    assert [item["id"] for item in body["items"]] == [1]

    # A glob that matches nothing is an empty page, not an error.
    body = (
        await client.get(
            "/usage/details",
            params={**FULL_RANGE, "tag_key": "user-agent", "tag_value": "node-*"},
        )
    ).json()
    assert body["items"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,expected_ids",
    [
        # Exact without wildcards.
        ({"request_path": "/v1/chat/completions"}, [1]),
        ({"request_path": "/v1/embeddings"}, []),
        # A glob: every version-one endpoint — the archived image request
        # included, since its path was recorded.
        ({"request_path": "/v1/*"}, [1, 3]),
        ({"request_path": "/v1/*/completions"}, [1]),
        # An underscore is a literal in a glob, not a wildcard.
        ({"request_path": "/v1/chat_*"}, []),
        ({"request_path": "/v1/?hat/completions"}, [1]),
        # A blank path is no filter at all, not a query for the empty path.
        ({"request_path": ""}, [1, 2, 3]),
        ({"request_path": "   "}, [1, 2, 3]),
    ],
)
async def test_request_path_filter_is_exact_or_glob_and_blank_is_no_filter(
    app_and_engine, path, expected_ids
):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details", params={**FULL_RANGE, **path})).json()

    assert [item["id"] for item in body["items"]] == expected_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,expected_ids",
    [
        # Exact, and case-insensitive: the gateway stores upper-case, and a
        # caller's ``post`` is folded to the same value before comparing.
        ({"request_method": "POST"}, [1]),
        ({"request_method": "post"}, [1]),
        ({"request_method": "GET"}, []),
        # Blank is no filter, and a row recorded before the method was
        # captured reads as absent rather than as the empty string.
        ({"request_method": ""}, [1, 2, 3]),
        ({"request_method": "   "}, [1, 2, 3]),
    ],
)
async def test_request_method_filter_is_exact_and_folded_to_upper_case(
    app_and_engine, method, expected_ids
):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    body = (await client.get("/usage/details", params={**FULL_RANGE, **method})).json()

    assert [item["id"] for item in body["items"]] == expected_ids
    for item in body["items"]:
        assert item["request_method"] == ("POST" if item["id"] == 1 else None)


@pytest.mark.asyncio
async def test_operation_filter_accepts_single_and_multiple_values(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _org_owner_ctx(1, "alice", org_id=10)

    single = (
        await client.get(
            "/usage/details",
            params={**FULL_RANGE, "operation": "image_generation"},
        )
    ).json()
    assert [item["id"] for item in single["items"]] == [3]

    multi = (
        await client.get(
            "/usage/details",
            params=[
                ("start_date", FULL_RANGE["start_date"]),
                ("end_date", FULL_RANGE["end_date"]),
                ("operation", "chat_completion"),
                ("operation", "image_generation"),
            ],
        )
    ).json()
    assert [item["id"] for item in multi["items"]] == [1, 2, 3]
