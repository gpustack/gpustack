"""End-to-end tests for a user's own requests, on a real database and app.

The unit tests pin the statements and the schema; these prove the four
endpoints behave as a page needs them to — the caller's rows and nobody
else's, across the hot table and the archive, the model shown by the name
that was addressed, the management filters refused at the HTTP boundary, and
a file that carries what the page shows and nothing else.
"""

import csv
import io
import json
from contextlib import asynccontextmanager
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.routes import usage_details as audit_routes
from gpustack.routes import usage_requests as requests_routes
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails,
    ModelUsageDetailsArchive,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.deps import get_current_user, get_session, get_tenant_context
from tests.routers.test_usage_details_integration import (
    NOW,
    _ctx,
    _detail,
    _personal_ctx,
    _principal,
)

FULL_RANGE = {"start_date": "2026-04-01", "end_date": "2026-11-30"}
HOT_RANGE = {"start_date": "2026-06-01", "end_date": "2026-11-30"}

# Everything an own-request item is allowed to carry.
ITEM_KEYS = {
    "request_id",
    "upstream_response_id",
    "time",
    "started_at",
    "completed_at",
    "duration_ms",
    "status_code",
    "completed",
    "operation",
    "request_path",
    "request_method",
    "tags",
    "model",
    "api_key",
    "input_tokens",
    "input_cached_tokens",
    "output_tokens",
    "total_tokens",
    "image_count",
    "image_pixels",
    "video_count",
    "video_seconds",
    "video_width",
    "video_height",
    "audio_characters",
    "audio_seconds",
    "ttft_ms",
}

WITHHELD_HEADERS = {
    "Deployment",
    "Model ID",
    "Route",
    "Organization",
    "User",
    "Provider",
    "Cluster",
    "Archived",
}


def _direct_request(row_id):
    """A request made straight to a deployment: no route in front of it."""
    row = _detail(
        row_id,
        day=date(2026, 11, 1),
        user_id=1,
        user_name="alice",
        consumer_id=1,
        key_id=201,
        route_id=None,
        status=500,
        tokens=7,
    )
    row.update(
        model_id=None,
        model_name="qwen-direct",
        model_route_id=None,
        model_route_name=None,
    )
    return row


def _system_ctx():
    ctx = _ctx(99, "system/worker/token", is_admin=True, principal_id=None)
    ctx.user = SimpleNamespace(
        id=99, name="system/worker/token", is_admin=True, kind=PrincipalType.SYSTEM
    )
    return ctx


@pytest_asyncio.fixture
async def app_and_engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (ModelUsageDetails, ModelUsageDetailsArchive, Principal, ApiKey):
            await conn.run_sync(table.__table__.create)

    async with AsyncSession(engine) as seed:
        # Key 200 still exists; 201 was deleted and keeps its id on the row.
        seed.add_all(
            [
                _principal(1, PrincipalType.USER, "alice"),
                _principal(2, PrincipalType.USER, "bob"),
                ApiKey(
                    id=200,
                    name="alice-key",
                    user_id=1,
                    access_key="ak200",
                    hashed_secret_key="secret",
                    created_at=NOW,
                    updated_at=NOW,
                ),
                # Alice, through a route: the deployment behind it is not
                # what she asked for.
                ModelUsageDetails(
                    **_detail(
                        1,
                        day=date(2026, 11, 2),
                        user_id=1,
                        user_name="alice",
                        consumer_id=1,
                        key_id=200,
                        route_id=100,
                        status=200,
                        provider_id=300,
                        provider_name="OpenAI",
                        tokens=10,
                        tags={"user-agent": "curl/8.4.0"},
                        request_path="/v1/chat/completions",
                        request_method="POST",
                    )
                ),
                # Alice, straight to a deployment of her own.
                ModelUsageDetails(**_direct_request(2)),
                # Alice, through a route that was deleted before the row was
                # written: the id is kept and the name is not, so the
                # deployment behind it must not stand in for the route.
                ModelUsageDetails(
                    **{
                        **_detail(
                            5,
                            day=date(2026, 11, 4),
                            user_id=1,
                            user_name="alice",
                            consumer_id=1,
                            key_id=200,
                            route_id=9,
                            status=500,
                            tokens=0,
                        ),
                        "model_name": "qwen3.8-27b",
                        "model_route_name": None,
                    }
                ),
                # Alice's archived image generation.
                ModelUsageDetailsArchive(
                    **_detail(
                        3,
                        day=date(2026, 5, 10),
                        user_id=1,
                        user_name="alice",
                        consumer_id=1,
                        key_id=200,
                        route_id=100,
                        status=200,
                        tokens=0,
                        operation="image_generation",
                        media_count=4,
                        media_pixels=4 * 1024 * 1024,
                    )
                ),
                # Alice's request to an offline worker: Envoy's 503 is kept
                # as the row's outcome, outside every other test's range.
                ModelUsageDetails(
                    **_detail(
                        7,
                        day=date(2026, 1, 10),
                        user_id=1,
                        user_name="alice",
                        consumer_id=1,
                        key_id=200,
                        route_id=100,
                        status=503,
                        completed=False,
                        tokens=0,
                    )
                ),
                # Bob's request: another user entirely.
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
            ]
        )
        await seed.commit()

    app = FastAPI()
    register_handlers(app)
    app.include_router(requests_routes.router, prefix="/usage")

    state = {"ctx": _personal_ctx(1, "alice")}

    async def _session_dep():
        async with AsyncSession(engine) as session:
            yield session

    app.dependency_overrides[get_session] = _session_dep
    app.dependency_overrides[get_current_user] = lambda: state["ctx"].user
    app.dependency_overrides[get_tenant_context] = lambda: state["ctx"]

    @asynccontextmanager
    async def _enrichment_session():
        async with AsyncSession(engine) as session:
            yield session

    with patch.object(audit_routes, "async_session", _enrichment_session):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, state
    await engine.dispose()


async def _page(client, params):
    body = (await client.get("/usage/requests", params=params)).json()
    return body, {item["request_id"]: item for item in body["items"]}


@pytest.mark.asyncio
async def test_a_user_sees_their_own_rows_across_the_hot_table_and_the_archive(
    app_and_engine,
):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    page1, _ = await _page(client, {**FULL_RANGE, "perPage": 2})
    page2, _ = await _page(client, {**FULL_RANGE, "perPage": 2, "page": 2})

    # Newest first across both tables; Bob's row is not among them.
    order = [i["request_id"] for i in page1["items"] + page2["items"]]
    assert order == ["req-5", "req-1", "req-2", "req-3"]
    assert page1["pagination"] == {"page": 1, "perPage": 2, "total": 4, "totalPage": 2}
    assert page1["summary"] == {
        "requests": 4,
        "failed_requests": 2,
        "input_tokens": 17,
        "input_cached_tokens": 0,
        "output_tokens": 34,
        "total_tokens": 51,
        "image_count": 4,
        "image_pixels": 4 * 1024 * 1024,
        "video_count": 0,
        "video_seconds": 0.0,
        "video_unknown_duration_requests": 0,
        "audio_characters": 0,
        "audio_seconds": 0.0,
        "audio_unknown_duration_requests": 0,
    }

    _, by_request = await _page(client, FULL_RANGE)
    routed = by_request["req-1"]
    # Addressed through a route: the route's name is the model, and nothing
    # of what answered behind it is on the item.
    assert routed["model"] == "route-100"
    assert routed["api_key"] == {"id": 200, "name": "key-200", "deleted": False}
    assert routed["request_path"] == "/v1/chat/completions"
    assert routed["request_method"] == "POST"
    assert routed["tags"] == {"user-agent": "curl/8.4.0"}
    assert set(routed) == ITEM_KEYS

    direct = by_request["req-2"]
    assert direct["model"] == "qwen-direct"
    assert direct["status_code"] == 500 and direct["completed"] is False
    # The key was deleted; its id and name survive, flagged.
    assert direct["api_key"] == {"id": 201, "name": "key-201", "deleted": True}

    # The route's name did not survive: shown by its id, and the deployment
    # that answered (qwen3.8-27b) is nowhere on the item.
    gone = by_request["req-5"]
    assert gone["model"] == "#9"
    assert "qwen3.8-27b" not in json.dumps(gone)

    archived = by_request["req-3"]
    assert archived["operation"] == "image_generation"
    assert archived["image_count"] == 4
    assert archived["image_pixels"] == 4 * 1024 * 1024


@pytest.mark.asyncio
async def test_a_range_inside_the_window_shows_only_the_rows_in_it(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    body, _ = await _page(client, HOT_RANGE)

    assert [i["request_id"] for i in body["items"]] == ["req-5", "req-1", "req-2"]
    assert body["pagination"]["total"] == 3


@pytest.mark.asyncio
async def test_another_users_requests_stay_theirs(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(2, "bob")

    body, _ = await _page(client, FULL_RANGE)

    assert [i["request_id"] for i in body["items"]] == ["req-4"]
    assert body["summary"]["input_tokens"] == 50


@pytest.mark.asyncio
async def test_meta_offers_only_the_callers_own_options(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    body = (await client.get("/usage/requests/meta", params=HOT_RANGE)).json()

    assert body == {
        # A renamed key would leave several names; a deleted one is kept
        # and flagged. Bob's key is not offered.
        "api_keys": [
            {"id": 200, "name": "key-200", "deleted": False},
            {"id": 201, "name": "key-201", "deleted": True},
        ],
        # The names the list shows, not the deployments behind the routes.
        "models": ["#9", "qwen-direct", "route-100"],
        "status_codes": [200, 500],
        "tags": [{"key": "user-agent", "value": "curl/8.4.0"}],
        # Every pair of the caller's in range is offered.
        "tags_truncated": False,
    }


@pytest.mark.asyncio
async def test_the_model_shown_is_one_rule_in_sql_and_in_python(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    # The list names a request in Python (``_shown_model``) and the meta
    # options in SQL (``_displayed_model``): over the same rows, on a route
    # whose name survived, one whose did not, and a direct call, both must
    # give the same set of names.
    body, _ = await _page(client, FULL_RANGE)
    meta = (await client.get("/usage/requests/meta", params=FULL_RANGE)).json()

    # A route is named once per row on the list and once in the options.
    shown = {item["model"] for item in body["items"]}

    assert sorted(shown) == meta["models"] == ["#9", "qwen-direct", "route-100"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name,expected",
    [
        ("route-100", ["req-1", "req-3"]),
        ("qwen-direct", ["req-2"]),
        # The deployment behind the route is not a name the caller addressed.
        ("model-100", []),
        # The deployment behind a route whose name did not survive.
        ("qwen3.8-27b", []),
        ("#9", ["req-5"]),
    ],
)
async def test_the_model_filter_matches_the_name_shown_not_what_answered(
    app_and_engine, model_name, expected
):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    body, _ = await _page(client, {**FULL_RANGE, "model_name": model_name})

    assert [i["request_id"] for i in body["items"]] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters",
    [
        {"route_id": 100},
        {"user_id": 1},
        {"provider_id": 300},
        {"cluster_id": 400},
        {"scope": "all"},
        {"scope": "self"},
        {"not_a_filter": 1},
    ],
)
async def test_what_the_endpoints_do_not_filter_on_is_refused(app_and_engine, filters):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    # Refused, not ignored: a caller that sends one learns the endpoint does
    # not take it, on the list, the meta and both export endpoints alike.
    response = await client.get("/usage/requests", params={**FULL_RANGE, **filters})
    assert response.status_code == 422
    response = await client.get(
        "/usage/requests/meta", params={**FULL_RANGE, **filters}
    )
    assert response.status_code == 422
    response = await client.post(
        "/usage/requests/export", json={**FULL_RANGE, **filters}
    )
    assert response.status_code == 422
    response = await client.post(
        "/usage/requests/export/estimate", json={**FULL_RANGE, **filters}
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_system_principals_are_refused_by_every_endpoint(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _system_ctx()

    response = await client.get("/usage/requests", params=FULL_RANGE)
    assert response.status_code == 403
    response = await client.get("/usage/requests/meta", params=FULL_RANGE)
    assert response.status_code == 403
    response = await client.post("/usage/requests/export", json=FULL_RANGE)
    assert response.status_code == 403
    response = await client.post("/usage/requests/export/estimate", json=FULL_RANGE)
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_csv_export_streams_the_callers_own_rows_and_nothing_else(app_and_engine):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    response = await client.post(
        "/usage/requests/export", json={**FULL_RANGE, "format": "csv"}
    )

    assert response.status_code == 200
    assert (
        "usage_requests_by_requests_2026-04-01_2026-11-30.csv"
        in response.headers["content-disposition"]
    )
    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    header, rows, trailer = lines[0], lines[1:-1], lines[-1]
    assert header[:4] == ["Time", "Request ID", "Response ID", "Status Code"]
    # The file carries what the page shows: no serving side, no other party.
    assert not WITHHELD_HEADERS & set(header)
    assert [row[1] for row in rows] == ["req-5", "req-1", "req-2", "req-3"]
    model_index = header.index("Model")
    assert [row[model_index] for row in rows] == [
        "#9",
        "route-100",
        "qwen-direct",
        "route-100",
    ]
    assert trailer[0].startswith("# rows=4 scope=self")


@pytest.mark.asyncio
async def test_a_reported_failure_status_survives_the_own_requests_reads(
    app_and_engine,
):
    client, _ = app_and_engine
    jan = {"start_date": "2026-01-01", "end_date": "2026-01-31"}

    body, _ = await _page(client, {**jan, "status_code": 503})
    (item,) = body["items"]
    assert item["request_id"] == "req-7"
    assert item["status_code"] == 503
    assert item["completed"] is False
    assert body["summary"]["failed_requests"] == 1

    meta = (await client.get("/usage/requests/meta", params=jan)).json()
    assert meta["status_codes"] == [503]

    response = await client.post(
        "/usage/requests/export", json={**jan, "format": "csv"}
    )
    assert response.status_code == 200
    lines = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    status_index = lines[0].index("Status Code")
    assert [row[status_index] for row in lines[1:-1]] == ["503"]


@pytest.mark.asyncio
async def test_estimate_reports_the_callers_own_row_count_and_the_reduced_columns(
    app_and_engine,
):
    client, state = app_and_engine
    state["ctx"] = _personal_ctx(1, "alice")

    response = await client.post("/usage/requests/export/estimate", json=FULL_RANGE)

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4 and body["sheets"][0]["total"] == 4
    assert body["sheets"][0]["key"] == "requests"
    keys = {column["key"] for column in body["sheets"][0]["columns"]}
    assert {"model", "api_key_name", "request_id", "image_count"} <= keys
    assert not {"route_id", "organization_name", "user_id", "provider_name"} & keys
