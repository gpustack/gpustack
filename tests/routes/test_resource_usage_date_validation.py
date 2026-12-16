from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.routes.resource_usage import (
    ResourceBreakdownRequest,
    ResourceExportRequest,
    router,
)
from gpustack.schemas.users import User
from gpustack.server.deps import get_current_user, get_session, get_tenant_context


@pytest.fixture
def usage_app_and_session():
    result = MagicMock()
    result.first.return_value = None
    result.all.return_value = []
    stream = MagicMock(close=AsyncMock())
    stream.partitions.return_value.__aiter__.return_value = []
    session = MagicMock(spec=AsyncSession)
    session.exec.return_value = result
    session.stream.return_value = stream

    app = FastAPI()
    register_handlers(app)
    app.include_router(router, prefix="/v2/usage")
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_current_user] = lambda: User(id=1, name="test-user")
    app.dependency_overrides[get_tenant_context] = lambda: None
    return app, session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameter,value",
    [("page", 0), ("page", -1), ("perPage", 0), ("perPage", -1), ("perPage", 10001)],
)
async def test_resource_events_reject_invalid_pagination_before_query(
    parameter, value, usage_app_and_session
):
    app, session = usage_app_and_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/v2/usage/resource-events", params={"scope": "self", parameter: value}
        )

    assert response.status_code == 422
    error = response.json()
    assert error["code"] == 422
    assert error["reason"] == "Invalid"
    session.exec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params,total,page,per_page,total_pages",
    [
        ({}, 0, 1, 50, 0),
        ({"page": 2, "perPage": 2}, 3, 2, 2, 2),
        ({"page": 3, "perPage": 2}, 4, 3, 2, 2),
        ({"page": 10**20}, 3, 10**20, 50, 1),
        ({"perPage": 10000}, 10001, 1, 10000, 2),
    ],
)
async def test_resource_events_accept_valid_pagination(
    params, total, page, per_page, total_pages, usage_app_and_session
):
    app, session = usage_app_and_session
    session.exec.return_value.first.return_value = total
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/v2/usage/resource-events", params={"scope": "self", **params}
        )

    assert response.status_code == 200
    assert response.json()["pagination"] == {
        "page": page,
        "perPage": per_page,
        "total": total,
        "totalPage": total_pages,
    }
    if page > total_pages:
        assert response.json()["items"] == []
        session.exec.assert_awaited_once()
    else:
        assert session.exec.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/resource/breakdown",
        "/gpu-instances/breakdown",
        "/storage/breakdown",
        "/gpu-instances/breakdown/export",
        "/storage/breakdown/export",
        "/gpu-instances/breakdown/export/estimate",
        "/storage/breakdown/export/estimate",
    ],
)
@pytest.mark.parametrize(
    "filters",
    [
        pytest.param({}, id="date-range"),
        pytest.param({"organization_ids": [1]}, id="body-validation-before-permission"),
    ],
)
async def test_post_resource_usage_rejects_reversed_dates_during_body_validation(
    path, filters, usage_app_and_session
):
    app, session = usage_app_and_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            f"/v2/usage{path}",
            json={
                "scope": "self",
                "start_date": "2026-01-02",
                "end_date": "2026-01-01",
                "group_by": ["date"],
                **filters,
            },
        )

    assert response.status_code == 422
    error = response.json()
    assert error["code"] == 422
    assert error["reason"] == "Invalid"
    assert error["message"] == "end_date must be on or after start_date"
    session.exec.assert_not_called()
    session.execute.assert_not_called()
    session.stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end_date,expected_messages",
    [
        pytest.param(
            "2026-01-02",
            ["page must be a positive number or -1 (no pagination)"],
            id="invalid-page-only",
        ),
        pytest.param(
            "2026-01-01",
            [
                "end_date must be on or after start_date",
                "page must be a positive number or -1 (no pagination)",
            ],
            id="invalid-date-and-page",
        ),
    ],
)
async def test_post_resource_usage_preserves_other_body_validation_errors(
    end_date, expected_messages, usage_app_and_session
):
    app, session = usage_app_and_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v2/usage/gpu-instances/breakdown/export",
            json={
                "scope": "self",
                "start_date": "2026-01-02",
                "end_date": end_date,
                "group_by": ["date"],
                "page": 0,
            },
        )

    assert response.status_code == 422
    error = response.json()
    assert error["code"] == 422
    assert error["reason"] == "Invalid"
    assert error["message"].startswith(f"{len(expected_messages)} validation errors:\n")
    for message in expected_messages:
        assert message in error["message"]
    session.exec.assert_not_called()
    session.execute.assert_not_called()
    session.stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/summary", "/resource-events"])
@pytest.mark.parametrize(
    "filters,expected_status,expected_reason,expected_message",
    [
        pytest.param(
            {},
            422,
            "Invalid",
            "end_date must be on or after start_date",
            id="date-range",
        ),
        pytest.param(
            {"organization_ids": "1"},
            403,
            "Forbidden",
            "No permission to filter by organization",
            id="permission-before-date-validation",
        ),
    ],
)
async def test_get_resource_usage_rejects_reversed_dates_after_filter_permission_check(
    path,
    filters,
    expected_status,
    expected_reason,
    expected_message,
    usage_app_and_session,
):
    app, session = usage_app_and_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            f"/v2/usage{path}",
            params={
                "scope": "self",
                "start_date": "2026-01-02",
                "end_date": "2026-01-01",
                **filters,
            },
        )

    assert response.status_code == expected_status
    error = response.json()
    assert error["code"] == expected_status
    assert error["reason"] == expected_reason
    assert error["message"] == expected_message
    session.exec.assert_not_called()
    session.execute.assert_not_called()
    session.stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,start_date,end_date",
    [
        ("/summary", "2026-01-01", "2026-01-01"),
        ("/summary", "2026-01-01", "2026-01-02"),
        ("/resource-events", "2026-01-01", "2026-01-01"),
        ("/resource-events", "2026-01-01", "2026-01-02"),
        ("/resource-events", "2026-01-01", None),
        ("/resource-events", None, "2026-01-02"),
        ("/resource-events", None, None),
    ],
)
async def test_get_resource_usage_accepts_valid_date_filters(
    path, start_date, end_date, usage_app_and_session
):
    app, session = usage_app_and_session
    params = {"scope": "self"}
    if start_date is not None:
        params["start_date"] = start_date
    if end_date is not None:
        params["end_date"] = end_date

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(f"/v2/usage{path}", params=params)

    assert response.status_code == 200
    session.exec.assert_awaited()


@pytest.mark.parametrize(
    "request_model", [ResourceBreakdownRequest, ResourceExportRequest]
)
@pytest.mark.parametrize("end_date", [date(2026, 1, 1), date(2026, 1, 2)])
def test_resource_usage_accepts_forward_and_same_day_ranges(request_model, end_date):
    request = request_model(
        start_date=date(2026, 1, 1), end_date=end_date, group_by=["date"]
    )
    assert request.end_date == end_date


@pytest.mark.parametrize(
    "request_model", [ResourceBreakdownRequest, ResourceExportRequest]
)
@pytest.mark.parametrize("use_model_validate", [False, True], ids=["init", "validate"])
def test_resource_usage_models_collect_date_and_page_errors(
    request_model, use_model_validate
):
    values = {
        "start_date": date(2026, 1, 2),
        "end_date": date(2026, 1, 1),
        "group_by": ["date"],
        "page": 0,
    }

    with pytest.raises(ValidationError) as exc_info:
        if use_model_validate:
            request_model.model_validate(values)
        else:
            request_model(**values)

    assert {error["loc"]: error["type"] for error in exc_info.value.errors()} == {
        ("end_date",): "value_error",
        ("page",): "value_error",
    }
