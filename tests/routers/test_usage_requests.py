"""The own-requests endpoints: what a user may see of their own traffic.

The statements are compiled rather than executed here — what matters is
which rows they are pinned to — and the OpenAPI schema is read directly,
because the endpoint's whole safety claim is that a field reaches a user
only by being written into the own-requests models. The end-to-end
behaviour is covered by ``test_usage_requests_integration.py``.
"""

from datetime import date, datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from gpustack.api.exceptions import ForbiddenException
from gpustack.routes import usage_requests
from gpustack.routes.usage_requests import _build_request_item, _build_requests_query
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.usage_requests import UsageRequestsListParams
from gpustack.utils.usage_requests_export import (
    build_requests_export_columns,
    requests_export_column_keys,
    requests_export_row,
    requests_export_row_from_record,
)

RANGE = {"start_date": date(2026, 11, 1), "end_date": date(2026, 11, 30)}

# What a usage-detail row carries about the serving side and about other
# parties. None of it may appear on a user's own request.
WITHHELD_PROPERTIES = {
    "id",
    "user",
    "user_id",
    "user_name",
    "organization",
    "consumer_principal_id",
    "owner_principal_id",
    "route",
    "model_route_id",
    "model_route_name",
    "model_id",
    "provider_id",
    "provider_name",
    "provider_type",
    "cluster_id",
    "cluster_name",
    "access_key",
    "archived",
}

WITHHELD_HEADERS = {
    "Deployment",
    "Model ID",
    "Route",
    "Organization ID",
    "Organization",
    "User ID",
    "User",
    "Provider",
    "Cluster",
    "Archived",
}


def _user(user_id=7):
    return SimpleNamespace(
        id=user_id, is_admin=False, kind=PrincipalType.USER, name=f"user{user_id}"
    )


def _ctx(user, principal_id):
    return SimpleNamespace(
        user=user,
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=None,
        current_is_personal_scope=principal_id == user.id,
    )


def _sql(query):
    return str(
        query.items_statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


def test_rows_are_the_callers_own_whatever_the_parameters_say():
    user = _user(7)
    ctx = _ctx(user, principal_id=7)

    query = _build_requests_query(user, ctx, UsageRequestsListParams(**RANGE))

    assert query.effective_scope == "self"
    sql = _sql(query)
    assert "model_usage_details.user_id = 7" in sql
    # Personal scope: charged to the caller, or to nobody at all.
    assert "model_usage_details.consumer_principal_id = 7" in sql
    assert "model_usage_details.consumer_principal_id IS NULL" in sql


def test_an_org_members_rows_are_their_own_within_their_org():
    user = _user(7)
    ctx = _ctx(user, principal_id=10)

    sql = _sql(_build_requests_query(user, ctx, UsageRequestsListParams(**RANGE)))

    assert "model_usage_details.user_id = 7" in sql
    assert "model_usage_details.consumer_principal_id = 10" in sql
    assert "consumer_principal_id IS NULL" not in sql


def test_every_range_reads_both_tables():
    # For the same reason as the audit list: the retention cutoff cannot say
    # whether the archive holds rows in range, so it is not consulted.
    user = _user(7)
    ctx = _ctx(user, principal_id=7)

    for start in (date(2026, 5, 1), date(2026, 11, 1)):
        query = _build_requests_query(
            user,
            ctx,
            UsageRequestsListParams(start_date=start, end_date=date(2026, 11, 30)),
        )
        sql = _sql(query)

        assert "UNION ALL" in sql
        assert "model_usage_details_archive.user_id = 7" in sql


@pytest.mark.parametrize("is_admin", [False, True])
def test_every_system_principal_is_refused_the_server_token_included(is_admin):
    # ``is_admin`` is what marks the in-memory platform token; the audit list
    # lets it through, this list has nothing to show a token.
    token = SimpleNamespace(
        id=99, is_admin=is_admin, kind=PrincipalType.SYSTEM, name="system/worker/token"
    )
    ctx = _ctx(token, principal_id=None)

    with pytest.raises(ForbiddenException):
        _build_requests_query(token, ctx, UsageRequestsListParams(**RANGE))


@pytest.mark.parametrize(
    "overrides",
    [
        {"scope": "all"},
        # ``self`` is the scope the rows are pinned to, and it is still not
        # a parameter: the endpoint takes none, rather than one it ignores.
        {"scope": "self"},
        {"route_id": 3},
        {"user_id": 8},
        # The caller's own id is not a filter here either: the rows are
        # already theirs.
        {"user_id": 7},
        {"provider_id": 5},
        {"cluster_id": 6},
        {"not_a_parameter": 1},
    ],
)
def test_what_the_endpoint_does_not_filter_on_is_refused_not_ignored(overrides):
    with pytest.raises(ValidationError):
        UsageRequestsListParams(**RANGE, **overrides)


def test_the_model_filter_matches_the_name_the_list_shows():
    # A routed request's deployment name is what an operator put behind the
    # route; the filter is matched on the route's own name, or on the
    # deployment's for a direct call.
    params = UsageRequestsListParams(**RANGE, model_name="route-100")

    sql = _sql(_build_requests_query(_user(7), _ctx(_user(7), 7), params))

    assert "CASE WHEN" in sql and "model_route_name" in sql
    assert "model_usage_details.model_name" in sql
    assert "= 'route-100'" in sql


def test_the_request_attributes_are_filtered_like_the_audit_list():
    params = UsageRequestsListParams(
        **RANGE,
        api_key_id=4,
        status_code=500,
        request_id="req-1",
        request_method="post",
        request_path="/v1/*",
        tag_key="user-agent",
        tag_value="curl*",
    )

    sql = _sql(_build_requests_query(_user(7), _ctx(_user(7), 7), params))

    for fragment in (
        "model_usage_details.api_key_id = 4",
        # The outcome is the derived one — the column where it was recorded,
        # ``completed`` where it was not — in the filter and in the union.
        "coalesce(model_usage_details.status_code, CASE WHEN ("
        "model_usage_details.completed IS true) THEN 200 ELSE 500 END) = 500",
        "coalesce(model_usage_details_archive.status_code, CASE WHEN ("
        "model_usage_details_archive.completed IS true) THEN 200 ELSE 500 END) "
        "AS status_code",
        "model_usage_details.request_id = 'req-1'",
        "model_usage_details.request_method = 'POST'",
        "model_usage_details.request_path LIKE '/v1/",
        "model_usage_details.tags ->> 'user-agent'",
    ):
        assert fragment in sql


def test_the_routes_are_the_list_the_meta_and_the_export():
    paths = {route.path for route in usage_requests.router.routes}

    assert paths == {
        "/requests",
        "/requests/meta",
        "/requests/export",
        "/requests/export/estimate",
    }


def _openapi():
    app = FastAPI()
    app.include_router(usage_requests.router, prefix="/usage")
    return app.openapi()


def test_the_item_carries_nothing_about_the_serving_side_or_anybody_else():
    schemas = _openapi()["components"]["schemas"]

    assert not WITHHELD_PROPERTIES & set(schemas["UsageRequestItem"]["properties"])
    # The key is an id and a name — never the access key, never its user.
    assert set(schemas["UsageRequestKey"]["properties"]) == {"id", "name", "deleted"}
    # No route, provider, cluster or user options to pick from; the tag
    # options say when they are a subset.
    assert set(schemas["UsageRequestsMeta"]["properties"]) == {
        "api_keys",
        "models",
        "status_codes",
        "tags",
        "tags_truncated",
    }


def test_the_filters_take_no_management_parameter():
    document = _openapi()
    parameters = document["paths"]["/usage/requests"]["get"]["parameters"]
    names = {p["name"] for p in parameters}

    # ``scope`` included: the rows are always the caller's own, so the
    # parameter is not offered at all rather than accepted and unread.
    withheld = {"scope", "route_id", "user_id", "provider_id", "cluster_id"}
    assert not withheld & names
    taken = {"start_date", "end_date", "api_key_id", "model_name", "request_id"}
    assert taken <= names

    body = document["paths"]["/usage/requests/export"]["post"]["requestBody"]["content"]
    export_schema = document["components"]["schemas"][
        body["application/json"]["schema"]["$ref"].split("/")[-1]
    ]
    export_names = set(export_schema["properties"])
    assert not withheld & export_names
    assert {"format", "split"} <= export_names


def test_the_file_has_no_column_the_page_withholds():
    header = build_requests_export_columns()

    assert not WITHHELD_HEADERS & set(header)
    assert {"Model", "API Key", "Request ID", "Status Code"} <= set(header)
    assert len(header) == len(requests_export_column_keys())


def _row(**overrides):
    """One projected detail row, as the own-requests builder reads it."""
    fields = {
        "request_time": datetime(2026, 11, 2, 0, 0, 1, 500000),
        "started_at": datetime(2026, 11, 2, 0, 0, 0),
        "completed_at": datetime(2026, 11, 2, 0, 0, 1, 500000),
        "status_code": 200,
        "completed": True,
        "request_id": "req-1",
        "upstream_response_id": "resp-1",
        "operation": None,
        "request_path": "/v1/chat/completions",
        "request_method": "POST",
        "tags": {"user-agent": "curl/8.4.0"},
        "ttft_ms": 120,
        "model_id": 1,
        "model_name": "model-100",
        "model_route_id": 100,
        "model_route_name": "route-100",
        "consumer_principal_id": 7,
        "user_id": 7,
        "user_name": "alice",
        "api_key_id": 200,
        "api_key_name": "alice-key",
        "access_key": "ak200",
        "provider_id": 300,
        "provider_name": "OpenAI",
        "provider_type": "openai",
        "cluster_id": 400,
        "cluster_name": "gpu-cluster",
        "prompt_token_count": 10,
        "completion_token_count": 5,
        "prompt_cached_token_count": 1,
        "media_count": 0,
        "media_pixels": 0,
        "output_duration_ms": None,
        "input_duration_ms": None,
        "input_characters": 0,
        "media_width": None,
        "media_height": None,
        "archived": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_an_item_shows_what_the_caller_sent_and_was_handed_back():
    item = _build_request_item(_row())

    assert item.model == "route-100"
    assert item.duration_ms == 1500 and item.total_tokens == 15
    assert item.api_key.id == 200 and item.api_key.name == "alice-key"
    assert item.api_key.deleted is False
    assert not WITHHELD_PROPERTIES & set(item.model_dump())
    assert "access_key" not in item.api_key.model_dump()


def test_a_direct_call_is_shown_by_its_deployment_and_a_keyless_one_by_nothing():
    direct = _build_request_item(
        _row(model_route_id=None, model_route_name=None, api_key_id=None)
    )

    assert direct.model == "model-100"
    assert direct.api_key is None


def test_a_route_deleted_before_the_row_was_written_is_named_by_its_id():
    # The collector keeps the route's id and has no name for it. That is
    # still a routed request, so the deployment behind the route — which is
    # in ``model_name`` — must not stand in for the name the caller used.
    gone = _build_request_item(_row(model_route_name=None, model_name="hidden"))

    assert gone.model == "#100"
    # The list's filter and options read the same rule, by the same SQL.
    params = UsageRequestsListParams(**RANGE, model_name="#100")

    sql = _sql(_build_requests_query(_user(7), _ctx(_user(7), 7), params))

    assert "model_route_id IS NOT NULL" in sql
    assert "= '#100'" in sql
    # And only a request that was never routed is named by its deployment.
    assert "ELSE model_usage_details.model_name END" in sql


def test_the_file_row_follows_the_declared_column_order():
    item = _build_request_item(_row(operation="embedding"))

    row = requests_export_row(item)
    values = dict(zip(requests_export_column_keys(), row))

    assert len(row) == len(requests_export_column_keys())
    assert values["model"] == "route-100"
    assert values["api_key_name"] == "alice-key"
    assert values["operation"] == "embedding"
    assert values["total_tokens"] == 15
    assert not {"route_id", "organization_name", "user_name", "provider_name"} & set(
        values
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"operation": "CHAT_COMPLETION"},
        {"operation": "retired_op"},
        {"model_route_id": None, "model_route_name": None},
        {"model_route_name": None, "model_name": "hidden"},
        {
            "started_at": None,
            "completed_at": None,
            "api_key_id": None,
            "api_key_name": "stale-key",
            "tags": {"b": "2", "a": "1"},
            "prompt_token_count": None,
            "completion_token_count": None,
            "operation": "image_generation",
            "media_count": 1,
            "media_pixels": 1024,
        },
        {
            "operation": "video_generation",
            "prompt_token_count": 0,
            "completion_token_count": 0,
            "media_count": 2,
            "output_duration_ms": 8_160,
            "media_width": 1280,
            "media_height": 720,
        },
        {
            "operation": "audio_speech",
            "prompt_token_count": 0,
            "completion_token_count": 0,
            "input_characters": 512,
        },
        {
            "operation": "audio_transcription",
            "prompt_token_count": 0,
            "completion_token_count": 0,
            "input_duration_ms": 15_400,
        },
    ],
)
def test_requests_export_row_from_record_matches_item_path(overrides):
    """Direct record flattening matches the item-model export path cell for cell."""
    record = _row(**overrides)
    expected = list(requests_export_row(_build_request_item(record)))
    actual = list(
        requests_export_row_from_record(record, usage_requests._shown_model(record))
    )

    assert actual == expected


@pytest.mark.asyncio
async def test_stream_request_rows_skips_enrichment_session_and_offloads_build(
    monkeypatch,
):
    """Own-requests export opens no second session and builds batches off the loop."""
    import asyncio
    from gpustack.routes import usage_details

    calls = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    class _PartitionsResult:
        def partitions(self, size):
            async def gen():
                yield [_row(id=1), _row(id=2)]

            return gen()

        async def close(self):
            pass

    class _Session:
        async def stream(self, stmt):
            return _PartitionsResult()

    def _forbid_session():
        raise AssertionError("own-requests export should not borrow a second session")

    monkeypatch.setattr(usage_details.asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr(usage_details, "async_session", _forbid_session)

    query = SimpleNamespace(items_statement=None, effective_scope="self")
    rows = [
        row async for row in usage_requests._stream_request_rows(_Session(), query, 2)
    ]

    assert len(rows) == 2
    assert calls == ["_build_request_export_batch"]
