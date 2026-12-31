"""Scope, permission and statement shape of the per-request audit list.

The statements are compiled rather than executed here: what matters is which
table each read touches and which tenant column it is pinned to, and a
compiled string shows both without a database. The end-to-end behaviour is
covered by ``test_usage_details_integration.py``.
"""

from datetime import date, datetime
from types import SimpleNamespace
from time import monotonic
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.dialects import mysql, postgresql

from gpustack.api.exceptions import ForbiddenException
from gpustack.routes import usage_details
from gpustack.routes.usage_details import (
    _build_details_query,
    _build_item,
    _operation_from_label,
)
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.model_usage_details import (
    USAGE_STATUS_ERROR,
    USAGE_STATUS_OK,
    ModelUsageDetails,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.usage_details import (
    UsageDetailsExportRequest,
    UsageDetailsListParams,
)
from gpustack.utils.usage_details_export import (
    details_export_column_keys,
    details_export_row,
    details_export_row_from_record,
)

RANGE = {"start_date": date(2026, 11, 1), "end_date": date(2026, 11, 30)}

# How a row's outcome is projected: the column where it was recorded, and
# ``completed`` where it was not (a replica on the previous release writes
# rows without the column during a rolling upgrade). Every read of the union
# — the filters, the totals, the list, the export — takes it from there.
DERIVED_STATUS_CODE = (
    "coalesce({table}.status_code, CASE WHEN ({table}.completed IS true) "
    "THEN 200 ELSE 500 END)"
)


def test_a_row_without_a_recorded_outcome_is_given_its_completed_one():
    admin = _admin_ctx()

    sql = _sql(
        _build_details_query(
            admin.user, admin, UsageDetailsListParams(**RANGE)
        ).items_statement
    )

    for table in ("model_usage_details", "model_usage_details_archive"):
        assert f"{DERIVED_STATUS_CODE.format(table=table)} AS status_code" in sql


def _user(user_id=7, is_admin=False):
    return SimpleNamespace(
        id=user_id, is_admin=is_admin, kind=PrincipalType.USER, name=f"user{user_id}"
    )


def _ctx(user, principal_id=1, org_role=None):
    """Minimal TenantContext stub matching the route's read paths."""
    ctx = MagicMock()
    ctx.user = user
    ctx.is_platform_admin = bool(user.is_admin)
    ctx.current_principal_id = principal_id
    ctx.org_role = org_role
    ctx.current_is_personal_scope = False
    return ctx


def _admin_ctx():
    return _ctx(_user(1, is_admin=True), principal_id=None)


def _sql(statement):
    return str(
        statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


def _dialect(name: str):
    return mysql.dialect() if name == "mysql" else postgresql.dialect()


def _compile(params, user, ctx, **kwargs):
    return _sql(_build_details_query(user, ctx, params, **kwargs).items_statement)


def test_a_manager_asking_for_self_scope_is_pinned_to_their_own_rows():
    user = _user(7)
    ctx = _ctx(user, principal_id=10, org_role=OrgRole.OWNER)

    sql = _compile(UsageDetailsListParams(**RANGE, scope="self"), user, ctx)

    assert "model_usage_details.user_id = 7" in sql
    # Their rows, and only those charged to the Org they are managing in.
    assert "model_usage_details.consumer_principal_id = 10" in sql
    # The archive is read under the same pin, not left out of a narrow query.
    assert "model_usage_details_archive.user_id = 7" in sql
    assert "model_usage_details_archive.consumer_principal_id = 10" in sql


def test_org_owner_all_scope_is_pinned_to_the_consumer_org():
    user = _user(7)
    ctx = _ctx(user, principal_id=10, org_role=OrgRole.OWNER)

    sql = _compile(UsageDetailsListParams(**RANGE), user, ctx)

    assert "model_usage_details.consumer_principal_id = 10" in sql
    assert "model_usage_details.user_id = " not in sql


def test_platform_admin_without_an_org_sees_every_tenant():
    admin = _admin_ctx()

    sql = _compile(UsageDetailsListParams(**RANGE), admin.user, admin)

    assert "consumer_principal_id =" not in sql
    assert "consumer_principal_id IS NULL" not in sql


def _personal_owner_ctx(user):
    """The owner of their own Personal Org: an OWNER role over one member."""
    ctx = _ctx(user, principal_id=7, org_role=OrgRole.OWNER)
    ctx.current_is_personal_scope = True
    return ctx


@pytest.mark.parametrize(
    "make_ctx",
    [
        # A member of an Org, and the owner of their own Personal Org: neither
        # may see a whole Org's usage, so neither gets in — whatever scope.
        lambda user: _ctx(user, principal_id=10, org_role=OrgRole.MEMBER),
        _personal_owner_ctx,
    ],
    ids=["org-member", "personal-org-owner"],
)
def test_an_ordinary_user_is_refused_whatever_scope_they_ask_for(make_ctx):
    user = _user(7)
    ctx = make_ctx(user)

    for scope in ("all", "self"):
        params = UsageDetailsListParams(**RANGE, scope=scope)
        with pytest.raises(ForbiddenException):
            _build_details_query(user, ctx, params)


@pytest.mark.parametrize(
    "start",
    [date(2026, 5, 31), date(2026, 6, 1), date(2026, 6, 2), date(2026, 11, 1)],
)
def test_every_range_reads_both_tables_whatever_the_cutoff(start):
    # The cutoff cannot say whether the archive holds rows in range: the
    # sweep moves them by timestamp, it may not have run, and raising the
    # retention moves it back over rows already archived. So it is not
    # consulted, and the archive is always read under the same predicate.
    admin = _admin_ctx()

    query = _build_details_query(
        admin.user,
        admin,
        UsageDetailsListParams(start_date=start, end_date=date(2026, 11, 30)),
    )
    sql = _sql(query.items_statement)

    assert "UNION ALL" in sql
    assert "model_usage_details_archive.date >=" in sql


def test_the_union_projects_operation_as_text_on_both_sides(monkeypatch):
    # The two tables do not hold ``operation`` as one type: the hot column
    # is a string and the archive's the native enum. A UNION requires each
    # column to have a single type, and PostgreSQL refuses the pair.
    admin = _admin_ctx()

    sql = _compile(
        UsageDetailsListParams(start_date=date(2026, 5, 1), end_date=date(2026, 6, 30)),
        admin.user,
        admin,
    )

    assert "UNION ALL" in sql
    for table in ("model_usage_details", "model_usage_details_archive"):
        assert f"CAST({table}.operation AS VARCHAR) AS operation" in sql


@pytest.mark.parametrize(
    "label",
    [
        # What a row returns through the cast: the member's name as text.
        "CHAT_COMPLETION",
        # The member's value, as an older report may carry it.
        "chat_completion",
        OperationEnum.CHAT_COMPLETION,
    ],
)
def test_an_operation_is_read_whichever_form_the_row_carries(label):
    assert _operation_from_label(label) is OperationEnum.CHAT_COMPLETION


@pytest.mark.parametrize("label", [None, "SOMETHING_RETIRED", 5])
def test_an_unknown_operation_label_reads_as_none(label):
    assert _operation_from_label(label) is None


def test_system_service_accounts_are_refused():
    worker = SimpleNamespace(id=99, is_admin=False, kind=PrincipalType.SYSTEM)
    ctx = _ctx(worker, principal_id=None)

    with pytest.raises(ForbiddenException):
        _build_details_query(worker, ctx, UsageDetailsListParams(**RANGE))


def test_the_platform_server_token_keeps_access():
    token = SimpleNamespace(
        id=None, is_admin=True, kind=PrincipalType.SYSTEM, name="system/worker/token"
    )
    ctx = _ctx(token, principal_id=None)

    query = _build_details_query(token, ctx, UsageDetailsListParams(**RANGE))

    assert query.effective_scope == "all"


@pytest.mark.parametrize("scope", ["all", "self"])
def test_the_server_token_gets_all_whatever_it_asks_for(scope):
    # A token is not a person and has no rows of its own, so ``self`` has
    # nothing to narrow to.
    token = SimpleNamespace(
        id=None, is_admin=True, kind=PrincipalType.SYSTEM, name="system/worker/token"
    )
    ctx = _ctx(token, principal_id=None)

    query = _build_details_query(
        token, ctx, UsageDetailsListParams(**RANGE, scope=scope)
    )

    assert query.effective_scope == "all"
    assert "user_id =" not in _sql(query.items_statement)


def test_an_admin_asking_for_their_own_rows_gets_them_with_no_org_selected():
    # No Org pinned is the platform-wide context, but an explicit ``self`` is
    # still the caller's own rows — on the breakdown, and in a file whose
    # trailer would otherwise read ``scope=self`` over every tenant's rows.
    admin = _admin_ctx()

    query = _build_details_query(
        admin.user, admin, UsageDetailsListParams(**RANGE, scope="self")
    )
    sql = _sql(query.items_statement)

    assert query.effective_scope == "self"
    assert "model_usage_details.user_id = 1" in sql
    assert "model_usage_details_archive.user_id = 1" in sql
    # No consumer tenant is pinned in this context, so the caller's id is
    # the whole predicate.
    assert "consumer_principal_id =" not in sql
    assert "consumer_principal_id IS NULL" not in sql


def test_self_scope_refuses_to_filter_by_another_user():
    user = _user(7)
    owner = _ctx(user, principal_id=10, org_role=OrgRole.OWNER)

    with pytest.raises(ForbiddenException):
        _build_details_query(
            user,
            owner,
            UsageDetailsListParams(**RANGE, scope="self", user_id=8),
        )


def test_the_export_is_behind_the_same_door_as_the_list():
    user = _user(7)
    ctx = _ctx(user, principal_id=10, org_role=OrgRole.MEMBER)
    request = UsageDetailsExportRequest(**RANGE, scope="all")

    with pytest.raises(ForbiddenException):
        _build_details_query(user, ctx, request)


def test_filters_are_plain_equality_on_the_row():
    admin = _admin_ctx()
    params = UsageDetailsListParams(
        **RANGE,
        route_id=3,
        api_key_id=4,
        user_id=7,
        request_id="req-1",
        status_code=USAGE_STATUS_ERROR,
        operation="chat_completion",
        model_name="qwen",
        provider_id=5,
        cluster_id=6,
        # Folded to upper case by the validator, as the gateway stores it.
        request_method="post",
        tag_key="user-agent",
        tag_value="curl*",
    )

    sql = _compile(params, admin.user, admin)

    for fragment in (
        "model_usage_details.model_route_id = 3",
        "model_usage_details.api_key_id = 4",
        "model_usage_details.user_id = 7",
        "model_usage_details.request_id = 'req-1'",
        f"{DERIVED_STATUS_CODE.format(table='model_usage_details')} = 500",
        # Both tables' stored label is the enum member's name, and the
        # comparison is as text so one statement serves the hot table's
        # string column and the archive's native enum alike.
        "CAST(model_usage_details.operation AS VARCHAR) = 'CHAT_COMPLETION'",
        "model_usage_details.model_name = 'qwen'",
        "model_usage_details.provider_id = 5",
        "model_usage_details.cluster_id = 6",
        "model_usage_details.request_method = 'POST'",
        "model_usage_details.date >= ",
    ):
        assert fragment in sql


def test_text_filters_match_by_glob_or_exactly_and_tags_by_key():
    admin = _admin_ctx()

    def sql_for(**filters):
        params = UsageDetailsListParams(**RANGE, **filters)
        return _compile(params, admin.user, admin)

    # A path with wildcards is a LIKE; without either it is an exact match,
    # so a plain path cannot match more than the one the caller named.
    glob = sql_for(request_path="/v1/*")
    assert "model_usage_details.request_path LIKE '/v1/" in glob
    assert " ESCAPE " in glob
    exact = sql_for(request_path="/v1/chat/completions")
    assert "model_usage_details.request_path = '/v1/chat/completions'" in exact

    # The outcome class is a range on the stored status code (200 for a 2xx,
    # the reported 4xx / 5xx for a failure), taken from the union's projected
    # column, which is the derived one.
    derived = DERIVED_STATUS_CODE.format(table="model_usage_details")
    assert f"{derived} < 400" in sql_for(status="success")
    assert f"{derived} >= 400" in sql_for(status="failure")

    # One JSON key pulled out as text; the value is a glob when it has one.
    tag = sql_for(tag_key="user-agent", tag_value="curl*")
    assert "model_usage_details.tags ->> 'user-agent' AS VARCHAR" in tag
    assert "LIKE 'curl" in tag


def test_summary_counts_failures_next_to_the_token_sums():
    admin = _admin_ctx()

    query = _build_details_query(admin.user, admin, UsageDetailsListParams(**RANGE))

    sql = _sql(query.summary_statement)
    assert "!= 200" in sql
    assert "failed_requests" in sql and "total_tokens" in sql
    assert "GROUP BY model_usage_details.operation" in sql
    assert "GROUP BY model_usage_details_archive.operation" in sql


def test_items_come_out_newest_first_with_a_stable_tie_break():
    admin = _admin_ctx()

    sql = _compile(UsageDetailsListParams(**RANGE), admin.user, admin)

    assert "ORDER BY coalesce(" in sql
    assert "DESC, usage_details_rows.id DESC" in sql


def test_routes_are_the_list_the_meta_and_the_export():
    paths = {route.path for route in usage_details.router.routes}
    assert paths == {
        "/details",
        "/details/meta",
        "/details/export",
        "/details/export/estimate",
    }


def test_meta_takes_only_the_range_and_scope():
    """The options ARE the entity filters' choices; accepting the filters
    here would advertise inputs the handler ignores."""
    app = FastAPI()
    app.include_router(usage_details.router)
    schema = app.openapi()

    def query_params(path):
        return {
            p["name"]
            for p in schema["paths"][path]["get"].get("parameters", [])
            if p["in"] == "query"
        }

    assert query_params("/details/meta") == {"start_date", "end_date", "scope"}
    assert query_params("/details") >= {
        "start_date",
        "end_date",
        "scope",
        "route_id",
        "api_key_id",
        "user_id",
        "request_id",
        "operation",
        "status_code",
        "page",
        "perPage",
    }
    body_ref = schema["paths"]["/details/export"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    assert set(
        schema["components"]["schemas"][body_ref.split("/")[-1]]["properties"]
    ) >= {
        "start_date",
        "end_date",
        "scope",
        "route_id",
        "api_key_id",
        "user_id",
        "request_id",
        "operation",
        "status_code",
        "format",
        "split",
    }


@pytest.mark.parametrize(
    "overrides",
    [{"status_code": 999}, {"perPage": 2000}, {"page": 0}, {"request_id": "  "}],
)
def test_list_params_reject_what_the_page_cannot_honour(overrides):
    with pytest.raises(ValidationError):
        UsageDetailsListParams(**{**RANGE, **overrides})


@pytest.mark.parametrize("status_code", [200, 404, 429, 500, 502, 503])
def test_list_params_accept_http_status_codes(status_code):
    params = UsageDetailsListParams(**{**RANGE, "status_code": status_code})
    assert params.status_code == status_code


@pytest.mark.parametrize("status_code", [99, 100, 201, 302, 399, 600, 999])
def test_list_params_reject_status_codes_the_row_cannot_hold(status_code):
    # Rows store 200 or a reported 4xx/5xx failure; anything else is
    # normalized at ingest and could never match the filter.
    with pytest.raises(ValidationError):
        UsageDetailsListParams(**{**RANGE, "status_code": status_code})


def _row(**overrides):
    """One projected detail row, as the route's row builder reads it."""
    fields = {
        "id": 1,
        "request_time": datetime(2026, 11, 2, 0, 0, 1, 500000),
        "started_at": datetime(2026, 11, 2, 0, 0, 0),
        "completed_at": datetime(2026, 11, 2, 0, 0, 1, 500000),
        "status_code": USAGE_STATUS_OK,
        "completed": True,
        "request_id": None,
        "upstream_response_id": None,
        "operation": None,
        "request_path": "/v1/chat/completions",
        "request_method": "POST",
        "tags": None,
        "ttft_ms": 120,
        "model_id": 1,
        "model_name": "qwen",
        "model_route_id": 2,
        "model_route_name": "qwen-route",
        "consumer_principal_id": 10,
        "user_id": 7,
        "user_name": "alice",
        "api_key_id": 4,
        "api_key_name": "key",
        "provider_name": None,
        "provider_type": None,
        "cluster_name": "c1",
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
        "archived": True,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_item_duration_is_derived_from_the_two_stamps():
    item = _build_item(_row(), {10: ("acme", "org")})

    assert item.duration_ms == 1500
    assert item.total_tokens == 15
    assert item.archived is True
    assert item.organization.name == "acme" and item.organization.deleted is False
    # The key is named by id and name; its access key is half of a bearer
    # credential and is not on the response.
    assert item.api_key.id == 4 and item.api_key.name == "key"
    assert "access_key" not in item.api_key.model_dump()
    assert item.ttft_ms == 120


def test_a_gone_consumer_tenant_is_flagged_deleted():
    item = _build_item(
        _row(
            started_at=None,
            completed_at=None,
            consumer_principal_id=11,
            model_route_id=None,
            user_id=None,
            api_key_id=None,
        ),
        {},
    )

    assert item.duration_ms is None
    assert item.route is None and item.api_key is None and item.user is None
    assert item.organization.id == 11
    assert item.organization.name is None and item.organization.deleted is True


def test_keyless_direct_traffic_has_no_consumer():
    item = _build_item(_row(consumer_principal_id=None, api_key_id=None), {})

    assert item.organization is None
    assert item.api_key is None


def test_export_row_follows_the_declared_column_order():
    item = _build_item(
        _row(operation="embedding", prompt_token_count=3, completion_token_count=4),
        {10: ("acme", "org")},
    )

    row = details_export_row(item)
    keys = details_export_column_keys()

    assert len(row) == len(keys)
    values = dict(zip(keys, row))
    assert values["status_code"] == 200
    assert values["completed"] is True
    assert values["operation"] == "embedding"
    assert values["input_tokens"] == 3 and values["total_tokens"] == 7
    assert values["duration_ms"] == 1500 and values["ttft_ms"] == 120
    assert values["organization_name"] == "acme"
    assert values["archived"] is True
    # The key's public identifier is on the API, not in the file.
    assert "access_key" not in values


def test_an_image_request_is_metered_in_images_and_pixels():
    # An image response carries no token block; the row's quantities are the
    # images produced and the pixels they cover.
    item = _build_item(
        _row(
            operation="image_generation",
            prompt_token_count=0,
            completion_token_count=0,
            media_count=4,
            media_pixels=4 * 1024 * 1024,
        ),
        {},
    )

    assert item.total_tokens == 0
    assert item.image_count == 4 and item.image_pixels == 4 * 1024 * 1024

    # The file carries them under the breakdown export's own column titles.
    values = dict(zip(details_export_column_keys(), details_export_row(item)))
    assert values["image_count"] == 4
    assert values["image_pixels"] == 4 * 1024 * 1024

    # And the summary sums generic physical-unit media columns per table without full
    # union materialization.
    admin = _admin_ctx()
    sql = _sql(
        _build_details_query(
            admin.user, admin, UsageDetailsListParams(**RANGE)
        ).summary_statement
    )
    assert "sum(model_usage_details.media_count), 0) AS media_count" in sql
    assert "sum(model_usage_details.media_pixels), 0) AS media_pixels" in sql
    assert (
        "sum(model_usage_details.output_duration_ms), 0) AS output_duration_ms" in sql
    )
    assert "sum(model_usage_details.input_duration_ms), 0) AS input_duration_ms" in sql
    assert "sum(model_usage_details.input_characters), 0) AS input_characters" in sql
    assert "usage_details_rows" not in sql


def test_video_and_audio_requests_are_metered_in_details_and_export():
    video_item = _build_item(
        _row(
            operation="video_generation",
            prompt_token_count=0,
            completion_token_count=0,
            media_count=2,
            output_duration_ms=10_000,
            media_width=1280,
            media_height=720,
        ),
        {},
    )
    assert video_item.video_count == 2
    assert video_item.video_seconds == 10.0
    assert video_item.video_width == 1280
    assert video_item.video_height == 720
    video_export = dict(
        zip(details_export_column_keys(), details_export_row(video_item))
    )
    assert video_export["video_count"] == 2
    assert video_export["video_seconds"] == 10.0
    assert video_export["video_width"] == 1280
    assert video_export["video_height"] == 720

    tts_item = _build_item(
        _row(
            operation="audio_speech",
            prompt_token_count=0,
            completion_token_count=0,
            input_characters=240,
        ),
        {},
    )
    assert tts_item.audio_characters == 240
    assert tts_item.audio_seconds is None
    tts_export = dict(zip(details_export_column_keys(), details_export_row(tts_item)))
    assert tts_export["audio_characters"] == 240
    assert tts_export["audio_seconds"] is None

    stt_item = _build_item(
        _row(
            operation="audio_transcription",
            prompt_token_count=0,
            completion_token_count=0,
            input_duration_ms=12_500,
        ),
        {},
    )
    assert stt_item.audio_characters == 0
    assert stt_item.audio_seconds == 12.5
    stt_export = dict(zip(details_export_column_keys(), details_export_row(stt_item)))
    assert stt_export["audio_characters"] == 0
    assert stt_export["audio_seconds"] == 12.5

    # Legacy NULL-operation image row with size=auto (media_pixels=0) keeps image_count.
    legacy_auto_img = _build_item(
        _row(
            operation=None,
            prompt_token_count=0,
            completion_token_count=0,
            media_count=3,
            media_pixels=0,
            output_duration_ms=None,
            media_width=None,
            media_height=None,
        ),
        {},
    )
    assert legacy_auto_img.image_count == 3
    assert legacy_auto_img.image_pixels == 0
    assert legacy_auto_img.video_count == 0
    legacy_summary = usage_details._summary_from_rows(
        [
            SimpleNamespace(
                operation=None,
                requests=1,
                failed_requests=0,
                input_tokens=0,
                input_cached_tokens=0,
                output_tokens=0,
                total_tokens=0,
                media_count=3,
                media_pixels=0,
                output_duration_ms=0,
                input_duration_ms=0,
                input_characters=0,
                unknown_output_duration_requests=0,
                unknown_input_duration_requests=0,
            )
        ]
    )
    assert legacy_summary.image_count == 3
    assert legacy_summary.video_count == 0

    # Legacy NULL-operation rows with output_duration_ms=0 (image) and with
    # width/height + NULL duration (video) classify identically across item and summary.
    legacy_zero_dur = _build_item(
        _row(
            operation=None,
            prompt_token_count=0,
            completion_token_count=0,
            media_count=2,
            media_pixels=0,
            output_duration_ms=0,
            media_width=None,
            media_height=None,
        ),
        {},
    )
    assert legacy_zero_dur.image_count == 2
    assert legacy_zero_dur.video_count == 0

    legacy_dims_video = _build_item(
        _row(
            operation=None,
            prompt_token_count=0,
            completion_token_count=0,
            media_count=1,
            media_pixels=0,
            output_duration_ms=None,
            media_width=1280,
            media_height=720,
        ),
        {},
    )
    assert legacy_dims_video.image_count == 0
    assert legacy_dims_video.video_count == 1
    mixed_legacy_summary = usage_details._summary_from_rows(
        [
            SimpleNamespace(
                operation=None,
                requests=2,
                failed_requests=0,
                input_tokens=0,
                input_cached_tokens=0,
                output_tokens=0,
                total_tokens=0,
                media_count=3,
                media_pixels=0,
                output_duration_ms=0,
                input_duration_ms=0,
                input_characters=0,
                legacy_video_count=1,
                unknown_output_duration_requests=0,
                unknown_input_duration_requests=0,
            )
        ]
    )
    assert mixed_legacy_summary.image_count == 2
    assert mixed_legacy_summary.video_count == 1


class _Cursor:
    """What ``session.stream`` hands back, over a fixed set of rows."""

    closed = False

    def __init__(self, documents, consumed):
        self._documents = documents
        self._consumed = consumed

    def __aiter__(self):
        async def generate():
            for document in self._documents:
                self._consumed.append(document)
                yield (document,)

        return generate()

    async def close(self):
        _Cursor.closed = True


class _StreamingSession:
    statement = None
    # The dialect the tag options are read under; a test sets it.
    dialect = "postgresql"

    def __init__(self, documents, consumed):
        self._documents = documents
        self._consumed = consumed

    def get_bind(self):
        return SimpleNamespace(dialect=SimpleNamespace(name=self.dialect))

    async def stream(self, statement):
        _StreamingSession.statement = statement
        return _Cursor(self._documents, self._consumed)


@pytest.mark.asyncio
async def test_tag_options_are_bounded_and_read_off_a_cursor(monkeypatch):
    # A caller controls their own user agent, so a caller who varies it on
    # every request makes every tag document distinct. The options are a
    # pick-list: capped in the statement, in a stable order, and never
    # collected whole before they are counted.
    monkeypatch.setattr(usage_details, "_MAX_TAG_DOCUMENTS", 3)
    monkeypatch.setattr(usage_details, "_MAX_TAG_PAIRS", 2)
    monkeypatch.setattr(_Cursor, "closed", False)
    monkeypatch.setattr(usage_details, "_tag_options_warned_at", None)
    consumed = []
    documents = ['{"a": "1", "b": "2", "c": "3"}', "null", '{"d": "4"}']

    options, truncated = await usage_details._tag_options(
        _StreamingSession(documents, consumed), ModelUsageDetails.tags
    )

    sql = str(
        _StreamingSession.statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    # One document past the cap is asked for, so its arrival proves a subset.
    assert "DISTINCT" in sql and "ORDER BY" in sql and "LIMIT 4" in sql
    assert [(option.key, option.value) for option in options] == [
        ("a", "1"),
        ("b", "2"),
    ]
    # Three documents and three pairs: the pairs were what ran out.
    assert truncated is True
    # JSON ``null`` is a document without tags, not an error; and the cursor
    # is closed on the way out.
    assert consumed == documents
    assert _Cursor.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "documents,expected_options,expected_truncated,expected_consumed",
    [
        # A fourth document arrives: the cap is proof of a subset.
        (
            ['{"a": "1"}', '{"b": "2"}', '{"c": "3"}', '{"d": "4"}'],
            [("a", "1"), ("b", "2"), ("c", "3")],
            True,
            ['{"a": "1"}', '{"b": "2"}', '{"c": "3"}', '{"d": "4"}'],
        ),
        # Exactly at the cap, with nothing past it: the whole set, not a
        # subset that is reported as one.
        (
            ['{"a": "1"}', '{"b": "2"}', '{"c": "3"}'],
            [("a", "1"), ("b", "2"), ("c", "3")],
            False,
            ['{"a": "1"}', '{"b": "2"}', '{"c": "3"}'],
        ),
        ([], [], False, []),
    ],
)
async def test_tag_options_say_when_they_are_a_subset(
    monkeypatch,
    documents,
    expected_options,
    expected_truncated,
    expected_consumed,
):
    monkeypatch.setattr(usage_details, "_MAX_TAG_DOCUMENTS", 3)
    monkeypatch.setattr(usage_details, "_MAX_TAG_PAIRS", 10)
    monkeypatch.setattr(_Cursor, "closed", False)
    consumed = []

    options, truncated = await usage_details._tag_options(
        _StreamingSession(documents, consumed), ModelUsageDetails.tags
    )

    assert [(option.key, option.value) for option in options] == expected_options
    assert truncated is expected_truncated
    # Nothing past the cap is read once there is proof of more.
    assert consumed == expected_consumed
    assert _Cursor.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dialect,needle",
    [
        # Case-insensitive collation: two documents that differ only in the
        # case of a value would merge, while the tag filter keeps them apart.
        ("mysql", "CAST(CAST(model_usage_details.tags AS CHAR) AS BINARY)"),
        # Case-sensitive already; nothing added.
        ("postgresql", "CAST(model_usage_details.tags AS VARCHAR)"),
    ],
)
async def test_tag_documents_are_told_apart_the_way_the_filter_tells_them(
    monkeypatch, dialect, needle
):
    monkeypatch.setattr(usage_details, "_MAX_TAG_DOCUMENTS", 10)
    monkeypatch.setattr(usage_details, "_MAX_TAG_PAIRS", 10)
    monkeypatch.setattr(_Cursor, "closed", False)
    monkeypatch.setattr(_StreamingSession, "dialect", dialect)
    documents = ['{"user-agent": "Python"}', '{"user-agent": "python"}']

    options, truncated = await usage_details._tag_options(
        _StreamingSession(documents, []), ModelUsageDetails.tags
    )

    sql = str(_StreamingSession.statement.compile(dialect=_dialect(dialect)))
    assert needle in sql
    assert "DISTINCT" in sql and needle in sql.split("ORDER BY")[1]
    assert sorted(option.value for option in options) == ["Python", "python"]
    assert truncated is False


@pytest.mark.asyncio
async def test_a_pair_already_offered_is_not_counted_as_left_out(monkeypatch):
    # The pair cap is reached, and a later document repeats a pair that is
    # already offered: nothing was left out, so the options are not a subset
    # and the response must not say they are. A new pair past the cap is.
    monkeypatch.setattr(usage_details, "_MAX_TAG_DOCUMENTS", 10)
    monkeypatch.setattr(usage_details, "_MAX_TAG_PAIRS", 2)
    monkeypatch.setattr(_Cursor, "closed", False)
    monkeypatch.setattr(_StreamingSession, "dialect", "postgresql")

    async def run(documents):
        return await usage_details._tag_options(
            _StreamingSession(documents, []), ModelUsageDetails.tags
        )

    options, truncated = await run(['{"a": "1", "b": "2"}', '{"a": "1"}'])

    assert [(option.key, option.value) for option in options] == [
        ("a", "1"),
        ("b", "2"),
    ]
    assert truncated is False

    _, truncated = await run(['{"a": "1", "b": "2"}', '{"c": "3"}'])

    assert truncated is True


@pytest.mark.asyncio
async def test_the_truncation_warning_is_logged_once_an_hour_at_most(
    monkeypatch, caplog
):
    # A client that varies a header on every request trips this on each meta
    # call, so it is not logged per call.
    monkeypatch.setattr(usage_details, "_tag_options_warned_at", None)
    warn = usage_details._warn_tag_options_truncated

    with caplog.at_level("WARNING", logger="gpustack.routes.usage_details"):
        warn(1001, 2000)
        warn(1002, 2000)

        assert len(caplog.records) == 1
        assert "subset of the tags in range" in caplog.records[0].getMessage()

        monkeypatch.setattr(
            usage_details,
            "_tag_options_warned_at",
            monotonic() - usage_details._TAG_OPTIONS_WARN_INTERVAL - 1,
        )
        warn(1003, 2000)

        assert len(caplog.records) == 2


@pytest.mark.parametrize(
    "overrides,org_info",
    [
        ({}, {10: ("acme", "org")}),
        ({"operation": "CHAT_COMPLETION"}, {10: ("acme", "org")}),
        ({"operation": OperationEnum.EMBEDDING}, {10: ("acme", "org")}),
        ({"operation": "retired_op"}, {}),
        ({"operation": None, "tags": None}, {}),
        (
            {
                "started_at": None,
                "completed_at": None,
                "consumer_principal_id": None,
                "model_route_id": None,
                "model_route_name": "stale-route",
                "user_id": None,
                "user_name": "stale-user",
                "api_key_id": None,
                "api_key_name": "stale-key",
                "tags": {"b": "2", "a": "1"},
                "prompt_token_count": None,
                "completion_token_count": None,
                "prompt_cached_token_count": None,
                "media_count": 2,
                "media_pixels": 2048,
                "archived": False,
            },
            {},
        ),
    ],
)
def test_details_export_row_from_record_matches_item_path(overrides, org_info):
    """Direct record flattening matches the item-model export path cell for cell."""
    record = _row(**overrides)
    expected = list(details_export_row(_build_item(record, org_info)))
    actual = list(details_export_row_from_record(record, org_info))

    assert actual == expected


@pytest.mark.asyncio
async def test_stream_details_rows_offloads_batch_build_and_skips_existence_queries(
    monkeypatch,
):
    """Details export builds batches off the event loop without unused existence lookups."""
    import asyncio
    from unittest.mock import AsyncMock

    calls = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    class _PartitionsResult:
        def partitions(self, size):
            async def gen():
                yield [_row(id=1), _row(id=2)]
                yield [_row(id=3), _row(id=4)]

            return gen()

        async def close(self):
            pass

    class _Session:
        async def stream(self, stmt):
            return _PartitionsResult()

    class _EnrichCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            pass

    existence_spy = AsyncMock()
    org_spy = AsyncMock(return_value={10: ("acme", "org")})
    monkeypatch.setattr(usage_details.asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr(usage_details, "async_session", lambda: _EnrichCtx())
    monkeypatch.setattr(usage_details, "_organization_info_by_id", org_spy)
    monkeypatch.setattr(usage_details, "_existing_entity_ids", existence_spy)

    query = SimpleNamespace(items_statement=None, effective_scope="all")
    rows = [
        row async for row in usage_details._stream_details_rows(_Session(), query, 3)
    ]

    assert len(rows) == 3
    assert calls == ["_build_details_export_batch", "_build_details_export_batch"]
    assert org_spy.await_count == 1
    assert existence_spy.await_count == 0
