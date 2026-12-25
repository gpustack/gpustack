import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from sqlalchemy import true

from gpustack.api.exceptions import InvalidException
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_routes, models
from gpustack.routes.model_common import (
    ModelStateFilterEnum,
    categories_filter,
    state_stream_filter,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteCreate,
    ModelRouteListParams,
    ModelRoutePublic,
    ModelRoutesPublic,
    ModelRouteTarget,
    ModelRouteTargetUpdateItem,
    ModelRouteTargetUpdateWithPlugins,
    ModelRouteUpdate,
    MyModel,
    TargetStateEnum,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.principals import Principal, PrincipalType
import gpustack.server.lora_adapters_discovery as discovery


def _ctx(
    user_id: int, current_principal_id: int, is_admin: bool = False
) -> TenantContext:
    user = Principal(
        id=user_id,
        name=f"u{user_id}",
        kind=PrincipalType.USER,
        is_admin=is_admin,
    )
    return TenantContext(
        user=user,
        is_platform_admin=is_admin,
        current_principal_id=current_principal_id,
        org_role=None,
        current_is_personal_scope=current_principal_id == user_id,
    )


def _compile(expr) -> str:
    """Render a SQLAlchemy expression to a literal string for assertions."""
    return str(expr.compile(compile_kwargs={"literal_binds": True}))


@pytest.mark.asyncio
async def test_get_model_routes_filters_categories_on_target_class(monkeypatch):
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    def fake_build_category_conditions(session, target_class, categories):
        captured["target_class"] = target_class
        captured["categories"] = categories
        return [true()]

    async def fake_paginated_by_query(**kwargs):
        captured["fields"] = kwargs["fields"]
        captured["extra_conditions"] = kwargs["extra_conditions"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(
        model_routes, "build_category_conditions", fake_build_category_conditions
    )
    monkeypatch.setattr(MyModel, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        categories=["image"],
        target_class=MyModel,
        user_id=123,
    )

    assert captured["target_class"] is MyModel
    assert captured["categories"] == ["image"]
    assert captured["fields"]["user_id"] == 123
    assert captured["extra_conditions"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target_class", [MyModel, ModelRoute])
@pytest.mark.parametrize(
    "state, expected_fragments",
    [
        (ModelStateFilterEnum.READY, ["ready_targets > 0"]),
        (ModelStateFilterEnum.NOT_READY, ["ready_targets = 0", "targets > 0"]),
        (ModelStateFilterEnum.STOPPED, ["targets = 0"]),
    ],
)
async def test_get_model_routes_filters_state_on_target_class(
    monkeypatch, target_class, state, expected_fragments
):
    """The ``state`` filter mirrors Model readiness against a route's
    target counts, on both the MyModel view and the ModelRoute table."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["extra_conditions"] = kwargs["extra_conditions"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(target_class, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        state=state,
        target_class=target_class,
    )

    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    for fragment in expected_fragments:
        assert fragment in rendered


@pytest.mark.asyncio
async def test_get_model_routes_without_state_adds_no_readiness_condition(monkeypatch):
    """Omitting ``state`` leaves the query unconstrained by target counts."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["extra_conditions"] = kwargs["extra_conditions"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(MyModel, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        target_class=MyModel,
        user_id=123,
    )

    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    assert "ready_targets" not in rendered
    assert "targets >" not in rendered
    assert "targets =" not in rendered


@pytest.mark.parametrize(
    "ready, total, state, expected",
    [
        (2, 3, ModelStateFilterEnum.READY, True),
        (0, 3, ModelStateFilterEnum.READY, False),
        (0, 3, ModelStateFilterEnum.NOT_READY, True),
        (2, 3, ModelStateFilterEnum.NOT_READY, False),
        (0, 0, ModelStateFilterEnum.NOT_READY, False),
        (0, 0, ModelStateFilterEnum.STOPPED, True),
        (0, 3, ModelStateFilterEnum.STOPPED, False),
        (0, 3, None, True),
    ],
)
def test_state_stream_filter_matches_sql_semantics(ready, total, state, expected):
    """The watch-path predicate agrees with the SQL branch for routes."""
    data = SimpleNamespace(ready_targets=ready, targets=total)
    assert state_stream_filter(data, state, "ready_targets", "targets") is expected


def test_state_stream_filter_passes_id_only_delete_events():
    """ID-only DELETED payloads carry no target counts; the filter must let
    them through so watch clients drop the row instead of going stale."""
    assert (
        state_stream_filter(
            {"id": 9}, ModelStateFilterEnum.READY, "ready_targets", "targets"
        )
        is True
    )


def test_categories_filter_matches_and_passes_id_only_events():
    """Categories match against ``data.categories``; ID-only payloads that
    lack the attribute pass through rather than erroring the stream."""
    assert categories_filter(SimpleNamespace(categories=["image"]), ["image"]) is True
    assert categories_filter(SimpleNamespace(categories=["text"]), ["image"]) is False
    assert categories_filter(SimpleNamespace(categories=None), [""]) is True
    # No categories requested is always a match, regardless of payload shape.
    assert categories_filter({"id": 9}, None) is True
    # ID-only DELETED payload with an active category filter must not raise.
    assert categories_filter({"id": 9}, ["image"]) is True


@pytest.mark.asyncio
async def test_get_model_routes_stream_applies_state_filter(monkeypatch):
    """The watch/streaming branch honors ``state`` too, not just the
    paginated query."""
    captured = {}

    def fake_streaming(**kwargs):
        captured["filter_func"] = kwargs["filter_func"]

        async def _gen():
            return
            yield

        return _gen()

    monkeypatch.setattr(MyModel, "streaming", fake_streaming)

    await model_routes._get_model_routes(
        ctx=TenantContext(
            user=None, is_platform_admin=True, current_principal_id=None, org_role=None
        ),
        params=ModelRouteListParams(page=1, perPage=24, watch=True),
        state=ModelStateFilterEnum.READY,
        target_class=MyModel,
    )

    filter_func = captured["filter_func"]
    assert filter_func(SimpleNamespace(ready_targets=1, targets=1)) is True
    assert filter_func(SimpleNamespace(ready_targets=0, targets=1)) is False


@pytest.mark.asyncio
async def test_apply_effective_name_to_my_models_prefixes_by_owner(monkeypatch):
    """Items get rewritten in place: platform Org's route stays bare,
    non-platform Orgs prefix with the owner's ``name``. This is what
    lets the My Models page render and Open-in-Playground submit the
    OpenAI-style id even for cross-Org grants (granting Org isn't in
    the caller's client-side cache, but the server has it)."""
    monkeypatch.setattr(model_routes, "platform_principal_id", lambda: 1)

    items = [
        SimpleNamespace(name="qwen3-0.6b", owner_principal_id=1),
        SimpleNamespace(name="qwen3-0.6b", owner_principal_id=2),
        SimpleNamespace(name="bge-m3", owner_principal_id=3),
    ]

    session = SimpleNamespace()
    exec_result = MagicMock()
    exec_result.all.return_value = [(2, "alpha"), (3, "beta")]
    session.exec = AsyncMock(return_value=exec_result)

    await model_routes._apply_effective_name_to_my_models(session, items, enabled=True)

    assert items[0].name == "qwen3-0.6b"  # platform Org → no prefix
    assert items[1].name == "alpha/qwen3-0.6b"
    assert items[2].name == "beta/bge-m3"


@pytest.mark.asyncio
async def test_apply_effective_name_to_my_models_skips_when_disabled():
    """The rewrite is gated by ``enabled``, not the item's class —
    callers that don't opt in (the management list/get surfaces) leave
    ``name`` raw and avoid the owner-name lookup round-trip entirely."""
    session = SimpleNamespace(exec=AsyncMock())
    item = SimpleNamespace(name="qwen3-0.6b", owner_principal_id=2)

    await model_routes._apply_effective_name_to_my_models(
        session, [item], enabled=False
    )

    session.exec.assert_not_called()
    assert item.name == "qwen3-0.6b"


@pytest.mark.asyncio
async def test_apply_effective_name_to_my_models_prefixes_admin_model_routes(
    monkeypatch,
):
    """When enabled, ``ModelRoute`` rows (the admin ``get_my_models``
    path) get prefixed just like the non-admin ``MyModel`` view, so a
    single endpoint returns one consistent ``name`` format for both."""
    monkeypatch.setattr(model_routes, "platform_principal_id", lambda: 1)

    item = ModelRoute(name="qwen3-0.6b", owner_principal_id=2)
    session = SimpleNamespace()
    exec_result = MagicMock()
    exec_result.all.return_value = [(2, "alpha")]
    session.exec = AsyncMock(return_value=exec_result)

    await model_routes._apply_effective_name_to_my_models(session, [item], enabled=True)

    assert item.name == "alpha/qwen3-0.6b"


def test_model_route_create_rejects_slashed_name():
    """The no-slash rule must still gate user input on the write path —
    otherwise a hand-typed ``foo/bar`` would collide with the
    ``<owner>/<name>`` shape the read path synthesizes."""
    with pytest.raises(ValueError, match="must start with a letter"):
        ModelRouteCreate(name="org1/qwen3-0.6b", targets=[])


def test_provider_target_accepts_slashed_model_name():
    target = ModelRouteTargetUpdateItem(
        provider_id=10,
        overridden_model_name="kimi/kimi-k3",
        weight=1,
    )

    assert target.overridden_model_name == "kimi/kimi-k3"


def test_local_model_target_rejects_slashed_overridden_model_name():
    with pytest.raises(ValueError, match="local-model target must start"):
        ModelRouteTargetUpdateItem(
            model_id=5,
            overridden_model_name="base/lora",
            weight=1,
        )


def test_model_route_public_accepts_enriched_slashed_name():
    """Regression: the My Models response serializes through
    ``ModelRoutePublic``; once ``_apply_effective_name_to_my_models``
    rewrites ``name`` to ``<owner>/<name>``, response validation must
    accept it (the prior inherited validator rejected it with
    ``Unexpected error occurred: 1 validation error``)."""
    now = datetime(2026, 6, 7, tzinfo=timezone.utc)
    public = ModelRoutePublic.model_validate(
        {
            "id": 1,
            "name": "org1/qwen3-0.6b",
            "owner_principal_id": 6,
            "created_at": now,
            "updated_at": now,
        }
    )
    assert public.name == "org1/qwen3-0.6b"


@pytest.mark.asyncio
async def test_apply_effective_name_to_my_models_empty_is_noop():
    """Empty input must short-circuit before any session query — the
    helper runs on every MyModel list (including 0-result pages) and a
    spurious round-trip per page would be a regression."""
    session = SimpleNamespace(exec=AsyncMock())

    await model_routes._apply_effective_name_to_my_models(session, [], enabled=True)

    session.exec.assert_not_called()


def test_assert_target_tenant_aligned_same_org():
    # Same Org is always allowed.
    model_routes._assert_target_tenant_aligned(
        route_owner_principal_id=2,
        target_owner_principal_id=2,
        target_kind="Model",
        target_id=10,
    )


def test_assert_target_tenant_aligned_cross_org_rejected():
    """Routes are the only cross-tenant sharing surface; targeting a
    resource that lives in a different Org must fail at validation time
    rather than silently drift usage attribution to the wrong tenant."""
    with pytest.raises(InvalidException):
        model_routes._assert_target_tenant_aligned(
            route_owner_principal_id=2,
            target_owner_principal_id=3,
            target_kind="Model",
            target_id=10,
        )


def test_assert_target_tenant_aligned_skips_when_either_owner_null():
    # NULL on either side is treated as "global / legacy" — strict
    # equality only kicks in when both sides explicitly carry an owner.
    model_routes._assert_target_tenant_aligned(
        route_owner_principal_id=None,
        target_owner_principal_id=3,
        target_kind="Model",
        target_id=10,
    )
    model_routes._assert_target_tenant_aligned(
        route_owner_principal_id=2,
        target_owner_principal_id=None,
        target_kind="ModelProvider",
        target_id=11,
    )


# ----------------------------------------------------------------------
# MyModel visibility — partition by Personal vs Org act-as
# ----------------------------------------------------------------------


def test_my_model_visibility_sql_personal_scope():
    """Personal view: PUBLIC/AUTHED (NULL via) + USER/GROUP grants only —
    Org-mediated grants must be excluded."""
    ctx = _ctx(user_id=7, current_principal_id=7)
    sql = _compile(model_routes._my_model_visibility_sql(ctx))
    assert "via_principal_id IS NULL" in sql
    assert "via_principal_kind IN ('USER', 'GROUP')" in sql
    # No specific principal-id equality — this branch is kind-based.
    assert "via_principal_id =" not in sql


def test_my_model_visibility_sql_org_act_as():
    """Org act-as view: only grants tied to the active org (plus PUBLIC /
    AUTHED). User/Group-mediated grants don't bleed into the org view."""
    ctx = _ctx(user_id=7, current_principal_id=42)
    sql = _compile(model_routes._my_model_visibility_sql(ctx))
    assert "via_principal_id IS NULL" in sql
    assert "via_principal_id = 42" in sql
    assert "via_principal_kind" not in sql


def test_my_model_visibility_predicate_personal():
    """Mirror :func:`_my_model_visibility_sql` for the streaming path —
    Personal scope keeps PUBLIC/AUTHED and USER/GROUP rows, drops ORG."""
    pred = model_routes._my_model_visibility_predicate(_ctx(7, 7))
    assert pred(SimpleNamespace(via_principal_id=None, via_principal_kind=None))
    assert pred(SimpleNamespace(via_principal_id=7, via_principal_kind="USER"))
    assert pred(SimpleNamespace(via_principal_id=99, via_principal_kind="GROUP"))
    assert not pred(SimpleNamespace(via_principal_id=42, via_principal_kind="ORG"))


def test_my_model_visibility_predicate_org_act_as():
    pred = model_routes._my_model_visibility_predicate(_ctx(7, 42))
    assert pred(SimpleNamespace(via_principal_id=None, via_principal_kind=None))
    assert pred(SimpleNamespace(via_principal_id=42, via_principal_kind="ORG"))
    # Personal grants belong to the user's Personal view, not org 42's.
    assert not pred(SimpleNamespace(via_principal_id=7, via_principal_kind="USER"))
    # And another org's grant must not leak into this org's view.
    assert not pred(SimpleNamespace(via_principal_id=43, via_principal_kind="ORG"))


def test_my_model_visibility_returns_none_without_context():
    """No current_principal_id => no extra filter (defensive bypass)."""
    user = Principal(id=7, name="u7", kind=PrincipalType.USER, is_admin=True)
    ctx = TenantContext(
        user=user,
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    assert model_routes._my_model_visibility_sql(ctx) is None
    assert model_routes._my_model_visibility_predicate(ctx) is None


@pytest.mark.asyncio
async def test_get_model_routes_applies_my_model_visibility_filter(monkeypatch):
    """End-to-end through ``_get_model_routes``: the SQL OR predicate
    must show up in ``extra_conditions`` when target is MyModel + ctx
    has a current_principal_id."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["extra_conditions"] = kwargs["extra_conditions"]
        captured["fields"] = kwargs["fields"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(MyModel, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        target_class=MyModel,
        user_id=7,
        ctx=_ctx(user_id=7, current_principal_id=42),
    )

    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    assert "via_principal_id IS NULL" in rendered
    assert "via_principal_id = 42" in rendered
    # Fields filter for the user is still enforced.
    assert captured["fields"]["user_id"] == 7


# ----------------------------------------------------------------------
# Admin act-as parity — ``ModelRoute`` with ``include_grants=True``
# ----------------------------------------------------------------------


def test_model_route_grant_conditions_includes_owner_public_and_grants():
    """Admin act-as should see: owner-equality OR PUBLIC/AUTHED OR an
    explicit grant in ``model_route_principals`` — the same set a non-
    admin member of that org would see via the ``non_admin_user_models``
    view. Owner-only is too narrow."""
    ctx = _ctx(user_id=99, current_principal_id=42, is_admin=True)
    conds = model_routes._model_route_grant_conditions(ctx)
    assert len(conds) == 1
    rendered = _compile(conds[0])
    assert "access_policy IN ('PUBLIC', 'AUTHED')" in rendered
    assert "owner_principal_id = 42" in rendered
    # The EXISTS subquery links the route to model_route_principals.
    assert "model_route_principals" in rendered
    assert "principal_id = 42" in rendered


def test_model_route_grant_conditions_empty_without_principal():
    """All-mode admin (no current_principal_id) gets no filter — caller
    is expected to skip the helper or use it as a no-op."""
    user = Principal(id=99, name="admin", kind=PrincipalType.USER, is_admin=True)
    ctx = TenantContext(
        user=user,
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    assert model_routes._model_route_grant_conditions(ctx) == []


@pytest.mark.asyncio
async def test_get_model_routes_admin_act_as_uses_grant_conditions(monkeypatch):
    """When the my-models admin branch calls ``_get_model_routes`` with
    ``include_grants=True``, the broader OR set replaces the narrow
    owner-equality filter and the field-level owner injection is
    skipped — otherwise the OR would be ANDed with owner=x and degrade
    to owner-only."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["extra_conditions"] = kwargs["extra_conditions"]
        captured["fields"] = kwargs["fields"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    async def fake_fetch_granted_route_ids(ctx):
        return set()

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(ModelRoute, "paginated_by_query", fake_paginated_by_query)
    monkeypatch.setattr(
        model_routes, "_fetch_granted_route_ids", fake_fetch_granted_route_ids
    )

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        target_class=ModelRoute,
        ctx=_ctx(user_id=99, current_principal_id=42, is_admin=True),
        include_grants=True,
    )

    assert "owner_principal_id" not in captured["fields"]
    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    assert "access_policy IN ('PUBLIC', 'AUTHED')" in rendered
    assert "owner_principal_id = 42" in rendered
    assert "model_route_principals" in rendered


@pytest.mark.asyncio
async def test_get_model_routes_admin_management_keeps_owner_narrow(monkeypatch):
    """``include_grants=False`` (the management path on
    ``/v1/model-routes``) keeps the historical owner-only filter — admins
    managing routes shouldn't be looking at routes they don't own just
    because someone granted them access."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["fields"] = kwargs["fields"]
        captured["extra_conditions"] = kwargs["extra_conditions"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(ModelRoute, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        target_class=ModelRoute,
        ctx=_ctx(user_id=99, current_principal_id=42, is_admin=True),
    )

    # Owner gets pinned via the fields dict (used by both watch and
    # paginated paths), not via an OR predicate.
    assert captured["fields"].get("owner_principal_id") == 42
    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    assert "model_route_principals" not in rendered


def test_model_route_grant_predicate_owner_public_and_grant():
    """Streaming mirror of the grant OR-set: PUBLIC/AUTHED or owner-match
    or a snapshotted grant id must all let the event through; everything
    else is dropped."""
    ctx = _ctx(user_id=99, current_principal_id=42, is_admin=True)
    pred = model_routes._model_route_grant_predicate(ctx, {17, 18})
    # PUBLIC / AUTHED: visible regardless of owner.
    assert pred(
        SimpleNamespace(
            id=1, access_policy=AccessPolicyEnum.PUBLIC, owner_principal_id=999
        )
    )
    assert pred(
        SimpleNamespace(
            id=2, access_policy=AccessPolicyEnum.AUTHED, owner_principal_id=999
        )
    )
    # Owner-equality on the current principal.
    assert pred(
        SimpleNamespace(
            id=3,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=42,
        )
    )
    # Snapshotted grant.
    assert pred(
        SimpleNamespace(
            id=17,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=999,
        )
    )
    # Foreign + private + not granted: dropped.
    assert not pred(
        SimpleNamespace(
            id=99,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=999,
        )
    )


@pytest.mark.asyncio
async def test_get_model_routes_admin_act_as_watch_applies_grant_filter(monkeypatch):
    """Streaming path for admin act-as my-models: the watch SSE filter
    must apply the same OR-set the paginated path uses — owner /
    PUBLIC/AUTHED / snapshotted grant — instead of emitting every
    ``ModelRoute`` globally."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_fetch_granted_route_ids(ctx):
        return {17}

    def fake_streaming(fields=None, fuzzy_fields=None, filter_func=None, **kwargs):
        captured["fields"] = fields
        captured["filter_func"] = filter_func

        async def _empty():
            return
            yield ""  # pragma: no cover

        return _empty()

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(
        model_routes, "_fetch_granted_route_ids", fake_fetch_granted_route_ids
    )
    monkeypatch.setattr(ModelRoute, "streaming", fake_streaming)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24, watch=True),
        target_class=ModelRoute,
        ctx=_ctx(user_id=99, current_principal_id=42, is_admin=True),
        include_grants=True,
    )

    flt = captured["filter_func"]
    assert flt is not None
    # Cross-Org private route with no grant: dropped (the pre-fix bug
    # would have let this through).
    assert not flt(
        SimpleNamespace(
            id=5,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=999,
        )
    )
    # PUBLIC / owner / snapshotted grant: visible.
    assert flt(
        SimpleNamespace(
            id=6, access_policy=AccessPolicyEnum.PUBLIC, owner_principal_id=999
        )
    )
    assert flt(
        SimpleNamespace(
            id=7,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=42,
        )
    )
    assert flt(
        SimpleNamespace(
            id=17,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            owner_principal_id=999,
        )
    )
    # The narrow field-equality filter must NOT be applied — it would
    # AND with the OR predicate and drop PUBLIC/AUTHED + foreign-owned
    # grants entirely.
    assert "owner_principal_id" not in captured["fields"]


# ---------------------------------------------------------------------------
# list_adapters_for_base (backs GET /v2/models/adapters)
# ---------------------------------------------------------------------------


def _adapters_session(model_files):
    """A session whose exec(...).all() returns the given local ModelFile rows."""
    session = MagicMock()
    result = MagicMock()
    result.all = MagicMock(return_value=model_files)
    session.exec = AsyncMock(return_value=result)
    return session


def _local_lora(repo_id, base="qwen/qwen3-8b"):
    model_file = MagicMock()
    model_file.source = SourceEnum.HUGGING_FACE
    model_file.huggingface_repo_id = repo_id
    model_file.base_model = base
    return model_file


@pytest.mark.asyncio
async def test_list_adapters_slow_remote_degrades_to_local(monkeypatch):
    # A poor network stalls the remote calls; local results must not wait on them.
    monkeypatch.setattr(discovery, "REMOTE_ADAPTER_DISCOVERY_BUDGET", 0.2)

    async def slow_remote(*args, **kwargs):
        await asyncio.sleep(5)
        return []

    monkeypatch.setattr(discovery, "_cached_hf_adapters", slow_remote)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", slow_remote)

    session = _adapters_session([_local_lora("org/my-lora")])

    start = time.monotonic()
    result = await discovery.list_adapters_for_base(
        session, "Qwen/Qwen3-8B", ctx=_ctx(1, 10), q="lora"
    )
    elapsed = time.monotonic() - start

    assert elapsed < 2.0
    names = [item["lora_repo_name"] for item in result["lora_list"]]
    assert names == ["org/my-lora"]


@pytest.mark.asyncio
async def test_list_adapters_remote_exception_degrades_to_local(monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(discovery, "_cached_hf_adapters", boom)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", boom)

    session = _adapters_session([_local_lora("org/my-lora")])

    result = await discovery.list_adapters_for_base(
        session, "Qwen/Qwen3-8B", ctx=_ctx(1, 10), q="lora"
    )

    names = [item["lora_repo_name"] for item in result["lora_list"]]
    assert names == ["org/my-lora"]


@pytest.mark.asyncio
async def test_list_adapters_merges_remote_with_local(monkeypatch):
    async def hf(*args, **kwargs):
        return [
            {
                "lora_repo_name": "remote/hf-lora",
                "source": SourceEnum.HUGGING_FACE.value,
                "is_local": False,
            }
        ]

    async def empty(*args, **kwargs):
        return []

    monkeypatch.setattr(discovery, "_cached_hf_adapters", hf)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", empty)

    session = _adapters_session([_local_lora("org/my-lora")])

    result = await discovery.list_adapters_for_base(
        session, "Qwen/Qwen3-8B", ctx=_ctx(1, 10), q="lora"
    )

    names = [item["lora_repo_name"] for item in result["lora_list"]]
    # Local first, then remote.
    assert names == ["org/my-lora", "remote/hf-lora"]


@pytest.mark.asyncio
async def test_list_adapters_no_query_skips_remote(monkeypatch):
    # No q: local only, remote must not be called.
    calls = {"hf": 0, "ms": 0}

    async def track_hf(*args, **kwargs):
        calls["hf"] += 1
        return []

    async def track_ms(*args, **kwargs):
        calls["ms"] += 1
        return []

    monkeypatch.setattr(discovery, "_cached_hf_adapters", track_hf)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", track_ms)

    session = _adapters_session([_local_lora("org/my-lora")])

    result = await discovery.list_adapters_for_base(
        session, "Qwen/Qwen3-8B", ctx=_ctx(1, 10)
    )

    names = [item["lora_repo_name"] for item in result["lora_list"]]
    assert names == ["org/my-lora"]
    assert calls == {"hf": 0, "ms": 0}


@pytest.mark.asyncio
async def test_list_local_loras_filters_by_q():
    # q filters local by lora_repo_name, case-insensitive.
    session = _adapters_session(
        [_local_lora("org/chat-lora"), _local_lora("org/math-lora")]
    )

    result = await discovery.list_local_loras(session, _ctx(1, 10), q="CHAT")

    names = [item["lora_repo_name"] for item in result]
    assert names == ["org/chat-lora"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base", ["Qwen/Qwen3-8B", "other/model", "/training/models/base", None, ""]
)
@pytest.mark.parametrize(
    "source,field,name",
    [
        (SourceEnum.HUGGING_FACE, "huggingface_repo_id", "org/adapter"),
        (SourceEnum.MODEL_SCOPE, "model_scope_model_id", "org/adapter"),
        (SourceEnum.LOCAL_PATH, "local_path", "/models/adapter"),
    ],
)
async def test_local_loras_ignore_base_metadata(base, source, field, name):
    model_file = ModelFile(
        source=source, is_lora=True, base_model=base, **{field: name}
    )
    session = _adapters_session([model_file, model_file])

    result = await discovery.list_local_loras(session, _ctx(1, 10))

    assert result == [
        {"lora_repo_name": name, "source": source.value, "is_local": True}
    ]
    assert _compile(session.exec.call_args.args[0].whereclause) == (
        "model_files.is_lora IS true AND model_files.owner_principal_id = 10"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "principal_id,admin,system,cluster_id,condition",
    [
        (10, False, False, None, "model_files.owner_principal_id = 10"),
        (20, False, False, None, "model_files.owner_principal_id = 20"),
        (10, True, False, None, "model_files.owner_principal_id = 10"),
        (None, True, False, None, None),
        (
            10,
            False,
            True,
            7,
            "model_files.cluster_id = 7 AND model_files.owner_principal_id = 10",
        ),
    ],
)
async def test_local_loras_follow_model_file_visibility(
    principal_id, admin, system, cluster_id, condition
):
    ctx = _ctx(1, principal_id, admin)
    if system:
        ctx.user.kind = PrincipalType.SYSTEM
    ctx.scoped_cluster_id = cluster_id
    ctx.scoped_cluster_owner_id = principal_id
    session = _adapters_session([])

    assert await discovery.list_local_loras(session, ctx) == []

    expected = "model_files.is_lora IS true"
    if condition:
        expected += f" AND {condition}"
    assert _compile(session.exec.call_args.args[0].whereclause) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("base", ["", "  ", "/models/base"])
async def test_local_adapters_do_not_require_a_remote_base(monkeypatch, base):
    hf = AsyncMock()
    ms = AsyncMock()
    monkeypatch.setattr(discovery, "_cached_hf_adapters", hf)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", ms)
    session = _adapters_session(
        [
            ModelFile(
                source=SourceEnum.LOCAL_PATH, local_path="/models/lora", is_lora=True
            )
        ]
    )

    result = await discovery.list_adapters_for_base(
        session, base, ctx=_ctx(1, 10), q="lora"
    )

    assert result["lora_list"] == [
        {
            "lora_repo_name": "/models/lora",
            "source": SourceEnum.LOCAL_PATH.value,
            "is_local": True,
        }
    ]
    hf.assert_not_awaited()
    ms.assert_not_awaited()


@pytest.mark.asyncio
async def test_remote_adapters_keep_base_recommendations(monkeypatch):
    hf = AsyncMock(return_value=[])
    ms = AsyncMock(return_value=[])
    monkeypatch.setattr(discovery, "_cached_hf_adapters", hf)
    monkeypatch.setattr(discovery, "_cached_ms_adapters", ms)

    assert await discovery.list_adapters_for_base(
        _adapters_session([]), "Qwen/Qwen3-8B", ctx=_ctx(1, 10), q="chat", limit=12
    ) == {"lora_list": []}

    hf.assert_awaited_once_with("Qwen/Qwen3-8B", "chat", 12)
    ms.assert_awaited_once_with("Qwen/Qwen3-8B", "chat", 12)


@pytest.mark.asyncio
async def test_model_adapters_passes_tenant_context(monkeypatch):
    discover = AsyncMock(return_value={"lora_list": []})
    monkeypatch.setattr(models, "list_adapters_for_base", discover)
    ctx = _ctx(1, 10)
    session = _adapters_session([])

    assert await models.get_model_adapters(
        session=session, ctx=ctx, base="Qwen/Qwen3-8B", q="chat", limit=12
    ) == {"lora_list": []}

    discover.assert_awaited_once_with(
        session, "Qwen/Qwen3-8B", ctx=ctx, q="chat", limit=12
    )


def _capture_target_updates(monkeypatch):
    """Patch ModelRouteTarget.update to record the source dict of each
    persisted update without touching a database."""
    captured = []

    async def fake_update(self, session=None, source=None, auto_commit=False):
        captured.append(source)
        for key, value in (source or {}).items():
            setattr(self, key, value)
        # ActiveRecord.update() mutates the instance in place and has no
        # return value; mirroring that keeps the helper honest about what the
        # callers can rely on.
        return None

    monkeypatch.setattr(ModelRouteTarget, "update", fake_update)
    return captured


@pytest.mark.asyncio
async def test_update_targets_model_to_provider_clears_model_id(monkeypatch):
    # Switching a local-model target to a provider target must null model_id;
    # leaving both ids set persists a row the schema validator rejects.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    result = await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(
                id=1, provider_id=10, overridden_model_name="gpt-4", weight=1
            )
        ],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    source = captured[0]
    assert source["model_id"] is None
    assert source["provider_id"] == 10
    # provider targets carry no readiness, so they go straight to ACTIVE.
    assert source["state"] == TargetStateEnum.ACTIVE
    assert result[0].model_id is None
    assert result[0].provider_id == 10


@pytest.mark.asyncio
async def test_update_targets_provider_to_model_clears_provider_id(monkeypatch):
    # The reverse switch must null provider_id and go UNAVAILABLE so the
    # controller re-validates against current model readiness.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(
                id=1, model_id=5, overridden_model_name="base:lora", weight=1
            )
        ],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    source = captured[0]
    assert source["provider_id"] is None
    assert source["model_id"] == 5
    assert source["state"] == TargetStateEnum.UNAVAILABLE


@pytest.mark.asyncio
async def test_update_model_route_notifies_created_model_targets(monkeypatch):
    # batch_handle_targets creates new targets on PUT; creation carries
    # no UPDATED event of its own, so the handler must enqueue the
    # ai-proxy reconcile for the created model-backed entries after the
    # commit — same as the create and add-targets paths.
    route = SimpleNamespace(
        id=1,
        name="r1",
        targets=1,
        owner_principal_id=None,
        deleted_at=None,
        meta=None,
    )
    notify_ai_proxy = AsyncMock()
    monkeypatch.setattr(model_routes, "notify_model_ai_proxy_change", notify_ai_proxy)
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)
    monkeypatch.setattr(
        model_routes, "revoke_model_access_cache", AsyncMock(return_value=None)
    )

    async def fake_one_by_fields(session, fields, **kw):
        return None

    async def fake_one_by_id(session=None, id=None, **kw):
        return route

    async def fake_batch_handle_targets(**kw):
        return 2, []

    async def fake_all_by_field(session=None, field=None, value=None, **kw):
        # the staged row state once the batch's writes are flushed
        return [
            ModelRouteTarget(
                id=1,
                name="r1-abcde",
                route_name="r1",
                route_id=1,
                model_id=5,
                weight=2,
                state=TargetStateEnum.ACTIVE,
            ),
            ModelRouteTarget(
                id=2,
                name="r1-fghij",
                route_name="r1",
                route_id=1,
                model_id=6,
                weight=1,
                state=TargetStateEnum.ACTIVE,
            ),
        ]

    async def fake_dispatch(action, route_, plugins, session):
        return None

    monkeypatch.setattr(ModelRoute, "one_by_fields", fake_one_by_fields)
    monkeypatch.setattr(ModelRoute, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "batch_handle_targets", fake_batch_handle_targets)
    monkeypatch.setattr(model_routes, "dispatch_route_hooks", fake_dispatch)
    monkeypatch.setattr(
        model_routes.ModelRouteService, "update", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        model_routes, "_route_with_fresh_lb_mode", AsyncMock(return_value=route)
    )

    result = await model_routes.update_model_route(
        id=1,
        session=MagicMock(commit=AsyncMock()),
        ctx=MagicMock(),
        input=ModelRouteUpdate(
            name="r1",
            targets=[
                ModelRouteTargetUpdateItem(id=1, model_id=5, weight=2),
                ModelRouteTargetUpdateItem(model_id=6, weight=1),
            ],
        ),
    )
    assert result is route
    # the created entry (no id) is the only one notified
    called = notify_ai_proxy.await_args
    assert called.args[1] == {6}


@pytest.mark.asyncio
async def test_update_route_rename_without_targets_keeps_targets(monkeypatch):
    # A PUT carrying only a new name keeps the existing targets and moves
    # them to the renamed route.
    _capture_target_updates(monkeypatch)
    route = SimpleNamespace(
        id=1,
        name="r1",
        targets=1,
        ready_targets=1,
        owner_principal_id=None,
        deleted_at=None,
        meta=None,
    )
    target = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)
    monkeypatch.setattr(
        model_routes, "revoke_model_access_cache", AsyncMock(return_value=None)
    )

    async def fake_one_by_fields(session, fields, **kw):
        return None

    async def fake_one_by_id(session=None, id=None, **kw):
        return route

    async def fake_all_by_field(session=None, field=None, value=None, **kw):
        return [target]

    async def fake_dispatch(action, route_, plugins, session):
        return None

    monkeypatch.setattr(ModelRoute, "one_by_fields", fake_one_by_fields)
    monkeypatch.setattr(ModelRoute, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "dispatch_route_hooks", fake_dispatch)
    monkeypatch.setattr(
        model_routes.ModelRouteService, "update", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        model_routes, "_route_with_fresh_lb_mode", AsyncMock(return_value=route)
    )
    events = []
    session = MagicMock(commit=AsyncMock(side_effect=lambda: events.append("commit")))

    async def fake_evict(self, route_, *old_names):
        events.append(("evict", old_names))

    monkeypatch.setattr(
        model_routes.ModelRouteService, "evict_route_caches", fake_evict
    )

    result = await model_routes.update_model_route(
        id=1,
        session=session,
        ctx=MagicMock(),
        input=ModelRouteUpdate(name="r2"),
    )
    assert result is route
    # The old and new names are evicted after the commit that writes the
    # rename (taking the route lock commits earlier reads first).
    assert events[-2:] == ["commit", ("evict", ("r1",))]
    assert target.route_name == "r2"
    assert target.model_id == 5
    # A name-only update leaves the target's configuration as it is, so a
    # ready target stays ACTIVE and the route stays ready under its new name.
    assert target.state == TargetStateEnum.ACTIVE
    assert (route.targets, route.ready_targets) == (1, 1)


@pytest.mark.asyncio
async def test_batch_rejects_mixed_weights(monkeypatch):
    """A write that would leave some targets weighted and others not is
    rejected at the API on the post-write ROW state: LB cannot render
    that shape, and letting it through would only record lb_mode
    "invalid" asynchronously after a 200."""
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=100,
        state=TargetStateEnum.ACTIVE,
    )
    created = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        model_id=6,
        weight=0,
        state=TargetStateEnum.ACTIVE,
    )

    async def fake_all_by_field(session=None, field=None, value=None, **kw):
        # the row state once the batch's writes are staged
        return [existing, created]

    async def fake_validate_targets(**kwargs):
        return None

    async def fake_update_model_route_targets(**kwargs):
        return [existing]

    async def fake_create_model_route_targets(**kwargs):
        return [created]

    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "validate_targets", fake_validate_targets)
    monkeypatch.setattr(model_routes, "dispatch_target_hooks", AsyncMock())
    monkeypatch.setattr(ModelRouteTarget, "delete", AsyncMock())
    monkeypatch.setattr(
        model_routes,
        "update_model_route_targets",
        fake_update_model_route_targets,
    )
    monkeypatch.setattr(
        model_routes,
        "create_model_route_targets",
        fake_create_model_route_targets,
    )

    with pytest.raises(InvalidException):
        await model_routes.batch_handle_targets(
            session=MagicMock(),
            route_id=1,
            route_name="r1",
            targets=[
                ModelRouteTargetUpdateItem(id=1, model_id=5, weight=100),
                ModelRouteTargetUpdateItem(model_id=6, weight=0),
            ],
        )

    # an explicit weight on the new entry resolves the mix
    created.weight = 1
    _, _ = await model_routes.batch_handle_targets(
        session=MagicMock(),
        route_id=1,
        route_name="r1",
        targets=[
            ModelRouteTargetUpdateItem(id=1, model_id=5, weight=100),
            ModelRouteTargetUpdateItem(model_id=6, weight=1),
        ],
    )


def test_strip_plugin_meta_keys_hoists_lb_mode_everywhere():
    # The list response hoists lb_mode but must not drop the user-owned
    # meta keys (the column existed on the list endpoint before); only
    # the plugin-owned keys are hidden, same contract as the detail
    # path.
    item = SimpleNamespace(
        meta={"lb": {"enabled": True}, "note": "user", "lb_mode": "weighted"}
    )
    model_routes._strip_plugin_meta_keys([item])
    assert item.lb_mode == "weighted"
    assert item.meta == {"note": "user"}


def test_merge_meta_update_preserves_plugin_keys_and_clears():
    # An explicit meta update — even a None "clear everything" — keeps
    # the plugin-owned keys (policy sections and derived state alike)
    # from the stored row: responses hide them, so a round-tripped or
    # clearing request cannot delete a policy, and a forged derived
    # value never reaches the row.
    existing = {"lb": {"enabled": True}, "note": "old", "lb_mode": "weighted"}
    assert model_routes._merge_meta_update(existing, {"note": "new"}) == {
        "note": "new",
        "lb": {"enabled": True},
        "lb_mode": "weighted",
    }
    assert model_routes._merge_meta_update(existing, None) == {
        "lb": {"enabled": True},
        "lb_mode": "weighted",
    }
    assert model_routes._merge_meta_update(None, {"lb_mode": "weighted"}) == {}
    assert model_routes._merge_meta_update(None, {"lb_mode": "scoring", "a": 1}) == {
        "a": 1
    }


@pytest.mark.asyncio
async def test_update_targets_noop_does_not_write(monkeypatch):
    # Re-sending the same values must not trigger a spurious update/state reset.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(
                id=1, provider_id=10, overridden_model_name="gpt-4", weight=1
            )
        ],
        existing_target_map={1: existing},
    )

    assert captured == []


@pytest.mark.asyncio
async def test_set_fallback_clear_restores_weight_for_lb_split(monkeypatch):
    # Clearing the fallback codes turns a weight-0 fallback row back into
    # an LB candidate. With weighted siblings, keeping weight 0 would be a
    # mix LB cannot render — the endpoint must restore the default weight
    # rather than reject the update that turns the fallback off.
    from gpustack.schemas.model_routes import SetFallbackTargetInput

    existing = ModelRouteTarget(
        id=1,
        name="r1-fb",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=0,
        fallback_status_codes=["5xx"],
        state=TargetStateEnum.ACTIVE,
    )
    sibling = ModelRouteTarget(
        id=2,
        name="r1-main",
        route_name="r1",
        route_id=1,
        model_id=6,
        weight=80,
        state=TargetStateEnum.ACTIVE,
    )

    async def fake_one_by_id(session, id, options=None):
        return existing

    async def fake_all_by_field(session, field, value, **kwargs):
        return [existing, sibling]

    monkeypatch.setattr(ModelRouteTarget, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(ModelRouteTarget, "update", AsyncMock())
    monkeypatch.setattr(model_routes, "assert_resource_visible", MagicMock())
    monkeypatch.setattr(model_routes, "_refresh_route_lb_mode", AsyncMock())
    monkeypatch.setattr(model_routes, "_apply_target_plugin_sections", AsyncMock())
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    result = await model_routes.set_fallback_target(
        id=1,
        session=session,
        ctx=MagicMock(),
        input=SetFallbackTargetInput(fallback_status_codes=None),
    )

    assert result.fallback_status_codes is None
    assert existing.weight == 100


@pytest.mark.asyncio
async def test_set_fallback_clear_with_empty_list_normalizes(monkeypatch):
    # An empty list means the same as no codes: the validator normalizes
    # it to None, so the clearing path (weight restore included) runs
    # rather than storing a falsy-but-present value that later trips the
    # weight consistency check.
    from gpustack.schemas.model_routes import SetFallbackTargetInput

    assert (
        SetFallbackTargetInput(fallback_status_codes=[]).fallback_status_codes is None
    )


@pytest.mark.asyncio
async def test_update_targets_clears_nulled_optional_fields(monkeypatch):
    # An explicit null clears optional fields (e.g. removing a LoRA override or
    # a fallback config) instead of being silently dropped by exclude_none.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        overridden_model_name="base:lora",
        fallback_status_codes=["5xx"],
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(
                id=1,
                model_id=5,
                overridden_model_name=None,
                fallback_status_codes=None,
                weight=1,
            )
        ],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    source = captured[0]
    assert source["overridden_model_name"] is None
    assert source["fallback_status_codes"] is None


@pytest.mark.asyncio
async def test_update_targets_switch_resets_type_coupled_overridden_name(monkeypatch):
    # provider -> model switch that omits overridden_model_name must NOT keep
    # the provider's name (which is invalid for a model target); it resets to
    # the item's value (None here).
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[ModelRouteTargetUpdateItem(id=1, model_id=5, weight=1)],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    source = captured[0]
    assert source["model_id"] == 5
    assert source["provider_id"] is None
    assert source["overridden_model_name"] is None
    assert source["state"] == TargetStateEnum.UNAVAILABLE


@pytest.mark.asyncio
async def test_update_targets_keeps_omitted_fields(monkeypatch):
    # A field the client omits is left untouched (partial update); only the
    # provided field changes.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        overridden_model_name="base:lora",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[ModelRouteTargetUpdateItem(id=1, model_id=5, weight=9)],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    source = captured[0]
    assert source["weight"] == 9
    # overridden_model_name was not sent, so it is preserved.
    assert source["overridden_model_name"] == "base:lora"


@pytest.mark.asyncio
async def test_update_targets_keeps_state_when_reference_is_unchanged(monkeypatch):
    # A weight or fallback edit leaves the target pointing at the same model,
    # so its state is preserved: flipping it UNAVAILABLE would drain the
    # route's destinations and tear down its gateway artifacts for a pass.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=100,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(
                id=1,
                model_id=5,
                weight=0,
                fallback_status_codes=["4xx", "5xx"],
            )
        ],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    assert "state" not in captured[0]
    assert existing.state is TargetStateEnum.ACTIVE


@pytest.mark.asyncio
async def test_update_targets_revalidates_when_model_reference_changes(monkeypatch):
    # Pointing the target at a different deployment still needs the controller
    # to re-derive readiness, so the state goes UNAVAILABLE as before.
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[ModelRouteTargetUpdateItem(id=1, model_id=6, weight=1)],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    assert captured[0]["state"] is TargetStateEnum.UNAVAILABLE


@pytest.mark.asyncio
async def test_update_targets_returns_targets_when_update_returns_none(monkeypatch):
    """The batch helper returns the updated targets themselves; the return value
    of ``update()`` carries nothing that callers may rely on."""
    captured = _capture_target_updates(monkeypatch)
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )

    result = await model_routes.update_model_route_targets(
        session=MagicMock(),
        targets=[ModelRouteTargetUpdateItem(id=1, model_id=5, weight=2)],
        existing_target_map={1: existing},
    )

    assert len(captured) == 1
    assert result == [existing]


@pytest.mark.asyncio
async def test_add_targets_refreshes_real_targets_only(monkeypatch):
    """A batch that updates an existing target and adds a new one is answered
    with both, and the handler refreshes exactly those two objects."""
    route = SimpleNamespace(
        id=1, name="r1", targets=2, owner_principal_id=None, deleted_at=None
    )
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )
    created = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        model_id=6,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )
    _capture_target_updates(monkeypatch)
    notify_ai_proxy = AsyncMock()
    monkeypatch.setattr(model_routes, "notify_model_ai_proxy_change", notify_ai_proxy)
    session = MagicMock(commit=AsyncMock(), refresh=AsyncMock())

    async def fake_all_by_field(session=None, field=None, value=None, **kwargs):
        return [existing]

    async def fake_validate_targets(**kwargs):
        return None

    async def fake_create_model_route_targets(**kwargs):
        return [created]

    async def fake_one_by_id(**kwargs):
        return route

    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "validate_targets", fake_validate_targets)
    monkeypatch.setattr(
        model_routes, "create_model_route_targets", fake_create_model_route_targets
    )
    monkeypatch.setattr(ModelRoute, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)
    monkeypatch.setattr(
        model_routes.ModelRouteService, "update", AsyncMock(return_value=None)
    )

    result = await model_routes.add_model_route_targets(
        id=1,
        session=session,
        ctx=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(id=1, model_id=5, weight=2),
            ModelRouteTargetUpdateItem(model_id=6, weight=1),
        ],
    )

    assert result == [existing, created]
    assert session.refresh.await_args_list == [call(existing), call(created)]
    # Target creation carries no UPDATED event of its own, so the
    # handler enqueues the ai-proxy reconcile for the created
    # model-backed entries only (the id=1 entry is an update).
    notify_ai_proxy.assert_awaited_once_with(session, {6})


@pytest.mark.asyncio
async def test_add_targets_commits_recounted_route_counters(monkeypatch):
    """The route counters a target write commits are derived from the
    staged target rows, not carried over from the pre-write row: the
    after-commit event publishes the row exactly as committed, and a
    pre-reconcile ``ready_targets`` on it can regress a watch-stream
    client past the value the REST API already returned."""
    route = SimpleNamespace(
        id=1,
        name="r1",
        targets=1,
        ready_targets=0,
        owner_principal_id=None,
        deleted_at=None,
        meta=None,
    )
    existing = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        # a local-model target mid-transition: the controller has not
        # flipped it ACTIVE yet
        state=TargetStateEnum.UNAVAILABLE,
    )
    created = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        # provider targets are born ACTIVE — no readiness to wait on
        state=TargetStateEnum.ACTIVE,
    )
    committed = {}

    # an ACTIVE row retired via soft delete: it lingers in the table but
    # must not count toward either counter
    soft_deleted = ModelRouteTarget(
        id=3,
        name="r1-retired",
        route_name="r1",
        route_id=1,
        provider_id=11,
        overridden_model_name="gpt-4o",
        weight=1,
        state=TargetStateEnum.ACTIVE,
        deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    async def fake_all_by_field(session=None, field=None, value=None, **kwargs):
        # the staged row state once the batch's writes are flushed
        assert field == "route_id"
        return [existing, created, soft_deleted]

    async def fake_batch_handle_targets(**kwargs):
        return 2, [created]

    async def fake_service_update(self, model_route, source=None, auto_commit=True):
        committed["targets"] = model_route.targets
        committed["ready_targets"] = model_route.ready_targets

    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "batch_handle_targets", fake_batch_handle_targets)
    monkeypatch.setattr(model_routes.ModelRouteService, "update", fake_service_update)
    monkeypatch.setattr(model_routes, "notify_model_ai_proxy_change", AsyncMock())
    monkeypatch.setattr(model_routes, "_refresh_route_lb_mode", AsyncMock())
    monkeypatch.setattr(model_routes, "_apply_target_plugin_sections", AsyncMock())
    monkeypatch.setattr(ModelRoute, "one_by_id", AsyncMock(return_value=route))
    monkeypatch.setattr(
        model_routes, "_route_write_provider_ids", AsyncMock(return_value=set())
    )
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)

    await model_routes.add_model_route_targets(
        id=1,
        session=MagicMock(commit=AsyncMock(), refresh=AsyncMock()),
        ctx=MagicMock(),
        targets=[
            ModelRouteTargetUpdateItem(id=1, model_id=5, weight=2),
            ModelRouteTargetUpdateItem(
                provider_id=10, overridden_model_name="gpt-4", weight=1
            ),
        ],
    )

    # one born-ACTIVE provider target against one mid-transition model target
    assert committed == {"targets": 2, "ready_targets": 1}


@pytest.mark.asyncio
async def test_update_target_recounts_route_counters(monkeypatch, caplog):
    """Editing a target rewrites its state (a model switch goes
    UNAVAILABLE until the controller re-validates), so the route's
    counters must follow in the same commit: the after-commit event
    publishes the row as committed, and carrying the pre-edit
    ``ready_targets`` would tell watch-stream clients the route is ready
    when its only target just stopped being servable."""
    route = ModelRoute(
        id=1,
        name="r1",
        targets=1,
        ready_targets=1,
        owner_principal_id=9,
    )
    existing = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )
    committed = {}
    _capture_target_updates(monkeypatch)

    async def fake_all_by_field(session=None, field=None, value=None, **kwargs):
        # the staged row state: update_model_route_targets has rewritten
        # the state to UNAVAILABLE for the switched-to model target
        return [existing]

    async def fake_service_update(self, model_route, source=None, auto_commit=True):
        committed["targets"] = model_route.targets
        committed["ready_targets"] = model_route.ready_targets

    monkeypatch.setattr(ModelRouteTarget, "one_by_id", AsyncMock(return_value=existing))
    monkeypatch.setattr(ModelRoute, "one_by_id", AsyncMock(return_value=route))
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "validate_targets", AsyncMock(return_value=None))
    monkeypatch.setattr(model_routes.ModelRouteService, "update", fake_service_update)
    monkeypatch.setattr(model_routes, "_refresh_route_lb_mode", AsyncMock())
    monkeypatch.setattr(model_routes, "_apply_target_plugin_sections", AsyncMock())
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)

    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    await model_routes.update_model_route_target(
        id=2,
        session=MagicMock(commit=AsyncMock()),
        ctx=_ctx(user_id=4, current_principal_id=9),
        input=ModelRouteTargetUpdateWithPlugins(model_id=5, weight=1),
    )

    # the provider->model switch went UNAVAILABLE in this very transaction
    assert existing.state == TargetStateEnum.UNAVAILABLE
    assert committed == {"targets": 1, "ready_targets": 0}
    event = json.loads(
        next(
            record.getMessage()
            for record in caplog.records
            if record.name == "gpustack.api.management_audit"
        )
    )
    assert event["action"] == "model_route_target.update"
    assert event["result"] == "committed"
    assert event["tenant_id"] == 9
    assert event["resource_id"] == 2
    assert event["config"] == {"route_id": 1, "model_id": 5, "weight": 1}


@pytest.mark.asyncio
async def test_update_target_keeps_groups_the_request_does_not_set(monkeypatch):
    """PUT replaces a target, but a client written before ``groups``
    existed sends the whole target without it. That must not clear the
    stored membership: a group's last member gone removes its matcher, and
    the requests it narrowed reach the rest of the pool. Setting the field
    still wins -- an empty list clears it."""
    route = ModelRoute(
        id=1, name="r1", targets=1, ready_targets=1, owner_principal_id=None
    )
    existing = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
        groups=["vip"],
    )
    updates = _capture_target_updates(monkeypatch)

    async def fake_all_by_field(session=None, field=None, value=None, **kwargs):
        return [existing]

    async def fake_service_update(self, model_route, source=None, auto_commit=True):
        return None

    monkeypatch.setattr(ModelRouteTarget, "one_by_id", AsyncMock(return_value=existing))
    monkeypatch.setattr(ModelRoute, "one_by_id", AsyncMock(return_value=route))
    monkeypatch.setattr(
        model_routes, "_route_write_provider_ids", AsyncMock(return_value=set())
    )
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(model_routes, "validate_targets", AsyncMock(return_value=None))
    monkeypatch.setattr(model_routes.ModelRouteService, "update", fake_service_update)
    monkeypatch.setattr(model_routes, "_refresh_route_lb_mode", AsyncMock())
    monkeypatch.setattr(model_routes, "_apply_target_plugin_sections", AsyncMock())
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)

    for payload, expected in (
        ({"provider_id": 10, "overridden_model_name": "gpt-4", "weight": 2}, ["vip"]),
        (
            {
                "provider_id": 10,
                "overridden_model_name": "gpt-4",
                "weight": 2,
                "groups": [],
            },
            [],
        ),
    ):
        existing.groups = ["vip"]
        existing.weight = 1
        await model_routes.update_model_route_target(
            id=2,
            session=MagicMock(commit=AsyncMock()),
            ctx=MagicMock(),
            input=ModelRouteTargetUpdateWithPlugins(**payload),
        )
        assert updates[-1]["groups"] == expected, payload


@pytest.mark.asyncio
async def test_delete_target_recounts_route_counters(monkeypatch):
    """Removing the only ready target must drop ``ready_targets`` in the
    same commit: the after-commit event publishes the row as committed, so
    carrying the pre-delete counter would tell watch-stream clients a route
    is ready when it has no servable target left."""
    remaining = ModelRouteTarget(
        id=1,
        name="r1-abcde",
        route_name="r1",
        route_id=1,
        model_id=5,
        weight=1,
        state=TargetStateEnum.UNAVAILABLE,
    )
    deleted = ModelRouteTarget(
        id=2,
        name="r1-fghij",
        route_name="r1",
        route_id=1,
        provider_id=10,
        overridden_model_name="gpt-4",
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )
    deleted.model_route = ModelRoute(
        id=1,
        name="r1",
        targets=2,
        ready_targets=1,
        owner_principal_id=None,
    )
    committed = {}

    # an ACTIVE row retired via soft delete must not count either
    soft_deleted = ModelRouteTarget(
        id=3,
        name="r1-retired",
        route_name="r1",
        route_id=1,
        provider_id=11,
        overridden_model_name="gpt-4o",
        weight=1,
        state=TargetStateEnum.ACTIVE,
        deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    async def fake_all_by_field(session=None, field=None, value=None, **kwargs):
        # the staged row state once the delete is flushed: the removed
        # target no longer counts
        return [remaining, soft_deleted]

    async def fake_service_update(self, model_route, source=None, auto_commit=True):
        committed["targets"] = model_route.targets
        committed["ready_targets"] = model_route.ready_targets

    monkeypatch.setattr(ModelRouteTarget, "one_by_id", AsyncMock(return_value=deleted))
    monkeypatch.setattr(
        ModelRoute, "one_by_id", AsyncMock(return_value=deleted.model_route)
    )
    monkeypatch.setattr(ModelRouteTarget, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(ModelRouteTarget, "delete", AsyncMock())
    monkeypatch.setattr(model_routes, "dispatch_target_hooks", AsyncMock())
    monkeypatch.setattr(model_routes.ModelRouteService, "update", fake_service_update)
    monkeypatch.setattr(model_routes, "_refresh_route_lb_mode", AsyncMock())
    monkeypatch.setattr(model_routes, "assert_resource_visible", lambda *a, **k: None)

    await model_routes.delete_model_route_target(
        id=2,
        session=MagicMock(commit=AsyncMock()),
        ctx=MagicMock(),
    )

    assert committed == {"targets": 1, "ready_targets": 0}


class TestValidateTargetsDecisionProvider:
    """A gpustack-lb-typesafe (Jev decision service) provider is a valid
    inference route target: the decision contract is served through the
    route as a passthrough provider, so only the ordinary checks (model
    name, tenant alignment) apply."""

    def _provider(self):
        from gpustack.schemas.model_provider import (
            ModelProvider,
            ModelProviderTypeEnum,
            ProviderModel,
            TypesafeConfig,
        )

        return ModelProvider(
            id=2,
            name="jev",
            owner_principal_id=None,
            config=TypesafeConfig.model_validate(
                {"type": ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE.value}
            ),
            models=[ProviderModel(name="jev-latest", category="decision")],
        )

    @pytest.mark.asyncio
    async def test_decision_provider_target_passes_validation(self, monkeypatch):
        provider = self._provider()

        async def fake_one_by_id(session=None, id=None, **kw):
            return provider

        monkeypatch.setattr(model_routes.ModelProvider, "one_by_id", fake_one_by_id)

        fallback = await model_routes.validate_targets(
            session=MagicMock(),
            targets=[
                ModelRouteTargetUpdateItem(
                    provider_id=2,
                    overridden_model_name="jev-latest",
                    weight=1,
                )
            ],
        )

        assert fallback is None

    @pytest.mark.asyncio
    async def test_decision_provider_target_still_checks_model_name(self, monkeypatch):
        provider = self._provider()

        async def fake_one_by_id(session=None, id=None, **kw):
            return provider

        monkeypatch.setattr(model_routes.ModelProvider, "one_by_id", fake_one_by_id)

        with pytest.raises(InvalidException, match="not supported by provider"):
            await model_routes.validate_targets(
                session=MagicMock(),
                targets=[
                    ModelRouteTargetUpdateItem(
                        provider_id=2,
                        overridden_model_name="jev-unknown",
                        weight=1,
                    )
                ],
            )

    @staticmethod
    def _vllm_decision_model():
        from gpustack.schemas.models import Model

        return Model(
            id=5,
            name="jev-vllm",
            replicas=1,
            categories=["decision"],
            meta={"decision_image_input": "images"},
        )

    @staticmethod
    def _backend_only_decision_model(backend):
        """A decision deployment whose row predates the declaration: no
        meta key, the backend alone decides what it accepts."""
        from gpustack.schemas.models import Model

        return Model(
            id=5,
            name="jev-legacy",
            replicas=1,
            categories=["decision"],
            meta={},
            backend=backend,
        )

    @pytest.mark.asyncio
    async def test_decision_provider_cannot_join_an_images_only_deployment(
        self, monkeypatch
    ):
        # assets-only (hosted TypeSafe) and images-only (vLLM) cannot be
        # served by one request shape: the route is refused up front rather
        # than publishing a contract that fails one side.
        provider = self._provider()
        model = self._vllm_decision_model()

        async def fake_provider(session=None, id=None, **kw):
            return provider

        async def fake_model(session=None, id=None, **kw):
            return model

        monkeypatch.setattr(model_routes.ModelProvider, "one_by_id", fake_provider)
        monkeypatch.setattr(model_routes.Model, "one_by_id", fake_model)

        with pytest.raises(InvalidException, match="cannot mix"):
            await model_routes.validate_targets(
                session=MagicMock(),
                targets=[
                    ModelRouteTargetUpdateItem(
                        provider_id=2, overridden_model_name="jev-latest", weight=1
                    ),
                    ModelRouteTargetUpdateItem(model_id=5, weight=1),
                ],
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "backend,refused",
        [("vllm", True), ("some-engine", False)],
    )
    async def test_a_declaration_less_row_falls_back_to_its_backend(
        self, monkeypatch, backend, refused
    ):
        # A row created before the declaration existed carries no key: a
        # vLLM backend still means images-only, so the provider cannot join
        # it; a backend outside the declared map accepts both and may.
        provider = self._provider()
        model = self._backend_only_decision_model(backend)

        async def fake_provider(session=None, id=None, **kw):
            return provider

        async def fake_model(session=None, id=None, **kw):
            return model

        monkeypatch.setattr(model_routes.ModelProvider, "one_by_id", fake_provider)
        monkeypatch.setattr(model_routes.Model, "one_by_id", fake_model)
        targets = [
            ModelRouteTargetUpdateItem(
                provider_id=2, overridden_model_name="jev-latest", weight=1
            ),
            ModelRouteTargetUpdateItem(model_id=5, weight=1),
        ]
        if refused:
            with pytest.raises(InvalidException, match="cannot mix"):
                await model_routes.validate_targets(
                    session=MagicMock(), targets=targets
                )
            return
        fallback = await model_routes.validate_targets(
            session=MagicMock(), targets=targets
        )
        assert fallback is None


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["route", "target"])
async def test_invalid_plugins_section_names_the_row_before_rollback(
    monkeypatch, level
):
    # The rollback expires the ORM instance, and the refresh a later
    # attribute read would trigger cannot run its IO from that sync
    # context; the answer must be the validation error, naming the row
    # from a read taken before the rollback.
    class Expired(Exception):
        pass

    class Row:
        expired = False

        @property
        def name(self):
            if self.expired:
                raise Expired("attribute read after rollback")
            return "the-row"

    class Session:
        def __init__(self, row):
            self.row = row

        async def rollback(self):
            self.row.expired = True

    async def refuse(*args, **kwargs):
        raise ValueError("unsupported condition")

    row = Row()
    session = Session(row)
    helper = {
        "route": "_dispatch_route_hooks_or_400",
        "target": "_dispatch_target_hooks_or_400",
    }[level]
    monkeypatch.setattr(
        model_routes, "dispatch_" + level + "_hooks", refuse, raising=True
    )
    with pytest.raises(InvalidException) as info:
        await getattr(model_routes, helper)(session, "update", row, {})
    assert "'the-row': unsupported condition" in info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["model_id", "provider_id"])
async def test_list_routes_by_target(monkeypatch, field):
    @asynccontextmanager
    async def fake_async_session():
        yield object()

    query = AsyncMock(return_value=SimpleNamespace(items=[]))
    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(ModelRoute, "paginated_by_query", query)

    await model_routes.get_model_routes(
        ctx=_ctx(1, 9),
        params=ModelRouteListParams(page=2, perPage=5),
        categories=None,
        **{field: 7},
    )

    args = query.await_args.kwargs
    assert args["page"] == 2
    assert args["per_page"] == 5
    conditions = " ".join(_compile(c) for c in args["extra_conditions"])
    assert "model_routes.owner_principal_id = 9" in conditions
    assert "model_routes.id IN (SELECT model_route_targets.route_id" in conditions
    assert f"model_route_targets.{field} = 7" in conditions
    assert "model_route_targets.deleted_at IS NULL" in conditions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target_class, table",
    [(MyModel, "non_admin_user_models"), (ModelRoute, "model_routes")],
)
@pytest.mark.parametrize("field", ["model_id", "provider_id"])
async def test_get_model_routes_target_filter_follows_target_class(
    monkeypatch, target_class, table, field
):
    """The target filter constrains the queried table itself instead of
    always referencing ``model_routes``, which would cross-join the
    MyModel view with the underlying route table."""
    captured = {}

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    async def fake_paginated_by_query(**kwargs):
        captured["extra_conditions"] = kwargs["extra_conditions"]
        return ModelRoutesPublic(
            items=[],
            pagination=Pagination(page=1, perPage=24, total=0, totalPage=0),
        )

    monkeypatch.setattr(model_routes, "async_session", fake_async_session)
    monkeypatch.setattr(target_class, "paginated_by_query", fake_paginated_by_query)

    await model_routes._get_model_routes(
        params=ModelRouteListParams(page=1, perPage=24),
        target_class=target_class,
        **{field: 7},
    )

    rendered = " ".join(_compile(c) for c in captured["extra_conditions"])
    assert f"{table}.id IN (SELECT model_route_targets.route_id" in rendered
    assert f"model_route_targets.{field} = 7" in rendered
    other_table = "non_admin_user_models" if table == "model_routes" else "model_routes"
    assert f"{other_table}.id" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters,watch",
    [({"model_id": 7, "provider_id": 9}, False), ({"provider_id": 9}, True)],
)
async def test_list_routes_rejects_unsupported_target_filters(filters, watch):
    with pytest.raises(InvalidException):
        await model_routes.get_model_routes(
            ctx=_ctx(1, 9),
            params=ModelRouteListParams(watch=watch),
            categories=None,
            **filters,
        )
