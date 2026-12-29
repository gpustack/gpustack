from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gpustack.schemas.mcp_servers import (
    SECRET_MASK,
    McpPrincipalRef,
    McpProbeRequest,
    McpServerAuth,
    McpServerCreate,
    McpServerStatusEnum,
    McpServerStatusReasonEnum,
    McpServerUpdate,
    McpServerStateEnum,
    McpTransportEnum,
    mask_mcp_server_auth,
    merge_mcp_server_auth,
    mcp_status_after_gateway,
    mcp_status_after_sync,
    validate_mcp_server_slug,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import PrincipalType


@pytest.mark.parametrize(
    "slug",
    ["a", "a-b", "a0", "a" * 63, "tool-1", "my-mcp-server"],
)
def test_valid_slugs(slug):
    assert validate_mcp_server_slug(slug) == slug


@pytest.mark.parametrize(
    "slug",
    [
        "",
        "A",
        "1abc",
        "-abc",
        "a_b",
        "a b",
        "a" * 64,
        "a/b",
        "a.b",
    ],
)
def test_invalid_slugs(slug):
    with pytest.raises(ValueError):
        validate_mcp_server_slug(slug)


def test_create_rejects_a_bad_slug():
    with pytest.raises(ValidationError):
        McpServerCreate(
            name="docs",
            slug="Not A Slug",
            endpoint_url="https://mcp.example.com/mcp",
        )


def test_endpoint_must_be_http():
    with pytest.raises(ValidationError):
        McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="ftp://mcp.example.com/mcp",
        )


def test_endpoint_may_not_embed_credentials():
    with pytest.raises(ValidationError):
        McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://user:secret@mcp.example.com/mcp",
        )


def test_masking_keeps_shape_and_hides_secrets():
    auth = McpServerAuth(
        type="bearer",
        token="super-secret",
        username="docs",
        password="hunter2",
        headers={"x-api-key": "abc", "x-tenant": "t1"},
    )

    masked = mask_mcp_server_auth(auth)

    assert masked["type"] == "bearer"
    assert masked["token"] == SECRET_MASK
    assert masked["password"] == SECRET_MASK
    # The username is how an operator recognises the configuration.
    assert masked["username"] == "docs"
    assert masked["headers"] == {"x-api-key": SECRET_MASK, "x-tenant": SECRET_MASK}


def test_masking_an_absent_block_is_none():
    assert mask_mcp_server_auth(None) is None


def test_merge_keeps_a_masked_secret():
    stored = {
        "type": "bearer",
        "token": "stored-token",
        "headers": {"x-api-key": "stored-key", "x-other": "kept"},
    }
    incoming = McpServerAuth(
        type="bearer",
        token=SECRET_MASK,
        headers={"x-api-key": SECRET_MASK, "x-other": "replaced"},
    )

    merged = merge_mcp_server_auth(stored, incoming)

    assert merged["token"] == "stored-token"
    assert merged["headers"] == {"x-api-key": "stored-key", "x-other": "replaced"}


def test_merge_replaces_an_unmasked_secret():
    stored = {"type": "bearer", "token": "old"}
    merged = merge_mcp_server_auth(stored, McpServerAuth(type="bearer", token="new"))
    assert merged["token"] == "new"


@pytest.mark.parametrize(
    "auth",
    [
        McpServerAuth(type="bearer", token=SECRET_MASK),
        McpServerAuth(type="headers", headers={"X-New": SECRET_MASK}),
    ],
)
def test_merge_rejects_a_masked_secret_with_nothing_stored(auth):
    # A mask means "keep the stored secret"; with nothing stored it cannot be
    # honoured, so the merge refuses it rather than persisting the mask string
    # or silently dropping the credential the auth type declares.
    with pytest.raises(ValueError):
        merge_mcp_server_auth(None, auth)


def test_merge_without_an_auth_block_keeps_the_stored_one():
    assert merge_mcp_server_auth({"type": "none"}, None) == {"type": "none"}


@pytest.mark.parametrize(
    "auth_kwargs",
    [
        {"type": "bearer"},
        {"type": "basic", "password": "p"},
        {"type": "headers"},
    ],
)
def test_an_auth_type_needs_its_credential(auth_kwargs):
    with pytest.raises(ValidationError):
        McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            auth=auth_kwargs,
        )


def test_a_masked_credential_is_accepted_on_update():
    assert McpServerAuth(type="bearer", token=SECRET_MASK).token == SECRET_MASK


def test_public_view_keeps_the_slug():
    from gpustack.routes.mcp_servers import _to_public
    from gpustack.schemas.mcp_servers import McpServer

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=7,
        slug="docs",
        name="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.READY,
        created_at=now,
        updated_at=now,
    )

    public = _to_public(server, {1: "default"})

    # The slug is the public path segment; the list column and the detail
    # page read it straight off the response.
    assert public.slug == "docs"
    assert public.path == "/mcp/default/docs"


def test_public_view_keeps_the_builtin_at_its_own_path():
    """The built-in assistant is a provider like any other: its public path
    is its owner/slug provider path, and the projection carries its ``authz``
    read-only so the UI can label it."""
    from gpustack.routes.mcp_servers import _to_public
    from gpustack.schemas.mcp_servers import (
        McpServer,
        McpServerAuthzEnum,
        McpServerPublic,
    )

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=8,
        slug="gpustack-helper",
        name="GPUStack Helper",
        endpoint_url="https://gpustack.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.READY,
        builtin=True,
        authz=McpServerAuthzEnum.DELEGATED,
        created_at=now,
        updated_at=now,
    )

    public = _to_public(server, {1: "default"})

    assert public.path == "/mcp/default/gpustack-helper"
    assert public.authz == McpServerAuthzEnum.DELEGATED
    assert "authz" in McpServerPublic.model_fields


def test_an_ordinary_server_defaults_to_governed():
    from gpustack.schemas.mcp_servers import McpServer, McpServerAuthzEnum

    server = McpServer(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
    )

    assert server.authz == McpServerAuthzEnum.GOVERNED


@pytest.mark.parametrize(
    "model,kwargs",
    [
        (
            McpServerCreate,
            {
                "name": "docs",
                "slug": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
                "authz": "delegated",
            },
        ),
        (
            McpServerCreate,
            {
                "name": "docs",
                "slug": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
                "authz": "governed",
            },
        ),
        (
            McpServerUpdate,
            {
                "name": "docs",
                "endpoint_url": "https://mcp.example.com/mcp",
                "authz": "delegated",
            },
        ),
    ],
    ids=["create-delegated", "create-governed", "update-delegated"],
)
def test_the_request_models_refuse_authz(model, kwargs):
    """``authz`` is seed-only. A write that could mark an external endpoint
    delegated would hand every caller's credential to it, so the field is
    refused by name whatever value it carries."""
    with pytest.raises(ValidationError, match="authz"):
        model(**kwargs)


def test_an_update_without_authz_is_accepted():
    update = McpServerUpdate(name="docs", endpoint_url="https://mcp.example.com/mcp")

    assert "authz" not in update.model_dump()


def test_the_server_projections_carry_no_display_name():
    """``name`` is the one label a server has; the request models, the table
    and both read projections no longer know a separate display name."""
    from gpustack.routes.mcp_servers import _to_member, _to_public
    from gpustack.schemas.mcp_servers import (
        McpServer,
        McpServerMember,
        McpServerPublic,
    )

    for model in (McpServerUpdate, McpServerCreate, McpServerPublic, McpServerMember):
        assert "display_name" not in model.model_fields

    # A client that still sends the retired field is ignored, not rejected:
    # nothing of it reaches the row.
    create = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
        display_name="Docs",
    )
    assert "display_name" not in create.model_dump()

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=9,
        slug="docs",
        name="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.READY,
        created_at=now,
        updated_at=now,
    )
    assert "display_name" not in _to_public(server, {1: "default"}).model_dump()
    assert "display_name" not in _to_member(server, {1: "default"}).model_dump()


def test_the_server_projections_carry_no_upstream_path():
    """The gateway derives the upstream path from the endpoint URL, so the
    request models, the table and both read projections do not carry one."""
    from gpustack.routes.mcp_servers import _to_member, _to_public
    from gpustack.schemas.mcp_servers import (
        McpServer,
        McpServerMember,
        McpServerPublic,
    )

    for model in (
        McpServerUpdate,
        McpServerCreate,
        McpProbeRequest,
        McpServer,
        McpServerPublic,
        McpServerMember,
    ):
        assert "upstream_path" not in model.model_fields

    # A client that still sends the retired field is ignored, not rejected:
    # nothing of it reaches the row.
    create = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
        upstream_path="/custom/mcp",
    )
    assert "upstream_path" not in create.model_dump()

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=9,
        slug="docs",
        name="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.READY,
        created_at=now,
        updated_at=now,
    )
    assert "upstream_path" not in _to_public(server, {1: "default"}).model_dump()
    assert "upstream_path" not in _to_member(server, {1: "default"}).model_dump()


def test_a_discovered_tool_defaults_to_enabled():
    """The provider's policy gates a tool, so a new tool needs no extra opt-in
    before the provider's own callers can use it."""
    from gpustack.schemas.mcp_servers import McpTool

    assert McpTool(mcp_server_id=1, name="resolve").enabled is True


def test_the_default_state_is_enabled():
    server = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
    )

    assert server.state == McpServerStateEnum.ENABLED


@pytest.mark.parametrize("state", ["disabled", "enabled", "direct"])
def test_create_accepts_every_spec_state(state):
    server = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
        state=state,
    )

    assert server.state == McpServerStateEnum(state)


def test_create_rejects_an_unknown_state():
    with pytest.raises(ValidationError):
        McpServerCreate(
            name="docs",
            slug="docs",
            endpoint_url="https://mcp.example.com/mcp",
            state="paused",
        )


def test_the_status_is_a_projection_of_the_spec_and_the_last_sync():
    """The rules live in one place so the sync path and the controller cannot
    disagree about what a row's status means."""
    assert mcp_status_after_sync(
        state=McpServerStateEnum.DISABLED, session_required=True, success=True
    ) == (McpServerStatusEnum.DISABLED, None, None)
    assert mcp_status_after_sync(
        state=McpServerStateEnum.ENABLED, session_required=False, success=True
    ) == (
        McpServerStatusEnum.PROGRESSING,
        McpServerStatusReasonEnum.ROUTE_PENDING,
        None,
    )
    assert mcp_status_after_sync(
        state=McpServerStateEnum.ENABLED, session_required=True, success=True
    ) == (
        McpServerStatusEnum.NOT_READY,
        McpServerStatusReasonEnum.SESSION_REQUIRED,
        "the aggregate hub is stateless and cannot serve a session-bound "
        "upstream; switch the server to direct or connect directly to its "
        "/mcp path",
    )
    assert mcp_status_after_sync(
        state=McpServerStateEnum.DIRECT,
        session_required=True,
        success=False,
        message="down",
    ) == (
        McpServerStatusEnum.ERROR,
        McpServerStatusReasonEnum.SYNC_FAILED,
        "down",
    )


def test_a_gateway_reconcile_promotes_a_synced_server_to_ready():
    """A completed sync waits for the route. Once the controller has written
    it, the same row is Ready; a failed sync stays an error."""
    now = datetime.now(timezone.utc)
    assert mcp_status_after_gateway(
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.PROGRESSING,
        status_reason=McpServerStatusReasonEnum.ROUTE_PENDING,
        status_message=None,
        last_synced_at=now,
        gateway_ok=True,
    ) == (McpServerStatusEnum.READY, None, None)
    assert mcp_status_after_gateway(
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.ERROR,
        status_reason=McpServerStatusReasonEnum.SYNC_FAILED,
        status_message="down",
        last_synced_at=now,
        gateway_ok=True,
    ) == (
        McpServerStatusEnum.ERROR,
        McpServerStatusReasonEnum.SYNC_FAILED,
        "down",
    )
    assert mcp_status_after_gateway(
        state=McpServerStateEnum.ENABLED,
        status=McpServerStatusEnum.ERROR,
        status_reason=McpServerStatusReasonEnum.GATEWAY_RECONCILE_FAILED,
        status_message="route failed",
        last_synced_at=now,
        gateway_ok=True,
    ) == (McpServerStatusEnum.READY, None, None)


@pytest.mark.parametrize(
    "model,kwargs",
    [
        (
            McpServerCreate,
            {"name": "docs", "slug": "docs"},
        ),
        (
            McpServerUpdate,
            {"name": "docs"},
        ),
        (
            McpProbeRequest,
            {},
        ),
    ],
    ids=["create", "update", "probe"],
)
def test_a_request_may_not_ask_for_sse(model, kwargs):
    """Streamable HTTP is the only transport, so the enum itself refuses
    anything else: no request model has to check for it."""
    with pytest.raises(ValidationError) as raised:
        model(
            endpoint_url="https://mcp.example.com/mcp",
            transport="sse",
            **kwargs,
        )

    assert "streamable_http" in str(raised.value)


def test_the_transport_defaults_to_streamable_http():
    server = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
    )

    assert server.transport == McpTransportEnum.STREAMABLE_HTTP


def test_the_default_access_policy_is_allowed_principals():
    server = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
    )

    assert server.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    assert server.principals is None


def test_create_accepts_an_initial_grant_set():
    server = McpServerCreate(
        name="docs",
        slug="docs",
        endpoint_url="https://mcp.example.com/mcp",
        principals=[McpPrincipalRef(principal_type=PrincipalType.USER, principal_id=7)],
    )

    assert server.principals == [
        McpPrincipalRef(principal_type=PrincipalType.USER, principal_id=7)
    ]
