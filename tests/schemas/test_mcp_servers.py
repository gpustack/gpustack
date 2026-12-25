from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from gpustack.schemas.mcp_servers import (
    SECRET_MASK,
    McpPrincipalRef,
    McpProbeRequest,
    McpServerAuth,
    McpServerCreate,
    McpServerUpdate,
    McpTransportEnum,
    mask_mcp_server_auth,
    merge_mcp_server_auth,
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


def test_merge_drops_a_masked_secret_with_nothing_stored():
    merged = merge_mcp_server_auth(
        None, McpServerAuth(type="bearer", token=SECRET_MASK)
    )
    assert "token" not in merged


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
    from gpustack.schemas.mcp_servers import McpServer, McpServerStateEnum

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=7,
        slug="docs",
        name="docs",
        endpoint_url="https://mcp.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.READY,
        created_at=now,
        updated_at=now,
    )

    public = _to_public(server, {1: "default"})

    # The slug is the public path segment; the list column and the detail
    # page read it straight off the response.
    assert public.slug == "docs"
    assert public.path == "/mcp/default/docs"


def test_public_view_keeps_the_builtin_at_its_own_path():
    """The built-in assistant is served at ``/mcp``; only registered servers
    get the owner/slug path."""
    from gpustack.routes.mcp_servers import _to_public
    from gpustack.schemas.mcp_servers import McpServer, McpServerStateEnum

    now = datetime.now(timezone.utc)
    server = McpServer(
        id=8,
        slug="gpustack_helper",
        name="GPUStack Helper",
        endpoint_url="https://gpustack.example.com/mcp",
        owner_principal_id=1,
        state=McpServerStateEnum.READY,
        builtin=True,
        created_at=now,
        updated_at=now,
    )

    public = _to_public(server, {1: "default"})

    assert public.path == "/mcp"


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
