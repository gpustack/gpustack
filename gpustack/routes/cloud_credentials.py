from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse
from functools import partial
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    HTTPException as APIHTTPException,
    AlreadyExistsException,
    BadRequestException,
    ConflictException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import (
    assert_org_owned_writable,
    assert_resource_visible,
    tenant_list_conditions,
    validate_owner_principal,
)
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.worker_derived_cache import release_clean_read_transaction
from gpustack.schemas.clusters import (
    CloudCredentialCreate,
    CloudCredentialListParams,
    CloudCredentialPublic,
    CloudCredentialsPublic,
    CloudCredentialUpdate,
    CloudCredential,
    Cluster,
    ClusterProvider,
)
from gpustack.cloud_providers.common import factory
from gpustack.routes.proxy import CREDENTIAL_HEADERS, proxy_to
from gpustack.schemas.principals import platform_principal_id

router = APIRouter()

_LINKED_CLUSTER_PREVIEW_LIMIT = 5
_PROVIDER_PROXY_STRIPPED_HEADERS = frozenset(
    (*CREDENTIAL_HEADERS, "proxy-authorization", "cookie")
)


def _build_provider_proxy_headers(
    provider_cls: Any,
    key: Optional[str],
    secret: Optional[str],
    options: Dict[str, Any],
    headers: Dict[str, str],
) -> Dict[str, str]:
    """Strip caller credentials before attaching the provider auth header."""
    cleaned = {
        header_name: header_value
        for header_name, header_value in headers.items()
        if header_name.lower() not in _PROVIDER_PROXY_STRIPPED_HEADERS
    }
    return provider_cls.process_header(key, secret, options, cleaned)


async def _query_referencing_clusters(
    session: AsyncSession,
    credential_id: int,
    owner_principal_id: Optional[int],
) -> Tuple[bool, List[Tuple[int, str]], int]:
    """Count active clusters referencing ``credential_id`` and fetch a bounded preview."""
    owner_match = (
        Cluster.owner_principal_id == owner_principal_id
        if owner_principal_id is not None
        else Cluster.owner_principal_id.is_(None)
    )
    count_stmt = select(
        func.count(Cluster.id),
        func.coalesce(func.sum(case((owner_match, 1), else_=0)), 0),
    ).where(
        Cluster.credential_id == credential_id,
        Cluster.deleted_at.is_(None),
    )
    total_refs_raw, visible_total_raw = (await session.exec(count_stmt)).one()
    total_refs = int(total_refs_raw or 0)
    visible_total = int(visible_total_raw or 0)
    if total_refs == 0:
        return False, [], 0
    if visible_total == 0:
        return True, [], 0

    preview_stmt = (
        select(Cluster.id, Cluster.name)
        .where(
            Cluster.credential_id == credential_id,
            Cluster.deleted_at.is_(None),
            owner_match,
        )
        .order_by(Cluster.name.asc(), Cluster.id.asc())
        .limit(_LINKED_CLUSTER_PREVIEW_LIMIT)
    )
    rows = (await session.exec(preview_stmt)).all()
    preview = [
        (cluster_id, cluster_name)
        for cluster_id, cluster_name in rows
        if cluster_id is not None
    ]
    return True, preview, visible_total


def _credential_in_use_conflict(
    credential_name: str,
    visible_preview: List[Tuple[int, str]],
    visible_total: int,
) -> ConflictException:
    if not visible_preview:
        return ConflictException(
            message=(
                f"Cannot delete cloud credential '{credential_name}' because it is "
                "currently in use by one or more clusters."
            )
        )
    names = [cluster_name for _, cluster_name in visible_preview]
    shown = ", ".join(f"'{n}'" for n in names)
    extra = max(0, visible_total - len(names))
    if extra > 0:
        shown = f"{shown} (and {extra} more)"
    noun = "cluster" if visible_total == 1 else "clusters"
    return ConflictException(
        message=(
            f"Cannot delete cloud credential '{credential_name}' because it is "
            f"currently used by {noun}: {shown}."
        ),
        details={
            "clusters": [
                {"id": cluster_id, "name": cluster_name}
                for cluster_id, cluster_name in visible_preview
            ],
            "total": visible_total,
        },
    )


@router.get("", response_model=CloudCredentialsPublic)
async def list(
    ctx: TenantContextDep,
    params: CloudCredentialListParams = Depends(),
    name: str = None,
    search: str = None,
    provider: Optional[ClusterProvider] = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    fields: Dict[str, Any] = {"deleted_at": None}
    if name:
        fields["name"] = name
    if provider is not None:
        fields["provider"] = provider

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                CloudCredential,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        extra_conditions = tenant_list_conditions(ctx, CloudCredential)
        return await CloudCredential.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=params.order_by,
        )


@router.get("/{id}", response_model=CloudCredentialPublic)
async def get(session: SessionDep, ctx: TenantContextDep, id: int):
    existing = await CloudCredential.one_by_id(session, id)
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"cloud credential {id} not found")
    assert_resource_visible(
        ctx,
        existing,
        not_found_message=f"cloud credential {id} not found",
    )
    return existing


@router.post("", response_model=CloudCredentialPublic)
async def create(
    session: SessionDep, ctx: TenantContextDep, input: CloudCredentialCreate
):
    # Mirror cluster-create: every credential has an owner Org. Fill in
    # ctx.current_principal_id, or PLATFORM_ORG for admin in "All" mode.
    if input.owner_principal_id is None:
        input.owner_principal_id = ctx.current_principal_id or platform_principal_id()
    validate_owner_principal(
        input.owner_principal_id, ctx, resource_label="cloud credential"
    )
    # Names are unique within their owning Org.
    existing = await CloudCredential.one_by_fields(
        session,
        {
            "deleted_at": None,
            "name": input.name,
            "owner_principal_id": input.owner_principal_id,
        },
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Cloud credential with name '{input.name}' already exists."
        )

    try:
        return await CloudCredential.create(session, input)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to create cloud credential: {e}"
        )


@router.put("/{id}", response_model=CloudCredentialPublic)
async def update(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    input: CloudCredentialUpdate,
):
    existing = await CloudCredential.one_by_id(session, id)
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"cloud credential {id} not found")
    assert_org_owned_writable(ctx, existing, resource_label="cloud credential")

    # Ownership and provider define the authorization of every bound cluster.
    # Rotating the secret must preserve that relationship.
    for field in ("owner_principal_id", "provider"):
        if field in input.model_fields_set and getattr(input, field) != getattr(
            existing, field
        ):
            raise InvalidException(
                message=f"Cloud credential {field} cannot be changed"
            )

    # Preserve the stored secret when an edit leaves it blank or null.
    if "secret" in input.model_fields_set and (
        input.secret is None or not input.secret.strip()
    ):
        input.model_fields_set.discard("secret")

    try:
        await CloudCredential.update(existing, session=session, source=input)
    except APIHTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update cloud credential: {e}"
        )

    return await CloudCredential.one_by_id(session, id)


@router.delete("/{id}")
async def delete(session: SessionDep, ctx: TenantContextDep, id: int):
    existing = await CloudCredential.one_by_id(session, id)
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"cloud credential {id} not found")
    assert_org_owned_writable(ctx, existing, resource_label="cloud credential")

    # Snapshot scalar identifiers before delete() so an IntegrityError rollback
    # cannot leave ORM attributes expired when re-querying referencing clusters.
    credential_id = existing.id
    credential_name = existing.name
    owner_principal_id = existing.owner_principal_id

    has_refs, visible_preview, visible_total = await _query_referencing_clusters(
        session, credential_id, owner_principal_id
    )
    if has_refs:
        raise _credential_in_use_conflict(
            credential_name, visible_preview, visible_total
        )

    try:
        await existing.delete(session=session)
    except IntegrityError:
        await session.rollback()
        has_refs, visible_preview, visible_total = await _query_referencing_clusters(
            session, credential_id, owner_principal_id
        )
        raise _credential_in_use_conflict(
            credential_name, visible_preview, visible_total
        )
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete cloud credential: {e}"
        )


@router.api_route("/{id}/provider-proxy/{path:path}", methods=["GET"])
async def proxy_cluster_provider_api(
    request: Request, session: SessionDep, ctx: TenantContextDep, id: int, path: str
):
    """
    To support other provider in the future, use api_route instead of get.
    """

    credential = await CloudCredential.one_by_id(session=session, id=id)
    if not credential or credential.deleted_at is not None:
        raise NotFoundException(message=f"Credential {id} not found")
    # Check visibility first so callers outside the owning organization get 404
    # without learning whether the credential exists, then require org-owner or
    # platform-admin privileges before spending the stored secret upstream.
    assert_resource_visible(
        ctx,
        credential,
        not_found_message=f"Credential {id} not found",
    )
    assert_org_owned_writable(ctx, credential, resource_label="cloud credential")
    if credential.provider in [ClusterProvider.Docker, ClusterProvider.Kubernetes]:
        raise NotFoundException(message=f"Provider {credential.provider} not supported")
    provider = factory.get(credential.provider, None)
    if provider is None:
        raise NotFoundException(message=f"Provider {credential.provider} not found")
    endpoint = provider[0].get_api_endpoint()
    # The request carries the credential's auth header, so it must stay on
    # the provider host. Require a strictly relative path first: an
    # absolute, scheme-relative, or backslash-bearing path can be parsed
    # differently by urlparse and by the HTTP client (parser confusion),
    # so rejecting it up front is more reliable than only inspecting the
    # joined URL.
    parsed_path = urlparse(path)
    if (
        "\\" in path
        or path.startswith("//")
        or parsed_path.scheme
        or parsed_path.netloc
    ):
        raise BadRequestException(message="Invalid provider API path")
    url = urljoin(endpoint, path)
    # Defense in depth: the joined URL must still resolve to the provider host.
    endpoint_parts = urlparse(endpoint)
    url_parts = urlparse(url)
    if (url_parts.scheme, url_parts.netloc) != (
        endpoint_parts.scheme,
        endpoint_parts.netloc,
    ):
        raise BadRequestException(message="Invalid provider API path")
    if request.query_params:
        url = f"{url}?{str(request.query_params)}"
    options = {
        **(credential.options or {}),
    }
    header_modifier = partial(
        _build_provider_proxy_headers,
        provider[0],
        credential.key,
        credential.secret,
        options,
    )
    await release_clean_read_transaction(session)
    response = await proxy_to(request, url, header_modifier)
    if response.status_code in [401, 403, 404]:
        original_status = response.status_code
        response.status_code = 400
        response.headers.append("X-GPUStack-Original-Status", str(original_status))
    return response
