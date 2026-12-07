from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import APIRouter, Depends
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.responses import StreamingResponse

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    HTTPException as APIHTTPException,
    AlreadyExistsException,
    ConflictException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.tenant import (
    bypass_tenant_filter,
    TenantContext,
    assert_org_owned_writable,
    validate_owner_principal,
)
from gpustack.gpu_instances import validate_k8s_object_name

from gpustack.schemas import (
    GPUInstanceSSHPublicKey,
    GPUInstanceSSHPublicKeyUpdate,
    GPUInstanceSSHPublicKeyPublic,
    GPUInstanceSSHPublicKeyListParams,
    GPUInstanceSSHPublicKeysPublic,
    GPUInstanceSSHPublicKeyCreate,
)
from gpustack.schemas.gpu_instances import GPUInstance, GPUInstancePhase
from gpustack.schemas.principals import platform_principal_id
from gpustack.routes.gpu_instances_helper import (
    display_name_label,
    order_by_display_label,
)
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep

router = APIRouter()


@router.get("", response_model=GPUInstanceSSHPublicKeysPublic)
async def get_gpu_instance_ssh_public_keys(
    ctx: TenantContextDep,
    params: GPUInstanceSSHPublicKeyListParams = Depends(),
    search: Optional[str] = None,
):
    owner_principal_id = ctx.current_principal_id or platform_principal_id()
    if bypass_tenant_filter(ctx):
        owner_principal_id = None

    fields: dict = {}
    if owner_principal_id is not None:
        fields["owner_principal_id"] = owner_principal_id

    fuzzy_fields: dict = {}
    if search:
        # The Name column renders ``display_name || name``, so searching only
        # ``name`` hid rows behind the label the list actually shows (#6104).
        fuzzy_fields["name"] = search
        fuzzy_fields["display_name"] = search

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                GPUInstanceSSHPublicKey,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                send_delete_for_previously_delivered=True,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        return await GPUInstanceSSHPublicKey.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            order_by=order_by_display_label(
                params.order_by, display_name_label(GPUInstanceSSHPublicKey)
            ),
            page=params.page,
            per_page=params.perPage,
        )


@router.get("/{id}", response_model=GPUInstanceSSHPublicKeyPublic)
async def get_gpu_instance_ssh_public_key(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    return ensure_visible(
        await GPUInstanceSSHPublicKey.one_by_id(
            session=session,
            id=id,
        ),
        ctx,
    )


@router.post("", response_model=GPUInstanceSSHPublicKeyPublic)
async def create_gpu_instance_ssh_public_key(
    session: SessionDep,
    ctx: TenantContextDep,
    create_obj: GPUInstanceSSHPublicKeyCreate,
):
    if create_obj.owner_principal_id is None:
        create_obj.owner_principal_id = (
            ctx.current_principal_id or platform_principal_id()
        )
    validate_owner_principal(
        create_obj.owner_principal_id,
        ctx,
        resource_label="GPU instance SSH public key",
        allow_member=True,
    )

    _validate_create_obj(create_obj)

    existed = await GPUInstanceSSHPublicKey.exist_by_fields(
        session=session,
        fields={
            "owner_principal_id": create_obj.owner_principal_id,
            "name": create_obj.name,
        },
    )
    if existed:
        raise AlreadyExistsException(
            message=(f"SSH public key with name '{create_obj.name}' already exists."),
        )

    source: dict = create_obj.model_dump()
    source["creator_id"] = ctx.user.id
    async with handle_error(
        message="Failed to create GPU instance SSH public key",
    ):
        return await GPUInstanceSSHPublicKey.create(
            session=session,
            source=source,
        )


@router.put("/{id}", response_model=GPUInstanceSSHPublicKeyPublic)
async def update_gpu_instance_ssh_public_key(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    update_obj: GPUInstanceSSHPublicKeyUpdate,
):
    ret = ensure_writable(
        await GPUInstanceSSHPublicKey.one_by_id(
            session=session,
            id=id,
        ),
        ctx,
    )

    async with handle_error(
        message="Failed to update GPU instance SSH public key",
    ):
        await ret.update(
            session=session,
            source=update_obj,
        )
        return ret


@router.delete("/{id}")
async def delete_gpu_instance_ssh_public_key(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    ret = ensure_writable(
        await GPUInstanceSSHPublicKey.one_by_id(
            session=session,
            id=id,
        ),
        ctx,
    )

    await _ensure_delete_not_blocked(session, ret)

    async with handle_error(
        message="Failed to delete GPU instance SSH public key",
    ):
        await ret.delete(
            session=session,
        )


_CONFLICT_HOLDERS_NAMED = 3


async def _ensure_delete_not_blocked(
    session: AsyncSession, key: GPUInstanceSSHPublicKey
) -> None:
    """Reject the delete while a GPU instance of the same owner still references
    the key. An instance in ``Deleting`` does not block: its teardown releases
    the reference."""
    instances = (
        await session.exec(
            select(GPUInstance).where(
                GPUInstance.owner_principal_id == key.owner_principal_id
            )
        )
    ).all()
    holders: List[str] = [
        i.name
        for i in instances
        if not (i.status is not None and i.status.phase == GPUInstancePhase.DELETING)
        and any(ref.name == key.name for ref in i.spec.ssh_public_keys or [])
    ]
    if not holders:
        return
    described = holders[:_CONFLICT_HOLDERS_NAMED]
    if len(holders) > _CONFLICT_HOLDERS_NAMED:
        described.append("and others")
    raise ConflictException(
        message=(
            "The SSH public key is still used by GPU instance(s): "
            f"{', '.join(described)}. "
            "Remove it from the instance(s) before deleting it."
        )
    )


def ensure_visible(obj, ctx: TenantContext):
    if obj and is_visible(obj, ctx):
        return obj
    raise NotFoundException(message="GPU instance SSH public key not found")


def ensure_writable(obj, ctx: TenantContext):
    if obj is None:
        raise NotFoundException(message="GPU instance SSH public key not found")
    assert_org_owned_writable(
        ctx, obj, resource_label="GPU instance SSH public key", allow_member=True
    )
    return obj


def is_visible(obj, ctx: TenantContext) -> bool:
    if bypass_tenant_filter(ctx):
        return True
    return ctx.current_principal_id == obj.owner_principal_id


@asynccontextmanager
async def handle_error(message: str):
    try:
        yield
    except APIHTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(
            message=message,
        ) from e


def _validate_create_obj(create_obj: GPUInstanceSSHPublicKeyCreate):
    validate_k8s_object_name(create_obj.name)
