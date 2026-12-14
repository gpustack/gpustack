"""GPU service watch streams survive foreign id-only deletes and remove known rows."""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.tenant import TenantContext
from gpustack.mixins import active_record
from gpustack.routes import (
    gpu_instance_persistent_volume_types,
    gpu_instance_persistent_volumes,
    gpu_instance_ssh_public_keys,
    gpu_instance_templates,
    gpu_instance_types,
    gpu_instances,
)
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypeListParams,
    GPUInstancePersistentVolumeTypeSpec,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumeListParams,
    GPUInstancePersistentVolumeSpec,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import (
    GPUInstanceSSHPublicKey,
    GPUInstanceSSHPublicKeyListParams,
    GPUInstanceSSHPublicKeySpec,
)
from gpustack.schemas.gpu_instance_templates import (
    GPUInstanceSpecTemplate,
    GPUInstanceTemplate,
    GPUInstanceTemplateListParams,
)
from gpustack.schemas.gpu_instance_types import (
    GPUInstanceType,
    GPUInstanceTypeListParams,
    GPUInstanceTypeSpec,
)
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstanceListParams,
    GPUInstanceSpec,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.bus import Event, EventType


def _org_context(org_id: int = 101) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=7, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=org_id,
        org_role=OrgRole.OWNER,
        current_is_personal_scope=False,
        accessible_cluster_ids={11},
        accessible_cluster_owner_ids={org_id},
    )


def _gpu_row(model, row_id: int, owner_id: int, name: str):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    if model is GPUInstance:
        return GPUInstance(
            id=row_id,
            name=name,
            owner_principal_id=owner_id,
            cluster_id=11,
            spec=GPUInstanceSpec(type_="gpu", image="busybox"),
            created_at=now,
            updated_at=now,
        )
    if model is GPUInstancePersistentVolume:
        return GPUInstancePersistentVolume(
            id=row_id,
            name=name,
            owner_principal_id=owner_id,
            spec=GPUInstancePersistentVolumeSpec(type_="pvt-1", capacity="10Gi"),
            created_at=now,
            updated_at=now,
        )
    if model is GPUInstancePersistentVolumeType:
        return GPUInstancePersistentVolumeType(
            id=row_id,
            name=name,
            owner_principal_id=owner_id,
            spec=GPUInstancePersistentVolumeTypeSpec().model_dump(),
            created_at=now,
            updated_at=now,
        )
    if model is GPUInstanceSSHPublicKey:
        return GPUInstanceSSHPublicKey(
            id=row_id,
            name=name,
            owner_principal_id=owner_id,
            spec=GPUInstanceSSHPublicKeySpec(data="ssh-ed25519 AAAA"),
            created_at=now,
            updated_at=now,
        )
    if model is GPUInstanceTemplate:
        return GPUInstanceTemplate(
            id=row_id,
            name=name,
            owner_principal_id=owner_id,
            spec=GPUInstanceSpecTemplate(image="busybox"),
            created_at=now,
            updated_at=now,
        )
    return GPUInstanceType(
        id=row_id,
        cluster_id=11 if owner_id == 101 else 22,
        name=name,
        spec=GPUInstanceTypeSpec(),
        created_at=now,
        updated_at=now,
    )


def test_template_and_pvt_visibility_reject_id_only_dict():
    ctx = _org_context(101)
    tombstone = {"id": 99}

    assert gpu_instance_templates.is_visible(tombstone, ctx) is False
    assert gpu_instance_templates.is_manageable(tombstone, ctx) is False
    assert gpu_instance_persistent_volume_types.is_visible(tombstone, ctx) is False
    assert gpu_instance_persistent_volume_types.is_manageable(tombstone, ctx) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, route, params_cls",
    [
        (GPUInstance, gpu_instances.get_gpu_instances, GPUInstanceListParams),
        (
            GPUInstancePersistentVolume,
            gpu_instance_persistent_volumes.get_gpu_instance_persistent_volumes,
            GPUInstancePersistentVolumeListParams,
        ),
        (
            GPUInstancePersistentVolumeType,
            gpu_instance_persistent_volume_types.get_gpu_instance_persistent_volume_types,
            GPUInstancePersistentVolumeTypeListParams,
        ),
        (
            GPUInstanceSSHPublicKey,
            gpu_instance_ssh_public_keys.get_gpu_instance_ssh_public_keys,
            GPUInstanceSSHPublicKeyListParams,
        ),
        (
            GPUInstanceTemplate,
            gpu_instance_templates.get_gpu_instance_templates,
            GPUInstanceTemplateListParams,
        ),
        (
            GPUInstanceType,
            gpu_instance_types.get_gpu_instance_types,
            GPUInstanceTypeListParams,
        ),
    ],
    ids=[
        "gpuinstance",
        "pv",
        "pvt",
        "sshkey",
        "template",
        "instancetype",
    ],
)
async def test_tenant_watch_delivers_known_id_only_delete_and_survives_foreign_delete(
    monkeypatch, model, route, params_cls
):
    own_row = _gpu_row(model, row_id=1, owner_id=101, name="own-1")
    later_row = _gpu_row(model, row_id=3, owner_id=101, name="own-2")
    monkeypatch.setattr(model, "cached_all", AsyncMock(return_value=[own_row]))
    if model is GPUInstance:
        monkeypatch.setattr(
            gpu_instances,
            "_inject_type_snapshot_detail_into_event",
            AsyncMock(),
        )
    elif model is GPUInstancePersistentVolume:
        monkeypatch.setattr(
            gpu_instance_persistent_volumes,
            "_inject_attachments_into_event",
            AsyncMock(),
        )
    elif model is GPUInstanceType:
        monkeypatch.setattr(
            gpu_instance_types,
            "_visible_cluster_ids",
            AsyncMock(return_value=[11]),
        )

    events = [
        # Foreign id-only delete must be dropped without killing the stream.
        Event(type=EventType.DELETED, data={"id": 999}),
        # Known row's id-only delete must reach the tenant so UI removes it.
        Event(type=EventType.DELETED, data={"id": own_row.id}),
        # A subsequent event proves the stream stayed alive after both deletes.
        Event(type=EventType.CREATED, data=later_row),
    ]
    subscriber = SimpleNamespace(
        receive=AsyncMock(side_effect=[*events, asyncio.CancelledError()])
    )
    bus = MagicMock()
    bus.subscribe.return_value = subscriber
    monkeypatch.setattr(active_record, "event_bus", bus)

    ctx = _org_context(101)
    if model is GPUInstanceType:
        response = await route(
            request=MagicMock(),
            ctx=ctx,
            params=params_cls(watch=True),
        )
    else:
        response = await route(ctx=ctx, params=params_cls(watch=True))

    frames = []
    try:
        async for chunk in response.body_iterator:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            if text.strip():
                frames.append(json.loads(text))
    except asyncio.CancelledError:
        pass

    assert [(f["type"], f["data"]["id"]) for f in frames] == [
        (EventType.CREATED.value, own_row.id),
        (EventType.DELETED.value, own_row.id),
        (EventType.CREATED.value, later_row.id),
    ]
