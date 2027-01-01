from fastapi import APIRouter, Request

from gpustack.schemas.system_settings import (
    SettingDescriptor,
    SettingPublic,
    SettingsDirectory,
    SettingTestResult,
    SettingUpdate,
)
from gpustack.server.deps import PlatformAdminDep, SessionDep
from gpustack.server.settings import registered_groups, service

router = APIRouter()


@router.get("")
async def list_settings(ctx: PlatformAdminDep) -> SettingsDirectory:
    return SettingsDirectory(
        items=[
            SettingDescriptor(
                key=spec.key,
                fields=list(spec.schema.model_fields),
                supports_test=spec.test is not None,
            )
            for spec in registered_groups().values()
        ]
    )


@router.get("/{key}")
async def get_setting(
    key: str, request: Request, session: SessionDep, ctx: PlatformAdminDep
) -> SettingPublic:
    return await service.get_setting(session, request.app.state.server_config, key)


@router.patch("/{key}")
async def update_setting(
    key: str,
    body: SettingUpdate,
    request: Request,
    session: SessionDep,
    ctx: PlatformAdminDep,
) -> SettingPublic:
    return await service.update_setting(
        session, request.app.state.server_config, key, body, ctx.user.id
    )


@router.post("/{key}/test")
async def test_setting(
    key: str,
    body: SettingUpdate,
    request: Request,
    session: SessionDep,
    ctx: PlatformAdminDep,
) -> SettingTestResult:
    return await service.test_setting(
        session, request.app.state.server_config, key, body
    )
