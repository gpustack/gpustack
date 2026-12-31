from typing import Literal

from fastapi import APIRouter
from packaging.version import Version

from gpustack.config.config import get_global_config
from gpustack.server import update_check
from gpustack.server.update_check import UpdateResponse

# Core's own version rather than resolve_version_info(): the feed this compares
# against is indexed by core releases, so a build a plugin renames has nothing
# to match and serves this route itself.
from gpustack import __version__

router = APIRouter()


UpdateStatus = Literal["disabled", "development", "available", "current", "unavailable"]


class RefreshResponse(UpdateResponse):
    status: UpdateStatus


@router.get("/")
async def update(refresh: bool = False) -> RefreshResponse | UpdateResponse:
    def result(status: UpdateStatus, latest: str = __version__) -> UpdateResponse:
        if refresh:
            return RefreshResponse(latest_version=latest, status=status)
        return UpdateResponse(latest_version=latest)

    cfg = get_global_config()
    if cfg.disable_update_check:
        return result("disabled")
    if update_check.is_dev_version():
        return result("development")

    response = await update_check.get_update(cfg.update_check_url, refresh=refresh)
    if response is None:
        return result("unavailable")
    if is_newer_version(response.latest_version, __version__):
        return result("available", response.latest_version)
    return result("current")


def is_newer_version(given: str, current: str) -> bool:
    """
    Check if the given version is newer than the current version.
    """
    try:
        givenV = Version(given)
        currentV = Version(current)
    except Exception:
        return False

    return givenV > currentV
