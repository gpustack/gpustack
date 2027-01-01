import logging
import tracemalloc
from fastapi import APIRouter, Request

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    InvalidException,
)
from gpustack.server.settings import server_logging

logger = logging.getLogger(__name__)

# The log-level API on a router of its own: it is the only part of this module
# the usage-ingest service mounts, and it mounts it at a weaker tier than the
# server does -- the gateway token rather than an admin session. Everything
# else here stays behind the admin tier.
log_level_router = APIRouter()


@log_level_router.get("/log_level")
async def get_log_level(request: Request):
    cfg = getattr(request.app.state, "server_config", None)
    if cfg is not None:
        active = server_logging.active_log_level(cfg)
        if active is not None:
            return active
    current_level = logging.getLogger().level
    return logging.getLevelName(current_level)


@log_level_router.put("/log_level")
async def set_log_level(request: Request):
    cfg = getattr(request.app.state, "server_config", None)
    if cfg is not None and server_logging.active_log_level(cfg) is not None:
        raise ConflictException("Change the active log level in Settings")
    level = await request.body()
    level_str = level.decode("utf-8").upper().strip()
    numeric_level = logging._nameToLevel.get(level_str)
    if not isinstance(numeric_level, int):
        raise InvalidException(message="Invalid log level")

    logging.getLogger().setLevel(numeric_level)
    logger.info(f"Set log level to {level_str}")
    return "ok"


router = APIRouter()
router.include_router(log_level_router)


@router.get("/memory")
def get_memory_profile():
    if not tracemalloc.is_tracing():
        raise BadRequestException(
            message=(
                "tracemalloc is not enabled. Set GPUSTACK_DEBUG_ENABLE_TRACEMALLOC=true "
                "and restart GPUStack to enable memory profiling."
            )
        )

    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    result = [str(stat) for stat in top_stats[:20]]
    return {"top_memory_lines": result}
