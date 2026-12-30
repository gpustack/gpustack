import logging
from fastapi import APIRouter, Request
from typing import Any, Dict

from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.config.config import Config, set_global_config
from gpustack.server.settings import container_registry, server_logging
from gpustack.server.settings.external_url import public_server_url
from gpustack.utils.config import (
    WHITELIST_CONFIG_FIELDS,
    READ_ONLY_CONFIG_FIELDS,
    coerce_value_by_field,
)
from gpustack.utils.rollup_tz import resolve_rollup_tz

router = APIRouter()

logger = logging.getLogger(__name__)

# Security model for /config:
#   - Server mount (routes/routes.py) wraps this router with
#     Depends(get_admin_user) — only admin users may read or mutate.
#   - Worker mount (worker/worker.py) wraps it with Depends(worker_auth) —
#     only callers holding that node's worker token may read or mutate its
#     runtime config.
# Authentication is intentionally enforced at the mount sites, not on the
# handlers, because the two deployments use different auth mechanisms
# (user DB vs. shared token) and the worker has no access to the user DB.
# Any new mount of this router MUST declare an appropriate auth dependency.


@router.get("/config")
async def get_config(request: Request):
    app_state = request.app.state
    cfg: Config = getattr(app_state, "server_config", None) or getattr(
        app_state, "config", None
    )
    if cfg is None:
        raise InvalidException(message="Config is not available")
    result: Dict[str, Any] = {}
    for field in READ_ONLY_CONFIG_FIELDS:
        if hasattr(cfg, field):
            result[field] = getattr(cfg, field)
    if getattr(app_state, "server_config", None) is not None:
        result["server_external_url"] = public_server_url(cfg)
        result["system_default_container_registry"] = (
            container_registry.public_registry(
                container_registry.effective_registry(cfg)
            )
        )
        level = server_logging.active_log_level(cfg)
        if level is not None:
            result["debug"] = level in ("DEBUG", "TRACE")
    # Platform-wide business timezone (GPUSTACK_TIMEZONE) as an IANA name, so the
    # UI can render schedule/usage times in the same calendar the server uses.
    # Only emit it when it resolves to a real IANA name (ZoneInfo.key). The
    # OS-local fallback is a fixed-offset tzinfo whose str() is an ambiguous
    # abbreviation ("CST", "EDT") that Intl / dayjs.tz reject — omit it then so
    # the client falls back to the browser timezone.
    tz_key = getattr(resolve_rollup_tz(), "key", None)
    if tz_key:
        result["timezone"] = tz_key
    return result


@router.put("/config")
async def set_config(request: Request):
    app_state = request.app.state
    cfg: Config = getattr(app_state, "server_config", None) or getattr(
        app_state, "config", None
    )
    if cfg is None:
        raise InvalidException(message="Config is not available")
    data = await request.json()
    updates: Dict[str, Any] = {}
    for k, v in data.items():
        if k in WHITELIST_CONFIG_FIELDS:
            updates[k] = coerce_value_by_field(k, v)
    # Check the entire temporary update before applying any of it.
    if getattr(app_state, "server_config", None) is not None and (
        ("debug" in updates and server_logging.active_log_level(cfg) is not None)
        or (
            "system_default_container_registry" in updates
            and container_registry.has_registry_setting(cfg)
        )
    ):
        raise ConflictException("Change the active configuration in Settings")
    for k, v in updates.items():
        setattr(cfg, k, v)
    if "debug" in updates:
        logging.getLogger().setLevel(
            logging.DEBUG if bool(updates["debug"]) else logging.INFO
        )
    set_global_config(cfg)
    logger.info("Applied runtime config updates")
    return "ok"
