import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlmodel.ext.asyncio.session import AsyncSession
import yaml

from gpustack.api.exceptions import InvalidException, ServiceUnavailableException
from gpustack.config.config import get_global_config
from gpustack.schemas.metrics_config import MetricsConfig
from gpustack.server.deps import CurrentAdminUserDep, CurrentUserDep, SessionDep
from gpustack.utils.metrics import get_builtin_metrics_config_file_path

router = APIRouter()
logger = logging.getLogger(__name__)

_METRICS_CONFIG_ROW_ID = 1
_DATABASE_ERRORS = (SQLAlchemyError, OSError)


def _load_yaml_sync(file_path: str) -> dict:
    """Synchronous YAML loading function to be run in thread pool."""
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=4)
def _load_yaml_cached(file_path: str, mtime_ns: int, size: int) -> dict:
    # mtime and size form the cache key so edits to local files are picked up.
    return _load_yaml_sync(file_path)


async def _load_metrics_yaml(file_path: str) -> dict:
    stat = await asyncio.to_thread(os.stat, file_path)
    return await asyncio.to_thread(
        _load_yaml_cached, file_path, stat.st_mtime_ns, stat.st_size
    )


async def _read_metrics_config(session: AsyncSession) -> Optional[Dict[str, Any]]:
    row = await session.get(MetricsConfig, _METRICS_CONFIG_ROW_ID)
    return row.config if row is not None else None


async def _promote_metrics_config(
    session: AsyncSession, config: Dict[str, Any]
) -> Dict[str, Any]:
    row = await session.get(MetricsConfig, _METRICS_CONFIG_ROW_ID)
    if row is not None:
        return row.config
    session.add(
        MetricsConfig(
            id=_METRICS_CONFIG_ROW_ID,
            config=config,
            updated_at=datetime.now(timezone.utc),
        )
    )
    try:
        await session.commit()
        return config
    except IntegrityError:
        await session.rollback()
        row = await session.get(MetricsConfig, _METRICS_CONFIG_ROW_ID)
        if row is None:
            raise
        return row.config
    except Exception:
        await session.rollback()
        raise


async def _upsert_metrics_config(session: AsyncSession, config: Dict[str, Any]) -> None:
    # Retry once when concurrent first writes race to insert the singleton row.
    for attempt in range(2):
        row = await session.get(MetricsConfig, _METRICS_CONFIG_ROW_ID)
        if row is None:
            row = MetricsConfig(
                id=_METRICS_CONFIG_ROW_ID,
                config=config,
                updated_at=datetime.now(timezone.utc),
            )
        else:
            row.config = config
            row.updated_at = datetime.now(timezone.utc)
        session.add(row)
        try:
            await session.commit()
            return
        except IntegrityError:
            await session.rollback()
            if attempt == 1:
                raise
        except Exception:
            await session.rollback()
            raise


@router.get("/default-config")
async def get_default_metrics_config(user: CurrentUserDep):
    builtin_metrics_config_path = get_builtin_metrics_config_file_path()
    return await _load_metrics_yaml(builtin_metrics_config_path)


@router.get("/config")
async def get_metrics_config(user: CurrentUserDep, session: SessionDep):
    try:
        config = await _read_metrics_config(session)
    except _DATABASE_ERRORS as exc:
        raise ServiceUnavailableException(
            message="Failed to load metrics config"
        ) from exc
    if config is not None:
        return config

    data_dir = get_global_config().data_dir
    custom_metrics_config_path = f"{data_dir}/custom_metrics_config.yaml"
    if os.path.exists(custom_metrics_config_path):
        local_config = await _load_metrics_yaml(custom_metrics_config_path)
        if isinstance(local_config, dict):
            try:
                promoted_config = await _promote_metrics_config(session, local_config)
            except _DATABASE_ERRORS as exc:
                raise ServiceUnavailableException(
                    message="Failed to save metrics config"
                ) from exc
            logger.info(
                "Promoted legacy custom metrics config from %s",
                custom_metrics_config_path,
            )
            return promoted_config
        return local_config

    builtin_metrics_config_path = get_builtin_metrics_config_file_path()
    return await _load_metrics_yaml(builtin_metrics_config_path)


@router.post("/config")
async def update_metrics_config(
    user: CurrentAdminUserDep,
    request: Request,
    session: SessionDep,
):
    new_config = await request.json()
    if not isinstance(new_config, dict):
        raise InvalidException(message="Metrics config must be a JSON object")
    try:
        json.dumps(new_config, allow_nan=False)
    except ValueError as exc:
        raise InvalidException(
            message="Metrics config must contain only finite JSON numbers"
        ) from exc
    try:
        await _upsert_metrics_config(session, new_config)
    except _DATABASE_ERRORS as exc:
        raise ServiceUnavailableException(
            message="Failed to save metrics config"
        ) from exc

    return {"status": "ok"}
