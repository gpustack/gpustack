"""Public Server address shared by gateway, trusted hosts and login callbacks."""

import asyncio
import re
from typing import Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, field_validator
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.config.config import Config
from gpustack.server.settings import SettingSpec
from gpustack.server.settings.reader import read_online_typed
from gpustack.utils.url_security import (
    async_check_host_addresses,
    validate_http_url,
    validate_resolved_addresses,
)

_KEY = "server_external_url"


class ServerExternalURL(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    server_external_url: Optional[str] = None

    @field_validator("server_external_url")
    @classmethod
    def validate_address(cls, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        parsed = validate_http_url(
            value, allowed_schemes=("https",), allow_query=False, allow_fragment=False
        )
        host = parsed.hostname
        authority = f"[{host}]" if ":" in host else host
        if parsed.port:
            authority += f":{parsed.port}"
        if (
            parsed.netloc.lower() != authority
            or "%" in host
            or ";" in value
            or not re.fullmatch(r"[a-zA-Z0-9._~!$&'()*+,=:@/-]*", parsed.path)
            or host == "localhost"
            or host.endswith(".localhost")
            or any(part in (".", "..") for part in parsed.path.split("/"))
        ):
            raise ValueError("Invalid external Server address")
        if ":" in host or re.fullmatch(r"[0-9.]+", host):
            validate_resolved_addresses(host, [host], block_loopback=True)
        elif len(host) > 253 or not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ):
            raise ValueError("Invalid external Server hostname")
        return f"https://{authority}{parsed.path.rstrip('/')}"


def public_server_url(cfg: Config) -> Optional[str]:
    """Keep userinfo and query parameters out of the deployment summary."""
    url = cfg.server_external_url
    if url:
        try:
            validate_http_url(url, allow_query=False, allow_fragment=False)
        except ValueError:
            return None
    return url


async def _prepare(*, session, cfg, current, candidate):
    url = candidate[_KEY]
    if url:
        # The deployment may publish the new DNS record only after restart.
        async with asyncio.timeout(5):
            await async_check_host_addresses(
                urlsplit(url).hostname,
                block_loopback=True,
                fail_closed_on_dns_error=False,
            )
    return candidate


SERVER_EXTERNAL_URL = SettingSpec(
    key=_KEY,
    schema=ServerExternalURL,
    deployment_fields=(_KEY,),
    from_config=lambda cfg: {_KEY: public_server_url(cfg)},
    prepare=_prepare,
    setup_hint=lambda cfg, key, value: (
        "restart_required" if value[key] != cfg.server_external_url else None
    ),
)


async def resolve_server_address(session: AsyncSession, cfg: Config) -> Config:
    """Resolve the address once, before configuring the gateway and the API."""
    online = await read_online_typed(session, cfg, SERVER_EXTERNAL_URL)
    if online is None:
        return cfg
    return cfg.model_copy(update=online.value.model_dump())
