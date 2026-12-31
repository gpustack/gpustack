"""Context-length routing selects between two named route targets."""

from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from gpustack.config.config import get_global_config
from gpustack.routes.plugins import RoutePlugin, register_route_plugin, route_plugins
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget

META_KEY = "context-length"


class ProviderModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: int = Field(strict=True, gt=0)
    model_name: str = Field(pattern=r"\S")


class DeployedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: int = Field(strict=True, gt=0)
    overridden_model_name: Optional[str] = Field(default=None, pattern=r"\S")


Branch = Union[ProviderModel, DeployedModel]
# Provider ID, deployment ID and model name (optional LoRA for deployments).
TargetKey = Tuple[Optional[int], Optional[int], Optional[str]]


def _branch_key(branch: Branch) -> TargetKey:
    if isinstance(branch, ProviderModel):
        return branch.provider_id, None, branch.model_name
    return None, branch.model_id, branch.overridden_model_name


def _target_key(target: ModelRouteTarget) -> TargetKey:
    return target.provider_id, target.model_id, target.overridden_model_name


class ContextLengthConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens_threshold: int = Field(strict=True, gt=0, le=2**53 - 1)
    short_target: Branch
    long_target: Branch

    @model_validator(mode="after")
    def distinct_targets(self):
        if self.short_target == self.long_target:
            raise ValueError("context-length requires two distinct targets")
        return self

    def gateway_rule(self, targets: List[ModelRouteTarget]) -> Dict[str, Any]:
        # Include unavailable rows when resolving IDs. A removed target must
        # never send its traffic to whichever candidate is still alive.
        ids = {
            _target_key(t): str(t.id)
            for t in targets
            if t.deleted_at is None and not t.fallback_status_codes
        }
        return {
            "promptTokensThreshold": self.prompt_tokens_threshold,
            "shortTargetId": ids.get(_branch_key(self.short_target), "missing-short"),
            "longTargetId": ids.get(_branch_key(self.long_target), "missing-long"),
        }


def context_section(route: ModelRoute) -> Optional[Dict[str, Any]]:
    meta = getattr(route, "meta", None)
    return meta.get(META_KEY) if isinstance(meta, dict) else None


def check_gateway_support() -> None:
    # Older modules ignore unknown rule fields and would round-robin.
    # An explicit URL is the operator's choice of a compatible build.
    from gpustack.gateway.plugins import plugin_entry, resolve_plugin

    entry = plugin_entry("gpustack-lb", get_global_config())
    if entry and entry.url:
        return
    # Only this backport is known to implement contextLengthRouting.
    if resolve_plugin("gpustack-lb").version != "0.1.3":
        raise ValueError(
            "context-length requires the context-aware gpustack-lb module. "
            "Install gpustack-lb 0.1.3 or configure gateway_plugin.gpustack-lb.url"
        )


def _validate_targets(
    config: ContextLengthConfig, targets: List[ModelRouteTarget]
) -> None:
    # The fallback plugin owns the optional redirect destination. It can be
    # a local deployment or a provider model and never participates in LB.
    primary = [t for t in targets if not t.fallback_status_codes]
    fallback = [t for t in targets if t.fallback_status_codes]
    branches = {_branch_key(config.short_target), _branch_key(config.long_target)}
    if (
        len(primary) != 2
        or any(t.weight for t in primary)
        or {_target_key(t) for t in primary} != branches
    ):
        raise ValueError(
            "context-length requires two unweighted targets matching the configured branches"
        )
    if len(fallback) > 1 or any(_target_key(t) in branches for t in fallback):
        raise ValueError("context-length allows one distinct fallback target")


async def validate_context_route(route: ModelRoute, session: AsyncSession) -> None:
    """Check the final staged state, including omitted sections on PUT."""
    section = context_section(route)
    if section is None:
        return
    config = ContextLengthConfig.model_validate(section)
    if (route.meta.get("lb") or {}).get("enabled") is False:
        raise ValueError("context-length requires LB to be enabled")
    rows = await ModelRouteTarget.all_by_field(session, "route_id", route.id)
    _validate_targets(config, [t for t in rows if t.deleted_at is None])
    for plugin in route_plugins():
        if plugin.name in ("lb", META_KEY) or plugin.RouteExtension is None:
            continue
        if await plugin.is_effective_on(route, session):
            raise ValueError(f"context-length cannot be combined with {plugin.name}")
    check_gateway_support()


class ContextLengthPlugin(RoutePlugin):
    name = META_KEY
    RouteExtension = ContextLengthConfig

    async def on_route_write(
        self,
        action: str,
        route: ModelRoute,
        section: Optional[Dict[str, Any]],
        session: AsyncSession,
        removed: bool = False,
    ) -> None:
        if removed:
            route.meta = {k: v for k, v in (route.meta or {}).items() if k != META_KEY}
        elif action != "delete" and section is not None:
            config = ContextLengthConfig.model_validate(section)
            route.meta = {
                **(route.meta or {}),
                META_KEY: config.model_dump(exclude_none=True),
            }

    async def enrich_routes(
        self, routes: List[ModelRoute], session: AsyncSession
    ) -> Dict[int, Dict[str, Any]]:
        return {
            route.id: section
            for route in routes
            if (section := context_section(route)) is not None
        }


register_route_plugin(ContextLengthPlugin())
