"""Emit searchable outcomes for authenticated management writes."""

import json
import logging
import re
from contextlib import suppress
from typing import Any, Dict, Optional, Sequence

from fastapi import Request
from starlette.exceptions import HTTPException as StarletteHTTPException

from gpustack.api.exceptions import HTTPException
from gpustack.api.tenant import TenantContext
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.models import BackendEnum
from gpustack.schemas.principals import PrincipalType

logger = logging.getLogger(__name__)

_CORRELATION_ID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_CLIENT_SOURCES = {"assistant", "external-agent"}
_CONFIG_FIELDS = (
    "cluster_id",
    "replicas",
    "generic_proxy",
    "targets",
    "route_id",
    "model_id",
    "provider_id",
    "weight",
)
_BACKENDS = {item.value for item in BackendEnum}
_ACCESS_POLICIES = {item.value for item in AccessPolicyEnum}


def _config_summary(resource: Any) -> dict:
    summary = {}
    for field in _CONFIG_FIELDS:
        value = getattr(resource, field, None)
        if type(value) in (int, bool):
            summary[field] = value
    backend = getattr(resource, "backend", None)
    if isinstance(backend, str) and backend in _BACKENDS:
        summary["backend"] = backend
    policy = getattr(resource, "access_policy", None)
    if isinstance(policy, str) and policy in _ACCESS_POLICIES:
        summary["access_policy"] = policy
    return summary


class ManagementAudit:
    """Record one outcome, using auth context and bounded resource metadata.

    Handlers record a write as soon as its transaction is confirmed. The
    context manager captures a failure before confirmation, including failures
    during validation, without emitting the exception text.
    """

    def __init__(
        self,
        ctx: TenantContext,
        action: str,
        request: Optional[Request],
        resource_id: Optional[int] = None,
        *,
        target_revision: Optional[int] = None,
    ):
        self._ctx = ctx
        self._request = request
        self._action = action
        self._resource_id = resource_id
        self._tenant_id = getattr(ctx, "current_principal_id", None)
        self._target_revision = target_revision
        self._recorded = False

    def __enter__(self) -> "ManagementAudit":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if isinstance(exc, Exception):
            self.record(
                "failed",
                status_code=(
                    exc.status_code
                    if isinstance(exc, (HTTPException, StarletteHTTPException))
                    else 500
                ),
            )

    def bind_tenant(self, tenant_id: Optional[int]) -> None:
        """Set the resource owner after the handler has checked its visibility."""
        self._tenant_id = tenant_id

    def bind_owner(self, resource: Any) -> None:
        """Use an authorized resource's owner as the operation's tenant."""
        self.bind_tenant(getattr(resource, "owner_principal_id", None))

    def record(
        self,
        result: str,
        *,
        resource: Any = None,
        related_targets: Sequence[Any] = (),
        status_code: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Write the outcome without affecting the business response.

        ``extra`` carries a few bounded scalar facts an action is about (a
        tool name, a target count); callers never put request bodies or
        credentials in it.
        """
        if self._recorded:
            return
        self._recorded = True
        try:
            user = getattr(self._ctx, "user", None)
            actor_kind = getattr(user, "kind", None)
            actor_tenant_id = getattr(self._ctx, "current_principal_id", None)
            event = {
                "event": "management_audit",
                "action": self._action,
                "actor_id": getattr(user, "id", None),
                "actor_kind": (
                    actor_kind.value if isinstance(actor_kind, PrincipalType) else None
                ),
                "actor_tenant_id": actor_tenant_id,
                "tenant_id": self._tenant_id,
                "resource_id": getattr(resource, "id", self._resource_id),
                "result": result,
                "config": _config_summary(resource),
            }
            if status_code is not None:
                event["status_code"] = status_code
            for key, value in (extra or {}).items():
                if type(value) in (int, bool) or (
                    isinstance(value, str) and len(value) <= 128
                ):
                    event[key] = value
            if self._target_revision is not None:
                event["target_revision"] = self._target_revision
            if related_targets:
                event["target_count"] = len(related_targets)
                event["target_ids"] = [target.id for target in related_targets[:20]]
            if self._request is not None:
                api_key = getattr(
                    getattr(self._request, "state", None), "api_key", None
                )
                key_id = getattr(api_key, "id", None)
                if type(key_id) is int:
                    event["api_key_id"] = key_id
                source = self._request.headers.get("X-GPUStack-Source")
                correlation_id = self._request.headers.get("X-GPUStack-Correlation-Id")
                if source in _CLIENT_SOURCES:
                    event["client_source"] = source
                if correlation_id and _CORRELATION_ID.fullmatch(correlation_id):
                    event["client_correlation_id"] = correlation_id.lower()
            # LogQL filters use structured attributes, independent of the JSON message.
            model_id = (
                event["resource_id"]
                if self._action.startswith("model.")
                else event["config"].get("model_id")
            )
            logger.info(
                "%s",
                json.dumps(event, separators=(",", ":")),
                extra={
                    "model_id": model_id,
                    "cluster_id": event["config"].get("cluster_id"),
                    "owner_principal_id": self._tenant_id,
                },
            )
        except Exception:
            # An audit sink failure cannot undo an already completed mutation.
            with suppress(Exception):
                logger.warning(
                    "Failed to emit management audit event (action=%s)", self._action
                )
