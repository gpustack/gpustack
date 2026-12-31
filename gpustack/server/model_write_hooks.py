"""Dispatch of the plugin hooks that admit model writes and enrich model reads.

Autoscaling policies are stored in a core column, but only a plugin gives them
a meaning. The core therefore has to refuse them itself while no plugin says
that it does: a column a client could fill anyway would sit there as
configuration nobody validated and nothing enforces.
"""

import asyncio
import inspect
import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import Request, status
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import HTTPException, InternalServerErrorException
from gpustack.api.tenant import TenantContext
from gpustack.extension import (
    AUTOSCALING,
    RESOURCE_POOLS,
    Plugin,
    PluginContext,
    plugin_needs_instantiation,
    provided_capabilities,
)
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ModelPublic,
    ModelSpecBase,
    ModelUpdate,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

FEATURE_NOT_AVAILABLE = "FEATURE_NOT_AVAILABLE"
ENRICH_MODELS_TIMEOUT_SECONDS = 10


def _plugin_contexts(request: Optional[Request]) -> Dict[str, PluginContext]:
    state = getattr(getattr(request, "app", None), "state", None)
    contexts = getattr(state, "plugin_contexts", None)
    return contexts if isinstance(contexts, dict) else {}


def _is_provided(request: Optional[Request], capability: str) -> bool:
    return any(
        capability in provided_capabilities(ctx.plugin_cls)
        for ctx in _plugin_contexts(request).values()
    )


def _overrides(
    request: Optional[Request], hook_name: str
) -> Iterator[Tuple[str, PluginContext, Any]]:
    """Static plugins overriding ``hook_name``, in entry-point order."""
    default = getattr(Plugin, hook_name).__func__
    for name, ctx in _plugin_contexts(request).items():
        if ctx.plugin_cls is None or plugin_needs_instantiation(ctx.plugin_cls):
            continue
        hook = getattr(ctx.plugin_cls, hook_name)
        if getattr(hook, "__func__", None) is not default:
            yield name, ctx, hook


def require_autoscaling_available(
    request: Optional[Request],
    model_in: ModelSpecBase,
    stored: Optional[Model] = None,
) -> None:
    """Refuse a non-null ``autoscaling_policy`` or ``resource_pool_id`` where
    nothing provides it.

    Fails closed: a caller that cannot show the plugin registry is treated as
    having no plugin. ``null`` always passes, since whole-object updates echo
    the field back, and so does a write that does not submit the field.

    Args:
        request: The request, which leads to the plugin registry.
        model_in: The submitted deployment.
        stored: The row a plain edit applies to. Repeating its policy passes,
            so a deployment configured while the plugin was installed stays
            editable. Leave it out where a policy must never arrive from
            elsewhere, as in an import or a rollback.

    Raises:
        HTTPException: 403 ``FEATURE_NOT_AVAILABLE``.
    """
    _require_pools_available(request, model_in, stored)
    if (
        "autoscaling_policy" not in model_in.model_fields_set
        or model_in.autoscaling_policy is None
    ):
        return
    if _is_provided(request, AUTOSCALING):
        return
    if stored is not None and model_in.autoscaling_policy == stored.autoscaling_policy:
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        reason=FEATURE_NOT_AVAILABLE,
        message="Autoscaling is not available in this installation. "
        "Remove autoscaling_policy or set it to null.",
    )


def _require_pools_available(
    request: Optional[Request], model_in: ModelSpecBase, stored: Optional[Model]
) -> None:
    """Refuse a non-null ``resource_pool_id`` where nothing keeps pools.

    Follows the same rules as the policy: without the plugin the deployment
    would point at GPUs nobody sets aside for it.
    """
    if (
        "resource_pool_id" not in model_in.model_fields_set
        or model_in.resource_pool_id is None
        or _is_provided(request, RESOURCE_POOLS)
        or (stored is not None and model_in.resource_pool_id == stored.resource_pool_id)
    ):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        reason=FEATURE_NOT_AVAILABLE,
        message="Resource pools are not available in this installation. "
        "Remove resource_pool_id or set it to null.",
    )


def _is_scaling(policy: Optional[AutoscalingPolicy]) -> bool:
    return (
        policy is not None
        and policy.enabled
        and not policy.paused
        and not policy.dry_run
    )


def keep_autoscaled_replicas(
    request: Optional[Request],
    model_in: ModelUpdate,
    stored: Model,
) -> None:
    """Drop the replica counts from an edit of an autoscaled deployment.

    Every save submits the whole object, so it carries the count the form was
    opened with. Applying that would undo whatever autoscaling decided since.
    An edit that pauses autoscaling keeps the current count too, also a count of
    zero: a pause means that the deployment stays as it is. So does an edit after
    which decisions are only recorded, and ``paused`` below means either.

    The count still applies when the edit turns autoscaling off, when it stops
    the deployment, when it starts it from zero without pausing it, and where
    nothing is installed that would scale it. It also applies once autoscaling
    is paused, and with the edit that ends the pause: nobody else moves the count
    then, so an operator has to be able to. In a PD deployment the same goes for
    the count of each role that has a role policy; the other roles are the
    operator's to set.

    Args:
        request: The request, which leads to the plugin registry.
        model_in: The submitted edit, changed in place.
        stored: The locked row it applies to.
    """
    current = stored.autoscaling_policy
    submitted = (
        model_in.autoscaling_policy
        if "autoscaling_policy" in model_in.model_fields_set
        else current
    )
    if not _is_provided(request, AUTOSCALING):
        return
    if not _is_scaling(current) or submitted is None or not submitted.enabled:
        return
    submits_count = "replicas" in model_in.model_fields_set
    stops = submits_count and model_in.replicas == 0
    starts = stored.replicas == 0 and _is_scaling(submitted)
    if stops or starts:
        return
    if submits_count:
        model_in.model_fields_set.discard("replicas")
        object.__setattr__(model_in, "replicas", stored.replicas)
    _keep_role_replicas(model_in, stored, submitted)


def _keep_role_replicas(
    model_in: ModelUpdate, stored: Model, submitted: AutoscalingPolicy
) -> None:
    """Replace the submitted count of every autoscaled role by the stored one.

    Args:
        model_in: The submitted edit, changed in place.
        stored: The locked row it applies to.
        submitted: The policy after the edit. A role it no longer covers goes
            back to the submitted count.
    """
    if "roles" not in model_in.model_fields_set or not model_in.roles:
        return
    scaled = set(stored.autoscaling_policy.role_policies or {})
    scaled &= set(submitted.role_policies or {})
    counts = {
        role.name: role.replicas for role in stored.roles or [] if role.name in scaled
    }
    roles = [
        role.model_copy(update={"replicas": counts.get(role.name, role.replicas)})
        for role in model_in.roles
    ]
    object.__setattr__(model_in, "roles", roles)


async def prepare_model_update(
    request: Optional[Request],
    ctx: TenantContext,
    model_id: int,
    model_in: ModelUpdate,
) -> None:
    """Run every ``Plugin.prepare_model_update``, before the row is locked.

    Left out for Workers, whose writes never reach ``validate_model_write``.
    """
    if getattr(getattr(ctx, "user", None), "kind", None) == PrincipalType.SYSTEM:
        return
    for name, plugin, hook in _overrides(request, "prepare_model_update"):
        try:
            await hook(plugin, request, model_id, model_in.model_copy(deep=True))
        except Exception:
            logger.exception("prepare_model_update hook of plugin %s crashed", name)


async def validate_model_write(
    request: Optional[Request],
    session: AsyncSession,
    model_in: ModelSpecBase,
    stored: Optional[Model],
    *,
    dry_run: bool = False,
) -> None:
    """Run the availability gate, then every ``Plugin.validate_model_write``.

    A hook rejects with an ``HTTPException``, which reaches the caller as
    raised. Any other exception refuses the write: an unchecked policy must not
    be stored because its validator crashed.
    """
    require_autoscaling_available(request, model_in, stored)
    for name, ctx, hook in _overrides(request, "validate_model_write"):
        told = {"dry_run": True} if dry_run and _accepts_kwarg(hook, "dry_run") else {}
        try:
            await hook(ctx, session, model_in, stored, **told)
        except HTTPException:
            raise
        except Exception:
            logger.exception("validate_model_write hook of plugin %s crashed", name)
            raise InternalServerErrorException(
                message="Model write validation failed"
            ) from None


def _accepts_kwarg(func: Any, name: str) -> bool:
    params = inspect.signature(func).parameters
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def enrich_models(
    request: Optional[Request],
    session: AsyncSession,
    models: List[ModelPublic],
    *,
    include_evaluations: bool = False,
) -> None:
    """Let plugins fill the derived, read-only fields of a model response.

    The fields are optional, so a failing hook leaves them unset rather than
    failing the read.
    """
    if not models:
        return
    for name, ctx, hook in _overrides(request, "enrich_models"):
        try:
            staged = [model.model_copy(deep=True) for model in models]
            told = (
                {"include_evaluations": include_evaluations}
                if _accepts_kwarg(hook, "include_evaluations")
                else {}
            )
            await asyncio.wait_for(
                hook(ctx, session, list(staged), **told), ENRICH_MODELS_TIMEOUT_SECONDS
            )
        except TimeoutError:
            logger.warning("enrich_models hook of plugin %s timed out", name)
        except Exception:
            logger.exception("enrich_models hook of plugin %s crashed", name)
        else:
            for model, enriched in zip(models, staged):
                model.__dict__.update(enriched.__dict__)
                model.model_fields_set.update(enriched.model_fields_set)
            continue

        # These are read-only hooks. A cancelled database statement can leave
        # their transaction unusable by the next hook.
        try:
            await session.rollback()
        except Exception:
            logger.exception("Cannot reset session after model enrichment failed")
            break


class _WatchedModels:
    """The models of watch events that plugins are about to enrich.

    Every watch gets each event, and begins with every deployment. Those that
    wait at the same time share a session and the plugins' queries, and one batch
    follows another, so that many open pages do not take all connections.
    """

    def __init__(self):
        self._waiting: List[ModelPublic] = []
        self._next: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    async def enrich(self, request: Request, model: ModelPublic) -> None:
        self._waiting.append(model)
        if self._next is None:
            self._next = asyncio.create_task(self._enrich_waiting(request))
        # Others wait for the same batch when one watch is closed.
        await asyncio.shield(self._next)

    async def _enrich_waiting(self, request: Request) -> None:
        async with self._lock:
            models, self._waiting, self._next = self._waiting, [], None
            # A plugin may go by the last of several copies of a deployment. The
            # time is in UTC, but only a row read from the database says so.
            try:
                models.sort(key=lambda model: model.updated_at.replace(tzinfo=None))
                async with async_session() as session:
                    await enrich_models(request, session, models)
            except Exception:
                # The fields are optional, and every open watch waits for this.
                logger.exception("Cannot fill the derived fields of watched models")


async def enrich_watched_model(request: Request, model: ModelPublic) -> None:
    """Let plugins fill the derived fields of a model that a watch event carries."""
    state = request.app.state
    if getattr(state, "watched_models", None) is None:
        state.watched_models = _WatchedModels()
    await state.watched_models.enrich(request, model)


def has_model_enrichment(request: Optional[Request]) -> bool:
    return any(True for _ in _overrides(request, "enrich_models"))
