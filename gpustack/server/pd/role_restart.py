"""Decide which roles of a bound PD group a saved change requires restarting."""

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Sequence, Set, Tuple

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import Model, ModelInstance, RoleNameEnum
from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
from gpustack.server.model_revisions import (
    execution_spec,
    latest_revision,
    model_revision_by_id,
)
from gpustack.server.pd.mode_catalog import pd_mode_for_model
from gpustack.server.pd.router_membership import membership_policy
from gpustack.server.pd.runtime import active_role_rollout, load_pd_execution_model

_PAIRED_ROLES = frozenset({RoleNameEnum.PREFILL.value, RoleNameEnum.DECODE.value})
RESTARTABLE_ROLES = _PAIRED_ROLES | {RoleNameEnum.ROUTER.value}
"""Prefill and decode replace their members through the router's membership
API; the router is a proxy that holds no weights."""


@dataclass(frozen=True)
class RestartScope:
    """What has to restart for the running group to match the saved revision."""

    roles: FrozenSet[str] = frozenset()
    """Roles whose own settings changed and can be replaced on their own."""
    reason: Optional[str] = None
    """Why the whole group has to restart instead, when it does."""

    @property
    def full(self) -> bool:
        return self.reason is not None

    @property
    def stale(self) -> bool:
        return self.full or bool(self.roles)


def _whole(reason: str) -> RestartScope:
    return RestartScope(reason=reason)


def _shared_settings(revision: ModelRevision) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Everything a revision launches from that no single role owns."""
    spec = execution_spec(revision.spec)
    spec.pop("roles", None)
    plan = {key: value for key, value in revision.plan.items() if key != "roles"}
    return spec, plan


def _role_settings(revision: ModelRevision) -> Dict[str, Tuple[Any, Any]]:
    """Each role's saved overrides and resolved launch inputs."""
    saved = {
        role["name"]: role for role in execution_spec(revision.spec).get("roles") or []
    }
    resolved = revision.plan.get("roles") or {}
    return {name: (saved.get(name), resolved.get(name)) for name in {*saved, *resolved}}


def classify_restart(
    running: Dict[str, ModelRevision], head: ModelRevision, latest: ModelRevision
) -> RestartScope:
    """Compare what each role runs with the saved revision.

    Prefill and decode are validated as a pair when a revision is saved. A
    change to one of them meets the other side unchanged, which both the
    running and the saved revision vouch for. A change to both would pair a
    new prefill with an old decode, which nothing has checked.

    Args:
        running: The revision each role's members are bound to.
        head: The newest running revision, for roles without members.
        latest: The saved revision.

    Returns:
        The roles to restart, or the reason the whole group must.
    """
    if _shared_settings(head) != _shared_settings(latest):
        return _whole("Settings shared by every role changed.")
    saved = _role_settings(latest)
    if set(_role_settings(head)) != set(saved):
        return _whole("The deployment's roles changed.")
    changed = {
        name
        for name, settings in saved.items()
        if _role_settings(running.get(name, head)).get(name) != settings
    }
    unsupported = sorted(changed - RESTARTABLE_ROLES)
    if unsupported:
        return _whole(
            f"The {', '.join(unsupported)} role cannot be restarted on its own."
        )
    if _PAIRED_ROLES <= changed:
        return _whole(
            "Prefill and decode changed together, and a new member of one "
            "would pair with a running member of the other."
        )
    return RestartScope(roles=frozenset(changed))


async def independent_restart_reason(
    session: AsyncSession, model: Model, revision_ids: Sequence[int], roles: Set[str]
) -> Optional[str]:
    """Why `roles` cannot be replaced inside the running group.

    Motor pairs its router only with engines and a conductor bound to the
    router's own revision, so a role on a newer revision would find no peers.
    A router that reads its members only at startup would itself be replaced
    for every prefill or decode member that changes.
    """
    for revision_id in dict.fromkeys(revision_ids):
        try:
            runtime = await load_pd_execution_model(session, model, revision_id)
        except ConflictException as exc:
            return exc.message
        mode = pd_mode_for_model(runtime)
        if mode is not None and mode.router and mode.router.adapter == "motor_v1":
            return (
                "Motor pairs its router with members of the same revision, so "
                "its roles cannot be replaced on their own."
            )
        if roles & _PAIRED_ROLES and (
            runtime.disaggregation is None
            or membership_policy(runtime) != PDRouterMembershipUpdateEnum.DYNAMIC
        ):
            return (
                "The router does not update its members while running, so "
                "prefill and decode cannot be replaced on their own."
            )
    return None


async def bound_restart_scope(
    session: AsyncSession,
    model: Model,
    members: Sequence[ModelInstance],
    *,
    latest: Optional[ModelRevision] = None,
) -> Optional[RestartScope]:
    """Compare the members' bound revisions with the latest saved one.

    Args:
        session: The current read or reconciliation session.
        model: The deployment that owns the members.
        members: The deployment's live members.
        latest: The saved revision, when the caller already holds it.

    Returns:
        The restart the saved revision requires, or None when no member is
        bound to a revision.
    """
    bound = {getattr(member, "pd_revision_id", None) for member in members}
    if not bound or bound == {None}:
        return None
    if latest is None:
        latest = await latest_revision(session, model.id, for_update=False)
    if latest is None or latest.plan is None:
        return _whole("The saved PD plan is unavailable.")
    if None in bound:
        return _whole("Some members are not bound to a saved revision.")

    rollout = active_role_rollout(model)
    state = model.pd_revision_state
    recorded = (
        state.role_revisions
        if state is not None and state.target_revision_id is None
        else {}
    )
    if len(bound) != 1 and not (recorded or rollout):
        # Only a role restart puts the roles of one execution on different
        # revisions. Anything else is two executions seen side by side.
        return _whole("Members are bound to different revisions.")
    by_role: Dict[str, set] = {}
    for member in members:
        by_role.setdefault(member.role, set()).add(member.pd_revision_id)
    # A role between members is recreated on the revision recorded for it.
    for role, revision_id in recorded.items():
        by_role.setdefault(role, {revision_id})
    if rollout is not None:
        # Members of a role under restart are on their way to this revision.
        by_role.update({role: {rollout.revision_id} for role in rollout.roles})
    if any(len(revisions) != 1 for revisions in by_role.values()):
        return _whole("Members of one role are bound to different revisions.")
    bindings = {role: next(iter(revisions)) for role, revisions in by_role.items()}
    if set(bindings.values()) == {latest.id}:
        return RestartScope()

    revisions = {latest.id: latest}
    for revision_id in set(bindings.values()) - {latest.id}:
        revision = await model_revision_by_id(session, model.id, revision_id)
        if revision is None or revision.plan is None:
            return _whole("A running PD plan is unavailable.")
        revisions[revision_id] = revision
    head_id = max(bindings.values())
    scope = classify_restart(
        {role: revisions[revision_id] for role, revision_id in bindings.items()},
        revisions[head_id],
        latest,
    )
    if scope.roles:
        reason = await independent_restart_reason(
            session, model, [head_id, latest.id], set(scope.roles)
        )
        if reason is not None:
            return _whole(reason)
    return scope
