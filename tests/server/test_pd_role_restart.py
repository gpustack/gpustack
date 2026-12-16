"""Which roles a saved change restarts.

A role restarts on its own only when nothing outside it changed and no
prefill would meet a decode that a saved revision never paired it with.
Everything else restarts the whole group, which is the answer that cannot
produce a mismatched pair.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import PDRevisionState, PDRoleRollout
from gpustack.server.pd import role_restart
from gpustack.server.pd.role_restart import bound_restart_scope, classify_restart

ROLES = ("prefill", "decode", "router")


def _revision(id, *, shared=None, plan_shared=None, roles=ROLES, **role_args):
    return ModelRevision(
        id=id,
        model_id=1,
        revision=id,
        spec={
            "env": shared,
            "replicas": id,
            "roles": [
                {
                    "name": name,
                    "replicas": id,
                    "backend_parameters": role_args.get(name),
                }
                for name in roles
                if name != "kv-conductor"
            ],
        },
        plan={
            "mode": "vllm-nixl",
            "features": plan_shared or [],
            "roles": {name: {"env": {"A": role_args.get(name)}} for name in roles},
        },
    )


@pytest.mark.parametrize(
    "latest,roles,whole",
    [
        (_revision(2), set(), False),
        (_revision(2, router=["--policy"]), {"router"}, False),
        (_revision(2, prefill=["--tp"]), {"prefill"}, False),
        (
            _revision(2, decode=["--tp"], router=["--policy"]),
            {"decode", "router"},
            False,
        ),
        (_revision(2, prefill=["--tp"], decode=["--tp"]), set(), True),
        (_revision(2, shared={"A": "1"}), set(), True),
        (_revision(2, plan_shared=["kv_event_routing"]), set(), True),
        (_revision(2, roles=("prefill", "decode")), set(), True),
        (
            _revision(2, roles=(*ROLES, "kv-conductor"), **{"kv-conductor": ["--x"]}),
            set(),
            True,
        ),
    ],
)
def test_a_change_restarts_only_the_roles_that_own_it(latest, roles, whole):
    conductor = ("kv-conductor",) if "kv-conductor" in latest.plan["roles"] else ()
    running = _revision(1, roles=(*ROLES, *conductor))
    scope = classify_restart({}, running, latest)
    assert (scope.roles, scope.full) == (frozenset(roles), whole)
    assert scope.stale is bool(roles or whole)


def test_each_role_is_compared_with_the_revision_it_runs():
    """After a router restart the router runs the newer revision. A later
    prefill change is then the only difference, though the prefill and the
    router are bound to different revisions."""
    first, second = _revision(1), _revision(2, router=["--policy"])
    latest = _revision(3, router=["--policy"], prefill=["--tp"])
    running = {"prefill": first, "decode": first, "router": second}
    assert classify_restart(running, second, latest).roles == {"prefill"}


def _member(id, role, revision, group="1-run", draining=None):
    return SimpleNamespace(
        id=id,
        role=role,
        pd_revision_id=revision,
        group_id=group,
        draining_since=draining,
    )


async def _scope(monkeypatch, state, members, revisions, *, dynamic=True):
    model = SimpleNamespace(id=1, pd_revision_state=state)
    by_id = {revision.id: revision for revision in revisions}
    monkeypatch.setattr(
        role_restart,
        "model_revision_by_id",
        AsyncMock(side_effect=lambda _s, _m, id: by_id.get(id)),
    )
    monkeypatch.setattr(
        role_restart,
        "independent_restart_reason",
        AsyncMock(return_value=None if dynamic else "static"),
    )
    return await bound_restart_scope(
        None, model, members, latest=max(revisions, key=lambda r: r.id)
    )


@pytest.mark.asyncio
async def test_unbound_members_have_no_scope(monkeypatch):
    state = PDRevisionState(running_revision_id=1, execution_id="run")
    assert await _scope(monkeypatch, state, [], [_revision(1)]) is None
    members = [_member(1, "prefill", None)]
    assert await _scope(monkeypatch, state, members, [_revision(1)]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [True, False])
async def test_prefill_restarts_alone_only_behind_a_dynamic_router(
    monkeypatch, dynamic
):
    state = PDRevisionState(running_revision_id=1, execution_id="run")
    members = [_member(i, role, 1) for i, role in enumerate(ROLES)]
    scope = await _scope(
        monkeypatch,
        state,
        members,
        [_revision(1), _revision(2, prefill=["--tp"])],
        dynamic=dynamic,
    )
    assert scope.full is not dynamic
    assert scope.roles == ({"prefill"} if dynamic else set())


@pytest.mark.asyncio
async def test_a_role_under_restart_counts_as_its_target_revision(monkeypatch):
    """Members still waiting to be replaced do not mark the group stale."""
    state = PDRevisionState(
        running_revision_id=1,
        execution_id="run",
        rollout=PDRoleRollout(roles=["router"], revision_id=2, instance_ids=[2]),
    )
    members = [_member(i, role, 1) for i, role in enumerate(ROLES)]
    revisions = [_revision(1), _revision(2, router=["--policy"])]
    assert (await _scope(monkeypatch, state, members, revisions)).stale is False
    state.rollout = None
    assert (await _scope(monkeypatch, state, members, revisions)).roles == {"router"}


@pytest.mark.asyncio
async def test_one_role_on_two_revisions_restarts_the_group(monkeypatch):
    state = PDRevisionState(running_revision_id=2, execution_id="run")
    members = [_member(1, "prefill", 1), _member(2, "prefill", 2)]
    revisions = [_revision(1), _revision(2)]
    assert (await _scope(monkeypatch, state, members, revisions)).full is True


@pytest.mark.asyncio
async def test_a_restarted_role_without_members_keeps_its_revision(monkeypatch):
    """The router is recreated on the revision recorded for it, so its absence
    does not read as a pending router change."""
    state = PDRevisionState(
        running_revision_id=2,
        execution_id="run",
        role_revisions={"prefill": 1, "decode": 1, "router": 2},
    )
    members = [_member(1, "prefill", 1), _member(2, "decode", 1)]
    revisions = [_revision(1), _revision(2, router=["--policy"])]
    assert (await _scope(monkeypatch, state, members, revisions)).stale is False


@pytest.mark.asyncio
async def test_two_executions_side_by_side_restart_the_group(monkeypatch):
    """Without a recorded role restart, members on different revisions are an
    old group next to a new one, whichever roles each still has."""
    state = PDRevisionState(running_revision_id=2, execution_id="run")
    members = [_member(1, "router", 1), _member(2, "prefill", 2)]
    revisions = [_revision(1), _revision(2, prefill=["--tp"])]
    assert (await _scope(monkeypatch, state, members, revisions)).full is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter,policy,roles,refused",
    [
        (None, "dynamic", {"prefill"}, False),
        (None, "restart", {"prefill"}, True),
        (None, "restart", {"router"}, False),
        # Motor pairs a router only with members bound to its own revision.
        ("motor_v1", "dynamic", {"router"}, True),
        ("motor_v1", "dynamic", {"decode"}, True),
    ],
)
async def test_roles_restart_alone_only_where_the_router_allows_it(
    monkeypatch, adapter, policy, roles, refused
):
    runtime = SimpleNamespace(disaggregation=object())
    mode = SimpleNamespace(router=SimpleNamespace(adapter=adapter))
    monkeypatch.setattr(
        role_restart, "load_pd_execution_model", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(role_restart, "pd_mode_for_model", lambda _: mode)
    monkeypatch.setattr(role_restart, "membership_policy", lambda _: policy)

    reason = await role_restart.independent_restart_reason(None, None, [1, 2], roles)

    assert (reason is not None) is refused
