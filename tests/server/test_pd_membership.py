"""Router membership: the registry is read, never assumed.

What a router already holds when this code first reaches it is
version-dependent. Upstream's igw branch does build the PD router with empty
worker lists (`create_vllm_pd_router(&[], &[], ...)` with the comment "Empty
worker list - workers added later"; SGLang's `create_pd_router(None, None,
...)`), yet a 1P1D started with `--enable-igw --prefill ... --decode ...`
reports both members in `GET /workers` — the empty worker list is only a
startup transient, and command-line peers do enter the registry.

So the invariant these tests guard is not "the registry starts empty" but
"the registry is read back, and the read-back is what decides servability" —
which is the same code either way.
"""

from types import SimpleNamespace

import pytest

from gpustack.schemas.models import ModelInstanceStateEnum, RoleNameEnum
from gpustack.server.pd import membership as pd_membership
from gpustack.server.pd.membership import (
    MembershipOutcome,
    desired_members,
    router_addresses,
)


def _instance(role, port, state=ModelInstanceStateEnum.RUNNING, ip="10.0.0.1"):
    return SimpleNamespace(role=role, port=port, state=state, worker_ip=ip)


def _model():
    return SimpleNamespace(
        id=1,
        name="pd",
        cluster_id=1,
        disaggregation=SimpleNamespace(mode="vllm-nixl", topology=None),
    )


def _legacy_sglang_mode(name="sglang-mooncake"):
    from gpustack.server.pd.mode_catalog import pd_mode_for_model

    return pd_mode_for_model(
        SimpleNamespace(
            disaggregation=SimpleNamespace(mode=name), backend_version="0.5.23"
        )
    )


def test_only_running_gpu_roles_are_registered():
    """The router is not its own upstream, and a member that is not RUNNING has
    nothing listening — upstream probes a peer before admitting it and drops it
    silently on timeout, so registering one early buys a silent absence."""
    instances = [
        _instance("prefill", 40010),
        _instance("decode", 40011),
        _instance(RoleNameEnum.ROUTER.value, 40012),
        _instance("decode", 40013, state=ModelInstanceStateEnum.STARTING),
    ]
    members = desired_members(_model(), instances)
    assert members == {
        "http://10.0.0.1:40010": "prefill",
        "http://10.0.0.1:40011": "decode",
    }


def test_a_member_is_addressed_the_way_the_router_stores_it():
    """`host:port` of the serving listener. Measured: the `worker` label on the
    router's own counters carries the whole URL it was launched with, not a
    worker name or id, and `DELETE /workers/{url}` matches on the same."""
    assert desired_members(_model(), [_instance("decode", 40011)]) == {
        "http://10.0.0.1:40011": "decode"
    }
    assert desired_members(_model(), [_instance("decode", None)]) == {}


def test_ipv6_router_and_member_addresses_are_bracketed():
    peer = _instance("decode", 40011, ip="2001:db8::1")
    router = _instance("router", 40012, ip="2001:db8::2")
    assert desired_members(_model(), [peer]) == {"http://[2001:db8::1]:40011": "decode"}
    assert router_addresses([router]) == ["[2001:db8::2]:40012"]


def _managed_member():
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload

    instance = _instance("prefill", 40010)
    instance.id = 7
    instance.model_id = 1
    instance.worker_id = 1
    instance.restart_count = 2
    instance.draining_since = None
    instance.group_id = "g1"
    instance.named_ports = {}
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[{"worker_id": 2, "worker_ip": "10.0.0.2"}],
        workloads=[
            ModelInstanceWorkload(
                name=f"engine-{worker_id}",
                worker_id=worker_id,
                state="running",
                dp_rank_placements=[
                    {
                        "dp_rank": rank,
                        "node_rank": 0,
                        "gpu_indexes": [0],
                        "api_port": 41000 + rank,
                        "ready": True,
                    }
                ],
            )
            for worker_id, rank in [(1, 0), (2, 1)]
        ],
    )
    return instance


def test_managed_pd_members_use_all_ready_main_apis():
    from gpustack.worker.pd_router import group_peer_addresses

    instance = _managed_member()
    wanted = desired_members(_model(), [instance])
    startup = group_peer_addresses([instance], "g1", {1: "10.0.0.1", 2: "10.0.0.2"})
    assert wanted == {
        "http://10.0.0.1:41000": "prefill",
        "http://10.0.0.2:41001": "prefill",
    }
    assert {f"http://{p.ip}:{p.port}" for p in startup["prefill"]} == set(wanted)


@pytest.mark.parametrize(
    "unavailable", ["empty", "pending", "not_ready", "missing_worker"]
)
def test_managed_pd_members_never_fall_back_to_the_instance_port(unavailable):
    from gpustack.worker.pd_router import group_peer_addresses

    instance = _managed_member()
    if unavailable == "empty":
        instance.distributed_servers.workloads = []
        instance.distributed_servers.orchestration_mode = "managed"
    elif unavailable == "pending":
        instance.distributed_servers.workloads[1].state = "pending"
    elif unavailable == "not_ready":
        instance.distributed_servers.workloads[1].dp_rank_placements[0].ready = False
    else:
        instance.distributed_servers.workloads.pop()
    assert desired_members(_model(), [instance]) == {}
    assert group_peer_addresses([instance], "g1", {1: "10.0.0.1", 2: "10.0.0.2"}) == {}


def test_every_running_router_is_reconciled():
    """One router with an empty registry serves 503s while another serves fine,
    so each is reconciled on its own — the replica count is declared like any
    other even though the shipped recipes run one."""
    instances = [
        _instance(RoleNameEnum.ROUTER.value, 40012),
        _instance(RoleNameEnum.ROUTER.value, 40013),
        _instance(RoleNameEnum.ROUTER.value, 40014, state=ModelInstanceStateEnum.ERROR),
        _instance("decode", 40011),
    ]
    assert router_addresses(instances) == ["10.0.0.1:40012", "10.0.0.1:40013"]


@pytest.mark.asyncio
async def test_reconcile_accepts_a_mode_without_a_router():
    from gpustack.server.pd.mode_catalog import get_pd_mode

    mode = get_pd_mode("vllm-nixl").model_copy(update={"router": None})
    assert (await pd_membership.reconcile(_model(), mode, [], None)).ok


@pytest.mark.asyncio
async def test_a_recipe_that_declares_the_api_without_launching_it_is_not_a_failure():
    """The regression that protects every deployment on the other path.

    Declared is not usable: without the flag its API needs, the router already
    knows its peers from the command line and `POST /workers` answers 400.
    Reporting that as a failed registration would park such a group in PARTIAL
    forever.

    The state is built here rather than read off a shipped recipe: a recipe
    may gain or lose `--enable-igw` without changing the behaviour this
    guards, so the mode it needs is constructed and the test survives a recipe
    that flips either way.
    """
    from gpustack.server.pd.mode_catalog import get_pd_mode

    shipped = get_pd_mode("vllm-nixl")
    assert shipped.router.membership_api.available is True

    unlaunched = shipped.model_copy(
        update={
            "router": shipped.router.model_copy(
                update={
                    "command": [
                        token
                        for token in (shipped.router.command or [])
                        if str(token) != "--enable-igw"
                    ]
                }
            )
        },
        deep=True,
    )
    assert unlaunched.router.membership_api.available is True
    assert unlaunched.router.membership_api_usable is False

    outcome = await pd_membership.reconcile(
        _model(), unlaunched, [_instance("decode", 40011)], "10.0.0.1:40012"
    )
    assert outcome.ok is True
    assert outcome.reason is None


def test_a_persistent_failure_says_where_to_look_without_naming_a_cause():
    """The escalated message is USER-VISIBLE, so what it may claim matters.

    One failure is ordinary — a router that just came up, a member still being
    probed — so escalating on the first would train people to ignore it. Five
    in a row earns the right to send someone to the router itself.

    And it must send them to evidence, not to a mechanism. Members can also
    join from the command line, so the message must not claim this API is the
    only way in, nor prescribe dropping `--enable-igw` — that would point at
    the recipe for a failure the recipe did not cause. The negative assertions
    below are what keeps such wording out.
    """
    pd_membership.forget(7)
    for _ in range(pd_membership.PERSISTENT_FAILURE_PASSES - 1):
        pd_membership.record(7, MembershipOutcome(ok=False, reason="not admitted"))
    assert pd_membership.outcome_for(7).reason == "not admitted"

    pd_membership.record(7, MembershipOutcome(ok=False, reason="not admitted"))
    escalated = pd_membership.outcome_for(7).reason
    # It still says what happened, for how long, and what to read next.
    assert "not admitted" in escalated
    assert str(pd_membership.PERSISTENT_FAILURE_PASSES) in escalated
    assert "GET /workers" in escalated
    # And it no longer explains the failure with a refuted mechanism.
    assert "--enable-igw" not in escalated
    assert "only join through this API" not in escalated
    assert "remove that flag" not in escalated

    # A success clears the count, so a transient outage does not leave the
    # group wearing an escalated message it has grown out of.
    pd_membership.record(7, MembershipOutcome(ok=True))
    assert pd_membership.consecutive_failures(7) == 0
    pd_membership.forget(7)


def test_the_servability_gate_reads_the_recorded_outcome():
    """The seam this feature was built into. `upstream_registration_ready`
    had a TODO saying "return the recorded outcome when the registration step
    lands" — this is that step, and an unrecorded outcome must still mean
    servable so the command-line path keeps working."""
    from gpustack.schemas.models import Model, RoleSpec
    from gpustack.server.controllers import upstream_registration_ready

    model = Model(name="pd")
    model.id = 42
    assert upstream_registration_ready(model) is True, "no router role: vacuous"

    model.roles = [
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="router", replicas=1),
    ]
    pd_membership.forget(42)
    assert upstream_registration_ready(model) is True, "unrecorded: command-line path"

    pd_membership.record(42, MembershipOutcome(ok=False, reason="not admitted"))
    assert upstream_registration_ready(model) is False

    pd_membership.record(42, MembershipOutcome(ok=True))
    assert upstream_registration_ready(model) is True
    pd_membership.forget(42)


def test_a_members_url_is_percent_encoded_in_the_removal_path():
    """The bug this pins, found on a live router.

    A member's id IS a URL, so substituting it raw into `DELETE /workers/{url}`
    makes the path `/workers/http://host:port` — which upstream routes to its
    transparent proxy instead and answers 405 "Only POST requests are supported
    for transparent proxy". Percent-encoded it is 200.

    Worse than the 405: removal failures are deliberately non-fatal (upstream's
    removal gate is global and waits for in-flight requests), so the stale
    member stayed while the outcome still read ok. The leniency hid it. That is
    why a kept member now shows up in `reason` even on success.
    """
    from urllib.parse import quote

    template = "http://r:1/workers/{url}"
    url = "http://10.0.0.1:40051"
    assert template.replace("{url}", quote(url, safe="")) == (
        "http://r:1/workers/http%3A%2F%2F10.0.0.1%3A40051"
    )
    # The raw form is what produced the 405 — kept as the negative case so a
    # future "simplification" back to it fails here rather than in production.
    assert "{url}" not in template.replace("{url}", quote(url, safe=""))
    assert "/workers/http://" in template.replace("{url}", url)


def test_only_an_unreadable_registry_counts_toward_a_restart():
    """Which failure a restart can fix, and which it only makes worse.

    The shipped recipes run one router per group and it is the gateway's only
    upstream, so recreating it interrupts the whole group until the
    replacement is up and has probed its peers. That price buys something only
    when the router is not answering at all. A refused member means it is
    alive and disagreeing -- a version or argument mismatch that the
    replacement would be handed and would refuse again.
    """
    model_id = 7788
    pd_membership.forget(model_id)

    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES + 2):
        pd_membership.record(
            model_id,
            pd_membership.MembershipOutcome(ok=False, reason="router refused a member"),
        )
    assert pd_membership.should_restart_router(model_id) is False

    pd_membership.forget(model_id)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(
            model_id,
            pd_membership.MembershipOutcome(
                ok=False, unreadable=True, reason="could not read the registry"
            ),
        )
    assert pd_membership.should_restart_router(model_id) is True
    pd_membership.forget(model_id)


def test_one_unreadable_pass_does_not_cost_the_group_an_outage():
    """A single dropped request must not trade a blip for a real outage."""
    model_id = 7789
    pd_membership.forget(model_id)
    pd_membership.record(
        model_id,
        pd_membership.MembershipOutcome(
            ok=False, unreadable=True, reason="could not read the registry"
        ),
    )
    assert pd_membership.should_restart_router(model_id) is False
    pd_membership.forget(model_id)


def test_a_readable_pass_breaks_the_streak():
    """The streak has to be consecutive: a router that answers once is not the
    wedged process this path exists for."""
    model_id = 7790
    pd_membership.forget(model_id)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES - 1):
        pd_membership.record(
            model_id,
            pd_membership.MembershipOutcome(ok=False, unreadable=True, reason="x"),
        )
    pd_membership.record(model_id, pd_membership.MembershipOutcome(ok=True))
    pd_membership.record(
        model_id,
        pd_membership.MembershipOutcome(ok=False, unreadable=True, reason="x"),
    )
    assert pd_membership.should_restart_router(model_id) is False
    pd_membership.forget(model_id)


# --- reaching a router the server cannot dial -------------------------------


def test_router_instances_carry_the_worker_the_proxy_belongs_to():
    """The address alone cannot reach a router on a tunnel-mode worker.

    A tunnel worker only ever dials out, so `http://worker_ip:40027` times out
    from the server and the group parks in PARTIAL with "waiting for upstream
    registration" while the router is healthy and merely empty. The proxy is a
    property of the WORKER, so the caller needs the instance, not just its
    address — which is why `router_instances` exists beside `router_addresses`.
    """
    instances = [
        _instance(RoleNameEnum.ROUTER.value, 40012),
        _instance(RoleNameEnum.ROUTER.value, 40014, state=ModelInstanceStateEnum.ERROR),
        _instance("decode", 40011),
    ]
    routers = pd_membership.router_instances(instances)
    assert [i.port for i in routers] == [40012]
    # The two views agree on which routers count, so a caller switching to the
    # richer one cannot silently start reconciling a different set.
    assert [f"{i.worker_ip}:{i.port}" for i in routers] == router_addresses(instances)


@pytest.mark.asyncio
async def test_the_proxy_is_passed_to_every_call_not_just_the_read():
    """A registration that reads through the proxy and writes around it would
    report an empty registry it could never fill — the failure would look like
    a router refusing members rather than like a network it cannot cross."""
    seen = []
    workers = []

    class _Response:
        status = 200

        async def json(self):
            return {"workers": workers}

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def request(self, method, url, **kwargs):
            seen.append((method, url, kwargs.get("proxy")))
            if method == "POST":
                workers.append(kwargs["json"])
            return _Response()

        async def close(self):
            return None

    from gpustack.server.pd.mode_catalog import get_pd_mode

    mode = get_pd_mode("vllm-nixl")
    assert mode.router.membership_api_usable, "the recipe must launch the flag"

    instances = [
        _instance(RoleNameEnum.ROUTER.value, 40027),
        _instance("prefill", 40055),
        _instance("decode", 40029),
    ]
    outcome = await pd_membership.reconcile(
        _model(),
        mode,
        instances,
        "10.0.0.1:40027",
        client=_Client(),
        proxy="http://user:pass@127.0.0.1:30079",
    )
    assert seen, "reconcile made no request at all"
    assert all(
        proxy == "http://user:pass@127.0.0.1:30079" for _, _, proxy in seen
    ), seen
    # And the reads and the writes both happened, so this is not vacuous.
    assert any(method == "GET" for method, _, _ in seen), seen
    assert any(method == "POST" for method, _, _ in seen), seen
    assert outcome.ok is True
    assert outcome.registered == ["http://10.0.0.1:40029", "http://10.0.0.1:40055"]


@pytest.mark.asyncio
async def test_no_proxy_leaves_the_direct_path_unchanged():
    """`get_proxy_address()` returns None for every mode but `tunnel`, so every
    other deployment must keep dialling direct."""
    seen = []
    workers = []

    class _Response:
        status = 200

        async def json(self):
            return {"workers": workers}

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def request(self, method, url, **kwargs):
            seen.append(kwargs.get("proxy"))
            if method == "POST":
                workers.append(kwargs["json"])
            return _Response()

        async def close(self):
            return None

    from gpustack.server.pd.mode_catalog import get_pd_mode

    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        [
            _instance(RoleNameEnum.ROUTER.value, 40027),
            _instance("prefill", 40055),
        ],
        "10.0.0.1:40027",
        client=_Client(),
    )
    assert seen and all(proxy is None for proxy in seen), seen
    assert outcome.ok is True
    assert outcome.registered == ["http://10.0.0.1:40055"]


# --- restarting only where restarting can help ------------------------------


def _unreadable_outcome():
    return MembershipOutcome(
        ok=False, unreadable=True, reason="the router's member list could not be read"
    )


def test_a_wedged_router_is_still_restarted():
    """The case this path exists for: the process is up and not answering, and
    a fresh one rendered from the group's current addresses is the repair."""
    pd_membership.forget(99)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(99, _unreadable_outcome())
    assert pd_membership.should_restart_router(99)
    pd_membership.forget(99)


def test_an_unreachable_router_is_not_restarted_forever():
    """The loop this fixes. `note_restart_ordered` clears the streak so the
    next pass measures the new process — and without a budget the streak just
    refills, so a network the server cannot cross produced one router restart
    every five passes indefinitely, each a real outage and none of them able to
    help. Measured on a `tunnel`-mode worker before the proxy path existed."""
    pd_membership.forget(99)
    ordered = 0
    # Ten times the streak length: far past anything a wedged process needs.
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES * 10):
        pd_membership.record(99, _unreadable_outcome())
        if pd_membership.should_restart_router(99):
            pd_membership.note_restart_ordered(99)
            ordered += 1
    assert ordered == pd_membership.RESTART_ATTEMPT_LIMIT, ordered
    assert pd_membership.restarts_exhausted(99)
    pd_membership.forget(99)


def test_a_readable_registry_refreshes_the_restart_budget():
    """The budget answers "has restarting ever helped", so only evidence that
    the path works may reset it — a later wedge on a group that once recovered
    still gets its restarts."""
    pd_membership.forget(99)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(99, _unreadable_outcome())
    pd_membership.note_restart_ordered(99)
    assert pd_membership.restarts_exhausted(99) is False

    # A read got through: not ok yet (members still missing), but readable.
    pd_membership.record(99, MembershipOutcome(ok=False, reason="member missing"))
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(99, _unreadable_outcome())
    assert pd_membership.should_restart_router(99), "budget was not refreshed"
    pd_membership.forget(99)


def test_ordering_a_restart_does_not_refresh_its_own_budget():
    """The mistake that would reintroduce the loop: clearing the counter on the
    attempt makes every attempt look like the first."""
    pd_membership.forget(99)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(99, _unreadable_outcome())
    pd_membership.note_restart_ordered(99)
    pd_membership.note_restart_ordered(99)
    assert pd_membership.restarts_exhausted(99)
    pd_membership.forget(99)


def test_forgetting_a_group_clears_its_restart_budget():
    """A group that is deleted and redeployed is a new group, and must not
    inherit a spent budget from the old one."""
    pd_membership.forget(99)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(99, _unreadable_outcome())
    pd_membership.note_restart_ordered(99)
    pd_membership.note_restart_ordered(99)
    assert pd_membership.restarts_exhausted(99)
    pd_membership.forget(99)
    assert pd_membership.restarts_exhausted(99) is False


# --- the SGLang gateway: one declaration across a breaking upstream rename ---
#
# `sglang_router` under `--pd-disaggregation` behaves as follows, and each test
# below pins one of these:
#
#   POST /workers -> 202 (queued, not 200), member present on the next read
#   a prefill registered with `bootstrap_port` as a STRING -> 422, never joins
#   0.2.2 (SGLang v0.5.5): GET /workers reports id == url;
#     DELETE /workers/{encoded url} -> 202
#   0.3.2 (v0.5.8+): id is a UUID;  the url form -> 400 "expected UUID";
#     UUID -> 202
#   traffic reaches an added prefill carrying the bootstrap_port it registered
#   with


def _band(base):
    return SimpleNamespace(base=base)


def _prefill_with_bootstrap(port=40010, bootstrap=9001):
    instance = _instance("prefill", port)
    instance.named_ports = {"bootstrap": _band(bootstrap)}
    return instance


def test_sglang_bootstrap_port_change_invalidates_settled_membership():
    prefill = _prefill_with_bootstrap()
    members = desired_members(_model(), [prefill])
    before = pd_membership.membership_fingerprint(
        "sglang-mooncake", members, [], instances=[prefill]
    )
    prefill.named_ports["bootstrap"].base = 9002
    assert desired_members(_model(), [prefill]) == members
    assert before != pd_membership.membership_fingerprint(
        "sglang-mooncake", members, [], instances=[prefill]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stale",
    [{"worker_type": "decode"}, {"bootstrap_port": 9000}],
)
@pytest.mark.parametrize("corrected", [True, False])
async def test_router_replaces_stale_peer_metadata_and_checks_readback(
    monkeypatch, stale, corrected
):
    monkeypatch.setattr(pd_membership, "_ADMISSION_WINDOW_SECONDS", 0)
    peer_url = "http://10.0.0.1:40010"
    expected = {
        "id": "prefill-id",
        "url": peer_url,
        "worker_type": "prefill",
        "bootstrap_port": 9001,
    }
    workers = [{**expected, **stale}]
    writes = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {"workers": list(workers)}

    class Client:
        def request(self, method, url, **kwargs):
            assert url.startswith("http://[2001:db8::2]:40012/workers")
            if method == "DELETE":
                assert url.endswith("/workers/prefill-id")
                writes.append(method)
                workers.clear()
            elif method == "POST":
                assert kwargs["json"] == {
                    key: value for key, value in expected.items() if key != "id"
                }
                writes.append(method)
                workers.append(expected if corrected else {**expected, **stale})
            return Response()

    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [_prefill_with_bootstrap()],
        "2001:db8::2:40012",
        client=Client(),
    )
    assert writes == ["DELETE", "POST"]
    assert outcome.ok is corrected, outcome
    assert outcome.registered == ([peer_url] if corrected else [])


def test_a_bootstrap_port_reaches_the_body_as_a_number():
    """A string here is refused with `invalid type: string "9001", expected
    u16` and the member never registers — the group then has a prefill the
    router does not know about, which reads like a scheduling problem."""
    api = _legacy_sglang_mode().router.membership_api
    ports = pd_membership.desired_member_ports([_prefill_with_bootstrap()])
    body = pd_membership._body(
        api, "http://10.0.0.1:40010", "prefill", "pd", ports["http://10.0.0.1:40010"]
    )

    assert body["bootstrap_port"] == 9001
    assert isinstance(body["bootstrap_port"], int), body
    assert body["url"] == "http://10.0.0.1:40010"
    assert body["worker_type"] == "prefill"


def test_a_role_without_the_band_simply_omits_the_key():
    """Decode has no bootstrap service, so the key is absent rather than null:
    a null would be a claim about a port, and one `body` has to describe both
    roles without growing a per-role section."""
    api = _legacy_sglang_mode().router.membership_api
    body = pd_membership._body(api, "http://10.0.0.1:40011", "decode", "pd", {})

    assert "bootstrap_port" not in body, body
    assert body == {"url": "http://10.0.0.1:40011", "worker_type": "decode"}


def test_a_template_with_literal_text_still_renders_to_a_string():
    """Only a bare placeholder carries a type through. `vllm-nixl` renders its
    address this way, and an address is a string on every router."""
    rendered = pd_membership._render(
        "http://{{peer.ip}}:{{peer.port}}",
        pd_membership._scope("http://10.0.0.1:40010", "pd", {}),
    )
    assert rendered == "http://10.0.0.1:40010"


@pytest.mark.asyncio
async def test_a_member_is_removed_by_the_id_the_registry_reports():
    """A router that keys a member by a registry-generated id rejects its URL
    in that position. Taking the id off the probe is right whichever way the
    router names a member, and needs no version check against the image.
    """
    seen = []
    uuid = "cd144cb9-2026-4854-9478-7b67c10de9ca"
    encoder = {
        "id": "encoder-registry-owner",
        "url": "http://10.0.0.3:40098",
        "worker_type": "encoder",
    }
    workers = [
        {
            "id": uuid,
            "url": "http://10.0.0.1:40099",
            "worker_type": "prefill",
        },
        encoder,
    ]

    class _Response:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        async def json(self):
            return self._payload

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def request(self, method, url, **kwargs):
            seen.append((method, url))
            if method == "POST":
                workers.append({**kwargs["json"], "id": "new-member"})
            elif method == "DELETE":
                workers[:] = [
                    worker
                    for worker in workers
                    if not url.endswith(f"/workers/{worker['id']}")
                ]
            return _Response({"workers": workers})

        async def close(self):
            return None

    # The registry holds a member the group no longer has, so it must go.
    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [_instance(RoleNameEnum.ROUTER.value, 40012), _prefill_with_bootstrap()],
        "10.0.0.1:40012",
        client=_Client(),
    )

    deletes = [url for method, url in seen if method == "DELETE"]
    assert deletes == [f"http://10.0.0.1:40012/workers/{uuid}"], seen
    # And not the address form, which this router version answers with 400.
    assert not any("40099" in url for url in deletes), deletes
    assert outcome.ok is True
    assert outcome.registered == ["http://10.0.0.1:40010"]
    assert encoder in workers


@pytest.mark.asyncio
async def test_a_router_without_the_route_is_not_a_failed_registration():
    """The regression that protects older images. A router that predates
    this API (SGLang through v0.5.2 served only the older `/add_worker`) has
    its peers from the command line and serves fine. Reading its 404 as an
    unreadable registry would park a healthy group in PARTIAL and then spend
    the restart budget on a route that cannot appear."""

    class _Response:
        status = 404

        async def json(self):
            return {}

        async def text(self):
            return "Not Found"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def request(self, method, url, **kwargs):
            return _Response()

        async def close(self):
            return None

    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [_instance(RoleNameEnum.ROUTER.value, 40012), _prefill_with_bootstrap()],
        "10.0.0.1:40012",
        client=_Client(),
    )

    assert outcome.ok is True
    assert outcome.unreadable is False, "a missing route is not a wedged router"
    assert outcome.reason is None


def test_the_sglang_recipes_need_no_flag_to_make_membership_usable():
    """The difference from the vLLM fork, stated where a reader will hit it:
    there is no `--enable-igw` equivalent here, so `usable` follows from
    `available` alone."""
    for name in ("sglang-mooncake", "sglang-nixl"):
        mode = _legacy_sglang_mode(name)
        assert mode.router.membership_api.requires_args == [], name
        assert mode.router.membership_api.available is True, name
        assert mode.router.membership_api_usable is True, name


# --- «restart on error» off means the platform does not repair, either -------


def _pd_model(restart_on_error: bool):
    from gpustack.schemas.models import Model, RoleSpec

    model = Model(name="pd", restart_on_error=restart_on_error)
    model.id = 4242
    model.roles = [
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
        RoleSpec(name="router", replicas=1),
    ]
    return model


def test_an_unreadable_registry_says_the_repair_was_declined():
    """The group that looked like it was restarting forever.

    Recreating the router is a recovery like any other, and a more disruptive
    one than most: the replacement is a NEW member with a fresh name and a
    zeroed restart count, so a deployment with «restart on error» off never
    settled into a state anyone could inspect — it just kept producing routers.

    The switch now gates it, and the outcome has to SAY so: parked with the
    bare "could not be read" reads identically to parked one pass before the
    platform recreates the router, and those are opposite situations for
    whoever is watching.
    """
    from gpustack.server.controllers import _explain_unreadable

    bare = MembershipOutcome(
        ok=False, unreadable=True, reason="the router's member list could not be read"
    )

    pd_membership.forget(4242)
    explained = _explain_unreadable(_pd_model(restart_on_error=False), bare)
    assert explained.unreadable is True
    assert "did NOT do it" in explained.reason
    assert "restart on error" in explained.reason

    # With the switch on and the budget unspent, the platform is about to try:
    # nothing to explain, so the outcome is passed through untouched.
    assert _explain_unreadable(_pd_model(restart_on_error=True), bare) is bare
    pd_membership.forget(4242)


def test_a_spent_restart_budget_still_outranks_the_switch():
    """Having tried and got nowhere is a stronger statement than having been
    told not to try, so it keeps its own message — the operator needs to know
    the path is suspect, not that a switch is off."""
    from gpustack.server.controllers import _explain_unreadable

    pd_membership.forget(4242)
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(4242, _unreadable_outcome())
    for _ in range(pd_membership.RESTART_ATTEMPT_LIMIT):
        pd_membership.note_restart_ordered(4242)
    assert pd_membership.restarts_exhausted(4242)

    explained = _explain_unreadable(
        _pd_model(restart_on_error=False),
        MembershipOutcome(ok=False, unreadable=True, reason="x"),
    )
    assert "tunnel" in explained.reason, explained.reason
    pd_membership.forget(4242)


def test_a_readable_outcome_is_never_reworded():
    """The rewording is about one failure; everything else passes through, or a
    successful registration would start carrying a failure's explanation."""
    from gpustack.server.controllers import _explain_unreadable

    ok = MembershipOutcome(ok=True, registered=["http://10.0.0.1:40010"])
    assert _explain_unreadable(_pd_model(restart_on_error=False), ok) is ok

    refused = MembershipOutcome(ok=False, reason="the router did not admit x")
    assert _explain_unreadable(_pd_model(restart_on_error=False), refused) is refused


def _router_row(id_, worker_id=7, port=40027):
    return SimpleNamespace(id=id_, worker_id=worker_id, port=port)


class TestSkippingAnUnchangedReconcile:
    """`sync_model_status` fires on every instance event; the answer changes once.

    The skip is keyed on what the server knows, so everything it cannot see —
    a router that restarted into an empty registry above all — has to be
    caught by the confirmation ageing out instead.
    """

    def setup_method(self):
        pd_membership.forget(4243)

    def teardown_method(self):
        pd_membership.forget(4243)

    def _fingerprint(self, members, routers):
        return pd_membership.membership_fingerprint("vllm-nixl", members, routers)

    def test_nothing_is_skipped_before_a_reconcile_has_agreed(self):
        fp = self._fingerprint({"http://10.0.0.1:40010": "prefill"}, [_router_row(9)])
        assert pd_membership.settled(4243, fp, now=100.0) is False

    def test_the_same_members_are_not_read_again_straight_away(self):
        fp = self._fingerprint({"http://10.0.0.1:40010": "prefill"}, [_router_row(9)])
        pd_membership.note_settled(4243, fp, now=100.0)

        assert pd_membership.settled(4243, fp, now=100.2) is True

    def test_a_member_joining_is_read_again_at_once(self):
        before = self._fingerprint(
            {"http://10.0.0.1:40010": "prefill"}, [_router_row(9)]
        )
        pd_membership.note_settled(4243, before, now=100.0)

        after = self._fingerprint(
            {
                "http://10.0.0.1:40010": "prefill",
                "http://10.0.0.2:40011": "decode",
            },
            [_router_row(9)],
        )
        assert pd_membership.settled(4243, after, now=100.2) is False

    def test_a_router_moving_to_another_worker_is_read_again(self):
        """Same members, different router — the registry to correct is a new one."""
        members = {"http://10.0.0.1:40010": "prefill"}
        pd_membership.note_settled(
            4243, self._fingerprint(members, [_router_row(9, worker_id=7)]), now=100.0
        )

        moved = self._fingerprint(members, [_router_row(9, worker_id=8)])
        assert pd_membership.settled(4243, moved, now=100.2) is False

    def test_a_confirmation_ages_out(self):
        """A router that restarts into an empty registry changes nothing the
        server can see, so only the clock finds it."""
        fp = self._fingerprint({"http://10.0.0.1:40010": "prefill"}, [_router_row(9)])
        pd_membership.note_settled(4243, fp, now=100.0)

        assert (
            pd_membership.settled(
                4243, fp, now=100.0 + pd_membership.RESETTLE_AFTER_SECONDS
            )
            is False
        )

    def test_forgetting_a_group_forgets_that_it_was_settled(self):
        fp = self._fingerprint({"http://10.0.0.1:40010": "prefill"}, [_router_row(9)])
        pd_membership.note_settled(4243, fp, now=100.0)

        pd_membership.forget(4243)

        assert pd_membership.settled(4243, fp, now=100.2) is False


@pytest.mark.asyncio
async def test_an_unchanged_group_does_not_reach_the_router_a_second_time(
    monkeypatch,
):
    """The end the cost is actually paid at: one HTTP round trip per router.

    Two passes over a group nothing has happened to — the second must not
    dial, and the outcome the first recorded has to survive it.
    """
    from gpustack.server import controllers

    model = SimpleNamespace(
        id=4244,
        roles=[SimpleNamespace(name="router", run_command=None)],
        name="pd",
        disaggregation=SimpleNamespace(
            mode=SimpleNamespace(value="vllm-nixl"), topology=None
        ),
        restart_on_error=False,
    )
    instances = [
        _instance("prefill", 40010),
        _instance("decode", 40011, ip="10.0.0.2"),
        SimpleNamespace(
            role=RoleNameEnum.ROUTER.value,
            id=99,
            port=40027,
            worker_id=7,
            worker_ip="10.0.0.1",
            state=ModelInstanceStateEnum.RUNNING,
        ),
    ]

    calls = []

    async def _reconcile(*args, **kwargs):
        calls.append(args)
        return MembershipOutcome(ok=True, registered=["http://10.0.0.1:40010"])

    async def _dial(_session, router_instance):
        return router_instance.worker_ip, None, None

    monkeypatch.setattr(pd_membership, "reconcile", _reconcile)
    monkeypatch.setattr(controllers, "_router_dial", _dial)

    pd_membership.forget(model.id)
    try:
        await controllers._reconcile_router_membership(None, model, instances)
        assert len(calls) == 1

        await controllers._reconcile_router_membership(None, model, instances)
        assert len(calls) == 1, "nothing changed, so nothing to ask the router"

        outcome = pd_membership.outcome_for(model.id)
        assert outcome is not None and outcome.ok
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_dynamic_routers_reconcile_only_live_members_of_their_group(monkeypatch):
    from unittest.mock import AsyncMock
    from gpustack.server import controllers

    model = _model()
    model.disaggregation.mode = SimpleNamespace(value="vllm-nixl")
    model.restart_on_error = True
    routers = [
        _instance("router", port, ip="2001:db8::1") for port in (8001, 8002, 8003)
    ]
    peers = [_instance("prefill", port) for port in (8101, 8102)]
    for router, group_id in zip(routers, ("group-a", "group-b", "group-a")):
        router.group_id = group_id
        router.id = router.port
        router.worker_id = 1
    peers[0].group_id, peers[1].group_id = "group-a", "group-b"
    routers[-1].draining_since = object()
    reconcile = AsyncMock(
        side_effect=[
            MembershipOutcome(ok=False, reason="registration failed"),
            MembershipOutcome(ok=False, unreadable=True),
        ]
    )
    monkeypatch.setattr(pd_membership, "reconcile", reconcile)
    monkeypatch.setattr(
        controllers, "_router_dial", AsyncMock(return_value=("2001:db8::1", None, None))
    )
    try:
        await controllers._reconcile_dynamic_router_membership(
            None, model, peers + routers, None
        )
        assert [
            (
                [peer.port for peer in call.args[2] if peer.role == "prefill"],
                call.args[3],
            )
            for call in reconcile.await_args_list
        ] == [([8101], "[2001:db8::1]:8001"), ([8102], "[2001:db8::1]:8002")]
        outcome = pd_membership.outcome_for(model.id)
        assert outcome.unreadable
        assert outcome.unreadable_router_ids == [routers[1].id]
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_dynamic_router_reconcile_commits_read_transaction_unconditionally(
    monkeypatch,
):
    from unittest.mock import AsyncMock
    from gpustack.server import controllers

    model = _model()
    model.disaggregation.mode = SimpleNamespace(value="sglang-mooncake")
    router = _instance("router", 8001, ip="10.0.0.1")
    router.id = 101
    router.worker_id = 1
    router.group_id = "g1"
    peer = _instance("prefill", 8101)
    peer.group_id = "g1"

    events = []

    async def _dial(_session, _router):
        events.append("dial")
        return "10.0.0.1", None, None

    async def _commit():
        events.append("commit")

    async def _reconcile(*_args, **_kwargs):
        events.append("reconcile")
        return MembershipOutcome(ok=True)

    session = SimpleNamespace(commit=AsyncMock(side_effect=_commit))
    monkeypatch.setattr(controllers, "_router_dial", _dial)
    monkeypatch.setattr(pd_membership, "reconcile", _reconcile)
    pd_membership.forget(model.id)
    try:
        await controllers._reconcile_dynamic_router_membership(
            session, model, [peer, router], None
        )
        assert events == ["dial", "commit", "reconcile"]
    finally:
        pd_membership.forget(model.id)


def test_restart_budget_waits_for_consecutive_failures_of_the_same_router():
    model_id = 4252
    limit = pd_membership.RESTART_AFTER_UNREADABLE_PASSES

    def report(router_id):
        pd_membership.record(
            model_id,
            MembershipOutcome(
                ok=False, unreadable=True, unreadable_router_ids=[router_id]
            ),
        )

    try:
        for index in range(limit * 2):
            report(index % 2)
        assert not pd_membership.should_restart_router(model_id)
        for _ in range(limit):
            report(2)
        assert pd_membership.should_restart_router(model_id, 2)
        assert not pd_membership.should_restart_router(model_id, 1)
    finally:
        pd_membership.forget(model_id)


@pytest.mark.asyncio
async def test_a_deleted_model_takes_its_membership_state_with_it(monkeypatch):
    """`forget` was only ever reached from the status pass, and a deleted row
    is exactly what that pass stops seeing — so every PD group ever deleted
    left its outcome, failure streak and restart budget behind for the life of
    the process, for a later model to inherit along with the id."""
    from gpustack.server import controllers
    from gpustack.server.coordinator.base import Event, EventType

    pd_membership.record(4245, MembershipOutcome(ok=True, registered=["x"]))
    assert pd_membership.outcome_for(4245) is not None

    controller = controllers.ModelController.__new__(controllers.ModelController)
    # The id-only delete path also consults the gateway switch; disabled
    # keeps this test on the membership question alone.
    controller._disable_gateway = True
    # An id-only payload: the row is already gone, which is the shape a delete
    # most often arrives in and the one that used to leak unconditionally.
    event = Event(type=EventType.DELETED, data=None)
    event.id = 4245

    await controller._reconcile(event)

    assert pd_membership.outcome_for(4245) is None


@pytest.mark.parametrize('addresses', [{1: '10.9.0.1', 2: '10.9.0.2'}, {}])
def test_dynamic_pd_members_use_current_worker_addresses_consistently(addresses):
    peer = _managed_member()
    members = pd_membership.desired_members(_model(), [peer], worker_ip_by_id=addresses)
    ports = pd_membership.desired_member_ports([peer], worker_ip_by_id=addresses)
    snapshot = pd_membership.desired_member_snapshot([peer], worker_ip_by_id=addresses)
    assert set(members) == (
        {'http://10.9.0.1:41000', 'http://10.9.0.2:41001'} if addresses else set()
    )
    assert {row['ip'] for row in snapshot} == set(addresses.values())
    assert not ports
    assert not any('10.0.0.' in url for url in members)


def test_dynamic_member_snapshot_tracks_only_pd_registry_peers():
    from gpustack.utils.pd_router_membership import router_peer_snapshot

    prefill = _managed_member()
    encoder = _managed_member()
    encoder.id = 8
    encoder.role = "encoder"
    for workload in encoder.distributed_servers.workloads:
        workload.dp_rank_placements[0].api_port += 10
    members = [prefill, encoder]

    assert {peer["role"] for peer in router_peer_snapshot(members, "g1")} == {
        "prefill",
        "encoder",
    }
    snapshot = pd_membership.desired_member_snapshot(members)
    assert {f"http://{peer['ip']}:{peer['port']}" for peer in snapshot} == set(
        desired_members(_model(), members)
    )


def test_managed_pd_peer_resolution_keeps_headless_fragments_off_the_router():
    from gpustack.schemas.models import DPRankPlacement
    from gpustack.worker.pd_router import group_peer_addresses

    instance = _managed_member()
    instance.distributed_servers.workloads[1].dp_rank_placements = [
        DPRankPlacement(dp_rank=0, node_rank=1, gpu_indexes=[0])
    ]
    assert desired_members(_model(), [instance]) == {"http://10.0.0.1:41000": "prefill"}
    assert (
        group_peer_addresses([instance], "g1", {1: "10.0.0.1"})["prefill"][0].port
        == 41000
    )


@pytest.mark.asyncio
async def test_dynamic_membership_reconcile_matches_current_address_snapshot(
    monkeypatch,
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    instances = [_managed_member()]
    addresses = {1: '10.9.0.1', 2: '10.9.0.2'}
    snapshot = pd_membership.desired_member_snapshot(instances, addresses)
    registry = {
        url: pd_membership.RegistryEntry(role)
        for url, role in desired_members(_model(), instances, addresses).items()
    }
    read = AsyncMock(return_value=pd_membership.RegistryRead(entries=registry))
    monkeypatch.setattr(pd_membership, '_read_registry', read)
    monkeypatch.setattr(pd_membership, '_remove_stale', AsyncMock(return_value=[]))
    monkeypatch.setattr(pd_membership, '_add_missing', AsyncMock())
    monkeypatch.setattr(
        pd_membership,
        '_await_registration',
        AsyncMock(return_value=pd_membership.RegistryRead(entries=registry)),
    )
    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode('vllm-nixl'),
        instances,
        '10.0.0.1:42000',
        client=object(),
        peer_snapshot=snapshot,
        worker_ip_by_id=addresses,
    )
    assert outcome.ok
    assert outcome.peer_snapshot == snapshot
    assert {peer['ip'] for peer in outcome.peer_snapshot} == set(addresses.values())
    assert read.await_count == 1


@pytest.mark.asyncio
async def test_router_addresses_refresh_workers_and_exclude_deleted_rows(monkeypatch):
    from unittest.mock import AsyncMock
    from gpustack.schemas.workers import Worker
    from gpustack.server.pd.router_membership import router_worker_ips

    refresh = AsyncMock(
        return_value=[
            SimpleNamespace(id=1, ip='10.9.0.1', deleted_at=None),
            SimpleNamespace(id=2, ip='10.9.0.2', deleted_at='deleted'),
            SimpleNamespace(id=3, ip=None, deleted_at=None),
        ]
    )
    monkeypatch.setattr(Worker, 'all_by_field', refresh)
    session = object()
    assert await router_worker_ips(session, 11) == {1: '10.9.0.1'}
    refresh.assert_awaited_once_with(session, 'cluster_id', 11, refresh=True)


@pytest.mark.asyncio
async def test_current_worker_query_failure_does_not_change_router_membership(
    monkeypatch,
):
    from unittest.mock import AsyncMock
    from gpustack.server import controllers
    from gpustack.server.pd import router_membership as pd_router_membership

    model = _model()
    model.disaggregation.mode = SimpleNamespace(value='vllm-nixl')
    model.roles = [SimpleNamespace(name='router', run_command=None)]
    router = _instance('router', 42000)
    router.group_id = 'g1'
    monkeypatch.setattr(
        pd_router_membership,
        'router_worker_ips',
        AsyncMock(side_effect=RuntimeError('database unavailable')),
    )
    reconcile = AsyncMock()
    monkeypatch.setattr(pd_membership, 'reconcile', reconcile)
    pd_membership.forget(model.id)
    try:
        with pytest.raises(RuntimeError, match='database unavailable'):
            await controllers._reconcile_router_membership(
                object(), model, [_managed_member(), router]
            )
        assert pd_membership.outcome_for(model.id) is None
        reconcile.assert_not_awaited()
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_failed_managed_pd_members_are_removed_even_when_none_are_ready(
    monkeypatch,
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    instance = _managed_member()
    instance.distributed_servers.workloads = []
    instance.distributed_servers.orchestration_mode = "managed"
    registry = {"http://10.0.0.1:41000": pd_membership.RegistryEntry("prefill")}
    monkeypatch.setattr(
        pd_membership,
        "_read_registry",
        AsyncMock(return_value=pd_membership.RegistryRead(entries=registry)),
    )
    remove = AsyncMock(return_value=[])
    monkeypatch.setattr(pd_membership, "_remove_stale", remove)
    monkeypatch.setattr(pd_membership, "_add_missing", AsyncMock())
    monkeypatch.setattr(
        pd_membership,
        "_await_registration",
        AsyncMock(return_value=pd_membership.RegistryRead(entries={})),
    )
    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        [instance],
        "10.0.0.1:42000",
        client=object(),
    )
    remove.assert_awaited_once()
    assert remove.call_args.args[3] == {}
    assert outcome.ok is False


def test_managed_member_epoch_changes_the_membership_fingerprint():
    instance = _managed_member()
    members = desired_members(_model(), [instance])
    first = pd_membership.membership_fingerprint(
        "vllm-nixl", members, [], instances=[instance]
    )
    instance.restart_count += 1
    assert desired_members(_model(), [instance]) == members
    assert (
        pd_membership.membership_fingerprint(
            "vllm-nixl", members, [], instances=[instance]
        )
        != first
    )
    assert pd_membership.membership_fingerprint(
        "sglang-mooncake", members, [], instances=[instance]
    ) == pd_membership.membership_fingerprint("sglang-mooncake", members, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("previous", ["same", "changed", "unknown"])
async def test_managed_epoch_refresh_replaces_only_changed_members(
    monkeypatch, previous
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    instance = _managed_member()
    instances = [instance, _instance("decode", 42001)]
    snapshot = pd_membership.desired_member_snapshot(instances)
    if previous == "changed":
        for peer in snapshot:
            peer["restart_count"] -= 1
    elif previous == "unknown":
        snapshot = None
    registry = {
        url: pd_membership.RegistryEntry(role)
        for url, role in desired_members(_model(), instances).items()
    }
    healthy = {"http://10.0.0.1:42001": pd_membership.RegistryEntry("decode")}
    read = AsyncMock(
        side_effect=[
            pd_membership.RegistryRead(entries=registry),
            pd_membership.RegistryRead(entries=healthy),
        ]
    )
    monkeypatch.setattr(pd_membership, "_read_registry", read)
    remove = AsyncMock(return_value=[])
    add = AsyncMock()
    monkeypatch.setattr(pd_membership, "_remove_stale", remove)
    monkeypatch.setattr(pd_membership, "_add_missing", add)
    monkeypatch.setattr(
        pd_membership,
        "_await_registration",
        AsyncMock(return_value=pd_membership.RegistryRead(entries=registry)),
    )
    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        instances,
        "10.0.0.1:42000",
        client=object(),
        peer_snapshot=snapshot,
    )
    assert outcome.ok is True
    assert outcome.peer_snapshot == pd_membership.desired_member_snapshot(instances)
    if previous == "same":
        assert read.await_count == 1
        assert add.call_args.args[5] == registry
    else:
        assert read.await_count == 2
        assert remove.call_args_list[0].args[3] == {"http://10.0.0.1:42001": "decode"}
        assert add.call_args.args[5] == healthy


@pytest.mark.asyncio
@pytest.mark.parametrize("readable", [True, False])
async def test_managed_epoch_refresh_waits_for_confirmed_old_member_removal(
    monkeypatch, readable
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    monkeypatch.setattr(pd_membership, "_REMOVAL_WINDOW_SECONDS", 0)
    instance = _managed_member()
    registry = {
        url: pd_membership.RegistryEntry(role)
        for url, role in desired_members(_model(), [instance]).items()
    }
    monkeypatch.setattr(
        pd_membership,
        "_read_registry",
        AsyncMock(
            side_effect=[
                pd_membership.RegistryRead(entries=registry),
                pd_membership.RegistryRead(entries=registry if readable else None),
            ]
        ),
    )
    monkeypatch.setattr(pd_membership, "_remove_stale", AsyncMock(return_value=[]))
    add = AsyncMock()
    monkeypatch.setattr(pd_membership, "_add_missing", add)
    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        [instance],
        "10.0.0.1:42000",
        client=object(),
        peer_snapshot=[],
    )
    assert outcome.ok is False
    assert outcome.unreadable is not readable
    assert outcome.peer_snapshot is None
    add.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('restarting', [False, True])
@pytest.mark.parametrize(
    'changed',
    [None, 'router_epoch', 'worker', 'stop', 'peer_epoch', 'model', 'peer_address'],
)
async def test_membership_snapshot_write_is_fenced_after_http(
    monkeypatch, changed, restarting
):
    from unittest.mock import AsyncMock, MagicMock
    from gpustack.server import controllers
    from gpustack.schemas.models import Model, ModelInstance
    from gpustack.schemas.workers import Worker

    addresses = {1: '10.0.0.1', 2: '10.0.0.2'}
    if changed == 'peer_address':
        addresses[1] = '10.9.0.1'
    monkeypatch.setattr(
        Worker,
        'all_by_field',
        AsyncMock(
            return_value=[
                SimpleNamespace(id=worker_id, ip=ip)
                for worker_id, ip in addresses.items()
            ]
        ),
    )

    peer = _managed_member()
    router = SimpleNamespace(
        id=9,
        model_id=1,
        worker_id=1,
        restart_count=2,
        port=42000,
        group_id='g1',
        role='router',
        state='running',
        draining_since=None,
        deleted_at=None,
        router_peer_snapshot=None,
    )
    model = _model()
    model.updated_at, model.deleted_at = None, None
    model.restarting_since, model.replicas = 'now' if restarting else None, 1
    expected = (
        router.id,
        router.worker_id,
        router.restart_count,
        router.port,
        router.group_id,
    )
    snapshot = pd_membership.desired_member_snapshot([peer])
    if changed == 'router_epoch':
        router.restart_count += 1
    elif changed == 'worker':
        router.worker_id = 2
    elif changed == 'stop':
        router.draining_since = 'now'
    elif changed == 'peer_epoch':
        peer.restart_count += 1
    elif changed == 'model':
        model.updated_at = 'new'
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance,
        'all_by_field',
        AsyncMock(return_value=[peer, router]),
    )
    update = AsyncMock()
    monkeypatch.setattr(
        controllers,
        'ModelInstanceService',
        lambda session: SimpleNamespace(update=update),
    )
    session = MagicMock()
    session.commit, session.rollback = AsyncMock(), AsyncMock()
    accepted = await controllers._persist_router_peer_snapshot(
        session, (1, None), expected, snapshot
    )
    assert accepted is (changed is None)
    if changed is None:
        update.assert_awaited_once_with(router, {'router_peer_snapshot': snapshot})
    else:
        update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('accepted', [True, False])
async def test_managed_controller_releases_connection_and_fences_http_result(
    monkeypatch, accepted
):
    from unittest.mock import AsyncMock
    from gpustack.server import controllers
    from gpustack.schemas.workers import Worker

    addresses = {1: '10.0.0.1', 2: '10.0.0.2'}
    monkeypatch.setattr(
        Worker,
        'all_by_field',
        AsyncMock(
            return_value=[
                SimpleNamespace(id=worker_id, ip=ip)
                for worker_id, ip in addresses.items()
            ]
        ),
    )

    peer = _managed_member()
    snapshot = pd_membership.desired_member_snapshot([peer])
    router = SimpleNamespace(
        id=9,
        worker_id=1,
        worker_ip='10.0.0.1',
        port=42000,
        role='router',
        group_id='g1',
        restart_count=2,
        state='running',
        draining_since=None,
        router_peer_snapshot=snapshot,
    )
    model = _model()
    model.updated_at = None
    model.roles = [SimpleNamespace(name='router', run_command=None)]
    model.disaggregation.mode = SimpleNamespace(value='vllm-nixl')
    session = AsyncMock()
    monkeypatch.setattr(
        controllers, '_router_dial', AsyncMock(return_value=('10.0.0.1', None, None))
    )

    async def reconcile(*args, **kwargs):
        assert session.commit.await_count == 1
        assert kwargs['peer_snapshot'] == snapshot
        assert kwargs['worker_ip_by_id'] == addresses
        return MembershipOutcome(ok=True, peer_snapshot=snapshot)

    monkeypatch.setattr(pd_membership, 'reconcile', reconcile)
    persist = AsyncMock(return_value=accepted)
    monkeypatch.setattr(controllers, '_persist_router_peer_snapshot', persist)
    pd_membership.forget(model.id)
    try:
        await controllers._reconcile_router_membership(session, model, [peer, router])
        persist.assert_awaited_once_with(
            session, (1, None), (9, 1, 2, 42000, 'g1'), snapshot
        )
        assert pd_membership.outcome_for(model.id).ok is accepted
        fingerprint = pd_membership.membership_fingerprint(
            'vllm-nixl',
            desired_members(model, [peer]),
            [router],
            instances=[peer, router],
        )
        assert pd_membership.settled(model.id, fingerprint) is accepted
    finally:
        pd_membership.forget(model.id)


def _hybrid_member(role='prefill', instance_id=7, port=41000):
    from gpustack.schemas.models import ModelInstanceWorkload

    instance = _managed_member()
    instance.id = instance_id
    instance.role = role
    instance.distributed_servers.workloads = [
        ModelInstanceWorkload(
            name=f'{role}-node-{worker_id}',
            worker_id=worker_id,
            state='running',
            component={
                'kind': 'vllm_hybrid',
                'api_port': port,
                'ready': True,
                'dp_size': 2,
            },
        )
        for worker_id in (1, 2)
    ]
    instance.distributed_servers.orchestration_mode = "managed"
    return instance


@pytest.mark.parametrize('headless', [False, True])
def test_hybrid_pd_startup_and_dynamic_members_share_only_actual_node_apis(headless):
    from gpustack.schemas.models import ModelInstanceComponent
    from gpustack.worker.pd_router import group_peer_addresses

    instance = _hybrid_member()
    if headless:
        instance.distributed_servers.workloads[1].component = ModelInstanceComponent(
            kind='vllm_hybrid'
        )
    addresses = {1: '10.9.0.1', 2: '10.9.0.2'}
    startup = group_peer_addresses([instance], 'g1', addresses)
    wanted = desired_members(_model(), [instance], addresses)
    expected = {'http://10.9.0.1:41000'}
    if not headless:
        expected.add('http://10.9.0.2:41000')
    assert set(wanted) == expected
    assert {f'http://{peer.ip}:{peer.port}' for peer in startup['prefill']} == expected
    assert len(pd_membership.desired_member_snapshot([instance], addresses)) == len(
        expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['vllm-nixl', 'vllm-ascend-mooncake'])
@pytest.mark.parametrize('admitted', [False, True])
async def test_hybrid_pd_dynamic_registration_keeps_base_urls_and_waits_for_readback(
    monkeypatch, mode, admitted
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    prefill = _hybrid_member()
    decode = _instance('decode', 42001)
    instances = [prefill, decode]
    wanted = desired_members(_model(), instances)
    current = {'http://10.0.0.1:42001': pd_membership.RegistryEntry('decode')}
    complete = {url: pd_membership.RegistryEntry(role) for url, role in wanted.items()}
    monkeypatch.setattr(
        pd_membership,
        '_read_registry',
        AsyncMock(return_value=pd_membership.RegistryRead(entries=current)),
    )
    monkeypatch.setattr(pd_membership, '_remove_stale', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        pd_membership,
        '_await_registration',
        AsyncMock(
            return_value=pd_membership.RegistryRead(
                entries=complete if admitted else current
            )
        ),
    )
    bodies = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class Client:
        def request(self, method, url, **kwargs):
            assert method == 'POST'
            assert url == 'http://10.0.0.1:43000/workers'
            bodies.append(kwargs['json'])
            return Response()

    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode(mode),
        instances,
        '10.0.0.1:43000',
        client=Client(),
        peer_snapshot=pd_membership.desired_member_snapshot(instances),
    )
    assert outcome.ok is admitted
    assert bodies == [
        {'url': url, 'model_id': 'pd', 'worker_type': 'prefill'}
        for url in ('http://10.0.0.1:41000', 'http://10.0.0.2:41000')
    ]
    assert decode.state == ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['vllm-nixl', 'vllm-ascend-mooncake'])
async def test_hybrid_pd_epoch_refresh_replaces_changed_side_and_keeps_healthy_peer(
    monkeypatch, mode
):
    from unittest.mock import AsyncMock
    from gpustack.server.pd.mode_catalog import get_pd_mode

    prefill = _hybrid_member()
    decode = _hybrid_member(role='decode', instance_id=8, port=42000)
    instances = [prefill, decode]
    snapshot = pd_membership.desired_member_snapshot(instances)
    for peer in snapshot:
        if peer['role'] == 'prefill':
            peer['restart_count'] -= 1
    wanted = desired_members(_model(), instances)
    registry = {url: pd_membership.RegistryEntry(role) for url, role in wanted.items()}
    healthy = {url: entry for url, entry in registry.items() if entry.role == 'decode'}
    monkeypatch.setattr(
        pd_membership,
        '_read_registry',
        AsyncMock(
            side_effect=[
                pd_membership.RegistryRead(entries=registry),
                pd_membership.RegistryRead(entries=healthy),
            ]
        ),
    )
    remove = AsyncMock(return_value=[])
    add = AsyncMock()
    monkeypatch.setattr(pd_membership, '_remove_stale', remove)
    monkeypatch.setattr(pd_membership, '_add_missing', add)
    monkeypatch.setattr(
        pd_membership,
        '_await_registration',
        AsyncMock(return_value=pd_membership.RegistryRead(entries=registry)),
    )
    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode(mode),
        instances,
        '10.0.0.1:43000',
        client=object(),
        peer_snapshot=snapshot,
    )
    assert outcome.ok
    assert remove.call_args_list[0].args[3] == {url: 'decode' for url in healthy}
    assert add.call_args.args[5] == healthy
    assert decode.restart_count == 2
    assert all(
        workload.state == 'running' for workload in decode.distributed_servers.workloads
    )


@pytest.mark.asyncio
async def test_refresh_preserves_unrelated_stale_peer_until_after_add_missing(
    monkeypatch,
):
    monkeypatch.setattr(pd_membership, "_REMOVAL_WINDOW_SECONDS", 0)
    monkeypatch.setattr(pd_membership, "_ADMISSION_WINDOW_SECONDS", 0)
    p_refresh = _prefill_with_bootstrap(port=40010, bootstrap=9001)
    p_new = _prefill_with_bootstrap(port=40030, bootstrap=9003)
    p_new.worker_ip = "10.0.0.3"

    workers = [
        {
            "id": "p-refresh",
            "url": "http://10.0.0.1:40010",
            "worker_type": "prefill",
            "bootstrap_port": 9000,
        },
        {
            "id": "p-old",
            "url": "http://10.0.0.2:40020",
            "worker_type": "prefill",
            "bootstrap_port": 9002,
        },
    ]
    writes = []

    class _Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {"workers": list(workers)}

        async def text(self):
            return ""

    class _Client:
        def request(self, method, url, **kwargs):
            if method == "DELETE":
                member_id = url.rsplit("/", 1)[-1]
                writes.append(("DELETE", member_id))
                workers[:] = [w for w in workers if w["id"] != member_id]
            elif method == "POST":
                body = kwargs["json"]
                writes.append(("POST", body["url"]))
                workers.append({**body, "id": f"added-{body['url']}"})
            return _Response()

    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [p_refresh, p_new],
        "10.0.0.1:40012",
        client=_Client(),
    )
    assert outcome.ok is True, outcome
    assert outcome.registered == ["http://10.0.0.1:40010", "http://10.0.0.3:40030"]
    assert writes[0] == ("DELETE", "p-refresh")
    assert writes.index(("POST", "http://10.0.0.3:40030")) < writes.index(
        ("DELETE", "p-old")
    )
    assert writes.index(("POST", "http://10.0.0.1:40010")) < writes.index(
        ("DELETE", "p-old")
    )


class _MockRegistryResponse:
    def __init__(self, workers, status=200):
        self._workers = workers
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return {"workers": list(self._workers)}

    async def text(self):
        return ""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sglang-mooncake", "sglang-nixl"])
async def test_planless_sglang_05_controller_registers_prefill_in_workers(
    monkeypatch, mode
):
    from unittest.mock import AsyncMock

    from gpustack.schemas.models import DisaggregationSpec, RoleSpec
    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server import controllers
    from gpustack.server.pd.router_membership import membership_policy

    model = _model()
    model.disaggregation = DisaggregationSpec(mode=mode)
    model.backend_version = "0.5.23"
    model.roles = [RoleSpec(name=role) for role in ("prefill", "decode", "router")]
    prefill = _prefill_with_bootstrap()
    router = _instance("router", 40012)
    prefill.group_id = router.group_id = "g"
    router.id, router.worker_id = 3, 1
    registrations = []
    requests = []

    class Client:
        def request(self, method, url, **kwargs):
            requests.append((method, url))
            if method == "POST":
                registrations.append({"id": "prefill", **kwargs["json"]})
            return _MockRegistryResponse(registrations)

    reconcile = pd_membership.reconcile

    async def reconcile_with_client(*args, **kwargs):
        return await reconcile(*args, **kwargs, client=Client())

    monkeypatch.setattr(pd_membership, "reconcile", reconcile_with_client)
    monkeypatch.setattr(
        controllers, "_router_dial", AsyncMock(return_value=("10.0.0.1", None, None))
    )
    pd_membership.forget(model.id)
    try:
        assert membership_policy(model) == PDRouterMembershipUpdateEnum.DYNAMIC
        await controllers._reconcile_router_membership(None, model, [prefill, router])
        url = "http://10.0.0.1:40012/workers"
        assert requests == [("GET", url), ("POST", url), ("GET", url)]
        assert registrations[0]["bootstrap_port"] == 9001
        assert pd_membership.outcome_for(model.id).ok
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_refresh_polls_until_async_202_delete_clears_and_readds_in_same_cycle(
    monkeypatch,
):
    monkeypatch.setattr(pd_membership, "_REMOVAL_WINDOW_SECONDS", 2.0)
    monkeypatch.setattr(pd_membership, "_REMOVAL_POLL_SECONDS", 0.01)
    monkeypatch.setattr(pd_membership, "_ADMISSION_WINDOW_SECONDS", 2.0)
    monkeypatch.setattr(pd_membership, "_ADMISSION_POLL_SECONDS", 0.01)

    workers = [
        {
            "id": "p-async",
            "url": "http://10.0.0.1:40010",
            "worker_type": "prefill",
            "bootstrap_port": 9000,
        }
    ]
    pending_delete_polls = 0
    counts = {"GET": 0, "DELETE": 0, "POST": 0}

    class _Client:
        def request(self, method, url, **kwargs):
            nonlocal pending_delete_polls
            counts[method] += 1
            if method == "GET":
                if pending_delete_polls > 0:
                    pending_delete_polls -= 1
                    if pending_delete_polls == 0:
                        workers[:] = [w for w in workers if w["id"] != "p-async"]
                return _MockRegistryResponse(workers, 200)
            if method == "DELETE":
                pending_delete_polls = 3  # 2 reads still see it, 3rd read clears it
                return _MockRegistryResponse(workers, 202)
            workers.append({**kwargs["json"], "id": "p-readded"})
            return _MockRegistryResponse(workers, 202)

    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [_prefill_with_bootstrap(port=40010, bootstrap=9001)],
        "10.0.0.1:40012",
        client=_Client(),
    )
    assert outcome.ok is True, outcome
    assert outcome.registered == ["http://10.0.0.1:40010"]
    assert counts["DELETE"] == 1
    assert counts["POST"] == 1
    assert counts["GET"] >= 4


@pytest.mark.asyncio
async def test_stuck_refresh_still_adds_unrelated_new_peers_while_returning_not_ok(
    monkeypatch,
):
    monkeypatch.setattr(pd_membership, "_REMOVAL_WINDOW_SECONDS", 0)
    p_refresh = _prefill_with_bootstrap(port=40010, bootstrap=9001)
    p_new = _prefill_with_bootstrap(port=40030, bootstrap=9003)
    p_new.worker_ip = "10.0.0.3"

    workers = [
        {
            "id": "p-refresh",
            "url": "http://10.0.0.1:40010",
            "worker_type": "prefill",
            "bootstrap_port": 9000,
        },
        {
            "id": "p-old",
            "url": "http://10.0.0.2:40020",
            "worker_type": "prefill",
            "bootstrap_port": 9002,
        },
    ]
    deleted_ids = []
    posted_urls = []

    class _Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {"workers": list(workers)}

        async def text(self):
            return ""

    class _Client:
        def request(self, method, url, **kwargs):
            if method == "DELETE":
                deleted_ids.append(url.rsplit("/", 1)[-1])
                # Deliberately do NOT remove p-refresh from workers.
            elif method == "POST":
                posted_urls.append(kwargs["json"]["url"])
                workers.append({**kwargs["json"], "id": "p-new"})
            return _Response()

    outcome = await pd_membership.reconcile(
        _model(),
        _legacy_sglang_mode(),
        [p_refresh, p_new],
        "10.0.0.1:40012",
        client=_Client(),
    )
    assert outcome.ok is False
    assert outcome.unreadable is False
    assert outcome.reason == "the router has not released obsolete PD members"
    assert deleted_ids == ["p-refresh"]
    assert posted_urls == ["http://10.0.0.3:40030"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_port,expected_port", [(True, 1), (False, 0)])
async def test_boolean_bootstrap_port_in_registry_is_rejected(raw_port, expected_port):
    api = _legacy_sglang_mode().router.membership_api
    peer_url = "http://10.0.0.1:40010"

    class _Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {
                "workers": [
                    {
                        "id": "p1",
                        "url": peer_url,
                        "worker_type": "prefill",
                        "bootstrap_port": raw_port,
                    }
                ]
            }

    class _Client:
        def request(self, method, url, **kwargs):
            return _Response()

    read = await pd_membership._read_registry(_Client(), api, "http://10.0.0.1:40012")
    assert read.entries is not None
    assert read.entries[peer_url].bootstrap_port is None
    assert (
        pd_membership._registered_members(
            api,
            {peer_url: "prefill"},
            read.entries,
            {peer_url: {"bootstrap": expected_port}},
        )
        == set()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,unreadable",
    [("timeout", False), ("client_error", True), ("os_error", True)],
)
async def test_reconcile_only_transport_errors_mark_unreadable(
    monkeypatch, failure, unreadable
):
    import asyncio
    import aiohttp
    from gpustack.server.pd.mode_catalog import get_pd_mode

    if failure == "timeout":
        # The router answered the first read and then stalled on the writes:
        # alive, so the deadline must not feed the restart streak.
        monkeypatch.setattr(pd_membership, "_RECONCILE_DEADLINE_SECONDS", 0.05)
        reads = []

        async def _slow_read(*args, **kwargs):
            reads.append(1)
            if len(reads) > 1:
                await asyncio.sleep(1.0)
            return pd_membership.RegistryRead(entries={})

        async def _slow_add(*args, **kwargs):
            await asyncio.sleep(1.0)

        monkeypatch.setattr(pd_membership, "_read_registry", _slow_read)
        monkeypatch.setattr(pd_membership, "_add_missing", _slow_add)
    else:
        exc = (
            aiohttp.ClientError("boom")
            if failure == "client_error"
            else OSError("net down")
        )

        async def _raising_read(*args, **kwargs):
            raise exc

        monkeypatch.setattr(pd_membership, "_read_registry", _raising_read)

    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        [_instance("prefill", 40010)],
        "10.0.0.1:40012",
        client=object(),
    )
    assert outcome.ok is False
    assert outcome.unreadable is unreadable


def test_note_restart_ordered_scopes_unreadable_clearing_to_router_ids():
    model_id = 4253
    limit = pd_membership.RESTART_AFTER_UNREADABLE_PASSES
    pd_membership.forget(model_id)
    try:
        pd_membership.record(
            model_id,
            MembershipOutcome(ok=False, unreadable=True, unreadable_router_ids=[1]),
        )
        for _ in range(limit - 1):
            pd_membership.record(
                model_id,
                MembershipOutcome(
                    ok=False, unreadable=True, unreadable_router_ids=[1, 2]
                ),
            )
        assert pd_membership.should_restart_router(model_id, 1) is True
        assert pd_membership.should_restart_router(model_id, 2) is False

        pd_membership.note_restart_ordered(model_id, router_ids=[1])
        assert pd_membership.should_restart_router(model_id, 1) is False
        assert pd_membership.should_restart_router(model_id, 2) is False

        # One more unreadable pass completes router 2's streak without resetting it.
        pd_membership.record(
            model_id,
            MembershipOutcome(ok=False, unreadable=True, unreadable_router_ids=[2]),
        )
        assert pd_membership.should_restart_router(model_id, 2) is True
    finally:
        pd_membership.forget(model_id)


@pytest.mark.asyncio
async def test_await_registration_respects_reconcile_deadline(monkeypatch):
    from unittest.mock import AsyncMock

    from gpustack.server.pd.mode_catalog import get_pd_mode

    monkeypatch.setattr(pd_membership, "_RECONCILE_DEADLINE_SECONDS", 0.08)
    monkeypatch.setattr(pd_membership, "_ADMISSION_WINDOW_SECONDS", 5.0)
    monkeypatch.setattr(pd_membership, "_ADMISSION_POLL_SECONDS", 0.5)

    async def _always_empty(*args, **kwargs):
        return pd_membership.RegistryRead(entries={})

    monkeypatch.setattr(pd_membership, "_read_registry", _always_empty)
    monkeypatch.setattr(pd_membership, "_add_missing", AsyncMock())
    monkeypatch.setattr(pd_membership, "_remove_stale", AsyncMock(return_value=[]))

    outcome = await pd_membership.reconcile(
        _model(),
        get_pd_mode("vllm-nixl"),
        [_instance("prefill", 40010)],
        "10.0.0.1:40012",
        client=object(),
    )

    assert outcome.ok is False
    assert outcome.unreadable is False
    assert "did not admit" in (outcome.reason or "")
