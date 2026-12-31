"""Telling a PD router who its members are, over HTTP.

Two facts decide the shape of everything here, and both come from the behaviour
of a live 1P1D rather than from docs:

**1. Without `--enable-igw` there is no membership API at all.** `POST /workers`
returns 400 `"PD router requires specific add_prefill_server or
add_decode_server methods"` — the single-router path drops `worker_type` before
the PD router sees it. Confirmed in upstream source: the non-igw branch builds
the router through `create_router()`, which reads `prefill_urls`/`decode_urls`
off the command line.

**2. What the registry already holds is version-dependent, so it is READ and
never assumed.** This is the fact that shapes the module. The source reads as
if the command-line peers never reach the registry under `--enable-igw` — the
igw branch builds the PD router with hard-coded empty worker lists (vLLM's
`create_vllm_pd_router(&[], &[], ...)` with the upstream comment
`// Empty worker list - workers added later`, SGLang's
`create_pd_router(None, None, ...)`), which would put a structural 503 `"No
available workers"` window in front of every router start.

Against the `vllm-router` shipped with vLLM 0.20.2 the CLI peers **do** enter
the registry under igw: a 1P1D started with `--enable-igw --prefill ...
--decode ...` reports both members in `GET /workers` with the right
`worker_type`, answers `/v1/models` 200, and serves a two-hop request. The
`total: 0` visible before that is the startup transient, while the router is
still probing its peers. Whether the source reading holds on some other build
is unknown — hence version-dependent, and hence read rather than assumed
either way.

⇒ So this module assumes nothing about who is already in: it reads the
registry, adds only what is missing, removes only what is stale, and reads
back. That diff is correct whether a member arrived from the command line or
from this API. It is also why a group is not reported servable until the
read-back agrees — a registry that is merely late looks exactly like one that
is empty, and only the read tells them apart.

**A persistent failure is stated, not repaired.** Nothing here can change
how the router was launched, and restarting it re-runs the same call against
the same endpoint. So a failure that outlives `PERSISTENT_FAILURE_PASSES` says
what did not happen and where to look, and the group stays PARTIAL rather than
claiming to serve.

**3. Fact 1 does not generalise to every router either, and this module must
not assume it does.** Fact 1 describes the vLLM fork. On the gateway that fork
descends from (`sglang_router` wheels 0.2.2 and 0.3.2, `--pd-disaggregation`,
no `--enable-igw`):

- the command-line peers **do** enter the registry — `GET /workers` reports
  them with the right `worker_type` and the prefill's `bootstrap_port`;
- `POST /workers` is accepted (**202**, an async job, not 200) and the member
  is serving on the next read, with no flag to enable and no restart;
- with the command-line prefill removed, a request routed through the
  dynamically added one, carrying the `bootstrap_port` it was registered with.

So the shape of the answer, not the answer itself, is what this module encodes:
send explicitly, **read back**, and let the read-back decide. The one thing
that is read as "not applicable" rather than as a failure is a router that has
no such route at all — see `_read_registry`.
"""

import asyncio
import logging
import json
import re
import time
from urllib.parse import quote, urlsplit
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import aiohttp

from gpustack.schemas.models import Model, ModelInstance, RoleNameEnum
from gpustack.schemas.pd_modes import (
    PDMembershipAPI,
    PDMode,
    PDRouterMembershipUpdateEnum,
)
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.utils.url_security import (
    allow_proxy_target,
    create_worker_tcp_connector,
)

logger = logging.getLogger(__name__)

_TIMEOUT_SECONDS = 10.0
_RECONCILE_DEADLINE_SECONDS = 30.0

# How long the read-back may wait for members that were just sent.
#
# Because an add is not always synchronous. The vLLM fork answers `POST
# /workers` with 200 once the member is in; the gateway it forks from answers
# **202** and does the health-probe and the registration on a queue, so a member
# can be absent from one read and serving a few seconds later. Reading back
# immediately would therefore
# report a false "not admitted" on every scale-out on that family, park the
# group in PARTIAL for a cycle, and put a misleading reason in the log.
#
# Costs nothing where the add was synchronous: the first read already agrees
# and the loop returns without sleeping.
_ADMISSION_WINDOW_SECONDS = 6.0
_ADMISSION_POLL_SECONDS = 0.5
_REMOVAL_WINDOW_SECONDS = 3.0
_REMOVAL_POLL_SECONDS = 0.5


class MembershipOutcome:
    """What one reconcile attempt achieved, in the terms the caller acts on.

    `ok` gates the group's servability, so it is deliberately pessimistic: it
    is True only when the router's own read-back agrees with the members we
    believe exist. An accepted `POST` is not enough — upstream admits a peer
    only after probing it, and drops it silently on timeout with a default
    window tuned for small models. Without the read-back, a scale-out that
    quietly failed is indistinguishable from one that worked.
    """

    def __init__(
        self,
        ok: bool,
        reason: Optional[str] = None,
        registered: Optional[Sequence[str]] = None,
        unreadable: bool = False,
        peer_snapshot: Optional[List[Dict[str, Any]]] = None,
        unreadable_router_ids: Optional[Sequence[int]] = None,
        retry_encoder_registration: bool = False,
    ):
        self.ok = ok
        self.reason = reason
        self.registered = list(registered or [])
        # Separate from `ok` because only one kind of failure is worth
        # restarting the router over. A refused `POST` means the router is
        # alive and disagrees -- a version or argument mismatch that a restart
        # repeats rather than fixes, from a registry that at best comes back
        # the way it went out. A registry that cannot be READ is the other
        # thing: the process itself is not answering, and restarting is the
        # only move left.
        self.unreadable = unreadable
        self.peer_snapshot = peer_snapshot
        self.unreadable_router_ids = unreadable_router_ids
        self.retry_encoder_registration = retry_encoder_registration

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MembershipOutcome(ok={self.ok}, reason={self.reason!r})"


def desired_members(
    model: Model,
    instances: Sequence[ModelInstance],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
) -> Dict[str, str]:
    """`{url: role}` for every member that should be in the router's registry.

    Only RUNNING GPU roles. The router is excluded because it is not its own
    upstream, and a member that is not RUNNING has nothing listening — adding
    it would be admitted only to fail the router's own probe, and upstream
    drops such a peer silently.

    **A draining member is excluded while still RUNNING**, and that is the
    whole of soft scale-down's first step. It is deliberately not a state
    change: the container has to keep serving the decodes that are already
    pulling KV from it, and only *new* work has to stop arriving. Removing the
    address is exactly that distinction, and it is measured at 18ms with
    requests in flight — so changing the ratio does not interrupt them.
    """
    from gpustack.utils.pd_router_membership import instance_router_peers

    return {
        f"http://{router_peer_url_host(ip)}:{port}": instance.role
        for instance in instances
        for ip, port, _ in instance_router_peers(instance, worker_ip_by_id)
    }


def desired_member_ports(
    instances: Sequence[ModelInstance],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
) -> Dict[str, Dict[str, int]]:
    """`{url: {band name: base port}}` for the members that declare any.

    Separate from `desired_members` because only one router needs it and most
    members have no named band at all. It exists because a membership body can
    legitimately carry more than an address: SGLang's prefill registers with a
    `bootstrap_port`, and a prefill added without one is admitted, routed to,
    and then hangs — the router injects `"bootstrap_port": null` into the
    request and decode has nowhere to rendezvous. The band is the same one the
    peer flag renders from, so the two paths cannot drift apart.
    """
    from gpustack.utils.pd_router_membership import instance_router_peers

    return {
        f"http://{router_peer_url_host(ip)}:{port}": named
        for instance in instances
        for ip, port, named in instance_router_peers(instance, worker_ip_by_id)
        if named
    }


def desired_member_snapshot(
    instances: Sequence[ModelInstance],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
) -> List[Dict[str, Any]]:
    """Snapshot managed peer epochs using the same endpoints as registration."""
    from gpustack.utils.pd_router_membership import router_peer_snapshot

    return sorted(
        [
            peer
            for instance in instances
            if instance.role in (RoleNameEnum.PREFILL, RoleNameEnum.DECODE)
            and getattr(
                getattr(instance, "distributed_servers", None), "workloads", None
            )
            is not None
            for peer in router_peer_snapshot(
                [instance], getattr(instance, "group_id", None), worker_ip_by_id
            )
        ],
        key=lambda peer: (peer["role"], peer["ip"], peer["port"]),
    )


def _peer_epochs(snapshot: Sequence[Dict[str, Any]]) -> Dict[str, Tuple]:
    return {
        f"http://{router_peer_url_host(peer['ip'])}:{peer['port']}": (
            peer.get("id"),
            peer.get("restart_count", 0),
            peer.get("last_restart_time"),
        )
        for peer in snapshot
    }


class RegistryEntry(NamedTuple):
    """One row of the router's own member list.

    `id` is separate from the URL because a router may name a member by
    something only its registry knows — a generated UUID rather than the
    address it was added with. Reading the id back off the probe is what lets
    one declaration address either kind, since the removal path uses whatever
    this says.
    """

    role: str
    id: Optional[str] = None
    bootstrap_port: Optional[int] = None


def _registered_members(
    api: PDMembershipAPI,
    wanted: Dict[str, str],
    current: Dict[str, RegistryEntry],
    ports: Dict[str, Dict[str, int]],
) -> set[str]:
    """Only count an address when the registry matches its routing metadata."""
    registered = set()
    for url, role in wanted.items():
        entry = current.get(url)
        if entry is None:
            continue
        if api.role_field and entry.role != (api.role_values or {}).get(role, role):
            continue
        if "bootstrap_port" in (api.body or {}):
            expected_port = ports.get(url, {}).get("bootstrap")
            if expected_port is not None and entry.bootstrap_port != expected_port:
                continue
        registered.add(url)
    return registered


class RegistryRead(NamedTuple):
    """The three answers a probe can give, kept apart on purpose.

    `entries` None means *unreadable* — we cannot tell, so the group stays
    PARTIAL and the restart path is allowed to consider it. An empty mapping
    means the router genuinely has no members, which is a fact to act on.
    `absent` is the third: this router serves no such route, so there is
    nothing to reconcile and nothing is wrong.
    """

    entries: Optional[Dict[str, RegistryEntry]] = None
    absent: bool = False


def _endpoint(
    api: PDMembershipAPI, base: str, spec: Optional[str]
) -> Optional[Tuple[str, str]]:
    """A declared `"METHOD /path"` -> `(method, absolute url)`.

    The method is part of the declaration because the two shapes upstream
    ships differ in it: a REST resource (`POST /workers`) versus an action
    endpoint (`POST /instances/add`).
    """
    if not spec:
        return None
    parts = spec.split(None, 1)
    if len(parts) != 2:
        logger.warning("Malformed membership endpoint %r; ignoring", spec)
        return None
    method, path = parts[0].upper(), parts[1]
    return method, f"{base.rstrip('/')}{path}"


_PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")

# A template whose value cannot be resolved for this member. Not an error and
# not an empty string: the key is left out of the body entirely.
_MISSING = object()


def _scope(url: str, model_name: str, ports: Dict[str, int]) -> Dict[str, object]:
    """What a body template may refer to, for one member.

    The same names the peer flags use (`peer.ip`, `peer.port`,
    `peer.ports.<band>`), because a body and a peer flag describe the same
    member to the same router and having two vocabularies for that would be a
    second thing to keep in step.
    """
    split = urlsplit(url)
    scope: Dict[str, object] = {"peer.url": url, "model_name": model_name}
    if split.hostname:
        scope["peer.ip"] = router_peer_url_host(split.hostname)
    if split.port:
        scope["peer.port"] = split.port
    for name, base in (ports or {}).items():
        scope[f"peer.ports.{name}"] = base
    return scope


def _render(template: str, scope: Dict[str, object]) -> object:
    """One body value, with its type preserved when the template is just a name.

    The type matters and cost a 422 to learn: `bootstrap_port` is a `u16`
    upstream, and a body carrying `"9002"` is rejected with
    `invalid type: string "9002", expected u16` — the whole member never
    registers. So `"{{peer.ports.bootstrap}}"` renders to the integer 9002,
    while `"http://{{peer.ip}}:{{peer.port}}"` renders to a string, which is
    what each of them has to be.

    An unknown name yields `_MISSING` rather than an empty string, so a body
    key that does not apply to this member is simply absent: decode declares no
    bootstrap band, and sending it `"bootstrap_port": null` would be a claim
    about a port rather than silence about one.
    """
    whole = _PLACEHOLDER.fullmatch(template.strip())
    if whole:
        return scope.get(whole.group(1), _MISSING)

    missing = False

    def _substitute(match: "re.Match[str]") -> str:
        nonlocal missing
        value = scope.get(match.group(1), _MISSING)
        if value is _MISSING:
            missing = True
            return ""
        return str(value)

    rendered = _PLACEHOLDER.sub(_substitute, template)
    return _MISSING if missing else rendered


def _body(
    api: PDMembershipAPI,
    url: str,
    role: str,
    model_name: str,
    ports: Optional[Dict[str, int]] = None,
) -> dict:
    """The request body for one member.

    `role_field` is named in the declaration rather than assumed, because it
    is the field the single-router path drops — so a consumer has to know what
    to look for in the read-back to tell "accepted" from "actually joined".
    """
    scope = _scope(url, model_name, ports or {})
    payload: Dict[str, object] = {}
    for key, template in (api.body or {}).items():
        value = _render(str(template), scope)
        if value is not _MISSING:
            payload[key] = value
    # Set last and unconditionally: every shipped router keys a member on its
    # address, so this one field is an invariant of the call rather than a
    # detail of the declaration.
    payload["url"] = url
    if api.role_field:
        payload[api.role_field] = (api.role_values or {}).get(role, role)
    return payload


async def _read_registry(
    client: aiohttp.ClientSession,
    api: PDMembershipAPI,
    base: str,
    proxy: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> RegistryRead:
    """What the router itself says its members are.

    Unreadable, empty and absent are three different answers — see
    `RegistryRead`.

    **404 and 405 mean absent, and that is not a failure.** A router old
    enough to predate this API serves no `/workers` at all (SGLang through
    v0.5.2 shipped only the older `/add_worker` query-param form, and the PD
    path refused even that), while its command-line peers are in place and the
    group is serving. Reading that as an unreadable registry would park a
    healthy group in PARTIAL and then spend the restart budget on a route that
    cannot appear, whereas the version that has the API answers this probe on
    the first pass.
    """
    resolved = _endpoint(api, base, api.probe)
    if resolved is None:
        return RegistryRead()
    method, url = resolved
    try:
        with allow_proxy_target(proxy):
            async with client.request(
                method,
                url,
                proxy=proxy,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=_TIMEOUT_SECONDS),
                allow_redirects=False,
            ) as response:
                if response.status in (404, 405):
                    logger.debug(
                        "The router at %s serves no membership API (%s); "
                        "its peers come from the command line",
                        url,
                        response.status,
                    )
                    return RegistryRead(absent=True)
                if response.status != 200:
                    return RegistryRead()
                payload = await response.json()
    except Exception as e:
        logger.debug("Could not read the router's registry at %s: %s", url, e)
        return RegistryRead()

    rows = payload.get("workers") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return RegistryRead()
    encoder_role = (api.role_values or {}).get("encoder", "encoder")
    registry: Dict[str, RegistryEntry] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        peer = row.get("url")
        if not peer:
            continue
        role = row.get(api.role_field) if api.role_field else None
        if role == encoder_role:
            # Encoder membership is owned by startup or the Prefill registry.
            continue
        member_id = row.get("id")
        bootstrap_port = row.get("bootstrap_port")
        registry[str(peer)] = RegistryEntry(
            role=str(role or ""),
            id=str(member_id) if member_id else None,
            bootstrap_port=bootstrap_port if type(bootstrap_port) is int else None,
        )
    return RegistryRead(entries=registry)


async def _add_missing(
    client: aiohttp.ClientSession,
    api: PDMembershipAPI,
    base: str,
    model_name: str,
    wanted: Dict[str, str],
    current: Dict[str, RegistryEntry],
    ports: Optional[Dict[str, Dict[str, int]]] = None,
    proxy: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> None:
    """Add every wanted member the router does not already have.

    Failures are logged rather than raised: the read-back at the end of
    `reconcile` is what decides the outcome, so a refusal here shows up there
    as a missing member with the router's own words attached. Raising would
    skip the members after it for no gain.

    An accepted add is not necessarily a 200: the gateway this catalog's
    routers descend from queues the registration and answers **202**, which is
    why nothing here treats a particular success code as the signal. The
    read-back does.
    """
    add = _endpoint(api, base, api.add)
    if add is None:
        return
    method, endpoint = add
    for url, role in wanted.items():
        if url in current:
            continue
        try:
            with allow_proxy_target(proxy):
                async with client.request(
                    method,
                    endpoint,
                    json=_body(api, url, role, model_name, (ports or {}).get(url)),
                    proxy=proxy,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=_TIMEOUT_SECONDS),
                    allow_redirects=False,
                ) as response:
                    if response.status >= 400:
                        body = (await response.text())[:200]
                        logger.warning(
                            "Router refused member %s (%s): %s", url, role, body
                        )
        except Exception as e:
            logger.warning("Could not add member %s: %s", url, e)


async def _remove_stale(
    client: aiohttp.ClientSession,
    api: PDMembershipAPI,
    base: str,
    wanted: Dict[str, str],
    current: Dict[str, RegistryEntry],
    proxy: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Drop members the group no longer has, and report what would not go.

    A failure here is NOT fatal: upstream's removal gate is global -- it waits
    for the in-flight count to reach zero -- so a member can legitimately
    linger while traffic continues, and it takes no new requests meanwhile.
    Parking a serving group in PARTIAL over such an entry would be worse.

    The kept entries are returned rather than only logged, because that
    leniency is what hides a broken call: an unencoded URL in the path gets
    405 and the stale member stays, while the outcome still reads ok.
    """
    remove = _endpoint(api, base, api.remove)
    kept: List[str] = []
    if remove is None:
        return kept
    method, template = remove
    for url, entry in current.items():
        if url in wanted:
            continue
        # Percent-encoded, and that matters: on the routers that
        # key a member by its address, the member's id IS a URL, so
        # substituting it raw makes the path `/workers/http://host:port`,
        # which upstream routes to its transparent proxy instead -- 405 "Only
        # POST requests are supported for transparent proxy". Encoded it is
        # 200. `safe=""` because the `:` and `/` are exactly what must escape.
        #
        # `{id}` is the other half: a router that keys a member by a
        # registry-generated id rejects its URL in this position. Taking the id
        # from the probe rather than from a version check is correct either
        # way, because a router that keys on the URL reports the URL as the id.
        endpoint = template.replace("{url}", quote(url, safe="")).replace(
            "{id}", quote(entry.id or url, safe="")
        )
        try:
            with allow_proxy_target(proxy):
                async with client.request(
                    method,
                    endpoint,
                    proxy=proxy,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=_TIMEOUT_SECONDS),
                    allow_redirects=False,
                ) as response:
                    if response.status >= 400:
                        kept.append(f"{url} (status {response.status})")
                        logger.info(
                            "Router kept stale member %s (status %s); its removal "
                            "gate waits for in-flight requests",
                            url,
                            response.status,
                        )
        except Exception as e:
            kept.append(f"{url} ({e})")
            logger.info("Could not remove stale member %s: %s", url, e)
    return kept


async def _await_removal(
    client: aiohttp.ClientSession,
    api: PDMembershipAPI,
    base: str,
    removed: set[str],
    proxy: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    deadline: Optional[float] = None,
) -> RegistryRead:
    """Read the registry back, giving an async removal time to complete.

    Polls like `_await_registration`: a synchronous `DELETE` clears on the
    first read with no sleep, while an async gateway (e.g. `202 Accepted`)
    gets `_REMOVAL_WINDOW_SECONDS` before lingering entries are treated as
    still present.
    """
    loop = asyncio.get_running_loop()
    end = loop.time() + _REMOVAL_WINDOW_SECONDS
    if deadline is not None:
        end = min(end, deadline)
    while True:
        read = await _read_registry(client, api, base, proxy=proxy, headers=headers)
        if read.absent or read.entries is None:
            return read
        if removed.isdisjoint(read.entries):
            return read
        remaining = end - loop.time()
        if remaining <= 0:
            return read
        await asyncio.sleep(min(_REMOVAL_POLL_SECONDS, remaining))


async def _await_registration(
    client: aiohttp.ClientSession,
    api: PDMembershipAPI,
    base: str,
    wanted: Dict[str, str],
    ports: Dict[str, Dict[str, int]],
    proxy: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    deadline: Optional[float] = None,
) -> RegistryRead:
    """Read the registry back, giving a queued registration time to land.

    Polls rather than sleeping a fixed amount: a router that admits members
    synchronously answers on the first read and pays nothing, and one that
    queues them is given `_ADMISSION_WINDOW_SECONDS` before its answer is taken
    as final. The last read is what is returned either way — a member still
    missing when the window closes is missing, and that is the answer the
    outcome is built from.
    """
    loop = asyncio.get_running_loop()
    end = loop.time() + _ADMISSION_WINDOW_SECONDS
    if deadline is not None:
        end = min(end, deadline)
    while True:
        read = await _read_registry(client, api, base, proxy=proxy, headers=headers)
        if read.absent or read.entries is None:
            return read
        if not set(wanted) - _registered_members(api, wanted, read.entries, ports):
            return read
        remaining = end - loop.time()
        if remaining <= 0 or (
            deadline is not None
            and end == deadline
            and remaining <= _ADMISSION_POLL_SECONDS
        ):
            return read
        await asyncio.sleep(min(_ADMISSION_POLL_SECONDS, remaining))


async def reconcile(  # noqa: C901
    model: Model,
    mode: Optional[PDMode],
    instances: Sequence[ModelInstance],
    router_address: Optional[str],
    client: Optional[aiohttp.ClientSession] = None,
    proxy: Optional[str] = None,
    proxy_token: Optional[str] = None,
    peer_snapshot: Optional[List[Dict[str, Any]]] = None,
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
) -> MembershipOutcome:
    """Make the router's registry match the group's members, and say whether it does.

    Idempotent by construction: it diffs what the router reports against what
    the group has, so running it on every pass costs one read when nothing
    changed. That matters because this is the same call used at group
    formation and at scale-out — one code path, so the startup case cannot
    drift away from the steady-state case.

    `proxy` is what makes this work on a worker the server cannot dial.
    Every call here targets the ROUTER's own port, not the worker API, and a
    `tunnel`-mode worker only ever dials out — so `http://worker_ip:40027`
    times out from the server and the group parks in PARTIAL with
    "waiting for upstream registration" while the router is in fact healthy
    and merely empty. Measured on a tunnel worker: the registration path was
    the one thing in the product still assuming it could reach a worker
    directly, because the gateway reaches model instances through the same
    proxy and this is not a model instance. `Worker.get_proxy_address()`
    returns None for every other proxy mode, so the direct path is unchanged.

    `proxy_token` is not optional in practice once `proxy` is set: the
    server's forward proxy authenticates every request, so an
    unauthenticated hop answers 401 and the read looks
    like an unreadable registry — which then trips the router restart, and no
    restart can supply a missing credential. It rides `Proxy-Authorization`
    rather than `Authorization`: the token authorises the HOP, and the router
    has its own opinion about `Authorization`.
    """
    if mode is None or not mode.router.membership_api_usable:
        # The recipe does not launch the flag the API needs. Nothing to do,
        # and specifically NOT a failure: the group is on the command-line
        # path, where the router already knows its peers.
        return MembershipOutcome(ok=True, reason=None)

    if not router_address:
        return MembershipOutcome(
            ok=False, reason="the router's address is not known yet"
        )

    api = mode.router.membership_api
    wanted = desired_members(model, instances, worker_ip_by_id)
    ports = desired_member_ports(instances, worker_ip_by_id)
    managed = mode.name.startswith("vllm-") and any(
        getattr(getattr(instance, "distributed_servers", None), "workloads", None)
        is not None
        for instance in instances
    )
    if not wanted and not managed:
        return MembershipOutcome(
            ok=False, reason="no member is running yet, so none can be registered"
        )

    host, separator, port = router_address.rpartition(":")
    address = f"{router_peer_url_host(host)}:{port}" if separator else router_address
    base = f"http://{address}"
    # Only when a proxy is in play: on the direct path there is no hop to
    # authorise, and handing the worker's token to the router would be giving
    # a credential to something that never asked for one.
    proxy_headers = (
        {"Proxy-Authorization": f"Bearer {proxy_token}"}
        if proxy and proxy_token
        else None
    )
    owned = client is None
    try:
        if owned:
            # `force_close` because these requests may ride a forward proxy
            # to a tunnel worker, and that hop does not keep the connection
            # alive between requests. Measured: the first `POST /workers`
            # succeeded and the second failed with
            # `Can not write request body` — aiohttp had reused a socket the
            # proxy had already closed, so exactly one of two members got
            # registered and the group parked in PARTIAL with a message that
            # blamed registration rather than the connection.
            client = aiohttp.ClientSession(
                connector=create_worker_tcp_connector(force_close=True)
            )

        reconcile_deadline = (
            asyncio.get_running_loop().time() + _RECONCILE_DEADLINE_SECONDS
        )

        async def _run() -> MembershipOutcome:
            read = await _read_registry(
                client, api, base, proxy=proxy, headers=proxy_headers
            )
            if read.absent:
                if managed:
                    return MembershipOutcome(
                        ok=False,
                        reason="managed PD requires router membership read-back",
                    )
                # This build serves no membership API, so its peers are the
                # ones it was launched with and there is nothing to reconcile.
                # Same answer as an undeclared API, for the same reason: the
                # group is on the command-line path and it works.
                return MembershipOutcome(ok=True, reason=None)
            current = read.entries
            if current is None:
                return MembershipOutcome(
                    ok=False,
                    unreadable=True,
                    reason=(
                        "the router's member list could not be read, so whether "
                        "it can serve is unknown"
                    ),
                )

            snapshot = (
                desired_member_snapshot(instances, worker_ip_by_id) if managed else None
            )
            refresh = (set(wanted) & set(current)) - _registered_members(
                api, wanted, current, ports
            )
            if managed:
                expected_epochs = _peer_epochs(snapshot)
                previous_epochs = _peer_epochs(peer_snapshot or [])
                refresh.update(
                    url
                    for url, epoch in expected_epochs.items()
                    if url in current and previous_epochs.get(url) != epoch
                )
            if refresh:
                await _remove_stale(
                    client,
                    api,
                    base,
                    {
                        url: entry.role
                        for url, entry in current.items()
                        if url not in refresh
                    },
                    current,
                    proxy=proxy,
                    headers=proxy_headers,
                )
                current = (
                    await _await_removal(
                        client,
                        api,
                        base,
                        refresh,
                        proxy=proxy,
                        headers=proxy_headers,
                        deadline=reconcile_deadline,
                    )
                ).entries
                if current is None:
                    return MembershipOutcome(
                        ok=False,
                        unreadable=True,
                        reason="the router has not released obsolete PD members",
                    )
                if refresh.intersection(current):
                    unblocked = {
                        url: role for url, role in wanted.items() if url not in current
                    }
                    if unblocked:
                        await _add_missing(
                            client,
                            api,
                            base,
                            model.name,
                            unblocked,
                            current,
                            ports=ports,
                            proxy=proxy,
                            headers=proxy_headers,
                        )
                    return MembershipOutcome(
                        ok=False,
                        unreadable=False,
                        reason="the router has not released obsolete PD members",
                    )

            await _add_missing(
                client,
                api,
                base,
                model.name,
                wanted,
                current,
                ports=ports,
                proxy=proxy,
                headers=proxy_headers,
            )

            # Stale entries are removed, and a failure to remove one is NOT
            # fatal: upstream's removal gate is global (it waits for the
            # in-flight count to reach zero), so a member can legitimately
            # linger while traffic continues. Treating that as broken would
            # park a serving group in PARTIAL over an entry that no longer
            # takes new requests.
            #
            # That leniency is also what hides a broken call — an unencoded
            # URL in the path gets 405 and the stale member stays, while the
            # outcome still reads ok. So the failure is logged at INFO with the
            # status, not swallowed: "lenient" has to still be visible.
            stale_kept = await _remove_stale(
                client, api, base, wanted, current, proxy=proxy, headers=proxy_headers
            )

            # The read-back, and the whole reason `ok` is trustworthy. An
            # accepted POST is not a joined member: upstream probes the peer
            # first and drops it silently on timeout — and on one family the
            # POST only queues the work, which is why this waits a bounded
            # while rather than reading once.
            final = (
                await _await_registration(
                    client,
                    api,
                    base,
                    wanted,
                    ports,
                    proxy=proxy,
                    headers=proxy_headers,
                    deadline=reconcile_deadline,
                )
            ).entries
            if final is None:
                return MembershipOutcome(
                    ok=False,
                    unreadable=True,
                    reason="the router's member list became unreadable",
                )
            registered = _registered_members(api, wanted, final, ports)
            missing = sorted(set(wanted) - registered)
            if missing:
                return MembershipOutcome(
                    ok=False,
                    reason=(
                        "the router did not admit "
                        f"{', '.join(missing)} with the requested role and ports "
                        f"within {int(_ADMISSION_WINDOW_SECONDS)}s"
                    ),
                    registered=sorted(registered),
                )
            extra = sorted(set(final) - set(wanted))
            if managed and (not wanted or extra):
                return MembershipOutcome(
                    ok=False,
                    reason=(
                        "no managed PD member is ready"
                        if not wanted
                        else f"stale managed PD members remain: {', '.join(extra)}"
                    ),
                    registered=sorted(final),
                )
            if extra:
                # Servable, so `ok` stays True — every wanted member is in.
                # But the reason carries what did not leave, because a
                # silently-lingering member is how the encoding bug above went
                # unnoticed.
                return MembershipOutcome(
                    ok=True,
                    reason=(
                        "still registered after removal: "
                        f"{', '.join(stale_kept or extra)}"
                    ),
                    registered=sorted(final),
                )
            return MembershipOutcome(
                ok=True, registered=sorted(final), peer_snapshot=snapshot
            )

        return await asyncio.wait_for(_run(), timeout=_RECONCILE_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        # Not `unreadable`. The first read is bounded by `_TIMEOUT_SECONDS`,
        # well inside the deadline, and an unreadable first read returns at
        # once -- so the deadline only expires after the router has answered
        # it. A router that reads but is slow to take or release members is
        # alive, and recreating it interrupts the whole group without making
        # it faster. One that has stopped answering fails the next pass's
        # first read, which is what feeds the restart streak.
        return MembershipOutcome(
            ok=False, reason="the router did not answer within the deadline"
        )
    except (aiohttp.ClientError, OSError) as e:
        # The same transport failure `_read_registry` reports as unreadable.
        return MembershipOutcome(
            ok=False,
            unreadable=True,
            reason=f"the router is unreachable: {str(e) or e.__class__.__name__}",
        )
    finally:
        if owned and client is not None:
            await client.close()


# ---------------------------------------------------------------------------
# The recorded outcome, which is what `upstream_registration_ready` reads.
# ---------------------------------------------------------------------------

_outcomes: Dict[int, MembershipOutcome] = {}
_failures: Dict[int, int] = {}
_unreadable: Dict[int, Dict[Optional[int], int]] = {}
# Restarts already ordered for this group without the registry ever becoming
# readable afterwards. Cleared by a successful READ, not by ordering a
# restart -- see `should_restart_router`.
_restarts: Dict[int, int] = {}

# Consecutive failed reconciles before the message says where to look.
#
# What changes at this point is not the outcome — it was already False — but
# what the message is allowed to claim. One failure is ordinary and says nothing
# about a cause: a router that has just come up, a member still being probed.
# Five in a row is a router that is not going to admit its members on its own,
# and only then is it honest to send whoever is watching to the router itself.
#
# The escalation names evidence, not a mechanism. What the registry holds is
# version-dependent (fact 2 at the top of this module), and the two causes that
# survive five passes — a router that disagrees with the call, and a router this
# server cannot reach — are told apart by the router's own `GET /workers` and
# its log, not by anything this code can infer. In particular the message must
# not claim that members can only ever join through this API — they can also
# arrive from the command line — because stating a cause we cannot observe sends
# people to fix the wrong thing.
#
# And it is stated, not performed. The router's command is rendered from
# `pd-modes.yaml`, so any change to how it was launched is an operator action —
# this code cannot un-launch a flag on a running process, and restarting the
# router only repeats the same call against the same endpoint.
PERSISTENT_FAILURE_PASSES = 5

# How many consecutive passes the registry must be unreadable before the
# router is restarted.
#
# Not one. The shipped recipes run ONE router per group and it is the gateway's
# only upstream, so restarting it is a full-group interruption for as long as
# the replacement takes to come up and finish probing its peers -- a window
# that exists on every build, whichever way that build populates its registry
# (see fact 2 at the top of this module: that is read, not assumed). A single
# dropped request must not buy that.
#
# Five passes of a reconcile that runs on every model pass is long enough that
# a router which was merely busy, or still coming up, has answered, and short
# enough that a wedged one is not left serving nothing for minutes.
RESTART_AFTER_UNREADABLE_PASSES = 5

# How many times a group's router may be restarted over an unreadable
# registry before this stops trying.
#
# A restart repairs exactly one cause: a router process that is up but
# wedged. It cannot repair a network path that does not exist -- and that is
# the other thing "unreadable" means. On a `tunnel`-mode worker the server
# cannot dial the router at all, so the streak refills after every restart and
# an unbounded policy would churn one router per five passes indefinitely, each
# restart costing a real interruption (one router, the gateway's only upstream)
# and none of them able to help.
#
# Two, not one: the first covers the wedged process this path exists for,
# the second covers losing that race against a router that was still coming
# up. A third has nothing left to prove.
RESTART_ATTEMPT_LIMIT = 2


# The member set each group's routers were last confirmed to hold, and the
# monotonic time that confirmation was made.
_settled: Dict[int, Tuple[str, float]] = {}

# How long a confirmation is allowed to stand before the registry is read
# again even though nothing about the group has changed.
#
# A process can lose its registry without a model-instance event. Periodic
# reads bound that outage while keeping settled groups to one check per minute.
RESETTLE_AFTER_SECONDS = 60.0
_RETRY_AFTER_SECONDS = 5.0
_MAX_RETRY_AFTER_SECONDS = 60.0


def membership_fingerprint(
    mode_name: Optional[str],
    members: Dict[str, str],
    routers: Sequence[ModelInstance],
    *,
    instances: Optional[Sequence[ModelInstance]] = None,
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
) -> str:
    """What the server knows about who should be registered, and with whom.

    Both halves matter. The members decide what `reconcile` would send; the
    routers decide who it would be sent to, so a router that moves to another
    worker or comes back on another port has to read as a change even when the
    member set is identical. Restart metadata distinguishes new processes at
    the same address. The mode is in it because it chooses the API.
    """
    member_part = ";".join(f"{url}={role}" for url, role in sorted(members.items()))
    router_part = ";".join(
        sorted(
            f"{r.id}@{r.worker_id}:{r.port}:"
            f"{getattr(r, 'restart_count', 0) or 0}:"
            f"{getattr(r, 'last_restart_time', None)}"
            for r in routers
        )
    )
    fingerprint = f"{mode_name or ''}|{member_part}|{router_part}"
    if instances is not None:
        if (mode_name or "").startswith("sglang-"):
            metadata = desired_member_ports(instances, worker_ip_by_id)
        elif (mode_name or "").startswith("vllm-"):
            metadata = desired_member_snapshot(instances, worker_ip_by_id)
        else:
            metadata = None
        if metadata:
            fingerprint += "|" + json.dumps(
                metadata, sort_keys=True, separators=(",", ":")
            )
    return fingerprint


def settled(model_id: int, fingerprint: str, now: Optional[float] = None) -> bool:
    """Whether this exact membership was confirmed recently enough to skip.

    False for anything unproven: a group never reconciled, one whose members
    or routers have changed, and one whose confirmation has aged out. A pass
    that skips records nothing, so the outcome the previous pass wrote is
    still what `upstream_registration_ready` reads -- which is correct,
    because it is still the last thing actually observed.
    """
    remembered = _settled.get(model_id)
    if remembered is None or remembered[0] != fingerprint:
        return False
    at = now if now is not None else time.monotonic()
    return at - remembered[1] < RESETTLE_AFTER_SECONDS


def note_settled(model_id: int, fingerprint: str, now: Optional[float] = None) -> None:
    """Record that the routers were observed holding exactly this member set.

    Only ever called after an outcome that is `ok`. Remembering a failed pass
    would turn one unreachable router into a minute of not trying to reach it.
    """
    at = now if now is not None else time.monotonic()
    _settled[model_id] = (fingerprint, at)


def reconcile_after(model: Model) -> Optional[float]:
    """Return the next dynamic membership check delay for an active deployment."""
    from gpustack.server.pd.router_membership import membership_policy

    if (
        model.deleted_at is not None
        or model.replicas == 0
        or model.disaggregation is None
    ):
        return None
    outcome = outcome_for(model.id)
    if membership_policy(model) != PDRouterMembershipUpdateEnum.DYNAMIC and not (
        outcome and outcome.retry_encoder_registration
    ):
        return None
    if outcome is None or not outcome.ok:
        return min(
            _RETRY_AFTER_SECONDS * max(1, consecutive_failures(model.id)),
            _MAX_RETRY_AFTER_SECONDS,
        )
    if outcome.reason:
        return _RETRY_AFTER_SECONDS
    remembered = _settled.get(model.id)
    if remembered is None:
        return RESETTLE_AFTER_SECONDS
    return max(0.0, RESETTLE_AFTER_SECONDS - (time.monotonic() - remembered[1]))


def record(
    model_id: int,
    outcome: MembershipOutcome,
    *,
    explain_persistent_failure: bool = True,
) -> None:
    # Tracked apart from `_failures`: that counter drives the wording of a
    # persistent failure, this one drives an action.
    if outcome.unreadable:
        previous = _unreadable.get(model_id, {})
        ids = outcome.unreadable_router_ids
        _unreadable[model_id] = {
            router_id: previous.get(router_id, 0) + 1
            for router_id in (ids if ids is not None else [None])
        }
    else:
        _unreadable.pop(model_id, None)
        # A read that got through is proof the path works, so whatever the
        # earlier restarts were fighting is over and the budget is fresh.
        # Deliberately reset HERE and not when a restart is ordered: the
        # question the budget answers is "has restarting ever helped", and
        # clearing it on the attempt would make every attempt look like the
        # first one -- which is precisely the loop.
        _restarts.pop(model_id, None)

    if outcome.reason or not outcome.ok:
        _settled.pop(model_id, None)
    if outcome.ok:
        _failures.pop(model_id, None)
    else:
        count = _failures.get(model_id, 0) + 1
        _failures[model_id] = count
        if (
            explain_persistent_failure
            and count >= PERSISTENT_FAILURE_PASSES
            and outcome.reason
        ):
            # Stable diagnostics keep status events from bypassing the retry timer.
            outcome = MembershipOutcome(
                ok=False,
                # Carried, not defaulted. Escalating the wording does not
                # change what kind of failure this is, and the stored outcome
                # is the only copy anything later can ask -- a rebuild that
                # quietly answers "readable" would be one lie sitting where
                # the reader has no way to notice it.
                unreadable=outcome.unreadable,
                unreadable_router_ids=outcome.unreadable_router_ids,
                retry_encoder_registration=outcome.retry_encoder_registration,
                reason=(
                    f"{outcome.reason} (failed for at least "
                    f"{PERSISTENT_FAILURE_PASSES} passes, so the "
                    "member management API is failing consistently rather "
                    "than transiently. Read the router's own member list — "
                    "`GET /workers` on the router's address — and the "
                    "router's log: which members it already holds, and what "
                    "it answered for the ones it would not take, is what "
                    "tells a router that disagrees with the call apart from "
                    "a router this server cannot reach)"
                ),
                registered=outcome.registered,
            )
    _outcomes[model_id] = outcome


def outcome_for(model_id: int) -> Optional[MembershipOutcome]:
    return _outcomes.get(model_id)


def forget(model_id: int) -> None:
    _outcomes.pop(model_id, None)
    _failures.pop(model_id, None)
    _unreadable.pop(model_id, None)
    _restarts.pop(model_id, None)
    _settled.pop(model_id, None)


def consecutive_failures(model_id: int) -> int:
    return _failures.get(model_id, 0)


def should_restart_router(model_id: int, router_id: Optional[int] = None) -> bool:
    """Whether the router has been unreachable long enough to be worth losing.

    Two conditions, and the second is what keeps this from looping.

    `RESTART_AFTER_UNREADABLE_PASSES` in a row, and only for the unreadable
    case: a router that refuses a member is answering, and a restart hands it
    the same members to refuse again — a version or argument mismatch survives
    the new process.

    And `RESTART_ATTEMPT_LIMIT` restarts not yet spent. A restart repairs a
    wedged process; it cannot repair a network the server cannot cross, and
    "unreadable" covers both. Without this the streak simply refills after
    each restart and the group churns a router every five passes forever —
    each one a real interruption, none of them able to help. Measured on a
    `tunnel`-mode worker before the proxy path existed.
    """
    streaks = _unreadable.get(model_id, {})
    longest = (
        max(streaks.values(), default=0)
        if router_id is None
        else max(streaks.get(router_id, 0), streaks.get(None, 0))
    )
    if longest < RESTART_AFTER_UNREADABLE_PASSES:
        return False
    return _restarts.get(model_id, 0) < RESTART_ATTEMPT_LIMIT


def restarts_exhausted(model_id: int) -> bool:
    """Whether restarting has been tried and stopped helping.

    The caller turns this into the group's message, because at this point the
    honest statement changes: it is no longer "the router has not registered
    its members yet" but "the router cannot be reached from here, and
    restarting it did not change that".
    """
    return _restarts.get(model_id, 0) >= RESTART_ATTEMPT_LIMIT


def note_restart_ordered(
    model_id: int, router_ids: Optional[Sequence[int]] = None
) -> None:
    """Forget the streak once a restart has been ordered, so the next pass
    measures the new process rather than re-ordering against the old count —
    and spend one of the restart budget, so a path that restarting cannot fix
    stops being restarted.
    """
    if router_ids is None:
        _unreadable.pop(model_id, None)
    else:
        streaks = _unreadable.get(model_id)
        if streaks:
            for router_id in router_ids:
                streaks.pop(router_id, None)
            if router_ids:
                streaks.pop(None, None)
            if not streaks:
                _unreadable.pop(model_id, None)
    _restarts[model_id] = _restarts.get(model_id, 0) + 1


def router_instances(instances: Sequence[ModelInstance]) -> List[ModelInstance]:
    """Every running router of the group.

    A list because the group's router count is a declared replica count like
    any other, even though the shipped recipes run one: a second router with
    an empty registry would serve 503s while the first served fine, so each
    has to be reconciled on its own.
    """
    from gpustack.schemas.models import ModelInstanceStateEnum

    return [
        i
        for i in instances
        if i.role == RoleNameEnum.ROUTER.value
        and i.state == ModelInstanceStateEnum.RUNNING
        and getattr(i, "draining_since", None) is None
        and getattr(i, "deleted_at", None) is None
        and i.worker_ip
        and i.port
    ]


def router_addresses(instances: Sequence[ModelInstance]) -> List[str]:
    """Every running router's `host:port`.

    The address alone is not enough to REACH a router on a tunnel-mode
    worker — see `reconcile`'s `proxy` — so the caller wants
    `router_instances` and the worker behind each. Kept because the address is
    still the identity the router is known by, and reading it out of an
    instance twice would be two places to get it wrong.
    """
    return [
        f"{router_peer_url_host(i.worker_ip)}:{i.port}"
        for i in router_instances(instances)
    ]
