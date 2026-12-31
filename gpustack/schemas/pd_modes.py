import logging
import re
from enum import Enum
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple, Union

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.motor_artifacts import MotorRecipeImage

logger = logging.getLogger(__name__)

_PLACEHOLDER = re.compile(
    r"^\{\{[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\}\}$"
)
"""A well-formed placeholder: dotted identifiers, no inner spaces. The
renderer's pattern takes no spaces either, so "{{ worker_ip }}" would reach
the container verbatim (M0: a literal "{{worker_ip}}" in
VLLM_NIXL_SIDE_CHANNEL_HOST became `ZMQError: No such device`). Rejecting the
spaced form at load time is cheaper than debugging it on a worker."""


def _iter_str_placeholders(text: str) -> Iterator[str]:
    """Yield every non-overlapping single-line ``{{...}}`` span in O(n) time."""
    for line in text.split("\n"):
        pos = 0
        while True:
            start = line.find("{{", pos)
            if start == -1:
                break
            end = line.find("}}", start + 2)
            if end == -1:
                break
            yield line[start : end + 2]
            pos = end + 2


def iter_placeholders(value: Any) -> Iterator[str]:
    """Yield every {{...}} occurrence in a declaration subtree.

    Templates are nested freely (a connector descriptor carries dicts of
    dicts), so the walk is structural rather than per-field.
    """
    if isinstance(value, str):
        yield from _iter_str_placeholders(value)
    elif isinstance(value, BaseModel):
        yield from iter_placeholders(value.model_dump())
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_placeholders(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_placeholders(item)


class PDInjectTargetEnum(str, Enum):
    """Where an injected value lands in the engine's launch.

    The three targets are the ``injection`` vocabulary of
    ``cache-providers.yaml``, word for word. They are not
    interchangeable per engine: NIXL's side-channel port is an env var,
    Mooncake's kv_port is a field of the connector descriptor (rendered
    into ``--kv-transfer-config``, hence ``args``), and Mooncake's
    transfer-engine config is read *only* from the JSON file
    MOONCAKE_CONFIG_PATH points at, so nothing but ``files`` can carry it.
    """

    ENV = "env"
    ARGS = "args"
    FILES = "files"


class PDPortScopeEnum(str, Enum):
    """Who a named port band belongs to (RBG's PodScoped / RoleScoped).

    hostNetwork is the locked-in default shape, so every band shipped today
    is per-instance: two members of one role on one host must not share a
    band or they collide on bind.
    """

    INSTANCE = "instance"
    ROLE = "role"


class PDPeerStyleEnum(str, Enum):
    """How a router's command line takes the group's peer addresses.

    A new engine that reuses one of these styles is YAML only. A genuinely
    new wire style (e.g. TRT-LLM's delegate protocol) needs a renderer
    branch, which is why an unknown value fails at load time instead of
    being accepted and silently rendered wrong.
    """

    REPEATED_FLAG = "repeated_flag"
    """--prefill http://a:1 --prefill http://b:2 (vLLM router, SGLang router)."""

    PARALLEL_LISTS = "parallel_lists"
    """--prefiller-hosts a b --prefiller-ports 1 2 (vllm-ascend's proxy example)."""

    SGLANG_WORKER_URLS = "sglang_worker_urls"
    """One --worker-urls list with static SGLang Prefill and Decode endpoints."""

    USER_PROVIDED = "user_provided"
    """The platform renders nothing; the image and command are the user's.

    Read off the role, but not usually typed there: a role that overrides
    neither inherits the deployment's, which is what the form submits. So one
    image carries the router beside the engine and dispatches on the role.
    """


class PDRouterMembershipUpdateEnum(str, Enum):
    """How a router refreshes peers after scaling or instance recovery."""

    DYNAMIC = "dynamic"
    RESTART = "restart"
    MANUAL = "manual"


class PDRouterProtocolEnum(str, Enum):
    TWO_HOP = "two_hop"
    """Router calls prefill, then carries kv_transfer_params to decode."""

    SAME_DISPATCH = "same_dispatch"
    """Router dispatches to both sides and the engines rendezvous over
    their own bootstrap handshake."""

    USER_PROVIDED = "user_provided"


class PDKVLeaseTargetEnum(str, Enum):
    """Where a connector's KV lease / abort window is configured.

    Deliberately a different vocabulary from ``PDInjectTargetEnum``: the
    window is a connector-level knob, and per connector it is a field of
    ``kv_connector_extra_config``, an env var, or nothing at all.
    """

    CONNECTOR_EXTRA_CONFIG = "connector_extra_config"
    ENV = "env"
    ARGS = "args"
    FILES = "files"
    NONE = "none"
    """Not configurable — a hardcoded engine constant, or absent entirely.
    Declared anyway so the window is on the record."""


class PDKVLease(BaseModel):
    """One connector's KV lease / abort window.

    The parameter name, the default and the injection target all differ per
    connector, and the windows differ by two orders of magnitude (NIXL 30s,
    Mooncake 480s, MoRIIO 3600s), so this cannot be a platform-wide
    constant. Expiry observability also depends on the connector and runtime.
    """

    connector: str
    """Connector identity, and the key modes reference. Unqualified ids identify
    upstream vLLM connectors; ``ascend-*`` identifies vLLM-Ascend and
    ``sglang-*`` identifies SGLang transports, whose KV lifecycle is a
    different mechanism (bootstrap timeout, not a lease)."""

    param: Optional[str] = None
    """The knob's name: a connector-config field, or an env var. None when
    the connector has no knob at all."""

    inject_to: PDKVLeaseTargetEnum = PDKVLeaseTargetEnum.NONE

    settable: bool = True
    """False for a hardcoded constant. GPUStack injects nothing and the
    declaration is accounting only."""

    engine_default: Optional[int] = None
    """The engine's own default, in seconds. None when it is not in the
    measured record — nothing is injected on a guess."""

    gpustack_default: Optional[int] = None
    """The platform's default, in seconds: one window across connectors
    instead of inheriting a 16x spread. None leaves the engine default
    alone."""

    expired_metric: Optional[str] = None
    """Prometheus metric counting expiries, if the connector exports one.
    None means the event is invisible to Prometheus and only diagnosable
    from the engine log."""

    description: Optional[str] = None

    @model_validator(mode="after")
    def check_target_agrees_with_settable(self) -> "PDKVLease":
        if self.settable and self.inject_to == PDKVLeaseTargetEnum.NONE:
            raise ValueError(
                f"kv_lease '{self.connector}' is settable but declares no "
                "injection target"
            )
        if self.settable and not self.param:
            raise ValueError(
                f"kv_lease '{self.connector}' is settable but names no parameter"
            )
        if not self.settable and self.inject_to != PDKVLeaseTargetEnum.NONE:
            raise ValueError(
                f"kv_lease '{self.connector}' is not settable, so its "
                f"inject_to must be 'none', not '{self.inject_to.value}'"
            )
        if not self.settable and self.gpustack_default is not None:
            raise ValueError(
                f"kv_lease '{self.connector}' is not settable, so a "
                "gpustack_default would never be applied"
            )
        return self


class PDPairingToggle(BaseModel):
    """An engine switch both roles of a pair must land on the same way.

    The parameters compared in ``validation/pd/parameters.py`` carry values;
    this is a boolean argparse spells as a pair of mutually
    exclusive flags, so what gets compared is *which flag came last*, not a
    value. That difference is why it could not go in that table.
    """

    backend: str
    key: str
    """Short name for the switch, used in the mismatch message."""

    enable_flag: str
    disable_flag: str

    default_enabled: bool = False
    """What the engine does when neither flag appears."""

    description: Optional[str] = None
    """Why the two sides diverging matters. Written for the operator who has
    to act on the mismatch."""


class PDCacheServiceRole(BaseModel):
    """Store connector settings for one PD role."""

    kv_role: Optional[Literal["kv_producer", "kv_consumer", "kv_both"]] = None
    kv_connector_module_path: Optional[str] = None


class PDCacheService(BaseModel):
    """A mode's supported cache provider and its composition requirements."""

    provider: str
    backend_versions: Optional[str] = None
    """Known compatible engine range; explicit versions may deploy outside it."""
    roles: Dict[str, PDCacheServiceRole] = {}


class PDCacheRefusal(BaseModel):
    """Roles that may not take a shared cache on this engine, and why.

    Named roles rather than the connector's ``kv_role``, because every mode has
    roles while only some declare a kv_role — the SGLang recipes configure
    their transport through ``args`` and leave the connector descriptor empty.
    A rule keyed on a field two of five shipped modes do not set would go quiet
    exactly where it cannot be seen doing so, and quiet here means the cache is
    attached to the side that dies on a hit.

    It reads directly too: this list next to the mode's own role names answers
    "may prefill take a cache, may decode" with nothing to cross-reference.
    """

    roles: List[str] = []
    """Empty refuses nothing, which is also what an absent declaration means."""

    reference: Optional[str] = None
    description: Optional[str] = None
    """Why, in the words the operator sees on the degraded instance."""


class PDComposedCache(BaseModel):
    """Engine parser fields lifted onto a composed connector.

    Shared-cache compatibility and Store roles come from each mode's
    ``cache_services`` recipes. Optional catalog-level metadata remains
    readable without imposing a backend-wide shared-cache gate.
    """

    backend: str
    """The inference backend, spelled as ``BackendEnum`` does."""

    min_version: Optional[str] = None
    """Below this the composition is broken in a way the engine does not
    report — see ``description``. Compared with the tolerant range check, so
    an unparseable engine version fails open."""

    reference: Optional[str] = None
    """Where ``min_version`` comes from, e.g. an upstream PR."""

    description: Optional[str] = None
    """What goes wrong below ``min_version``. Surfaced in the degradation
    reason, so it is written for whoever reads that."""

    top_level_only: List[str] = []
    """Descriptor keys the engine reads only off the *top* level.

    Folding pushes each original descriptor down a level, so a key listed here
    has to be lifted back onto the composite or it silently reverts to the
    engine's default — the setting is still in the launch command, one level
    too deep to be read. Declared rather than hard-coded because it is a fact
    about the engine's config parser, and the same list decides whether a mode
    may accept the setting at all."""

    refuse_cache_on: Optional[PDCacheRefusal] = None
    """Roles that may not take a shared cache. Absent means every role may."""


class PDTransferMetrics(BaseModel):
    """What one connector's KV transfer means, not what it is called.

    **The metric NAMES are not here.** They live in `metrics_config.yaml`,
    where the worker's aggregator normalizes every engine's own spelling — and
    its own units — onto one set of `gpustack:pd_*` names. A second copy here
    would be two files to edit for one rename, and one of them read by nothing.

    What is here is the part that is genuinely about the connector and cannot
    be normalized away, because it is semantics rather than spelling.
    """

    connector: str
    """The key modes resolve through, the same id ``kv_leases`` uses."""

    read_from_role: str = "decode"
    """Which side of the pair owns the transfer counters. **Both values are
    in use — this is not a formality with one real answer.**

    The rule is "whichever side moves the bytes", and the two engines differ:

    - vLLM's NIXL *pulls*: decode reads from prefill, so decode counts.
      Measured on a working 1P1D — prefill's transfer count stayed at 0.0 for
      the whole run while decode's rose with every request.
    - SGLang *pushes*: prefill writes into slots decode registered through the
      bootstrap service, so prefill counts. Its byte and speed counters exist
      only on prefill for exactly this reason.

    Get it backwards and a healthy pair reports "no KV ever moved" — the exact
    failure this metric exists to detect, fired at a deployment that is fine.
    The default is ``decode`` only because NIXL came first, not because it is
    the normal case.

    This governs the **connector's own** counters and nothing else. The
    engine's token accounting is read on the receiving side no matter who
    moved the bytes, which coincides with this only because every connector
    that exports the token split happens to pull."""


class PDPortSpec(BaseModel):
    """A named port band a role needs allocated.

    ``[kv_side_channel]`` is shorthand for
    ``{name: kv_side_channel, count: 1, inject_to: env}``.
    """

    name: str

    count: Union[int, str] = 1
    """Band width: an integer, or a single placeholder resolved at
    allocation time. The width is decided by the connector, not by a
    platform formula — Mooncake's kv_port is a base address and the connector
    binds one port per *worker rank*, so the band is the member's card count
    (``{{accelerator_count}}``, summed across a spanning member's hosts;
    measured TP8/DP1 -> 41100-41107 and DP2xTP2 ->
    20001-20004), while NIXL's side channel is offset per DP index instead."""

    inject_to: PDInjectTargetEnum = PDInjectTargetEnum.ENV
    """Which injection channel carries the band's base. Cross-checked at
    load time against where {{ports.<name>}} actually appears, so a wrong
    declaration cannot sit there looking plausible."""

    scope: PDPortScopeEnum = PDPortScopeEnum.INSTANCE

    @model_validator(mode="before")
    @classmethod
    def expand_shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        return value

    @model_validator(mode="after")
    def check_count(self) -> "PDPortSpec":
        if isinstance(self.count, str):
            if not _PLACEHOLDER.match(self.count):
                raise ValueError(
                    f"port '{self.name}' count '{self.count}' is neither an "
                    "integer nor a single placeholder"
                )
        elif self.count < 1:
            raise ValueError(f"port '{self.name}' count must be >= 1")
        return self


class PDModeRole(BaseModel):
    """What one role of a mode needs allocated and injected.

    ``connector`` is the only part that is not a cache-provider-shaped
    injection: it stays a structured descriptor because that is already the
    shape the extended-KV-cache assembler consumes, so the PD side needs no
    string surgery. Everything in it renders into ``--kv-transfer-config``,
    which is why a port carried in the descriptor declares
    ``inject_to: args``.
    """

    ports: List[PDPortSpec] = []
    connector: Dict[str, Any] = {}
    env: Dict[str, str] = {}
    args: List[str] = []
    files: Dict[str, str] = {}
    host_mounts: List[str] = []
    """Host directories mounted read-only at the same path inside the container."""
    host_files: List[str] = []
    """Host files the engine container needs read-only, same path inside.

    A transport that reads a host file the accelerator runtime does not
    inject needs that file *present*, and `files` writes contents GPUStack
    composes rather than passing through something only the host knows.

    On Ascend, vllm-ascend's Mooncake uses AscendDirectTransport, which
    resolves a peer's host address to the per-card RoCE addresses through
    `/etc/hccn.conf`. The Ascend container runtime injects the devices and the
    driver but not that file, so without the mount cross-host
    `batch_transfer_sync_read` fails on every rank while same-host transfers
    succeed — and the connector logs the exception, sends its done signal
    anyway and lets decode answer 200 with garbage.
    vllm-ascend's own multi-node guide says it plainly: *"Ensure that the
    hccn.conf file exists in the environment. If using Docker, mount it into
    the container."*

    Declared per recipe rather than mounted for every Ascend deployment: a
    non-PD model on the same cards needs nothing of the kind, and the reason
    this path needs it belongs next to the transport that reads it.
    """

    @model_validator(mode="after")
    def check_port_names_unique(self) -> "PDModeRole":
        names = [port.name for port in self.ports]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate named ports: {duplicates}")
        return self

    def channel(self, target: PDInjectTargetEnum) -> Any:
        """The declaration subtree an inject target renders into. ``args``
        covers the connector descriptor as well: it is rendered into one."""
        if target == PDInjectTargetEnum.ENV:
            return self.env
        if target == PDInjectTargetEnum.FILES:
            return self.files
        return [self.args, self.connector]

    @property
    def port_names(self) -> List[str]:
        return [port.name for port in self.ports]


class PDPeerJSONField(BaseModel):
    """Expand one role's peers into a JSON array or a keyed JSON object."""

    model_config = ConfigDict(extra="forbid")

    each: Literal["encoder", "prefill", "decode"]
    value: str = Field(min_length=1)
    key: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_peer_scope(self) -> "PDPeerJSONField":
        for occurrence in iter_placeholders((self.key, self.value)):
            if not re.fullmatch(
                r"\{\{peer\.(?:ip|port|ports\.[A-Za-z_][A-Za-z_0-9]*)\}\}",
                occurrence,
            ):
                raise ValueError(f"invalid peer placeholder {occurrence}")
        return self


class PDPeerJSONArg(BaseModel):
    """A flag followed by a single JSON argv element assembled from peers."""

    model_config = ConfigDict(extra="forbid")

    flag: str = Field(pattern=r"^--[A-Za-z0-9][A-Za-z_0-9-]*$")
    value: Dict[str, PDPeerJSONField] = Field(min_length=1)


class PDRouterPeers(BaseModel):
    """How the group's peer addresses reach the router's command line."""

    style: PDPeerStyleEnum

    prefill: Dict[str, str] = {}
    """Style-specific rendering: repeated_flag takes {flag, value} with
    {{peer.ip}} / {{peer.port}} per peer; parallel_lists takes {host_flag,
    port_flag}."""

    decode: Dict[str, str] = {}

    json_args: List[PDPeerJSONArg] = []
    """Additional peer arguments appended after the style-specific flags."""

    @property
    def required_roles(self) -> List[str]:
        """Roles whose active endpoints are needed to render the arguments."""
        if self.style == PDPeerStyleEnum.USER_PROVIDED:
            return []
        if self.style == PDPeerStyleEnum.SGLANG_WORKER_URLS:
            return ["prefill", "decode"]
        roles = [role for role in ("prefill", "decode") if getattr(self, role)]
        roles.extend(
            field.each for arg in self.json_args for field in arg.value.values()
        )
        return list(dict.fromkeys(roles))


class PDRouterCapabilities(BaseModel):
    """What the router actually serves.

    Every field defaults to False: an undeclared endpoint must be treated
    as absent, not assumed present. vllm-ascend's proxy example serves neither
    /metrics nor /v1/models, and polling them produces a ~1/s 404 storm in the
    router log plus a permanent false alarm.

    No shipped mode declares these False: every catalog recipe launches a
    first-party router that serves both. The default stays False for `custom`,
    where the router is the user's and nothing is known about it.
    """

    metrics: bool = False
    """Serves a Prometheus exposition. False means health checks degrade to
    process liveness plus a port probe, and the PD-effectiveness ratio
    loses its denominator."""

    models_endpoint: bool = False
    """Serves /v1/models."""

    kv_expired_metric: bool = False
    """The engine side of this mode exports a KV-lease-expiry counter.
    Mirrors ``kv_lease.expired_metric``; the loader asserts they agree."""


class PDMembershipAPI(BaseModel):
    """How a router is told its peer list changed, without restarting it.

    Why this is worth a schema at all: the router is a single replica and the
    gateway's only upstream, so restarting it to re-render peers is a full
    outage for the group. Every change of ratio would cost one. An HTTP
    membership call turns that into no interruption at all.

    **Every field is optional, and all-empty is a legitimate declaration** —
    it means "this router has no such API, fall back to re-render and restart".
    Reading a missing API as a bug would make the fallback path look like a
    failure.

    **Declaring it is not the same as it working**, which is why
    `requires_args` exists. `POST /workers` carries `worker_type`, but the
    single-router path drops that field before it reaches the PD router, which
    then returns a hardcoded "requires specific add_prefill_server or
    add_decode_server methods"; `--enable-igw` routes the call through the
    manager that dispatches on `worker_type`.

    **The flag is in the shipped recipes.** Under `--enable-igw`, `POST
    /workers` with `worker_type` enters the registry and takes traffic, and
    `DELETE` removes a member with a request in flight. A consumer should still
    treat a failed call as "fall back to restart" rather than "the group is
    broken" — that is a property of a single-replica router.

    **An empty `requires_args` is a finding of its own, not an omission.**
    The gateway that fork descends from needs no such flag: its command-line
    peers and its API go through the same registration job, and its PD router
    reads the shared registry per request, so membership works from the start.
    Two routers of shared ancestry disagreeing about this is exactly why the
    declaration is
    per-recipe rather than one rule in code.
    """

    add: Optional[str] = None
    """`"METHOD /path"`, e.g. `"POST /workers"`. Method included because the
    two shapes upstream ships differ in it: a REST resource (`POST /workers`)
    versus an action endpoint (`POST /instances/add`)."""

    remove: Optional[str] = None
    """`"METHOD /path"`, with `{url}` or `{id}` substituted for the peer being
    removed. Both are percent-encoded by the consumer.

    **`{id}` is the one that works whichever way the router names a member.**
    It takes whatever the `probe` reported for that member — the URL where the
    router keys on the address, a registry-generated UUID where it does not —
    so one declaration covers both, and a router of the second kind rejects a
    URL in this position. Use `{url}` only where the router is known to address
    members that way for good."""

    probe: Optional[str] = None
    """Read-back for reconciliation. The one field that is not optional in
    practice: an accepted `add` does not mean the member is in the registry —
    upstream implementations poll the peer first and drop it silently on
    timeout, and the default windows are tuned for small models. Without a
    read-back, a scale-out that quietly failed looks identical to one that
    worked."""

    body: Optional[Dict[str, str]] = None
    """Body template for `add`. Values may carry the same `{{...}}`
    placeholders the rest of the catalog uses — `{{peer.url}}`, `{{peer.ip}}`,
    `{{peer.port}}`, `{{peer.ports.<band>}}`, `{{model_name}}`.

    Two rules the consumer applies, both of which a router refuses the member
    over if they are got wrong:

    * **A bare placeholder keeps its type.** `"{{peer.ports.bootstrap}}"`
      becomes the integer 9002, because upstream declares that field a `u16`
      and answers `invalid type: string "9002", expected u16` otherwise. A
      template with any literal text around it renders to a string, as it must.
    * **A placeholder that does not resolve drops its key.** A decode has no
      bootstrap band, and sending `"bootstrap_port": null` would be a claim
      about a port rather than silence about one. So one `body` can describe
      both roles without a per-role section."""

    role_field: Optional[str] = None
    """Which body key carries the role. Named rather than assumed because it
    is the field the single-router path drops (see the class note), so a
    consumer needs to know what to check for in the read-back."""

    role_values: Optional[Dict[str, str]] = None
    """GPUStack role name -> the value this router expects. Not an identity
    map: a router may call them `prefill`/`decode` or something else, and the
    router role itself has no membership at all."""

    requires_args: List[str] = []
    """Launch flags without which the API exists but does not work. Empty is
    the normal case; a non-empty list means the recipe's `command` must already
    carry them, and a mismatch is a catalog bug rather than a runtime one."""

    @property
    def available(self) -> bool:
        """Whether scale-out can go through the API at all.

        Both `add` and `probe`: an add with no read-back cannot be reconciled,
        and the design's own rule is "send explicitly, read back, fall back to
        restart on failure" — two of those three need this pair.
        """
        return bool(self.add and self.probe)


class PDTunableArg(BaseModel):
    """One router flag the deployment may legitimately change.

    Declared rather than inferred because the alternative — a hardcoded list
    of "flags a user may touch" — has to be edited in Python every time a
    recipe is added, which is the thing the catalog exists to avoid.

    ``options`` and ``min`` / ``max`` are for rendering, not enforcement: they
    let a form offer a select or a bounded number field instead of a bare text
    box. A value outside them is still submitted — the two shipped routers
    disagree about their own strategy sets between wheel and repository at the
    same version number, so a closed list here would forbid a flag the
    installed binary accepts.
    """

    flag: str
    """Long form with the dashes, e.g. ``--decode-policy``."""
    default: Optional[str] = None
    """What the catalog passes when the deployment says nothing. Rendered into
    the command, so it is also what the read-only view shows."""
    options: List[str] = []
    """Known-good values, for a select. Advisory — see the class docstring."""
    value_type: Literal["string", "int", "float"] = "string"
    min: Optional[float] = None
    max: Optional[float] = None
    description: Optional[str] = None

    @property
    def tokens(self) -> List[str]:
        """The flag and its default, as command tokens. Empty when there is no
        default: a declared knob with nothing to pass is a knob, not an
        argument."""
        return [self.flag, self.default] if self.default is not None else []


class PDRouter(BaseModel):
    """The router role of a mode. There is no universal router — the
    catalog format is what generalizes, not the binary.

    **The invocation is declared in three parts, not one string.** They mean
    three different things to the deployment, and a single ``command`` list
    could not say which was which:

    ``entrypoint``
        Which executable inside the image. Same image as the model's — the
        difference between a router and an engine is the binary, not the
        image — so this is the one line that says what actually runs.
    ``connection_args``
        Addresses, ports and the transport handshake. Rendered from placement
        facts the deployment does not have, so GPUStack fills them in — but a
        deployment may now override one by setting the same flag, which is
        appended after the declared command and wins by last-wins, exactly as
        for ``tunable_args``. What stays refused is a peer flag: ``--prefill``
        and ``--decode`` are ``action="append"`` in both shipped routers, so a
        second one does not replace the injected peer, it adds a phantom one
        the router then forwards to.
    ``tunable_args``
        Strategy and resilience defaults. Overridable, because repeated flags
        are last-wins for every one of them (verified against both wheels:
        ``--decode-policy round_robin --decode-policy cache_aware`` parses to
        ``cache_aware``). A deployment's own parameters are appended after
        these, which is what makes "append" and "override" the same gesture.

    ``command`` stays readable as the whole invocation — it is composed from
    the three parts at load time, so every existing consumer (the renderer, the
    read-only view) keeps seeing one list.
    """

    protocol: PDRouterProtocolEnum
    adapter: Optional[Literal["motor_v1"]] = None

    image: Optional[str] = None
    ports: List[PDPortSpec] = []
    entrypoint: List[str] = []
    connection_args: List[str] = []
    tunable_args: List[PDTunableArg] = []
    command: List[str] = []
    """The full invocation. Composed from the three parts above unless given
    directly; giving both is refused at load time, because then two places
    would describe the same command line and only one of them would be read."""
    env: Dict[str, str] = {}
    """Environment a router needs in order to start at all.

    Not an injection channel like a role's — see ``channel`` — but part of the
    invocation, in the same sense the command is: values that decide whether
    the binary comes up, not values that configure KV transfer. vllm-ascend's
    proxy is the case that forced it. Its first import reaches
    ``vllm.logger``, which pulls in torch and then torch_npu, and torch_npu
    raises without an accelerator visible:

        RuntimeError: Failed to load the backend extension: torch_npu

    A router is ``cpu_only`` by design, so this lands on exactly the role that
    must not hold a card. ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` is the upstream
    escape hatch and was measured to fix it. Declaring it here keeps
    "which router needs what to boot" in the same file as the rest of that
    router's contract; the alternative was a user typing it on a role whose
    other fields GPUStack fills in.
    """

    peers: Optional[PDRouterPeers] = None
    capabilities: PDRouterCapabilities = PDRouterCapabilities()
    membership_api: PDMembershipAPI = PDMembershipAPI()
    membership_update: PDRouterMembershipUpdateEnum = (
        PDRouterMembershipUpdateEnum.MANUAL
    )
    """Dynamic uses the API; restart re-renders a managed router;
    manual leaves peer configuration to the operator."""

    @property
    def membership_api_usable(self) -> bool:
        """Whether scale-out can go through the API *as this recipe launches it*.

        An API declaration alone is insufficient: some builds require a launch
        flag before the endpoints are reachable. A recipe declaring dynamic
        updates must launch those flags, while manual/restart recipes may keep
        an API declaration for reference without using it.
        """
        if not self.membership_api.available:
            return False
        rendered = " ".join(self.command or [])
        return all(flag in rendered for flag in self.membership_api.requires_args)

    health_path: Optional[str] = None
    """None means the router serves no health endpoint, so readiness falls
    back to process liveness."""

    @property
    def vllm_kv_events(self) -> bool:
        """Detect the managed native vLLM Events invocation compiled by the feature."""
        from gpustack.utils.command import find_last_parameter

        if self.protocol != PDRouterProtocolEnum.TWO_HOP:
            return False
        if "--enable-igw" in self.connection_args:
            return (
                find_last_parameter(self.connection_args, ["policy"], tokenized=True)
                == "kv_aware"
            )
        return (
            "--epd-config" in self.platform_owned_flags
            and find_last_parameter(
                self.connection_args, ["prefill-policy"], tokenized=True
            )
            == "kv_aware"
        )

    @property
    def sglang_kv_events(self) -> bool:
        """Whether this native SGLang launch consumes published KV events."""
        return bool(
            self.peers
            and self.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS
            and "--tokenizer-path" in self.connection_args
        )

    @property
    def platform_owned_flags(self) -> List[str]:
        """Peer flags generated from the active placement by default.

        A recipe declares each flag in the peer section. A deployment may
        replace or suppress it, in which case the renderer omits the generated
        values so repeatable peer flags do not add extra upstreams.
        """
        flags: List[str] = []
        if self.peers is not None:
            if self.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS:
                return ["--worker-urls"]
            for spec in (self.peers.prefill, self.peers.decode):
                for key in ("flag", "host_flag", "port_flag"):
                    value = spec.get(key)
                    if value and value.startswith("--"):
                        flags.append(value)
            flags.extend(arg.flag for arg in self.peers.json_args)
        return flags

    @model_validator(mode="after")
    def compose_command(self) -> "PDRouter":
        """Build ``command`` from the three declared parts.

        Runs before ``check_user_provided`` reads ``command``, which is why the
        composition lives in its own validator rather than inside that one:
        field validators run in declaration order, and the check needs a
        composed value to check.
        """
        parts = self.entrypoint + self.connection_args
        for arg in self.tunable_args:
            parts.extend(arg.tokens)
        # Equal is not "both": `model_dump()` emits the parts *and* the
        # composed command, and the endpoint serves that dump back — so
        # re-validating one's own output has to be a no-op. Only a `command`
        # that disagrees with the parts is two descriptions of one command
        # line, and only that is worth refusing.
        if parts and self.command and self.command != parts:
            raise ValueError(
                "a router's `command` disagrees with its entrypoint / "
                "connection_args / tunable_args — declare the invocation in "
                "one place, because only one of the two would be read"
            )
        if parts:
            self.command = parts
        flags = [arg.flag for arg in self.tunable_args]
        duplicates = sorted({flag for flag in flags if flags.count(flag) > 1})
        if duplicates:
            raise ValueError(f"duplicate tunable flags on the router: {duplicates}")
        overlap = sorted(set(flags) & set(self.platform_owned_flags))
        if overlap:
            raise ValueError(
                f"flags declared both platform-owned and tunable: {overlap}. "
                "Declare each generated peer flag only under peers."
            )
        return self

    @model_validator(mode="after")
    def check_user_provided(self) -> "PDRouter":
        user_provided = self.protocol == PDRouterProtocolEnum.USER_PROVIDED
        if user_provided and (self.command or self.image or self.ports):
            raise ValueError(
                "a user_provided router takes its image, command and ports "
                "from the role spec, so the catalog must not declare them"
            )
        if not user_provided and not self.command:
            raise ValueError(f"a {self.protocol.value} router needs a command")
        if not user_provided and self.peers is None:
            raise ValueError(
                f"a {self.protocol.value} router needs a peers declaration"
            )
        names = [port.name for port in self.ports]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate named ports on the router: {duplicates}")
        return self

    @model_validator(mode="after")
    def check_membership_update(self) -> "PDRouter":
        if (
            self.membership_update == PDRouterMembershipUpdateEnum.DYNAMIC
            and not self.membership_api_usable
        ):
            raise ValueError("dynamic membership requires a usable membership API")
        if (
            self.membership_update == PDRouterMembershipUpdateEnum.RESTART
            and self.protocol == PDRouterProtocolEnum.USER_PROVIDED
        ):
            raise ValueError("restart membership requires a managed router")
        return self

    @model_validator(mode="after")
    def check_sglang_worker_urls(self) -> "PDRouter":
        peers = self.peers
        if peers is None or peers.style != PDPeerStyleEnum.SGLANG_WORKER_URLS:
            return self
        if (
            self.protocol != PDRouterProtocolEnum.SAME_DISPATCH
            or self.membership_update != PDRouterMembershipUpdateEnum.RESTART
            or self.health_path != "/readyz"
            or peers.prefill
            or peers.decode
            or peers.json_args
        ):
            raise ValueError("native SGLang Router uses static workers and /readyz")
        if any(arg.split("=", 1)[0] == "--worker-urls" for arg in self.command):
            raise ValueError("native SGLang Router worker URLs come from placement")
        return self

    @model_validator(mode="after")
    def check_json_peer_args(self) -> "PDRouter":
        if self.peers is None or not self.peers.json_args:
            return self
        if (
            self.protocol == PDRouterProtocolEnum.USER_PROVIDED
            or self.peers.style == PDPeerStyleEnum.USER_PROVIDED
            or self.membership_update == PDRouterMembershipUpdateEnum.DYNAMIC
        ):
            raise ValueError("JSON peer arguments require managed static membership")

        owned_flags = self.platform_owned_flags
        command_flags = {token.partition("=")[0] for token in self.command}
        for arg in self.peers.json_args:
            if owned_flags.count(arg.flag) > 1:
                raise ValueError(
                    f"JSON peer flag '{arg.flag}' is declared more than once"
                )
            if arg.flag in command_flags:
                raise ValueError(
                    f"JSON peer flag '{arg.flag}' is already declared in the "
                    "router command"
                )
        return self

    def channel(self, target: PDInjectTargetEnum) -> Any:
        """A router is mostly a command line: the peer templates are part of
        the args, and it writes no files. Its ``env`` is answered here so that
        a router port band declared ``inject_to: env`` is cross-checked like
        any other — the env reaches the container through the router's
        workload rather than through the injector, but a band that names
        itself there is still consumed there."""
        if target == PDInjectTargetEnum.FILES and self.adapter == "motor_v1":
            # The adapter writes these named ports into its private configuration.
            return {
                "management": "{{ports.management}}",
                "prometheus": "{{ports.prometheus}}",
            }
        if target == PDInjectTargetEnum.ENV:
            return self.env
        if target == PDInjectTargetEnum.FILES:
            return {}
        return [self.command, self.peers]

    @property
    def port_names(self) -> List[str]:
        return [port.name for port in self.ports]


class PDRouterVariant(BaseModel):
    """Version-scoped router override for a PD mode."""

    backend_versions: str
    router: PDRouter

    @field_validator("backend_versions")
    @classmethod
    def check_backend_versions(cls, value: str) -> str:
        from gpustack.utils.version import version_range_relation

        if version_range_relation("0", value) is None:
            raise ValueError(f"invalid backend_versions range {value!r}")
        return value


_LEADING_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)+)")


def _normalize_router_version(version_str: str) -> str:
    """Match prereleases and custom version keys by their base release."""
    value = version_str.strip()
    if value.lower().endswith("-custom"):
        value = value[:-7]
    try:
        return Version(value).base_version
    except InvalidVersion:
        match = _LEADING_VERSION_RE.match(value)
        return match.group(1) if match else value


def _runner_image_version(image: str) -> Optional[str]:
    """Extract the SGLang version from a stock or mirrored runner tag."""
    from gpustack_runner import DockerImage, parse_image

    image_ref = image.split("@", 1)[0]
    try:
        parsed = DockerImage.from_string(image_ref)
        if parsed is None:
            parts = parse_image(image_ref)
            if parts and parts[2] == "runner" and parts[3]:
                parsed = DockerImage.from_string(f"gpustack/runner:{parts[3]}")
    except ValueError:
        return None
    if parsed is not None and parsed.service == "sglang" and parsed.service_version:
        return str(parsed.service_version)
    return None


def _non_empty_str(value: Any) -> Optional[str]:
    return (str(value).strip() or None) if value is not None else None


def _first_pd_image_version(*objects: Any) -> Tuple[Optional[str], Optional[str]]:
    for obj in objects:
        image = _non_empty_str(getattr(obj, "image_name", None))
        if image and (version := _runner_image_version(image)):
            return version, image
    return None, None


def _first_pd_declared_version(*objects: Any) -> Optional[str]:
    for obj in objects:
        if version := _non_empty_str(getattr(obj, "backend_version", None)):
            return version
    return None


def pd_model_backend_selection(model: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return the router's SGLang version and the image it came from, if any.

    An independent router backend owns its image and version. An inheriting
    router can also use model-level launch settings. Engine role settings
    provide a fallback when the router has neither an image nor a version.
    """
    selection = getattr(model, "_pd_router_backend_selection", None)
    if selection is not None:
        return selection
    roles = {
        getattr(role, "name", None): role
        for role in getattr(model, "roles", None) or []
    }
    router = roles.get("router")
    inherited_model = (
        None if _non_empty_str(getattr(router, "backend", None)) else model
    )
    image = _non_empty_str(getattr(router, "image_name", None)) or _non_empty_str(
        getattr(inherited_model, "image_name", None)
    )
    if image and (version := _runner_image_version(image)):
        return version, image
    if version := _first_pd_declared_version(router, inherited_model):
        return version, None
    if image:
        return None, None

    engines = (roles.get("prefill"), roles.get("decode"))
    version, engine_image = _first_pd_image_version(*engines)
    if version is not None:
        return version, engine_image
    return _first_pd_declared_version(*engines), None


def pd_model_backend_version(
    model: Any, backend_version: Optional[str] = None
) -> Optional[str]:
    """Resolve the engine version used to select a PD mode's router variant."""
    return _non_empty_str(backend_version) or pd_model_backend_selection(model)[0]


class PDTensorParallelPairingEnum(str, Enum):
    """Deprecated tensor-parallel policy values retained for PD mode API compatibility."""

    DECODE_GE_PREFILL = "decode_ge_prefill"
    PREFILL_GE_DECODE = "prefill_ge_decode"
    ANY = "any"


class PDPairing(BaseModel):
    """Compatibility settings for existing PD mode recipes and API clients.

    The deprecated `tensor_parallel` field is ignored. The inference engine
    and its KV connector validate the TP topology.
    """

    tensor_parallel: PDTensorParallelPairingEnum = PDTensorParallelPairingEnum.ANY


class PDNetDevicePlaneEnum(str, Enum):
    """What the NIC `{{net_device}}` names actually carries in this recipe.

    The placeholder is one name injected into variables of two different
    natures, and the right answer differs by *kind*, not by degree:

    - **data** — `UCX_NET_DEVICES` (both NIXL recipes). This NIC moves the KV
      bytes. The management NIC is usually the wrong fabric, and picking it
      silently fails at the far end of the handshake with `NIXL_ERR_BACKEND`,
      so a multi-NIC host must refuse to guess and ask for `kv_transfer_ifname`.
    - **control** — `HCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` /
      `TP_SOCKET_IFNAME` (`vllm-ascend-mooncake`). These carry the handshake
      sockets only; the data plane rides the cards' own RoCE ports, which the
      host stack never sees. The answer is not a guess at all: `HCCL_IF_IP` is
      the worker's registration IP, HCCL requires it to sit on the NIC named by
      `HCCL_SOCKET_IFNAME`, and `Worker.ifname` is *by definition* the NIC that
      carries worker->server traffic. Refusing to derive it there costs an
      operator a mandatory manual value AND adds a failure mode — a hand-typed
      NIC that does not hold `HCCL_IF_IP` is harder to diagnose than a wrong
      card. On an Ascend host the 25G ports physically on the RDMA card look
      like the knowledgeable choice, while the right answer is the management
      NIC.

    Declared per recipe rather than branched on the mode name in code: the next
    Ascend-family recipe would be missed by an if-else and silently inherit the
    refusal.
    """

    DATA = "data"
    CONTROL = "control"


class PDMode(BaseModel):
    """One disaggregation recipe: engine, KV connector and router.

    The user picks one of these from a single dropdown; every
    connection-state parameter (connector, ports, handshake variables)
    comes from here and none of it reaches the form.
    """

    name: str
    """Must equal a ``PDModeEnum`` value verbatim — the catalog is looked up
    by it. The loader asserts the two sets are equal at load time."""

    display_name: Optional[str] = None
    description: Optional[str] = None

    backends: List[str] = []
    """Inference backends this recipe may be injected into, in
    ``BackendEnum`` spelling. A recipe expands into one engine's connector
    config, so a role on another engine would be handed configuration it
    cannot read. Empty means unconstrained (only ``custom``, which injects
    nothing). Request validation reads this, and nothing restates it."""

    backend_versions: Optional[str] = None
    """Engine versions this recipe is known to work against, in
    ``version_in_range`` spelling (e.g. ``">=0.5.7"``).

    **Reported, never refused** — unlike a cache provider's ``versions``, which
    is ENFORCED, with a 400 at ``create_model``. That one can be, because
    an out-of-range engine there is handed injected args it cannot parse and
    never starts, so the refusal costs a deployment that was not going to run.
    A recipe's floor is different in kind: the group runs either way, and the
    number may belong to a self-built image whose private version carries the
    fix. So a version outside this range sets the
    ``engine_version_below_recipe_floor`` degradation on the model and nothing
    is rejected.

    It is not decorative either. The ``>=0.5.7`` on the SGLang recipes exists
    because a member's id became a registry-minted UUID at that version, so an
    older build answers 400 to ``DELETE /workers/{url}`` and a scaled-down
    member keeps taking traffic.

    Unparseable and unpinned versions fail open, the same way the cache check
    does: the marker is set only for a version positively shown to be out of
    range. None means the recipe declares no floor, never "any version is
    fine"."""

    gpu_filters: Optional[GPUFilters] = None
    """Which accelerators this recipe may be injected into.

    A positive declaration is the only shape that expresses both directions.
    An "unconstrained or not declared" sentinel could say "Ascend only" but not
    "NVIDIA only", and since no AMD recipe ships that gap is a real defect:
    three NVIDIA recipes would be offered on AMD clusters.

    ``None`` is reserved for ``custom``, which injects nothing and must stay
    selectable on every accelerator -- an unsupported pair means "no built-in
    recipe", never "no PD".
    """

    transport: Optional[str] = None
    """The KV transport this recipe uses, e.g. "NIXL" or "Mooncake".

    Separate from ``display_name`` because the two are read in different
    places. The picker lists recipes for several engines side by side, so
    there it has to say *which* NIXL ("vLLM + NIXL" vs "SGLang + NIXL"). The
    derived one-liner is shown after the engine has already been chosen and
    named, so repeating it there is noise -- the only new fact is the
    transport.

    None for ``custom``, which has no transport of its own: the user supplies
    the connector.
    """

    preferred: bool = False
    """Pick this one when several recipes fit the same engine and accelerator.

    Exactly one cell needs it today: SGLang on NVIDIA, where Mooncake and NIXL
    both work and Mooncake is the answer. Keeping the tie-break in the catalog
    means neither the API nor the UI has to hold a "which one is better" rule.
    """

    roles: Dict[str, PDModeRole] = {}
    """Engine roles by name. Empty injects nothing (``custom``). Role names
    are deliberately unconstrained here: the API validation layer decides
    which roles are admissible, so opening up encoder / draft later stays a
    validation change, not a catalog schema change."""

    cache_services: Optional[List[PDCacheService]] = None
    """Allowed shared-cache recipes. None delegates compatibility to the
    provider; an empty list supports no shared cache."""

    in_process_cache_versions: Optional[str] = None
    """Known compatible local-cache engine range; explicit versions are advisory."""

    connector_variants: Dict[str, str] = {}
    """Model KV layout -> connector implementation, shared by P and D."""
    default_connector_variant: Optional[str] = None
    """Required when variants are declared, for unreadable model KV layouts."""

    router: Optional[PDRouter] = None
    router_variants: List[PDRouterVariant] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    """Version-scoped alternatives for deployments without a resolved recipe."""

    kv_lease: Optional[PDKVLease] = None
    """Resolved by the loader from the catalog's per-connector registry.
    None means GPUStack configures no window (``custom``)."""

    transfer_metrics: Optional[PDTransferMetrics] = None
    """Resolved by the loader from the same connector id ``kv_lease``
    names — the connector identifies the transport, and the transport is
    what decides both the lease window and the counters. None means the
    mode has no connector GPUStack knows (``custom``), so PD effectiveness
    is not measurable for it."""

    pairing: PDPairing = PDPairing()
    """The engine owns tensor-parallel pairing validation."""

    net_device_plane: PDNetDevicePlaneEnum = PDNetDevicePlaneEnum.DATA
    """Which plane this recipe's ``{{net_device}}`` rides — see
    ``PDNetDevicePlaneEnum``.

    The default is ``data`` because that is the stricter of the two: a recipe
    that forgets to declare its plane keeps the multi-NIC refusal, which costs
    an operator one ``kv_transfer_ifname``. The reverse default would put KV bytes on
    the management NIC of every unclassified recipe."""

    def role(self, name: str) -> Optional[PDModeRole]:
        return self.roles.get(name)

    def router_for_version(
        self, backend_version: Optional[str] = None
    ) -> Optional[PDRouter]:
        """Return the first router variant matching the backend version."""
        if backend_version and self.router_variants:
            from gpustack.utils.version import version_in_range

            normalized = _normalize_router_version(backend_version)
            for variant in self.router_variants:
                matched = version_in_range(normalized, variant.backend_versions)
                if matched is True:
                    return variant.router
                if matched is None:
                    logger.debug(
                        "Could not parse PD backend version %r (normalized %r) "
                        "against router variant range %r for mode '%s'; "
                        "falling back to default router",
                        backend_version,
                        normalized,
                        variant.backend_versions,
                        self.name,
                    )
                    break
        return self.router

    def router_for_model(
        self, model: Any, backend_version: Optional[str] = None
    ) -> Optional[PDRouter]:
        """Return the router configuration for a model deployment."""
        if not self.router_variants:
            return self.router
        return self.router_for_version(pd_model_backend_version(model, backend_version))

    def all_routers(self) -> Iterator[Tuple[str, PDRouter]]:
        """Yield the default and versioned routers with their declaration labels."""
        if self.router is not None:
            yield "router", self.router
        for index, variant in enumerate(self.router_variants):
            yield f"router_variants[{index}]", variant.router

    def cache_service(self, provider: str) -> Optional[PDCacheService]:
        return next(
            (item for item in self.cache_services or [] if item.provider == provider),
            None,
        )

    def cache_service_role(
        self, provider: str, role: Optional[str]
    ) -> Optional[PDCacheServiceRole]:
        """Return the provider's Store connector settings for a PD role."""
        recipe = self.cache_service(provider)
        return recipe.roles.get(role) if recipe and role else None

    def cache_service_reason(self, provider: str, role: Optional[str]) -> Optional[str]:
        """Explain unsupported providers or roles; version ranges are advisory."""
        if self.cache_services is None:
            return None
        recipe = self.cache_service(provider)
        if recipe is None:
            return f"PD mode '{self.name}' does not support cache provider '{provider}'"
        if role is not None and role not in recipe.roles:
            return f"PD mode '{self.name}' does not support {provider} on role '{role}'"
        return None

    @model_validator(mode="after")
    def check_cache_services(self) -> "PDMode":
        providers = [item.provider for item in self.cache_services or []]
        if len(providers) != len(set(providers)):
            raise ValueError("cache_services contains duplicate providers")
        for item in self.cache_services or []:
            if set(item.roles) - set(self.roles):
                raise ValueError(f"cache provider {item.provider} names unknown roles")
        if (
            self.connector_variants or self.default_connector_variant is not None
        ) and self.default_connector_variant not in self.connector_variants:
            raise ValueError(
                "default_connector_variant must name a declared connector variant"
            )
        return self

    @model_validator(mode="after")
    def check_templates(self) -> "PDMode":
        """Reject a declaration whose placeholders cannot resolve.

        Structural only, on purpose: there is no allowlist of placeholder
        names, because a new engine needing a new variable must stay a YAML
        change. What is checked is that every placeholder is well formed,
        that {{ports.<name>}} names a band the same declaration allocates
        and appears in the channel the band declares, and that
        {{roles.<role>...}} names a role the mode declares.
        """
        declared_roles = set(self.roles)
        for scope, holder, allocated in self._template_holders():
            for occurrence in iter_placeholders(holder):
                if not _PLACEHOLDER.match(occurrence):
                    raise ValueError(
                        f"{scope}: malformed placeholder {occurrence} "
                        "(dotted identifiers only, no inner spaces)"
                    )
                parts = occurrence[2:-2].split(".")
                if parts[0] == "roles":
                    if len(parts) != 3:
                        raise ValueError(
                            f"{scope}: cross-role reference {occurrence} must be "
                            "{{roles.<role>.<field>}}"
                        )
                    if parts[1] not in declared_roles:
                        raise ValueError(
                            f"{scope}: cross-role reference {occurrence} names "
                            f"undeclared role '{parts[1]}'"
                        )
                elif parts[0] == "ports":
                    if len(parts) not in (2, 3) or (
                        len(parts) == 3 and parts[2] != "count"
                    ):
                        raise ValueError(
                            f"{scope}: port reference {occurrence} must be "
                            "{{ports.<name>}} or {{ports.<name>.count}}"
                        )
                    # A router reads another role's band (SGLang's router
                    # takes prefill's bootstrap port as a positional
                    # argument), so the band only has to exist somewhere in
                    # the mode.
                    if parts[1] not in allocated:
                        raise ValueError(
                            f"{scope}: {occurrence} references a port band "
                            "nothing in this mode allocates"
                        )
            # And every allocated band must be consumed where it says it is:
            # an unreferenced band is a port taken out of a 64-port pool for
            # nothing, and a band referenced from the wrong channel is the
            # NIXL-vs-Mooncake mistake this schema exists to prevent.
            for spec in holder.ports:
                references = {
                    "{{ports." + spec.name + "}}",
                    "{{ports." + spec.name + ".count}}",
                }
                found = set(iter_placeholders(holder.channel(spec.inject_to)))
                if not references & found:
                    raise ValueError(
                        f"{scope}: port band '{spec.name}' declares inject_to "
                        f"'{spec.inject_to.value}' but nothing there references it"
                    )
        return self

    @model_validator(mode="after")
    def check_membership_body_bands(self) -> "PDMode":
        """A membership body may only name a port band some role allocates.

        Checked here rather than left to runtime because this is the one
        template whose failure is *silent*. Everywhere else an unresolved
        placeholder reaches the process verbatim and the engine dies with it in
        the message; a membership value that cannot resolve is dropped from the
        body instead, deliberately — that is what lets one ``body`` serve a
        prefill that has a bootstrap band and a decode that has none. So a
        typo'd band name would not fail, it would register a prefill without
        its ``bootstrap_port``, and every request routed to that member would
        hang with nothing anywhere saying why.
        """
        allocated = {port.name for role in self.roles.values() for port in role.ports}
        for scope, router in self.all_routers():
            for key, template in (router.membership_api.body or {}).items():
                for occurrence in iter_placeholders(str(template)):
                    parts = occurrence[2:-2].split(".")
                    if parts[:2] == ["peer", "ports"] and (
                        len(parts) != 3 or parts[2] not in allocated
                    ):
                        raise ValueError(
                            f"{scope} membership_api.body['{key}']: {occurrence} "
                            "references a port band nothing in this mode allocates"
                        )
        return self

    @model_validator(mode="after")
    def check_json_peer_bands(self) -> "PDMode":
        for scope, router in self.all_routers():
            if router.peers is None:
                continue
            for arg in router.peers.json_args:
                for name, field in arg.value.items():
                    role = self.roles.get(field.each)
                    label = f"{scope}: JSON peer field '{name}'"
                    if role is None:
                        raise ValueError(f"{label} uses undeclared role '{field.each}'")
                    for occurrence in iter_placeholders((field.key, field.value)):
                        parts = occurrence[2:-2].split(".")
                        if len(parts) == 3 and parts[2] not in role.port_names:
                            raise ValueError(
                                f"{label} uses role '{field.each}', which does not "
                                f"allocate port '{parts[2]}'"
                            )
        return self

    def _template_holders(self):
        role_ports = {port.name for role in self.roles.values() for port in role.ports}
        for name, role in self.roles.items():
            yield f"role '{name}'", role, role_ports
        for scope, router in self.all_routers():
            yield scope, router, role_ports | {port.name for port in router.ports}


class PDFeatureRoleRequirement(BaseModel):
    model_config = ConfigDict(extra='forbid')

    capabilities: List[str] = Field(default_factory=list)


class PDFeatureRequirements(BaseModel):
    model_config = ConfigDict(extra='forbid')

    versions: Dict[str, str] = Field(default_factory=dict)
    roles: Dict[str, PDFeatureRoleRequirement] = Field(default_factory=dict)


class PDFeatureRoleAdditions(BaseModel):
    model_config = ConfigDict(extra='forbid')

    args: List[str] = Field(default_factory=list)
    connection_args: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    ports: List[PDPortSpec] = Field(default_factory=list)
    files: Dict[str, str] = Field(default_factory=dict)


class PDFeatureRoleRemovals(BaseModel):
    model_config = ConfigDict(extra='forbid')

    args: List[str] = Field(default_factory=list)
    connection_args: List[str] = Field(default_factory=list)
    env: List[str] = Field(default_factory=list)
    ports: List[str] = Field(default_factory=list)
    files: List[str] = Field(default_factory=list)


class PDFeatureAdditions(BaseModel):
    model_config = ConfigDict(extra='forbid')

    roles: Dict[str, PDFeatureRoleAdditions] = Field(default_factory=dict)


class PDFeatureRemovals(BaseModel):
    model_config = ConfigDict(extra='forbid')

    roles: Dict[str, PDFeatureRoleRemovals] = Field(default_factory=dict)


class PDFeatureCondition(BaseModel):
    model_config = ConfigDict(extra='forbid')

    router_flags: List[str] = Field(default_factory=list)
    versions: Dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def check_non_empty(self) -> 'PDFeatureCondition':
        if not self.router_flags and not self.versions:
            raise ValueError('feature when.if must declare router_flags or versions')
        return self


class PDFeatureWhenClause(BaseModel):
    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    condition: PDFeatureCondition = Field(alias='if')
    add: PDFeatureAdditions = Field(default_factory=PDFeatureAdditions)
    remove: PDFeatureRemovals = Field(default_factory=PDFeatureRemovals)


class PDRecipeFeature(BaseModel):
    model_config = ConfigDict(extra='forbid')

    requires: PDFeatureRequirements = Field(default_factory=PDFeatureRequirements)
    add: PDFeatureAdditions = Field(default_factory=PDFeatureAdditions)
    remove: PDFeatureRemovals = Field(default_factory=PDFeatureRemovals)
    when: List[PDFeatureWhenClause] = Field(default_factory=list)


def parse_vllm_stock_kv_router_versions(value: str) -> SpecifierSet:
    """Parse and validate a non-empty PEP 440 specifier for stock vLLM KV Router."""
    try:
        specifiers = SpecifierSet(value, prereleases=False)
    except InvalidSpecifier as exc:
        raise ValueError(f'invalid vLLM stock KV Router range {value!r}') from exc
    if not specifiers:
        raise ValueError('invalid vLLM stock KV Router range: empty specifier')
    return specifiers


def matches_vllm_stock_kv_router_version(
    router_version: Optional[str],
    version_range: Optional[str],
) -> bool:
    """Check whether a Router version matches a stock KV discovery specifier."""
    if not router_version or not version_range:
        return False
    try:
        return parse_vllm_stock_kv_router_versions(version_range).contains(
            router_version, prereleases=False
        )
    except (InvalidVersion, ValueError):
        return False


class PDRecipe(BaseModel):
    model_config = ConfigDict(extra='forbid')

    topology: Literal['pd', 'epd']
    router: str
    default: bool = False
    status: Literal['active', 'deprecated'] = 'active'
    note: Optional[str] = None
    requires: Dict[str, str] = Field(default_factory=dict)
    features: Dict[str, PDRecipeFeature] = Field(default_factory=dict)
    motor_images: List[MotorRecipeImage] = Field(default_factory=list)
    vllm_stock_kv_router_versions: Optional[str] = None
    """Version specifier for new Router selections using stock KV discovery."""
    mode_spec: PDMode

    @field_validator('vllm_stock_kv_router_versions')
    @classmethod
    def validate_vllm_stock_kv_router_versions(
        cls, value: Optional[str]
    ) -> Optional[str]:
        if value is None:
            return None
        parse_vllm_stock_kv_router_versions(value)
        return value

    @model_validator(mode='after')
    def validate_motor_images(self) -> 'PDRecipe':
        if self.motor_images and self.router != 'MindIE-Motor':
            raise ValueError('Motor image coverage requires a MindIE-Motor recipe')
        if len({image.coordinates for image in self.motor_images}) != len(
            self.motor_images
        ):
            raise ValueError('duplicate Motor release variant in recipe')
        return self


class PDModeCatalog(BaseModel):
    """The whole catalog document.

    ``kv_leases`` is keyed by connector and is the source each mode's
    resolved ``kv_lease`` came from. It survives resolution because an entry
    can legitimately have no mode: MoRIIO's window is on the record even
    though no shipped recipe uses it and GPUStack cannot change it.
    """

    kv_leases: Dict[str, PDKVLease] = {}
    composed_cache: Dict[str, PDComposedCache] = {}
    """Keyed by backend. An engine with no entry composes without a declared
    requirement; absence leaves connector requirements to the mode recipe."""

    pairing_toggles: List[PDPairingToggle] = []
    """Boolean engine switches both roles must agree on, across every mode of
    the backend that declares them."""

    kv_transfer_metrics: Dict[str, PDTransferMetrics] = {}
    """Keyed by the same connector id as ``kv_leases``, and required to
    cover every connector that appears there: an entry whose fields are all
    null explicitly declares unavailable metrics. A missing entry would
    read identically at runtime without documenting the connector's support."""

    modes: List[PDMode] = []
    recipes: Dict[str, List[PDRecipe]] = Field(default_factory=dict)

    def mode(self, name: str) -> Optional[PDMode]:
        for mode in self.modes:
            if mode.name.lower() == (name or "").lower():
                return mode
        return None
