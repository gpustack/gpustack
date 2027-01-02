"""Configurable environment variables for GPUStack."""

import logging
import os
from typing import List, Optional, Set

# Memory profiling is independent of the log level because tracing allocations
# adds overhead to normal debug sessions.
DEBUG_ENABLE_TRACEMALLOC = (
    os.getenv("GPUSTACK_DEBUG_ENABLE_TRACEMALLOC", "false").lower() == "true"
)

# Only the server parses this setting. Workers keep their interpreter thresholds.
SERVER_GC_THRESHOLD2 = os.getenv("GPUSTACK_SERVER_GC_THRESHOLD2")
SERVER_UVICORN_BACKLOG = int(os.getenv("GPUSTACK_SERVER_UVICORN_BACKLOG", 2048))

# Database configuration
DB_ECHO = os.getenv("GPUSTACK_DB_ECHO", "false").lower() == "true"
# Diagnostic: when non-empty, every executed SQL whose text contains this
# substring gets its Python call stack logged once per distinct call site
# (deduplicated), so a high-frequency query can be attributed to its caller
# without drowning the log. Empty (default) disables the check entirely.
DB_TRACE_SQL_SUBSTR = os.getenv("GPUSTACK_DB_TRACE_SQL_SUBSTR", "")
DB_POOL_SIZE = int(os.getenv("GPUSTACK_DB_POOL_SIZE", 30))
DB_MAX_OVERFLOW = int(os.getenv("GPUSTACK_DB_MAX_OVERFLOW", 20))
DB_POOL_TIMEOUT = int(os.getenv("GPUSTACK_DB_POOL_TIMEOUT", 30))

# How many models may reconcile at once. Each reconcile holds a session for
# its whole pass, so without a bound the ceiling is the number of models: the
# controller's event subscription replays one CREATED per row on start-up, and
# nothing in that loop yields, so every model's task is created in a single
# tick. Past `DB_POOL_SIZE + DB_MAX_OVERFLOW` the pool stops handing out
# connections and starts timing out -- shared with the API, so a reconcile
# storm takes request handling down with it.
#
# Well under the pool so reconciles cannot be what exhausts it, and in the
# same range as the other bounded fan-outs here (the metrics querier's 8, the
# worker registration gate's 10).
MODEL_RECONCILE_CONCURRENCY = int(os.getenv("GPUSTACK_MODEL_RECONCILE_CONCURRENCY", 8))
# Bound how long a pooled connection may be reused so a node that a database
# failover demoted cannot be talked to forever. SQLAlchemy's default is -1,
# meaning a connection is never recycled; 1800 matches the prevailing default
# for pooled connection lifetime (HikariCP's maxLifetime). 0 disables it.
DB_POOL_RECYCLE = int(os.getenv("GPUSTACK_DB_POOL_RECYCLE", 1800))
# Backstop against leaked/long-held sessions accumulating as Postgres
# "idle in transaction" connections and exhausting the pool (#5678). Only
# fires while a transaction is open and idle -- an actively-running query,
# however long, is never affected. 0 disables it. Ignored for non-Postgres
# backends.
DB_IDLE_IN_TRANSACTION_SESSION_TIMEOUT_SECONDS = int(
    os.getenv("GPUSTACK_DB_IDLE_IN_TRANSACTION_SESSION_TIMEOUT_SECONDS", 8 * 3600)
)

# Proxy configuration
#
# The inference proxy budget is segmented at the first response body chunk,
# because silence means different things on either side of it (#6012). Before
# the first chunk, silence is indistinguishable from queueing or the prefill of
# a long prompt, so the bound has to stay generous; after it, a healthy engine
# emits tokens continuously and a gap of tens of seconds means the upstream is
# wedged. A single idle value cannot express both.
#
# The inter-chunk budget still has to be generous: some backends emit nothing
# at all while they generate a long tool-call argument, so a healthy stream can
# go silent for minutes. 0 disables it, leaving PROXY_TIMEOUT as the only bound.
PROXY_TIMEOUT = int(os.getenv("GPUSTACK_PROXY_TIMEOUT_SECONDS", 1800))
# Backstop on the wait for the first body chunk of a streaming response.
PROXY_TTFT_TIMEOUT = int(os.getenv("GPUSTACK_PROXY_TTFT_TIMEOUT_SECONDS", 300))
# How long a worker holds a tunnel session's response before reading the next
# chunk, so the chunks that arrive meanwhile travel as one tunnel message. A
# streaming engine writes every token separately, and the server-side cost of
# the tunnel is per message. The first chunk after a quiet spell is never
# held: only output already arriving back to back is batched. 0 disables it.
TUNNEL_COALESCE_MS = float(os.getenv("GPUSTACK_TUNNEL_COALESCE_MS", 5))
# Inter-chunk budget, applied only once a streaming response has started.
PROXY_STREAM_IDLE_TIMEOUT = int(
    os.getenv("GPUSTACK_PROXY_STREAM_IDLE_TIMEOUT_SECONDS", 300)
)
# Unrelated to request duration: this maps to the upstream cluster's
# connection-pool reaping (common_http_protocol_options.idle_timeout) in the
# gateway, not to how long a request may take.
PROXY_UPSTREAM_IDLE_TIMEOUT = int(
    os.getenv("GPUSTACK_PROXY_UPSTREAM_IDLE_TIMEOUT_SECONDS", 3)
)

# HTTP client TCP connector configuration
TCP_CONNECTOR_LIMIT = int(os.getenv("GPUSTACK_TCP_CONNECTOR_LIMIT", 1000))

# Accept any peer certificate on the connections GPUStack builds through
# make_ssl_context(): the worker's to the server -- including the ones rebuilt
# inside spawned subprocesses -- and the server's to an external-auth IdP. The
# escape hatch for a deployment whose certificate cannot be verified where it
# has to be, a private CA that cannot be distributed to every node. Traffic
# stays encrypted but is no longer protected against interception, so it is for
# trusted networks only. Clients that talk to a third party -- model sources,
# the update service -- build their own context and keep verifying.
# The name is exported for the warning that names it.
INSECURE_TLS_ENV = "GPUSTACK_INSECURE_TLS"
INSECURE_TLS = os.getenv(INSECURE_TLS_ENV, "false").lower() in ["true", "1"]

# Anything that ends up *inside* a WasmPlugin CR is configured under
# ``gateway_plugin`` in config.yaml instead of here, so the two mechanisms keep
# distinct effective-time semantics: a value there takes effect on the next
# reconcile, a value here on restart. What remains below governs how the server
# maintains those CRs, and never appears in one.
#
# The two exceptions are the variables that predate that split. They are honored
# as the *default* the config file may override, because dropping them outright
# would fail silently: a deployment that had raised the ext-auth timeout would
# quietly get the stock one, and a deployment that had added a content type
# would quietly stop metering it -- an accounting error nobody notices until a
# bill is wrong.


_warned_deprecated_envs: Set[str] = set()


def _deprecated_gateway_env(name: str, replacement: str, default, parse):
    """Read a variable that has moved into ``gateway_plugin``.

    Warned about once per process rather than per read: this is called from a
    pydantic ``default_factory``, so it runs every time the plugin's config is
    rendered.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    if name not in _warned_deprecated_envs:
        _warned_deprecated_envs.add(name)
        logging.getLogger(__name__).warning(
            f"{name} is deprecated and will be removed. Set {replacement} in "
            "the config file instead; the config file wins where both are set."
        )
    try:
        return parse(raw)
    except (TypeError, ValueError):
        logging.getLogger(__name__).warning(
            f"Ignoring {name}: {raw!r} is not a valid value."
        )
        return default


def deprecated_ext_auth_timeout_ms() -> int:
    """Default for ``gateway_plugin.gpustack-ext-auth.config.authz.timeout``."""
    return _deprecated_gateway_env(
        "GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS",
        "gateway_plugin.gpustack-ext-auth.config.authz.timeout",
        30000,
        int,
    )


def deprecated_ai_statistics_content_types() -> List[str]:
    """Default for ``gateway_plugin.ai-statistics.config.enable_content_types``."""
    return _deprecated_gateway_env(
        "GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES",
        "gateway_plugin.ai-statistics.config.enable_content_types",
        ["application/json", "text/event-stream"],
        lambda raw: [part.strip() for part in raw.split(",") if part.strip()],
    )


# How often the gateway auth reconciler recomputes the key tables from the
# database in full. This is a security parameter, not a tuning knob: deletions
# that bypass the ORM (a principal cascade, direct SQL) produce no event, and
# on a PUBLIC route -- where the plugin no longer calls the server per request
# -- this interval is the worst-case time such a key keeps being accepted.
# Cheap to keep short: the reconciler diffs before writing, so an unchanged
# recomputation costs one read and no CR write.
GATEWAY_AUTH_RECONCILE_INTERVAL_SECONDS = int(
    os.getenv("GPUSTACK_GATEWAY_AUTH_RECONCILE_INTERVAL_SECONDS", 30)
)

# How often ModelRouteController re-derives every live route's gateway
# artifacts and retires orphaned ones. The steady state is event-driven and
# the bus does not replay, so this is the worst-case time a route whose
# triggering event was lost (controller restart, subscription gap, a
# coordinator that drops changed_fields) keeps a stale destination set.
# Each pass only reads -- the writes underneath are diff-gated -- but a
# full sweep costs K8s GETs per route, so the default is conservative and
# the knob exists for large fleets; set it to 0 to disable the periodic
# pass entirely.
GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS = int(
    os.getenv("GPUSTACK_GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS", 300)
)

# Whether a custom API key -- one whose secret the user supplied rather than
# this server generating it -- may be authenticated at the gateway.
#
# Off, a custom key keeps working exactly as before: the gateway cannot verify
# it, so every request carrying one asks the server. On, it is given the same
# fast digest a generated key gets, which is what lets the gateway answer
# locally and, on a public route, without the server at all.
#
# The cost is specific and worth stating. ``ApiKeyCreate.custom`` has no entropy
# requirement of any kind, so ``custom: "123456"`` is a key that can exist. What
# is published for it travels in a WasmPlugin CR -- reachable through
# ``istioctl proxy-config``, ``/config_dump`` and support bundles, a wider
# audience than the database the argon2 hash never leaves. Against a weak secret
# an offline search is then trivial, and no part of the system knows which
# custom keys are weak.
#
# Two hashes are published, and the weaker one is not the digest. The digest is
# salted, so it has to be attacked one key at a time. But a custom key has no
# access key inside it, so ``get_key_pair`` derives one by hashing the whole
# credential -- and that value is what the ``keys`` table is *indexed by*. It is
# an unsalted blake2b of the secret itself, identical for the same secret in
# every deployment, which is what makes precomputation pay: one table over a
# password list, tried against every custom key ever published anywhere. The
# salt on the digest buys nothing while the index next to it is salt-free.
#
# Deployments that mint their custom keys from a random source are unaffected;
# deployments that let people choose them should turn this off.
GATEWAY_AUTH_ALLOW_CUSTOM_KEYS = (
    os.getenv("GPUSTACK_GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", "true").lower() != "false"
)

# Comma-separated CIDRs and DNS names that the provider endpoints dialing a
# caller-supplied base URL (/get-models, /test-model, /test-decision-model)
# may reach. Empty -- the default -- means no restriction. Once non-empty the
# allowlist is the whole rule: a target is allowed only when its hostname
# equals or ends with one of the names (dot boundary), or every resolved
# address falls inside one of the CIDRs; anything else -- including a public
# address, and a non-http(s) base URL -- is refused before a connection is
# opened. List the provider domains you use (e.g. api.openai.com) alongside
# your internal ranges. Those routes are org-owner only, but on a
# multi-tenant deployment an org owner is still an untrusted party for the
# server's own network, and these endpoints both dial the target and hand
# part of the response back.
PROVIDER_TEST_EGRESS_ALLOWLIST = [
    entry.strip()
    for entry in os.getenv("GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST", "").split(",")
    if entry.strip()
]

# Byte budget for the parts of the ext-auth CR the reconciler owns: the key
# tables and one match rule per PUBLIC route. Both are sized from it, so
# whichever grows leaves less room for the other instead of the two overrunning
# a shared limit independently.
#
# The ceiling is etcd's 1.5 MiB (1536 KiB) object limit, and exceeding it is not
# a partial failure: the write is refused outright, the tables freeze at their
# last good state, and revocations stop propagating -- on a PUBLIC route that is
# the only path they have. So this leaves ~28% for the rest of the object
# (metadata, managedFields, the static config block) and for error in the
# per-entry estimates the reconciler sizes with.
#
# Overflow itself is benign on both sides: a key past the budget authenticates
# at the server on every request, and a public route past it authorizes there
# per request. Both are the behaviour that predates this mechanism.
GATEWAY_AUTH_MAX_CR_BYTES = int(
    os.getenv("GPUSTACK_GATEWAY_AUTH_MAX_CR_BYTES", 1_100_000)
)

# Server Cache
SERVER_CACHE_TTL_SECONDS = int(os.getenv("GPUSTACK_SERVER_CACHE_TTL_SECONDS", 600))
AUTH_CACHE_TTL_SECONDS = int(os.getenv("GPUSTACK_AUTH_CACHE_TTL_SECONDS", 3600))
SERVER_CACHE_LOCKS_MAX_SIZE = int(
    os.getenv("GPUSTACK_SERVER_CACHE_LOCKS_MAX_SIZE", 60000)
)

# Server event bus queue capacity. Configurable via env so large clusters can tune the buffer.
EVENT_BUS_SUBSCRIBER_QUEUE_SIZE = int(
    os.getenv("GPUSTACK_EVENT_BUS_SUBSCRIBER_QUEUE_SIZE", 1024)
)

# Worker configuration
WORKER_HEARTBEAT_INTERVAL = int(
    os.getenv("GPUSTACK_WORKER_HEARTBEAT_INTERVAL", 30)
)  # in seconds
WORKER_STATUS_SYNC_INTERVAL = int(
    os.getenv("GPUSTACK_WORKER_STATUS_SYNC_INTERVAL", 30)
)  # in seconds
WORKER_HEARTBEAT_GRACE_PERIOD = int(
    os.getenv("GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD", 150)
)  # 2.5 minutes in seconds
WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD = int(
    os.getenv("GPUSTACK_WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD", 300)
)  # 5 minutes in seconds
WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD = int(
    os.getenv("GPUSTACK_WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD", 300)
)  # 5 minutes in seconds
# Worker unreachable check mode: auto, enabled, disabled
# - auto: automatically disable check when worker count > 50 (default)
# - enabled: always perform unreachable check
# - disabled: never perform unreachable check
WORKER_UNREACHABLE_CHECK_MODE = os.getenv(
    "GPUSTACK_WORKER_UNREACHABLE_CHECK_MODE", "auto"
).lower()

# Byte budget for one restart of one serving log; the main log, the workload
# container's log and each sidecar's log are budgeted separately. 0 lifts the
# cap and restores the unbounded files of earlier releases.
SERVE_LOG_MAX_BYTES = int(os.getenv("GPUSTACK_SERVE_LOG_MAX_BYTES", 64 * 1024 * 1024))
# How much of that budget the head keeps, written once and never rewritten:
# what explains a failed start is emitted in the first seconds. The rest of the
# budget rotates in shards of this same size, at most 64 of them; 0 keeps only
# the first line.
SERVE_LOG_HEAD_BYTES = int(os.getenv("GPUSTACK_SERVE_LOG_HEAD_BYTES", 8 * 1024 * 1024))

# Keep component-specific validation at preparation so invalid optional settings
# do not prevent importing the application configuration.
BUILTIN_TEMPO_RETENTION_DEFAULT = "168h"
BUILTIN_TEMPO_RETENTION = (
    os.getenv("GPUSTACK_BUILTIN_TEMPO_RETENTION") or BUILTIN_TEMPO_RETENTION_DEFAULT
)
LOG_REDACT_PATTERNS = os.getenv("GPUSTACK_LOG_REDACT_PATTERNS") or "[]"

# Opt-in (default off): drop a runner image's bundled cuda-compat and use the host
# driver so consumer GPUs can run images built for a newer CUDA minor (same major).
# Overridable per-model via the same env name in the model's env.
ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY_ENV = (
    "GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY"
)
ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY = os.getenv(
    ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY_ENV, "false"
).lower() in ["true", "1"]

# Host IPC namespace for inference containers. Unset (the default) derives
# it from the instance: only a deployment attached to a shared cache
# service runs host-IPC, which its CUDA-IPC zero-copy transfer path
# requires. Setting the env (globally here, or per-model via the same name
# in the model's env) overrides the derivation either way — e.g. "false"
# on PodSecurity-enforcing Kubernetes clusters, where hostIPC pods are
# rejected. Docker ignores shm_size under host IPC.
HOST_IPC_ENV = "GPUSTACK_HOST_IPC"
HOST_IPC = os.getenv(HOST_IPC_ENV)

# GPU instance configuration
# Interval at which the controller re-observes a still-transitioning (non-
# settled) GPU instance via an in-memory requeue, instead of writing its own
# status back to the DB to self-trigger the next poll. Ready-row drift is
# picked up by the downstream watch, so only transitioning rows re-observe on
# this cadence. The PV / PVT finalize controllers reuse this cadence to re-probe
# a still-finalizing row, which is just another transitioning row. Clamped to
# >= 1s at use to avoid a busy loop.
GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL", 15)
)  # in seconds
# Optional low-frequency fallback sweep: with the Ready-row reconfirm chain
# retired, a settled Ready row's worker-side drift flows back only via the
# downstream watch. If the watch misses an event across a reconnect gap, this
# opt-in sweep periodically re-observes Ready rows so the drift is eventually
# reconciled. 0 (default) disables it; set a low frequency (seconds) only if a
# watch-gap coverage hole is observed.
GPU_INSTANCE_READY_SWEEP_INTERVAL = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_READY_SWEEP_INTERVAL", 0)
)  # in seconds
# How long a not-yet-Ready GPU instance may stay Unknown because its worker-side
# CR is unreadable, before the controller settles it to Stopped.
#
# An unreadable CR is normally eventual consistency (it is about to appear), so
# the row is held at Unknown rather than prematurely stopped and stranded. But
# Unknown is a METERED phase, so an unbounded hold means an instance that no
# longer exists anywhere keeps accruing uptime with no upper limit — which is
# exactly what a cluster teardown / uninstall-reinstall upgrade produces in bulk.
# Bounding the hold keeps the eventual-consistency tolerance while capping the
# billing exposure. Generous by default (30 min) because the cost of settling too
# early is a spuriously Stopped instance the user must restart. 0 disables the
# bound (restores the previous unbounded behaviour).
GPU_INSTANCE_UNREADABLE_CR_TOLERANCE = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE", 1800)
)  # in seconds

# How long the persistent volume finalizer waits for a cluster it cannot
# reach before it releases the row anyway. A cluster whose workers are all
# unreachable may still hold the downstream volume, so the deletion waits for
# the connection to come back -- but a cluster that stays down must not hold
# the row forever.
#
# NOTE the zero, because the knob above it means the opposite: here 0 is "wait
# no time at all" -- give up on the cluster and release the row at once, while
# GPU_INSTANCE_UNREADABLE_CR_TOLERANCE's 0 disables its bound and the hold
# becomes unbounded. The two sit ten lines apart; do not read one as the other.
GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE", 1800)
)  # in seconds

# How long a GPU instance deletion waits for a cluster it cannot reach before
# it releases the row anyway. The server reaches the downstream cluster through
# its own apiserver proxy, which needs a READY worker in the target cluster; a
# cluster that stays down, loses its READY worker, or loses the network makes
# the proxy answer 503 and the delete impossible. The row waits for the
# connection to come back -- but a cluster that stays unreachable must not hold
# the row in Deleting forever, because the row keeps its name reserved and the
# user cannot recreate the instance.
#
# Past the bound the controller gives up: it releases the row and logs a
# warning. The downstream custom resource may still exist at that point; the
# row is released anyway, because a row that can never finalize is worse than a
# leftover object an operator can clean up.
#
# The name pairs it with the persistent volume knob above: both bound the wait
# for a cluster that cannot be reached while the row is being finalized, and
# both read 0 the same way -- give up at once. The knob that means the opposite
# is GPU_INSTANCE_UNREADABLE_CR_TOLERANCE, whose 0 disables its bound and
# leaves the hold unbounded.
GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE", 1800)
)  # in seconds
# Maximum concurrent GPUInstance / PV / PVT reconciles per controller. Bounds
# simultaneous cluster-proxy calls and transient DB checkouts during startup
# replay or watch bursts, matching MODEL_RECONCILE_CONCURRENCY.
GPU_INSTANCE_RECONCILE_CONCURRENCY = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_RECONCILE_CONCURRENCY", 8)
)
# Default total HTTP timeout (seconds) for non-watch Kubernetes CRD calls made
# through ClusterOps. kubernetes_asyncio otherwise disables aiohttp timeouts
# when _request_timeout is omitted, allowing a wedged cluster proxy or
# downstream apiserver to stall reconciles indefinitely. 0 disables the bound.
GPU_INSTANCE_CLUSTER_REQUEST_TIMEOUT = int(
    os.getenv("GPUSTACK_GPU_INSTANCE_CLUSTER_REQUEST_TIMEOUT", 30)
)

# Model instance configuration
MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD = int(
    os.getenv("GPUSTACK_MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD", 300)
)  # 5 minutes in seconds
MODEL_INSTANCE_HEALTH_CHECK_INTERVAL = int(
    os.getenv("GPUSTACK_MODEL_INSTANCE_HEALTH_CHECK_INTERVAL", 3)
)
# Period, in seconds, for forcing an authoritative (uncached) DB reconciliation
# of locally-tracked model instances in the worker state sync. 0 disables it,
# leaving the sync purely cache-backed. It exists only as a backstop for a
# watch cache that silently diverged from DB truth without a reconnect (e.g. a
# coordinator dropping a DELETED on a live stream); enabling it reintroduces one
# uncached full SELECT per worker per period, so keep it well above the health
# check interval when set.
MODEL_INSTANCE_STATE_RECONCILE_INTERVAL = int(
    os.getenv("GPUSTACK_MODEL_INSTANCE_STATE_RECONCILE_INTERVAL", 0)
)
DISABLE_OS_FILELOCK = os.getenv("GPUSTACK_DISABLE_OS_FILELOCK", "false").lower() in [
    "true",
    "1",
]

# Opt out of automatically writing gpustack's configured port ranges to
# /proc/sys/net/ipv4/ip_local_reserved_ports. Use when the environment already
# manages the reservation, or when the configured ranges would starve the
# ephemeral pool after reservation.
SKIP_RESERVE_EPHEMERAL_PORTS = os.getenv(
    "GPUSTACK_SKIP_RESERVE_EPHEMERAL_PORTS", "false"
).lower() in ["true", "1"]
# Add debug logs for slow worker status collection, default to 3 minutes
WORKER_STATUS_COLLECTION_LOG_SLOW_SECONDS = float(
    os.getenv("GPUSTACK_WORKER_STATUS_COLLECTION_LOG_SLOW_SECONDS", 180)
)

# Model evaluation cache configuration
MODEL_EVALUATION_CACHE_MAX_SIZE = int(
    os.getenv("GPUSTACK_MODEL_EVALUATION_CACHE_MAX_SIZE", 1000)
)
MODEL_EVALUATION_CACHE_TTL = int(os.getenv("GPUSTACK_MODEL_EVALUATION_CACHE_TTL", 3600))

# Scheduler configuration (server-side)
SCHEDULER_SCALE_UP_PLACEMENT_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_UP_PLACEMENT_MAX_SCORE", 100)
)
SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 5)
)
# Per opposite-role sibling on a worker, when scaling one role of a PD group
# out: "most decodes wins, and capacity breaks the tie".
#
# **A floor, not the weight actually used.** The rule holds only while one more
# sibling outweighs everything the rest of the chain can say, and what the rest
# of the chain can say depends on which scorers are active.
# `_pairing_affinity_max_score` therefore sums the ceilings of the scorers on
# the chain and takes `max(this value, that sum + 1)`, so raising this still
# raises the weight and adding a scorer cannot silently outrank it. 0 is read
# as an off switch and is never raised to the floor.
SCHEDULER_PAIRING_AFFINITY_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_PAIRING_AFFINITY_MAX_SCORE", 200)
)
# Ranking a group's whole placement against the others at the same layer.
#
# Both terms are ratios in [0, 1], so these are weights between commensurable
# quantities rather than an exchange rate -- which is also why the layer is
# not among them: it is settled by strict preference before anything is
# scored. Pairing leads because co-locating a request's two ends is what
# disaggregation is for; file locality is a first-start saving and rides
# behind it, able to decide only a pairing tie.
SCHEDULER_GROUP_PAIR_LOCALITY_WEIGHT = float(
    os.getenv("GPUSTACK_SCHEDULER_GROUP_PAIR_LOCALITY_WEIGHT", 1.0)
)
SCHEDULER_GROUP_FILE_LOCALITY_WEIGHT = float(
    os.getenv("GPUSTACK_SCHEDULER_GROUP_FILE_LOCALITY_WEIGHT", 0.3)
)
# How many fitting domains one layer may yield before ranking stops asking for
# more. Domains are examined smallest-first, so the tail of a wide layer buys
# ranking quality at a full selector sweep each.
SCHEDULER_GROUP_CANDIDATE_LIMIT = int(
    os.getenv("GPUSTACK_SCHEDULER_GROUP_CANDIDATE_LIMIT", 16)
)
# How long a scaled-down group member keeps running after it leaves the
# router's registry. Not a grace period for the process: it is the time the
# decodes already fetching KV from it need to finish, which the engine cannot
# be asked to wait for itself.
SCHEDULER_DRAIN_WINDOW_SECONDS = int(
    os.getenv("GPUSTACK_SCHEDULER_DRAIN_WINDOW_SECONDS", 60)
)
# How long the successor of a static PD router may take to come up before it is
# given up. A router loads no weights; what takes long is pulling its image, and
# the default leaves room for a first pull.
#
# A Prefill or Decode that leaves such a group finishes its requests only after
# the successor serves. Whoever waits for its GPUs may give up earlier than
# this: GPUs promised to another deployment are promised for the grace period of
# the leaving member plus a time to confirm the release, a few minutes in all.
# If the successor takes longer, that promise lapses, the member returns to
# service, and nothing is interrupted. A shorter timeout does not make such a
# promise hold. It only retries earlier, and never gets a router up whose image
# takes longer to pull.
PD_ROUTER_START_TIMEOUT_SECONDS = max(
    30, int(os.getenv("GPUSTACK_PD_ROUTER_START_TIMEOUT_SECONDS", 600))
)
# Scale-down scoring weights (relative, normalized in score chain)
SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE", 100)
)
SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE", 10)
)
SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE", 1)
)
# How much of a PD group member's keep-score comes from the opposite-role
# members sharing its worker, when one role is scaled in. It picks the victim
# in the ordinary case, where every surplus member is healthy and the status
# and offload scores above tie.
#
# **Has to stay below 50**, `StatusScorer`'s step between "starting" and
# "running" on its 0/50/100 scale. At 50 a starting member on a worker full of
# decodes ties a running member sitting alone, and deleting the already-broken
# member -- the one free move a scale-down has -- stops happening. Normalised
# into the band below, unlike the scale-up side.
SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE", 20)
)
# Per topology rung shared with the group's placed members, when scaling one
# out or placing its router. Above `PlacementScorer`'s 100-point spread so
# capacity cannot outvote a whole rung of the operator's own tree. It needs no
# ceiling against the pairing bonus: a candidate on a peer's host shares every
# rung that host's rack does, and one more.
SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE = float(
    os.getenv("GPUSTACK_SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE", 150)
)
# How long a member of a `MustGather` group may sit unplaced before the model
# reports `gather_blocked_scale_out`. Nothing expires when it passes: it only
# separates "the scheduler has not run yet", which every scale-up spends, from
# "the scheduler has run and there is nowhere inside the domain to put this".
# Sized well above a scheduling pass and well below the patience of someone
# watching a scale-up.
SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS = int(
    os.getenv("GPUSTACK_SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS", 120)
)
# How long `POST /models/{id}/restart` keeps answering 409 to a second request
# before assuming the first one is not coming back. The lapse is not tidy-up: a
# group that never reaches RUNNING is exactly the one an operator needs to
# restart again. Sized to outlast a cold start that pulls an image and reads
# weights off disk, since refusing early costs a real outage.
RESTART_IN_FLIGHT_LAPSE_SECONDS = int(
    os.getenv("GPUSTACK_RESTART_IN_FLIGHT_LAPSE_SECONDS", 900)
)

MIGRATION_DATA_DIR = os.getenv("GPUSTACK_MIGRATION_DATA_DIR", None)

DATA_MIGRATION = os.getenv("GPUSTACK_DATA_MIGRATION", "false").lower() == "true"

GATEWAY_PORT_CHECK_INTERVAL = int(
    os.getenv("GPUSTACK_GATEWAY_PORT_CHECK_INTERVAL", 2)
)  # in seconds

GATEWAY_PORT_CHECK_RETRY_COUNT = int(
    os.getenv("GPUSTACK_GATEWAY_PORT_CHECK_RETRY_COUNT", 300)
)  # number of retries

GATEWAY_MIRROR_INGRESS_NAME = os.getenv(
    "GPUSTACK_GATEWAY_MIRROR_INGRESS_NAME", "gpustack"
)

# Default upstream circuit-breaker limit (max_connections, max_pending_requests,
# max_requests) exported to embedded Higress Pilot as
# DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD. Each worker holds 5 long-lived
# HTTP/1.1 watch streams through the gateway, so Higress's built-in 10,000
# threshold exhausts the upstream pool at 2,000 workers. Clamped to >= 1024 so
# a small typo cannot starve the API upstream cluster.
GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD = max(
    1024,
    int(os.getenv("GPUSTACK_GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD", 100000)),
)

# TLS protocol version floor and ceiling for the gateway's HTTPS listeners,
# stamped onto every Ingress gpustack manages (the mirror Ingress and every
# generated LLM route). Both empty by default, which leaves Higress on its own
# defaults -- a minimum of TLS 1.0, which is what a security scan flags, but
# also what existing deployments already run, so raising it stays opt-in.
#
# Accepted spellings are Higress' own: TLSv1.0 / TLSv1.1 / TLSv1.2 / TLSv1.3.
# Anything else is rejected at startup rather than passed through, because
# Higress fails *open* on a value it cannot parse -- see
# ``gateway_tls_annotations``.
GATEWAY_TLS_MIN_PROTOCOL_VERSION = os.getenv(
    "GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION", ""
).strip()
GATEWAY_TLS_MAX_PROTOCOL_VERSION = os.getenv(
    "GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION", ""
).strip()

# Heuristics for partial-stream usage estimation.
# Used by metrics_collector when a gateway report arrives with completed=false
# (client disconnect, upstream cancel) and token fields are blank or partial.
# Defaults target English-leaning GPT-style tokenizers; tune for CJK or other
# tokenizer families as needed.
# Clamped to >= 1 so an operator typo (e.g. ``=0``) can't make
# ``_estimate_partial_usage`` divide by zero on every incomplete report.
USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN = max(
    1, int(os.getenv("GPUSTACK_USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 4))
)
USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK = max(
    1, int(os.getenv("GPUSTACK_USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK", 1))
)

# Platform-wide timezone for calendar-based rollups and time-of-day display.
# It buckets the ``model_usages.date`` daily rollup (and the matching
# ``model_usage_details.date`` audit column), the ``metered_usage`` GPU/storage
# time buckets, and renders Last Active / resource-event times — and is the
# canonical calendar for any other feature that needs an operator-chosen
# timezone. Empty (default) ⇒ use the operating system's local timezone
# (resolved from ``TZ`` env var / ``/etc/localtime``). Set to an IANA name
# (``Asia/Shanghai``, ``UTC``, ...) to override — useful when the server
# container runs in UTC but operators expect a different region's calendar.
#
# ``GPUSTACK_USAGE_ROLLUP_TIMEZONE`` is the pre-rename name, kept as a
# deprecated alias: ``GPUSTACK_TIMEZONE`` wins when both are set; otherwise the
# legacy value is honored. ``USING_DEPRECATED_TIMEZONE`` records that the value
# came from the legacy var so ``resolve_rollup_tz`` can emit a one-time
# deprecation warning — deferred out of import time, since this module loads
# before logging is configured (logging here is a Python anti-pattern).
_timezone = os.getenv("GPUSTACK_TIMEZONE", "")
_legacy_rollup_timezone = os.getenv("GPUSTACK_USAGE_ROLLUP_TIMEZONE", "")
USING_DEPRECATED_TIMEZONE = bool(_legacy_rollup_timezone and not _timezone)
TIMEZONE = _timezone or _legacy_rollup_timezone

# Usage details archival.
# Rows in ``model_usage_details`` older than the retention threshold (anchored
# on COALESCE(completed_at, created_at)) are moved to
# ``model_usage_details_archive`` by a leader-only background controller.
# The controller runs once on server startup and then on the configured cron
# schedule (UTC). Default ``0 3 * * *`` = daily at 03:00 UTC — picked to land
# in a typical off-peak window for most regions.
USAGE_DETAILS_RETENTION_MONTHS = int(
    os.getenv("GPUSTACK_USAGE_DETAILS_RETENTION_MONTHS", 13)
)
USAGE_DETAILS_ARCHIVE_CRON = os.getenv(
    "GPUSTACK_USAGE_DETAILS_ARCHIVE_CRON", "0 3 * * *"
)
# Per-batch row count for archival moves. Smaller batches keep transactions
# short on environments with replication lag concerns; larger batches reduce
# round-trip overhead.
USAGE_DETAILS_ARCHIVE_BATCH_SIZE = int(
    os.getenv("GPUSTACK_USAGE_DETAILS_ARCHIVE_BATCH_SIZE", 1000)
)

# Hard cap on the in-memory ``gateway_details_buffer`` (per-request audit
# rows held between flushes). Bounds memory growth when flushes fail
# persistently (DB down, schema drift) and the failure-path re-buffer keeps
# piling up alongside new ingest. Oldest entries are dropped on overflow,
# audit row and usage contribution together, with a throttled warning log.
USAGE_DETAILS_BUFFER_MAX_SIZE = int(
    os.getenv("GPUSTACK_USAGE_DETAILS_BUFFER_MAX_SIZE", 100000)
)

# ``resource_events`` hot/cold archival — same shape as the model_usage_details
# pair above. The events table grows much slower (lifecycle events, not per
# request), so the defaults are conservative.
USAGE_EVENTS_RETENTION_MONTHS = int(
    os.getenv("GPUSTACK_USAGE_EVENTS_RETENTION_MONTHS", 13)
)
USAGE_EVENTS_ARCHIVE_CRON = os.getenv(
    "GPUSTACK_USAGE_EVENTS_ARCHIVE_CRON", "30 3 * * *"
)
USAGE_EVENTS_ARCHIVE_BATCH_SIZE = int(
    os.getenv("GPUSTACK_USAGE_EVENTS_ARCHIVE_BATCH_SIZE", 5000)
)

# ``metered_usage`` hot/cold archival — hourly rollup rows older than the
# retention window move to ``metered_usage_archive``. Retention must stay far
# larger than the collector's settlement horizon (hours) so a still-being-
# written bucket is never archived; 13 months is safe by orders of magnitude.
METERED_USAGE_RETENTION_MONTHS = int(
    os.getenv("GPUSTACK_METERED_USAGE_RETENTION_MONTHS", 13)
)
METERED_USAGE_ARCHIVE_CRON = os.getenv(
    "GPUSTACK_METERED_USAGE_ARCHIVE_CRON", "0 4 * * *"
)
METERED_USAGE_ARCHIVE_BATCH_SIZE = int(
    os.getenv("GPUSTACK_METERED_USAGE_ARCHIVE_BATCH_SIZE", 5000)
)

# metered_usage collector tick — periodic safety net that flushes accumulated
# seconds for long-running metered resources that haven't had a lifecycle
# event since the last tick.
RESOURCE_USAGE_TICK_SECONDS = int(
    os.getenv("GPUSTACK_RESOURCE_USAGE_TICK_SECONDS", 300)
)
STORAGE_USAGE_TICK_SECONDS = int(os.getenv("GPUSTACK_STORAGE_USAGE_TICK_SECONDS", 300))

# Grace window before an elapsed hour-bucket is sealed (finalized for billing).
# A bucket is sealed once now >= bucket_end + grace, so this absorbs late events
# / clock skew; keep it comfortably larger than the tick interval. After sealing
# a bucket is immutable — late segments for it are dropped (and logged).
METERED_USAGE_SEAL_GRACE_SECONDS = int(
    os.getenv("GPUSTACK_METERED_USAGE_SEAL_GRACE_SECONDS", 900)
)

DEFAULT_CLUSTER_KUBERNETES = (
    os.getenv("GPUSTACK_DEFAULT_CLUSTER_KUBERNETES", "false").lower() == "true"
)

# Benchmark configuration
BENCHMARK_DATASET_SHAREGPT_PATH = os.getenv(
    "GPUSTACK_BENCHMARK_DATASET_SHAREGPT_PATH",
    "/workspace/benchmark-runner/sharegpt_data/ShareGPT_V3_unfiltered_cleaned_split.json",
)
BENCHMARK_REQUEST_TIMEOUT = int(
    os.getenv("GPUSTACK_BENCHMARK_REQUEST_TIMEOUT", 3600)  # 1 hour
)  # in seconds

# Usage breakdown configuration
# Upper bound on the number of buckets a single no-pagination (page=-1)
# breakdown request may return — the trend charts and exports fetch the whole
# series unpaginated. A request whose grouping × date range would exceed this
# is rejected (HTTP 400) rather than silently truncated, so the caller narrows
# the range or adds filters. Tune up for very wide dashboards, or down to cap
# memory/payload more aggressively.
USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS = int(
    os.getenv("GPUSTACK_USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS", 50000)
)

# Usage export configuration
#
# Separate from the breakdown ceiling above because the two fail differently:
# ``/breakdown`` materializes every bucket into one JSON body, while
# ``/breakdown/export`` streams off a server-side cursor, so this process's
# memory is flat. That is not a free lunch — the database still computes and
# sorts the whole GROUP BY before the first row, and the export holds a
# connection throughout — so this ceiling is set by query cost, not by ours.
# 100k stays inside what is survivable without the safeguards a much larger
# one would need (statement timeout, per-user export concurrency, a read
# replica). Raise it once those exist.
USAGE_EXPORT_MAX_ROWS = int(os.getenv("GPUSTACK_USAGE_EXPORT_MAX_ROWS", 100000))
# Above this the UI warns that the export will take a while (it still runs).
# Tunable alongside the hard limit, so a deployment that raises one doesn't
# keep warning at 10k about exports it happily does at 200k.
USAGE_EXPORT_SOFT_ROWS = int(os.getenv("GPUSTACK_USAGE_EXPORT_SOFT_ROWS", 10000))

# The rest are internal guards, deliberately NOT environment-tunable. They
# bound what a hand-crafted request can make the server do; no deployment has
# a reason to move them, and exposing them as GPUSTACK_* would advertise knobs
# that only invite mis-tuning.

# Max logical tables one export request may ask for. Each is an independent
# aggregate query, so this gates fan-out. The UI can only ever ask for the
# tabs it renders — at most 4 today (3 built-in + the enterprise Organization
# breakdown) — so this is headroom, not a limit anyone should reach.
USAGE_EXPORT_MAX_SHEETS = 10
# Rows pulled off the server-side cursor per batch. Kept modest so each fetch
# decodes quickly on the event loop and stays below CPython's gen-0 GC
# promotion threshold, avoiding repeated full gen-2 collections during large
# exports. Enrichment is memoized per entity across the whole export.
USAGE_EXPORT_STREAM_CHUNK_ROWS = 200
# Most files one split export may write, summed over its sheets — the real
# ceiling on the whole feature at 10 x USAGE_EXPORT_MAX_ROWS, ~1M rows in one
# download. Sized by what a browser download can finish rather than by what the
# server can produce: ~83MB of CSV, a minute or two on the wire, and no resume
# — a proxy idle timeout or a closed laptop costs the whole thing. Past this
# the estimate offers only "shorten the range", because anyone who needs
# millions of rows wants the API in a loop over date ranges.
USAGE_EXPORT_MAX_SPLIT_MEMBERS = 10
# xlsx cannot hold more than this per worksheet — a format limit, not ours.
XLSX_MAX_ROWS_PER_SHEET = 1048576

# Scheduled scaling (tidal) reconcile cadence. The loop is level-triggered — it
# recomputes the count each pass from (now, windows, baseline) — so this bounds
# only how long a window boundary can go unnoticed, never correctness. Cron
# resolution is a minute and the downstream scale-up (instance create, schedule,
# weight load) takes minutes anyway, so polling faster mostly re-reads unchanged
# rows. Clamped to >= 1s to avoid a busy loop.
SCALING_SCHEDULER_INTERVAL = max(
    1, int(os.getenv("GPUSTACK_SCALING_SCHEDULER_INTERVAL", 30))
)  # in seconds

# The packaged catalog and its official OTA copy must use the same model hub.
MODEL_CATALOG_SOURCE = (
    os.getenv("GPUSTACK_MODEL_CATALOG_SOURCE", "auto").strip().lower()
)

# Whether a content kind's OFFICIAL slot is created out of service, leaving the
# embedded content — what this build ships — to serve.
#
# The starting point alone: a slot put in service afterwards stays there, and
# the source configuration decides what an installation follows from then on.
# Wanted where the OTA server is out of reach, and where the content should stay
# pinned to the build. Unset or empty (``None``) means on for a development build
# only, whose packaged content is ahead of any published document.
_bootstrap_with_embedded_sources = (
    os.getenv("GPUSTACK_BOOTSTRAP_WITH_EMBEDDED_SOURCES") or None
)
BOOTSTRAP_WITH_EMBEDDED_SOURCES: Optional[bool] = (
    None
    if _bootstrap_with_embedded_sources is None
    else _bootstrap_with_embedded_sources.lower() == "true"
)

# Optional regular expression matching safetensors tensor names that belong to
# offloaded PLE / Engram lookup tables. When empty, GPUStack uses the built-in
# vLLM lookup-table tensor pattern.
LOOKUP_TABLE_TENSOR_PATTERN = os.getenv("GPUSTACK_LOOKUP_TABLE_TENSOR_PATTERN", "")

# Comma-separated directory paths that the worker /files/* endpoints may
# inspect alongside the worker's own cache_dir. Empty -- the default --
# preserves existing local_path deployments outside cache_dir while still
# blocking worker runtime state under data_dir outside cache_dir. Once
# non-empty, every /files/* request must resolve inside one of the configured
# directories or cache_dir (following symlinks); anything else returns 403.
WORKER_ALLOWED_MODEL_PATHS = [
    entry.strip()
    for entry in os.getenv("GPUSTACK_WORKER_ALLOWED_MODEL_PATHS", "").split(",")
    if entry.strip()
]
