"""Rendering a group's router from the catalog.

There is no universal router — SGLang ships one, vLLM ships a fork of it,
vllm-ascend ships a Python proxy example, TileRT expects you to bring your own.
What generalises is the catalog format, so this is one renderer driven by
declarations rather than a family of per-engine adapters.

The properties pinned here are the ones whose absence produces a router that
*starts* and is wrong:

* peer addresses render in their own scope. The catalog first spelled them
  `{{ip}}` / `{{port}}`, and `{{port}}` already means "this member's own HTTP
  port" — a merged scope resolves every peer to the router's own port;
* the parallel-lists style builds both lists from one iteration, since a
  host list and a port list that disagree pair each host with the wrong port
  and still start;
* missing peers are a hard failure. An empty `--prefill` list makes the router
  accept traffic it has nowhere to send.
"""

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from gpustack.server.pd.mode_catalog import get_pd_mode, load_pd_modes
from gpustack.schemas.pd_modes import (
    PDMode,
    PDRouter,
    PDRouterPeers,
)
from gpustack.worker.pd_router import (
    RouterPeersUnavailable,
    group_peer_addresses,
    PeerAddress,
    render_router,
)

load_pd_modes()

VARIABLES = {
    "worker_ip": "192.168.50.15",
    "port": 40030,
    "ports.prometheus": 40040,
    "runner_image": "gpustack/runner:cuda12.9-vllm0.17.1",
    "model_name": "qwen3-0.6b",
    "group_id": "32-a1b2c3d4",
}

PEERS = {
    "prefill": [
        PeerAddress("10.0.0.1", 40027),
        PeerAddress("10.0.0.2", 40029),
    ],
    "decode": [PeerAddress("10.0.0.3", 40028)],
}


def _parallel_lists_mode() -> PDMode:
    """vllm-ascend's proxy example style, kept alive as the fallback path for
    when the young vllm-router turns out not to be usable."""
    return PDMode(
        name="custom",
        router=PDRouter(
            protocol="two_hop",
            image="{{runner_image}}",
            command=["proxy", "--port", "{{port}}"],
            peers=PDRouterPeers(
                style="parallel_lists",
                prefill={
                    "host_flag": "--prefiller-hosts",
                    "port_flag": "--prefiller-ports",
                },
                decode={
                    "host_flag": "--decoder-hosts",
                    "port_flag": "--decoder-ports",
                },
            ),
        ),
    )


# --- the shipped vllm-nixl router ------------------------------------------ #


def test_the_catalog_router_renders_a_complete_command():
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, PEERS)

    assert plan.image == "gpustack/runner:cuda12.9-vllm0.17.1"
    assert plan.command[0] == "vllm-router"
    assert plan.health_path == "/health"


def test_dynamo_router_renders_a_complete_command():
    plan = render_router(get_pd_mode("dynamo-nixl"), VARIABLES, PEERS)

    assert plan.image == "gpustack/runner:cuda12.9-vllm0.17.1"
    assert plan.command[:3] == ["python3", "-m", "dynamo.frontend"]
    assert plan.health_path == "/health"
    assert "--model-name" not in plan.command
    assert "--discovery-backend" in plan.command
    assert "--router-mode" in plan.command
    assert "--kv-cache-block-size" in plan.command
    assert plan.env.get("DYN_NAMESPACE") == VARIABLES["group_id"]


@pytest.mark.parametrize(
    "mode",
    [
        "vllm-mooncake",
        "sglang-mooncake",
        "sglang-nixl",
    ],
)
def test_prefill_reuses_prefixes_and_decode_rotates_workers(mode):
    """The rendered policies keep prefix affinity on the prefill side."""
    peers = {
        "prefill": [PeerAddress("10.0.0.1", 40027, {"bootstrap": 40000})],
        "decode": [PeerAddress("10.0.0.2", 40028)],
    }
    command = render_router(get_pd_mode(mode), VARIABLES, peers).command

    assert command[command.index("--prefill-policy") + 1] == "cache_aware"
    assert command[command.index("--decode-policy") + 1] == "round_robin"


@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-ascend-mooncake"])
def test_internal_lb_router_uses_one_http_upstream_per_member(mode):
    plan = render_router(get_pd_mode(mode), VARIABLES, PEERS)
    assert "--intra-node-data-parallel-size" not in plan.command
    for role, addresses in PEERS.items():
        urls = [
            plan.command[index + 1]
            for index, arg in enumerate(plan.command)
            if arg == f"--{role}"
        ]
        assert urls == [f"http://{peer.ip}:{peer.port}" for peer in addresses]


def test_mooncake_router_registers_peers_from_its_startup_command():
    """Static membership needs the single router to consume its CLI peers."""
    peers = {
        "prefill": [PeerAddress("10.0.0.1", 40027, {"bootstrap": 40000})],
        "decode": [PeerAddress("10.0.0.2", 40028)],
    }
    command = render_router(get_pd_mode("vllm-mooncake"), VARIABLES, peers).command

    assert "--enable-igw" not in command
    assert "--intra-node-data-parallel-size" not in command
    assert "--vllm-pd-disaggregation" in command
    assert command[command.index("--kv-connector") + 1] == "mooncake"
    prefill_index = command.index("--prefill")
    assert command[prefill_index + 1 : prefill_index + 3] == [
        "http://10.0.0.1:40027",
        "40000",
    ]
    assert command[command.index("--decode") + 1] == "http://10.0.0.2:40028"


def test_the_routers_own_placeholders_resolve():
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, PEERS)

    assert "{{" not in " ".join(plan.command), plan.command
    assert "192.168.50.15" in plan.command
    assert "40030" in plan.command
    # Its Prometheus port defaults to 29000 and always binds despite what its
    # --help claims, so a second group's router on one host dies in a Rust
    # panic on the collision. The named band is what prevents that.
    assert "40040" in plan.command


ROUTER_MODES = ["vllm-nixl", "sglang-mooncake", "sglang-nixl"]


@pytest.mark.parametrize("mode", ROUTER_MODES)
def test_the_breaker_is_what_carries_fast_failure_detection(mode):
    """The circuit breaker is the router's fast failure path, and the
    threshold is what keeps it from becoming an outage of its own.

    A low threshold is tempting — fewer users' requests spent learning the
    worker is gone — but under GPU contention a handful of timeouts is enough
    to open a role's circuit, and an open circuit does not reliably close:
    every later request fast-fails in ~0.17s with "all circuits open or
    unhealthy" while the router's own health gauge for that worker reads 1 and
    the engine answers /health 200, past the 60s half-open timer. With one
    replica per role there is nothing to fail over to, so an open circuit is
    not failover, it is the outage.

    `--retry-max-retries` is separate: retries are bounded work on the request
    path and have no latching state to get stuck in.
    """
    command = render_router(get_pd_mode(mode), VARIABLES, PEERS).command

    assert command[command.index("--cb-failure-threshold") + 1] == "10"
    assert command[command.index("--retry-max-retries") + 1] == "3"


@pytest.mark.parametrize("mode", ROUTER_MODES)
def test_the_health_check_is_left_to_the_router(mode):
    """The regression this guards is a short health-check interval, which
    reads like an obvious improvement and is not.

    A short interval lands near the engine's HTTP keep-alive — uvicorn's
    default 5s, which neither vLLM nor SGLang overrides — and the router pools
    its connections to workers. At interval == 5 the engine closes a pooled
    connection as the checker reaches for it on a few percent of ticks, and
    with one replica of a role an ejection is not failover but an outage: the
    next request comes back 503 from an engine that is perfectly healthy.

    Fast detection is the breaker's job, above. The health check is allowed to
    be slow, and at 60s it is also nowhere near the keep-alive boundary.
    """
    command = render_router(get_pd_mode(mode), VARIABLES, PEERS).command

    overrides = [c for c in command if str(c).startswith("--health")]
    assert not overrides, (
        f"{mode} overrides {overrides}; fast failure detection belongs to the "
        "circuit breaker. Re-adding these needs a single-variable measurement "
        "that isolates them from it."
    )


def test_capabilities_come_from_the_catalog_not_from_assumption():
    """An undeclared endpoint must be treated as absent: polling a router that
    serves neither /metrics nor /v1/models produced a ~1/s 404 storm and a
    permanent false alarm."""
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, PEERS)

    assert plan.metrics is True
    assert plan.models_endpoint is True


# --- peer styles ----------------------------------------------------------- #


def test_repeated_flag_emits_one_flag_per_peer():
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, PEERS)
    command = plan.command

    assert command.count("--prefill") == 2
    assert command.count("--decode") == 1
    assert "http://10.0.0.1:40027" in command
    assert "http://10.0.0.2:40029" in command
    assert "http://10.0.0.3:40028" in command


def test_repeated_flag_brackets_ipv6_peer_url_hosts():
    peers = {
        "prefill": [PeerAddress("fd00::1", 40027)],
        "decode": [PeerAddress("fd00::2", 40029)],
    }
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, peers)

    assert plan.command[plan.command.index("--prefill") + 1] == "http://[fd00::1]:40027"
    assert plan.command[plan.command.index("--decode") + 1] == "http://[fd00::2]:40029"


def test_a_peers_port_is_not_the_routers_port():
    """The scope-collision this design changed the catalog to prevent. With a
    merged scope every peer address would carry 40030 — the router's own port —
    and the router would happily start pointing at itself."""
    plan = render_router(get_pd_mode("vllm-nixl"), VARIABLES, PEERS)

    assert "http://10.0.0.1:40030" not in plan.command
    assert "http://10.0.0.1:40027" in plan.command


def test_parallel_lists_keeps_hosts_and_ports_positionally_paired():
    plan = render_router(_parallel_lists_mode(), VARIABLES, PEERS)
    command = plan.command

    hosts = command.index("--prefiller-hosts")
    ports = command.index("--prefiller-ports")
    assert command[hosts + 1 : ports] == ["10.0.0.1", "10.0.0.2"]
    assert command[ports + 1 : ports + 3] == ["40027", "40029"]


# --- refusals -------------------------------------------------------------- #


def test_a_missing_peer_role_is_a_hard_failure():
    """An empty `--prefill` list makes the router accept traffic it has
    nowhere to send. PD failures are invisible from outside, so degrading here
    would be lying (D10)."""
    with pytest.raises(RouterPeersUnavailable, match="prefill"):
        render_router(get_pd_mode("vllm-nixl"), VARIABLES, {"decode": PEERS["decode"]})


def test_a_user_provided_router_renders_nothing():
    """Its image and command come from the role spec, so rendering one here
    would override what the user typed."""
    mode = PDMode(
        name="custom",
        router=PDRouter(protocol="user_provided"),
    )
    assert render_router(mode, VARIABLES, PEERS) is None


def test_a_mode_with_no_router_renders_nothing():
    assert render_router(PDMode(name="custom"), VARIABLES, PEERS) is None


@pytest.fixture
def epd_mode():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "pd_epd_router.yaml"
    return PDMode.model_validate(yaml.safe_load(path.read_text()))


def test_epd_native_arguments_pair_each_prefill_with_its_ec_control_port(
    epd_mode, monkeypatch
):
    from gpustack.worker.pd_router import apply_managed_router

    prefill = [
        PeerAddress("2001:db8::2", 42000, {"ec_control": 42123}),
        PeerAddress("10.0.0.1", 42001, {"ec_control": 42124}),
    ]
    encoder = [PeerAddress("2001:db8::3", 42002), PeerAddress("10.0.0.2", 42003)]
    peers = {**PEERS, "prefill": prefill * 2, "encoder": encoder * 2}
    command = render_router(epd_mode, VARIABLES, peers).command
    assert command == [
        "/usr/local/bin/vllm-router",
        "--vllm-pd-disaggregation",
        "--kv-connector",
        "nixl",
        "--prefill",
        "http://10.0.0.1:42001",
        "--prefill",
        "http://[2001:db8::2]:42000",
        "--decode",
        "http://10.0.0.3:40028",
        "--epd-config",
        '{"encoder_urls":["http://10.0.0.2:42003","http://[2001:db8::3]:42002"],'
        '"consumer_zmq_addrs":{"http://10.0.0.1:42001":"tcp://10.0.0.1:42124",'
        '"http://[2001:db8::2]:42000":"tcp://[2001:db8::2]:42123"}}',
    ]
    reversed_peers = {role: list(reversed(items)) for role, items in peers.items()}
    assert render_router(epd_mode, VARIABLES, reversed_peers).command == command

    monkeypatch.setattr(
        "gpustack.server.pd.mode_catalog.get_pd_mode", lambda _: epd_mode
    )
    projected = apply_managed_router(
        _pd_model(), "router", peers=peers, variables=VARIABLES
    )
    assert projected.image_name == "gpustack/mirrored-vllm-router:v0.1.17"
    assert shlex.split(projected.run_command) == command


@pytest.mark.parametrize("missing", ["encoder", "prefill", "decode", "ec_control"])
def test_epd_native_arguments_require_renderable_members(epd_mode, missing):
    peers = {
        **PEERS,
        "encoder": [PeerAddress("10.0.0.4", 40030)],
        "prefill": [PeerAddress("10.0.0.1", 40027, {"ec_control": 40100})],
    }
    if missing == "ec_control":
        peers["prefill"] = PEERS["prefill"]
    else:
        del peers[missing]

    with pytest.raises(RouterPeersUnavailable, match=missing):
        render_router(epd_mode, VARIABLES, peers)


def test_epd_native_arguments_reject_ambiguous_prefill_endpoint(epd_mode):
    peers = {
        **PEERS,
        "encoder": [PeerAddress("10.0.0.4", 40030)],
        "prefill": [
            PeerAddress("10.0.0.1", 40027, {"ec_control": 40100}),
            PeerAddress("10.0.0.1", 40027, {"ec_control": 40101}),
        ],
    }
    with pytest.raises(RouterPeersUnavailable, match="conflicting.*40027"):
        render_router(epd_mode, VARIABLES, peers)


def test_epd_generated_peer_defaults_are_editable(epd_mode):
    from gpustack.utils.pd_router_membership import router_peer_defaults

    assert epd_mode.router.platform_owned_flags == [
        "--prefill",
        "--decode",
        "--epd-config",
    ]
    model_dump = epd_mode.model_dump()
    assert PDMode.model_validate(model_dump).model_dump() == model_dump
    assert set(epd_mode.router.peers.required_roles) == {"encoder", "prefill", "decode"}

    defaults = router_peer_defaults(epd_mode.router)
    assert defaults == [
        "--prefill",
        "http://{{peer.ip}}:{{peer.port}}",
        "--decode",
        "http://{{peer.ip}}:{{peer.port}}",
        "--epd-config",
        '{"encoder_urls":{{encoder_urls_json}},'
        '"consumer_zmq_addrs":{{consumer_zmq_addrs_json}}}',
    ]
    peers = {
        **PEERS,
        "encoder": [PeerAddress("10.0.0.4", 40030)],
        "prefill": [
            PeerAddress("2001:db8::2", 42000, {"ec_control": 42123}),
            PeerAddress("10.0.0.1", 40027, {"ec_control": 40100}),
        ],
    }
    command = render_router(
        epd_mode,
        VARIABLES,
        peers,
        parameters=[
            "--prefill",
            defaults[1] + "/custom",
            "--decode=http://custom:9000",
            "--epd-config",
            defaults[-1].replace("{{encoder_urls_json}}", '["http://custom:9001"]'),
            "--kv-connector=test",
        ],
        suppressed={"--vllm-pd-disaggregation"},
    ).command
    assert command.count("--prefill") == 2
    assert [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--prefill"
    ] == [
        "http://10.0.0.1:40027/custom",
        "http://[2001:db8::2]:42000/custom",
    ]
    assert "--decode" not in command
    assert command.count("--decode=http://custom:9000") == 1
    assert "--kv-connector" not in command
    assert command.count("--kv-connector=test") == 1
    assert "--vllm-pd-disaggregation" not in command
    assert command.count("--epd-config") == 1
    assert json.loads(command[command.index("--epd-config") + 1]) == {
        "encoder_urls": ["http://custom:9001"],
        "consumer_zmq_addrs": {
            "http://10.0.0.1:40027": "tcp://10.0.0.1:40100",
            "http://[2001:db8::2]:42000": "tcp://[2001:db8::2]:42123",
        },
    }


def test_router_accepts_literal_peer_edits_after_removing_the_default(epd_mode):
    command = render_router(
        epd_mode,
        VARIABLES,
        {},
        parameters=["--prefill http://other:8000", "--epd-config={}"],
        suppressed={"--decode"},
    ).command
    assert command.count("--prefill") == 1
    assert command[command.index("--prefill") + 1] == "http://other:8000"
    assert "--decode" not in command
    assert "--epd-config" not in command
    assert command.count("--epd-config={}") == 1


@pytest.mark.parametrize(
    "field,change,error",
    [
        ("encoder_urls", {"each": "router"}, "encoder.*prefill.*decode"),
        ("consumer_zmq_addrs", {"each": "decode"}, "decode.*ec_control"),
        ("consumer_zmq_addrs", {"key": "http://{{worker_ip}}"}, "worker_ip"),
    ],
)
def test_epd_catalog_rejects_invalid_peer_templates(epd_mode, field, change, error):
    data = epd_mode.model_dump()
    data["router"]["peers"]["json_args"][0]["value"][field].update(change)
    with pytest.raises(ValidationError, match=error):
        PDMode.model_validate(data)


# --- collecting the addresses ---------------------------------------------- #


class _Instance:
    def __init__(self, role, group_id, worker_id, port, state):
        self.role = role
        self.group_id = group_id
        self.worker_id = worker_id
        self.port = port
        self.state = state


def _instances():
    from gpustack.schemas.models import ModelInstanceStateEnum as S

    return [
        _Instance("prefill", "g1", 1, 40027, S.RUNNING),
        _Instance("prefill", "g1", 2, 40029, S.RUNNING),
        _Instance("decode", "g1", 1, 40028, S.RUNNING),
        _Instance("router", "g1", 1, 40030, S.RUNNING),
        # Another generation of the same model.
        _Instance("prefill", "g2", 1, 40031, S.RUNNING),
        # Not started, so its port is not yet its own.
        _Instance("decode", "g1", 2, 40032, S.PENDING),
        # A plain model's instance.
        _Instance(None, None, 1, 40033, S.RUNNING),
    ]


IPS = {1: "10.0.0.1", 2: "10.0.0.2"}


def test_peers_are_scoped_to_one_generation():
    """The pairing boundary doing its job: a router that could resolve another
    generation's member is exactly the cross-generation pair `group_id` exists
    to make structurally impossible."""
    peers = group_peer_addresses(_instances(), "g1", IPS)

    assert peers["prefill"] == [
        PeerAddress("10.0.0.1", 40027),
        PeerAddress("10.0.0.2", 40029),
    ]
    assert PeerAddress("10.0.0.1", 40031) not in peers["prefill"]


def test_only_running_members_contribute_an_address():
    """Ports are assigned worker-side at start, so an address read off a member
    that has not started is a placeholder the router would carry for life."""
    peers = group_peer_addresses(_instances(), "g1", IPS)

    assert peers["decode"] == [PeerAddress("10.0.0.1", 40028)]


def test_the_order_is_stable():
    """An unchanged membership must render an unchanged command, or every
    reconcile looks like a spec change to anything comparing commands."""
    once = group_peer_addresses(_instances(), "g1", IPS)
    again = group_peer_addresses(list(reversed(_instances())), "g1", IPS)

    assert once == again


def test_a_worker_with_no_known_ip_is_skipped_not_guessed():
    peers = group_peer_addresses(_instances(), "g1", {1: "10.0.0.1"})

    assert peers["prefill"] == [PeerAddress("10.0.0.1", 40027)]


def test_epd_argv_uses_current_group_members_and_worker_addresses(epd_mode):
    from gpustack.schemas.models import ModelInstanceStateEnum as S

    prefill = _Instance("prefill", "g1", 1, 42000, S.RUNNING)
    prefill.named_ports = {"ec_control": SimpleNamespace(base=42001)}
    encoder = _Instance("encoder", "g1", 2, 42002, S.RUNNING)
    encoder.worker_ip = "10.0.0.99"
    draining = _Instance("encoder", "g1", 3, 42003, S.RUNNING)
    draining.draining_since = True
    members = [
        prefill,
        encoder,
        draining,
        _Instance("decode", "g1", 1, 42004, S.RUNNING),
        _Instance("encoder", "g2", 3, 42005, S.RUNNING),
        _Instance("encoder", "g1", 3, 42006, S.STARTING),
        _Instance("encoder", "g1", 4, 42007, S.RUNNING),
    ]
    current_ips = {**IPS, 3: "10.0.0.3"}
    peers = group_peer_addresses(members, "g1", current_ips)
    command = render_router(epd_mode, VARIABLES, peers).command
    assert json.loads(command[-1]) == {
        "encoder_urls": ["http://10.0.0.2:42002"],
        "consumer_zmq_addrs": {"http://10.0.0.1:42000": "tcp://10.0.0.1:42001"},
    }
    current_ips[2] = "10.0.0.5"
    prefill.named_ports["ec_control"].base = 42008
    changed = render_router(
        epd_mode, VARIABLES, group_peer_addresses(members, "g1", current_ips)
    ).command
    assert json.loads(changed[-1]) == {
        "encoder_urls": ["http://10.0.0.5:42002"],
        "consumer_zmq_addrs": {"http://10.0.0.1:42000": "tcp://10.0.0.1:42008"},
    }


# --- materialising a managed router ---------------------------------------- #


def _pd_model(router_role=None):
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        PDModeEnum,
        RoleSpec,
        SourceEnum,
    )

    return Model(
        id=32,
        name="qwen3-0.6b",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        owner_principal_id=1,
        backend="vLLM",
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            router_role or RoleSpec(name="router", replicas=1),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )


def test_a_managed_router_becomes_a_custom_backend_deployment():
    """Nothing new is taught to the worker: a router IS an image plus a command
    line, which is what the custom backend already deploys."""
    from gpustack.schemas.models import BackendEnum
    from gpustack.worker.pd_router import apply_managed_router

    model = apply_managed_router(_pd_model(), "router")

    assert model.backend == BackendEnum.CUSTOM


def test_a_router_does_not_inherit_the_groups_engine():
    """Inheriting vLLM would launch an inference server in the router's
    container and try to serve the model weights from it."""
    from gpustack.worker.pd_router import apply_managed_router

    assert _pd_model().backend == "vLLM"
    assert apply_managed_router(_pd_model(), "router").backend != "vLLM"


def test_the_gpu_roles_are_untouched():
    from gpustack.worker.pd_router import apply_managed_router

    for role in ("prefill", "decode"):
        model = apply_managed_router(_pd_model(), role)
        assert model.backend == "vLLM"
        assert model.run_command is None


def test_a_role_less_model_is_untouched():
    from gpustack.schemas.models import Model, SourceEnum
    from gpustack.worker.pd_router import apply_managed_router

    plain = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
    )
    assert apply_managed_router(plain, None) is plain


def test_a_user_supplied_router_keeps_its_own_command():
    """A full role command is executed without the catalog's invocation."""
    from gpustack.schemas.models import RoleSpec
    from gpustack.worker.pd_router import apply_managed_router, is_managed_router

    model = _pd_model(
        RoleSpec(
            name="router",
            replicas=1,
            image_name="me/my-router:1",
            run_command="my-router --serve",
        )
    )
    assert is_managed_router(model, "router") is True
    projected = apply_managed_router(model, "router", peers=PEERS, variables=VARIABLES)
    assert projected.run_command == "my-router --serve"
    assert projected.image_name == "me/my-router:1"


def test_with_peers_the_command_is_materialised():
    from gpustack.worker.pd_router import apply_managed_router

    model = apply_managed_router(
        _pd_model(), "router", peers=PEERS, variables=VARIABLES
    )

    assert model.image_name == "gpustack/runner:cuda12.9-vllm0.17.1"
    assert model.run_command.startswith("vllm-router ")
    assert "--prefill http://10.0.0.1:40027" in model.run_command


def test_without_peers_only_the_backend_moves():
    """The serve manager asks before the child process exists and needs only
    the backend; rendering a command from addresses there would render it
    twice."""
    from gpustack.worker.pd_router import apply_managed_router

    model = apply_managed_router(_pd_model(), "router")

    assert model.run_command is None
    assert model.image_name is None


def test_materialisation_does_not_reach_the_stored_spec():
    """Same rule as the projection it extends. A router's command holds its
    peers' addresses, which change on every scale, so a persisted one is wrong
    as soon as anything moves."""
    from gpustack.worker.pd_router import apply_managed_router

    original = _pd_model()
    apply_managed_router(original, "router", peers=PEERS, variables=VARIABLES)

    router_role = next(r for r in original.roles if r.name == "router")
    assert router_role.run_command is None
    assert original.run_command is None
    assert original.backend == "vLLM"


# --- resolving the router's image ------------------------------------------ #


def test_the_runner_image_is_resolved_against_the_groups_engine():
    """The router binary ships inside the ENGINE's runner image, so the
    ENGINE's spec and backend row are what have to reach the resolver.

    A managed router is switched to the `custom` backend before this runs, and
    `custom` is neither a runner service nor a backend row, so both resolution
    paths come back empty and the literal `{{runner_image}}` placeholder
    reaches the container runtime, which rejects it as an invalid image
    reference. Naming the engine's backend in the call is not enough on its
    own: it does not change which model gets read.
    """
    from types import SimpleNamespace

    from gpustack.schemas.models import BackendEnum
    from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
    from gpustack.worker.backends.base import InferenceServer

    asked = {}
    engine_row = SimpleNamespace(backend_name=BackendEnum.VLLM.value)
    spec = SimpleNamespace(
        backend=BackendEnum.VLLM.value, backend_version="0.20.2-ascend-pd-custom"
    )

    def _resolve_image(backend=None, spec=None, inference_backend=None):
        asked.update(backend=backend, spec=spec, inference_backend=inference_backend)
        return "gpustack/runner:cuda12.9-vllm0.17.1", None

    fake = SimpleNamespace(
        _worker=SimpleNamespace(ifname="eno1", name="node-a"),
        _config=SimpleNamespace(kv_transfer_ifname=None),
        # The unprojected model still carries the group's engine; the projected
        # one has been switched to Custom.
        _model_spec=spec,
        _model=SimpleNamespace(backend=BackendEnum.CUSTOM.value),
        _resolve_image=_resolve_image,
        _engine_inference_backend=lambda _spec: engine_row,
        _net_device_plane=lambda: PDNetDevicePlaneEnum.DATA,
    )

    variables = InferenceServer._pd_template_variables(fake)

    assert asked["backend"] == BackendEnum.VLLM.value
    assert asked["spec"] is spec, (
        "the resolver reads the model it is given; without the spec it reads "
        "the projected one, whose backend is custom"
    )
    assert asked["inference_backend"] is engine_row, (
        "a custom backend version's image lives only on the backend row, and "
        "the row this server was handed is the router's own — which is None"
    )
    assert variables["runner_image"] == "gpustack/runner:cuda12.9-vllm0.17.1"


def test_dynamo_runner_image_is_resolved_from_builtin_inference_backend():
    from types import SimpleNamespace

    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.schemas.models import BackendEnum
    from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
    from gpustack.worker.backends.base import InferenceServer

    dynamo_backend = next(
        b for b in get_built_in_backend() if b.backend_name == BackendEnum.DYNAMO.value
    )
    spec = SimpleNamespace(
        backend=BackendEnum.DYNAMO.value,
        backend_version="1.3.0",
        image_name=None,
    )

    fake = SimpleNamespace(
        _worker=SimpleNamespace(ifname="eno1", name="node-a"),
        _config=SimpleNamespace(kv_transfer_ifname=None),
        _model_spec=spec,
        _model=SimpleNamespace(backend=BackendEnum.CUSTOM.value),
        _resolve_image=lambda backend=None, spec=None, inference_backend=None: (
            inference_backend.get_image_name(spec.backend_version)
        ),
        _engine_inference_backend=lambda _spec: dynamo_backend,
        _net_device_plane=lambda: PDNetDevicePlaneEnum.DATA,
    )

    variables = InferenceServer._pd_template_variables(fake)
    assert variables["runner_image"] == "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.3.0"


@pytest.mark.parametrize("version", [None, "0.30.0"])
def test_router_image_resolution_uses_its_independent_backend(version):
    from types import SimpleNamespace

    from gpustack.schemas.models import RoleSpec, role_effective_model
    from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
    from gpustack.worker.backends.base import InferenceServer

    model = _pd_model(
        RoleSpec(name="router", backend="SGLang", backend_version=version)
    )
    model.image_name = "parent/vllm:custom"
    asked = {}

    def resolve_image(**kwargs):
        asked.update(kwargs)
        return "role/runner:image", version

    fake = SimpleNamespace(
        _worker=SimpleNamespace(ifname="eno1", name="node-a"),
        _config=SimpleNamespace(kv_transfer_ifname=None),
        _model_spec=model,
        _model=role_effective_model(model, "router"),
        _model_instance=SimpleNamespace(role="router"),
        _resolve_image=resolve_image,
        _engine_inference_backend=lambda spec: SimpleNamespace(
            backend_name=spec.backend
        ),
        _net_device_plane=lambda: PDNetDevicePlaneEnum.DATA,
    )
    variables = InferenceServer._pd_template_variables(fake)

    assert asked["backend"] == "SGLang"
    assert asked["spec"].backend_version == version
    assert asked["spec"].image_name is None
    assert variables["runner_image"] == "role/runner:image"


# --- which plane the derived NIC rides -------------------------------------- #


def test_the_net_device_plane_comes_from_the_deployments_recipe():
    """The judgement is the catalog's, and this is the seam that carries it.

    `{{net_device}}` lands on `UCX_NET_DEVICES` in one recipe and on
    `HCCL_SOCKET_IFNAME` in another, which is why the value is derived
    differently for the two — and why deciding it here by mode name would be an
    if-else the next Ascend-family recipe falls off.
    """
    from types import SimpleNamespace

    from gpustack.schemas.models import PDModeEnum
    from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
    from gpustack.worker.backends.base import InferenceServer

    def _plane_for(mode):
        fake = SimpleNamespace(
            _model_spec=SimpleNamespace(disaggregation=SimpleNamespace(mode=mode)),
            _model=None,
        )
        return InferenceServer._net_device_plane(fake)

    assert _plane_for(PDModeEnum.VLLM_ASCEND_MOONCAKE) == PDNetDevicePlaneEnum.CONTROL
    assert _plane_for(PDModeEnum.VLLM_NIXL) == PDNetDevicePlaneEnum.DATA
    # The enum's own value, not just the member: the spec carries whichever
    # `disaggregation.mode` was deserialized into.
    assert (
        _plane_for(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
        == PDNetDevicePlaneEnum.CONTROL
    )


def test_an_unanswerable_plane_degrades_to_the_stricter_one():
    """A mode the catalog cannot answer for must not relax the multi-NIC
    refusal: `data` then costs an operator one `kv_transfer_ifname`, where the other
    direction would put KV bytes on the management NIC without saying so."""
    from types import SimpleNamespace

    from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
    from gpustack.worker.backends.base import InferenceServer

    for model in (
        None,
        SimpleNamespace(disaggregation=None),
        SimpleNamespace(disaggregation=SimpleNamespace(mode="no-such-recipe")),
    ):
        fake = SimpleNamespace(_model_spec=None, _model=model)
        assert InferenceServer._net_device_plane(fake) == PDNetDevicePlaneEnum.DATA


def test_get_model_does_not_materialise_the_router():
    """The materialisation needs `inference_backend`, which `__init__` assigns
    after `get_model()` returns. Doing it inside `get_model()` is what made the
    resolution fail silently."""
    import inspect

    from gpustack.worker.backends import base

    source = inspect.getsource(base.InferenceServer.get_model)
    assert "_apply_managed_router" not in source

    # `__init__` is wrapped by a timing decorator, so its source has to come
    # from the file rather than from the callable.
    text = inspect.getsource(base)
    assigned = text.index("self.inference_backend = inference_backend")
    materialised = text.index("self._model = self._apply_managed_router(self._model)")
    fallback = text.index("backend_name=BackendEnum.CUSTOM.value")
    guard = text.index("not specified or not found")

    # After the backend registry exists — resolving the runner image reads it.
    assert (
        assigned < materialised
    ), "the router must be materialised after the backend registry exists"
    # And before the fallback that synthesises a custom backend out of an image
    # and a run command, because those are exactly what it produces.
    assert (
        materialised < fallback < guard
    ), "the router must be materialised before the custom-backend fallback"


def test_the_groups_engine_parameters_do_not_reach_the_router():
    """Observed on a live pod: `--max-model-len=8192` was appended to a
    vllm-router invocation, which has no such flag. Model-level parameters are
    inherited by projection like any other field, and the custom backend
    appends them to whatever command it is handed. The catalog's command is
    complete by construction, so there is nothing for them to add."""
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model()
    model.backend_parameters = ["--max-model-len=8192"]

    projected = apply_managed_router(model, "router", peers=PEERS, variables=VARIABLES)

    assert projected.backend_parameters == []
    assert "--max-model-len" not in projected.run_command
    # The stored spec is untouched — a router materialisation must not reach
    # back into what the engine members read.
    assert model.backend_parameters == ["--max-model-len=8192"]


def test_a_routers_own_named_band_reaches_its_command():
    """The engine roles get `{{ports.<name>}}` from the injector, which builds
    its own context. The router never goes through the injector, so its
    `--prometheus-port` reached the container as the literal placeholder — the
    band was allocated and declared as a host port, and the process was told to
    bind a string."""
    from gpustack.worker.pd_router import apply_managed_router

    variables = dict(VARIABLES)
    variables["ports.prometheus"] = 40002

    projected = apply_managed_router(
        _pd_model(), "router", peers=PEERS, variables=variables
    )

    assert "--prometheus-port 40002" in projected.run_command
    assert "{{" not in projected.run_command


def test_a_role_image_survives_the_catalogs():
    """ "Bring your own router image" without also writing the invocation. The
    runner image does not ship `vllm-router` today, so this is the only way to
    run one at all until it does."""
    from gpustack.schemas.models import RoleSpec
    from gpustack.worker.pd_router import apply_managed_router, is_managed_router

    from gpustack.schemas.models import role_effective_model

    model = _pd_model(RoleSpec(name="router", replicas=1, image_name="me/has-router:1"))
    assert is_managed_router(model, "router") is True

    # The projection runs first in production, so the role's image is already
    # on the model by the time the router is materialised.
    projected = apply_managed_router(
        role_effective_model(model, "router"),
        "router",
        peers=PEERS,
        variables=VARIABLES,
    )

    assert projected.image_name == "me/has-router:1"
    # The catalog still supplies the invocation, peers included.
    assert projected.run_command.startswith("vllm-router ")
    assert "--prefill http://10.0.0.1:40027" in projected.run_command


@pytest.mark.parametrize(
    "mode",
    [
        "vllm-nixl",
        "vllm-mooncake",
        "vllm-ascend-mooncake",
        "sglang-nixl",
        "sglang-mooncake",
    ],
)
def test_image_only_custom_router_uses_runtime_peers_and_keeps_management(mode):
    from gpustack.schemas.models import (
        BackendEnum,
        DisaggregationSpec,
        RoleSpec,
        role_effective_model,
    )
    from gpustack.validation.pd.roles import validate_roles
    from gpustack.worker.pd_router import (
        apply_managed_router,
        is_managed_router,
        managed_router_health_path,
    )
    from gpustack.utils.pd_router_membership import membership_update_policy

    router = RoleSpec(
        name="router",
        backend=BackendEnum.CUSTOM,
        image_name="upstream/router:compatible",
    )
    model = _pd_model(router)
    model.backend = "SGLang" if mode.startswith("sglang-") else "vLLM"
    model.disaggregation = DisaggregationSpec(mode=mode)
    validate_roles(model)
    assert is_managed_router(model, "router")
    assert (
        apply_managed_router(
            role_effective_model(model, "router"), "router"
        ).run_command
        is None
    )

    peers = {
        "prefill": [PeerAddress("10.0.0.11", 41001, {"bootstrap": 41002})],
        "decode": [PeerAddress("10.0.0.12", 42001)],
    }
    launch = apply_managed_router(
        role_effective_model(model, "router"),
        "router",
        peers=peers,
        variables=VARIABLES,
    )
    assert launch.image_name == router.image_name
    assert "--prefill http://10.0.0.11:41001" in launch.run_command
    assert "--decode http://10.0.0.12:42001" in launch.run_command
    assert managed_router_health_path(model, "router") == "/health"
    assert (
        membership_update_policy(model, get_pd_mode(mode))
        == get_pd_mode(mode).router.membership_update
    )
    assert router.run_command is None

    peers["decode"] = [PeerAddress("10.0.0.13", 43001)]
    replacement = apply_managed_router(
        role_effective_model(model, "router"),
        "router",
        peers=peers,
        variables=VARIABLES,
    )
    assert "--decode http://10.0.0.13:43001" in replacement.run_command
    assert "10.0.0.12:42001" not in replacement.run_command


def test_a_role_command_survives_the_catalogs():
    """The mirror: a hand-written invocation of something already in the
    engine's runner image."""
    from gpustack.schemas.models import RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    from gpustack.schemas.models import role_effective_model

    model = _pd_model(RoleSpec(name="router", replicas=1, run_command="my-router --go"))

    projected = apply_managed_router(
        role_effective_model(model, "router"),
        "router",
        peers=PEERS,
        variables=VARIABLES,
    )

    assert projected.run_command == "my-router --go"
    assert projected.image_name == "gpustack/runner:cuda12.9-vllm0.17.1"


# --- a peer's own named ports ---------------------------------------------- #


def test_each_prefill_peer_carries_its_own_bootstrap_port():
    """SGLang's `--prefill URL BOOTSTRAP_PORT`, which the deployment scope
    cannot express: the band is allocated per member because the engine's fixed
    default (8998) collides as soon as two prefills share a host, so there is no
    single value for the whole render."""
    peers = {
        "prefill": [
            PeerAddress("10.0.0.1", 40101, {"bootstrap": 40300}),
            PeerAddress("10.0.0.2", 40111, {"bootstrap": 40400}),
        ],
        "decode": [PeerAddress("10.0.0.3", 40102)],
    }

    command = render_router(get_pd_mode("sglang-mooncake"), VARIABLES, peers).command

    # Separate argv tokens, not one string: the router parses the pair
    # positionally.
    i = command.index("--prefill")
    assert command[i : i + 3] == ["--prefill", "http://10.0.0.1:40101", "40300"]
    j = command.index("--prefill", i + 1)
    assert command[j : j + 3] == ["--prefill", "http://10.0.0.2:40111", "40400"]


def test_a_peer_port_never_resolves_from_the_deployment_scope():
    """The regression that shipped: `{{ports.bootstrap}}` in a peer address
    reached the router verbatim, and `sglang_router` would have parsed the
    literal `{{ports.bootstrap}}` as a port number. Nothing in a rendered
    command may carry an unresolved placeholder."""
    peers = {
        "prefill": [PeerAddress("10.0.0.1", 40101, {"bootstrap": 40300})],
        "decode": [PeerAddress("10.0.0.3", 40102)],
    }

    for mode in ("sglang-mooncake", "sglang-nixl"):
        command = render_router(get_pd_mode(mode), VARIABLES, peers).command
        unresolved = [c for c in command if "{{" in str(c)]
        assert not unresolved, f"{mode} left {unresolved}"


def test_a_decode_peer_needs_no_band_and_renders_without_one():
    peers = {
        "prefill": [PeerAddress("10.0.0.1", 40101, {"bootstrap": 40300})],
        "decode": [PeerAddress("10.0.0.3", 40102)],
    }

    command = render_router(get_pd_mode("sglang-mooncake"), VARIABLES, peers).command

    i = command.index("--decode")
    assert command[i : i + 2] == ["--decode", "http://10.0.0.3:40102"]


def test_a_router_that_needs_env_to_boot_gets_it_from_the_catalog():
    """Some routers cannot start without an environment variable: a Python
    proxy that imports vllm.logger pulls in torch_npu, which refuses to load
    with no accelerator visible -- and the router is the one role that is
    cpu_only by design.

    The case is synthetic here, since the shipped modes run vllm-router, a Rust
    binary that imports no torch at all. No shipped mode needs the escape hatch
    today, and the catalog should not lose the ability to express it for that
    reason."""
    from copy import deepcopy

    from gpustack.worker.pd_router import render_router

    mode = deepcopy(get_pd_mode("vllm-nixl"))
    mode.router.env = {"NEEDS_THIS_TO_BOOT": "0"}
    plan = render_router(mode, VARIABLES, PEERS)

    assert plan.env["NEEDS_THIS_TO_BOOT"] == "0"


def test_catalog_env_is_a_default_the_deployment_can_override():
    """The other way round from image and command, which yield wholesale to
    the role: these are boot requirements, so the ones a user did not speak to
    still arrive."""
    from gpustack.schemas.models import PDModeEnum, RoleSpec, role_effective_model
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(
        RoleSpec(
            name="router",
            replicas=1,
            env={"TORCH_DEVICE_BACKEND_AUTOLOAD": "1", "MY_OWN": "x"},
        )
    )
    model.disaggregation.mode = PDModeEnum.VLLM_ASCEND_MOONCAKE

    # The worker projects the role before it materialises the router, so the
    # role's env is already on the model by the time the catalog's is merged.
    projected = apply_managed_router(
        role_effective_model(model, "router"),
        "router",
        peers=PEERS,
        variables=VARIABLES,
    )

    assert projected.env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"
    assert projected.env["MY_OWN"] == "x"


def test_a_router_env_placeholder_is_rendered_not_passed_through():
    """Same failure the whole template layer exists for: an unrendered
    {{worker_ip}} reached a container once and became `ZMQError: No such
    device`."""
    from gpustack.schemas.pd_modes import (
        PDMode,
        PDPeerStyleEnum,
        PDRouter,
        PDRouterPeers,
        PDRouterProtocolEnum,
    )
    from gpustack.worker.pd_router import render_router

    mode = PDMode(
        name="test-router-env",
        router=PDRouter(
            protocol=PDRouterProtocolEnum.TWO_HOP,
            image="img",
            command=["run"],
            env={"ADVERTISE": "{{worker_ip}}"},
            peers=PDRouterPeers(
                style=PDPeerStyleEnum.REPEATED_FLAG,
                prefill={
                    "flag": "--prefill",
                    "value": "http://{{peer.ip}}:{{peer.port}}",
                },
                decode={
                    "flag": "--decode",
                    "value": "http://{{peer.ip}}:{{peer.port}}",
                },
            ),
        ),
    )

    plan = render_router(mode, VARIABLES, PEERS)

    assert plan.env["ADVERTISE"] == "192.168.50.15"


@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-ascend-mooncake"])
def test_the_routers_role_parameters_reach_the_final_command(mode):
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.worker.pd_router import apply_managed_router

    def _model(router_params):
        return Model(
            name="m",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            backend_parameters=["--max-model-len=8192"],
            disaggregation=DisaggregationSpec(mode=mode),
            roles=[
                RoleSpec(name="prefill", replicas=1),
                RoleSpec(name="decode", replicas=1),
                RoleSpec(name="router", replicas=1, backend_parameters=router_params),
            ],
        )

    peers = {
        "prefill": [PeerAddress(ip="10.0.0.1", port=8000)],
        "decode": [PeerAddress(ip="10.0.0.2", port=8000)],
    }
    variables = {
        "worker_ip": "10.0.0.9",
        "port": 8080,
        "ports": {"prometheus": 40001},
        "runner_image": "img",
    }

    def argv(router_params):
        applied = apply_managed_router(
            _model(router_params), "router", peers=peers, variables=variables
        )
        return shlex.split(applied.run_command) + applied._rendered_router_parameters

    for params in (None, []):
        assert "--max-model-len=8192" not in argv(params)

    command = argv(["--cb-failure-threshold", "21"])
    assert command.count("--cb-failure-threshold") == 1
    assert command[command.index("--cb-failure-threshold") + 1] == "21"


# --- the router's readiness probe ------------------------------------------ #


def test_every_shipped_recipe_declares_the_router_a_health_path():
    """Without one the probe has nothing to call, and the generic path reads a
    custom backend with no registered health path as "always ready" — which is
    the router, the group's only entrance, reporting RUNNING the moment its
    container exists."""
    for mode in load_pd_modes():
        if mode.router is None:
            continue
        if mode.router.protocol.value == "user_provided":
            # The user brings the binary, so GPUStack cannot know its paths.
            continue
        assert mode.router.health_path, (
            f"PD mode {mode.name!r} declares a managed router with no " f"health_path"
        )


def test_the_health_path_reaches_the_probe():
    """`managed_router_health_path` is what closes the gap between the catalog
    declaring a path and the worker probing one."""
    from gpustack.worker.pd_router import (
        apply_managed_router,
        managed_router_health_path,
    )

    model = _pd_model()

    # The router, as the serve manager sees it: already projected onto the
    # custom backend, which is exactly the shape that has no registered path.
    from gpustack.schemas.models import BackendEnum

    projected = apply_managed_router(model, "router")
    assert projected.backend == BackendEnum.CUSTOM
    assert managed_router_health_path(projected, "router") == "/health"

    # Measured on vllm-router 0.20.2: `/health_generate` answers 503 on a group
    # that serves correctly, because it counts `regular` workers and a
    # disaggregated group has only prefill and decode ones.
    assert managed_router_health_path(projected, "router") != "/health_generate"


def test_only_the_router_has_a_declared_path():
    """An engine role keeps the generic probe — it is a vLLM or SGLang server
    and the backend's own health path is the right one for it."""
    from gpustack.worker.pd_router import managed_router_health_path

    model = _pd_model()
    assert managed_router_health_path(model, "prefill") is None
    assert managed_router_health_path(model, "decode") is None


def test_a_user_provided_router_keeps_the_generic_probe():
    """Supplying both an image and a command opts out of the managed shape, so
    nothing here claims to know what that binary serves."""
    from gpustack.schemas.models import RoleSpec
    from gpustack.worker.pd_router import managed_router_health_path

    model = _pd_model(
        RoleSpec(
            name="router",
            replicas=1,
            image_name="me/router:1",
            run_command="my-router --go",
        )
    )
    assert managed_router_health_path(model, "router") is None


def test_a_role_less_model_has_no_router_path():
    from gpustack.schemas.models import Model, SourceEnum
    from gpustack.worker.pd_router import managed_router_health_path

    plain = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
    )
    assert managed_router_health_path(plain, None) is None


def _static_hybrid_member(role, member_id, local_sizes=(2, 2)):
    from gpustack.schemas.models import DistributedServers, PortBand
    from tests.utils.model import new_hybrid_workload, new_model_instance

    member = new_model_instance(
        member_id,
        f"member-{member_id}",
        32,
        worker_id=1,
        state="running",
        gpu_indexes=[0, 1],
    )
    member.role, member.group_id = role, "g"
    member.worker_ip, member.port = "10.0.0.1", 8000 + member_id
    member.named_ports = {"bootstrap": PortBand(base=9000 + member_id)}
    tasks = []
    for worker_id, local_dp in enumerate(local_sizes, 1):
        fields = (
            {"api_port": member.port, "dp_size": local_dp, "ready": True}
            if local_dp is not None
            else {}
        )
        tasks.append(
            new_hybrid_workload(
                worker_id,
                state="running",
                component={"kind": "vllm_hybrid", **fields},
            )
        )
    member.distributed_servers = DistributedServers(
        subordinate_workers=[
            {"worker_id": i, "gpu_indexes": [0, 1]}
            for i in range(2, len(local_sizes) + 1)
        ],
        workloads=tasks,
    )
    return member


@pytest.mark.parametrize(
    "prefill_sizes,decode_sizes,expected",
    [((2, 2), (2,), 2), ((1, None, 1, None), (1, None), 1)],
)
def test_static_hybrid_router_uses_one_local_dp_for_all_actual_apis(
    prefill_sizes, decode_sizes, expected
):
    from gpustack.schemas.models import PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    members = [
        _static_hybrid_member("prefill", 1, prefill_sizes),
        _static_hybrid_member("decode", 2, decode_sizes),
    ]
    for role, sizes in zip(model.roles, (prefill_sizes, decode_sizes)):
        dp = sum(size or 0 for size in sizes)
        role.backend_parameters = [
            "--dph",
            f"--dp={dp}",
            f"--tp={2 * len(sizes) // dp}",
            f"--dpl={expected}",
        ]
    other = _static_hybrid_member("prefill", 3, (8,))
    other.group_id = "old"
    assert static_hybrid_router_variables(model, [*members, other], "g") == {
        "intra_node_data_parallel_size": expected
    }


@pytest.mark.parametrize('workloads', [None, []])
def test_static_hybrid_router_rejects_endpoint_without_workload(monkeypatch, workloads):
    from gpustack.schemas.models import PDModeEnum
    from gpustack.utils import model_instance_workers
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    instance = _static_hybrid_member('prefill', 1)
    endpoints = model_instance_workers.model_instance_endpoints(instance)
    monkeypatch.setattr(
        model_instance_workers, 'model_instance_endpoints', lambda _: endpoints
    )
    instance.distributed_servers.workloads = workloads
    instance.distributed_servers.orchestration_mode = (
        "managed" if instance.distributed_servers.workloads is not None else "legacy"
    )
    with pytest.raises(ValueError, match='Hybrid endpoint.*Worker 1.*workload'):
        static_hybrid_router_variables(model, [instance], 'g')


@pytest.mark.parametrize("local_sizes", [(1, 1), (2, 4)])
def test_static_hybrid_router_refuses_different_actual_api_scopes(local_sizes):
    from gpustack.schemas.models import PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    members = [
        _static_hybrid_member("prefill", 1),
        _static_hybrid_member("decode", 2, local_sizes),
    ]
    with pytest.raises(ValueError, match="same local DP"):
        static_hybrid_router_variables(model, members, "g")


@pytest.mark.parametrize("global_dp", [2, 4])
def test_static_hybrid_router_counts_internal_api_global_scope(global_dp):
    from gpustack.schemas.models import PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    model.roles[1].backend_parameters = ["--dp", str(global_dp), "--tp", "1"]
    decode = _static_hybrid_member("decode", 2)
    decode.distributed_servers.workloads = None
    decode.distributed_servers.orchestration_mode = "legacy"
    if global_dp == 2:
        assert static_hybrid_router_variables(
            model, [_static_hybrid_member("prefill", 1), decode], "g"
        ) == {"intra_node_data_parallel_size": 2}
    else:
        with pytest.raises(ValueError, match="same local DP"):
            static_hybrid_router_variables(
                model, [_static_hybrid_member("prefill", 1), decode], "g"
            )


def test_static_hybrid_router_keeps_original_role_scope_after_router_projection():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from gpustack.schemas.models import PDModeEnum, RoleSpec, role_effective_model
    from gpustack.worker.backends.base import InferenceServer

    model = _pd_model(RoleSpec(name="router", backend_parameters=["--port", "41000"]))
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    model.backend_parameters = ["--dp", "2", "--tp", "1"]
    model.roles[0].backend_parameters = ["--dph", "--dp=4", "--dpl=2", "--tp=1"]
    prefill = _static_hybrid_member("prefill", 1)
    decode = _static_hybrid_member("decode", 2, (2,))
    decode.distributed_servers.workloads = None
    decode.distributed_servers.orchestration_mode = "legacy"
    router = _static_hybrid_member("router", 3, ())
    server = SimpleNamespace(
        _model_spec=model,
        _model_instance=router,
        _clientset=SimpleNamespace(
            model_instances=SimpleNamespace(list=lambda **_: [prefill, decode, router]),
            workers=SimpleNamespace(get=lambda id: SimpleNamespace(ip=f"10.0.0.{id}")),
        ),
        _template_variables=lambda **_: dict(VARIABLES),
        _pd_template_variables=lambda: {},
        _update_model_instance=Mock(),
    )
    rendered = InferenceServer._apply_managed_router(
        server, role_effective_model(model, "router")
    )
    assert "--intra-node-data-parallel-size 2" in rendered.run_command
    argv = shlex.split(rendered.run_command) + rendered._rendered_router_parameters
    assert argv.count("--port") == 1
    assert argv[argv.index("--port") + 1] == "41000"


@pytest.mark.parametrize(
    "parameters",
    [
        None,
        ["--intra-node-data-parallel-size", "2"],
        ["--intra-node-data-parallel-size=2"],
        ["--intra-node-data-parallel", "2"],
        ["--intra-node-data-parallel-size 1 --intra-node-data-parallel-size 2"],
    ],
)
def test_static_hybrid_router_renders_one_consistent_local_dp_flag(parameters):
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(RoleSpec(name="router", backend_parameters=parameters))
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    peers = {
        "prefill": [PeerAddress("10.0.0.1", 8001, {"bootstrap": 9001})],
        "decode": [PeerAddress("10.0.0.2", 8002)],
    }
    projected = apply_managed_router(
        model,
        "router",
        peers=peers,
        variables={**VARIABLES, "intra_node_data_parallel_size": 2},
    )
    assert projected.run_command.split().count("--intra-node-data-parallel-size") == 1
    assert "--intra-node-data-parallel-size 2" in projected.run_command
    assert not projected.backend_parameters
    assert model.roles[-1].backend_parameters == parameters


@pytest.mark.parametrize(
    "parameters",
    [
        ["--intra-node-data-parallel-size", "1"],
        ["--intra-node-data-parallel-size=4"],
        ["--intra-node-data-parallel", "4"],
        ["--intra-node-data-parallel-size"],
        ["--intra-node-data-parallel-size", "bad"],
    ],
)
def test_static_hybrid_router_refuses_conflicting_or_invalid_override(parameters):
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(RoleSpec(name="router", backend_parameters=parameters))
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    with pytest.raises(ValueError, match="intra-node-data-parallel-size"):
        apply_managed_router(
            model,
            "router",
            peers=PEERS,
            variables={**VARIABLES, "intra_node_data_parallel_size": 2},
        )


def test_static_hybrid_router_keeps_other_connection_parameters():
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(
        RoleSpec(
            name="router",
            backend_parameters=["--port", "41000", "--intra-node-data-parallel-size=2"],
        )
    )
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    rendered = apply_managed_router(
        model,
        "router",
        peers=PEERS,
        variables={**VARIABLES, "intra_node_data_parallel_size": 2},
    )
    argv = shlex.split(rendered.run_command) + rendered._rendered_router_parameters
    assert argv.count("--port") == 1
    assert argv[argv.index("--port") + 1] == "41000"


@pytest.mark.parametrize('equal', [False, True])
@pytest.mark.parametrize(
    'value',
    [
        'test key with spaces',
        "test's key",
        ' leading and trailing ',
        '{"key":"test\'s key"}',
        'text --intra-node-data-parallel-size=4 --port=9999',
    ],
)
def test_static_router_parameters_preserve_values_until_launch(equal, value):
    import shlex
    from types import SimpleNamespace
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.backends.custom import CustomServer
    from gpustack.worker.pd_router import apply_managed_router

    option = (
        f'--api-key={shlex.quote(value)}'
        if equal
        else f'--api-key {shlex.quote(value)}'
    )
    parameters = ['--intra-node-data-parallel-size=2', option]
    model = _pd_model(RoleSpec(name='router', backend_parameters=parameters))
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    rendered = apply_managed_router(
        model,
        'router',
        peers=PEERS,
        variables={**VARIABLES, 'intra_node_data_parallel_size': 2},
    )
    server = CustomServer.__new__(CustomServer)
    server._model = rendered
    server._model_path = '/models/router'
    server._model_spec = model
    server._model_instance = SimpleNamespace(role="router")
    server._worker = SimpleNamespace(ip='127.0.0.1')
    server._get_selected_gpu_devices = lambda: []
    server._pd_injection_resolved, server._pd_injection_cache = True, None
    server.inference_backend = None
    argv, injected = server._build_command_args()
    expected = [f'--api-key={value}'] if equal else ['--api-key', value]
    index = argv.index(expected[0])
    assert argv[index : index + len(expected)] == expected
    assert not any('--api-key' in token for token in injected)
    assert value not in injected
    assert model.roles[-1].backend_parameters == parameters


@pytest.mark.parametrize("hybrid", [True, False])
def test_router_option_rewrite_preserves_remaining_argv(hybrid):
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.backends.base import InferenceServer
    from gpustack.worker.pd_router import apply_managed_router

    role = RoleSpec(
        name="router",
        run_command=None if hybrid else "vllm-router --enable-igw",
        backend_parameters=[
            "--intra-node-data-parallel-size=2" if hybrid else "--policy=cache_aware",
            """--model-id='prefix '={"key": "it's"}""",
            '--chat-template "  text  "',
            '--api-key ""',
        ],
    )
    model = _pd_model(role)
    if hybrid:
        model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    projected = apply_managed_router(
        model,
        "router",
        peers=PEERS,
        variables={**VARIABLES, "intra_node_data_parallel_size": 2},
    )
    server = SimpleNamespace(
        _model=projected,
        _pd_injection=lambda: None,
        _template_variables=dict,
        _parameter_format=lambda: None,
    )
    assert InferenceServer._flatten_backend_param(server) == [
        """--model-id=prefix ={"key": "it's"}""",
        "--chat-template",
        "  text  ",
        "--api-key",
        "",
    ]


def test_static_hybrid_hand_written_router_owns_its_local_dp():
    from gpustack.schemas.models import PDModeEnum, RoleSpec
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model(RoleSpec(name="router", run_command="my-router --local-dp 7"))
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    assert (
        static_hybrid_router_variables(
            model,
            [
                _static_hybrid_member("prefill", 1),
                _static_hybrid_member("decode", 2, (1,)),
            ],
            "g",
        )
        == {}
    )


def test_static_hybrid_router_counts_external_rank_api_as_one_engine():
    from gpustack.schemas.models import DistributedServers, PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables
    from tests.utils.model import new_model_instance_workload

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    decode = _static_hybrid_member("decode", 2, (1,))
    decode.gpu_indexes = [0]
    decode.distributed_servers = DistributedServers(
        workloads=[
            new_model_instance_workload(
                state="running",
                dp_rank_placements=[
                    {
                        "dp_rank": 0,
                        "node_rank": 0,
                        "gpu_indexes": [0],
                        "api_port": decode.port,
                        "ready": True,
                    }
                ],
            ),
        ]
    )
    assert static_hybrid_router_variables(
        model,
        [
            _static_hybrid_member("prefill", 1, (1,)),
            decode,
        ],
        "g",
    ) == {"intra_node_data_parallel_size": 1}


def test_static_hybrid_router_uses_last_tp_for_internal_member():
    from gpustack.schemas.models import PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    model.roles[1].backend_parameters = ["--tp", "2", "--tensor-parallel-size=4"]
    decode = _static_hybrid_member("decode", 2)
    decode.distributed_servers.workloads = None
    decode.distributed_servers.orchestration_mode = "legacy"
    decode.gpu_indexes = [0, 1, 2, 3]
    decode.distributed_servers.subordinate_workers[0].gpu_indexes = [0, 1, 2, 3]
    assert static_hybrid_router_variables(
        model, [_static_hybrid_member("prefill", 1), decode], "g"
    ) == {"intra_node_data_parallel_size": 2}


@pytest.mark.parametrize('no_servers', [False, True])
def test_static_hybrid_router_infers_internal_scope_from_existing_topology(no_servers):
    from gpustack.schemas.models import PDModeEnum
    from gpustack.worker.pd_router import static_hybrid_router_variables

    model = _pd_model()
    model.disaggregation.mode = PDModeEnum.VLLM_MOONCAKE
    model.roles[1].backend_parameters = ["--tp", "1"]
    decode = _static_hybrid_member("decode", 2)
    decode.distributed_servers.workloads = None
    decode.distributed_servers.orchestration_mode = "legacy"
    if no_servers:
        decode.distributed_servers = None
        decode.gpu_indexes = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="same local DP"):
        static_hybrid_router_variables(
            model, [_static_hybrid_member("prefill", 1), decode], "g"
        )


@pytest.mark.parametrize(
    'parameters',
    [
        ['--intra-node-data-parallel-size'],
        ['--intra-node-data-parallel-size', '--prefill', 'http://peer'],
        ['--intra-node-data-parallel-size='],
        ['--intra-node-data-parallel-size', 'bad'],
    ],
)
def test_static_router_reports_a_malformed_local_dp_value(parameters):
    from gpustack.worker.pd_router import _static_hybrid_router_parameters

    with pytest.raises(ValueError, match='requires an integer value'):
        _static_hybrid_router_parameters(parameters, 2)


@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-ascend-mooncake"])
def test_igw_catalog_uses_one_global_policy(mode):
    argv = render_router(get_pd_mode(mode), VARIABLES, PEERS).command

    assert argv.count("--policy") == 1
    assert argv[argv.index("--policy") + 1] == "cache_aware"
    assert "--prefill-policy" not in argv
    assert "--decode-policy" not in argv


def test_igw_worker_preserves_effective_global_policy_and_other_parameters():
    import shlex

    from gpustack.schemas.models import RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(
        RoleSpec(
            name="router",
            backend_parameters=[
                "--decode-policy=round_robin",
                "--policy=cache_aware",
                "--policy consistent_hash",
                "--model-id='example model'",
            ],
        )
    )
    rendered = apply_managed_router(model, "router", peers=PEERS, variables=VARIABLES)
    argv = shlex.split(rendered.run_command) + rendered._rendered_router_parameters

    assert argv.count("--policy") == 1
    assert argv[argv.index("--policy") + 1] == "consistent_hash"
    assert not any(
        token.partition("=")[0] in {"--prefill-policy", "--decode-policy"}
        for token in argv
    )
    assert "--model-id=example model" in argv


def test_custom_router_template_can_reference_kv_conductor_peers():
    from gpustack.schemas.models import ModelInstanceStateEnum as S
    from gpustack.utils.pd_router_command import (
        render_router_command_template,
        validate_router_command_template,
    )

    members = [
        *_instances(),
        _Instance("kv-conductor", "g1", 2, 43000, S.RUNNING),
        _Instance("kv-conductor", "g2", 2, 43001, S.RUNNING),
    ]
    peers = group_peer_addresses(members, "g1", IPS)
    assert "kv_conductor" in peers
    assert [(p.ip, p.port) for p in peers["kv_conductor"]] == [("10.0.0.2", 43000)]

    template = (
        "my-motor --conductor {{kv_conductor_urls | join(',')}} "
        "{% for c in kv_conductor %}--addr {{c.ip}}:{{c.port}}{% endfor %}"
    )
    validate_router_command_template(template)
    argv = render_router_command_template(template, VARIABLES, peers)
    assert argv == [
        "my-motor",
        "--conductor",
        "http://10.0.0.2:43000",
        "--addr",
        "10.0.0.2:43000",
    ]


def test_frozen_managed_router_with_custom_role_run_command_does_not_duplicate_executable():
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.worker.pd_execution import _freeze_managed_router

    mode = get_pd_mode("vllm-nixl").model_copy(deep=True)
    role = PDResolvedRole(
        backend="vLLM Router",
        image_name="example/custom-vllm-router:dev",
        image_source="role",
        run_command="/opt/bin/my-vllm-router --custom-flag 42",
        command_source="role",
        entrypoint=None,
        required_args=list(mode.router.connection_args),
    )
    _freeze_managed_router(mode.router, role)
    assert mode.router.entrypoint == []
    assert mode.router.command[:3] == [
        "/opt/bin/my-vllm-router",
        "--custom-flag",
        "42",
    ]
    assert mode.router.command.count("/opt/bin/my-vllm-router") == 1
    rendered = render_router(mode, VARIABLES, PEERS)
    assert rendered.command[:3] == ["/opt/bin/my-vllm-router", "--custom-flag", "42"]
    assert "--vllm-pd-disaggregation" in rendered.command
    assert "--prefill" in rendered.command
    assert "--decode" in rendered.command


@pytest.mark.parametrize(
    ("run_command", "backend_parameters", "suppressed", "expected_policy"),
    [
        (
            "vllm-router --enable-igw --decode-policy=round_robin",
            [],
            ["--policy"],
            None,
        ),
        (
            "vllm-router --enable-igw",
            [],
            [],
            "cache_aware",
        ),
        (
            "vllm-router --enable-igw",
            ["--policy=consistent_hash"],
            ["--policy"],
            "consistent_hash",
        ),
        (
            "vllm-router --enable-igw --policy=round_robin",
            [],
            ["--policy"],
            "round_robin",
        ),
    ],
)
def test_custom_command_igw_policy_respects_suppression_and_explicit_overrides(
    run_command, backend_parameters, suppressed, expected_policy
):
    import shlex

    from gpustack.schemas.models import RoleDefaultSuppressions, RoleSpec
    from gpustack.worker.pd_router import apply_managed_router

    model = _pd_model(
        RoleSpec(
            name="router",
            run_command=run_command,
            backend_parameters=backend_parameters,
            default_suppressions=(
                RoleDefaultSuppressions(backend_parameters=suppressed)
                if suppressed
                else None
            ),
        )
    )
    rendered = apply_managed_router(model, "router", peers=PEERS, variables=VARIABLES)
    argv = shlex.split(rendered.run_command)

    assert not any(
        token.partition("=")[0] in {"--prefill-policy", "--decode-policy"}
        for token in argv
    )
    if expected_policy is None:
        assert "--policy" not in argv
        assert argv == ["vllm-router", "--enable-igw"]
    else:
        assert argv.count("--policy") == 1
        assert argv[argv.index("--policy") + 1] == expected_policy
