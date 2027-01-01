from importlib.resources import files
from types import SimpleNamespace

import pytest
import yaml

from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    Model,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.schemas.pd_modes import (
    PDInjectTargetEnum,
    PDKVLeaseTargetEnum,
    PDMembershipAPI,
    PDTransferMetrics,
    PDMode,
    PDNetDevicePlaneEnum,
    PDPeerStyleEnum,
    PDPortScopeEnum,
    PDRouter,
    PDRouterProtocolEnum,
    PDTensorParallelPairingEnum,
    pd_model_backend_selection,
    pd_model_backend_version,
)
from gpustack.server.pd.mode_catalog import (
    PDModeCatalogError,
    get_composed_cache,
    get_kv_lease,
    get_kv_leases,
    get_pd_mode,
    get_pd_modes,
    get_transfer_metrics,
    load_pd_mode_catalog,
    load_pd_modes,
    parse_pd_mode_catalog,
    pd_mode_for_model,
    search_pd_recipes,
)

# What the shipped catalog declares, restated here only so a test that is about
# something else can fill in the modes it does not care about.
_SHIPPED_BACKENDS = {
    PDModeEnum.VLLM_NIXL.value: [BackendEnum.VLLM.value],
    PDModeEnum.VLLM_MOONCAKE.value: [BackendEnum.VLLM.value],
    PDModeEnum.VLLM_ASCEND_MOONCAKE.value: [BackendEnum.VLLM.value],
    PDModeEnum.SGLANG_MOONCAKE.value: [BackendEnum.SGLANG.value],
    PDModeEnum.SGLANG_NIXL.value: [BackendEnum.SGLANG.value],
    PDModeEnum.CUSTOM.value: [],
}


def _document(modes, kv_leases=None, kv_transfer_metrics=None, composed_cache=None):
    """A minimal catalog document whose mode names satisfy the enum
    assertion, so a test can isolate the assertion it is after.

    Every declared connector gets an all-null transfer-metrics entry unless
    the caller supplies one: the loader requires the two registries to cover
    the same connectors, and a test about something else should not have to
    restate that."""
    entries = {mode["name"]: mode for mode in modes}
    for name, backends in _SHIPPED_BACKENDS.items():
        entries.setdefault(name, {"name": name, "backends": list(backends)})
    leases = kv_leases or []
    if kv_transfer_metrics is None:
        kv_transfer_metrics = [{"connector": lease["connector"]} for lease in leases]
    document = {
        "kv_leases": leases,
        "kv_transfer_metrics": kv_transfer_metrics,
        "modes": list(entries.values()),
    }
    if composed_cache is not None:
        document["composed_cache"] = composed_cache
    return document


def test_catalog_asset_loads():
    modes = load_pd_modes(reload=True)
    assert modes, "bundled pd-modes.yaml should yield at least one mode"
    # Every shipped entry parses into a typed model, not a raw dict.
    assert all(isinstance(mode, PDMode) for mode in modes)


def _ascend_vllm_router_recipe(recipes):
    return next(
        recipe
        for recipe in recipes
        if recipe.topology == "pd" and recipe.router == "vLLM Router"
    )


def _published_catalog_document():
    asset = files("gpustack.assets").joinpath("pd-modes.yaml")
    return yaml.safe_load(asset.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["vllm-nixl", "vllm-ascend-mooncake"])
def test_vllm_event_router_stock_versions_are_declared_by_the_recipe(mode):
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes[mode]
        if recipe.topology == 'pd' and recipe.router == 'vLLM Router'
    )
    assert recipe.vllm_stock_kv_router_versions == '>=0.1.18,<0.2.0'


@pytest.mark.parametrize("version_range", ["", ">=0.1.18,invalid"])
def test_vllm_event_router_stock_version_range_is_validated(version_range):
    document = _published_catalog_document()
    mode = next(mode for mode in document["modes"] if mode["name"] == "vllm-nixl")
    mode["recipes"][0]["vllm_stock_kv_router_versions"] = version_range

    with pytest.raises(PDModeCatalogError, match="invalid vLLM stock KV Router range"):
        parse_pd_mode_catalog(document)


def test_vllm_stock_router_policy_requires_a_vllm_events_mode():
    document = _published_catalog_document()
    mode = next(mode for mode in document["modes"] if mode["name"] == "vllm-mooncake")
    mode["recipes"][0]["vllm_stock_kv_router_versions"] = ">=0.1.18,<0.2.0"

    with pytest.raises(PDModeCatalogError, match="vLLM stock KV Router range requires"):
        parse_pd_mode_catalog(document)


def test_catalog_rejects_legacy_revisions_key():
    document = _document(
        [
            {
                "name": "custom",
                "recipes": [
                    {
                        "topology": "pd",
                        "router": "Custom",
                        "revisions": [{"revision": 1}],
                    }
                ],
            }
        ]
    )
    with pytest.raises(
        PDModeCatalogError, match=r"recipe revisions are no longer supported"
    ):
        parse_pd_mode_catalog(document)


@pytest.mark.parametrize("version", ["0.29.0", "vLLM 0.29.0"])
def test_recipe_version_search_requires_a_declared_engine_constraint(version):
    assert "custom" in {recipe.mode for recipe in search_pd_recipes().items}

    matches = {recipe.mode for recipe in search_pd_recipes(version=version).items}
    assert "vllm-nixl" in matches
    assert "custom" not in matches


def test_recipe_search_lists_literal_connectors_and_optional_conductor():
    results = search_pd_recipes(connector="MooncakeConnectorV1", role="kv-conductor")
    assert [(item.mode, item.router) for item in results.items] == [
        ("vllm-ascend-mooncake", "MindIE-Motor")
    ]
    assert "MooncakeConnectorV1" in results.facets["connector"]
    assert "standard" not in results.facets["connector"]
    assert "{{pd_connector}}" not in results.facets["connector"]


def test_recipe_search_does_not_expose_shared_mutable_mode_specs():
    [recipe] = search_pd_recipes(role="kv-conductor").items
    recipe.mode_spec.roles.clear()

    [fresh] = search_pd_recipes(role="kv-conductor").items
    assert "prefill" in fresh.mode_spec.roles


@pytest.mark.parametrize(
    ("duplicate_peer", "message"),
    [
        (False, "already declared in the router command"),
        (True, "declared more than once"),
    ],
)
def test_catalog_reports_json_peer_flag_collision(duplicate_peer, message):
    catalog = load_pd_mode_catalog()
    epd = next(
        recipe for recipe in catalog.recipes["vllm-nixl"] if recipe.topology == "epd"
    )
    router = epd.mode_spec.router.model_dump()
    flag = router["peers"]["json_args"][0]["flag"]
    if duplicate_peer:
        router["peers"]["json_args"].append(router["peers"]["json_args"][0])
    else:
        router["command"] = []
        router["connection_args"].append(f"{flag}={{}}")

    with pytest.raises(ValueError, match=f"JSON peer flag '{flag}' is {message}"):
        PDRouter.model_validate(router)


def test_ascend_vllm_router_recipe_is_flat_and_active():
    mode_name = PDModeEnum.VLLM_ASCEND_MOONCAKE.value
    catalog = load_pd_mode_catalog()
    recipe = _ascend_vllm_router_recipe(catalog.recipes[mode_name])
    assert recipe.status == "active"
    assert recipe.default is True
    assert recipe.mode_spec.connector_variants["hybrid"] == "MooncakeHybridConnector"
    assert "kv_event_routing" in recipe.features
    assert (
        get_pd_mode(mode_name).connector_variants["hybrid"] == "MooncakeHybridConnector"
    )

    document = _published_catalog_document()
    mode = next(item for item in document["modes"] if item["name"] == mode_name)
    mode["recipes"][0]["use_ascend_v1_hma"] = True
    with pytest.raises(PDModeCatalogError):
        parse_pd_mode_catalog(document)


def test_catalog_names_are_exactly_the_enum():
    """The load-time assertion's happy path: the catalog is looked up by
    mode name, so the two sets have to be equal, not merely overlapping."""
    modes = load_pd_modes()
    assert {mode.name for mode in modes} == {mode.value for mode in PDModeEnum}


def test_enum_mismatch_fails_the_load():
    """The mismatch that already happened once: `ascend-mooncake` where the
    enum says `vllm-ascend-mooncake`. It has to fail loudly, because a table
    miss injects nothing and the deployment still comes up."""
    document = _document([])
    for entry in document["modes"]:
        if entry["name"] == PDModeEnum.VLLM_ASCEND_MOONCAKE.value:
            entry["name"] = "ascend-mooncake"
    with pytest.raises(PDModeCatalogError) as excinfo:
        parse_pd_mode_catalog(document)
    message = str(excinfo.value)
    assert "PDModeEnum" in message
    assert "vllm-ascend-mooncake" in message
    assert "ascend-mooncake" in message


def test_missing_and_extra_names_both_fail_the_load():
    with pytest.raises(PDModeCatalogError):
        parse_pd_mode_catalog({"modes": [{"name": PDModeEnum.CUSTOM.value}]})
    with pytest.raises(PDModeCatalogError):
        parse_pd_mode_catalog(
            _document([{"name": "vllm-moriio", "backends": [BackendEnum.VLLM.value]}])
        )


def test_nothing_restates_which_engines_a_recipe_targets():
    """Request validation reads the recipe itself. A second list would have to
    be asserted equal at start-up, which is what this catalog used to do."""
    import gpustack.schemas.models as models_schema

    assert not hasattr(models_schema, "PD_MODE_BACKENDS")
    # `custom` injects nothing, so it constrains nothing.
    assert get_pd_mode(PDModeEnum.CUSTOM.value).backends == []


def test_every_built_in_recipe_declares_its_accelerator():
    """The shipped catalog must not contain a recipe that would be offered on
    every accelerator. This is the assertion that keeps the AMD case closed:
    the shipped catalog has no AMD recipe, so an unconstrained NVIDIA recipe
    would be selectable there and fail inside the connector."""
    for mode in get_pd_modes():
        injects = bool(mode.roles) or (
            mode.router is not None and mode.router.protocol.value != "user_provided"
        )
        if injects:
            assert (
                mode.gpu_filters is not None and mode.gpu_filters.vendor
            ), f"{mode.name} injects configuration but names no accelerator"


def test_every_built_in_recipe_names_its_transport():
    """The derived one-liner shows the transport alone — the engine is already
    named in the field above it, so "vLLM + NIXL" next to a "Backend: vLLM"
    field repeats itself. `display_name` keeps the engine because the picker
    lists several engines' recipes side by side and there it has to say *which*
    NIXL."""
    for mode in get_pd_modes():
        injects = bool(mode.roles) or (
            mode.router is not None and mode.router.protocol.value != "user_provided"
        )
        if injects:
            assert mode.transport, f"{mode.name} names no transport"
            assert mode.transport not in mode.display_name.split(" + ")[0], (
                f"{mode.transport} should be the transport alone, not the "
                f"engine-qualified name"
            )


def test_transport_is_unique_per_engine_accelerator_pair():
    """The picker labels rows by transport alone, and it hides recipes that do
    not fit the chosen engine and accelerator. So two recipes in one cell with
    the same transport would render as two identical, indistinguishable rows.

    Holds today because SGLang-on-NVIDIA is the only cell with two candidates
    and they use different transports — this is the guard that keeps a third
    recipe from breaking it silently."""
    from collections import defaultdict

    cells = defaultdict(list)
    for mode in get_pd_modes():
        if not mode.transport:
            continue
        for backend in mode.backends:
            for vendor in mode.gpu_filters.vendor if mode.gpu_filters else []:
                cells[(backend, vendor, mode.transport)].append(mode.name)
    for cell, names in cells.items():
        assert len(names) == 1, f"{cell} is claimed by {names}"


def test_custom_names_no_transport():
    """It has none of its own: the user supplies the connector."""
    assert get_pd_mode(PDModeEnum.CUSTOM.value).transport is None


def test_custom_declares_no_accelerator_constraint():
    """`custom` is the escape hatch for every engine × accelerator pair we
    ship no recipe for. Constraining it would turn "no built-in recipe" into
    "no PD"."""
    custom = get_pd_mode(PDModeEnum.CUSTOM.value)
    assert custom.gpu_filters is None or not custom.gpu_filters.vendor
    assert not custom.backends


def test_an_undeclared_accelerator_fails_the_load():
    """A recipe that injects a connector but names no accelerator would be
    offered on every one of them -- exactly how three NVIDIA-only recipes came
    to be selectable on Ascend."""
    document = _document(
        [
            {
                "name": PDModeEnum.VLLM_NIXL.value,
                "backends": [BackendEnum.VLLM.value],
                "roles": {"prefill": {}, "decode": {}},
            }
        ]
    )
    with pytest.raises(PDModeCatalogError) as excinfo:
        parse_pd_mode_catalog(document)
    assert "gpu_filters" in str(excinfo.value)
    assert "vllm-nixl" in str(excinfo.value)


def test_constraining_custom_fails_the_load():
    """The other half: `custom` injects nothing, so a constraint on it only
    removes the escape hatch."""
    document = _document(
        [
            {
                "name": PDModeEnum.CUSTOM.value,
                "backends": [],
                "gpu_filters": {"vendor": "nvidia"},
            }
        ]
    )
    with pytest.raises(PDModeCatalogError) as excinfo:
        parse_pd_mode_catalog(document)
    assert "custom" in str(excinfo.value)


@pytest.mark.parametrize("mode", list(PDModeEnum))
def test_tensor_parallel_direction_is_unrestricted_in_the_catalog(mode):
    assert (
        get_pd_mode(mode.value).pairing.tensor_parallel
        is PDTensorParallelPairingEnum.ANY
    )


def test_exactly_one_recipe_is_preferred_per_engine_accelerator_pair():
    """`preferred` is the tie-break for a cell with more than one candidate.
    Two preferred recipes in one cell would make the derived answer depend on
    catalog order."""
    from collections import defaultdict

    cells = defaultdict(list)
    for mode in get_pd_modes():
        if not mode.preferred:
            continue
        for backend in mode.backends:
            for vendor in mode.gpu_filters.vendor if mode.gpu_filters else []:
                cells[(backend, vendor)].append(mode.name)
    for cell, names in cells.items():
        assert len(names) == 1, f"{cell} has multiple preferred recipes: {names}"


def test_backends_use_the_backend_enum_spelling():
    """The table is keyed by BackendEnum values and a role's `backend` is
    compared against these, so "vllm" instead of "vLLM" would silently
    never match."""
    known = {backend.value for backend in BackendEnum}
    for mode in load_pd_modes():
        assert set(mode.backends) <= known


# ---------------------------------------------------------------------------
# Where injected content lands differs per engine.
# ---------------------------------------------------------------------------


def test_injection_target_is_per_engine_not_uniform():
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    sglang = get_pd_mode(PDModeEnum.SGLANG_MOONCAKE.value)

    # NIXL: the side-channel port is an env var, and the host is a bind
    # address the engine defaults to localhost.
    nixl_prefill = nixl.role("prefill")
    assert nixl_prefill.ports[0].name == "kv_side_channel"
    assert nixl_prefill.ports[0].inject_to == PDInjectTargetEnum.ENV
    assert nixl_prefill.env["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "{{worker_ip}}"
    assert (
        nixl_prefill.env["VLLM_NIXL_SIDE_CHANNEL_PORT"] == "{{ports.kv_side_channel}}"
    )
    assert nixl_prefill.env["UCX_NET_DEVICES"] == "{{net_device}}"

    # Mooncake on Ascend: the same port is a field of the connector
    # descriptor, which renders into --kv-transfer-config. "The transfer
    # config carries no addresses" holds for NIXL only.
    ascend_prefill = ascend.role("prefill")
    assert ascend_prefill.ports[0].name == "kv_port"
    assert ascend_prefill.ports[0].inject_to == PDInjectTargetEnum.ARGS
    assert ascend_prefill.connector["kv_port"] == "{{ports.kv_port}}"
    assert "VLLM_NIXL_SIDE_CHANNEL_PORT" not in ascend_prefill.env
    # Ascend's handshake variables have nothing in common with NIXL's.
    assert ascend_prefill.env["HCCL_IF_IP"] == "{{worker_ip}}"
    assert [key for key in ascend_prefill.env if key.endswith("_SOCKET_IFNAME")] == [
        "HCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "TP_SOCKET_IFNAME",
    ]

    # SGLang: a command-line flag, and no connector descriptor at all.
    sglang_prefill = sglang.role("prefill")
    assert sglang_prefill.ports[0].inject_to == PDInjectTargetEnum.ARGS
    assert "--disaggregation-bootstrap-port" in sglang_prefill.args
    assert "{{ports.bootstrap}}" in sglang_prefill.args
    assert sglang_prefill.connector == {}


def test_sglang_mooncake_roles_survive_a_tcp_transport():
    """Two engine-side defaults make a Mooncake group over TCP fail under any
    real load, and both are turned off by declaration rather than by asking
    the operator.

    Unpooled TCP opens a connection per KV transfer, which exhausts the host's
    ephemeral ports within seconds, and the first transfer failure blacklists
    the decode session for the life of the process. The pool applies to
    whichever side dials; the probe that clears the blacklist only runs on
    prefill, which is where the set lives.
    """
    mode = get_pd_mode(PDModeEnum.SGLANG_MOONCAKE.value)

    for role in ("prefill", "decode"):
        assert mode.role(role).env["MC_TCP_ENABLE_CONNECTION_POOL"] == "1"

    assert mode.role("prefill").env["SGLANG_ENABLE_FAILED_SESSION_PROBE"] == "true"
    assert "SGLANG_ENABLE_FAILED_SESSION_PROBE" not in mode.role("decode").env


def test_files_is_a_declarable_injection_target():
    """The third target, needed by connectors that read a config file and
    nothing else (Mooncake's transfer engine reads only the JSON that
    MOONCAKE_CONFIG_PATH points at). No shipped entry uses it yet, so the
    schema is what has to prove it."""
    mode = PDMode(
        name="file-fed",
        roles={
            "prefill": {
                "ports": [{"name": "kv_port", "inject_to": "files"}],
                "env": {"MOONCAKE_CONFIG_PATH": "/tmp/gpustack-pd-mooncake.json"},
                "files": {
                    "/tmp/gpustack-pd-mooncake.json": '{"port": {{ports.kv_port}}}'
                },
            }
        },
    )
    port = mode.role("prefill").ports[0]
    assert port.inject_to == PDInjectTargetEnum.FILES
    assert (
        "{{ports.kv_port}}"
        in mode.role("prefill").files["/tmp/gpustack-pd-mooncake.json"]
    )


def test_a_band_must_be_consumed_where_it_says_it_is():
    """A wrong inject_to is exactly the NIXL-vs-Mooncake mistake this
    schema exists to prevent, so it cannot sit there looking plausible."""
    with pytest.raises(ValueError, match="declares inject_to 'env'"):
        PDMode(
            name="misdeclared",
            roles={
                "prefill": {
                    "ports": [{"name": "kv_port", "inject_to": "env"}],
                    "args": ["--kv-port", "{{ports.kv_port}}"],
                }
            },
        )


# ---------------------------------------------------------------------------
# A band's width is the connector's rule, not a formula.
# ---------------------------------------------------------------------------


def test_port_band_count_is_declared_by_the_connector():
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)

    # kv_port is a base address and Mooncake binds one port per *worker rank*
    # (rank 0 -> base+0, rank 1 -> base+2), so the width is the member's card
    # count, resolved at allocation time. Reading it as the tensor-parallel
    # size is indistinguishable when dp is 1 and under-reserves by a factor of
    # dp on every DP member.
    for role in ("prefill", "decode"):
        band = ascend.role(role).ports[0]
        assert band.count == "{{accelerator_count}}"
        assert band.scope == PDPortScopeEnum.INSTANCE
    # NIXL binds one side channel per DP index, independent of HTTP LB.
    for role in ("prefill", "decode"):
        assert nixl.role(role).ports[0].count == "{{data_parallel_size}}"

    nixl_epd = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes[PDModeEnum.VLLM_NIXL.value]
        if recipe.topology == "epd"
    )
    for role in ("prefill", "decode"):
        side_channel = next(
            port
            for port in nixl_epd.mode_spec.role(role).ports
            if port.name == "kv_side_channel"
        )
        assert side_channel.count == "{{data_parallel_size}}"


def test_shorthand_port_declaration_expands():
    mode = PDMode(
        name="shorthand",
        roles={
            "prefill": {
                "ports": ["kv_side_channel"],
                "env": {"P": "{{ports.kv_side_channel}}"},
            }
        },
    )
    band = mode.role("prefill").ports[0]
    assert band.name == "kv_side_channel"
    assert band.count == 1
    assert band.inject_to == PDInjectTargetEnum.ENV


def test_port_band_count_rejects_arithmetic():
    with pytest.raises(ValueError, match="neither an integer nor a single placeholder"):
        PDMode(
            name="bad-count",
            roles={
                "prefill": {
                    "ports": [{"name": "kv", "count": "{{tp}}*2"}],
                    "env": {"P": "{{ports.kv}}"},
                }
            },
        )


# ---------------------------------------------------------------------------
# Cross-role references.
# ---------------------------------------------------------------------------


def test_cross_role_references_render_both_directions():
    """On Ascend both sides carry both sides' parallelism —
    prefill's connector config names decode's TP and vice versa. NIXL has no
    equivalent coupling, which is why this is declarable rather than
    hardcoded."""
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    for role in ("prefill", "decode"):
        extra = ascend.role(role).connector["kv_connector_extra_config"]
        assert extra["prefill"] == {
            "tp_size": "{{roles.prefill.tensor_parallel_size}}",
            "dp_size": "{{roles.prefill.data_parallel_size}}",
        }
        assert extra["decode"] == {
            "tp_size": "{{roles.decode.tensor_parallel_size}}",
            "dp_size": "{{roles.decode.data_parallel_size}}",
        }
    # The NIXL path declares no cross-role reference at all.
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)
    assert "roles." not in repr(nixl.roles)


def test_cross_role_reference_to_an_undeclared_role_fails():
    with pytest.raises(ValueError, match="undeclared role 'decode'"):
        PDMode(
            name="dangling",
            roles={"prefill": {"connector": {"tp": "{{roles.decode.tp_size}}"}}},
        )


def test_placeholders_reject_inner_spaces():
    """The renderer's pattern takes no spaces, so "{{ worker_ip }}" would
    reach the container verbatim — measured as a ZMQError on a bind
    address."""
    with pytest.raises(ValueError, match="malformed placeholder"):
        PDMode(name="spaced", roles={"prefill": {"env": {"H": "{{ worker_ip }}"}}})


# ---------------------------------------------------------------------------
# Router capabilities.
# ---------------------------------------------------------------------------


def test_router_capabilities_are_declared_per_mode():
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)
    assert nixl.router.protocol == PDRouterProtocolEnum.TWO_HOP
    assert nixl.router.capabilities.metrics is True
    assert nixl.router.capabilities.models_endpoint is True
    assert nixl.router.capabilities.kv_expired_metric is True
    assert nixl.router.health_path == "/health"

    # Ascend runs the same router as the vLLM recipe, so it serves /metrics,
    # /v1/models and /health. What stays false is the connector's KV-expiry
    # counter: Mooncake exports none, and a router with metrics does not
    # conjure an engine-side counter that was never written.
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    assert ascend.router.capabilities.metrics is True
    assert ascend.router.capabilities.models_endpoint is True
    assert ascend.router.capabilities.kv_expired_metric is False
    assert ascend.router.health_path == "/health"


def test_router_capabilities_default_to_absent():
    """An undeclared endpoint must read as absent, not assumed present."""
    mode = PDMode(
        name="bare",
        router={
            "protocol": "two_hop",
            "command": ["router"],
            "peers": {"style": "repeated_flag"},
        },
    )
    assert mode.router.capabilities.metrics is False
    assert mode.router.capabilities.models_endpoint is False
    assert mode.router.capabilities.kv_expired_metric is False
    assert mode.router.health_path is None


def test_router_peer_styles_and_prometheus_band():
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    sglang = get_pd_mode(PDModeEnum.SGLANG_MOONCAKE.value).router_for_version("0.5.23")
    custom = get_pd_mode(PDModeEnum.CUSTOM.value)

    assert nixl.router.peers.style == PDPeerStyleEnum.REPEATED_FLAG
    assert nixl.router.peers.prefill == {
        "flag": "--prefill",
        "value": "http://{{peer.ip}}:{{peer.port}}",
    }
    # The router's own Prometheus port is fixed at 29000 upstream and
    # always binds, so a second group's router on one host panics; it is a
    # managed band like any other.
    assert [band.name for band in nixl.router.ports] == ["prometheus"]
    assert "{{ports.prometheus}}" in nixl.router.command
    # And the exposition has to be bound to the worker's address, not to
    # the default loopback: on loopback the exposition is served only on-host,
    # which puts the ratio's denominator out of reach of the collector. Same
    # class of bug as VLLM_NIXL_SIDE_CHANNEL_HOST, same fix.
    assert (
        nixl.router.command[nixl.router.command.index("--prometheus-host") + 1]
        == "{{worker_ip}}"
    )
    # Fast failure detection is the circuit breaker's, not the health
    # check's: the breaker runs on the request path and sees a dead worker at
    # real traffic rate, while a short health-check interval lands near the
    # engine's HTTP keep-alive and ejects healthy workers on a stale socket.
    # See tests/worker/test_pd_router.py for the full argument.
    for flag in ("--cb-failure-threshold", "--retry-max-retries"):
        assert flag in nixl.router.command
    assert not [c for c in nixl.router.command if str(c).startswith("--health")]

    # Hosts and ports as two parallel flags.
    # The `parallel_lists` renderer is still supported and still tested,
    # through a synthetic mode in tests/worker/test_pd_router.py, since no
    # shipped mode uses it.
    assert ascend.router.peers.style == PDPeerStyleEnum.REPEATED_FLAG
    assert ascend.router.peers.prefill == {
        "flag": "--prefill",
        "value": "http://{{peer.ip}}:{{peer.port}}",
    }
    # `nixl` on a Mooncake-transport mode is deliberate: the flag names the
    # wire protocol shape, not the transport. Choosing `mooncake` makes the
    # router wait forever on a bootstrap server vllm-ascend does not run, and
    # no request ever completes.
    assert ascend.router.command[ascend.router.command.index("--kv-connector") + 1] == (
        "nixl"
    )
    assert [band.name for band in ascend.router.ports] == ["prometheus"]

    # A prefill peer carries THAT PEER'S bootstrap band as a second positional
    # value. `peer.ports.` and not `ports.`: the latter is the deployment scope
    # and means the router's own band of that name, so it renders verbatim into
    # the address and a two-prefill group cannot be expressed correctly.
    assert "{{peer.ports.bootstrap}}" in sglang.peers.prefill["value"]
    assert "{{ports.bootstrap}}" not in sglang.peers.prefill["value"]

    # custom supplies nothing: image, command and ports are the user's.
    assert custom.router.protocol == PDRouterProtocolEnum.USER_PROVIDED
    assert custom.router.command == []
    assert custom.router.image is None
    assert custom.roles == {}


def test_user_provided_router_must_not_declare_a_command():
    with pytest.raises(ValueError, match="user_provided router"):
        PDMode(
            name="contradiction",
            router={"protocol": "user_provided", "command": ["whatever"]},
        )


def test_unknown_peer_style_fails_the_load():
    """A new wire style needs a renderer branch, so an unknown value must
    not be quietly accepted and rendered wrong."""
    with pytest.raises(ValueError):
        PDMode(
            name="future",
            router={
                "protocol": "two_hop",
                "command": ["router"],
                "peers": {"style": "grpc_delegate"},
            },
        )


# ---------------------------------------------------------------------------
# KV lease / abort window per connector.
# ---------------------------------------------------------------------------


def test_kv_lease_windows_are_per_connector():
    leases = get_kv_leases()

    # NIXL: a lease with heartbeat renewal in the connector's extra config.
    nixl = leases["nixl"]
    assert nixl.param == "kv_lease_duration"
    assert nixl.inject_to == PDKVLeaseTargetEnum.CONNECTOR_EXTRA_CONFIG
    assert nixl.engine_default == 30
    assert nixl.gpustack_default == 60
    assert nixl.expired_metric == "vllm:nixl_num_kv_expired_reqs"
    assert nixl.settable is True

    # NVIDIA Mooncake: an env var and expiry metrics from the runner integration.
    mooncake = leases["mooncake"]
    assert mooncake.param == "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
    assert mooncake.inject_to == PDKVLeaseTargetEnum.ENV
    assert mooncake.engine_default == 480
    assert mooncake.gpustack_default == 60
    assert mooncake.expired_metric == "vllm:mooncake_num_kv_expired_reqs"

    # Ascend has the same timeout but no connector Prometheus expiry counter.
    ascend_mooncake = leases["ascend-mooncake"]
    assert ascend_mooncake.param == "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
    assert ascend_mooncake.inject_to == PDKVLeaseTargetEnum.ENV
    assert ascend_mooncake.engine_default == 480
    assert ascend_mooncake.gpustack_default == 60
    assert ascend_mooncake.expired_metric is None

    # MoRIIO: the window that reclaims prefill's blocks is `defer_timeout`
    # and it IS settable. The 3600 read-abort constant is a different
    # deadline; tracking that one instead read as "an hour, unshortenable",
    # which was wrong on both halves.
    moriio = leases["moriio"]
    assert moriio.param == "defer_timeout"
    assert moriio.inject_to == PDKVLeaseTargetEnum.CONNECTOR_EXTRA_CONFIG
    assert moriio.engine_default == 60
    assert moriio.settable is True
    # No shipped mode uses MoRIIO, so nothing is injected and no platform
    # default is claimed.
    assert moriio.gpustack_default is None
    assert all(mode.kv_lease is not moriio for mode in load_pd_modes())

    # Both SGLang backends share one window, because the timeout lives in
    # the base both extend: nixl/conn.py and mooncake/conn.py each call
    # CommonKVSender._check_bootstrap_timeout(). Declaring only one of them
    # as settable was the error this asserts against.
    for name in ("sglang-mooncake", "sglang-nixl"):
        lease = leases[name]
        assert lease.param == "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT", name
        assert lease.inject_to == PDKVLeaseTargetEnum.ENV, name
        assert lease.settable is True, name
        assert lease.engine_default == 300, name
        # Deliberately unset: this is not a lease but "how long prefill
        # waits for decode's KV indices", so compressing it to the vLLM
        # connectors' 60s would fail healthy requests whose decode queued.
        assert lease.gpustack_default is None, name
        assert lease.expired_metric is None, name


def test_modes_resolve_their_connector_window():
    assert get_pd_mode(PDModeEnum.VLLM_NIXL.value).kv_lease is get_kv_lease("nixl")
    assert get_pd_mode(PDModeEnum.VLLM_MOONCAKE.value).kv_lease is get_kv_lease(
        "mooncake"
    )
    assert get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value).kv_lease is get_kv_lease(
        "ascend-mooncake"
    )
    assert get_pd_mode(PDModeEnum.SGLANG_NIXL.value).kv_lease is get_kv_lease(
        "sglang-nixl"
    )
    # custom configures nothing, including the window.
    assert get_pd_mode(PDModeEnum.CUSTOM.value).kv_lease is None
    # The declared window is what the connector's own config template
    # renders from.
    nixl = get_pd_mode(PDModeEnum.VLLM_NIXL.value)
    extra = nixl.role("prefill").connector["kv_connector_extra_config"]
    assert extra["kv_lease_duration"] == "{{kv_lease_duration}}"


def test_unknown_kv_lease_reference_fails_the_load():
    with pytest.raises(PDModeCatalogError, match="references kv_lease"):
        parse_pd_mode_catalog(
            _document([{"name": PDModeEnum.CUSTOM.value, "kv_lease": "no-such"}])
        )


def test_expired_metric_claim_must_match_the_window():
    """Two spellings of one fact: the router capability is what the metrics
    collector reads, the lease carries the metric's name."""
    document = _document(
        [
            {
                "name": PDModeEnum.VLLM_NIXL.value,
                "backends": list(_SHIPPED_BACKENDS[PDModeEnum.VLLM_NIXL.value]),
                "kv_lease": "mooncake",
                "router": {
                    "protocol": "two_hop",
                    "command": ["router"],
                    "peers": {"style": "repeated_flag"},
                    "capabilities": {"kv_expired_metric": True},
                },
            }
        ],
        kv_leases=[
            {
                "connector": "mooncake",
                "param": "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT",
                "inject_to": "env",
                "engine_default": 480,
            }
        ],
    )
    with pytest.raises(PDModeCatalogError, match="kv_expired_metric"):
        parse_pd_mode_catalog(document)


def test_unsettable_window_must_not_claim_an_injection_target():
    with pytest.raises(PDModeCatalogError, match="not settable"):
        parse_pd_mode_catalog(
            _document(
                [],
                kv_leases=[
                    {
                        "connector": "moriio",
                        "param": "VLLM_MORI_READ_ABORT_REQUEST_TIMEOUT",
                        "inject_to": "env",
                        "settable": False,
                        "engine_default": 3600,
                    }
                ],
            )
        )


# ---------------------------------------------------------------------------
# Transfer counters.
# ---------------------------------------------------------------------------


def test_the_read_side_is_declared_because_reading_the_wrong_one_inverts_it():
    """Which side to read is the connector's semantics, not its spelling, so
    normalization cannot absorb it. Read the wrong side and a healthy pair
    reports "no KV ever moved": the exact alarm this exists to raise, fired at
    a deployment that is fine.
    """
    nixl = get_transfer_metrics("nixl")
    assert nixl.read_from_role == "decode"
    assert get_transfer_metrics("mooncake").read_from_role == "prefill"
    assert get_transfer_metrics("ascend-mooncake").read_from_role == "decode"

    for connector in ("sglang-mooncake", "sglang-nixl"):
        assert get_transfer_metrics(connector).read_from_role == "decode", connector


def test_the_metric_names_are_gone_from_this_catalog():
    """The regression this pins, and it is about a *removal*.

    The names moved to `metrics_config.yaml`, where the aggregator normalizes
    every engine's spelling and units onto one set of `gpustack:pd_*` series.
    A second copy here would be two files to edit for one rename -- and worse,
    nothing reads this one any more, so it would look authoritative and change
    nothing. Adding a metric name back is the mistake this catches.
    """
    fields = set(PDTransferMetrics.model_fields)
    assert fields == {"connector", "read_from_role"}, fields


def test_sglang_is_read_on_decode_even_though_prefill_is_the_sender():
    """The case where "who moves the bytes" and "who can be read" part.

    SGLang pushes, so prefill is the sender and owns the byte, speed and wire
    -time families. It writes none of them -- nor the handshake and allocation
    timings that share their code path -- unless the connector hands it a
    transfer size: `compute_and_observe_kv_transfer_metrics` returns early on
    `transfer_total_bytes is None` and takes the whole group with it. Decode's
    `set_decode_transfer_queue_entry_time` records `bootstrap_ms` and
    `alloc_ms` unconditionally.

    A running pair therefore exposes no `kv_transfer_*` family on prefill and
    two on decode. Reading prefill reports a working group as never having
    moved any KV, which is why this is decode despite prefill being the
    sender.
    """
    for connector in ("sglang-mooncake", "sglang-nixl"):
        metrics = get_transfer_metrics(connector)
        assert metrics.read_from_role == "decode", connector


def test_modes_resolve_their_connector_counters_through_one_reference():
    """The connector id names the transport once; the lease window and the
    counters both hang off it, so the two cannot come to disagree."""
    for name in (
        PDModeEnum.VLLM_NIXL.value,
        PDModeEnum.VLLM_MOONCAKE.value,
        PDModeEnum.VLLM_ASCEND_MOONCAKE.value,
        PDModeEnum.SGLANG_NIXL.value,
    ):
        mode = get_pd_mode(name)
        assert mode.transfer_metrics is get_transfer_metrics(mode.kv_lease.connector)
    assert get_pd_mode(PDModeEnum.CUSTOM.value).transfer_metrics is None


def test_a_connector_missing_from_the_counter_registry_fails_the_load():
    """An all-null entry declares "exports nothing"; a missing entry behaves
    identically at runtime while meaning nobody looked."""
    with pytest.raises(PDModeCatalogError, match="Missing: \\['nixl'\\]"):
        parse_pd_mode_catalog(
            _document(
                [],
                kv_leases=[
                    {
                        "connector": "nixl",
                        "param": "kv_lease_duration",
                        "inject_to": "connector_extra_config",
                    }
                ],
                kv_transfer_metrics=[],
            )
        )


def test_the_denominator_names_left_this_catalog():
    """The router's request-counter names are not declared here.

    They live in `metrics_config.yaml`, where the worker's aggregator
    normalizes every router's spelling onto `gpustack:pd_router_*`. A copy in
    this catalog would be read by nothing: a declaration that looks
    authoritative and changes nothing.

    What stays on the router is what normalization cannot absorb: whether it
    serves an exposition at all (`capabilities.metrics`) and where
    (`ports`, the band the API port is not on).
    """
    fields = set(PDRouter.model_fields)
    assert "request_metrics" not in fields
    assert {"capabilities", "ports", "membership_api"} <= fields


def test_catalog_is_cached_and_reloadable():
    first = load_pd_mode_catalog()
    assert load_pd_mode_catalog() is first
    assert load_pd_mode_catalog(reload=True) is not first


def test_mode_lookup_is_case_insensitive():
    assert get_pd_mode("VLLM-NIXL") is not None
    assert get_pd_mode("no-such-mode") is None
    assert get_pd_mode("") is None


def test_malformed_document_fails_the_load():
    with pytest.raises(PDModeCatalogError, match="must be a mapping"):
        parse_pd_mode_catalog([{"name": "vllm-nixl"}])
    with pytest.raises(PDModeCatalogError, match="must be mappings"):
        parse_pd_mode_catalog({"modes": ["vllm-nixl"]})


def test_every_shipped_mode_declares_a_router_and_two_engine_roles():
    for mode in load_pd_modes():
        assert mode.router is not None, mode.name
        if mode.name == PDModeEnum.CUSTOM.value:
            continue
        assert set(mode.roles) == {"prefill", "decode"}, mode.name
        assert mode.display_name and mode.description, mode.name


def test_all_five_capabilities_round_trip_through_serialization():
    """What the endpoint serves is the parsed catalog re-serialized, and
    re-validating the dump re-runs every load-time check, so this covers
    both directions of the round trip."""
    for mode in load_pd_modes():
        assert PDMode(**mode.model_dump()) == mode
        assert PDMode.model_validate_json(mode.model_dump_json()) == mode

    dumped = {mode.name: mode.model_dump(mode="json") for mode in load_pd_modes()}
    nixl = dumped[PDModeEnum.VLLM_NIXL.value]
    ascend = dumped[PDModeEnum.VLLM_ASCEND_MOONCAKE.value]
    # 1: injection target, 2: band width, 3: cross-role reference,
    # 4: router capabilities, 5: the lease window.
    assert nixl["roles"]["prefill"]["ports"][0]["inject_to"] == "env"
    assert ascend["roles"]["prefill"]["ports"][0]["inject_to"] == "args"
    assert ascend["roles"]["decode"]["ports"][0]["count"] == "{{accelerator_count}}"
    assert (
        ascend["roles"]["prefill"]["connector"]["kv_connector_extra_config"]["decode"][
            "tp_size"
        ]
        == "{{roles.decode.tensor_parallel_size}}"
    )
    assert ascend["router"]["capabilities"] == {
        "metrics": True,
        "models_endpoint": True,
        # The connector's, not the router's: Mooncake exports no counter for an
        # expired lease, so there is nothing for a metrics-serving router to
        # forward.
        "kv_expired_metric": False,
    }
    assert nixl["kv_lease"]["inject_to"] == "connector_extra_config"
    assert nixl["kv_lease"]["engine_default"] == 30
    assert ascend["kv_lease"]["param"] == "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
    assert ascend["kv_lease"]["engine_default"] == 480


# ---------------------------------------------------------------------------
# The router's membership API.
# ---------------------------------------------------------------------------


def test_a_router_with_no_membership_api_is_a_valid_declaration():
    """The regression this exists for.

    Empty must mean "re-render and restart", not "the catalog is incomplete".
    Two of the five modes have no readable PD-mode membership shape, and a
    consumer that treated absence as an error would refuse to deploy them —
    for a capability whose whole purpose is to make one operation cheaper.
    """
    api = PDMembershipAPI()
    assert api.available is False
    assert api.add is None and api.probe is None
    assert api.requires_args == []


def test_add_without_a_read_back_is_not_available():
    """An accepted `add` is not a joined member: upstream polls the peer and
    drops it silently on timeout, with a default window tuned for small
    models. Without `probe`, a scale-out that quietly failed looks exactly
    like one that worked — so the pair, not `add` alone, is what gates."""
    assert PDMembershipAPI(add="POST /workers").available is False
    assert PDMembershipAPI(probe="GET /workers").available is False
    assert PDMembershipAPI(add="POST /workers", probe="GET /workers").available


def test_the_two_vllm_router_recipes_declare_the_same_membership_shape():
    """Same binary, so the same API. Both Ascend and CUDA now launch
    `vllm-router` — Ascend's own proxy example is gone from the catalog — and a
    divergence here would mean one of the two was updated and the other
    forgotten."""
    dumped = {mode.name: mode.router for mode in load_pd_modes()}
    nixl = dumped[PDModeEnum.VLLM_NIXL.value].membership_api
    ascend = dumped[PDModeEnum.VLLM_ASCEND_MOONCAKE.value].membership_api

    assert nixl == ascend
    assert nixl.add == "POST /workers"
    assert nixl.remove == "DELETE /workers/{url}"
    assert nixl.probe == "GET /workers"
    # The field the single-router path drops, which is why it is named rather
    # than assumed: the read-back has to be checked for it.
    assert nixl.role_field == "worker_type"
    assert nixl.role_values == {"prefill": "prefill", "decode": "decode"}


def test_declared_and_usable_move_together_once_the_flag_is_launched():
    """The distinction the whole capability turns on.

    `membership_api_usable` is not "upstream serves this API"; it is "this
    recipe launches the process in the mode where the API works". The two can
    disagree whenever a recipe declares the API but omits an argument it
    requires.

    The *rule* is what this asserts, not today's answer: a recipe that
    declares the API and launches every argument it requires is usable, and
    one that does not is not. Written as a rule, a flip stays a one-line
    change.
    """
    for mode in load_pd_modes():
        router = mode.router
        if not router.membership_api.available:
            assert not router.membership_api_usable, mode.name
            continue
        launched = set(str(token) for token in (router.command or []))
        required = set(router.membership_api.requires_args or [])
        assert router.membership_api_usable == required.issubset(launched), mode.name


def test_the_vllm_recipes_launch_what_their_membership_api_requires():
    """Without the flag there is no membership API at all on that fork
    (`POST /workers` -> 400), so a recipe that declares one
    and omits it promises a scale-out that will fail on first use."""
    seen = 0
    for mode in load_pd_modes():
        router = mode.router
        if not router.membership_api.available:
            continue
        if BackendEnum.VLLM not in mode.backends:
            continue
        seen += 1
        assert router.membership_api.requires_args == ["--enable-igw"]
        assert "--enable-igw" in [str(t) for t in (router.command or [])], mode.name
        assert router.membership_api_usable, mode.name
    assert seen == 2, "both vLLM-family recipes declare a membership API"


def test_the_sglang_recipes_declare_membership_without_a_flag_to_launch():
    """On `sglang_router`, `POST /workers` is accepted (202, queued), the
    member is in `GET /workers` on the next read, and traffic reaches it —
    with no flag, because on this gateway the command-line peers and the API
    go through the same registration job and the PD router reads the shared
    registry per request.

    So the assertion that matters is the *absence* of a required flag: copying
    the vLLM shape wholesale is what this file guards against, and
    `requires_args: [--enable-igw]` here would be exactly that copy — it would
    make `membership_api_usable` False and send every ratio change through a
    restart the router does not need.
    """
    for name in (PDModeEnum.SGLANG_MOONCAKE.value, PDModeEnum.SGLANG_NIXL.value):
        mode = get_pd_mode(name)
        router = mode.router_for_version("0.5.23")
        api = router.membership_api
        assert api.available is True, name
        assert api.requires_args == [], name
        assert router.membership_api_usable is True, name
        # `{id}`, not `{url}`: from v0.5.7 a member's id is a UUID the registry
        # mints, and the address form answers 400. The id comes off the probe
        # because nothing on this side can construct it.
        assert api.remove == "DELETE /workers/{id}", name
        # And the floor that shape belongs to is declared, so a reader does not
        # have to infer which dialect the recipe speaks.
        assert mode.backend_versions == ">=0.5.7", name
        assert api.probe == "GET /workers", name
        # The prefill's bootstrap port must reach the body, or the member
        # registers and then hangs every request routed to it.
        assert (api.body or {}).get("bootstrap_port") == "{{peer.ports.bootstrap}}"


def test_membership_api_round_trips_through_serialization():
    """The endpoint serves the re-serialized catalog, so a field that does not
    survive the dump is a field the UI never sees."""
    for mode in load_pd_modes():
        dumped = mode.model_dump(mode="json")
        reloaded = PDMode.model_validate(dumped)
        assert {
            scope: router.membership_api for scope, router in reloaded.all_routers()
        } == {scope: router.membership_api for scope, router in mode.all_routers()}


def test_every_shipped_router_classifies_its_invocation():
    """The refusal list is derived, so an unclassified router permits everything.

    Not a style rule. `platform_owned_flags` reads `connection_args`, and a
    router that declared its whole invocation as a bare `command` would expose
    an empty list — which turns "you may not set --prefill" into "you may".
    Both shipped routers declare `--prefill` as `action="append"`, so a second
    one does not replace the injected peer: it adds one the router forwards to
    and cannot reach.
    """
    from gpustack.schemas.pd_modes import PDRouterProtocolEnum

    for mode in load_pd_modes():
        router = mode.router
        if router is None or router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
            continue
        assert router.entrypoint, f"{mode.name}: no entrypoint"
        assert router.connection_args, f"{mode.name}: no connection_args"
        # The flags a deployment may not set, and the ones it may, must be
        # disjoint — the model validator enforces it, this asserts the shipped
        # catalog actually exercises both sides.
        owned = set(router.platform_owned_flags)
        tunable = {arg.flag for arg in router.tunable_args}
        assert owned, f"{mode.name}: derived refusal list is empty"
        assert not (owned & tunable), f"{mode.name}: {owned & tunable} on both sides"


def test_the_composed_command_is_the_three_parts_in_order():
    """`command` stays readable as the whole invocation, so every existing
    consumer — the renderer, the read-only view — keeps seeing one list.

    Order is the contract, not an accident: a deployment's own parameters are
    appended after all of these, and appending only overrides a tunable
    default because repeated flags are last-wins.
    """
    from gpustack.schemas.pd_modes import PDRouterProtocolEnum

    for mode in load_pd_modes():
        router = mode.router
        if router is None or router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
            continue
        expected = list(router.entrypoint) + list(router.connection_args)
        for arg in router.tunable_args:
            expected.extend(arg.tokens)
        assert router.command == expected, mode.name


def test_a_membership_body_may_only_name_a_band_the_mode_allocates():
    """The one template whose failure is silent, so it is caught at load.

    Everywhere else an unresolved placeholder reaches the process verbatim and
    the engine dies with it in the message. A membership value that cannot
    resolve is dropped from the body instead — deliberately, so one `body` can
    serve a prefill that has a bootstrap band and a decode that has none. A
    typo'd band would therefore register a prefill without its
    `bootstrap_port`, and every request routed to that member would hang with
    nothing anywhere saying why.
    """
    shipped = next(
        m for m in load_pd_modes() if m.name == PDModeEnum.SGLANG_MOONCAKE.value
    )
    dumped = shipped.model_dump(mode="json")
    dumped["router_variants"][0]["router"]["membership_api"]["body"][
        "bootstrap_port"
    ] = "{{peer.ports.bootstrp}}"

    with pytest.raises(ValueError, match="nothing in this mode allocates"):
        PDMode.model_validate(dumped)

    # And the shipped spelling still validates, so this is not vacuous.
    assert PDMode.model_validate(shipped.model_dump(mode="json")).name == shipped.name


# ---------------------------------------------------------------------------
# Which plane {{net_device}} rides is the recipe's to declare.
# ---------------------------------------------------------------------------


def test_the_net_device_plane_differs_between_the_recipes_that_inject_it():
    """One placeholder, two natures — which is the whole reason it is declared.

    Ascend's three `*_SOCKET_IFNAME` carry handshake sockets while the KV bytes
    ride the cards' RoCE ports, so the worker's own management NIC is the right
    answer and the multi-NIC refusal only costs an operator a value the platform
    already holds. NIXL's `UCX_NET_DEVICES` is the data plane on the same kind
    of host, where the management NIC is usually the wrong fabric.
    """
    ascend = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    assert ascend.net_device_plane == PDNetDevicePlaneEnum.CONTROL

    for name in (PDModeEnum.VLLM_NIXL.value, PDModeEnum.SGLANG_NIXL.value):
        mode = get_pd_mode(name)
        assert mode.net_device_plane == PDNetDevicePlaneEnum.DATA, name


def test_a_recipe_that_says_nothing_keeps_the_stricter_plane():
    """The default has to be `data`: forgetting to classify a recipe then costs
    one `kv_transfer_ifname`, where the reverse default would silently put KV bytes on
    the management NIC of every unclassified recipe."""
    assert PDMode(name="x").net_device_plane == PDNetDevicePlaneEnum.DATA
    # And the shipped recipes that leave the NIC to the engine are unaffected.
    assert (
        get_pd_mode(PDModeEnum.SGLANG_MOONCAKE.value).net_device_plane
        == PDNetDevicePlaneEnum.DATA
    )


def test_declaring_the_control_plane_where_no_net_device_is_injected_fails():
    """The field changes exactly one placeholder's value, so declaring it on a
    recipe that never injects `{{net_device}}` is a statement that does nothing
    — and the mistake it would come from is the expensive one: relaxing the
    refusal for `sglang-mooncake`, whose NIC is the engine's own business, would
    have no effect and send somebody looking for the reason in code."""
    document = _document(
        [
            {
                "name": PDModeEnum.SGLANG_MOONCAKE.value,
                "backends": list(_SHIPPED_BACKENDS[PDModeEnum.SGLANG_MOONCAKE.value]),
                "net_device_plane": "control",
            }
        ]
    )

    with pytest.raises(PDModeCatalogError, match="changes nothing"):
        parse_pd_mode_catalog(document)


def test_control_plane_accepts_net_device_in_any_router_variant_and_names_mode_only():
    mode_name = PDModeEnum.VLLM_MOONCAKE.value
    base_router = {
        "membership_update": "restart",
        "protocol": "same_dispatch",
        "image": "{{runner_image}}",
        "entrypoint": ["sgl-router"],
        "connection_args": ["--host", "{{worker_ip}}", "--port", "{{port}}"],
        "peers": {"style": "sglang_worker_urls"},
        "health_path": "/readyz",
    }
    variant_with_nic = {
        "backend_versions": "<1.0.0",
        "router": {
            **base_router,
            "connection_args": [
                "--host",
                "{{worker_ip}}",
                "--port",
                "{{port}}",
                "--nic",
                "{{net_device}}",
            ],
        },
    }
    document = _document(
        [
            {
                "name": mode_name,
                "transport": "Mooncake",
                "backends": list(_SHIPPED_BACKENDS[mode_name]),
                "gpu_filters": {"vendor": "nvidia"},
                "net_device_plane": "control",
                "router": base_router,
                "router_variants": [variant_with_nic],
            }
        ]
    )
    catalog = parse_pd_mode_catalog(document)
    assert catalog.mode(mode_name).net_device_plane == PDNetDevicePlaneEnum.CONTROL

    routerless = _document(
        [
            {
                "name": mode_name,
                "backends": list(_SHIPPED_BACKENDS[mode_name]),
                "net_device_plane": "control",
            }
        ]
    )
    with pytest.raises(
        PDModeCatalogError, match=f"'{mode_name}' declares net_device_plane"
    ):
        parse_pd_mode_catalog(routerless)


def test_the_plane_round_trips_through_serialization():
    """The endpoint serves `model_dump()` back, and re-validating our own output
    has to be a no-op."""
    shipped = get_pd_mode(PDModeEnum.VLLM_ASCEND_MOONCAKE.value)
    dumped = shipped.model_dump(mode="json")
    assert dumped["net_device_plane"] == "control"
    assert (
        PDMode.model_validate(dumped).net_device_plane == PDNetDevicePlaneEnum.CONTROL
    )


# --- what an engine needs before a cache is folded in beside the connector -- #


def test_cache_composition_requirements_are_mode_and_provider_specific():
    common = get_composed_cache("vLLM")
    assert common.min_version is None
    assert common.refuse_cache_on is None
    assert (
        get_pd_mode("vllm-nixl").cache_service("LMCache").backend_versions == ">=0.26.0"
    )
    assert (
        get_pd_mode("vllm-ascend-mooncake").cache_service("Mooncake").backend_versions
        == ">=0.23.0"
    )


def test_decode_cache_roles_are_declared_per_recipe():
    assert get_pd_mode("vllm-nixl").cache_service_role("LMCache", "decode") is None
    assert (
        get_pd_mode("vllm-mooncake").cache_service("Mooncake").roles["decode"].kv_role
        == "kv_consumer"
    )
    assert (
        get_pd_mode("vllm-ascend-mooncake")
        .cache_service("Mooncake")
        .roles["prefill"]
        .kv_role
        == "kv_producer"
    )


@pytest.mark.parametrize(
    "mode,provider,role,allowed",
    [
        ("vllm-nixl", "LMCache", "prefill", True),
        ("vllm-nixl", "LMCache", "decode", False),
        ("vllm-nixl", "Mooncake", "prefill", False),
        ("vllm-mooncake", "LMCache", "prefill", False),
        ("vllm-mooncake", "Mooncake", "decode", True),
        ("vllm-ascend-mooncake", "Mooncake", "decode", True),
        ("sglang-mooncake", "LMCache", "decode", True),
        ("custom", "Other", "decode", True),
    ],
)
def test_mode_provider_role_matrix(mode, provider, role, allowed):
    reason = get_pd_mode(mode).cache_service_reason(provider, role)
    assert (reason is None) is allowed


def test_lmcache_prefill_declares_only_connector_settings():
    declared_role = get_pd_mode("vllm-nixl").cache_service_role("LMCache", "prefill")
    assert declared_role.model_dump(exclude_none=True) == {"kv_role": "kv_both"}


def test_a_refused_role_no_recipe_declares_is_caught_at_load():
    """The refusal is matched on the member's role name, so 'decoder' instead
    of 'decode' would let a cache through onto the side that dies on a hit."""
    document = _document(
        [],
        composed_cache=[{"backend": "vLLM", "refuse_cache_on": {"roles": ["decoder"]}}],
    )

    with pytest.raises(PDModeCatalogError, match="refuses roles no recipe"):
        parse_pd_mode_catalog(document)


def test_an_engine_that_never_composes_declares_nothing():
    """SGLang attaches its cache through --enable-lmcache and a config file,
    which never reaches the connector flag. Absence is the answer — an entry
    with a permissive version would read as 'checked' when there is nothing
    to check."""
    assert get_composed_cache("SGLang") is None


def test_a_composed_cache_floor_for_an_unknown_backend_is_refused():
    """The lookup keys on the backend string, so a spelling slip would stop
    applying in silence rather than failing."""
    document = _document(
        [],
        composed_cache=[{"backend": "vllm", "min_version": "0.26.0"}],
    )

    with pytest.raises(PDModeCatalogError, match="names backends no mode declares"):
        parse_pd_mode_catalog(document)


def test_two_floors_for_one_backend_are_refused():
    document = _document(
        [],
        composed_cache=[
            {"backend": "vLLM", "min_version": "0.26.0"},
            {"backend": "vLLM", "min_version": "0.27.0"},
        ],
    )

    with pytest.raises(PDModeCatalogError, match="duplicate composed_cache"):
        parse_pd_mode_catalog(document)


def test_two_recipes_on_one_engine_keep_reaching_their_router_the_same_way():
    """`sglang-mooncake` and `sglang-nixl` declare byte-for-byte identical
    routers, and the two vLLM recipes share everything about reaching theirs.
    Editing one and forgetting the other gives a router that starts and then
    cannot register — a broken deployment rather than a visible typo — so the
    duplication is guarded where it can still be read as one."""
    load_pd_modes(reload=True)  # the shipped catalog must satisfy it


def test_a_router_edited_on_one_recipe_and_not_its_sibling_fails_the_load():
    document = _document(
        [
            {
                "name": PDModeEnum.SGLANG_MOONCAKE.value,
                "backends": [BackendEnum.SGLANG.value],
                "router": {
                    "protocol": "two_hop",
                    "entrypoint": ["sglang-router"],
                    "peers": {"style": "repeated_flag"},
                    "health_path": "/health",
                },
            },
            {
                "name": PDModeEnum.SGLANG_NIXL.value,
                "backends": [BackendEnum.SGLANG.value],
                "router": {
                    "protocol": "two_hop",
                    "entrypoint": ["sglang-router"],
                    "peers": {"style": "repeated_flag"},
                    "health_path": "/healthz",
                },
            },
        ]
    )

    with pytest.raises(PDModeCatalogError) as excinfo:
        parse_pd_mode_catalog(document)

    message = str(excinfo.value)
    assert "health_path" in message
    assert PDModeEnum.SGLANG_MOONCAKE.value in message


def test_the_allowance_is_not_vacuous():
    """The vLLM pair is allowed to differ in what it advertises and what it
    lets an operator turn, and it does. If it ever stopped, the allowance
    would be silently guarding nothing and the next real difference would slip
    through with it."""
    by_name = {mode.name: mode for mode in load_pd_modes(reload=True)}
    left = by_name[PDModeEnum.VLLM_NIXL.value].router.model_dump(mode="json")
    right = by_name[PDModeEnum.VLLM_ASCEND_MOONCAKE.value].router.model_dump(
        mode="json"
    )

    differing = {k for k in set(left) | set(right) if left.get(k) != right.get(k)}

    assert "tunable_args" in differing or "capabilities" in differing
    # And everything about reaching the router is the same.
    for shared in ("entrypoint", "peers", "membership_api", "health_path"):
        assert left.get(shared) == right.get(shared), shared


def test_nvidia_mooncake_metrics_follow_the_sender_and_keep_ascend_capabilities_separate():
    mode = get_pd_mode("vllm-mooncake")
    assert mode.transfer_metrics.read_from_role == "prefill"
    assert mode.kv_lease.expired_metric == "vllm:mooncake_num_kv_expired_reqs"
    assert mode.router.capabilities.kv_expired_metric
    assert not get_pd_mode("vllm-ascend-mooncake").router.capabilities.kv_expired_metric
    assert not mode.router.membership_api.available


@pytest.mark.parametrize(
    "name,policy",
    [
        ("vllm-nixl", "dynamic"),
        ("vllm-mooncake", "restart"),
        ("sglang-mooncake", "restart"),
        ("sglang-nixl", "restart"),
        ("vllm-ascend-mooncake", "dynamic"),
        ("custom", "manual"),
    ],
)
def test_catalog_declares_membership_update_policy(name, policy):
    assert get_pd_mode(name).router.membership_update == policy


_SGLANG_MODES = [PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.SGLANG_NIXL]
_LEGACY_RUNNER = "gpustack/runner:cuda12.8-sglang0.5.23"
_NATIVE_RUNNER = "gpustack/runner:cuda13.0-sglang1.0.0"
_OPAQUE_RUNNER = "registry.example.com/custom-sglang:latest"
_DIGEST = "@sha256:" + "a" * 64


def _sglang_model(name, **overrides):
    return Model(
        name="sglang-disaggregated",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        owner_principal_id=1,
        backend=BackendEnum.SGLANG.value,
        disaggregation=DisaggregationSpec(mode=name),
        **overrides,
    )


def _assert_sglang_router(router, legacy):
    if legacy:
        assert router.entrypoint == ["python3", "-m", "sglang_router.launch_router"]
        assert router.membership_update == "dynamic"
        assert router.membership_api_usable
        assert router.membership_api.probe == "GET /workers"
        assert router.health_path == "/health"
        assert router.port_names == ["prometheus"]
        assert router.peers.style == PDPeerStyleEnum.REPEATED_FLAG
    else:
        assert router.entrypoint == ["sgl-router"]
        assert {
            "--model-id",
            "--no-tokenizer",
            "--host",
            "--port",
        } <= set(router.connection_args)
        assert router.membership_update == "restart"
        assert not router.membership_api.available
        assert router.health_path == "/readyz"
        assert router.port_names == []
        assert router.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS


@pytest.mark.parametrize("mode_name", _SGLANG_MODES)
@pytest.mark.parametrize(
    "overrides,version,legacy",
    [
        pytest.param({}, None, False, id="auto"),
        pytest.param({"backend_version": "1.0.0"}, "1.0.0", False, id="1.0"),
        pytest.param({"backend_version": "0.5.23"}, "0.5.23", True, id="0.5"),
        pytest.param(
            {"backend_version": "1.0.0rc1"}, "1.0.0rc1", False, id="native-rc"
        ),
        pytest.param(
            {"backend_version": "1.0.0-rc1"}, "1.0.0-rc1", False, id="native-rc-alias"
        ),
        pytest.param(
            {"backend_version": "1.0.0.dev0"}, "1.0.0.dev0", False, id="native-dev"
        ),
        pytest.param(
            {"backend_version": "0.5.23rc1"}, "0.5.23rc1", True, id="legacy-rc"
        ),
        pytest.param(
            {"backend_version": "0.5.23-patched-custom"},
            "0.5.23-patched-custom",
            True,
            id="patched-version",
        ),
        pytest.param(
            {"backend_version": "0.5.23", "image_name": _NATIVE_RUNNER},
            "1.0.0",
            False,
            id="image-over-version",
        ),
        pytest.param(
            {"image_name": _NATIVE_RUNNER + _DIGEST}, "1.0.0", False, id="1.0-digest"
        ),
        pytest.param(
            {"image_name": _LEGACY_RUNNER + _DIGEST}, "0.5.23", True, id="0.5-digest"
        ),
        pytest.param(
            {"image_name": "registry.example.com:5000/mirror/" + _LEGACY_RUNNER},
            "0.5.23",
            True,
            id="mirrored-runner",
        ),
        pytest.param(
            {"image_name": _OPAQUE_RUNNER},
            None,
            False,
            id="opaque-image",
        ),
        pytest.param(
            {
                "image_name": _OPAQUE_RUNNER,
                "roles": [RoleSpec(name="prefill", backend_version="0.5.23")],
            },
            None,
            False,
            id="opaque-image-over-engine-version",
        ),
        pytest.param(
            {
                "image_name": _OPAQUE_RUNNER,
                "roles": [RoleSpec(name="prefill", image_name=_LEGACY_RUNNER)],
            },
            None,
            False,
            id="opaque-image-over-engine-image",
        ),
        pytest.param(
            {"image_name": "gpustack/runner:cuda13.0-vllm0.11.0"},
            None,
            False,
            id="other-service-image",
        ),
        pytest.param(
            {
                "image_name": _LEGACY_RUNNER,
                "roles": [RoleSpec(name="router", image_name=_OPAQUE_RUNNER)],
            },
            None,
            False,
            id="opaque-router-overrides-model-image",
        ),
        pytest.param(
            {
                "image_name": _LEGACY_RUNNER,
                "roles": [RoleSpec(name="router", image_name=_NATIVE_RUNNER)],
            },
            "1.0.0",
            False,
            id="router-image-over-model-image",
        ),
        pytest.param(
            {
                "backend_version": "0.5.23",
                "roles": [RoleSpec(name="router", backend_version="1.0.0")],
            },
            "1.0.0",
            False,
            id="router-version-over-model-version",
        ),
        pytest.param(
            {
                "roles": [
                    RoleSpec(name="decode", backend_version="1.0.0"),
                    RoleSpec(name="prefill", backend_version="0.5.23"),
                ]
            },
            "0.5.23",
            True,
            id="prefill-version-over-decode-version",
        ),
        pytest.param(
            {
                "roles": [
                    RoleSpec(name="prefill", backend_version="1.0.0"),
                    RoleSpec(name="decode", image_name=_LEGACY_RUNNER),
                ]
            },
            "0.5.23",
            True,
            id="engine-image-over-engine-version",
        ),
        pytest.param(
            {
                "backend_version": "1.0.0",
                "roles": [RoleSpec(name="prefill", image_name=_LEGACY_RUNNER)],
            },
            "1.0.0",
            False,
            id="model-version-over-engine-image",
        ),
    ],
)
def test_sglang_planless_router_selection(mode_name, overrides, version, legacy):
    model = _sglang_model(mode_name, **overrides)
    mode = get_pd_mode(mode_name.value)
    router = pd_mode_for_model(model).router
    assert pd_model_backend_version(model) == version
    assert router is mode.router_for_model(model)
    assert router is mode.router_for_version(version)
    _assert_sglang_router(router, legacy=legacy)
    assert mode.router.entrypoint == ["sgl-router"]


@pytest.mark.parametrize(
    "version,legacy", [("0.5.23", True), ("1.0.0", False), (None, False)]
)
def test_sglang_planless_router_selection_with_disaggregation_dict(version, legacy):
    model = SimpleNamespace(
        disaggregation={"mode": "sglang-nixl"}, backend_version=version
    )

    _assert_sglang_router(pd_mode_for_model(model).router, legacy=legacy)


@pytest.mark.parametrize("mode_name", _SGLANG_MODES)
@pytest.mark.parametrize(
    "model_fields,router_version,prefill_version,version",
    [
        ({"image_name": _LEGACY_RUNNER}, "1.0.0", None, "1.0.0"),
        ({"image_name": _NATIVE_RUNNER}, "0.5.23", None, "0.5.23"),
        ({"backend_version": "0.5.23"}, None, None, None),
        ({"image_name": _LEGACY_RUNNER}, None, "1.0.0", "1.0.0"),
    ],
)
def test_sglang_independent_router_version_selection(
    mode_name, model_fields, router_version, prefill_version, version
):
    from gpustack.validation.pd.roles import validate_roles

    model = _sglang_model(
        mode_name,
        **model_fields,
        roles=[
            RoleSpec(name="prefill", backend_version=prefill_version),
            RoleSpec(name="decode"),
            RoleSpec(
                name="router",
                backend=BackendEnum.SGLANG.value,
                backend_version=router_version,
            ),
        ],
    )
    validate_roles(model)

    projected = role_effective_model(model, "router")
    assert projected.image_name is None
    assert projected.backend_version == router_version
    assert pd_model_backend_selection(model) == (version, None)
    assert pd_model_backend_selection(projected) == (version, None)
    _assert_sglang_router(pd_mode_for_model(model).router, legacy=version == "0.5.23")


@pytest.mark.parametrize("mode_name", _SGLANG_MODES)
@pytest.mark.parametrize("role_name", ["router", "prefill"])
def test_sglang_router_selection_preserves_deployment_version_after_role_projection(
    mode_name, role_name
):
    model = _sglang_model(
        mode_name,
        backend_version="0.5.23",
        roles=[
            RoleSpec(name="router"),
            RoleSpec(name="prefill", backend_version="1.0.0"),
        ],
    )

    projected = role_effective_model(model, role_name)

    assert pd_model_backend_selection(projected) == ("0.5.23", None)
    assert pd_mode_for_model(projected).router is pd_mode_for_model(model).router


@pytest.mark.parametrize("mode_name", _SGLANG_MODES)
def test_sglang_router_selection_returns_the_engine_role_image_source(mode_name):
    model = _sglang_model(
        mode_name,
        roles=[RoleSpec(name="prefill", image_name=_LEGACY_RUNNER + _DIGEST)],
    )
    assert pd_model_backend_selection(model) == ("0.5.23", _LEGACY_RUNNER + _DIGEST)


@pytest.mark.parametrize("mode_name", _SGLANG_MODES)
@pytest.mark.parametrize("topology", ["pd", "epd"])
@pytest.mark.parametrize("recipe_router", ["SGLang Model Gateway", "sgl-router"])
def test_sglang_recipe_pins_its_router(mode_name, topology, recipe_router):
    catalog = load_pd_mode_catalog()
    spec = next(
        recipe.mode_spec
        for recipe in catalog.recipes[mode_name.value]
        if recipe.topology == topology and recipe.router == recipe_router
    )
    legacy = recipe_router == "SGLang Model Gateway"
    model = _sglang_model(mode_name, backend_version="1.0.0" if legacy else "0.5.23")

    model._frozen_pd_mode = spec

    _assert_sglang_router(spec.router, legacy=legacy)
    assert spec.router_variants == []
    assert "router_variants" not in spec.model_dump(mode="json")
    assert ("encoder" in spec.roles) == (topology == "epd")
    assert pd_mode_for_model(model) is spec


@pytest.mark.parametrize(
    "range_spec",
    ["", " ", "invalid", ">=0.5.0,<bad", "<1.0.0,"],
)
def test_sglang_router_variants_reject_invalid_ranges(range_spec):
    mode = get_pd_mode(PDModeEnum.SGLANG_MOONCAKE.value).model_dump()
    mode["router_variants"][0]["backend_versions"] = range_spec
    with pytest.raises(ValueError, match="invalid backend_versions range"):
        PDMode.model_validate(mode)


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("drift", "differ in router_variants"),
        ("metric", r"router_variants\[0\].*kv_expired_metric"),
        ("invocation", r"router_variants\[0\].*no entrypoint"),
        ("port", "references a port band nothing in this mode allocates"),
        ("ambiguous_recipe", "requires an explicit router_spec"),
    ],
)
def test_sglang_router_variants_are_validated_by_catalog(mutation, error):
    document = yaml.safe_load(
        files("gpustack.assets").joinpath("pd-modes.yaml").read_text(encoding="utf-8")
    )
    mooncake = next(m for m in document["modes"] if m["name"] == "sglang-mooncake")
    variant = mooncake["router_variants"][0]
    if mutation == "drift":
        variant["backend_versions"] = "<0.6.0"
    elif mutation == "metric":
        variant["router"]["capabilities"]["kv_expired_metric"] = True
    elif mutation == "invocation":
        variant["router"]["command"] = variant["router"].pop("entrypoint")
        variant["router"].pop("connection_args")
        variant["router"].pop("tunable_args")
        variant["router"].pop("ports")
    elif mutation == "port":
        mooncake["router"]["connection_args"].append("{{ports.prometheus}}")
    elif mutation == "ambiguous_recipe":
        mooncake["recipes"][0].pop("router_spec")

    with pytest.raises(PDModeCatalogError, match=error):
        parse_pd_mode_catalog(document)


def test_dynamic_membership_requires_a_launched_api():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="membership API"):
        PDRouter(protocol="user_provided", membership_update="dynamic")
