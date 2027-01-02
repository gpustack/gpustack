"""Port assignment on the worker: named connector bands, fencing, refill.

The whole point of these is that a port handed out twice does not fail
cleanly — the second engine crash-loops on bind and the instance sits in
`starting` forever — so every path that can leak a port back into the free
pool is pinned here.
"""

from datetime import datetime, timezone
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    PDModeEnum,
    PortBand,
    RoleSpec,
    role_effective_model,
)
from gpustack.schemas.pd_modes import (
    PDInjectTargetEnum,
    PDMode,
    PDModeRole,
    PDPortScopeEnum,
    PDPortSpec,
)
from gpustack.server.pd.mode_catalog import get_pd_mode, get_pd_modes
from gpustack.utils import network
from gpustack.utils.model_ports import PDPortScopeUnsupportedError
from gpustack.utils.vllm_topology import (
    VLLM_MP_CONNECTING_PORT_COUNT as _VLLM_MP_CONNECTING_BAND,
)
from gpustack.worker.backends.vllm import VLLMServer
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance

PORT_RANGE = "40000-40063"


def _manager(port_range: str = PORT_RANGE, worker_id: int = 1) -> ServeManager:
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    cfg = SimpleNamespace(
        log_dir="/tmp",
        service_port_range=port_range,
        system_default_container_registry=None,
    )
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    return manager


def _pd_model(mode: PDModeEnum = PDModeEnum.VLLM_NIXL, **kwargs):
    return new_model(
        1,
        "pd-model",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        disaggregation=DisaggregationSpec(mode=mode),
        **kwargs,
    )


def _instance(instance_id: int = 1, role: str = "prefill", cards: int = 0):
    mi = new_model_instance(
        instance_id,
        f"pd-{instance_id}",
        1,
        worker_id=1,
        gpu_indexes=list(range(cards)) or None,
    )
    mi.worker_ip = "127.0.0.1"
    mi.role = role
    return mi


def _parallelism_band_mode(placeholder: str = "{{tensor_parallel_size}}") -> PDMode:
    """A mode that sizes its band from a parallelism parameter.

    The shipped Ascend entry sizes `kv_port` by card count instead, so the
    parameter-driven branch of the resolver needs a mode of its own to stay
    covered — a connector that sizes its band by TP/DP/PP is a YAML change,
    not a code change, and that has to keep working.
    """
    return PDMode(
        name="test-parallelism-band",
        roles={
            "prefill": PDModeRole(
                ports=[
                    PDPortSpec(
                        name="kv_port",
                        count=placeholder,
                        inject_to=PDInjectTargetEnum.ARGS,
                    )
                ],
                connector={"kv_port": "{{ports.kv_port}}"},
            ),
            "decode": PDModeRole(
                ports=[
                    PDPortSpec(
                        name="kv_port",
                        count=placeholder,
                        inject_to=PDInjectTargetEnum.ARGS,
                    )
                ],
                connector={"kv_port": "{{ports.kv_port}}"},
            ),
        },
    )


@pytest.fixture(autouse=True)
def all_ports_free(monkeypatch):
    """The allocator's scan, not the host's port table, is what's under test."""
    monkeypatch.setattr(network, "is_port_available", lambda port, host=None: True)
    monkeypatch.setattr("gpustack.worker.serve_manager.time.sleep", lambda _: None)


def _wide_band_mode(count: int = 4) -> PDMode:
    """A mode whose prefill role wants a band wider than one port."""
    return PDMode(
        name="test-wide-band",
        roles={
            "prefill": PDModeRole(
                ports=[
                    PDPortSpec(
                        name="kv_port",
                        count=count,
                        inject_to=PDInjectTargetEnum.ARGS,
                    )
                ],
                connector={"kv_port": "{{ports.kv_port}}"},
            )
        },
    )


def test_named_band_lands_in_both_indexes():
    """`named_ports` is the new index; `mi.ports` is the one the runtime turns
    into hostPorts, and it is the only reason a same-host collision shows up
    as a scheduling event instead of a crash loop."""
    manager = _manager()
    mi = _instance(role="prefill")

    manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    band = mi.named_ports["kv_side_channel"]
    assert band.count == 1
    assert mi.ports[0] == mi.port
    assert band.base in mi.ports
    assert band.base != mi.port


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "parameters, dp", [([], 1), (["--dp=2"], 2), (["--data-parallel-size", "4"], 4)]
)
def test_internal_nixl_reserves_all_dp_side_channels(role, parameters, dp):
    manager = _manager()
    mi = _instance(role=role, cards=dp * 2)
    model = _pd_model(backend_parameters=parameters)

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    band = mi.named_ports["kv_side_channel"]
    expected = set(range(band.base, band.base + dp))
    assert band.count == dp
    assert expected <= set(mi.ports)
    assert expected <= manager._assigned_ports[mi.id]


def test_internal_nixl_uses_role_dp_and_refences_it_on_restart():
    manager = _manager()
    mi = _instance(role="decode", cards=4)
    model = _pd_model(
        backend_parameters=["--dp=4"],
        roles=[RoleSpec(name="decode", backend_parameters=["--tp=2", "--dp=2"])],
    )
    projected = role_effective_model(model, "decode")
    manager._assign_ports(mi, projected, BackendEnum.VLLM)
    band = mi.named_ports["kv_side_channel"]
    assert band.count == 2

    restarted = _manager()
    restarted._assign_ports(mi, projected, BackendEnum.VLLM)
    fresh = _instance(2, cards=4)
    restarted._assign_ports(fresh, projected, BackendEnum.VLLM)
    assert not set(mi.ports) & set(fresh.ports)


@pytest.mark.parametrize(
    "mode, width", [(PDModeEnum.VLLM_NIXL, 4), (PDModeEnum.VLLM_ASCEND_MOONCAKE, 8)]
)
def test_spanning_internal_member_fences_global_rank_offsets(mode, width):
    manager = _manager()
    mi = _instance(cards=4)
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=list(range(4)))
        ],
    )
    model = _pd_model(
        mode, backend_parameters=["--tp=2", "--distributed-executor-backend=mp"]
    )
    manager._assign_ports(mi, model, BackendEnum.VLLM)
    name = "kv_side_channel" if mode == PDModeEnum.VLLM_NIXL else "kv_port"
    band = mi.named_ports[name]
    assert band.count == width

    follower = _manager(worker_id=2)
    follower._assign_ports(mi, model, BackendEnum.VLLM)
    assert set(range(band.base, band.base + width)) <= follower._assigned_ports[mi.id]


@pytest.mark.parametrize(
    "tp, dp, pp, pcp", [(2, 2, 1, 1), (2, 2, 2, 1), (2, 2, 1, 2), (2, 2, 2, 2)]
)
def test_mooncake_band_covers_every_parallel_rank(tp, dp, pp, pcp):
    cards = tp * dp * pp * pcp
    mi = _instance(cards=cards)
    model = _pd_model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=[
            f"--tp={tp}",
            f"--dp={dp}",
            f"--pp={pp}",
            f"--prefill-context-parallel-size={pcp}",
        ],
    )
    manager = _manager()
    manager._assign_ports(mi, model, BackendEnum.VLLM)
    band = mi.named_ports["kv_port"]
    handshake_ports = {
        band.base + d * tp * pp * pcp + (p * pcp + c) * tp + t
        for d in range(dp)
        for p in range(pp)
        for c in range(pcp)
        for t in range(tp)
    }
    assert band.count == cards
    assert handshake_ports == set(range(band.base, band.base + band.count))
    assert handshake_ports <= manager._assigned_ports[mi.id]


def test_spanning_nixl_derives_dp_with_pp_and_prefill_context_parallelism():
    mi = _instance(cards=8)
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=list(range(8)))
        ],
    )
    model = _pd_model(
        backend_parameters=[
            "--tp=2",
            "--pp=2",
            "--prefill-context-parallel-size=2",
            "--distributed-executor-backend=mp",
        ]
    )
    manager = _manager()
    manager._assign_ports(mi, model, BackendEnum.VLLM)
    assert mi.named_ports["kv_side_channel"].count == 2


def test_router_role_reads_the_router_declaration():
    """A router's bands sit on `mode.router`, not in `mode.roles`."""
    manager = _manager()
    mi = _instance(role="router")

    manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert set(mi.named_ports) == {"prometheus"}
    assert mi.named_ports["prometheus"].base in mi.ports


def test_whole_band_is_fenced_not_just_its_base():
    """Every port a connector derives from the base is bound just as surely
    as the base, so the fence has to cover the run."""
    manager = _manager()
    mi = _instance(1)

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    band = mi.named_ports["kv_port"]
    expected = list(range(band.base, band.base + 4))
    assert band.count == 4
    assert [p for p in mi.ports if p != mi.port] == expected
    assert set(expected) <= manager._assigned_ports[mi.id]


def test_a_second_instance_gets_a_disjoint_band():
    manager = _manager()
    first, second = _instance(1), _instance(2)

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(first, _pd_model(), BackendEnum.VLLM)
        manager._assign_ports(second, _pd_model(), BackendEnum.VLLM)

    assert not set(first.ports) & set(second.ports)


def test_named_bands_go_before_the_connecting_port():
    """The distributed backends read the connecting port as `ports[-1]`
    (VLLM_DP_MASTER_PORT / VLLM_PORT), so "append at the tail" must not
    quietly redefine which port that is."""
    manager = _manager()
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
    )

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    band = mi.named_ports["kv_port"]
    named = set(range(band.base, band.base + band.count))
    assert mi.ports[-1] not in named
    assert mi.ports[0] == mi.port
    # And the band is still there, just not last.
    assert named <= set(mi.ports)


def test_a_non_pd_instance_takes_the_old_path_unchanged():
    manager = _manager()
    mi = new_model_instance(1, "plain", 1, worker_id=1)
    mi.worker_ip = "127.0.0.1"
    model = new_model(1, "plain", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.ports == [mi.port]
    assert not mi.named_ports


def test_a_role_the_mode_does_not_declare_allocates_nothing():
    manager = _manager()
    mi = _instance(role="decode")

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert mi.ports == [mi.port]
    assert not mi.named_ports


def test_early_return_refills_the_registry_with_the_whole_band():
    """A restart reuses the persisted ports and must re-register them: without
    that, this process sees the entire band as free and hands it to the next
    instance."""
    manager = _manager()
    mi = _instance()
    mi.port = 40000
    mi.ports = [40000, 40010, 40011, 40012, 40013]
    mi.named_ports = {"kv_port": PortBand(base=40010, count=4)}

    manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert manager._assigned_ports[mi.id] == {40000, 40010, 40011, 40012, 40013}
    # Nothing was reallocated.
    assert mi.port == 40000


def test_early_return_expands_a_band_absent_from_mi_ports():
    """Bands persisted before the append-to-`mi.ports` rule existed are still
    fenced: `count` is what defines the run, not the list."""
    manager = _manager()
    mi = _instance()
    mi.port = 40000
    mi.ports = [40000]
    mi.named_ports = {"kv_port": PortBand(base=40020, count=3)}

    manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert manager._assigned_ports[mi.id] == {40000, 40020, 40021, 40022}


def test_refilled_ports_are_honoured_by_the_next_allocation():
    manager = _manager()
    restarted = _instance(1)
    restarted.port = 40000
    restarted.ports = [40000]
    restarted.named_ports = {"kv_port": PortBand(base=40001, count=4)}
    manager._assign_ports(restarted, _pd_model(), BackendEnum.VLLM)

    fresh = _instance(2)
    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(fresh, _pd_model(), BackendEnum.VLLM)

    assert not set(fresh.ports) & {40000, 40001, 40002, 40003, 40004}


def test_the_kv_band_is_as_wide_as_the_members_cards():
    """Mooncake's `kv_port` is a base and the connector binds one port per
    *worker rank*:

        handshake_port = kv_port + dp_rank * tp * pp + (pp_rank + pcp_rank) * tp
                       + tp_rank

    so the band is `dp x tp x pp` wide -- the member's own card count. TP8/DP1
    was measured holding 41100-41107 and DP2xTP2 holding 20001-20004; reading
    the width as the tensor-parallel size fits the first sample and
    under-reserves the second by a factor of dp.
    """
    manager = _manager(port_range="40000-40063")
    mi = _instance(role="prefill", cards=8)
    model = _pd_model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        # DP2xTP4 across the 8 cards: neither factor alone gives 8.
        backend_parameters=["--tensor-parallel-size", "4", "--data-parallel-size", "2"],
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    band = mi.named_ports["kv_port"]
    assert band.count == 8
    expected = set(range(band.base, band.base + 8))
    # The whole run is fenced, not just the base — that is the point.
    assert expected <= set(mi.ports)
    assert expected <= manager._assigned_ports[mi.id]


def test_a_card_count_band_does_not_follow_tensor_parallel_size():
    """The regression this replaces: a DP member whose band was sized by TP
    reserved `tp` ports and bound `dp x tp`, and the second rank to bind died
    on `Address already in use` — an instance wedged in `starting`."""
    manager = _manager()
    mi = _instance(role="prefill", cards=4)
    model = _pd_model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend_parameters=["--tensor-parallel-size", "2", "--data-parallel-size", "2"],
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.named_ports["kv_port"].count == 4


def test_a_member_without_cards_gets_no_band_and_says_why(caplog):
    """`{{accelerator_count}}` on a member with nothing scheduled onto it is
    not a one-port band: same refusal as an unresolvable parallelism
    parameter, so the placeholder reaches the launch and names itself."""
    manager = _manager()
    mi = _instance(role="prefill", cards=0)

    with caplog.at_level(logging.WARNING, logger="gpustack.worker.serve_manager"):
        manager._assign_ports(
            mi, _pd_model(PDModeEnum.VLLM_ASCEND_MOONCAKE), BackendEnum.VLLM
        )

    assert not mi.named_ports
    assert mi.ports == [mi.port]
    assert "kv_port" in caplog.text
    assert "no accelerators assigned" in caplog.text


@pytest.mark.parametrize(
    "parameters, expected",
    [
        (["--tensor-parallel-size", "4"], 4),
        (["-tp", "2"], 2),
        (["--tp-size=8"], 8),
    ],
)
def test_templated_count_accepts_every_spelling_of_tp(parameters, expected):
    """The engines accept three spellings and users write all three."""
    manager = _manager()
    mi = _instance(role="prefill")
    model = _pd_model(backend_parameters=parameters)

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode",
        return_value=_parallelism_band_mode(),
    ):
        manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.named_ports["kv_port"].count == expected


@pytest.mark.parametrize(
    "placeholder, parameters",
    [
        ("{{data_parallel_size}}", ["--data-parallel-size", "3"]),
        ("{{pipeline_parallel_size}}", ["-pp", "3"]),
    ],
)
def test_the_other_parallelism_placeholders_resolve_too(placeholder, parameters):
    """A connector that sizes its band by DP or PP is a YAML change, not a
    code change."""
    manager = _manager()
    mi = _instance(role="prefill")
    mode = PDMode(
        name="test-wide-band",
        roles={
            "prefill": PDModeRole(
                ports=[
                    PDPortSpec(
                        name="kv_port",
                        count=placeholder,
                        inject_to=PDInjectTargetEnum.ARGS,
                    )
                ],
                connector={"kv_port": "{{ports.kv_port}}"},
            )
        },
    )
    model = _pd_model(backend_parameters=parameters)

    with patch("gpustack.worker.pd_injection.get_pd_mode", return_value=mode):
        manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.named_ports["kv_port"].count == 3


def test_templated_count_reads_the_roles_own_override():
    """`_get_model` hands this allocator the role's projection, so a role that
    overrides `backend_parameters` sizes its band from its own value and not
    from the Model's."""
    manager = _manager()
    mi = _instance(role="decode")
    model = _pd_model(
        backend_parameters=["--tensor-parallel-size", "8"],
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode", backend_parameters=["--tensor-parallel-size", "2"]),
        ],
    )

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode",
        return_value=_parallelism_band_mode(),
    ):
        manager._assign_ports(
            mi, role_effective_model(model, "decode"), BackendEnum.VLLM
        )

    assert mi.named_ports["kv_port"].count == 2


def test_unresolvable_templated_count_allocates_nothing_and_says_why(caplog):
    """vLLM's default TP is 1, but GPUStack injects a tensor-parallel size of
    its own further down, so "no -tp written" does not mean "one rank".
    Guessing 1 would fence one port where the connector binds eight, and that
    surfaces as an instance wedged in `starting`; not allocating the band
    leaves the placeholder in the launch, which names itself."""
    manager = _manager()
    mi = _instance(role="prefill")

    with (
        caplog.at_level(logging.WARNING, logger="gpustack.worker.serve_manager"),
        patch(
            "gpustack.worker.pd_injection.get_pd_mode",
            return_value=_parallelism_band_mode(),
        ),
    ):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert not mi.named_ports
    assert mi.ports == [mi.port]
    assert "kv_port" in caplog.text
    assert "tensor_parallel_size" in caplog.text
    assert "No ports are reserved" in caplog.text


def test_a_role_scoped_band_is_refused_not_downgraded():
    """Role scope means "every member of this role shares one band". Handing
    each member its own band is not a partial implementation of that, it is a
    band the connector cannot meet on — and it only fails at handshake."""
    manager = _manager()
    mi = _instance(role="prefill")
    mode = PDMode(
        name="test-wide-band",
        roles={
            "prefill": PDModeRole(
                ports=[
                    PDPortSpec(
                        name="kv_port",
                        count=2,
                        inject_to=PDInjectTargetEnum.ARGS,
                        scope=PDPortScopeEnum.ROLE,
                    )
                ],
                connector={"kv_port": "{{ports.kv_port}}"},
            )
        },
    )

    with pytest.raises(PDPortScopeUnsupportedError) as excinfo:
        with patch("gpustack.worker.pd_injection.get_pd_mode", return_value=mode):
            manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    message = str(excinfo.value)
    assert "kv_port" in message
    assert "registry" in message
    assert not mi.named_ports


def test_no_shipped_band_declares_role_scope():
    """The guard above is only tolerable while nothing needs role scope. This
    is the tripwire: adding `scope: role` to the catalog fails here, where the
    fix is "implement the registry", rather than on a worker at handshake."""
    for mode in get_pd_modes():
        holders = list(mode.roles.values())
        if mode.router is not None:
            holders.append(mode.router)
        for holder in holders:
            for spec in holder.ports or []:
                assert spec.scope == PDPortScopeEnum.INSTANCE, (
                    f"PD mode '{mode.name}' band '{spec.name}' declares "
                    f"scope '{spec.scope}', which the worker allocator refuses"
                )


def test_unknown_mode_warns_and_assigns_no_bands(caplog):
    manager = _manager()
    mi = _instance()

    with caplog.at_level(logging.WARNING, logger="gpustack.worker.serve_manager"):
        with patch("gpustack.worker.pd_injection.get_pd_mode", return_value=None):
            manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert not mi.named_ports
    assert "not in the catalog" in caplog.text


def test_exhaustion_names_the_role_and_the_band():
    """The allocator knows the arithmetic but not who was asking, and "which
    role of which deployment" is the first thing an operator needs."""
    manager = _manager(port_range="40000-40000")
    mi = _instance(role="prefill")

    with pytest.raises(network.PortRangeExhaustedError) as excinfo:
        with patch(
            "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
        ):
            manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    message = str(excinfo.value)
    assert "role 'prefill'" in message
    assert "'kv_port'" in message
    assert "Widen the port range" in message


# ---------------------------------------------------------------------------
# The vLLM DP master protection window belongs to DP-bearing MP topologies.
# Its full width must be probed, persisted and fenced on every participating
# worker while the positional ports layout stays stable.
# ---------------------------------------------------------------------------


def _distributed(mi):
    mi.gpu_indexes = mi.gpu_indexes or [0]
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0])
        ]
    )
    return mi


def _mp_model(**kwargs):
    return new_model(
        1,
        "mp-model",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend_parameters=["--distributed-executor-backend", "mp"],
        **kwargs,
    )


def _plain_instance(instance_id: int = 1):
    mi = new_model_instance(instance_id, f"mp-{instance_id}", 1, worker_id=1)
    mi.worker_ip = "127.0.0.1"
    return _distributed(mi)


@pytest.mark.parametrize(
    "gpus, parameters, count",
    [
        ([1, 1], ["--tp=2", "--dp=1"], 1),
        ([1, 1], ["--dp=1"], 1),
        ([1, 1], ["--pp=2", "--dp=1"], 1),
        ([1, 1], ["--tp=1", "--dp=2"], 10),
        ([1, 1], [], 10),
        ([1, 1, 1, 1], ["--tp=2", "--dp=2"], 10),
    ],
)
def test_mp_connecting_reservation_matches_backend_topology(gpus, parameters, count):
    manager = _manager()
    mi = _plain_instance()
    mi.gpu_indexes = list(range(gpus[0]))
    mi.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=index + 2, gpu_indexes=list(range(cards))
        )
        for index, cards in enumerate(gpus[1:])
    ]
    model = _mp_model()
    model.backend_parameters.extend(parameters)

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert len(mi.ports) == 5
    assert len(manager._assigned_ports[mi.id]) == 4 + count
    assert mi.ports[0] == mi.port
    band = (mi.named_ports or {}).get("_vllm_mp_connecting")
    if count == 10:
        assert band == PortBand(base=mi.ports[-1], count=10)
    else:
        assert band is None
        assert manager._assigned_ports[mi.id] == set(mi.ports)

    server = object.__new__(VLLMServer)
    server._model = model
    server._model_instance = mi
    server._worker = MagicMock(ip=mi.worker_ip)
    server._get_selected_gpu_devices = MagicMock(return_value=[])
    env = {}
    server._set_distributed_env(env, mi.get_deployment_metadata(1))
    assert ("VLLM_DP_MASTER_PORT" in env) is (count == 10)
    if count == 10:
        assert env["VLLM_DP_MASTER_PORT"] == str(mi.ports[-1])


def test_mp_only_can_use_five_fragmented_ports():
    manager = _manager(port_range="40000-40008")
    mi = _plain_instance()
    model = _mp_model()
    model.backend_parameters.extend(["--tp=2", "--dp=1"])
    free = {40000, 40002, 40004, 40006, 40008}
    manager._assigned_ports[99] = set(range(40000, 40009)) - free

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert set(mi.ports) == free
    assert manager._assigned_ports[mi.id] == free
    assert not mi.named_ports


@pytest.mark.parametrize(
    "parameters, width", [(["--tp=2", "--dp=1"], 1), (["--tp=1", "--dp=2"], 10)]
)
def test_model_single_ports_take_the_lowest_space_after_reserved_bands(
    monkeypatch, parameters, width
):
    manager = _manager()
    mi = _plain_instance()
    model = _mp_model()
    model.backend_parameters.extend(parameters)
    monkeypatch.setattr(
        network.random, "randint", MagicMock(side_effect=[40040, 40050, 40060, 40063])
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.ports == [*range(40000 + width, 40004 + width), 40000]
    assert manager._assigned_ports[mi.id] == set(range(40000, 40004 + width))


def test_pd_role_topology_keeps_its_connector_band_without_a_dp_window():
    manager = _manager()
    mi = _distributed(_instance(cards=1))
    model = _pd_model(
        backend_parameters=["--distributed-executor-backend=mp", "--tp=1", "--dp=2"],
        roles=[
            RoleSpec(
                name="prefill",
                backend_parameters=[
                    "--distributed-executor-backend=mp",
                    "--tp=2",
                    "--dp=1",
                ],
            )
        ],
    )

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(
            mi, role_effective_model(model, "prefill"), BackendEnum.VLLM
        )

    band = mi.named_ports["kv_port"]
    assert band.count == 4
    assert "_vllm_mp_connecting" not in mi.named_ports
    assert len(manager._assigned_ports[mi.id]) == 9
    assert mi.ports[4:-1] == list(range(band.base, band.base + band.count))


@pytest.mark.parametrize('executor', ['mp', 'ray'])
@pytest.mark.parametrize(
    'source', ['entrypoint', 'version', 'model', 'role', 'default', 'bound']
)
def test_vllm_pd_command_allocates_and_uses_distributed_ports(executor, source):
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from gpustack.utils.command import find_last_parameter
    from tests.worker.backends.test_multinode_topology import _vllm_server

    backend_name = 'vendor-vllm' if source == 'default' else BackendEnum.VLLM
    role = RoleSpec(name='prefill')
    options = f'--dp=2 --distributed_executor_backend={executor}'
    command = '{{model_path}} ' + options
    definition = InferenceBackend(
        backend_name=backend_name,
        backend_family=BackendEnum.VLLM if source == 'default' else None,
        default_entrypoint='vllm serve' if source == 'default' else None,
        default_run_command=command if source == 'default' else None,
        version_configs=VersionConfigDict(
            root={
                'nightly': {
                    'entrypoint': {
                        'bound': 'vllm serve --dp=1 --pp=2',
                        'entrypoint': f'vllm serve {options}',
                    }.get(source),
                    'run_command': command if source == 'version' else None,
                }
            }
        ),
    )
    if source == 'role':
        role.run_command = command
    model = _pd_model(
        backend=backend_name,
        backend_version='nightly',
        run_command=command if source == 'model' else None,
        roles=[role],
    )
    if source == 'bound':
        model._frozen_pd_mode = get_pd_mode('vllm-nixl')
        model._frozen_pd_entrypoints = {'prefill': ['vllm', 'serve', *options.split()]}
    effective = role_effective_model(model, 'prefill')

    manager = _manager()
    manager._get_model = lambda _: effective
    lookup = manager._inference_backend_manager.get_backend_by_name
    lookup.return_value = definition
    mi = _distributed(_instance(cards=1))
    mi.distributed_servers.vllm_executor_backend = executor
    allocation_model, launch_definition = manager._get_launch_model(mi)
    manager._select_ports(mi, allocation_model, BackendEnum.VLLM, set(), PORT_RANGE)

    if source == 'bound':
        lookup.assert_not_called()
    else:
        lookup.assert_called_once_with(backend_name, model.owner_principal_id)
    band = mi.named_ports['kv_side_channel']
    assert band.count == 2
    assert mi.ports[-3:-1] == [band.base, band.base + 1]
    assert len(mi.ports) == (7 if executor == 'mp' else 5)
    if executor == 'mp':
        assert mi.named_ports['_vllm_mp_connecting'].count == _VLLM_MP_CONNECTING_BAND
    else:
        assert '_vllm_mp_connecting' not in mi.named_ports

    server = _vllm_server(executor, 1, backend=backend_name)
    server._model, server._model_spec = effective, model
    server._model_instance = mi
    server.inference_backend = launch_definition
    server._pd_injection = lambda **_: None
    server._pd_template_variables = dict
    metadata = mi.get_deployment_metadata(1)
    entrypoint = server._get_configured_entrypoint(['vllm', 'serve'])
    args, injected = server._build_command_args(mi.port, True, entrypoint, metadata)
    argv = [*entrypoint, *args]
    assert (
        find_last_parameter(argv, ['dp', 'data-parallel-size'], tokenized=True) == '2'
    )
    assert find_last_parameter(argv, 'data-parallel-rpc-port', tokenized=True) == str(
        mi.ports[1]
    )
    assert '--distributed-executor-backend' not in injected

    if source == 'entrypoint':
        mi.distributed_servers.vllm_executor_backend = (
            'mp' if executor == 'ray' else 'ray'
        )
        with pytest.raises(
            ValueError, match='vLLM executor changed .* after placement'
        ):
            server._build_command_args(mi.port, True, entrypoint, metadata)
        mi.distributed_servers.vllm_executor_backend = executor

    # A connector listener cannot be used in place of a missing RPC port.
    mi.ports.pop(1)
    with pytest.raises(ValueError, match='reserved (coordination ports|DP RPC port)'):
        server._build_command_args(mi.port, True, entrypoint, metadata)


def test_invalid_mp_topology_does_not_publish_partial_ports():
    manager = _manager()
    mi = _plain_instance()
    model = _mp_model()
    model.backend_parameters.extend(["--tp=2", "--dp=2"])

    with pytest.raises(ValueError, match="does not match derived total"):
        manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.port is None
    assert not mi.ports
    assert not mi.named_ports
    assert mi.id not in manager._assigned_ports


def test_distributed_allocation_avoids_follower_cache_band():
    manager = _manager()
    mi = _plain_instance()
    mi.distributed_servers.mode = DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    manager._assigned_ports[99] = set(range(40000, 40019))
    peer_busy = {40021, 40022, 40029}
    coordinator = MagicMock()
    coordinator.availability.return_value = [
        SimpleNamespace(
            worker_id=1,
            generation=uuid4(),
            claim_version=None,
            pending_cleanup=False,
            port_range=PORT_RANGE,
            unavailable_ports=list(range(40000, 40019)),
        ),
        SimpleNamespace(
            worker_id=2,
            generation=uuid4(),
            claim_version=None,
            pending_cleanup=False,
            port_range=PORT_RANGE,
            unavailable_ports=sorted(peer_busy),
        ),
    ]

    def reserve(instance_id, claim):
        manager._port_reservations.model_claims[instance_id] = (
            str(claim.token),
            set(claim.ports),
        )
        return SimpleNamespace(accepted=True)

    coordinator.reserve.side_effect = reserve
    manager._distributed_port_client = coordinator
    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)
    band = set(range(mi.ports[-1], mi.ports[-1] + 10))
    assert not band & peer_busy
    claim = coordinator.reserve.call_args.args[1]
    assert band <= set(claim.ports)
    assert set(mi.ports) <= set(claim.ports)


def test_distributed_allocation_fails_closed_when_a_worker_is_unreachable():
    manager = _manager()
    mi = _plain_instance()
    mi.distributed_servers.mode = DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    manager._distributed_port_client = MagicMock()
    manager._distributed_port_client.availability.side_effect = RuntimeError(
        "worker unavailable"
    )
    with pytest.raises(RuntimeError, match="worker unavailable"):
        manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)
    assert mi.port is None
    assert mi.id not in manager._assigned_ports


def test_mp_connecting_band_keeps_the_positional_layout():
    """`ports[1..3]` and `ports[-1]` are read by name in vllm.py, so nothing
    may be appended after the connecting port."""
    manager = _manager()
    mi = _plain_instance()

    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    connecting = mi.ports[-1]
    assert mi.ports[0] == mi.port
    band = set(range(connecting, connecting + _VLLM_MP_CONNECTING_BAND))
    # The cross ports (DP RPC, master, VLLM_PORT) stay outside the band.
    assert not band & set(mi.ports[1:4])


def test_mp_band_is_reserved_before_single_ports():
    manager = _manager()
    mi = _plain_instance()
    band = set(range(40002, 40012))
    singles = [40015, 40018, 40021, 40024]
    free = band | set(singles)
    manager._assigned_ports[99] = set(range(40000, 40064)) - free

    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    assert mi.port == singles[0]
    assert mi.ports == [*singles, 40002]
    assert mi.named_ports["_vllm_mp_connecting"].count == 10
    assert manager._assigned_ports[mi.id] == free


def test_named_band_is_reserved_before_http():
    manager = _manager()
    mi = _instance()
    band = set(range(40002, 40006))
    free = band | {40015}
    manager._assigned_ports[99] = set(range(40000, 40064)) - free

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert mi.port == 40015
    assert mi.ports == [40015, 40002, 40003, 40004, 40005]
    assert mi.named_ports["kv_port"].base == 40002
    assert mi.named_ports["kv_port"].count == 4
    assert manager._assigned_ports[mi.id] == free


def test_named_band_is_reserved_before_cross_ports_and_preserves_mp_layout():
    manager = _manager()
    mi = _distributed(_instance())
    connecting = set(range(40002, 40012))
    named = set(range(40020, 40024))
    singles = [40015, 40027, 40031, 40035]
    free = connecting | named | set(singles)
    manager._assigned_ports[99] = set(range(40000, 40064)) - free
    model = _pd_model(backend_parameters=["--distributed-executor-backend=mp"])

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.port == singles[0]
    assert mi.ports == [*singles, *sorted(named), 40002]
    assert mi.named_ports["kv_port"].base == 40020
    assert mi.named_ports["kv_port"].count == 4
    assert mi.named_ports["_vllm_mp_connecting"].base == 40002
    assert manager._assigned_ports[mi.id] == free


def test_named_band_is_reserved_before_a_single_connecting_port():
    manager = _manager()
    mi = _distributed(_instance())
    band = set(range(40002, 40006))
    singles = [40015, 40018, 40021]
    free = band | set(singles)
    manager._assigned_ports[99] = set(range(40000, 40064)) - free
    model = _pd_model(
        backend_parameters=["--distributed-executor-backend=ray", "--dp=2"]
    )

    with patch(
        "gpustack.worker.pd_injection.get_pd_mode", return_value=_wide_band_mode(4)
    ):
        manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.ports[0] == mi.port
    assert mi.ports[1] in singles
    assert mi.ports[2:-1] == sorted(band)
    assert mi.ports[-1] in singles
    assert len(mi.ports) == len(set(mi.ports)) == len(free)
    assert mi.named_ports["kv_port"].base == 40002
    assert mi.named_ports["kv_port"].count == 4
    assert manager._assigned_ports[mi.id] == free


def test_named_band_is_reserved_before_an_earlier_single_port_declaration():
    manager = _manager()
    mi = _instance()
    band = set(range(40002, 40006))
    singles = [40015, 40018]
    free = band | set(singles)
    manager._assigned_ports[99] = set(range(40000, 40064)) - free
    mode = _wide_band_mode(4)
    mode.roles["prefill"].ports.insert(
        0, PDPortSpec(name="control", count=1, inject_to=PDInjectTargetEnum.ARGS)
    )

    with patch("gpustack.worker.pd_injection.get_pd_mode", return_value=mode):
        manager._assign_ports(mi, _pd_model(), BackendEnum.VLLM)

    assert mi.ports[0] == mi.port
    assert mi.ports[1] == mi.named_ports["control"].base
    assert mi.ports[1] in singles
    assert mi.ports[2:] == sorted(band)
    assert mi.named_ports["kv_port"].base == 40002
    assert mi.named_ports["kv_port"].count == 4
    assert manager._assigned_ports[mi.id] == free


@pytest.mark.parametrize(
    "parameters, count", [(["--tp=2", "--dp=1"], 1), (["--tp=1", "--dp=2"], 10)]
)
def test_custom_image_reservation_uses_the_mp_topology(parameters, count):
    manager = _manager()
    mi = _plain_instance()
    model = new_model(
        1,
        "custom-image-model",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        image_name="vllm/vllm-openai:nightly",
        backend_parameters=parameters,
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert len(mi.ports) == 5
    assert len(manager._assigned_ports[mi.id]) == 4 + count


def test_the_mp_container_spec_is_unchanged():
    """The DP protection window must not add extra workload hostPorts."""
    manager = _manager()
    mi = _plain_instance()

    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    assert len(mi.ports) == 5


def test_mp_connecting_band_is_registered_whole():
    """The whole band is fenced, not just the call that allocated it: fencing
    the base alone would leave nine of its ten ports free to the next instance
    on this worker."""
    manager = _manager()
    mi = _plain_instance()

    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    connecting = mi.ports[-1]
    band = set(range(connecting, connecting + _VLLM_MP_CONNECTING_BAND))
    assert band <= manager._assigned_ports[mi.id]


def test_the_mp_band_survives_a_worker_restart():
    """Recorded in `named_ports`, which the early-return refill re-expands from
    `base`/`count` — the whole reason the band needed a persisted home at all.
    """
    manager = _manager()
    mi = _plain_instance()
    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)
    connecting = mi.ports[-1]

    fresh = _manager()
    fresh._register_assigned_ports(mi)

    band = set(range(connecting, connecting + _VLLM_MP_CONNECTING_BAND))
    assert band <= fresh._assigned_ports[mi.id]


def test_a_second_mp_instance_gets_a_disjoint_band():
    """Each deployment retains its complete DP protection window."""
    manager = _manager()
    first, second = _plain_instance(1), _plain_instance(2)

    manager._assign_ports(first, _mp_model(), BackendEnum.VLLM)
    manager._assign_ports(second, _mp_model(), BackendEnum.VLLM)

    assert not set(first.ports) & set(second.ports)
    # The derived ports are the point: comparing only `mi.ports` would compare
    # the two bases and miss the nine ports on either side of them.
    first_band = set(range(first.ports[-1], first.ports[-1] + _VLLM_MP_CONNECTING_BAND))
    second_band = set(
        range(second.ports[-1], second.ports[-1] + _VLLM_MP_CONNECTING_BAND)
    )
    assert not first_band & second_band


def test_mp_connecting_band_is_probed(monkeypatch):
    """The complete protection window must be available before reservation."""
    busy = {40003, 40011}
    monkeypatch.setattr(
        network, "is_port_available", lambda port, host=None: port not in busy
    )
    manager = _manager()
    mi = _plain_instance()

    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    connecting = mi.ports[-1]
    band = set(range(connecting, connecting + _VLLM_MP_CONNECTING_BAND))
    assert not band & busy


def test_mp_band_at_the_range_end_is_refused_not_clamped():
    """A range too small for the protection window fails before publication."""
    # Nine ports cannot hold the ten-port connecting band.
    manager = _manager(port_range="40000-40008")
    mi = _plain_instance()

    with pytest.raises(network.PortRangeExhaustedError) as excinfo:
        manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    message = str(excinfo.value)
    assert "10 consecutive free port(s)" in message
    assert "Widen the port range" in message


def test_failed_mp_allocation_can_retry_without_partial_ports():
    manager = _manager(port_range="40000-40009")
    mi = _plain_instance()
    with pytest.raises(network.PortRangeExhaustedError):
        manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)

    assert mi.port is None
    assert not mi.ports
    assert not mi.named_ports
    assert mi.id not in manager._assigned_ports

    manager._config.service_port_range = PORT_RANGE
    manager._assign_ports(mi, _mp_model(), BackendEnum.VLLM)
    assert len(mi.ports) == 5
    assert len(manager._assigned_ports[mi.id]) == 14


def test_restarted_mp_instance_refills_the_whole_band():
    """The band is persisted in `mi.ports`, so the refill on a restart covers
    it without a second index to expand."""
    manager = _manager()
    restarted = _plain_instance(1)
    restarted.port = 40000
    restarted.ports = [40000, 40020, 40021, 40022] + list(range(40031, 40040)) + [40030]

    manager._assign_ports(restarted, _mp_model(), BackendEnum.VLLM)

    assert manager._assigned_ports[restarted.id] == set(restarted.ports)
    fresh = _plain_instance(2)
    manager._assign_ports(fresh, _mp_model(), BackendEnum.VLLM)
    assert not set(fresh.ports) & set(restarted.ports)


@pytest.mark.parametrize("worker_id", [1, 2])
def test_published_mp_only_ports_retain_their_existing_protection_window(worker_id):
    manager = _manager(worker_id=worker_id)
    mi = _plain_instance()
    mi.port = 40010
    mi.ports = [40010, 40011, 40012, 40013, 40000]
    mi.named_ports = {"_vllm_mp_connecting": PortBand(base=40000, count=10)}
    model = _mp_model()
    model.backend_parameters.extend(["--tp=2", "--dp=1"])

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.ports == [40010, 40011, 40012, 40013, 40000]
    assert mi.named_ports["_vllm_mp_connecting"].count == 10
    assert manager._assigned_ports[mi.id] == set(range(40000, 40014))


@pytest.mark.parametrize("dp", [1, 2])
def test_the_ray_path_still_takes_a_single_connecting_port(dp):
    """The Ray path does not reserve an MP DP master protection window."""
    manager = _manager()
    mi = _plain_instance()
    model = new_model(
        1,
        "ray-model",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend_parameters=["--distributed-executor-backend", "ray", "--dp", str(dp)],
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert len(mi.ports) == (3 if dp > 1 else 2)
    assert manager._assigned_ports[mi.id] == set(mi.ports)
    assert "_vllm_mp_connecting" not in (mi.named_ports or {})
    server = object.__new__(VLLMServer)
    server._model = model
    server._model_instance = mi
    server._worker = MagicMock(ip=mi.worker_ip)
    server._get_selected_gpu_devices = MagicMock(return_value=[])
    env = {}
    server._set_distributed_env(env)
    assert env["VLLM_PORT"] == str(mi.ports[-1])
    assert "VLLM_DP_MASTER_PORT" not in env
    ctx = SimpleNamespace(is_distributed=True, executor_backend="ray")
    args = server._build_ray_distributed_arguments(ctx)
    if dp > 1:
        assert args[args.index("--data-parallel-rpc-port") + 1] == str(mi.ports[1])
        assert mi.ports[1] != mi.ports[-1]
    else:
        assert "--data-parallel-rpc-port" not in args


def test_a_non_vllm_distributed_backend_takes_a_single_connecting_port():
    manager = _manager()
    mi = _plain_instance()
    model = new_model(1, "mindie-model", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")

    manager._assign_ports(mi, model, BackendEnum.ASCEND_MINDIE)

    assert len(mi.ports) == 2
    assert mi.ports[0] == mi.port


def test_start_model_instance_persists_named_ports(tmp_path, monkeypatch):
    """The bands are allocated on the worker and read on the server (the
    router's peer config), so they persist the way `port`/`ports` do."""
    manager = _manager()
    manager._serve_log_dir = str(tmp_path)
    mi = _instance()
    model = _pd_model()
    manager._clientset.model_instances.get.return_value = mi
    monkeypatch.setattr(network, 'is_port_available', lambda *a, **kw: True)

    with (
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_start_container_log_persistence"),
        patch.object(manager, "_update_model_instance") as update,
        patch("gpustack.worker.serve_manager.multiprocessing.Process") as process,
    ):
        process.return_value.pid = 4242
        manager._start_model_instance(mi)

    patch_dict = update.call_args.kwargs
    assert patch_dict["named_ports"] == mi.named_ports
    assert patch_dict["named_ports"]["kv_side_channel"].base in patch_dict["ports"]


@pytest.mark.parametrize('backend', [BackendEnum.VLLM, 'vendor-vllm'])
def test_missing_vllm_pd_backend_can_retry_without_publishing_ports(
    tmp_path, monkeypatch, backend
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import ModelInstanceStateEnum

    manager = _manager()
    manager._serve_log_dir = str(tmp_path)
    mi = _instance(cards=2)
    mi.group_id = 'pd-with-live-backend'
    mi.state = ModelInstanceStateEnum.SCHEDULED
    model = _pd_model(backend=backend, backend_version='nightly', restart_on_error=True)
    definition = InferenceBackend.model_validate(
        {
            'backend_name': backend,
            'backend_family': BackendEnum.VLLM if backend != BackendEnum.VLLM else None,
            'version_configs': {
                'nightly': {'entrypoint': 'vllm serve --data-parallel-size=2'}
            },
        }
    )
    lookup = manager._inference_backend_manager.get_backend_by_name
    lookup.side_effect = [None, definition]
    manager._clientset.models.get.return_value = model
    manager._clientset.model_instances.get.return_value = mi
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kwargs: True)

    def apply_report(instance, **fields):
        for name, value in fields.items():
            setattr(instance, name, value)

    with (
        patch.object(
            manager, '_report_model_instance', side_effect=apply_report
        ) as report,
        patch.object(manager, '_start_container_log_persistence'),
        patch('gpustack.worker.serve_manager.multiprocessing.Process') as process,
    ):
        process.return_value.pid = 4242
        manager._start_model_instance(mi)

        process.assert_not_called()
        assert mi.id in manager._error_model_instances
        assert mi.id not in manager._assigned_ports
        assert mi.port is None and not mi.ports and not mi.named_ports
        assert mi.state == ModelInstanceStateEnum.ERROR
        assert str(backend) in mi.state_message and 'unavailable' in mi.state_message
        assert set(report.call_args.kwargs) == {'state', 'state_message'}

        manager._restart_error_model_instance(mi)
        assert mi.state == ModelInstanceStateEnum.SCHEDULED
        manager._start_model_instance(mi)

    assert lookup.call_count == 2
    assert process.call_args.kwargs['args'][6] is definition
    assert report.call_args.kwargs['named_ports']['kv_side_channel'].count == 2


@pytest.mark.parametrize('spans_workers', [False, True])
def test_independent_sglang_managed_start_publishes_component_ports(
    monkeypatch, tmp_path, spans_workers
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import ModelInstanceStateEnum
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    manager._serve_log_dir = str(tmp_path)
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='vendor-sglang',
        backend_version='nightly',
        backend_parameters=['--tp=2', '--attn-dp-size=2'],
        owner_principal_id=41,
    )
    mi = _instance(role=None, cards=1 if spans_workers else 2)
    mi.backend = model.backend
    mi.state = ModelInstanceStateEnum.SCHEDULED
    mi.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        workloads=[],
        subordinate_workers=(
            [
                ModelInstanceSubordinateWorker(
                    worker_id=2, worker_ip='127.0.0.2', gpu_indexes=[0]
                )
            ]
            if spans_workers
            else []
        ),
    )
    definition, next_definition = (
        InferenceBackend.model_validate(
            dict(
                backend_name=model.backend,
                backend_family=BackendEnum.SGLANG,
                version_configs={'nightly': {'image_name': image}},
            )
        )
        for image in ('vendor/sglang:nightly', 'vendor/sglang:updated')
    )
    manager._clientset.models.get.return_value = model
    lookup = manager._inference_backend_manager.get_backend_by_name
    lookup.side_effect = [definition, next_definition]
    coordinator = MagicMock()
    coordinator.availability.return_value = [
        SimpleNamespace(
            worker_id=worker_id,
            generation=uuid4(),
            claim_version=None,
            pending_cleanup=False,
            port_range=PORT_RANGE,
            unavailable_ports=[],
        )
        for worker_id in (1, 2)
    ]

    def reserve(instance_id, claim):
        manager._port_reservations.model_claims[instance_id] = (
            str(claim.token),
            set(claim.ports),
        )
        return SimpleNamespace(accepted=True)

    coordinator.reserve.side_effect = reserve
    manager._distributed_port_client = coordinator
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kw: True)
    with (
        patch.object(manager, '_report_model_instance') as report,
        patch.object(manager, '_start_container_log_persistence'),
        patch('gpustack.worker.serve_manager.multiprocessing.Pipe') as pipe,
        patch('gpustack.worker.serve_manager.multiprocessing.Process') as process,
    ):
        pipe.return_value = MagicMock(), MagicMock()
        manager._launch_model_instance(mi)

    assert report.call_count == 2, report.call_args_list
    published = report.call_args_list[0].kwargs
    assert published['named_ports'] == mi.named_ports
    assert published['ports'] == mi.ports
    assert published['port'] == mi.named_ports['_sglang_engine_api'].base
    assert mi.named_ports['_sglang_connecting'].count == 14
    assert len(model_instance_ports(mi, 1)) == 17
    args = process.call_args.kwargs['args']
    assert args[1] == BackendEnum.SGLANG
    assert args[6] is definition
    assert args[6].get_image_name('nightly') == ('vendor/sglang:nightly', 'nightly')
    assert args[7] is None
    lookup.assert_called_once_with(model.backend, 41)
    assert mi.backend == model.backend == 'vendor-sglang'
    if spans_workers:
        claim = coordinator.reserve.call_args.args[1]
        assert model_instance_ports(mi, 1) == model_instance_ports(mi, 2)
        assert set(claim.ports) == model_instance_ports(mi, 1)
    else:
        coordinator.reserve.assert_not_called()


def test_external_cross_worker_reservation_includes_all_pending_bands(monkeypatch):
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    mi = _instance(role=None, cards=4)
    mi.restart_count = 4
    mi.distributed_servers = DistributedServers(
        workloads=[],
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2, worker_ip='127.0.0.2', gpu_indexes=[0, 1, 2, 3]
            )
        ],
    )
    model = new_model(
        1,
        'moe',
        huggingface_repo_id='org/moe',
        backend=BackendEnum.VLLM,
        backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=4'],
    )
    coordinator = MagicMock()
    coordinator.availability.return_value = [
        SimpleNamespace(
            worker_id=w,
            generation=uuid4(),
            claim_version=None,
            pending_cleanup=False,
            port_range=PORT_RANGE,
            unavailable_ports=[40021] if w == 2 else [],
        )
        for w in (1, 2)
    ]

    def reserve(instance_id, claim):
        manager._port_reservations.model_claims[instance_id] = (
            str(claim.token),
            set(claim.ports),
        )
        return SimpleNamespace(accepted=True)

    coordinator.reserve.side_effect = reserve
    manager._distributed_port_client = coordinator
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kw: True)
    manager._assign_external_ports(mi, model)
    claim = coordinator.reserve.call_args.args[1]
    assert claim.restart_count == 4
    assert 40021 not in claim.ports
    assert (
        len(claim.ports) == 13
    )  # 2 APIs, 1 RPC, 10 DP master ports; ranks fit locally.
    assert "_vllm_external_store" not in (mi.named_ports or {})
    assert (
        model_instance_ports(mi, 1) == model_instance_ports(mi, 2) == set(claim.ports)
    )
    assert mi.distributed_servers.workloads == []
    # A restarted Worker recovers the explicit pending bands from persisted metadata.
    peer = _manager(worker_id=2)
    peer._assign_external_ports(mi.model_copy(deep=True), model)
    assert peer._assigned_ports[mi.id] == set(claim.ports)


@pytest.mark.parametrize('epoch', [None, 2, 3])
def test_managed_worker_port_claim_checks_instance_epoch(epoch):
    from fastapi import HTTPException
    from gpustack.routes.worker.port_reservations import reserve
    from gpustack.schemas.port_reservations import ModelPortClaim

    manager = _manager()
    mi = _instance(role=None, cards=2)
    mi.restart_count = 3
    mi.distributed_servers = DistributedServers(workloads=[])
    manager._clientset.model_instances.get.return_value = mi
    manager._port_reservations.reserve_model = MagicMock(
        return_value=SimpleNamespace(accepted=True)
    )
    claim = ModelPortClaim(
        token=uuid4(), restart_count=epoch, generations={1: uuid4()}, ports=[40000]
    )
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                serve_manager=manager, worker_ip_getter=lambda: '127.0.0.1'
            )
        )
    )
    if epoch == 3:
        assert reserve(mi.id, claim, request).accepted
    else:
        with pytest.raises(HTTPException) as error:
            reserve(mi.id, claim, request)
        assert error.value.status_code == 409
        manager._port_reservations.reserve_model.assert_not_called()


@pytest.mark.parametrize('supervisor', [None, 40000])
def test_multi_port_external_reserves_supervisor_separately_from_rank_apis(
    monkeypatch, supervisor
):
    manager = _manager()
    mi = _instance(role=None, cards=4)
    mi.distributed_servers = DistributedServers(workloads=[])
    params = ['-dpm', '--dp=2', '--tp=2']
    if supervisor is not None:
        params += [f'--data-parallel-supervisor-port={supervisor}']
    model = new_model(
        1,
        'moe',
        huggingface_repo_id='org/moe',
        backend=BackendEnum.VLLM,
        backend_parameters=params,
    )
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kwargs: True)
    manager._assign_external_ports(mi, model)
    bands = mi.named_ports
    port = bands['_vllm_multi_port_external_supervisor'].base
    assert port not in range(
        bands['_vllm_external_api'].base, bands['_vllm_external_api'].base + 2
    )
    assert port in manager._assigned_ports[mi.id]
    if supervisor is not None:
        assert port == supervisor


@pytest.mark.parametrize(
    'mode,band,width',
    [
        (PDModeEnum.VLLM_NIXL, 'kv_side_channel', 2),
        (PDModeEnum.VLLM_ASCEND_MOONCAKE, 'kv_port', 4),
    ],
)
def test_managed_pd_ports_reserve_every_rank_connector(mode, band, width):
    manager = _manager()
    mi = _instance(cards=4)
    mi.distributed_servers = DistributedServers(workloads=[])
    model = _pd_model(
        mode,
        backend=BackendEnum.VLLM,
        backend_parameters=[
            '--data-parallel-external-lb',
            '--dp=2',
            '--tp=2',
        ],
    )
    manager._assign_external_ports(mi, model)
    assert mi.named_ports[band].count == width
    reserved = {
        port
        for value in mi.named_ports.values()
        for port in range(value.base, value.base + value.count)
    }
    assert len(reserved) == sum(value.count for value in mi.named_ports.values())
    assert reserved == manager._assigned_ports[mi.id]


@pytest.mark.parametrize('managed', [True, False])
@pytest.mark.parametrize('attention', [False, True])
def test_sglang_component_ports_preserve_engine_and_connecting_layout(
    managed, attention
):
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=4']
        + (['--enable-dp-attention'] if attention else []),
    )
    mi = _instance(role=None, cards=4)
    mi.distributed_servers = DistributedServers(workloads=[] if managed else None)
    manager._select_ports(mi, model, BackendEnum.SGLANG, set(), PORT_RANGE)
    assert mi.port == mi.ports[0]
    if managed:
        assert mi.ports[1] == mi.named_ports['_sglang_connecting'].base
        assert mi.port == mi.named_ports['_sglang_engine_api'].base
        assert len(set(mi.ports)) == 4
        band = mi.named_ports['_sglang_connecting']
        assert band.count == (14 if attention else 1)
        expected = set(mi.ports) | set(range(band.base, band.base + band.count))
        assert model_instance_ports(mi, 1) == expected
        assert not {
            mi.port,
            mi.named_ports['_sglang_smg_api'].base,
            mi.named_ports['_sglang_smg_metrics'].base,
        } & set(range(band.base, band.base + band.count))
    else:
        assert '_sglang_smg_api' not in (mi.named_ports or {})


@pytest.mark.parametrize(
    'backend,parameters,counts,managed,busy,port_range',
    [
        ('vLLM', ['--dp=4', '--tp=1'], [4], False, [40004], '40000-40005'),
        (
            'vLLM',
            ['--dp=4', '--tp=2', '--distributed-executor-backend=mp'],
            [4, 4],
            False,
            [40010, 40015],
            '40000-40020',
        ),
        ('vendor-vllm', [], [1, 1], False, [40010, 40015], '40000-40020'),
        (
            'vendor-vllm',
            ['--distributed_executor_backend=ray', '--data_parallel_size=2'],
            [1, 1],
            False,
            [],
            '40000-40002',
        ),
        (
            'vendor-vllm',
            ['--data-parallel-external-lb', '--dp=2', '--tp=2'],
            [2, 2],
            True,
            [],
            '40000-40012',
        ),
        ('SGLang', ['--dp=4'], [4], True, [], '40000-40003'),
        ('SGLang', ['--dp=2', '--policy=cache_aware'], [2], True, [], '40000-40005'),
        (
            'SGLang',
            ['--tp=2', '--attn-dp-size=2', '--dp-rank-policy=least_tokens'],
            [2],
            True,
            [],
            '40000-40020',
        ),
        ('SGLang', ['--attn-dp-size=4', '--tp-size=4'], [4], True, [], '40000-40016'),
        (
            'SGLang',
            ['--dp=4', '--enable-dp-attention'],
            [2, 2],
            True,
            [],
            '40000-40016',
        ),
    ],
)
def test_admission_plan_matches_worker_allocation(
    backend, parameters, counts, managed, busy, port_range
):
    from gpustack.scheduler.port_budget import fits_port_layout, member_port_requests
    from gpustack.schemas.port_reservations import WorkerPortAvailability
    from gpustack.worker.port_reservations import model_instance_ports

    model = (
        _pd_model(backend=backend, backend_parameters=parameters)
        if backend == 'vLLM'
        else new_model(
            1,
            'sg',
            huggingface_repo_id='org/sg',
            backend=backend,
            backend_parameters=parameters,
        )
    )
    launcher = BackendEnum.VLLM if backend == 'vendor-vllm' else BackendEnum(backend)
    role = 'prefill' if backend == 'vLLM' else None
    mi = _instance(role=role, cards=counts[0])
    mi.distributed_servers = DistributedServers(
        workloads=[] if managed else None,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=index + 2, gpu_indexes=list(range(count))
            )
            for index, count in enumerate(counts[1:])
        ],
    )
    snapshots = [
        WorkerPortAvailability(
            worker_id=index + 1,
            generation=uuid4(),
            port_range=port_range,
            unavailable_ports=busy,
        )
        for index in range(len(counts))
    ]
    requests = member_port_requests(model, role, counts, backend_family=launcher)
    assert fits_port_layout(snapshots, requests)

    _manager(port_range)._select_ports(mi, model, launcher, set(busy), port_range)

    assert len(model_instance_ports(mi, 1)) == sum(count for count, _ in requests)
    if role == 'prefill' and len(counts) == 1:
        assert mi.named_ports['kv_side_channel'] == PortBand(base=40000, count=4)
        assert mi.port == 40005


@pytest.mark.parametrize(
    'parameters,width',
    [(['--dp-size=2'], 1), (['--tp-size=2', '--attn-dp-size=2'], 14)],
)
def test_native_sglang_router_shares_its_api_without_reducing_engine_ports(
    parameters, width
):
    from gpustack.worker.port_reservations import model_instance_ports

    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version='1.0.0',
        backend_parameters=parameters,
    )
    mi = _instance(role=None, cards=2)
    mi.distributed_servers = DistributedServers(workloads=[])
    _manager()._select_ports(
        mi, model, BackendEnum.SGLANG, set(), f'40000-{40001 + width}'
    )
    assert set(mi.named_ports) == {
        '_sglang_engine_api',
        '_sglang_connecting',
        '_sglang_smg_api',
    }
    assert mi.named_ports['_sglang_connecting'].count == width
    assert model_instance_ports(mi, 1) == set(range(40000, 40002 + width))


@pytest.mark.parametrize(
    'options,rank_count,internal',
    [
        (['--dp-size=2'], 2, 1),
        (['--tp-size=2', '--attn-dp-size=2'], 2, 14),
        (['--data-parallel-size=4'], 4, 1),
    ],
)
@pytest.mark.parametrize(
    'policy', [[], ['--policy=cache_aware'], ['--policy=session_aware']]
)
def test_sglang_load_feed_reserves_distinct_per_rank_bands(
    options, rank_count, internal, policy
):
    from gpustack.utils.sglang_port_layout import sglang_port_layout_for_instance
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version='1.0.0',
        backend_parameters=[*options, *policy, '--dp-rank-policy=least_tokens'],
    )
    unavailable = set()
    for instance_id in (1, 2):
        mi = _instance(instance_id, role=None, cards=rank_count)
        mi.distributed_servers = DistributedServers(workloads=[])
        manager._select_ports(
            mi, model, BackendEnum.SGLANG, set(unavailable), PORT_RANGE
        )
        reserved = model_instance_ports(mi, 1)
        assert len(reserved) == 2 + internal + 2 * rank_count
        assert not reserved & unavailable
        unavailable.update(reserved)
        kv = mi.named_ports['_sglang_kv_events']
        load = mi.named_ports['_sglang_load']
        assert kv.count == load.count == rank_count
        layout = sglang_port_layout_for_instance(model, mi)
        layout.validate_runtime_port_demand(mi, options)
        binding = layout.bind(mi, mi.worker_ip)
        assert set(binding.declared_ports) == reserved - {
            mi.named_ports['_sglang_smg_api'].base
        }
        args = layout.publisher_arguments(mi)
        assert args[0] == '--kv-events-config'
        assert f'tcp://127.0.0.1:{kv.base}' in args[1]
        assert args[2:] == ['--load-publish-endpoint', f'tcp://*:{load.base}']


def test_sglang_partial_load_range_never_publishes_an_allocation():
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version='1.0.0',
        backend_parameters=['--dp=2', '--dp-rank-policy=least_tokens'],
    )
    mi = _instance(role=None, cards=2)
    mi.distributed_servers = DistributedServers(workloads=[])
    with pytest.raises(network.PortRangeExhaustedError):
        _manager()._select_ports(mi, model, BackendEnum.SGLANG, set(), '40000-40005')
    assert mi.port is None and not mi.ports and not mi.named_ports


def test_managed_sglang_exhaustion_does_not_publish_partial_allocation():
    manager = _manager(port_range='40000-40002')
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=4'],
    )
    mi = _instance(role=None, cards=4)
    mi.distributed_servers = DistributedServers(workloads=[])
    with pytest.raises(network.PortRangeExhaustedError):
        manager._select_ports(mi, model, BackendEnum.SGLANG, set(), '40000-40002')
    assert mi.port is None and not mi.ports and not mi.named_ports


@pytest.mark.parametrize('managed', [True, False])
def test_pooled_accelerator_claim_allocates_ports_before_device_read_back(managed):
    from gpustack.schemas.models import ComputedResourceClaim

    parameters = ['--data-parallel-external-lb', '--dp=2'] if managed else []
    model = _pd_model(
        mode=PDModeEnum.VLLM_ASCEND_MOONCAKE,
        backend=BackendEnum.VLLM,
        backend_parameters=parameters,
    )
    mi = _instance()
    mi.computed_resource_claim = ComputedResourceClaim(vram={0: 1024, 1: 1024})
    if managed:
        mi.distributed_servers = DistributedServers(workloads=[])

    _manager()._select_ports(mi, model, BackendEnum.VLLM, set(), PORT_RANGE)

    assert mi.named_ports['kv_port'].count == 2
    if managed:
        assert mi.named_ports['_vllm_external_api'].count == 2


@pytest.mark.parametrize('registered', [True, False])
def test_sglang_starting_and_unknown_components_keep_all_reserved_ports(registered):
    from gpustack.schemas.models import ModelInstanceWorkload
    from gpustack.worker.port_reservations import model_instance_ports

    mi = _instance(role=None, cards=4)
    mi.state = 'starting'
    mi.port = 40000
    mi.ports = [40000, 40001, 40002, 40003]
    mi.named_ports = {
        name: PortBand(base=port)
        for name, port in zip(
            (
                '_sglang_engine_api',
                '_sglang_connecting',
                '_sglang_smg_api',
                '_sglang_smg_metrics',
            ),
            mi.ports,
        )
    }
    mi.distributed_servers = DistributedServers(workloads=[])
    if registered:
        mi.distributed_servers.workloads = [
            ModelInstanceWorkload(
                name='engine',
                worker_id=1,
                state='unknown',
                component={'kind': 'sglang_engine', 'api_port': 40000, 'dp_size': 4},
            ),
            ModelInstanceWorkload(
                name='smg',
                worker_id=1,
                state='unknown',
                component={
                    'kind': 'sglang_smg',
                    'api_port': 40002,
                    'metrics_port': 40003,
                },
            ),
        ]
        mi.distributed_servers.orchestration_mode = "managed"
    assert model_instance_ports(mi, 1) == set(mi.ports)


def test_parallel_sglang_dpa_allocations_do_not_share_internal_sockets():
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=2', '--enable-dp-attention'],
    )
    unavailable = set()
    rows = []
    for index in (1, 2):
        mi = _instance(role=None, cards=2)
        mi.id = index
        mi.distributed_servers = DistributedServers(workloads=[])
        manager._select_ports(mi, model, BackendEnum.SGLANG, unavailable, '40000-40063')
        rows.append(mi)
    assert not model_instance_ports(rows[0], 1) & model_instance_ports(rows[1], 1)
    for mi in rows:
        band = mi.named_ports['_sglang_connecting']
        assert set(range(band.base, band.base + 14)) <= model_instance_ports(mi, 1)


def test_four_sglang_nsa_cp_replicas_reserve_disjoint_internal_ports():
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.utils.command import find_parameter
    from gpustack.utils.model_instance_workers import (
        sglang_parallelism,
        sglang_smg_mode,
    )
    from gpustack.utils.sglang_port_layout import sglang_port_layout_for_instance
    from gpustack.worker.port_reservations import model_instance_ports

    model = new_model(
        1,
        'sg-cp',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_parameters=[
            '--tp-size=4',
            '--attn-cp-size 4',
            '--enable-nsa-prefill-context-parallel',
        ],
    )
    assert sglang_parallelism(model.backend_parameters)[:2] == (1, 1)
    assert not sglang_smg_mode(model)
    manager, unavailable, reserved = _manager(), set(), set()
    for index in range(4):
        mi = _instance(index + 1, role=None, cards=4)
        mi.gpu_indexes = list(range(index * 4, index * 4 + 4))
        manager._select_ports(mi, model, BackendEnum.SGLANG, unavailable, PORT_RANGE)
        band = (mi.named_ports or {}).get('_sglang_connecting')
        assert band is not None and band.count == 14
        ports = model_instance_ports(mi, 1)
        assert len(ports) == member_port_demand(model, None, 4, [4]) == 15
        assert not ports & reserved
        reserved.update(ports)
        args = (
            sglang_port_layout_for_instance(model, mi).bind(mi, mi.worker_ip).arguments
        )
        assert find_parameter(args, ['dist-init-addr']) == f'127.0.0.1:{band.base}'
        assert find_parameter(args, ['nccl-port']) == str(band.base + 7)


@pytest.mark.parametrize('cross_worker', [False, True])
@pytest.mark.parametrize(
    'cp_options',
    [
        '--enable-dsa-prefill-context-parallel --dsa-prefill-cp-mode=in-seq-split',
        '--enable-prefill-context-parallel',
        '--enable-prefill-cp --cp-strategy=zigzag',
    ],
)
def test_sglang_pd_prefill_implicit_dpa_reserves_disjoint_ports(
    cross_worker, cp_options
):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.utils.command import find_parameter
    from gpustack.utils.sglang_port_layout import sglang_port_layout_for_instance
    from gpustack.worker.port_reservations import model_instance_ports

    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_version='0.5.18',
        backend_parameters=['--tp-size=4', '--dp-size=2', cp_options],
    )
    manager, unavailable, reserved = _manager(), set(), set()
    counts = [2, 2] if cross_worker else [4]
    for index in range(2):
        mi = _instance(index + 1, cards=counts[0])
        mi.gpu_indexes = list(range(index * counts[0], (index + 1) * counts[0]))
        if cross_worker:
            mi.distributed_servers = DistributedServers(
                subordinate_workers=[
                    ModelInstanceSubordinateWorker(
                        worker_id=2, worker_ip='127.0.0.2', gpu_indexes=mi.gpu_indexes
                    )
                ]
            )
        manager._select_ports(mi, model, BackendEnum.SGLANG, unavailable, PORT_RANGE)
        band = (mi.named_ports or {}).get('_sglang_connecting')
        assert band is not None and band.count == 14
        ports = model_instance_ports(mi, 1)
        assert len(ports) == member_port_demand(model, 'prefill', counts[0], counts)
        internal = set(range(band.base, band.base + band.count))
        assert internal <= ports
        assert not ports & reserved
        reserved.update(ports)
        assert mi.named_ports['bootstrap'].base not in internal
        args = sglang_port_layout_for_instance(model, mi).bind(mi, mi.worker_ip)
        assert find_parameter(args.arguments, ['nccl-port']) == str(band.base + 7)
        if cross_worker:
            assert internal <= model_instance_ports(mi, 2)


def test_sglang_dpa_requires_the_complete_internal_band_before_publishing():
    manager = _manager(port_range='40000-40015')
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=2', '--enable-dp-attention'],
    )
    mi = _instance(role=None, cards=2)
    mi.distributed_servers = DistributedServers(workloads=[])
    with pytest.raises(network.PortRangeExhaustedError):
        manager._select_ports(mi, model, BackendEnum.SGLANG, set(), '40000-40015')
    assert mi.port is None and not mi.ports and not mi.named_ports


@pytest.mark.parametrize('role', ['prefill', 'decode'])
@pytest.mark.parametrize('cross_worker', [False, True])
@pytest.mark.parametrize('attention', [False, True])
def test_sglang_pd_internal_ports_are_named_reserved_and_declared(
    role, cross_worker, attention
):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.utils.command import find_parameter
    from gpustack.worker.backends.sglang import SGLangServer
    from gpustack.worker.port_reservations import model_instance_ports

    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=['--tp=8']
        + (['--dp=8', '--ep=8', '--enable-dp-attention'] if attention else []),
    )
    mi = _instance(role=role, cards=4 if cross_worker else 8)
    mi.distributed_servers = DistributedServers(
        subordinate_workers=(
            [
                ModelInstanceSubordinateWorker(
                    worker_id=2, worker_ip='127.0.0.2', gpu_indexes=list(range(4))
                )
            ]
            if cross_worker
            else []
        )
    )
    manager = _manager()
    manager._select_ports(mi, model, BackendEnum.SGLANG, set(), PORT_RANGE)
    backend = SGLangServer.__new__(SGLangServer)
    backend._model, backend._model_instance = model, mi
    backend._worker = SimpleNamespace(id=1, ip=mi.worker_ip)
    counts = [4, 4] if cross_worker else [8]
    reserved = model_instance_ports(mi, 1)
    assert len(reserved) == member_port_demand(model, role, counts[0], counts)
    if not (attention or cross_worker):
        assert '_sglang_connecting' not in (mi.named_ports or {})
        return
    band = mi.named_ports['_sglang_connecting']
    assert band.count == (14 if attention else 1)
    internal = set(range(band.base, band.base + band.count))
    assert internal <= reserved
    assert mi.port not in internal
    if role == 'prefill':
        assert mi.named_ports['bootstrap'].base not in internal
    args = backend._port_bindings(True).arguments
    host = mi.worker_ip if cross_worker else '127.0.0.1'
    assert find_parameter(args, ['dist-init-addr']) == f'{host}:{band.base}'
    assert internal <= {port.internal for port in backend._get_configured_ports()}
    if attention:
        assert find_parameter(args, ['nccl-port']) == str(band.base + 7)
    if cross_worker:
        backend._worker = SimpleNamespace(id=2, ip='127.0.0.2')
        follower = backend._port_bindings(False).arguments
        assert (
            find_parameter(follower, ['dist-init-addr'])
            == f'{mi.worker_ip}:{band.base}'
        )
        assert find_parameter(follower, ['node-rank']) == '1'
        assert internal <= model_instance_ports(mi, 2)


def test_sglang_distributed_pd_dpa_reservations_survive_restart_on_every_worker():
    from gpustack.worker.port_reservations import model_instance_ports

    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=['--tp=8', '--dp=8', '--ep=8', '--enable-dp-attention'],
    )
    taken, instances = set(), []
    for number, role in enumerate(('prefill', 'decode'), 1):
        mi = _instance(number, role, cards=4)
        mi.distributed_servers = DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=list(range(4)))
            ]
        )
        _manager()._select_ports(mi, model, BackendEnum.SGLANG, taken, PORT_RANGE)
        instances.append(mi)
    for worker_id in (1, 2):
        restarted = _manager(worker_id=worker_id)
        for mi in instances:
            restarted._assign_ports(mi, model, BackendEnum.SGLANG)
            band = mi.named_ports['_sglang_connecting']
            assert (
                set(range(band.base, band.base + 14))
                <= restarted._assigned_ports[mi.id]
            )
        assert not model_instance_ports(instances[0], worker_id) & model_instance_ports(
            instances[1], worker_id
        )


def _sglang_kv_events_model(mode, parameters):
    """A frozen two-rank Prefill plan, independent of the live recipe defaults."""
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd.recipe_features import apply_pd_recipe_features

    recipe = next(
        item
        for item in load_pd_mode_catalog().recipes[mode.value]
        if item.router == 'sgl-router' and item.topology == 'pd'
    )
    model = _pd_model(
        mode,
        backend='SGLang',
        owner_principal_id=1,
        roles=[
            RoleSpec(name='prefill', backend_parameters=parameters),
            RoleSpec(name='decode'),
        ],
    )
    model._frozen_pd_mode = apply_pd_recipe_features(recipe, ['kv_event_routing'])
    ports = model._frozen_pd_mode.role('prefill').ports
    next(b for b in ports if b.name == 'kv_events').count = 2
    return model


@pytest.mark.parametrize('mode', [PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.SGLANG_NIXL])
@pytest.mark.parametrize('option', ['--dp-size=2', '--attn-dp-size=2'])
def test_sglang_kv_events_reserves_disjoint_bands_per_prefill(mode, option):
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.worker.pd_injection import render_pd_injection
    from gpustack.worker.port_reservations import model_instance_ports

    model = _sglang_kv_events_model(mode, [option])
    role = role_effective_model(model, 'prefill')
    manager = _manager()
    busy = set()
    for index in (1, 2):
        mi = _instance(index, cards=2)
        manager._select_ports(mi, role, BackendEnum.SGLANG, busy.copy(), PORT_RANGE)
        band = mi.named_ports['kv_events']
        assert band.count == 2
        publishers = {band.base, band.base + 1}
        assert publishers <= set(mi.ports)
        assert publishers.isdisjoint({mi.port, mi.named_ports['bootstrap'].base})
        allocated = model_instance_ports(mi, 1)
        assert not busy.intersection(allocated)
        assert len(allocated) == member_port_demand(role, 'prefill', 2)
        busy.update(allocated)
        injection = render_pd_injection(
            model, mi, {'worker_ip': mi.worker_ip, 'net_device': 'eth0'}
        )
        assert (
            f'tcp://*:{band.base}'
            in injection.args[injection.args.index('--kv-events-config') + 1]
        )

    mi = _instance(3, cards=2)
    with pytest.raises(network.PortRangeExhaustedError):
        manager._select_ports(mi, role, BackendEnum.SGLANG, set(), '40000-40002')
    assert mi.port is None and not mi.named_ports


@pytest.mark.parametrize(
    'parameters,allowed',
    [(['--tp=4'], False), (['--tp=2', '--pp-size=2'], True), ([], True)],
)
def test_sglang_kv_events_checks_candidate_nodes(parameters, allowed):
    from gpustack.scheduler.port_budget import member_port_requests

    model = _sglang_kv_events_model(
        PDModeEnum.SGLANG_MOONCAKE, [*parameters, '--attn-dp-size=2']
    )
    role = role_effective_model(model, 'prefill')
    assert member_port_requests(role, 'prefill', [4])
    if allowed:
        assert (2, None) in member_port_requests(role, 'prefill', [2, 2])
    else:
        with pytest.raises(ValueError, match='KV Events.*head node'):
            member_port_requests(role, 'prefill', [2, 2])


def test_sglang_pd_dpa_fragmentation_does_not_publish_partial_ports():
    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=['--tp=8', '--dp=8', '--enable-dp-attention'],
    )
    mi = _instance(cards=8)
    with pytest.raises(network.PortRangeExhaustedError):
        _manager()._select_ports(
            mi, model, BackendEnum.SGLANG, set(range(40006, 40064, 7)), PORT_RANGE
        )
    assert mi.port is None and not mi.ports and not mi.named_ports


@pytest.mark.parametrize(
    'mode', ['native', 'complete_dpa', 'old_dpa', 'non_dpa', 'router']
)
def test_single_node_sglang_reuses_published_allocations(mode):
    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=['--tp=2', '--dp=2']
        + (['--enable-dp-attention'] if mode != 'non_dpa' else []),
    )
    if mode == 'native':
        model.disaggregation = None
    mi = _instance(role=None if mode == 'native' else 'prefill', cards=2)
    mi.port, mi.ports = 40000, [40000, 40001]
    if mode == 'complete_dpa':
        mi.named_ports = {'_sglang_connecting': PortBand(base=40001, count=14)}
    elif mode == 'router':
        mi.role = 'router'
        mi.named_ports = {'prometheus': PortBand(base=40001)}
    before = mi.model_dump()
    manager = _manager()

    manager._assign_ports(mi, model, BackendEnum.SGLANG)

    assert mi.model_dump() == before
    assert mi.id in manager._assigned_ports


def test_sglang_pd_router_does_not_reserve_engine_dpa_ports():
    from gpustack.scheduler.port_budget import member_port_demand
    from gpustack.worker.port_reservations import model_instance_ports

    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=['--tp=8', '--dp=8', '--enable-dp-attention'],
        roles=[RoleSpec(name='router')],
    )
    mi = _instance(role='router')
    _manager()._select_ports(mi, model, BackendEnum.SGLANG, set(), PORT_RANGE)
    assert member_port_demand(model, 'router', 0) == 2
    assert len(model_instance_ports(mi, 1)) == 2
    assert set(mi.named_ports) == {'prometheus'}


@pytest.mark.parametrize('ranks', [2, 8, 16])
@pytest.mark.parametrize('rust_env', ['1', 'true', 'yes', 'y'])
def test_sglang_rust_dpa_reserves_rank_slots_before_nccl(ranks, rust_env):
    from gpustack.utils.command import find_parameter
    from gpustack.worker.backends.sglang import SGLangServer
    from gpustack.worker.port_reservations import model_instance_ports

    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_parameters=[f'--tp={ranks}', f'--dp={ranks}', '--enable-dp-attention'],
        env={'SGLANG_RUST_SERVER': rust_env},
    )
    mi = _instance(cards=ranks)
    _manager()._select_ports(mi, model, BackendEnum.SGLANG, set(), PORT_RANGE)
    band = mi.named_ports['_sglang_connecting']
    backend = SGLangServer.__new__(SGLangServer)
    backend._model, backend._model_instance = model, mi
    backend._worker = SimpleNamespace(id=1, ip=mi.worker_ip)
    args = backend._port_bindings(True).arguments
    nccl = int(find_parameter(args, ['nccl-port']))
    rank_ports = set(range(band.base + 7, band.base + 7 + ranks))
    assert nccl == band.base + 7 + ranks
    assert nccl not in rank_ports
    assert rank_ports | {nccl, band.base + 13} <= model_instance_ports(mi, 1)
    assert band.count == max(14, 8 + ranks)


@pytest.mark.parametrize('cross_worker', [False, True])
@pytest.mark.parametrize('backend', [BackendEnum.VLLM, 'vendor-vllm'])
def test_hybrid_ports_match_shared_api_and_cross_worker_budget(
    monkeypatch, cross_worker, backend
):
    from gpustack.worker.port_reservations import model_instance_ports

    manager = _manager()
    mi = _instance(role=None, cards=4)
    mi.distributed_servers = DistributedServers(workloads=[])
    parameters = ['--data-parallel-hybrid-lb', '--dp=2', '--tp=2']
    if cross_worker:
        mi.distributed_servers.subordinate_workers = [
            ModelInstanceSubordinateWorker(
                worker_id=2, worker_ip='127.0.0.2', gpu_indexes=[0, 1, 2, 3]
            )
        ]
        parameters = ['--data-parallel-hybrid-lb', '--dp=1', '--tp=8']
    model = new_model(
        1,
        'hybrid',
        huggingface_repo_id='org/moe',
        backend=backend,
        backend_parameters=parameters,
    )
    monkeypatch.setattr(network, 'is_port_available', lambda *args, **kwargs: True)
    manager._select_external_ports(mi, model, set(), PORT_RANGE)
    assert mi.named_ports['_vllm_external_api'].count == 1
    assert mi.named_ports['_vllm_external_rpc'].count == 1
    assert ('_vllm_mp_connecting' in mi.named_ports) == cross_worker
    assert ('_vllm_external_store' in mi.named_ports) == cross_worker
    assert len(model_instance_ports(mi, 1)) == (13 if cross_worker else 2)
    assert manager._managed_launcher_available(
        mi, model, backend_family=BackendEnum.VLLM
    )


def _terminating_k8s_workload(name: str, ports: list[int]):
    return SimpleNamespace(
        name=name,
        labels={},
        _k_pod=SimpleNamespace(
            metadata=SimpleNamespace(
                name=name,
                deletion_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            status=SimpleNamespace(phase="Pending"),
            spec=SimpleNamespace(
                host_network=True,
                containers=[
                    SimpleNamespace(
                        ports=[
                            SimpleNamespace(host_port=port, container_port=port)
                            for port in ports
                        ]
                    )
                ],
                init_containers=[],
            ),
        ),
    )


def test_assign_ports_skips_host_ports_held_by_terminating_k8s_pods(monkeypatch):
    manager = _manager(port_range="40000-40010")
    model = new_model(1, "qwen", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    mi = _instance(instance_id=2, role=None, cards=1)
    monkeypatch.setattr(
        "gpustack.worker.port_reservations.KubernetesDeployer.is_supported",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations._list_kubernetes_workloads",
        lambda: [
            _terminating_k8s_workload("old-pod-1", [40000, 40001]),
            _terminating_k8s_workload("old-pod-2", [40002, 40003]),
        ],
    )

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.port == 40004
    assert mi.ports == [40004]


def test_assign_ports_waits_when_terminating_k8s_pod_exhausts_range(monkeypatch):
    manager = _manager(port_range="40000-40000")
    model = new_model(1, "qwen", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    mi = _instance(instance_id=2, role=None, cards=1)
    snapshots = iter([[_terminating_k8s_workload("old-pod-1", [40000])], []])
    monkeypatch.setattr(
        "gpustack.worker.port_reservations.KubernetesDeployer.is_supported",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "gpustack.worker.port_reservations._list_kubernetes_workloads",
        lambda: next(snapshots),
    )
    monkeypatch.setattr("gpustack.worker.serve_manager.time.sleep", lambda _: None)

    manager._assign_ports(mi, model, BackendEnum.VLLM)

    assert mi.port == 40000
    manager._clientset.model_instances.get.assert_called_once_with(
        id=2, use_cache=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['entrypoint', 'version', 'model', 'role', 'bound'])
@pytest.mark.parametrize(
    'options,rust,count',
    [
        ('--attn-dp-size=8', True, 16),
        ('--attention-data-parallel-size=2', False, 14),
        ('--dp=2 --enable-dp-attention', False, 14),
        ('--dp=2 --enable-prefill-cp', False, 14),
        ('--enable-nsa-prefill-context-parallel', False, 14),
    ],
)
async def test_sglang_pd_command_ports_match_placement_and_launch(
    monkeypatch, source, options, rust, count
):
    from unittest.mock import AsyncMock

    from gpustack.scheduler import evaluator, scheduler
    from gpustack.scheduler.port_budget import member_port_requests
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from gpustack.utils.command import find_last_int_parameter
    from gpustack.worker.port_reservations import model_instance_ports
    from tests.worker.backends.test_backend import _sglang_command_contract_backend

    version = '0.5.23'
    role = RoleSpec(name='prefill')
    if source in ('role', 'bound'):
        role.run_command = options
    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        backend_version=version,
        owner_principal_id=17,
        env={'SGLANG_RUST_SERVER': '1' if rust else '0'},
        run_command=options if source == 'model' else None,
        roles=[role, RoleSpec(name='decode')],
    )
    if source == 'bound':
        model._frozen_pd_mode = get_pd_mode('sglang-mooncake')
        model._frozen_pd_entrypoints = {'prefill': ['sglang', 'serve']}
    definition = InferenceBackend(
        backend_name='SGLang',
        is_built_in=True,
        version_configs=VersionConfigDict(
            root={
                version: {
                    'entrypoint': (
                        f'sglang serve {options}' if source == 'entrypoint' else None
                    ),
                    'run_command': options if source == 'version' else '--tp=8',
                }
            }
        ),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, 'load_backend_definition', lookup)
    effective = role_effective_model(model, 'prefill')
    launch, selector, _, errors = await scheduler._placement_models(
        AsyncMock(), effective, BackendEnum.SGLANG, 'prefill'
    )
    assert not errors
    for projected in (launch, selector):
        assert (count, None) in member_port_requests(projected, 'prefill', [8])

    manager = _manager()
    manager._get_model = lambda _: effective
    backend_lookup = manager._inference_backend_manager.get_backend_by_name
    backend_lookup.return_value = definition
    mi = _instance(cards=8)
    if source == 'version':
        # The allocator can also receive a role before the launch lookup.
        manager._select_ports(mi, effective, BackendEnum.SGLANG, set(), PORT_RANGE)
    else:
        allocation, definition = manager._get_launch_model(mi)
        manager._assign_local_ports(mi, allocation, BackendEnum.SGLANG, set())
    if source == 'bound':
        lookup.assert_not_awaited()
        backend_lookup.assert_not_called()
    else:
        backend_lookup.assert_called_once_with('SGLang', 17)
    band = mi.named_ports['_sglang_connecting']
    assert band.count == count
    assert set(range(band.base, band.base + count)) <= model_instance_ports(mi, 1)
    backend = _sglang_command_contract_backend(None)
    backend._model_spec, backend._model = model, effective
    backend._model_instance = mi
    backend._worker = SimpleNamespace(id=1, ip=mi.worker_ip)
    backend.inference_backend = definition
    backend._pd_injection = lambda **kwargs: None
    backend._pd_template_variables = dict
    entry = backend._get_configured_entrypoint(['sglang', 'serve'])
    args, _ = backend._build_command_args(mi.port, False, True, entry)
    offset = 15 if rust else 7
    for argv in (args, backend._port_bindings().arguments):
        assert (
            find_last_int_parameter(argv, ['nccl-port'], tokenized=True)
            == band.base + offset
        )
    layout = backend._port_layout()
    layout.validate_runtime_port_demand(mi, [*entry, *args])
    band.count -= 1
    with pytest.raises(ValueError, match=f'{count} ports'):
        layout.validate_runtime_port_demand(mi, [*entry, *args])


def test_sglang_pd_port_selection_reuses_missing_launch_definition():
    manager = _manager()
    model = _pd_model(
        PDModeEnum.SGLANG_MOONCAKE,
        backend='SGLang',
        owner_principal_id=17,
        run_command='--attn-dp-size=2',
    )
    manager._get_model = lambda _: model
    lookup = manager._inference_backend_manager.get_backend_by_name
    lookup.return_value = None
    mi = _instance(cards=2)
    launch, definition = manager._get_launch_model(mi)
    assert definition is None
    manager._select_ports(mi, launch, BackendEnum.SGLANG, set(), PORT_RANGE)
    lookup.assert_called_once_with('SGLang', 17)
    assert mi.named_ports['_sglang_connecting'].count == 14
    assert model._sglang_pd_launch is None


@pytest.mark.parametrize('source', ['entrypoint', 'command'])
def test_sglang_kv_events_checks_declared_weight_layout_in_command(source):
    from gpustack.scheduler.port_budget import member_port_requests

    model = _sglang_kv_events_model(PDModeEnum.SGLANG_MOONCAKE, ['--attn-dp-size=2'])
    role = role_effective_model(model, 'prefill')
    if source == 'entrypoint':
        role._frozen_pd_entrypoints = {'prefill': ['sglang', 'serve', '--tp-size=4']}
    else:
        role.run_command = '--tp-size=4'
    with pytest.raises(ValueError, match='KV Events.*head node'):
        member_port_requests(role, 'prefill', [2, 2])
    role.backend_parameters.append('--pp-size=2')
    assert (14, None) in member_port_requests(role, 'prefill', [2, 2])


def test_sglang_kv_events_checks_cp_and_rank_overrides_in_launch_order():
    from gpustack.utils.sglang_port_layout import sglang_port_layout

    model = _sglang_kv_events_model(PDModeEnum.SGLANG_MOONCAKE, ['--dp=2'])
    role = role_effective_model(model, 'prefill')
    role._frozen_pd_entrypoints = {'prefill': ['sglang', 'serve', '--dp-size=8']}
    role.run_command = '--enable-prefill-cp'
    layout = sglang_port_layout(role, 'prefill', [2])
    assert layout.kv_events and layout.ranks == 2 and layout.internal_count == 14
    role.backend_parameters = ['--data-parallel-size=1']
    layout = sglang_port_layout(role, 'prefill', [1])
    assert layout.ranks == 1 and not layout.internal_count
