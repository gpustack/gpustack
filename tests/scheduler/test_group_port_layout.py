"""Group placement prices ports where the Worker will actually allocate them.

A group that observes Worker ports does not place a member on a Worker whose
ports it could not read, and the band search for a later role starts from the
concrete ports the earlier roles of the same solve were given.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import group_capacity, port_budget
from gpustack.scheduler.group_capacity import GroupCapacity
from gpustack.scheduler.offer_slot import OfferSlot
from gpustack.schemas.models import BackendEnum
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.utils.model_ports import port_accelerator_counts


def _model():
    return SimpleNamespace(
        roles=[],
        backend=BackendEnum.VLLM,
        disaggregation=SimpleNamespace(mode="vllm-ascend-mooncake"),
        backend_parameters=[],
        backend_version=None,
        image_name=None,
        categories=[],
    )


def _snapshot(worker_id=1, port_range="40000-40063", busy=()):
    return WorkerPortAvailability(
        worker_id=worker_id,
        generation=uuid4(),
        port_range=port_range,
        unavailable_ports=list(busy),
    )


def _capacity(port_snapshots=None):
    model = _model()
    cap = GroupCapacity(
        SimpleNamespace(service_port_range="40000-40063"),
        model,
        [],
        [],
        resource_view=ResourceView([]),
        port_snapshots=port_snapshots,
    )
    for role in ("prefill", "decode"):
        cap._projected[role] = SimpleNamespace(model=model)
    return cap


def _candidate(worker_id=1, subordinates=()):
    return SimpleNamespace(
        worker=SimpleNamespace(id=worker_id),
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=None,
        subordinate_workers=[
            SimpleNamespace(worker_id=w, gpu_indexes=[0]) for w in subordinates
        ],
    )


@pytest.fixture
def four_port_band(monkeypatch):
    monkeypatch.setattr(
        port_budget, "member_port_requests", lambda *a, **_kw: [(4, None)]
    )


def test_a_spanned_worker_without_a_port_snapshot_takes_no_member(four_port_band):
    cap = _capacity({1: _snapshot()})

    allowed = cap._within_port_budget(
        "prefill", 1, SimpleNamespace(slots=1), 1, gpu_per_node=[1, 1], span=[1, 2]
    )

    assert allowed == 0
    assert any("[1, 2]" in note for note in cap.notes_for("prefill"))


def test_a_single_worker_without_a_port_snapshot_takes_no_member(four_port_band):
    assert (
        _capacity({})._within_port_budget("prefill", 1, SimpleNamespace(slots=2), 1)
        == 0
    )


def test_without_port_observation_the_configured_range_stands_in(four_port_band):
    assert (
        _capacity(None)._within_port_budget("prefill", 1, SimpleNamespace(slots=2), 1)
        == 2
    )


def test_the_final_layout_check_rejects_an_unobserved_worker(four_port_band):
    cap = _capacity({1: _snapshot()})

    error = cap.check_port_layout([("prefill", _candidate(1, [2]))])

    assert error and "[1, 2]" in error


def test_a_later_role_searches_around_the_ports_earlier_roles_took(four_port_band):
    # Ten ports with 40006 busy: prefill takes 40000-40003, which leaves nine
    # free by count but no run of four.
    cap = _capacity({1: _snapshot(port_range="40000-40009", busy=[40006])})
    cap._offers[("prefill", 1)] = [_candidate()]
    committed = [SimpleNamespace(worker_id=1, role="prefill")]
    cap._committed_ports = cap._committed_port_demand(committed)
    cap._committed_layout = cap._committed_port_layout(committed)

    assert cap._committed_layout == {1: set(range(40000, 40004))}
    assert cap._within_port_budget("decode", 1, SimpleNamespace(slots=1), 1) == 0
    assert cap.check_port_layout([("prefill", _candidate()), ("decode", _candidate())])


@pytest.mark.asyncio
async def test_every_spanning_combination_on_one_primary_is_kept(monkeypatch):
    cap = _capacity(None)
    cap._projected["prefill"].model.distributed_inference_across_workers = True
    workers = {
        worker_id: SimpleNamespace(
            id=worker_id, status=SimpleNamespace(memory=SimpleNamespace(total=1))
        )
        for worker_id in (1, 2, 3)
    }
    candidates = [_candidate(1, [2]), _candidate(1, [3])]
    monkeypatch.setattr(group_capacity, "role_takes_no_accelerator", lambda *a: False)
    monkeypatch.setattr(
        group_capacity,
        "count_offer_slots",
        AsyncMock(
            return_value=OfferSlot(
                worker_id=candidates[0].worker.id, slots=2, placements=candidates
            )
        ),
    )

    out = await cap._spanning("prefill", list(workers), workers, [], 2, {})

    assert out[1] == 2
    assert cap._offers[("prefill", 1)] == candidates
    assert cap.spans_for("prefill", 1) == [1, 2, 3]
    translated = cap._translate([SimpleNamespace(worker_id=1, role="prefill")] * 2)
    assert [
        t.distributed_servers.subordinate_workers[0].worker_id for t in translated
    ] == [2, 3]


@pytest.mark.parametrize("indexes", [[], None])
def test_unset_gpu_indexes_count_the_claimed_devices(indexes):
    member = SimpleNamespace(
        gpu_indexes=indexes,
        computed_resource_claim=SimpleNamespace(vram={0: 1, 1: 1}),
    )

    assert port_accelerator_counts(member) == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_spanning_primary_capacity_is_order_independent(
    four_port_band, reverse, monkeypatch
):
    cap = _capacity(
        {
            1: _snapshot(1, port_range="40000-40007"),
            2: _snapshot(
                2, port_range="40000-40007", busy=[40000, 40001, 40002, 40003]
            ),
            3: _snapshot(3, port_range="40000-40007"),
        }
    )
    cap._projected["prefill"].model.distributed_inference_across_workers = True
    workers = {
        worker_id: SimpleNamespace(
            id=worker_id, status=SimpleNamespace(memory=SimpleNamespace(total=1))
        )
        for worker_id in (1, 2, 3)
    }
    candidates = [_candidate(1, [2]), _candidate(1, [3])]
    if reverse:
        candidates.reverse()
    monkeypatch.setattr(group_capacity, "role_takes_no_accelerator", lambda *a: False)
    monkeypatch.setattr(
        group_capacity,
        "count_offer_slots",
        AsyncMock(
            return_value=OfferSlot(
                worker_id=candidates[0].worker.id, slots=2, placements=candidates
            )
        ),
    )

    out = await cap._spanning("prefill", list(workers), workers, [], 2, {})

    assert out[1] == 2
    assert cap._offers[("prefill", 1)] == candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_spanning_accumulates_primary_ports_to_prevent_overcommit(
    reverse, monkeypatch
):
    cap = _capacity(
        {
            1: _snapshot(1, port_range="40000-40004"),
            2: _snapshot(2, port_range="40000-40015"),
            3: _snapshot(3, port_range="40000-40015"),
        }
    )
    cap._projected["prefill"].model.distributed_inference_across_workers = True
    workers = {
        worker_id: SimpleNamespace(
            id=worker_id, status=SimpleNamespace(memory=SimpleNamespace(total=1))
        )
        for worker_id in (1, 2, 3)
    }
    # First candidate needs 4 ports, second needs 2 ports; primary has only 5.
    c1 = _candidate(1, [2])
    c1.subordinate_workers[0].gpu_indexes = [0, 1]
    c2 = _candidate(1, [3])
    candidates = [c1, c2]
    if reverse:
        candidates.reverse()
    monkeypatch.setattr(group_capacity, "role_takes_no_accelerator", lambda *a: False)
    monkeypatch.setattr(
        port_budget,
        "member_port_requests",
        lambda _m, _r, counts, **_kw: [(4 if sum(counts) > 2 else 2, None)],
    )
    monkeypatch.setattr(
        group_capacity,
        "count_offer_slots",
        AsyncMock(
            return_value=OfferSlot(
                worker_id=candidates[0].worker.id, slots=2, placements=candidates
            )
        ),
    )

    out = await cap._spanning("prefill", list(workers), workers, [], 2, {})

    assert out[1] == 1
    assert cap._offers[("prefill", 1)] == [candidates[0]]


@pytest.mark.asyncio
async def test_spanning_accumulates_primary_port_layout_across_offers(
    four_port_band, monkeypatch
):
    # Worker 1 has 40000-40004 and 40006-40009 (40005 busy).
    # Candidate [1, 2] must take 40001-40004 (2 has 40000 busy).
    # Candidate [1, 3] cannot then take 40000-40003 or 40006-40009 (3 has 40006 busy).
    cap = _capacity(
        {
            1: _snapshot(1, port_range="40000-40009", busy=[40005]),
            2: _snapshot(2, port_range="40000-40009", busy=[40000]),
            3: _snapshot(3, port_range="40000-40009", busy=[40006]),
        }
    )
    cap._projected["prefill"].model.distributed_inference_across_workers = True
    workers = {
        worker_id: SimpleNamespace(
            id=worker_id, status=SimpleNamespace(memory=SimpleNamespace(total=1))
        )
        for worker_id in (1, 2, 3)
    }
    candidates = [_candidate(1, [2]), _candidate(1, [3])]
    monkeypatch.setattr(group_capacity, "role_takes_no_accelerator", lambda *a: False)
    monkeypatch.setattr(
        group_capacity,
        "count_offer_slots",
        AsyncMock(
            return_value=OfferSlot(
                worker_id=candidates[0].worker.id, slots=2, placements=candidates
            )
        ),
    )

    out = await cap._spanning("prefill", list(workers), workers, [], 2, {})

    assert out[1] == 1
    assert cap._offers[("prefill", 1)] == [candidates[0]]
    assert cap.spans_for("prefill", 1) == [1, 2]


@pytest.mark.asyncio
async def test_spanning_accumulates_shared_subordinate_ports_across_different_primaries(
    four_port_band, monkeypatch
):
    # Machine 2 only has 5 ports (enough for one 4-port spanning member, not two).
    # Candidate A (primary 1, span [1, 2]) and Candidate B (primary 2, span [2, 3])
    # have different primaries but share machine 2; B must see A's commit on machine 2.
    cap = _capacity(
        {
            1: _snapshot(1, port_range="40000-40015"),
            2: _snapshot(2, port_range="40000-40004"),
            3: _snapshot(3, port_range="40000-40015"),
        }
    )
    cap._projected["prefill"].model.distributed_inference_across_workers = True
    workers = {
        worker_id: SimpleNamespace(
            id=worker_id, status=SimpleNamespace(memory=SimpleNamespace(total=1))
        )
        for worker_id in (1, 2, 3)
    }
    candidates = [_candidate(1, [2]), _candidate(2, [3])]
    monkeypatch.setattr(group_capacity, "role_takes_no_accelerator", lambda *a: False)
    monkeypatch.setattr(
        group_capacity,
        "count_offer_slots",
        AsyncMock(
            return_value=OfferSlot(
                worker_id=candidates[0].worker.id, slots=2, placements=candidates
            )
        ),
    )

    out = await cap._spanning("prefill", list(workers), workers, [], 2, {})

    assert out == {1: 1}
    assert cap._offers[("prefill", 1)] == [candidates[0]]
    assert ("prefill", 2) not in cap._offers


def test_committed_port_layout_reserves_ports_for_extra_replicas_with_single_offer(
    four_port_band,
):
    cap = _capacity({1: _snapshot(1, port_range="40000-40015")})
    cap._offers[("prefill", 1)] = [_candidate(1)]
    placed = [
        SimpleNamespace(role="prefill", worker_id=1),
        SimpleNamespace(role="prefill", worker_id=1),
    ]

    reserved = cap._committed_port_layout(placed)

    assert reserved[1] == {40000, 40001, 40002, 40003, 40004, 40005, 40006, 40007}
