"""What counts as a usable gateway reading, and since when a replica is quiet."""

import re

import pytest

from gpustack.monitoring import gateway_load
from gpustack.monitoring.gateway_load import GatewayLoadStatus, read_gateway_loads

NOW = 10_000.0
TIMES = [NOW - 2 - 5 * i for i in reversed(range(12))]
GATEWAY = {"job": "gpustack-gateway", "instance": "127.0.0.1:15020"}
OTHER_GATEWAY = {"job": "gpustack-gateway", "instance": "10.0.0.2:15020"}
SERVER = {"job": "gpustack-server", "instance": "127.0.0.1:10161"}
TRACKING = gateway_load.GATEWAY_TRACKING
INFLIGHT = gateway_load.ENVOY_ACTIVE
STARTED = gateway_load.ENVOY_STARTED


def _series(name, values, target=GATEWAY, times=TIMES, **labels):
    if not isinstance(values, list):
        values = [values] * len(times)
    return {
        "metric": {"__name__": name, **target, **labels},
        "values": [[t, str(v)] for t, v in zip(times[-len(values) :], values)],
    }


def _cluster(service):
    return f"outbound|80||{service}"


def _any_cluster(target=GATEWAY):
    return _series(STARTED, 9, target, cluster_name=_cluster("gpustack.static"))


def _healthy():
    return [
        _series(TRACKING, 1, ai_cluster="all"),
        _series(gateway_load.SERVER_TRACKING, 1, SERVER),
        _series("up", 1, higress="x"),
        _any_cluster(),
    ]


@pytest.fixture
def prometheus(monkeypatch):
    """The series a Prometheus holds; ``ever`` is what it saw within an hour."""
    state = {"series": _healthy(), "ever": [], "enabled": True}

    async def query(client, base_url, promql, at):
        if promql.startswith("count_over_time"):
            return [{"metric": m, "value": [at, "1"]} for m in state["ever"]]
        names = re.split(r'[^a-z_:]+', promql)
        found = [e for e in state["series"] if e["metric"]["__name__"] in names]
        deployment = re.search(r'ai_cluster="([^"]+)"', promql)
        if deployment:
            found = [
                e for e in found if e["metric"].get("ai_cluster") == deployment.group(1)
            ]
        if promql.startswith("count by"):
            return [
                {
                    "metric": {k: e["metric"][k] for k in ("job", "instance")},
                    "value": [at, "1"],
                }
                for e in found
            ]
        return found

    monkeypatch.setattr(gateway_load, "prometheus_url", lambda: "http://prometheus")
    monkeypatch.setattr(gateway_load, "query_instant", query)
    monkeypatch.setattr(gateway_load, "gateway_enabled", lambda: state["enabled"])
    monkeypatch.setattr(gateway_load.time, "time", lambda: NOW)
    return state


async def _read(instance_id=1):
    return (await read_gateway_loads(7, [1, 11]))[instance_id]


@pytest.mark.asyncio
async def test_no_request_so_far_is_zero(prometheus):
    load = await _read()
    assert load.status == GatewayLoadStatus.KNOWN
    assert (load.in_flight, load.quiet_since) == (0, TIMES[0])


@pytest.mark.asyncio
async def test_every_endpoint_gateway_and_server_is_added_up(prometheus):
    prometheus["series"] += [
        _series(TRACKING, 1, OTHER_GATEWAY, ai_cluster="all"),
        _any_cluster(OTHER_GATEWAY),
        _series(INFLIGHT, 1, cluster_name=_cluster("model-7-1-dp0.static")),
        _series(INFLIGHT, 2, cluster_name=_cluster("model-7-1-dp1.static")),
        _series(INFLIGHT, 4, OTHER_GATEWAY, cluster_name=_cluster("model-7-1.dns")),
        _series(INFLIGHT, 8, cluster_name=_cluster("model-7-11.static")),
        _series(
            gateway_load.SERVER_INFLIGHT,
            16,
            SERVER,
            model_id="7",
            model_instance_id="1",
        ),
    ]
    assert (await _read(1)).in_flight == 23
    assert (await _read(11)).in_flight == 8


@pytest.mark.asyncio
async def test_a_request_that_waits_for_a_connection_is_load(prometheus):
    prometheus["series"].append(
        _series(gateway_load.ENVOY_PENDING, 1, cluster_name=_cluster("model-7-1.dns"))
    )
    assert (await _read(1)).in_flight == 1


@pytest.mark.asyncio
async def test_an_upload_keeps_every_replica_it_may_be_meant_for(prometheus):
    # Which one was chosen is not said, and Envoy does not count it yet.
    prometheus["series"].append(
        _series(
            gateway_load.GATEWAY_UPLOADING,
            [0] * 4 + [1] * 4 + [0] * 4,
            ai_cluster="model-7",
        )
    )
    for instance_id in (1, 11):
        load = await _read(instance_id)
        assert (load.in_flight, load.quiet_since) == (0, TIMES[7])
    prometheus["series"][-1]["values"][-1][1] = "2"
    assert (await _read(11)).in_flight == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scrapes_since, in_flight", [(0, 2), (1, 2), (2, 0), (5, 0)])
async def test_the_count_of_a_removed_replica_ends_without_a_zero(
    prometheus, scrapes_since, in_flight
):
    # The requests ran on after it was removed. One scrape may just lie between
    # the queries.
    times = TIMES[: len(TIMES) - scrapes_since]
    prometheus["series"].append(
        _series(INFLIGHT, 2, times=times, cluster_name=_cluster("model-7-1.static"))
    )
    load = await _read()
    assert (load.in_flight, load.quiet_since) == (in_flight, times[-1])


def _deployment(name, values, target=OTHER_GATEWAY, model_id=7):
    return _series(name, values, target, ai_cluster=f"model-{model_id}")


@pytest.mark.asyncio
async def test_a_gateway_that_never_passed_a_request_on_is_idle(prometheus):
    # Of several, one may not have had any yet. Envoy then counts no cluster.
    prometheus["series"].append(_series(TRACKING, 1, OTHER_GATEWAY, ai_cluster="all"))
    load = await _read()
    assert (load.status, load.in_flight) == (GatewayLoadStatus.KNOWN, 0)
    assert load.quiet_since == TIMES[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [gateway_load.GATEWAY_ORIGIN_INFLIGHT, gateway_load.GATEWAY_FALLBACK_INFLIGHT],
)
async def test_a_gateway_that_shows_no_cluster_counts_by_deployment(prometheus, name):
    # It may have been set up to leave them out, so which replica has the request is
    # not said.
    prometheus["series"] += [
        _series(TRACKING, 1, OTHER_GATEWAY, ai_cluster="all"),
        _deployment(name, 2),
        _deployment(name, 5, model_id=71),
    ]
    assert (await _read(1)).in_flight == (await _read(11)).in_flight == 2
    # Once it shows them, they say more.
    prometheus["series"] += [
        _any_cluster(OTHER_GATEWAY),
        _series(INFLIGHT, 2, OTHER_GATEWAY, cluster_name=_cluster("model-7-11.dns")),
    ]
    assert [(await _read(i)).in_flight for i in (1, 11)] == [0, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", [gateway_load.GATEWAY_ORIGIN_STARTED, gateway_load.GATEWAY_FALLBACK_STARTED]
)
async def test_a_short_request_shows_where_no_cluster_is_shown(prometheus, name):
    prometheus["series"] += [
        _series(TRACKING, 1, OTHER_GATEWAY, ai_cluster="all"),
        _deployment(name, [5] * 8 + [6] * 4),
    ]
    load = await _read()
    assert (load.in_flight, load.quiet_since) == (0, TIMES[8])


@pytest.mark.asyncio
async def test_a_replica_without_a_count_beside_others_got_no_request(prometheus):
    prometheus["series"].append(
        _series(INFLIGHT, 3, cluster_name=_cluster("model-7-11.static"))
    )
    load = await _read(1)
    assert (load.status, load.in_flight) == (GatewayLoadStatus.KNOWN, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "values, since",
    [
        ([5] * 12, TIMES[0]),
        # A short request between two samples shows only in this count.
        ([5] * 8 + [6] * 4, TIMES[8]),
        # A gateway that started over, and the first request ever.
        ([5] * 10 + [0] * 2, TIMES[10]),
        ([1] * 3, TIMES[9]),
    ],
)
async def test_a_started_request_ends_the_quiet_time(prometheus, values, since):
    prometheus["series"].append(
        _series(STARTED, values, cluster_name=_cluster("model-7-1.static"))
    )
    assert (await _read()).quiet_since == since


@pytest.mark.asyncio
async def test_an_unfinished_request_ends_the_quiet_time(prometheus):
    prometheus["series"].append(
        _series(INFLIGHT, [1] * 7 + [0] * 5, cluster_name=_cluster("model-7-1.static"))
    )
    load = await _read()
    assert (load.in_flight, load.quiet_since) == (0, TIMES[6])


def _stale(state):
    state["series"][0] = _series(
        TRACKING, 1, times=[t - 20 for t in TIMES], ai_cluster="all"
    )


def _down(state):
    state["series"].append(_series("up", [1, 1, 0], OTHER_GATEWAY, higress="x"))


def _without_plugin(state):
    state["series"].append(_series("up", 1, OTHER_GATEWAY, higress="x"))


def _gone(state):
    state["ever"] = [e["metric"] for e in state["series"][:2]]
    state["series"].pop(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [_stale, _down, _without_plugin, _gone])
async def test_a_gateway_out_of_sight_is_unknown(prometheus, broken):
    broken(prometheus)
    assert (await _read()).status == GatewayLoadStatus.UNKNOWN


@pytest.mark.asyncio
async def test_a_failed_query_is_unknown(prometheus, monkeypatch):
    async def fail(*args):
        raise ValueError("Prometheus returned 503")

    monkeypatch.setattr(gateway_load, "query_instant", fail)
    assert (await _read()).status == GatewayLoadStatus.UNKNOWN


@pytest.mark.asyncio
async def test_nothing_that_counts_is_unavailable(prometheus, monkeypatch):
    prometheus["series"].pop(0)
    assert (await _read()).status == GatewayLoadStatus.UNAVAILABLE
    monkeypatch.setattr(gateway_load, "prometheus_url", lambda: None)
    assert (await _read()).status == GatewayLoadStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_without_a_gateway_the_server_counts_alone(prometheus):
    prometheus["series"] = prometheus["series"][1:2]
    prometheus["enabled"] = False
    assert (await _read()).status == GatewayLoadStatus.KNOWN


@pytest.fixture
def source():
    """Somebody else who forwards requests, and says how many."""
    said = {"counts": {}}

    async def tell(model_id):
        assert model_id == 7
        if isinstance(said["counts"], Exception):
            raise said["counts"]
        return said["counts"]

    remove = gateway_load.add_request_source(tell)
    yield said
    remove()


@pytest.mark.asyncio
async def test_what_another_source_counts_is_added(prometheus, source):
    prometheus["series"].append(
        _series(
            gateway_load.SERVER_INFLIGHT, 2, SERVER, model_id=7, model_instance_id=1
        )
    )
    source["counts"] = {1: 3}
    assert (await _read(1)).in_flight == 5
    assert (await _read(11)).in_flight == 0
    assert (await _read(11)).status == GatewayLoadStatus.KNOWN


@pytest.mark.asyncio
async def test_the_counts_of_all_sources_are_added_up(source):
    async def another(model_id):
        return {1: 1, 2: 4}

    source["counts"] = {1: 3}
    assert await gateway_load.read_source_counts(7) == {1: 3}
    remove = gateway_load.add_request_source(another)
    try:
        assert await gateway_load.read_source_counts(7) == {1: 4, 2: 4}
        # One that does not know is enough to know nothing.
        source["counts"] = None
        assert await gateway_load.read_source_counts(7) is None
    finally:
        remove()


@pytest.mark.asyncio
async def test_a_source_can_be_taken_away_after_all_of_them_were():
    async def tell(model_id):
        return {1: 1}

    remove = gateway_load.add_request_source(tell)
    gateway_load.forget_request_sources()
    remove()
    assert await gateway_load.read_source_counts(7) == {}


@pytest.mark.asyncio
async def test_without_a_source_there_is_nothing_to_count():
    assert await gateway_load.read_source_counts(7) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, RuntimeError("no database")])
async def test_a_source_that_does_not_know_keeps_every_instance(
    prometheus, source, answer
):
    source["counts"] = answer
    assert (await _read(1)).status == GatewayLoadStatus.UNKNOWN


@pytest.mark.asyncio
async def test_another_source_counts_where_nothing_is_published(
    prometheus, source, monkeypatch
):
    monkeypatch.setattr(gateway_load, "prometheus_url", lambda: None)
    source["counts"] = {1: 1}
    assert await _read(1) == gateway_load.GatewayLoad(GatewayLoadStatus.KNOWN, 1)
    assert (await _read(11)).status == GatewayLoadStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_another_source_does_not_make_up_for_a_gateway_out_of_sight(
    prometheus, source
):
    _stale(prometheus)
    source["counts"] = {1: 1}
    assert (await _read(1)).status == GatewayLoadStatus.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change, reason",
    [
        (
            lambda state: state["series"].append(
                _series(TRACKING, 1, OTHER_GATEWAY, TIMES[:6], ai_cluster="all")
            ),
            "the gateway 10.0.0.2:15020 was last read 32 s ago",
        ),
        (
            lambda state: state["series"].append(
                _series("up", 0, OTHER_GATEWAY, higress="x")
            ),
            "the gateway 10.0.0.2:15020 does not answer",
        ),
        (
            lambda state: state["series"].append(
                _series("up", 1, OTHER_GATEWAY, higress="x")
            ),
            "the gateway 10.0.0.2:15020 runs without the plugin that counts requests",
        ),
        (
            lambda state: state.update(
                series=[_series(gateway_load.SERVER_TRACKING, 1, SERVER)],
                ever=[
                    {**GATEWAY, "ai_cluster": "all"},
                    SERVER,
                ],
            ),
            "nothing was heard from any gateway for 60 s",
        ),
    ],
    ids=["old", "down", "without the plugin", "out of sight"],
)
async def test_an_unknown_load_names_the_source_that_is_missing(
    prometheus, change, reason
):
    change(prometheus)
    load = await _read()
    assert (load.status, load.reason) == (GatewayLoadStatus.UNKNOWN, reason)


@pytest.mark.asyncio
async def test_an_unknown_load_names_a_prometheus_that_fails(prometheus, monkeypatch):
    async def query(client, base_url, promql, at):
        raise ValueError("no json")

    monkeypatch.setattr(gateway_load, "query_instant", query)
    assert (await _read()).reason == "Prometheus could not be read (ValueError)"
