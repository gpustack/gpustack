from types import SimpleNamespace

import httpx
import pytest

from gpustack.schemas.models import PortBand


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("matching", True),
        ("wrong-port", False),
        ("remote", False),
        ("empty", False),
        ("no-cache-identity", False),
        ("disabled", False),
    ],
)
def test_prefill_event_discovery_must_advertise_its_allocated_rank_band(kind, expected):
    from gpustack.worker.vllm_pd_kv_events import vllm_kv_events_ready

    host = "2001:db8::21"
    instance = SimpleNamespace(
        worker_ip=host,
        port=40000,
        named_ports={"kv_events": PortBand(base=41000, count=2)},
    )

    def event(port):
        return {
            "publisher": "zmq",
            "enable_kv_cache_events": True,
            "endpoint": f"tcp://*:{port}",
            "topic": "",
        }

    sources = {"0": event(41000), "1": event(41001)}
    if kind == "wrong-port":
        sources["1"]["endpoint"] = "tcp://*:41999"
    elif kind == "remote":
        sources["1"]["endpoint"] = "tcp://[2001:db8::77]:41001"
    elif kind == "empty":
        sources = {}
    elif kind == "disabled":
        sources["1"]["enable_kv_cache_events"] = False

    def request(request):
        assert str(request.url).startswith("http://[2001:db8::21]:40000/")
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/get_server_info":
            return httpx.Response(404)
        if request.url.path == "/server_info":
            assert request.url.params["config_format"] == "json"
            if kind == "no-cache-identity":
                return httpx.Response(200, json={})
            return httpx.Response(
                200,
                json={
                    "vllm_config": {
                        "model_config": {"model": "/models/qwen"},
                        "cache_config": {"block_size": 16},
                    }
                },
            )
        assert request.url.path == "/kv_event_sources"
        return httpx.Response(200, json=sources)

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        assert vllm_kv_events_ready(instance, client=client) is expected


@pytest.mark.parametrize(
    "router_version,block_sizes,models,event_issue,expected",
    [
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], None, True),
        ("0.1.17", ("16", "16"), [{"id": "qwen"}], None, False),
        (None, ("16", "16"), [{"id": "qwen"}], None, False),
        ("0.1.18", ("16", "32"), [{"id": "qwen"}], None, False),
        ("0.1.18", ("16", "0"), [{"id": "qwen"}], None, False),
        ("0.1.18", ("16", "None"), [{"id": "qwen"}], None, False),
        ("0.1.18", ("16",), [{"id": "qwen"}], None, False),
        ("0.1.18", ("0", "None"), [{"id": "qwen"}], None, False),
        ("0.1.18", ("16", "16"), [{"id": ""}], None, False),
        ("0.1.18", ("16", "16"), [{"id": "adapter", "parent": "qwen"}], None, False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "publisher-port", False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "replay-port", False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "replay-host", False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "replay-missing", False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "replay-unallocated", False),
        ("0.1.18", ("16", "16"), [{"id": "qwen"}], "topic-missing", False),
    ],
)
def test_stock_vllm_prefill_readiness_uses_saved_router_version(
    monkeypatch, router_version, block_sizes, models, event_issue, expected
):
    from gpustack.worker import vllm_pd_kv_events
    from gpustack.worker.serve_manager import _pd_component_readiness

    instance = SimpleNamespace(
        role="prefill",
        worker_ip="127.0.0.1",
        port=40000,
        named_ports={"kv_events": PortBand(base=41000, count=2)},
    )
    model = SimpleNamespace(
        _frozen_pd_mode=SimpleNamespace(router=SimpleNamespace(vllm_kv_events=True)),
        _frozen_pd_router=(
            SimpleNamespace(bundle=SimpleNamespace(version=router_version))
            if router_version
            else None
        ),
    )
    metrics = "\n".join(
        [
            "# TYPE vllm:cache_config_info gauge",
            *(
                f'vllm:cache_config_info{{engine="{rank}",block_size="{size}"}} 1.0'
                for rank, size in enumerate(block_sizes)
            ),
        ]
    )
    sources = {
        str(rank): {
            "publisher": "zmq",
            "enable_kv_cache_events": True,
            "endpoint": f"tcp://*:{41000 + rank}",
        }
        for rank in range(2)
    }
    if router_version == "0.1.18":
        instance.named_ports["kv_events_replay"] = PortBand(base=42000, count=2)
        for rank, source in sources.items():
            source["replay_endpoint"] = f"tcp://*:{42000 + int(rank)}"
            source["topic"] = f"prefill-start-{rank}"
    if event_issue == "publisher-port":
        sources["1"]["endpoint"] = "tcp://*:41999"
    elif event_issue == "replay-port":
        sources["1"]["replay_endpoint"] = "tcp://*:42999"
    elif event_issue == "replay-host":
        sources["1"]["replay_endpoint"] = "tcp://192.0.2.10:42001"
    elif event_issue == "replay-missing":
        del sources["1"]["replay_endpoint"]
    elif event_issue == "replay-unallocated":
        del instance.named_ports["kv_events_replay"]
    elif event_issue == "topic-missing":
        sources["1"]["topic"] = ""

    def request(request):
        path = request.url.path
        if path in ("/get_server_info", "/server_info"):
            return httpx.Response(404)
        if path == "/health":
            return httpx.Response(200)
        if path == "/kv_event_sources":
            return httpx.Response(200, json=sources)
        assert router_version == "0.1.18" and event_issue is None
        if path == "/metrics":
            return httpx.Response(200, text=metrics)
        assert path == "/v1/models"
        return httpx.Response(200, json={"data": models})

    client = httpx.Client(transport=httpx.MockTransport(request))
    monkeypatch.setattr(vllm_pd_kv_events.httpx, "Client", lambda **kwargs: client)
    assert _pd_component_readiness(instance, model, 3) is expected


@pytest.mark.parametrize(
    "router_version,expected",
    [
        ("0.1.18", True),
        ("0.1.19", True),
        ("0.1.18rc1", False),
        ("0.1.19rc1", False),
        ("0.2.0rc1", False),
        ("0.2.0", False),
    ],
)
def test_stock_vllm_readiness_enforces_catalog_upper_bound_and_rejects_prereleases(
    router_version, expected
):
    from gpustack.worker.vllm_pd_kv_events import vllm_kv_events_ready

    instance = SimpleNamespace(
        worker_ip="127.0.0.1",
        port=40000,
        named_ports={
            "kv_events": PortBand(base=41000, count=2),
            "kv_events_replay": PortBand(base=42000, count=2),
        },
    )
    metrics = "\n".join(
        [
            "# TYPE vllm:cache_config_info gauge",
            'vllm:cache_config_info{engine="0",block_size="16"} 1.0',
            'vllm:cache_config_info{engine="1",block_size="16"} 1.0',
        ]
    )
    sources = {
        str(rank): {
            "publisher": "zmq",
            "enable_kv_cache_events": True,
            "endpoint": f"tcp://*:{41000 + rank}",
            "replay_endpoint": f"tcp://*:{42000 + rank}",
            "topic": f"prefill-start-{rank}",
        }
        for rank in range(2)
    }

    def request(req):
        if req.url.path in ("/get_server_info", "/server_info"):
            return httpx.Response(404)
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/kv_event_sources":
            return httpx.Response(200, json=sources)
        if req.url.path == "/metrics":
            return httpx.Response(200, text=metrics)
        assert req.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "qwen"}]})

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        assert (
            vllm_kv_events_ready(instance, router_version=router_version, client=client)
            is expected
        )


@pytest.mark.parametrize("router_version", ["0.1.18rc1", "0.2.0rc1", "0.2.0"])
def test_unsupported_router_version_is_rejected_even_with_legacy_prefill(
    router_version,
):
    from gpustack.worker.vllm_pd_kv_events import vllm_kv_events_ready

    instance = SimpleNamespace(
        worker_ip="127.0.0.1",
        port=40000,
        named_ports={"kv_events": PortBand(base=41000, count=1)},
    )
    sources = {
        "0": {
            "publisher": "zmq",
            "enable_kv_cache_events": True,
            "endpoint": "tcp://*:41000",
            "topic": "",
        }
    }

    def request(req):
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/get_server_info":
            return httpx.Response(200, json={"model_id": "qwen", "block_size": 16})
        if req.url.path == "/kv_event_sources":
            return httpx.Response(200, json=sources)
        raise AssertionError(f"unexpected request {req.url}")

    with httpx.Client(transport=httpx.MockTransport(request)) as client:
        assert (
            vllm_kv_events_ready(instance, router_version=router_version, client=client)
            is False
        )


@pytest.mark.parametrize(
    ('mode_name', 'expected_versions'),
    [
        ('vllm-nixl', '>=0.1.18,<0.2.0'),
        ('vllm-ascend-mooncake', '>=0.1.18,<0.2.0'),
        ('vllm-mooncake', ''),
    ],
)
def test_pd_component_readiness_passes_bound_mode_stock_router_versions(
    monkeypatch, mode_name, expected_versions
):
    from gpustack.worker import vllm_pd_kv_events
    from gpustack.worker.serve_manager import _pd_component_readiness

    captured = {}

    def fake_ready(
        instance, *, router_version=None, stock_router_versions=None, timeout=3
    ):
        captured['router_version'] = router_version
        captured['stock_router_versions'] = stock_router_versions
        captured['timeout'] = timeout
        return True

    monkeypatch.setattr(vllm_pd_kv_events, 'vllm_kv_events_ready', fake_ready)
    instance = SimpleNamespace(
        role='prefill',
        worker_ip='127.0.0.1',
        port=40000,
        named_ports={'kv_events': PortBand(base=41000, count=1)},
    )
    model = SimpleNamespace(
        _frozen_pd_mode=SimpleNamespace(
            name=mode_name,
            router=SimpleNamespace(adapter=None, vllm_kv_events=True),
        ),
        _frozen_pd_router=SimpleNamespace(bundle=SimpleNamespace(version='0.1.18')),
    )
    assert _pd_component_readiness(instance, model, 5) is True
    assert captured == {
        'router_version': '0.1.18',
        'stock_router_versions': expected_versions,
        'timeout': 5,
    }
