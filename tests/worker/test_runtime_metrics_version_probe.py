from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import gpustack.worker.runtime_metrics_aggregator as agg


class _Client:
    def __init__(self):
        self.calls = []

    def fetch_runtime_version_from_endpoint(self, endpoint, backend):
        self.calls.append(endpoint)
        return "0.27.1"


def _mgr(client, updated):
    m = agg.RuntimeMetricsAggregator()
    m._metrics_client = client
    m._update_model_instance = lambda i, **kw: updated.append((i, kw))
    return m


def _router():
    """A PD router: API on 40020, Prometheus exposition on a separate band."""
    return SimpleNamespace(
        id=74,
        role="router",
        worker_ip="192.168.13.3",
        port=40020,
        ports=[40020, 40000],
        backend="vLLM",
        backend_version=None,
        api_detected_backend_version=None,
        named_ports={"prometheus": {"base": 40000}},
    )


@pytest.mark.parametrize('fallback', [None, '0.27.1'])
def test_router_version_uses_configured_fallback_without_probing(fallback):
    client, updated = _Client(), []
    mi = _router()
    mi.backend_version = fallback
    exposition = f"{mi.worker_ip}:{agg._metrics_port(mi)}"
    assert exposition == "192.168.13.3:40000"

    result = _mgr(client, updated).fetch_and_update_api_backend_version(mi, exposition)

    assert result == fallback
    assert client.calls == []
    assert updated == []


@pytest.mark.parametrize('role', [None, 'prefill', 'decode'])
def test_an_engine_probes_the_one_port_it_has(role):
    client, updated = _Client(), []
    mi = SimpleNamespace(
        id=67,
        model_id=21,
        role=role,
        worker_ip="192.168.50.15",
        port=40046,
        ports=[40046, 40000],
        backend="vLLM",
        backend_version=None,
        api_detected_backend_version=None,
        named_ports=None,
    )
    exposition = f"{mi.worker_ip}:{agg._metrics_port(mi)}"
    assert exposition == "192.168.50.15:40046"

    _mgr(client, updated).fetch_and_update_api_backend_version(mi, exposition)

    assert client.calls == ["192.168.50.15:40046"]


@pytest.mark.parametrize("family", ["vLLM", "SGLang", None])
def test_independent_engine_probes_using_its_owner_family(family):
    client, updated = _Client(), []
    manager = _mgr(client, updated)
    mi = _router()
    mi.role = 'decode'
    mi.model_id = 21
    mi.backend = 'decode-nightly'
    mi.backend_version = 'custom-key'
    manager._clientset = SimpleNamespace(
        models=SimpleNamespace(
            get=Mock(return_value=SimpleNamespace(owner_principal_id=7))
        )
    )
    manager._inference_backend_manager = SimpleNamespace(
        get_backend_by_name=Mock(
            return_value=SimpleNamespace(backend_name=mi.backend, backend_family=family)
        )
    )
    client.fetch_runtime_version_from_endpoint = Mock(
        return_value='0.27.1' if family else None
    )

    result = manager.fetch_and_update_api_backend_version(mi, '192.168.13.3:40000')

    assert result == ('0.27.1' if family else 'custom-key')
    manager._inference_backend_manager.get_backend_by_name.assert_called_once_with(
        'decode-nightly', 7
    )
    client.fetch_runtime_version_from_endpoint.assert_called_once_with(
        '192.168.13.3:40020', family or 'decode-nightly'
    )
    assert updated == (
        [(74, {'api_detected_backend_version': '0.27.1', 'expected_instance': mi})]
        if family
        else []
    )
    assert mi.backend_version == 'custom-key'


@pytest.mark.parametrize(
    "get_model",
    [
        Mock(side_effect=RuntimeError("Model deleted")),
        Mock(return_value=None),
    ],
)
def test_independent_engine_probe_falls_back_when_model_lookup_unavailable(get_model):
    client, updated = _Client(), []
    manager = _mgr(client, updated)
    mi = _router()
    mi.role = 'decode'
    mi.model_id = 21
    mi.backend = 'decode-nightly'
    mi.backend_version = 'custom-key'
    manager._clientset = SimpleNamespace(models=SimpleNamespace(get=get_model))
    manager._inference_backend_manager = SimpleNamespace(
        get_backend_by_name=Mock(return_value=None)
    )
    client.fetch_runtime_version_from_endpoint = Mock(return_value=None)

    result = manager.fetch_and_update_api_backend_version(mi, '192.168.13.3:40000')

    assert result == 'custom-key'
    manager._inference_backend_manager.get_backend_by_name.assert_not_called()
    client.fetch_runtime_version_from_endpoint.assert_called_once_with(
        '192.168.13.3:40020', 'decode-nightly'
    )
    assert updated == []
