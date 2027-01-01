from unittest.mock import patch

import pytest

from gpustack.schemas.models import BackendEnum, DisaggregationSpec
from gpustack.utils.model_ports import model_port_requests
from gpustack.utils.sglang_port_layout import sglang_port_layout
from tests.utils.model import new_model


def _model(mode='sglang-mooncake', attention=True):
    return new_model(
        1,
        'sg',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_version='0.5.23',
        disaggregation=DisaggregationSpec(mode=mode),
        backend_parameters=['--tp=2']
        + (['--dp=2', '--enable-dp-attention'] if attention else []),
    )


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('attention', [False, True])
@pytest.mark.parametrize('allocation', [[2], [1, 1]])
def test_catalog_ports_are_combined_outside_native_sglang_layout(
    mode, managed, attention, allocation
):
    model = _model(mode, attention)
    for role in ('prefill', 'decode', 'router'):
        layout = sglang_port_layout(model, role, allocation, managed=managed)
        native = layout.port_requests()
        assert native[-1] == ('_api', 1, None)
        catalog = (
            [('bootstrap', 1, None)]
            if role == 'prefill'
            else [('prometheus', 1, None)] if role == 'router' else []
        )
        with patch.object(
            type(layout), 'port_requests', autospec=True, return_value=native
        ) as source:
            combined = model_port_requests(
                model,
                role,
                allocation,
                managed=managed,
                backend_family=BackendEnum.SGLANG,
            )
        source.assert_called_once()
        assert len(source.call_args.args) == 1
        assert source.call_args.kwargs == {}
        assert combined == native[:-1] + catalog + native[-1:]


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize(
    'version,image,prometheus',
    [
        ('1.0.0', None, False),
        (None, None, False),
        (None, 'mirror/runner:cuda13.0-sglang1.0.0', False),
        ('0.5.23', None, True),
        (None, 'mirror/runner:cuda12.8-sglang0.5.23', True),
    ],
)
def test_planless_sglang_router_only_reserves_prometheus_for_legacy(
    mode, version, image, prometheus
):
    model = _model(mode, attention=False)
    model.backend_version = version
    model.image_name = image

    requests = model_port_requests(model, 'router', [0], backend_family='SGLang')

    metrics_band = [request for request in requests if request[0] == 'prometheus']
    assert metrics_band == ([('prometheus', 1, None)] if prometheus else [])


def test_catalog_band_sorting_is_owned_by_common_composition():
    model = _model()
    with patch(
        'gpustack.utils.model_ports.connector_port_requests',
        return_value=[('small', 1), ('wide', 4)],
    ):
        assert model_port_requests(
            model, 'prefill', [1, 1], backend_family=BackendEnum.SGLANG
        ) == [
            ('_sglang_connecting', 14, None),
            ('wide', 4, None),
            ('small', 1, None),
            ('_api', 1, None),
        ]


@pytest.mark.parametrize('managed', [False, True])
def test_independent_sglang_dpa_uses_native_multinode_bands(managed):
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/model',
        backend='vendor-sglang',
        backend_parameters=['--tp=2', '--attn-dp-size=2'],
    )
    assert model_port_requests(
        model, None, [1, 1], managed=managed, backend_family=BackendEnum.SGLANG
    ) == (
        [
            ('_sglang_engine_api', 1, None),
            ('_sglang_connecting', 14, None),
            ('_sglang_smg_api', 1, None),
            ('_sglang_smg_metrics', 1, None),
        ]
        if managed
        else [('_sglang_connecting', 14, None), ('_api', 1, None)]
    )


@pytest.mark.parametrize("backend", [BackendEnum.SGLANG, "vendor-sglang"])
@pytest.mark.parametrize(
    "version", [None, "0.5.10", "0.5.22", "0.5.10-custom", "26.0.0"]
)
def test_dpa_version_gate_only_interprets_builtin_versions(backend, version):
    from gpustack.utils.model_instance_workers import validate_sglang_dpa_version

    model = new_model(
        1,
        "dpa",
        huggingface_repo_id="org/model",
        backend=backend,
        backend_version=version,
        backend_parameters=["--attn-dp-size=2"],
    )
    if backend == BackendEnum.SGLANG and version == "0.5.10":
        with pytest.raises(ValueError, match="0.5.22"):
            validate_sglang_dpa_version(model, backend_family=BackendEnum.SGLANG)
    else:
        validate_sglang_dpa_version(model, backend_family=BackendEnum.SGLANG)
