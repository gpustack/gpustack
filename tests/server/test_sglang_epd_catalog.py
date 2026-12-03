from types import SimpleNamespace

import pytest

from gpustack.schemas.models import ModelCreate
from gpustack.server.pd_mode_catalog import load_pd_mode_catalog
from gpustack.server.pd_mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from gpustack.validation.pd.roles import validate_roles


@pytest.mark.parametrize('mode', ['sglang-nixl', 'sglang-mooncake'])
def test_sglang_epd_uses_its_own_encoder_and_preserves_pd_transport(mode):
    catalog = load_pd_mode_catalog()
    recipe = next(r for r in catalog.recipes[mode] if r.topology == 'epd')
    original = catalog.mode(mode)
    spec = recipe.revisions[0].mode_spec
    assert recipe.router == 'SGLang Model Gateway'
    assert spec.roles['encoder'].args == [
        '--encoder-only',
        '--encoder-transfer-backend',
        'zmq_to_scheduler',
    ]
    assert spec.roles['decode'] == original.roles['decode']
    assert (
        spec.roles['prefill'].args[: len(original.roles['prefill'].args)]
        == original.roles['prefill'].args
    )
    assert '--language-only' in spec.roles['prefill'].args
    assert '{{ports.encoder_bootstrap}}' in spec.roles['prefill'].args
    assert spec.router == original.router

    deployment = ModelCreate(
        name='vision',
        source='local_path',
        local_path='/models/vision',
        backend='SGLang',
        roles=[{'name': role} for role in ('encoder', 'prefill', 'decode', 'router')],
        disaggregation={'mode': mode, 'topology': 'epd'},
        meta={'input_modalities': ['image']},
    )
    validate_roles(deployment)
    runner = SimpleNamespace(
        service_version='0.5.23',
        docker_image='example/sglang:0.5.23',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={
            'nixl' if mode == 'sglang-nixl' else 'mooncake-transfer-engine': '1',
            'sglang-router': '0.3.2',
        },
        bundles=[
            {
                'name': 'sglang-router',
                'version': '0.3.2',
                'entrypoint': '/usr/bin/python3',
                'args': ['-m', 'sglang_router.launch_router'],
                'launch_mode': 'python_module',
                'cli_flags': ['--pd-disaggregation', '--prefill', '--decode'],
            }
        ],
    )
    resolved = resolve_pd_deployment(deployment, {'nvidia'}, {}, {'SGLang': [runner]})
    assert resolved.status == 'satisfied', resolved.reasons
    assert resolved.plan.roles['encoder'].backend == 'SGLang'
    assert resolved.plan.roles['encoder'].required_args == spec.roles['encoder'].args
    assert resolved.plan.roles['router'].backend_version == '0.3.2'

    runner.bundles = None
    runner.image_manifest_digest = None
    resolved = resolve_pd_deployment(deployment, {'nvidia'}, {}, {'SGLang': [runner]})
    assert resolved.status == 'needs_confirmation'
    assert resolution_can_commit(resolved)
    assert 'sglang_gateway_cli_unconfirmed' in {
        reason.code for reason in resolved.reasons
    }

    runner.bundles = []
    resolved = resolve_pd_deployment(deployment, {'nvidia'}, {}, {'SGLang': [runner]})
    assert not resolution_can_commit(resolved)
