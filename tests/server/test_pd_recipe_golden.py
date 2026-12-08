"""Golden argv/env/port/connector regression tests for the single-recipe PD catalog.

Replaces pd-modes.lock.json with deterministic launch-contract assertions across
all shipped modes, topologies, routers, conditional `when` clauses, L1/L3 gates,
and v2.3.1 -> v2.4 spec-digest upgrade stability.
"""

import hashlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelSpecBase,
    PDModeEnum,
    RoleSpec,
)
from gpustack.schemas.pd_modes import PDNetDevicePlaneEnum
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.server.controllers import model_spec_digest
from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
from gpustack.server.pd.mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from tests.pd_role_catalog import role_catalog


def _vllm_runner(
    version: str = '0.31.0',
    *,
    platform: str = 'linux/amd64',
    backend: str = 'cuda',
    backend_variant: str | None = None,
    dependencies: dict | None = None,
    bundles: list | None = None,
):
    deps = {
        'nixl-cu12': '0.3.0',
        'mooncake-transfer-engine': '0.3.10',
        'vllm-router': '0.1.17',
    }
    if dependencies is not None:
        deps = dependencies
    if bundles is None:
        bundles = [
            {
                'name': 'vllm-router',
                'version': '0.1.17',
                'entrypoint': '/usr/local/bin/vllm-router',
                'args': [],
                'launch_mode': 'native_binary',
                'cli_flags': [
                    '--enable-igw',
                    '--epd-config',
                    '--prefill',
                    '--decode',
                    '--pd-kv-events',
                ],
            }
        ]
    return SimpleNamespace(
        backend=backend,
        backend_variant=backend_variant,
        service_version=version,
        platform=platform,
        docker_image=f'example/vllm:{version}',
        image_manifest_digest='sha256:' + 'a' * 64,
        dependencies=deps,
        bundles=bundles,
    )


def _sglang_runner(
    version: str = '0.5.23',
    *,
    with_affinity_flag: bool = True,
    with_kv_event_flags: bool = True,
):
    flags = [
        '--host',
        '--port',
        '--model-id',
        '--no-tokenizer',
        '--worker-urls',
    ]
    if with_kv_event_flags:
        flags.extend(['--tokenizer-path', '--chat-routing', '--policy'])
    if with_affinity_flag:
        flags.append('--cache-affinity-min-matched-tokens')
    return SimpleNamespace(
        backend='cuda',
        backend_variant=None,
        service_version=version,
        platform='linux/amd64',
        docker_image=f'example/sglang:{version}',
        image_manifest_digest='sha256:' + 'b' * 64,
        dependencies={
            'nixl': '1.0.0',
            'mooncake-transfer-engine': '0.3.10',
            'sgl-router': '0.1.0',
            'sglang-router': '0.3.2',
        },
        bundles=[
            {
                'name': 'sgl-router',
                'version': '0.1.0',
                'entrypoint': '/usr/local/bin/sgl-router',
                'launch_mode': 'native_binary',
                'args': [],
                'cli_flags': flags,
            },
            {
                'name': 'sglang-router',
                'version': '0.3.2',
                'entrypoint': '/usr/bin/python3',
                'launch_mode': 'python_module',
                'args': ['-m', 'sglang_router.launch_router'],
                'cli_flags': ['--pd-disaggregation', '--prefill', '--decode'],
            },
        ],
    )


def _draft(
    mode: str,
    *,
    backend: str = 'vLLM',
    version: str = '0.31.0',
    topology: str = 'pd',
    router: str | None = None,
    features: list[str] | None = None,
    meta: dict | None = None,
) -> ModelSpecBase:
    roles = [{'name': 'prefill'}, {'name': 'decode'}, {'name': 'router'}]
    if topology == 'epd':
        roles.insert(0, {'name': 'encoder'})
    if router is not None:
        roles[-1]['backend'] = router
    return ModelSpecBase.model_validate(
        {
            'name': 'golden-model',
            'source': 'local_path',
            'local_path': '/models/golden',
            'backend': backend,
            'backend_version': version,
            'disaggregation': {
                'mode': mode,
                'topology': topology,
                'features': features or [],
            },
            'roles': roles,
            'meta': meta
            or ({'input_modalities': ['image']} if topology == 'epd' else {}),
        }
    )


def test_catalog_has_exact_17_flat_recipes_across_6_modes():
    catalog = load_pd_mode_catalog(reload=True)
    assert len(catalog.modes) == 6
    identities = [
        (mode, recipe.topology, recipe.router)
        for mode, recipes in catalog.recipes.items()
        for recipe in recipes
    ]
    assert len(identities) == 17
    assert len(set(identities)) == 17


def test_deprecated_recipe_excluded_from_auto_selection():
    catalog = load_pd_mode_catalog().model_copy(deep=True)
    for recipe in catalog.recipes['sglang-mooncake']:
        if recipe.topology == 'pd' and recipe.router == 'sgl-router':
            recipe.status = 'deprecated'
            recipe.default = False

    runner = _sglang_runner()
    auto_draft = _draft(
        'sglang-mooncake', backend='SGLang', version='0.5.23', router='SGLang Router'
    )
    auto_res = resolve_pd_deployment(
        auto_draft, {'nvidia'}, {}, {'SGLang': [runner]}, catalog=catalog
    )
    assert auto_res.status == 'satisfied', auto_res.reasons
    assert auto_res.plan.router == 'SGLang Model Gateway'
    assert all(c.router != 'sgl-router' for c in auto_res.candidates)

    # Explicitly selecting the deprecated router still resolves.
    explicit_draft = _draft(
        'sglang-mooncake', backend='SGLang', version='0.5.23', router='sgl-router'
    )
    explicit_res = resolve_pd_deployment(
        explicit_draft, {'nvidia'}, {}, {'SGLang': [runner]}, catalog=catalog
    )
    assert explicit_res.status == 'satisfied', explicit_res.reasons
    assert explicit_res.plan.router == 'sgl-router'


def test_golden_vllm_nixl_pd_base_and_kv_events():
    runner = _vllm_runner('0.31.0')
    base_res = resolve_pd_deployment(
        _draft('vllm-nixl', version='0.31.0'),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=role_catalog(),
    )
    assert base_res.status == 'satisfied', base_res.reasons
    assert 'kv_event_routing' in base_res.available_features
    plan = base_res.plan
    assert plan.router == 'vLLM Router'
    assert plan.mode_spec.roles['prefill'].connector == {
        'kv_connector': 'NixlConnector',
        'kv_role': 'kv_producer',
        'kv_load_failure_policy': '{{kv_load_failure_policy}}',
        'kv_connector_extra_config': {'kv_lease_duration': '{{kv_lease_duration}}'},
    }
    assert plan.mode_spec.roles['decode'].connector == {
        'kv_connector': 'NixlConnector',
        'kv_role': 'kv_consumer',
        'kv_load_failure_policy': '{{kv_load_failure_policy}}',
    }
    assert plan.roles['prefill'].required_env == {
        'VLLM_NIXL_SIDE_CHANNEL_HOST': '{{worker_ip}}',
        'VLLM_NIXL_SIDE_CHANNEL_PORT': '{{ports.kv_side_channel}}',
        'UCX_NET_DEVICES': '{{net_device}}',
    }
    assert [p.name for p in plan.roles['prefill'].ports] == ['kv_side_channel']
    assert plan.roles['router'].required_args == [
        '--enable-igw',
        '--vllm-pd-disaggregation',
        '--kv-connector',
        'nixl',
        '--host',
        '{{worker_ip}}',
        '--port',
        '{{port}}',
        '--prometheus-host',
        '{{worker_ip}}',
        '--prometheus-port',
        '{{ports.prometheus}}',
    ]

    # With kv_event_routing enabled on vLLM 0.31.0 + stock vLLM Router 0.1.18:
    ev_res = resolve_pd_deployment(
        _draft('vllm-nixl', version='0.31.0', features=['kv_event_routing']),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=role_catalog(),
    )
    assert ev_res.status == 'satisfied', ev_res.reasons
    ev_prefill = ev_res.plan.roles['prefill']
    assert {p.name for p in ev_prefill.ports} == {
        'kv_side_channel',
        'kv_events',
        'kv_events_replay',
    }
    assert '--enable-scale-out' in ev_prefill.required_args
    assert '--enable-prefix-caching' in ev_prefill.required_args
    assert '--prefix-caching-hash-algo' in ev_prefill.required_args
    assert 'sha256_cbor' in ev_prefill.required_args
    assert '--kv-events-config' in ev_prefill.required_args
    assert ev_prefill.required_env['VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES'] == '0'
    assert ev_res.plan.roles['router'].required_args[-2:] == ['--policy', 'kv_aware']


def test_golden_vllm_nixl_pd_l1_feature_gate_and_l3_non_blocking():
    # 0.29.0 satisfies base PD (>=0.27.1), but fails kv_event_routing (>=0.30.0) -> L1.
    runner_29 = _vllm_runner('0.29.0')
    base_29 = resolve_pd_deployment(
        _draft('vllm-nixl', version='0.29.0'),
        {'nvidia'},
        {},
        {'vLLM': [runner_29]},
        role_catalog=role_catalog(),
    )
    assert base_29.status == 'satisfied', base_29.reasons
    assert base_29.available_features == []

    ev_29 = resolve_pd_deployment(
        _draft('vllm-nixl', version='0.29.0', features=['kv_event_routing']),
        {'nvidia'},
        {},
        {'vLLM': [runner_29]},
        role_catalog=role_catalog(),
    )
    assert ev_29.status == 'mismatch'
    assert any(
        r.code == 'feature_capability_unavailable' and r.setting == 'kv_event_routing'
        for r in ev_29.reasons
    )

    # 0.25.0 is below base floor (>=0.27.1) -> L3 non-blocking needs_confirmation + plan!
    runner_25 = _vllm_runner('0.25.0')
    base_25 = resolve_pd_deployment(
        _draft('vllm-nixl', version='0.25.0'),
        {'nvidia'},
        {},
        {'vLLM': [runner_25]},
        role_catalog=role_catalog(),
    )
    assert base_25.status == 'needs_confirmation'
    assert base_25.plan is not None
    assert resolution_can_commit(base_25)
    assert any(r.code == 'version_mismatch' for r in base_25.reasons)
    assert base_25.available_features == []


def test_golden_vllm_nixl_and_mooncake_epd():
    runner = _vllm_runner('0.31.0')
    nixl_epd = resolve_pd_deployment(
        _draft(
            'vllm-nixl',
            version='0.31.0',
            topology='epd',
            features=['kv_event_routing'],
        ),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=role_catalog(),
    )
    assert nixl_epd.status == 'satisfied', nixl_epd.reasons
    assert '--ec-transfer-config' in nixl_epd.plan.roles['encoder'].required_args
    assert '--enable-mm-embeds' in nixl_epd.plan.roles['prefill'].required_args
    assert '--enable-mm-embeds' in nixl_epd.plan.roles['decode'].required_args
    assert {p.name for p in nixl_epd.plan.roles['prefill'].ports} >= {
        'kv_side_channel',
        'ec_control',
        'kv_events',
    }
    assert nixl_epd.plan.roles['router'].required_args[-2:] == [
        '--prefill-policy',
        'kv_aware',
    ]
    assert nixl_epd.plan.mode_spec.router.peers.json_args[0].flag == '--epd-config'

    mc_epd = resolve_pd_deployment(
        _draft('vllm-mooncake', version='0.31.0', topology='epd'),
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=role_catalog(),
    )
    assert mc_epd.status == 'satisfied', mc_epd.reasons
    assert mc_epd.plan.mode_spec.roles['prefill'].connector['kv_connector'] == (
        'MooncakeConnector'
    )
    assert mc_epd.plan.roles['prefill'].required_env == {
        'VLLM_MOONCAKE_BOOTSTRAP_PORT': '{{ports.bootstrap}}'
    }
    assert {p.name for p in mc_epd.plan.roles['prefill'].ports} == {
        'bootstrap',
        'ec_control',
    }
    assert '--kv-connector' in mc_epd.plan.roles['router'].required_args
    assert 'mooncake' in mc_epd.plan.roles['router'].required_args


@pytest.mark.parametrize('mode', ['sglang-mooncake', 'sglang-nixl'])
@pytest.mark.parametrize('with_affinity_flag', [True, False])
def test_golden_sglang_sgl_router_when_router_flags(mode, with_affinity_flag):
    runner = _sglang_runner('0.5.23', with_affinity_flag=with_affinity_flag)
    res = resolve_pd_deployment(
        _draft(
            mode,
            backend='SGLang',
            version='0.5.23',
            router='sgl-router',
            features=['kv_event_routing'],
        ),
        {'nvidia'},
        {},
        {'SGLang': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={'linux/amd64'},
    )
    assert res.status == 'satisfied', res.reasons
    router_args = res.plan.roles['router'].required_args
    assert '--no-tokenizer' not in router_args
    assert router_args[:12] == [
        '--model-id',
        '{{model_name}}',
        '--host',
        '{{worker_ip}}',
        '--port',
        '{{port}}',
        '--tokenizer-path',
        '{{model_path}}/tokenizer.json',
        '--chat-routing',
        'reorg',
        '--policy',
        'cache_aware',
    ]
    if with_affinity_flag:
        assert router_args[-2:] == ['--cache-affinity-min-matched-tokens', '64']
    else:
        assert '--cache-affinity-min-matched-tokens' not in router_args
        assert router_args[-2:] == ['--policy', 'cache_aware']
    assert '--page-size' in res.plan.roles['prefill'].required_args
    assert '--kv-events-config' in res.plan.roles['prefill'].required_args
    assert res.plan.roles['decode'].required_args[-2:] == ['--page-size', '128']
    assert {p.name for p in res.plan.roles['prefill'].ports} == {
        'bootstrap',
        'kv_events',
    }


def test_golden_sglang_nixl_epd_with_kv_events():
    runner = _sglang_runner('0.5.23', with_affinity_flag=True)
    res = resolve_pd_deployment(
        _draft(
            'sglang-nixl',
            backend='SGLang',
            version='0.5.23',
            topology='epd',
            router='sgl-router',
            features=['kv_event_routing'],
        ),
        {'nvidia'},
        {},
        {'SGLang': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={'linux/amd64'},
    )
    assert res.status == 'satisfied', res.reasons
    assert res.plan.roles['encoder'].required_args == [
        '--encoder-only',
        '--encoder-transfer-backend',
        'zmq_to_scheduler',
    ]
    assert '--language-only' in res.plan.roles['prefill'].required_args
    assert '--encoder-bootstrap-port' in res.plan.roles['prefill'].required_args
    assert {p.name for p in res.plan.roles['prefill'].ports} == {
        'bootstrap',
        'encoder_bootstrap',
        'kv_events',
    }
    # SGLang E/P/D intentionally omits the PD affinity tuning flag.
    assert (
        '--cache-affinity-min-matched-tokens'
        not in res.plan.roles['router'].required_args
    )


def test_golden_vllm_ascend_mooncake_pd_motor_and_epd():
    ascend_runner = _vllm_runner(
        '0.32.0',
        platform='linux/arm64',
        backend='cann',
        backend_variant='910b',
        dependencies={
            'mooncake-transfer-engine': '0.3.10',
            'vllm-ascend': '0.32.0rc1',
            'vllm-router': '0.1.17',
        },
    )
    # 1. vLLM Router PD
    pd_res = resolve_pd_deployment(
        _draft('vllm-ascend-mooncake', version='0.32.0', router='vLLM Router'),
        {'ascend'},
        {},
        {'vLLM': [ascend_runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
    )
    assert pd_res.status == 'satisfied', pd_res.reasons
    assert pd_res.plan.mode_spec.net_device_plane == PDNetDevicePlaneEnum.CONTROL
    assert pd_res.plan.mode_spec.roles['prefill'].host_files == ['/etc/hccn.conf']
    assert pd_res.plan.roles['prefill'].required_env == {
        'HCCL_IF_IP': '{{worker_ip}}',
        'HCCL_SOCKET_IFNAME': '{{net_device}}',
        'GLOO_SOCKET_IFNAME': '{{net_device}}',
        'TP_SOCKET_IFNAME': '{{net_device}}',
    }
    assert '--kv-connector' in pd_res.plan.roles['router'].required_args
    assert 'nixl' in pd_res.plan.roles['router'].required_args

    # 2. MindIE-Motor PD with kv_event_routing
    motor_res = resolve_pd_deployment(
        _draft(
            'vllm-ascend-mooncake',
            version='0.32.0',
            router='MindIE-Motor',
            features=['kv_event_routing'],
        ),
        {'ascend'},
        {},
        {'vLLM': [ascend_runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert motor_res.status == 'satisfied', motor_res.reasons
    assert motor_res.plan.mode_spec.router.adapter == 'motor_v1'
    assert {p.name for p in motor_res.plan.roles['router'].ports} == {
        'management',
        'prometheus',
    }
    assert 'kv-conductor' in motor_res.plan.roles
    assert motor_res.plan.roles['prefill'].required_args == [
        '--block-size',
        '128',
        '--enable-prefix-caching',
        '--prefix-caching-hash-algo',
        'sha256_cbor',
        '--kv-events-config',
        '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:{{ports.kv_events}}","topic":""}',
    ]
    assert motor_res.plan.roles['decode'].required_args == ['--block-size', '128']

    # 3. vLLM Router EPD
    epd_res = resolve_pd_deployment(
        _draft(
            'vllm-ascend-mooncake',
            version='0.32.0',
            topology='epd',
            router='vLLM Router',
        ),
        {'ascend'},
        {},
        {'vLLM': [ascend_runner]},
        role_catalog=role_catalog(),
        router_platforms={'linux/arm64'},
    )
    assert epd_res.status == 'satisfied', epd_res.reasons
    assert epd_res.plan.roles['encoder'].required_env['HCCL_INTRA_ROCE_ENABLE'] == '1'
    assert epd_res.plan.mode_spec.roles['prefill'].connector['kv_connector'] == (
        'MooncakeConnectorV1'
    )


@pytest.mark.asyncio
async def test_v231_pd_model_spec_digest_unchanged_with_empty_features():
    """Decision 4A: v2.3.1 PD models without `features` must hash identically in v2.4."""
    now = datetime.now(timezone.utc)
    model = Model(
        id=1,
        name='v231-pd',
        source='local_path',
        local_path='/models/qwen',
        cluster_id=1,
        backend='vLLM',
        backend_version='0.29.0',
        disaggregation=DisaggregationSpec(
            mode=PDModeEnum.VLLM_NIXL,
            vendor='nvidia',
            features=[],
        ),
        roles=[
            RoleSpec(name='prefill', replicas=1),
            RoleSpec(name='decode', replicas=1),
            RoleSpec(name='router', replicas=1),
        ],
        created_at=now,
        updated_at=now,
    )
    session = SimpleNamespace(info={})
    v24_digest = await model_spec_digest(session, model)

    # Compute the exact v2.3.1 digest (where DisaggregationSpec had no `features` field).
    v231_payload = {
        'source': 'local_path',
        'huggingface_repo_id': None,
        'huggingface_filename': None,
        'model_scope_model_id': None,
        'model_scope_file_path': None,
        'local_path': '/models/qwen',
        'name': 'v231-pd',
        'cpu_offloading': None,
        'gpu_type_selector': None,
        'backend': 'vLLM',
        'backend_version': '0.29.0',
        'backend_parameters': None,
        'image_name': None,
        'run_command': None,
        'env': None,
        'extended_kv_cache': None,
        'speculative_config': None,
        'roles': [
            {'name': 'prefill'},
            {'name': 'decode'},
            {'name': 'router'},
        ],
        'disaggregation': {
            'mode': 'vllm-nixl',
            'vendor': 'nvidia',
            'readiness': 'any_per_role',
            'kv_load_failure_policy': 'fail',
        },
        '_instance_types': {},
    }
    blob = json.dumps(v231_payload, sort_keys=True, separators=(',', ':'), default=str)
    expected_v231_digest = f'sha1:{hashlib.sha1(blob.encode("utf-8")).hexdigest()}'
    assert v24_digest == expected_v231_digest

    # Enabling a feature MUST produce a different digest.
    model_with_feature = model.model_copy(
        deep=True,
        update={
            'disaggregation': DisaggregationSpec(
                mode=PDModeEnum.VLLM_NIXL,
                vendor='nvidia',
                features=['kv_event_routing'],
            )
        },
    )
    session_with_feature = SimpleNamespace(info={})
    feature_digest = await model_spec_digest(session_with_feature, model_with_feature)
    assert feature_digest != v24_digest
