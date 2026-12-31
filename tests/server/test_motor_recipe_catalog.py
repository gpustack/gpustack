import json
from types import SimpleNamespace

import pytest

from gpustack.schemas.models import ModelCreate
from gpustack.schemas.motor_artifacts import MotorCompatibility
from gpustack.schemas.router_source import role_images_from_router_json
from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
from gpustack.server.pd.mode_resolver import resolve_pd_deployment
from tests.pd_role_catalog import role_catalog


def _resolve_motor(
    catalog,
    *,
    version='0.30.0',
    measured_version=None,
    engine_manifest_digest='sha256:' + '0' * 64,
    conductor=None,
    coordinator_version=None,
    conductor_platforms=('linux/arm64',),
    features=('kv_event_routing',),
):
    model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': version,
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'features': features,
            },
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {
                    'name': 'router',
                    'backend': 'MindIE-Motor',
                    'backend_version': coordinator_version,
                },
                *([conductor] if conductor else []),
            ],
        }
    )
    runner = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version=version,
        docker_image=f'example/ascend-engine:{version}',
        platform='linux/arm64',
        image_manifest_digest=engine_manifest_digest,
        dependencies={
            'mooncake-transfer-engine': '1',
            'vllm-ascend': measured_version or version,
        },
        bundles=[],
    )
    return resolve_pd_deployment(
        model,
        {'ascend'},
        {},
        {'vLLM': [runner]},
        role_catalog=catalog,
        router_platforms={'linux/arm64'},
        conductor_platforms=set(conductor_platforms),
    )


def test_hybrid_fallback_is_declared_only_for_the_motor_pd_recipe():
    catalog = load_pd_mode_catalog()
    declarations = {
        (mode, recipe.topology, recipe.router): recipe.features['hybrid_fallback']
        for mode, recipes in catalog.recipes.items()
        for recipe in recipes
        if 'hybrid_fallback' in recipe.features
    }
    motor_pd = ('vllm-ascend-mooncake', 'pd', 'MindIE-Motor')
    assert set(declarations) == {motor_pd}
    assert declarations[motor_pd].requires.versions == {'router': '>=3.2.0'}


@pytest.mark.parametrize('kv_events', [False, True])
def test_hybrid_fallback_resolves_with_a_prerelease_motor_image(kv_events):
    catalog = role_catalog()
    [image] = [entry for entry in catalog.images if entry.motor]
    router, conductor = image.programs
    router = router.model_copy(update={'version': '3.3.0b1'})
    image = image.model_copy(update={'programs': [router, conductor]})
    catalog = catalog.model_copy(update={'images': [image]})
    features = ['hybrid_fallback']
    if kv_events:
        features.append('kv_event_routing')

    result = _resolve_motor(catalog, features=features)

    assert result.status == 'satisfied', result.reasons
    assert result.plan.features == features
    assert result.plan.roles['router'].backend_version == '3.3.0b1'
    assert 'hybrid_fallback' in result.available_features
    assert ('kv-conductor' in result.plan.roles) == kv_events


@pytest.mark.parametrize(
    'case', ['covered', 'variant', 'engine_below_floor', 'measured_prerelease']
)
def test_compact_motor_catalog_uses_verified_recipe_coverage(case):
    [image] = [entry for entry in role_catalog().images if entry.motor]
    variant = image.motor.model_dump()
    if case == 'variant':
        variant['os'] = 'openeuler24.03'
    version = '0.29.0' if case == 'engine_below_floor' else '0.30.0'
    role_image = {
        'motor': variant,
        'programs': [
            program.model_dump(include={'name', 'version', 'entrypoint'})
            for program in image.programs
        ],
    }
    catalog = role_images_from_router_json(
        json.dumps(
            [
                {
                    'variant': 'vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12',
                    'service': 'mindie-motor',
                    'service_version': image.release,
                    'platform': image.platform,
                    'docker_image': image.image,
                    'image_manifest_digest': image.manifest_digest,
                    'image_index_digest': image.index_digest,
                    'role_image': role_image,
                }
            ]
        ),
        strict=True,
    )
    result = _resolve_motor(
        catalog,
        version=version,
        measured_version='0.30.0rc1' if case == 'measured_prerelease' else None,
    )
    if case == 'covered':
        assert result.status == 'satisfied', result.reasons
        router = result.plan.roles['router']
        assert router.artifact.manifest_digest == image.manifest_digest
        assert {port.name for port in router.ports} == {'management', 'prometheus'}
        conductor = result.plan.roles['kv-conductor']
        assert conductor.artifact.manifest_digest == image.manifest_digest
        assert conductor.health_check_path == '/health'
        assert 'kv_index' in conductor.capabilities
        assert not catalog.images[0].compatibility
    else:
        assert result.plan is None
        assert any(
            reason.code == 'router_catalog_image_unavailable'
            for reason in result.reasons
        )


@pytest.mark.parametrize(
    'service_version,measured_version,has_digest,expected',
    [
        ('0.30.0', '0.30.0', True, None),
        ('0.32.0', '0.32.0rc1', True, None),
        ('0.29.0', '0.29.0', True, 'version_mismatch'),
        ('0.30.0', '0.30.0rc1', True, 'router_catalog_image_unavailable'),
        ('0.32.0', '0.32.0rc1', False, None),
    ],
)
def test_motor_kv_events_resolves_supported_engine_range(
    service_version, measured_version, has_digest, expected
):
    result = _resolve_motor(
        role_catalog(),
        version=service_version,
        measured_version=measured_version,
        engine_manifest_digest=('sha256:' + '0' * 64) if has_digest else None,
    )
    if expected is not None:
        assert result.status == 'mismatch'
        assert result.plan is None
        assert any(reason.code == expected for reason in result.reasons)
        return
    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['prefill'].backend_version == service_version
    assert result.plan.roles['kv-conductor'].backend_version == '0.1.0'


def test_motor_image_coverage_rejects_invalid_version_ranges():
    with pytest.raises(ValueError, match='invalid Motor engine version range'):
        MotorCompatibility(engine='vllm-ascend', engine_versions=['>='], chip='a2')


@pytest.mark.parametrize(
    ('case', 'expected_router_release'),
    [
        ('same_conductor_version', '3.4.0'),
        ('older_conductor_version', '3.4.0'),
        ('coordinator_only', '3.3.0b1'),
        ('different_variant', '3.3.0b1'),
        ('explicit_unpaired_coordinator', None),
        ('split_platforms', '3.4.0'),
        ('explicit_conductor_version', 'rejected'),
    ],
)
def test_ota_motor_variants_keep_catalog_companions_paired(
    case, expected_router_release
):
    catalog = role_catalog()
    [previous] = [image for image in catalog.images if image.motor]
    [router, conductor] = previous.programs
    old_conductor_version = '0.2.0' if case == 'older_conductor_version' else '0.1.0'
    previous = previous.model_copy(
        update={
            'programs': [
                router,
                conductor.model_copy(update={'version': old_conductor_version}),
            ],
        }
    )
    verified = MotorCompatibility(
        engine='vllm-ascend', engine_versions=['0.30.0'], chip='a2'
    )
    new_conductor_version = '0.2.0' if case == 'explicit_conductor_version' else '0.1.0'
    new_router = router.model_copy(update={'version': '3.4.0'})
    new_conductor = conductor.model_copy(update={'version': new_conductor_version})
    new_image = previous.model_copy(
        update={
            'image': f"example/motor:3.4.0-{previous.motor.os}",
            'manifest_digest': 'sha256:' + 'b' * 64,
            'release': '3.4.0',
            'compatibility': [verified],
            'programs': (
                [new_router]
                if case
                in (
                    'coordinator_only',
                    'different_variant',
                    'explicit_unpaired_coordinator',
                    'split_platforms',
                )
                else [new_router, new_conductor]
            ),
        }
    )
    images = [previous, new_image]
    platforms = ('linux/arm64',)
    if case == 'split_platforms':
        platforms = ('linux/amd64',)
        images.append(
            new_image.model_copy(
                update={
                    'platform': 'linux/amd64',
                    'manifest_digest': 'sha256:' + 'c' * 64,
                    'programs': [new_conductor],
                }
            )
        )
    if case == 'different_variant':
        images.append(
            new_image.model_copy(
                update={
                    'image': 'example/motor:3.4.0-openeuler24.03',
                    'motor': new_image.motor.model_copy(
                        update={'os': 'openeuler24.03'}
                    ),
                    'manifest_digest': 'sha256:' + 'c' * 64,
                    'programs': [new_conductor],
                }
            )
        )
    conductor_role = (
        {'name': 'kv-conductor', 'backend_version': '0.1.0'}
        if case == 'explicit_conductor_version'
        else None
    )

    result = _resolve_motor(
        catalog.model_copy(update={'images': images}),
        conductor_platforms=platforms,
        conductor=conductor_role,
        coordinator_version=(
            '3.4.0' if case == 'explicit_unpaired_coordinator' else None
        ),
    )

    if expected_router_release is None:
        assert result.plan is None
        assert result.reasons[0].code == 'conductor_catalog_image_unavailable'
        return
    if expected_router_release == 'rejected':
        assert result.plan is None
        assert result.reasons[0].code == 'invalid_roles'
        assert 'cannot set backend_version' in result.reasons[0].message
        return
    assert result.plan is not None, result.reasons
    picked_router = result.plan.roles['router'].artifact
    picked_conductor = result.plan.roles['kv-conductor']
    expected_router = (
        previous if expected_router_release == previous.release else new_image
    )
    expected_conductor = {
        'split_platforms': images[-1],
        'coordinator_only': previous,
        'different_variant': previous,
        'explicit_conductor_version': previous,
    }.get(case, new_image)
    assert picked_router.manifest_digest == expected_router.manifest_digest
    assert (
        picked_conductor.artifact.manifest_digest == expected_conductor.manifest_digest
    )
    assert picked_conductor.artifact.platform in platforms


@pytest.mark.parametrize(
    ('backend_variant', 'expected_chip'),
    [('910b', 'a2'), ('a3', 'a3'), ('950', 'a5')],
)
def test_motor_recipe_selects_matching_chip_and_newest_release(
    backend_variant, expected_chip
):
    rows = []
    idx = 0
    for release, engine_ver in (
        ('3.3.0', '0.32.0rc1'),
        ('3.3.0b2', '0.34.0rc1'),
        ('3.3.0b1', '0.32.0rc1'),
    ):
        for chip in ('a2', 'a3', 'a5'):
            idx += 1
            hex_char = f'{idx:x}'
            variant = f'vllm_ascend{engine_ver}-{chip}-ubuntu22.04-py3.12'
            rows.append(
                {
                    'service': 'mindie-motor',
                    'service_version': release,
                    'variant': variant,
                    'platform': 'linux/arm64',
                    'docker_image': f'gpustack/mirrored-mindie-motor:{release}-{variant}',
                    'image_manifest_digest': 'sha256:' + hex_char * 64,
                    'role_image': {
                        'motor': {
                            'engine': 'vllm-ascend',
                            'engine_version': engine_ver,
                            'chip': chip,
                            'os': 'ubuntu22.04',
                            'python': '3.12',
                        },
                        'programs': [
                            {
                                'name': 'MindIE-Motor',
                                'version': '3.3.0',
                                'entrypoint': [
                                    'python3',
                                    '-m',
                                    'motor.coordinator.main',
                                ],
                                'health_path': '/v1/models',
                                'capabilities': ['conductor_query'],
                                'ports': [
                                    {'name': 'management', 'inject_to': 'files'},
                                    {'name': 'prometheus', 'inject_to': 'files'},
                                ],
                            },
                            {
                                'name': 'KV Conductor',
                                'version': '3.3.0',
                                'entrypoint': ['python3', '-m', 'motor.kv_conductor'],
                                'health_path': '/health',
                                'capabilities': ['kv_index'],
                            },
                        ],
                    },
                }
            )
    catalog = role_images_from_router_json(json.dumps(rows), strict=True)
    model = ModelCreate.model_validate(
        {
            'name': f'motor-{expected_chip}',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': '0.32.0',
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {'name': 'router', 'backend': 'MindIE-Motor'},
            ],
        }
    )
    runner = SimpleNamespace(
        backend='cann',
        backend_variant=backend_variant,
        service_version='0.32.0',
        docker_image='example/ascend-engine:0.32.0',
        platform='linux/arm64',
        image_manifest_digest='sha256:' + 'f' * 64,
        dependencies={'mooncake-transfer-engine': '1', 'vllm-ascend': '0.32.0'},
        bundles=[],
    )
    result = resolve_pd_deployment(
        model,
        {'ascend'},
        {},
        {'vLLM': [runner]},
        role_catalog=catalog,
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/arm64'},
    )
    assert result.plan is not None, result.reasons
    expected_image = f'gpustack/mirrored-mindie-motor:3.3.0-vllm_ascend0.32.0rc1-{expected_chip}-ubuntu22.04-py3.12'
    assert result.plan.roles['router'].image_name == expected_image
    assert result.plan.roles['kv-conductor'].image_name == expected_image
