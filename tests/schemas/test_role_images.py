import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas import role_images, router_source
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.schemas.router_source import (
    RouterOverrideEntry,
    _decode_router_rows,
    _parse_router_json,
    normalize_router_json,
    reconcile_router_overrides,
    role_images_from_router_entries,
    role_images_from_router_json,
    router_entries_from_sources,
)
from gpustack.schemas.source import SourceContent, SourceTypeEnum


def motor_image(chip='a2', *, platform='linux/arm64', digest='a', priority=0):
    return {
        'image': f'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-{chip}-ubuntu22.04-py3.12',
        'platform': platform,
        'manifest_digest': 'sha256:' + digest * 64,
        'release': '3.3.0b1',
        'priority': priority,
        'programs': [
            {
                'name': 'MindIE-Motor',
                'version': '3.3.0',
                'entrypoint': ['python3', '-m', 'motor.coordinator.main'],
            },
            {
                'name': 'KV Conductor',
                'version': '0.1.0',
                'entrypoint': ['python3', '-m', 'motor.kv_conductor'],
            },
        ],
        'motor': {
            'engine': 'vllm_ascend',
            'engine_version': '0.32.0rc1',
            'chip': chip,
            'os': 'ubuntu22.04',
            'python': 'py3.12',
        },
        'compatibility': {
            'engine': 'vllm-ascend',
            'engine_versions': ['0.30.0'],
            'chip': chip,
        },
    }


def catalog(*images):
    return RoleImageCatalog.model_validate({'schema_version': 1, 'images': images})


def role_row(image):
    return {
        'variant': image['motor']['chip'],
        'service': 'mindie-motor',
        'service_version': image['release'],
        'platform': image['platform'],
        'docker_image': image['image'],
        'image_manifest_digest': image['manifest_digest'],
        'role_image': {
            key: image[key]
            for key in ('motor', 'programs', 'compatibility', 'priority')
        },
    }


def router_row(**overrides):
    return {
        'service': 'vllm-router',
        'service_version': '0.1.17',
        'platform': 'linux/amd64',
        'docker_image': 'gpustack/mirrored-vllm-router:v0.1.17',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        **overrides,
    }


@pytest.mark.parametrize(
    'row,name,executable',
    [
        (router_row(), 'vLLM Router', '/usr/local/bin/vllm-router'),
        (
            router_row(docker_image='vllm/vllm-router:v0.1.17'),
            'vLLM Router',
            '/usr/local/bin/vllm-router',
        ),
        (
            router_row(
                service='sgl-router',
                service_version='0.1.0',
                platform='linux/arm64',
                docker_image='gpustack/mirrored-sgl-router:v0.1.0',
            ),
            'sgl-router',
            '/usr/local/bin/sgl-router',
        ),
        (
            router_row(
                service='sgl-router',
                service_version='0.1.0',
                platform='linux/arm64',
                docker_image='docker.io/lmsysorg/sgl-router:v0.1.0',
            ),
            'sgl-router',
            '/usr/local/bin/sgl-router',
        ),
    ],
)
def test_official_router_shorthand_stays_compact_on_the_wire(
    row, name, executable, monkeypatch, tmp_path
):
    raw = json.dumps([row])
    normalized = normalize_router_json(raw, strict=True)
    assert 'role_image' not in json.loads(normalized)[0]
    assert normalize_router_json(normalized, strict=True) == normalized
    [entry] = _parse_router_json(normalized)
    assert entry.artifact.role_image is None

    (tmp_path / 'router.py.json').write_text(raw)
    monkeypatch.setattr(role_images.resources, 'files', lambda _package: tmp_path)
    remote = role_images_from_router_json(normalized)
    assert role_images.embedded_role_images.__wrapped__() == remote
    [selection] = remote.programs(name)
    assert selection.program.version == row['service_version']
    assert selection.program.entrypoint == [executable]
    assert selection.image.manifest_digest == row['image_manifest_digest']


def test_embedded_role_images_returns_none_when_router_json_absent(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(role_images.resources, 'files', lambda _package: tmp_path)
    assert role_images.embedded_role_images.__wrapped__() is None


def test_legacy_backend_variant_is_tolerated_when_variant_absent():
    row = role_row(motor_image())
    row['backend_variant'] = row.pop('variant')
    normalized = normalize_router_json(json.dumps([row]), strict=True)
    parsed = json.loads(normalized)
    assert parsed[0]['variant'] == 'a2'
    assert 'backend_variant' not in parsed[0]
    assert role_images_from_router_json(normalized) == catalog(motor_image())


@pytest.mark.parametrize(
    'overrides',
    [
        {'platform': 'linux/ppc64le'},
        {'docker_image': 'local/vllm-router:v0.1.17'},
        {'docker_image': 'example.com/team/vllm-router:v0.1.17'},
        {'docker_image': 'team/vllm/vllm-router:v0.1.17'},
        {'docker_image': 'vllm/vllm-router:v0.1.17-x86_64'},
        {'docker_image': 'vllm/vllm-router:v0.1.18'},
        {'docker_image': 'vllm/vllm-router:v0.1.18rc1', 'service_version': '0.1.18rc1'},
        {'image_manifest_digest': 'invalid'},
        {'image_index_digest': 'invalid'},
    ],
)
def test_bad_official_router_shorthand_rejects_strict_and_skips_lenient(overrides):
    with pytest.raises(ValueError, match='entry #0 is invalid'):
        normalize_router_json(json.dumps([router_row(**overrides)]), strict=True)
    good = router_row(
        service='sgl-router',
        service_version='0.1.0',
        platform='linux/arm64',
        docker_image='gpustack/mirrored-sgl-router:v0.1.0',
    )
    lenient = normalize_router_json(json.dumps([good, router_row(**overrides)]))
    assert [row['service'] for row in json.loads(lenient)] == ['sgl-router']


@pytest.mark.parametrize(
    'image',
    [
        'mirror.corp/gpustack/mirrored-vllm-router:v0.1.17',
        'localhost:5000/gpustack/mirrored-vllm-router:v0.1.17',
        'mirror.corp/vllm/vllm-router:v0.1.17',
        'localhost:5000/vllm/vllm-router:v0.1.17',
    ],
)
def test_official_router_shorthand_reads_through_a_registry_mirror(image):
    normalized = normalize_router_json(
        json.dumps([router_row(docker_image=image)]), strict=True
    )
    [selection] = role_images_from_router_json(normalized).programs('vLLM Router')
    assert selection.image.image == image
    assert selection.program.entrypoint == ['/usr/local/bin/vllm-router']
    assert selection.artifact().manifest_digest == 'sha256:' + 'a' * 64
    assert selection.artifact().pull_reference == image


def test_existing_invalid_router_row_yields_none_so_embedded_can_serve():
    stored = _decode_router_rows(json.dumps([router_row(image_manifest_digest='bad')]))
    assert role_images_from_router_entries(stored) is None


@pytest.mark.parametrize(
    'overrides',
    [
        {'service': 'mindie-motor'},
        {'service': 'sglang-model-gateway'},
    ],
)
def test_non_shorthand_router_services_require_role_image(overrides):
    with pytest.raises(ValueError, match='requires role_image'):
        normalize_router_json(json.dumps([router_row(**overrides)]), strict=True)
    assert role_images_from_router_json(json.dumps([router_row(**overrides)])) is None


def test_shorthand_and_explicit_router_share_the_same_catalog_coordinate():
    compact = router_row()
    explicit = {
        **compact,
        'docker_image': 'example/router:0.1.17',
        'role_image': {
            'programs': [
                {
                    'name': 'vLLM Router',
                    'version': '0.1.17',
                    'entrypoint': ['/custom/vllm-router'],
                },
            ],
        },
    }
    explicit_catalog = role_images_from_router_json(json.dumps([explicit]))
    [selection] = explicit_catalog.programs('vLLM Router')
    assert selection.program.entrypoint == ['/custom/vllm-router']
    with pytest.raises(ValueError, match='duplicate Router coordinate'):
        normalize_router_json(json.dumps([explicit, compact]), strict=True)


def test_router_document_preserves_multiple_motor_variants():
    images = [motor_image(), motor_image('a3', digest='b')]
    normalized = normalize_router_json(
        json.dumps([role_row(image) for image in images]), strict=True
    )
    assert normalize_router_json(normalized, strict=True) == normalized
    assert role_images_from_router_json(normalized) == catalog(*images)
    entries = _parse_router_json(normalized)
    assert [entry.variant for entry in entries] == ['a2', 'a3']


def test_select_motor_from_engine_facts_and_cpu_platform():
    selected = catalog(
        motor_image('a2'),
        motor_image('a3', digest='b'),
        motor_image('a2', platform='linux/amd64', digest='c'),
    ).select(
        'MindIE-Motor',
        platforms={'linux/amd64'},
        engines=[('vllm_ascend', '0.30.0', '910b')] * 2,
    )
    assert selected.image.motor.engine_version == '0.32.0rc1'
    assert selected.image.manifest_digest.endswith('c' * 64)
    assert selected.image.platform == 'linux/amd64'
    assert selected.program.version == '3.3.0'


def test_legacy_motor_ports_are_read_without_affecting_backend_config(
    monkeypatch, tmp_path
):
    motor = motor_image()
    ports = [{'name': 'management', 'inject_to': 'files'}]
    motor['programs'][0]['ports'] = ports
    raw = json.dumps([role_row(motor)])
    (tmp_path / 'router.py.json').write_text(raw)
    monkeypatch.setattr(role_images.resources, 'files', lambda _package: tmp_path)
    embedded = role_images.embedded_role_images.__wrapped__()
    remote = role_images_from_router_json(normalize_router_json(raw, strict=True))
    assert remote == embedded

    [selected] = remote.programs('MindIE-Motor')
    [bundle] = selected.artifact().bundles
    assert bundle.ports == selected.program.ports
    assert bundle.ports[0].inject_to == 'files'


def test_standalone_program_ports_reject_duplicate_names_and_conductor_extras():
    motor = motor_image()
    motor['programs'][0]['ports'] = ['management', 'management']
    with pytest.raises(ValueError, match='port names must be unique'):
        catalog(motor)
    del motor['programs'][0]['ports']

    motor['programs'][1]['ports'] = ['management']
    with pytest.raises(ValueError, match='single platform-assigned port'):
        catalog(motor)


def test_motor_does_not_match_unverified_engine_or_mixed_chips():
    images = catalog(motor_image())
    for engines in (
        [('sglang', '0.30.0', 'a2')] * 2,
        [('vllm-ascend', '0.32.0rc1', 'a2')] * 2,
        [('vllm-ascend', '0.30.0', 'a2'), ('vllm-ascend', '0.30.0', 'a3')],
    ):
        with pytest.raises(ValueError, match='No compatible'):
            images.select('KV Conductor', engines=engines)


def test_motor_variants_require_a_unique_match_or_priority():
    first = motor_image()
    second = motor_image(digest='b')
    second['image'] = second['image'].replace('ubuntu22.04', 'openeuler24.03')
    second['motor']['os'] = 'openeuler24.03'
    engines = [('vllm-ascend', '0.30.0', 'a2')]
    with pytest.raises(ValueError, match='Multiple compatible'):
        catalog(first, second).select('KV Conductor', engines=engines)
    preferred = catalog(first, {**second, 'priority': 1}).select(
        'KV Conductor', engines=engines
    )
    assert preferred.image.image == second['image']


def test_motor_prefers_newest_release_when_program_version_matches():
    b1 = motor_image(digest='1')
    b2 = motor_image(digest='2')
    b2['release'] = '3.3.0b2'
    b2['image'] = b2['image'].replace(
        '3.3.0b1-vllm_ascend0.32.0rc1', '3.3.0b2-vllm_ascend0.34.0rc1'
    )
    b2['motor']['engine_version'] = '0.34.0rc1'
    ga = motor_image(digest='3')
    ga['release'] = '3.3.0'
    ga['image'] = ga['image'].replace('3.3.0b1-', '3.3.0-')
    engines = [('vllm-ascend', '0.30.0', 'a2')]

    selected_ga = catalog(b1, b2, ga).select('MindIE-Motor', engines=engines)
    assert selected_ga.image.release == '3.3.0'
    selected_b2 = catalog(b1, b2).select('MindIE-Motor', engines=engines)
    assert selected_b2.image.release == '3.3.0b2'


@pytest.mark.parametrize(
    'rows,error',
    [
        (lambda row: [row, row], 'duplicate Router coordinate'),
        (
            lambda row: [row, {**row, 'variant': 'other'}],
            'duplicate role image tag and platform',
        ),
        (lambda row: [{**row, 'service': 'vllm-router'}], 'programs must belong to'),
        (
            lambda row: [{**row, 'docker_image': 'example/motor:latest'}],
            'versioned tag',
        ),
        (lambda row: [{**row, 'service': 'llm-d-router'}], 'unknown router service'),
        (lambda row: [{**row, 'platform': 'linux/riscv64'}], 'platform'),
    ],
)
def test_router_normalization_rejects_invalid_coordinates_and_metadata(rows, error):
    row = role_row(motor_image())
    with pytest.raises(ValueError, match=error):
        normalize_router_json(json.dumps(rows(row)), strict=True)


@pytest.mark.parametrize(
    'future_row',
    [
        {**router_row(), 'service': 'llm-d-router', 'docker_image': 'x/r:v1.0.0'},
        {
            **router_row(),
            'service': 'llm-d-router',
            'docker_image': 'x/r:v1.0.0',
            'role_image': {
                'programs': [
                    {'name': 'llm-d Router', 'version': '1.0.0', 'entrypoint': ['r']}
                ]
            },
        },
        router_row(platform='linux/riscv64'),
        {
            **role_row(motor_image()),
            'role_image': {
                **role_row(motor_image())['role_image'],
                'motor': {**motor_image()['motor'], 'chip': 'a9'},
            },
        },
    ],
)
def test_lenient_router_document_skips_rows_it_cannot_read(future_row):
    known = role_row(motor_image())
    raw = json.dumps([known, future_row])
    with pytest.raises(ValueError):
        normalize_router_json(raw, strict=True)
    entries = _parse_router_json(normalize_router_json(raw))
    assert [entry.docker_image for entry in entries] == [known['docker_image']]
    assert role_images_from_router_entries(entries) == catalog(motor_image())


def test_lenient_router_document_ignores_unknown_role_metadata():
    future = role_row(motor_image())
    metadata = future['role_image']
    metadata['readiness'] = {'path': '/ready'}
    metadata['motor']['accelerator'] = 'npu'
    metadata['compatibility']['topology'] = 'pd'
    metadata['programs'][0]['health_timeout'] = 30
    metadata['programs'].append(
        {'name': 'Motor Controller', 'version': '1.0.0', 'entrypoint': ['ctl']}
    )
    raw = json.dumps([future])
    with pytest.raises(ValueError, match='unknown router field|Extra inputs'):
        normalize_router_json(raw, strict=True)
    normalized = normalize_router_json(raw)
    assert normalize_router_json(normalized, strict=True) == normalized
    assert role_images_from_router_json(normalized) == catalog(motor_image())


@pytest.mark.asyncio
async def test_remote_role_catalog_four_tier_fallback(monkeypatch):
    embedded = catalog(motor_image())
    official = catalog(motor_image('a3'))
    row = role_row(motor_image('a3'))
    read = AsyncMock(return_value=_parse_router_json(json.dumps([row])))
    monkeypatch.setattr(RouterOverrideEntry, 'all', read)
    monkeypatch.setattr(role_images, 'embedded_role_images', lambda: embedded)

    # Tier 1/2: remote RouterOverrideEntry serves when present and valid.
    assert await role_images.active_role_images(object()) == official

    # Tier 3: empty RouterOverrideEntry falls back to embedded router.py.json.
    read.return_value = []
    assert await role_images.active_role_images(object()) == embedded

    # Unreadable/empty-after-skip remote rows also fall back to embedded (no
    # empty-override-as-authoritative bug).
    read.return_value = _decode_router_rows(
        json.dumps([router_row(image_manifest_digest='bad')])
    )
    assert await role_images.active_role_images(object()) == embedded

    # Deprecated remote row still constitutes a non-empty remote catalog.
    read.return_value = _parse_router_json(json.dumps([{**row, 'deprecated': True}]))
    deprecated = await role_images.active_role_images(object())
    assert deprecated == catalog({**motor_image('a3'), 'deprecated': True})
    assert deprecated.programs('MindIE-Motor') == []

    # Tier 4: no remote and no embedded (e.g. older gpustack_runner wheel) ->
    # empty catalog so callers fall back to pd-modes.yaml defaults.
    read.return_value = []
    monkeypatch.setattr(role_images, 'embedded_role_images', lambda: None)
    assert await role_images.active_role_images(object()) == catalog()


@pytest.mark.asyncio
async def test_directory_cannot_remove_explicit_live_role_version(monkeypatch):
    from gpustack.schemas.models import Model

    current = catalog(motor_image())
    next_catalog = catalog()
    current_role = SimpleNamespace(
        name='router', backend='MindIE-Motor', backend_version='3.3.0'
    )
    read = AsyncMock(
        return_value=[SimpleNamespace(name='live-motor', roles=[current_role])]
    )
    monkeypatch.setattr(Model, 'all_by_fields', read)
    await role_images.reject_removing_live_role_versions(object(), current, current)
    read.assert_not_awaited()
    with pytest.raises(ValueError, match='live-motor'):
        await role_images.reject_removing_live_role_versions(
            object(), current, next_catalog
        )
    current_role.backend_version = None
    await role_images.reject_removing_live_role_versions(
        object(), current, next_catalog
    )


@pytest.mark.asyncio
async def test_refresh_keeps_pinned_router_platform_and_updates_other_rows(monkeypatch):
    from gpustack.schemas.models import Model

    amd64, arm64 = _parse_router_json(
        json.dumps([router_row(), router_row(platform='linux/arm64')])
    )
    monkeypatch.setattr(
        RouterOverrideEntry, 'all', AsyncMock(return_value=[amd64, arm64])
    )
    monkeypatch.setattr(
        Model,
        'all_by_fields',
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    name='live-pd',
                    roles=[
                        SimpleNamespace(
                            name='router', backend=None, backend_version='0.1.17'
                        )
                    ],
                )
            ]
        ),
    )
    deleted = []

    async def remove(entry, session, auto_commit):
        deleted.append(entry)

    monkeypatch.setattr(RouterOverrideEntry, 'delete', remove)
    create = AsyncMock()
    monkeypatch.setattr(RouterOverrideEntry, 'create', create)
    sgl = router_row(
        service='sgl-router',
        service_version='0.1.0',
        platform='linux/amd64',
        docker_image='gpustack/mirrored-sgl-router:v0.1.0',
    )
    source = SourceContent(
        'official', SourceTypeEnum.OFFICIAL, json.dumps([router_row(), sgl])
    )
    session = SimpleNamespace(commit=AsyncMock())

    await reconcile_router_overrides(session, [source])

    assert deleted == [amd64]
    assert {call.args[1].service for call in create.call_args_list} == {
        'vllm-router',
        'sgl-router',
    }
    session.commit.assert_awaited_once()


def test_official_router_shorthand_accepts_missing_manifest_digest():
    row = router_row(image_manifest_digest=None, image_index_digest=None)
    normalized = normalize_router_json(json.dumps([row]), strict=True)
    [selection] = role_images_from_router_json(normalized).programs('vLLM Router')
    assert selection.image.image == row['docker_image']
    assert selection.image.platform == 'linux/amd64'
    assert selection.image.manifest_digest is None
    assert selection.artifact().manifest_digest is None
    assert selection.artifact().pull_reference == row['docker_image']


def test_deprecated_role_image_serves_only_pinned_requests():
    images = role_images_from_router_json(json.dumps([router_row(deprecated=True)]))
    assert images.programs('vLLM Router') == []
    assert images.select('vLLM Router') is None
    assert images.select('vLLM Router', version='0.1.17').image.deprecated


def test_stored_role_rows_with_a_shared_tag_do_not_break_the_catalog():
    first, second = _decode_router_rows(
        json.dumps([router_row(), router_row(variant='mirror')])
    )
    [image] = role_images_from_router_entries([first, second]).images
    assert image.image == first.docker_image


def _live_router_model(model_id=None, state=None, version='0.1.17'):
    return SimpleNamespace(
        id=model_id,
        name=f'live-{model_id}',
        pd_revision_state=state,
        roles=[SimpleNamespace(name='router', backend=None, backend_version=version)],
    )


class _Rows:
    def __init__(self, *results):
        self.results = list(results)

    async def exec(self, _statement):
        return SimpleNamespace(all=lambda rows=self.results.pop(0): rows)


def _plan(image_name, platform):
    return {
        'roles': {
            'router': {'artifact': {'image_name': image_name, 'platform': platform}}
        }
    }


@pytest.mark.asyncio
async def test_role_image_in_use_follows_the_bound_image_and_platform(monkeypatch):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64, arm64 = role_images_from_router_json(
        json.dumps(
            [
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    ).images
    models = [
        _live_router_model(1, PDRevisionState(running_revision_id=11)),
        _live_router_model(2, PDRevisionState(target_revision_id=21)),
    ]
    monkeypatch.setattr(Model, 'all_by_fields', AsyncMock(return_value=models))
    rows = _Rows(
        [(2, 22)],
        [(11, _plan(amd64.image, amd64.platform)), (21, None)],
    )
    in_use = await role_images.role_images_in_use(rows)
    # Model 2 has a revision without a readable plan, so it still pins both.
    assert in_use(amd64) and in_use(arm64)

    rows = _Rows(
        [(2, 22)],
        [
            (11, _plan(amd64.image, amd64.platform)),
            (21, _plan(amd64.image, amd64.platform)),
            (22, _plan('other/vllm-router:v0.1.17', 'linux/amd64')),
        ],
    )
    in_use = await role_images.role_images_in_use(rows)
    assert in_use(amd64) and not in_use(arm64)

    models[:] = [_live_router_model()]
    in_use = await role_images.role_images_in_use(object())
    assert in_use(amd64) and in_use(arm64)


async def _reconcile(monkeypatch, stored, document, in_use):
    monkeypatch.setattr(RouterOverrideEntry, 'all', AsyncMock(return_value=stored))
    monkeypatch.setattr(
        router_source, 'role_images_in_use', AsyncMock(return_value=in_use)
    )
    deleted = []

    async def remove(entry, session, auto_commit):
        deleted.append(entry)

    monkeypatch.setattr(RouterOverrideEntry, 'delete', remove)
    monkeypatch.setattr(RouterOverrideEntry, 'create', AsyncMock())
    source = SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps(document))
    await reconcile_router_overrides(SimpleNamespace(commit=AsyncMock()), [source])
    return [entry for entry in stored if entry not in deleted]


@pytest.mark.asyncio
async def test_reconcile_keeps_only_withdrawn_role_images_in_use(monkeypatch):
    stored = _parse_router_json(
        json.dumps(
            [
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    )
    offline = router_row(docker_image='mirror.corp/vllm/vllm-router:v0.1.17')
    kept = await _reconcile(
        monkeypatch,
        stored,
        [offline],
        lambda image: image.platform == 'linux/amd64',
    )
    assert kept == []

    kept = await _reconcile(monkeypatch, stored, [offline], lambda image: True)
    assert [entry.platform for entry in kept] == ['linux/arm64']


@pytest.mark.asyncio
async def test_reconcile_supersedes_a_survivor_republished_under_another_key(
    monkeypatch,
):
    stored = _parse_router_json(json.dumps([router_row()]))
    renamed = router_row(variant='standalone')
    kept = await _reconcile(monkeypatch, stored, [renamed], lambda image: True)
    assert kept == []


@pytest.mark.asyncio
async def test_reconcile_keeps_deprecated_live_role_image_resolvable(monkeypatch):
    stored = _parse_router_json(json.dumps([router_row()]))
    document = [router_row(deprecated=True)]
    kept = await _reconcile(monkeypatch, stored, document, lambda image: True)
    assert kept == []
    images = role_images_from_router_entries(_parse_router_json(json.dumps(document)))
    assert images.select('vLLM Router', version='0.1.17').image.deprecated


@pytest.mark.asyncio
async def test_role_images_in_use_protects_auto_unpinned_router_and_kv_conductor(
    monkeypatch,
):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64, arm64 = role_images_from_router_json(
        json.dumps(
            [
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    ).images
    motor_arm64 = catalog(motor_image()).images[0]
    auto_router_model = SimpleNamespace(
        id=10,
        name='auto-router-pd',
        pd_revision_state=PDRevisionState(running_revision_id=101),
        roles=[
            SimpleNamespace(name='prefill', backend=None, backend_version=None),
            SimpleNamespace(name='decode', backend=None, backend_version=None),
            SimpleNamespace(name='router', backend=None, backend_version=None),
        ],
    )
    auto_conductor_model = SimpleNamespace(
        id=11,
        name='auto-conductor-pd',
        pd_revision_state=PDRevisionState(running_revision_id=102),
        roles=[
            SimpleNamespace(name='kv-conductor', backend=None, backend_version=None)
        ],
    )
    monkeypatch.setattr(
        Model,
        'all_by_fields',
        AsyncMock(return_value=[auto_router_model, auto_conductor_model]),
    )
    rows = _Rows(
        [],
        [
            (101, _plan(amd64.image, amd64.platform)),
            (
                102,
                {
                    'roles': {
                        'kv-conductor': {
                            'artifact': {
                                'image_name': motor_arm64.image,
                                'platform': motor_arm64.platform,
                            }
                        }
                    }
                },
            ),
        ],
    )

    in_use = await role_images.role_images_in_use(rows)

    assert in_use(amd64)
    assert not in_use(arm64)
    assert in_use(motor_arm64)


@pytest.mark.asyncio
async def test_reject_removing_live_role_versions_is_tag_and_platform_aware(
    monkeypatch,
):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64_row = router_row()
    arm64_row = router_row(
        platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
    )
    both = role_images_from_router_json(json.dumps([amd64_row, arm64_row]))
    amd64_only = role_images_from_router_json(json.dumps([amd64_row]))
    arm64_only = role_images_from_router_json(json.dumps([arm64_row]))
    retagged_same_digest = role_images_from_router_json(
        json.dumps(
            [
                router_row(docker_image='mirror.corp/vllm/vllm-router:v0.1.17'),
                arm64_row,
            ]
        )
    )
    replaced_digest = role_images_from_router_json(
        json.dumps(
            [
                router_row(image_manifest_digest='sha256:' + 'c' * 64),
                arm64_row,
            ]
        )
    )
    auto_amd64 = SimpleNamespace(
        id=20,
        name='auto-amd64-pd',
        pd_revision_state=PDRevisionState(running_revision_id=201),
        roles=[SimpleNamespace(name='router', backend=None, backend_version=None)],
    )
    monkeypatch.setattr(Model, 'all_by_fields', AsyncMock(return_value=[auto_amd64]))

    def make_rows():
        return _Rows(
            [], [(201, _plan(amd64_row['docker_image'], amd64_row['platform']))]
        )

    # Dropping unused arm64 while keeping bound amd64 is allowed.
    await role_images.reject_removing_live_role_versions(make_rows(), both, amd64_only)

    # Updating manifest digest on the same tag + platform is allowed.
    await role_images.reject_removing_live_role_versions(
        make_rows(), both, replaced_digest
    )

    # Dropping bound amd64 while keeping arm64 (same version) is rejected.
    with pytest.raises(ValueError, match='auto-amd64-pd'):
        await role_images.reject_removing_live_role_versions(
            make_rows(), both, arm64_only
        )

    # Replacing the bound image tag on the same platform is rejected.
    with pytest.raises(ValueError, match='auto-amd64-pd'):
        await role_images.reject_removing_live_role_versions(
            make_rows(), both, retagged_same_digest
        )


def test_router_entries_from_sources_later_source_wins_under_different_variant():
    first_row = router_row(
        variant='',
        image_manifest_digest='sha256:' + 'a' * 64,
    )
    second_row = router_row(
        variant='standalone',
        image_manifest_digest='sha256:' + 'b' * 64,
    )
    sources = [
        SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps([first_row])),
        SourceContent('custom', SourceTypeEnum.URL, json.dumps([second_row])),
    ]

    entries = router_entries_from_sources(sources)

    assert len(entries) == 1
    assert entries[0].variant == 'standalone'
    assert entries[0].source_name == 'custom'
    [image] = role_images_from_router_entries(entries).images
    assert image.manifest_digest == 'sha256:' + 'b' * 64

    # Overwriting a key with a new tag releases the old tag cleanly.
    mirror_row = router_row(
        variant='',
        docker_image='mirror.corp/gpustack/mirrored-vllm-router:v0.1.17',
        image_manifest_digest='sha256:' + 'c' * 64,
    )
    three_sources = [
        SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps([first_row])),
        SourceContent('mirror', SourceTypeEnum.URL, json.dumps([mirror_row])),
        SourceContent('extra', SourceTypeEnum.URL, json.dumps([second_row])),
    ]
    merged = router_entries_from_sources(three_sources)
    assert {(e.docker_image, e.variant) for e in merged} == {
        ('mirror.corp/gpustack/mirrored-vllm-router:v0.1.17', ''),
        ('gpustack/mirrored-vllm-router:v0.1.17', 'standalone'),
    }
