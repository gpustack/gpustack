from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from gpustack.api.exceptions import (
    BadRequestException,
    ForbiddenException,
    InternalServerErrorException,
)
from gpustack.api.tenant import TenantContext
from gpustack.routes import inference_backend as ib_route
from gpustack.schemas import Worker
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    InferenceBackendCreate,
    InferenceBackendPublic,
    InferenceBackendUpdate,
    VersionConfig,
    VersionConfigDict,
)
from gpustack.schemas.models import BackendSourceEnum, Model
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.schemas.runner_source import RunnerOverrideEntry
from gpustack.schemas.inference_backend_source import normalize_backend_yaml
from gpustack.server.motor_config import (
    MOTOR_ENTRYPOINT,
    MOTOR_PROGRAM_VERSION,
    MOTOR_VERSION,
)
from gpustack.utils.motor_kv_conductor import MOTOR_IMAGE, MOTOR_MANIFEST_IMAGE


def test_sglang_router_family_tolerates_missing_version_maps():
    router = InferenceBackendPublic.model_construct(
        backend_name='sgl-router',
        is_built_in=True,
        built_in_version_configs=None,
        version_configs=None,
    )

    [family] = ib_route._group_sglang_router_cards([router], platform_rows_only=True)

    assert family.backend_name == 'SGLang Router'
    assert all(not program.versions for program in family.router_programs)


@pytest.mark.asyncio
async def test_builtin_router_can_add_a_version_when_old_map_is_null():
    router = InferenceBackend(backend_name='vLLM Router', version_configs=None)
    versions = VersionConfigDict(
        root={'test-custom': VersionConfig(image_name='test/router:1')}
    )

    prepared = await ib_route._prepare_builtin_router_versions(
        MagicMock(), router, versions
    )

    assert prepared == versions


@pytest.mark.asyncio
async def test_packaged_routers_are_visible_in_both_backend_catalogs(monkeypatch):
    from gpustack.schemas.inference_backend import get_built_in_backend

    routers = {'vLLM Router', 'sgl-router', 'SGLang Model Gateway', 'MindIE-Motor'}
    rows = [row for row in get_built_in_backend() if row.backend_name in routers]
    assert {row.backend_name for row in rows} == routers
    for index, row in enumerate(rows):
        row.id = index + 1
        row.enabled = True
        row.backend_source = BackendSourceEnum.BUILT_IN
    monkeypatch.setattr(
        ib_route, '_fetch_visible_backend_rows', AsyncMock(return_value=rows)
    )
    monkeypatch.setattr(Worker, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=[]))
    session = MagicMock()
    management = await ib_route.merge_runner_versions_to_db(session)
    deployment = (await ib_route.list_backend_configs(session, None)).items
    for view in (management, deployment):
        visible = {row.backend_name for row in view if row.backend_kind == 'router'}
        assert visible == routers
        assert all(row.is_built_in for row in view if row.backend_name in routers)
    official = next(row for row in management if row.backend_name == 'vLLM Router')
    assert (
        official.built_in_version_configs['0.1.18'].image_name
        == 'vllm/vllm-router:v0.1.18'
    )
    assert (
        official.built_in_version_configs['0.1.17'].image_name
        == 'vllm/vllm-router:v0.1.17'
    )
    native = next(row for row in management if row.backend_name == 'sgl-router')
    assert native.built_in_version_configs is not None
    motor = next(row for row in management if row.backend_name == 'MindIE-Motor')
    available_motor = next(
        row for row in deployment if row.backend_name == 'MindIE-Motor'
    )
    assert available_motor.default_version == MOTOR_PROGRAM_VERSION
    assert {parameter.flag for parameter in available_motor.common_parameters} == {
        '--log-level',
        '--kv-affinity-hit-rate-threshold',
    }
    [version] = available_motor.versions
    assert version.version == MOTOR_PROGRAM_VERSION
    for config in (motor.built_in_version_configs[MOTOR_PROGRAM_VERSION], version):
        assert config.image_name == MOTOR_IMAGE
        assert config.entrypoint == ' '.join(MOTOR_ENTRYPOINT)
        assert config.built_in_frameworks == ['cpu']
        assert set(config.capabilities) == {
            'conductor_query',
            'metrics',
            'models_endpoint',
        }


@pytest.mark.asyncio
@pytest.mark.parametrize('native_probed', [False, True])
async def test_grouped_sglang_router_catalog_preserves_program_versions(
    monkeypatch, native_probed
):
    from gpustack.schemas.inference_backend import get_built_in_backend

    rows = get_built_in_backend()
    monkeypatch.setattr(
        ib_route, '_fetch_visible_backend_rows', AsyncMock(return_value=rows)
    )
    monkeypatch.setattr(Worker, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        ib_route,
        'merge_list_runners',
        MagicMock(return_value=({}, VersionConfigDict(), None)),
    )
    monkeypatch.setattr(ib_route, '_enrich_built_in_with_runner_versions', MagicMock())
    runner = SimpleNamespace(
        backend='cuda',
        platform='linux/amd64',
        dependencies={'sgl-router': '0.1.0'},
    )
    if native_probed:
        runner.dependencies['sglang-router'] = '0.3.2'
        runner.image_manifest_digest = 'sha256:' + 'b' * 64
        runner.bundles = [
            {
                'name': 'sgl-router',
                'version': '0.1.0',
                'entrypoint': '/usr/local/bin/sgl-router',
                'launch_mode': 'native_binary',
                'args': [],
                'cli_flags': [
                    '--host',
                    '--port',
                    '--model-id',
                    '--no-tokenizer',
                    '--worker-urls',
                ],
            }
        ]
    monkeypatch.setattr(ib_route, 'merged_runners', lambda *args, **kwargs: [runner])

    session = AsyncMock()
    monkeypatch.setattr(ib_route, 'async_session', lambda: session)
    deployment = (
        await ib_route.list_backend_configs(session, None, group_router_families=True)
    ).items
    management = await ib_route.get_inference_backends(
        _all_mode_admin_ctx(),
        SimpleNamespace(page=1, perPage=1, watch=False),
        search='sglang model gateway',
        group_router_families=True,
    )
    assert management.pagination.total == 1
    for view in (management.items, deployment):
        assert not any(
            row.backend_name in {'sgl-router', 'SGLang Model Gateway'} for row in view
        )
        family = next(row for row in view if row.backend_name == 'SGLang Router')
        assert family.backend_kind == 'router'
        assert family.is_built_in
        assert family.default_version is None
        assert {
            program.backend_name: [version.version for version in program.versions]
            for program in family.router_programs
        } == {
            'sgl-router': ['0.1.0'],
            'SGLang Model Gateway': ['0.3.2'] if native_probed else [],
        }


@pytest.mark.asyncio
async def test_sglang_router_family_name_is_reserved_for_the_grouped_catalog(
    monkeypatch,
):
    monkeypatch.setattr(ib_route, 'validate_owner_principal', MagicMock())
    session = MagicMock()
    ctx = _all_mode_admin_ctx()
    source_yaml = 'backend_name: sglang router\n'
    with pytest.raises(BadRequestException) as json_create:
        await ib_route.create_inference_backend(
            session, ctx, InferenceBackendCreate(backend_name='sglang router')
        )
    with pytest.raises(BadRequestException) as yaml_create:
        await ib_route.create_inference_backend_from_yaml(
            session, ctx, {'content': source_yaml}
        )
    assert all(
        'duplicates with built-in backends' in error.value.message
        for error in (json_create, yaml_create)
    )
    with pytest.raises(ValueError, match='built-in Router'):
        normalize_backend_yaml(f'- {source_yaml}', strict=True)


async def _update_router_card(session, ctx, id, data, yaml_mode):
    if yaml_mode:
        return await ib_route.update_inference_backend_from_yaml(
            session, ctx, id, {'content': yaml.safe_dump(data)}
        )
    return await ib_route.update_inference_backend(
        session, ctx, id, InferenceBackendUpdate.model_validate(data)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('yaml_mode', [False, True])
async def test_builtin_router_card_accepts_defaults_and_custom_versions(
    monkeypatch, yaml_mode
):
    backend = InferenceBackend(
        id=10,
        backend_name='vLLM Router',
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    session, ctx = MagicMock(), _all_mode_admin_ctx()
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'update', update)
    await _update_router_card(
        session,
        ctx,
        backend.id,
        {
            'backend_name': backend.backend_name,
            'description': 'Router settings',
            'default_backend_param': ['--policy random'],
            'version_configs': {'team-custom': {'image_name': 'example/router:team'}},
        },
        yaml_mode,
    )
    changes = update.await_args.args[1]
    assert changes == {
        'description': 'Router settings',
        'default_backend_param': ['--policy random'],
        'version_configs': VersionConfigDict(
            root={'team-custom': VersionConfig(image_name='example/router:team')}
        ),
    }
    with pytest.raises(BadRequestException):
        await ib_route.delete_inference_backend(session, ctx, backend.id)


@pytest.mark.asyncio
@pytest.mark.parametrize('yaml_mode', [False, True])
async def test_builtin_router_card_cannot_replace_a_catalog_version(
    monkeypatch, yaml_mode
):
    backend = InferenceBackend(
        id=10,
        backend_name='vLLM Router',
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'update', update)
    with pytest.raises(BadRequestException) as error:
        await _update_router_card(
            MagicMock(),
            _all_mode_admin_ctx(),
            backend.id,
            {
                'backend_name': backend.backend_name,
                'version_configs': {
                    '0.1.17': {
                        'image_name': 'example/router:replacement',
                        'built_in_frameworks': ['cpu'],
                    }
                },
            },
            yaml_mode,
        )
    assert '-custom' in error.value.message
    update.assert_not_called()


@pytest.mark.asyncio
async def test_builtin_router_edit_keeps_legacy_versions_and_checks_router_role_usage(
    monkeypatch,
):
    catalog = VersionConfig(image_name='example/router:legacy')
    backend = InferenceBackend(
        id=10,
        backend_name='sgl-router',
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        version_configs=VersionConfigDict(
            root={
                'legacy': catalog,
                'live-custom': VersionConfig(image_name='example/router:live'),
            }
        ),
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'update', update)
    models = AsyncMock(
        return_value=[
            SimpleNamespace(
                roles=[
                    SimpleNamespace(
                        name='router',
                        backend='sgl-router',
                        backend_version='live-custom',
                    )
                ]
            )
        ]
    )
    monkeypatch.setattr(Model, 'all_by_fields', models)
    settings = {'backend_name': backend.backend_name, 'version_configs': {}}
    with pytest.raises(BadRequestException) as error:
        await _update_router_card(
            MagicMock(), _all_mode_admin_ctx(), backend.id, settings, False
        )
    assert 'live-custom' in error.value.message
    update.assert_not_called()

    models.return_value = []
    await _update_router_card(
        MagicMock(), _all_mode_admin_ctx(), backend.id, settings, True
    )
    assert update.await_args.args[1]['version_configs'].root == {'legacy': catalog}


@pytest.mark.asyncio
@pytest.mark.parametrize('yaml_mode', [False, True])
@pytest.mark.parametrize('org_role', [OrgRole.OWNER, OrgRole.MEMBER])
async def test_builtin_router_card_writes_in_the_current_org(
    monkeypatch, yaml_mode, org_role
):
    backend = InferenceBackend(
        id=10,
        backend_name='sgl-router',
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        default_backend_param=None,
    )
    ctx = TenantContext(
        user=Principal(id=1, name='editor', kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=42,
        org_role=org_role,
        current_is_personal_scope=False,
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    create = AsyncMock(side_effect=lambda _session, row: row)
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'create', create)
    monkeypatch.setattr(InferenceBackend, 'update', update)
    data = {
        'backend_name': backend.backend_name,
        'description': 'Org Router settings',
        'owner_principal_id': 99,
        'backend_source': 'custom',
    }
    if org_role == OrgRole.MEMBER:
        with pytest.raises(ForbiddenException):
            await _update_router_card(MagicMock(), ctx, backend.id, data, yaml_mode)
        create.assert_not_called()
    else:
        result = await _update_router_card(
            MagicMock(), ctx, backend.id, data, yaml_mode
        )
        assert result.owner_principal_id == ctx.current_principal_id
        assert result.backend_source == BackendSourceEnum.BUILT_IN
        assert result.description == data['description']
        assert result.default_backend_param is None
        create.assert_awaited_once()
    update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['sgl-router', 'MindIE-Motor'])
async def test_startup_promotes_existing_router_without_creating_duplicate(
    monkeypatch,
    name,
):
    from gpustack.server.controllers import InferenceBackendController

    native = name == 'sgl-router'
    version = '0.1.0' if native else MOTOR_VERSION
    old = InferenceBackend(
        id=10,
        backend_name=name,
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=False,
        default_version=version,
        version_configs=VersionConfigDict(
            root={
                version: VersionConfig(
                    image_name=None if native else MOTOR_MANIFEST_IMAGE,
                    entrypoint='sgl-router' if native else ' '.join(MOTOR_ENTRYPOINT),
                    pd_router={
                        'compatible_with': name,
                        'upstream_version': (
                            version if native else MOTOR_PROGRAM_VERSION
                        ),
                    },
                ),
                'other': VersionConfig(image_name='example/router:other'),
            }
        ),
    )
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda _session, query: (
                old if query['backend_name'] == name else None
            )
        ),
    )
    create, update = AsyncMock(), AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'create', create)
    monkeypatch.setattr(InferenceBackend, 'update', update)
    await InferenceBackendController()._init_built_in_backends(MagicMock())
    [updated] = update.await_args_list
    changes = updated.args[1]
    assert changes['is_built_in'] and changes['enabled']
    assert changes['backend_source'] == BackendSourceEnum.BUILT_IN
    expected_versions = ['other'] if native else [version, 'other']
    assert list(changes['version_configs'].root) == expected_versions
    if not native:
        assert (
            changes['version_configs'].root[version]
            == old.version_configs.root[version]
        )
    assert name not in {call.args[1].backend_name for call in create.await_args_list}


def _org_ctx(current_principal_id: int) -> TenantContext:
    """An Org-scoped context (member or admin acting-as an Org)."""
    user = Principal(id=1, name="u1", kind=PrincipalType.USER, is_admin=False)
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=current_principal_id,
        org_role=None,
        current_is_personal_scope=False,
    )


def test_legacy_community_source_keeps_other_cards_after_router_promotion():
    import yaml

    from gpustack.schemas.inference_backend_source import normalize_backend_yaml

    old = yaml.safe_dump(
        [
            {
                'backend_name': 'sgl-router',
                'version_configs': {'0.1.0': {'image_name': 'test:v1'}},
            },
            {
                'backend_name': 'another-backend',
                'version_configs': {'1': {'image_name': 'test:v1'}},
            },
        ]
    )
    assert [
        row['backend_name'] for row in yaml.safe_load(normalize_backend_yaml(old))
    ] == ['another-backend']
    with pytest.raises(ValueError, match='built-in Router'):
        normalize_backend_yaml(old, strict=True)


def _platform_community_backend() -> InferenceBackend:
    """A Platform (owner_principal_id=None) community row that is disabled
    but carries the catalog versions, tagged with built_in_frameworks."""
    return InferenceBackend(
        id=10,
        backend_name="my-community",
        owner_principal_id=None,
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=False,
        default_version="v1",
        version_configs=VersionConfigDict(
            root={
                "v1": VersionConfig(image_name="img:v1", built_in_frameworks=["vllm"]),
                "v2": VersionConfig(image_name="img:v2", built_in_frameworks=["vllm"]),
            }
        ),
    )


@pytest.mark.asyncio
async def test_redirect_seeds_org_row_with_platform_versions_on_bare_enable(
    monkeypatch,
):
    """Bare "enable" of a community backend in an Org scope carries no
    versions in the payload. The redirected Org row must inherit the
    Platform catalog versions so its version isn't blank in the
    uncollapsed "All" view."""
    platform = _platform_community_backend()
    # A bare enable: the community catalog endpoint clears version_configs,
    # so the payload arrives with none.
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        version_configs=VersionConfigDict(root={}),
    )

    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=lambda session, obj: obj),
    )

    created = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert created.owner_principal_id == 42
    assert created.backend_source == BackendSourceEnum.COMMUNITY
    assert set(created.version_configs.root.keys()) == {"v1", "v2"}
    assert created.version_configs.root["v1"].image_name == "img:v1"

    # The seed is a deep copy: mutating the Org row must not leak back
    # into the Platform row it inherited from.
    created.version_configs.root["v1"].image_name = "mutated"
    assert platform.version_configs.root["v1"].image_name == "img:v1"


@pytest.mark.asyncio
async def test_redirect_payload_versions_override_platform_versions(monkeypatch):
    """When the payload does carry versions, they layer on top of the
    inherited Platform versions (Org wins on key collisions)."""
    platform = _platform_community_backend()
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        version_configs=VersionConfigDict(
            root={
                "v1": VersionConfig(image_name="org-override:v1"),
                "v3": VersionConfig(image_name="img:v3"),
            }
        ),
    )

    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=lambda session, obj: obj),
    )

    created = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert set(created.version_configs.root.keys()) == {"v1", "v2", "v3"}
    assert created.version_configs.root["v1"].image_name == "org-override:v1"
    assert created.version_configs.root["v2"].image_name == "img:v2"


@pytest.mark.asyncio
async def test_redirect_returns_existing_org_row(monkeypatch):
    """If the Org already has its own row, the write targets that row and
    no new row is created."""
    platform = _platform_community_backend()
    existing = InferenceBackend(
        id=11,
        backend_name="my-community",
        owner_principal_id=42,
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
    )
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
    )

    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(return_value=existing)
    )
    create_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create_mock)

    result = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert result is existing
    create_mock.assert_not_called()


@pytest.mark.asyncio
async def test_redirect_noop_in_all_mode(monkeypatch):
    """Platform admin in "All" mode (no current_principal_id) edits the
    Platform row directly — no redirect."""
    platform = _platform_community_backend()
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
    )
    ctx = _org_ctx(42)
    ctx.current_principal_id = None

    result = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), ctx, platform, backend_in
    )

    assert result is None


def _all_mode_admin_ctx() -> TenantContext:
    """Platform admin in "All" mode — the only caller that may write a Global row."""
    user = Principal(id=1, name="admin", kind=PrincipalType.USER, is_admin=True)
    return TenantContext(
        user=user,
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
        current_is_personal_scope=False,
    )


def _downgraded_backend(source_name) -> InferenceBackend:
    """A community row no source publishes any more: reconcile_backend converted
    it to CUSTOM, so it keeps the source-given name — which carries no
    ``-custom`` suffix — and its versions look hand-added."""
    return InferenceBackend(
        id=12,
        backend_name="llama.cpp",
        owner_principal_id=None,
        backend_source=BackendSourceEnum.CUSTOM,
        enabled=False,
        source_name=source_name,
        version_configs=VersionConfigDict(
            root={"v1": VersionConfig(image_name="img:v1", built_in_frameworks=None)}
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source_name, accepted", [("builtin", True), (None, False)])
async def test_a_downgraded_row_stays_writable_under_its_source_given_name(
    monkeypatch, source_name, accepted
):
    """A row downgraded from a source must stay editable: holding its
    source-given name to the ``-custom`` suffix would reject every write to it.
    A row carrying no source stamp is still held to the suffix."""
    backend = _downgraded_backend(source_name)
    backend_in = InferenceBackendUpdate(
        backend_name="llama.cpp",
        backend_source=BackendSourceEnum.CUSTOM,
        description="edited",
        version_configs=backend.version_configs,
    )

    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update_mock)

    if accepted:
        await ib_route.update_inference_backend(
            MagicMock(), _all_mode_admin_ctx(), backend.id, backend_in
        )
        assert update_mock.await_args.args[1]["description"] == "edited"
    else:
        with pytest.raises(BadRequestException) as e:
            await ib_route.update_inference_backend(
                MagicMock(), _all_mode_admin_ctx(), backend.id, backend_in
            )
        assert "must end with '-custom'" in str(e.value.message)
        update_mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [Worker, RunnerOverrideEntry, InferenceBackend])
async def test_list_backend_configs_reports_database_failures(monkeypatch, failing):
    """Any failing read must surface as a 500, not a 200 with an empty list the
    UI renders as "no backends available". The cause stays in the log: a
    database error carries SQL and schema details."""
    db_error = 'relation "inference_backends" does not exist'

    for model in (Worker, RunnerOverrideEntry, InferenceBackend):
        monkeypatch.setattr(model, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(failing, "all", AsyncMock(side_effect=RuntimeError(db_error)))

    with pytest.raises(InternalServerErrorException) as e:
        await ib_route.list_backend_configs(session=None, ctx=None)

    assert e.value.status_code == 500
    assert "inference_backends" not in e.value.message
    assert str(e.value.__cause__) == db_error


def _custom_backend_with_version(backend_id: int) -> InferenceBackend:
    return InferenceBackend(
        id=backend_id,
        backend_name="custom-backend",
        owner_principal_id=None,
        backend_source=BackendSourceEnum.CUSTOM,
        enabled=True,
        default_version="v1-custom",
        version_configs=VersionConfigDict(
            root={
                "v1-custom": VersionConfig(
                    image_name="custom:v1", built_in_frameworks=None
                )
            }
        ),
    )


@pytest.mark.asyncio
async def test_delete_backend_fails_closed_when_usage_query_fails(monkeypatch):
    """A failed usage lookup must not be treated as proof that deletion is safe."""
    backend = _custom_backend_with_version(backend_id=41)
    db_error = "usage lookup unavailable"

    monkeypatch.setattr(
        Model,
        "all_by_field",
        AsyncMock(side_effect=RuntimeError(db_error)),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    delete_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "delete", delete_mock)

    with pytest.raises(InternalServerErrorException) as exc_info:
        await ib_route.delete_inference_backend(MagicMock(), _org_ctx(66), backend.id)

    assert exc_info.value.status_code == 500
    assert exc_info.value.message == (
        "Failed to verify whether the inference backend is in use"
    )
    assert str(exc_info.value.__cause__) == db_error
    delete_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_version_fails_closed_when_usage_query_fails(monkeypatch):
    """A failed usage lookup must abort the update before a version is removed."""
    backend = _custom_backend_with_version(backend_id=42)
    backend_in = InferenceBackendUpdate(
        backend_name=backend.backend_name,
        version_configs=VersionConfigDict(root={}),
    )
    db_error = "usage lookup unavailable"

    monkeypatch.setattr(
        Model,
        "all_by_fields",
        AsyncMock(side_effect=RuntimeError(db_error)),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    monkeypatch.setattr(
        ib_route,
        "_redirect_global_edit_to_org_row",
        AsyncMock(return_value=None),
    )
    update_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update_mock)

    with pytest.raises(InternalServerErrorException) as exc_info:
        await ib_route.update_inference_backend(
            MagicMock(), _org_ctx(66), backend.id, backend_in
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.message == (
        "Failed to verify whether the inference backend is in use"
    )
    assert str(exc_info.value.__cause__) == db_error
    update_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_version_from_yaml_preserves_fail_closed_error(monkeypatch):
    """The YAML update path must not wrap the usage-check 500 or lose its cause."""
    backend = _custom_backend_with_version(backend_id=43)
    db_error = "usage lookup unavailable"

    monkeypatch.setattr(
        Model,
        "all_by_fields",
        AsyncMock(side_effect=RuntimeError(db_error)),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    update_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update_mock)

    with pytest.raises(InternalServerErrorException) as exc_info:
        await ib_route.update_inference_backend_from_yaml(
            MagicMock(),
            _org_ctx(66),
            backend.id,
            {"content": "backend_name: custom-backend\nversion_configs: {}\n"},
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.message == (
        "Failed to verify whether the inference backend is in use"
    )
    assert str(exc_info.value.__cause__) == db_error
    update_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('owner_enabled', [None, False, True])
async def test_backend_options_expose_the_same_command_defaults_as_worker_resolution(
    monkeypatch,
    owner_enabled,
):
    platform = _platform_community_backend()
    platform.enabled = True
    platform.default_run_command = 'default-router --port {{port}}'
    platform.version_configs.root['v1'].run_command = (
        '--workers {{decode_urls | join(",")}}'
    )
    owner = InferenceBackend(
        id=11,
        backend_name=platform.backend_name,
        owner_principal_id=42,
        enabled=owner_enabled,
        default_run_command=None,
        version_configs=VersionConfigDict(
            root={'v2': VersionConfig(image_name='router:v2')}
        ),
    )
    monkeypatch.setattr(
        ib_route,
        '_fetch_visible_backend_rows',
        AsyncMock(return_value=[platform, owner]),
    )
    monkeypatch.setattr(Worker, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=[]))
    response = await ib_route.list_backend_configs(None, _org_ctx(42))
    item = next(
        item for item in response.items if item.backend_name == platform.backend_name
    )
    assert item.enabled is True
    assert item.default_run_command == platform.default_run_command
    assert item.default_command_version == 'v1'
    assert (
        next(
            version for version in item.versions if version.version == 'v1'
        ).run_command
        == platform.version_configs.root['v1'].run_command
    )
    assert set(owner.version_configs.root) == {'v2'}


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_custom_backend_framework_must_use_custom_framework(
    monkeypatch, from_yaml
):
    import yaml

    from gpustack.schemas.inference_backend import InferenceBackendCreate

    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    create = AsyncMock(side_effect=lambda session, backend: backend)
    monkeypatch.setattr(InferenceBackend, "create", create)
    version = {"image_name": "example/ocr:1", "built_in_frameworks": ["cann"]}
    spec = {
        "backend_name": "ascend-ocr-custom",
        "default_version": "v1",
        "version_configs": {"v1": version},
    }

    async def create_from_spec():
        ctx = _all_mode_admin_ctx()
        if from_yaml:
            return await ib_route.create_inference_backend_from_yaml(
                None, ctx, {"content": yaml.safe_dump(spec)}
            )
        return await ib_route.create_inference_backend(
            None, ctx, InferenceBackendCreate.model_validate(spec)
        )

    with pytest.raises(BadRequestException) as error:
        await create_from_spec()
    assert "version_configs.v1.built_in_frameworks" in error.value.message
    assert "custom_framework" in error.value.message
    create.assert_not_awaited()

    version.pop("built_in_frameworks")
    version["custom_framework"] = "cann"
    saved = await create_from_spec()
    assert saved.version_configs.root["v1"].custom_framework == "cann"


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_community_get_put_preserves_frameworks_and_custom_versions(
    monkeypatch, from_yaml
):
    import yaml

    backend = _platform_community_backend()
    backend.version_configs.root["v2"].built_in_frameworks = []
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    ctx = _all_mode_admin_ctx()
    initial = await ib_route.get_inference_backend(None, ctx, backend.id)
    payload = initial.model_dump(mode="json")
    payload["enabled"] = True
    payload["version_configs"]["new-custom"] = {
        "image_name": "example/override:1",
        "custom_framework": "ascend",
    }

    if from_yaml:
        await ib_route.update_inference_backend_from_yaml(
            None, ctx, backend.id, {"content": yaml.safe_dump(payload)}
        )
    else:
        await ib_route.update_inference_backend(
            None, ctx, backend.id, InferenceBackendUpdate.model_validate(payload)
        )
    versions = update.await_args.args[1]["version_configs"].root
    assert versions["v1"].built_in_frameworks == ["vllm"]
    assert versions["v2"].built_in_frameworks == []
    assert versions["new-custom"].custom_framework == "ascend"


@pytest.mark.asyncio
async def test_community_patch_without_version_configs_keeps_user_versions(monkeypatch):
    backend = _platform_community_backend()
    backend.version_configs.root["local-custom"] = VersionConfig(
        image_name="example/local:1", custom_framework="cann"
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)

    await ib_route.update_inference_backend(
        None,
        _all_mode_admin_ctx(),
        backend.id,
        InferenceBackendUpdate(backend_name=backend.backend_name, enabled=True),
    )

    changed = update.await_args.args[1]
    assert "version_configs" not in changed


@pytest.mark.asyncio
async def test_conductor_is_reported_as_a_dedicated_backend(monkeypatch):
    from gpustack.schemas.inference_backend import get_built_in_backend

    builtins = get_built_in_backend()
    conductor = next(
        (row for row in builtins if row.backend_name == 'KV Conductor'), None
    )
    assert conductor is not None
    monkeypatch.setattr(
        ib_route, '_fetch_visible_backend_rows', AsyncMock(return_value=[conductor])
    )
    monkeypatch.setattr(Worker, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=[]))
    deployment = (await ib_route.list_backend_configs(MagicMock(), None)).items
    item = next(row for row in deployment if row.backend_name == 'KV Conductor')
    [version] = item.versions
    assert item.backend_kind == 'kv-conductor'
    assert item.default_version == version.version == '0.1.0'
    assert version.kv_conductor.platform == 'linux/arm64'
