from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import DBAPIError, IntegrityError

from gpustack.api.exceptions import (
    BadRequestException,
    ForbiddenException,
    InternalServerErrorException,
    InvalidException,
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
from gpustack.schemas.models import BackendEnum, BackendSourceEnum, Model
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.schemas.runner_source import RunnerOverrideEntry
from gpustack.schemas.inference_backend_source import normalize_backend_yaml


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'reserved_name',
    [
        'sglang router',
        'vLLM Router',
        'vllm router',
        'sgl-router',
        'SGLang Model Gateway',
        'MindIE-Motor',
        'mindie-motor',
    ],
)
async def test_builtin_pd_router_names_are_reserved(
    monkeypatch,
    reserved_name,
):
    monkeypatch.setattr(ib_route, 'validate_owner_principal', MagicMock())
    session = MagicMock()
    ctx = _all_mode_admin_ctx()
    source_yaml = f'backend_name: {reserved_name}\n'
    with pytest.raises(BadRequestException) as json_create:
        await ib_route.create_inference_backend(
            session, ctx, InferenceBackendCreate(backend_name=reserved_name)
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


@pytest.mark.asyncio
@pytest.mark.parametrize('from_yaml', [False, True])
@pytest.mark.parametrize(
    'name,owner',
    [(' vLlM ', None), (' sgl-router ', None), (' vLLM Router ', 42)],
)
async def test_padded_reserved_names_are_rejected_before_lookup(
    monkeypatch, from_yaml, name, owner
):
    import yaml

    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    ctx = _all_mode_admin_ctx() if owner is None else _org_ctx(owner)
    spec = {'backend_name': name, 'owner_principal_id': owner}
    with pytest.raises(BadRequestException) as error:
        if from_yaml:
            await ib_route.create_inference_backend_from_yaml(
                None, ctx, {'content': yaml.safe_dump(spec)}
            )
        else:
            await ib_route.create_inference_backend(
                None, ctx, InferenceBackendCreate.model_validate(spec)
            )
    assert 'duplicates with built-in backends' in error.value.message
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_engine_name_still_uses_custom_suffix_validation(monkeypatch):
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    with pytest.raises(BadRequestException) as error:
        await ib_route.create_inference_backend(
            None,
            _org_ctx(42),
            InferenceBackendCreate(backend_name=' vLlM ', owner_principal_id=42),
        )
    assert "must end with '-custom'" in error.value.message


@pytest.mark.asyncio
async def test_yaml_backend_name_must_be_a_string():
    with pytest.raises(BadRequestException) as error:
        await ib_route.create_inference_backend_from_yaml(
            None, _all_mode_admin_ctx(), {'content': 'backend_name: 42'}
        )
    assert 'backend_name must be a string' in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize('from_put', [False, True])
@pytest.mark.parametrize(
    'broken, reason, position',
    [
        (
            'default_env:\n  TOKEN: "QAMARKER',
            'found unexpected end of stream',
            'line 3, column 10',
        ),
        ('description: [QAMARKER', "expected ',' or ']'", 'line 2, column 14'),
        (
            'description: {label: QAMARKER',
            "expected ',' or '}'",
            'line 2, column 14',
        ),
        ('description: *QAMARKER', 'found undefined alias', 'line 2, column 14'),
        (
            'description: &QAMARKER a\nhealth_check_path: &QAMARKER b',
            'found duplicate anchor',
            'line 3, column 20',
        ),
        (
            'description: !QAMARKER a',
            'could not determine a constructor for the tag',
            'line 2, column 14',
        ),
        (
            'description: !QAMARKER!x a',
            'found undefined tag handle',
            'line 2, column 14',
        ),
        ('description: "QAMARKER\x07"', 'unacceptable character', 'position'),
    ],
)
async def test_yaml_syntax_error_does_not_echo_the_submitted_content(
    monkeypatch, from_put, broken, reason, position
):
    message = await _submit_broken_yaml(monkeypatch, from_put, broken)

    assert 'QAMARKER' not in message
    assert reason in message
    assert position in message


@pytest.mark.asyncio
@pytest.mark.parametrize('from_put', [False, True])
@pytest.mark.parametrize(
    'broken, reason',
    [
        ('description: 2024-13-45', 'Put it in quotes'),
        ('description: 2024-01-01 25:00:00', 'Put it in quotes'),
        ('version_configs:\n  2024-02-30: {}', 'Put it in quotes'),
        ('description: !!int QAMARKER', 'Put it in quotes'),
        ('description: !!int ""', 'Put it in quotes'),
        ('description: !!float QAMARKER', 'Put it in quotes'),
        ('description: !!bool QAMARKER', 'Put it in quotes'),
        ('description: !!timestamp QAMARKER', 'Put it in quotes'),
        ('description: "\\UFFFFFFFF"', 'Put it in quotes'),
        pytest.param(
            'description: ' + '[' * 5000, 'nested too deeply', id='deep-nesting'
        ),
    ],
)
async def test_yaml_value_that_cannot_be_read_is_a_bad_request(
    monkeypatch, from_put, broken, reason
):
    message = await _submit_broken_yaml(monkeypatch, from_put, broken)

    assert 'QAMARKER' not in message
    assert reason in message


async def _submit_broken_yaml(monkeypatch, from_put: bool, broken: str) -> str:
    """Send the YAML to the create or update route and return the 400 message."""
    ctx = _all_mode_admin_ctx()
    payload = {'content': f'backend_name: my-custom\n{broken}'}
    if from_put:
        backend = InferenceBackend(id=1, backend_name='my-custom')
        monkeypatch.setattr(
            InferenceBackend, 'one_by_id', AsyncMock(return_value=backend)
        )
        call = ib_route.update_inference_backend_from_yaml(None, ctx, 1, payload)
    else:
        call = ib_route.create_inference_backend_from_yaml(None, ctx, payload)

    with pytest.raises(BadRequestException) as error:
        await call
    return error.value.message


def _org_ctx(current_principal_id: int) -> TenantContext:
    """An Org-scoped context (member or admin acting-as an Org)."""
    user = Principal(id=1, name="u1", kind=PrincipalType.USER, is_admin=False)
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=current_principal_id,
        org_role=OrgRole.OWNER,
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
    platform.backend_family = BackendEnum.VLLM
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
        AsyncMock(side_effect=lambda session, obj, **kwargs: obj),
    )

    created, fresh_seeded = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert fresh_seeded is True
    assert created.owner_principal_id == 42
    assert created.backend_source == BackendSourceEnum.COMMUNITY
    assert created.backend_family is None
    assert set(created.version_configs.root.keys()) == {"v1", "v2"}
    assert created.version_configs.root["v1"].image_name == "img:v1"

    # The seed is a deep copy: mutating the Org row must not leak back
    # into the Platform row it inherited from.
    created.version_configs.root["v1"].image_name = "mutated"
    assert platform.version_configs.root["v1"].image_name == "img:v1"


@pytest.mark.asyncio
async def test_redirect_payload_versions_override_platform_versions(monkeypatch):
    """The seed carries every Platform version; the payload is layered over
    it by the update that follows, so Org keys win on collisions without the
    inherited entries the payload omits being dropped."""
    platform = _platform_community_backend()
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_family="SGLang",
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
        AsyncMock(side_effect=lambda session, obj, **kwargs: obj),
    )

    created, fresh_seeded = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )
    layered = ib_route._layer_payload_over_inherited(
        created, backend_in.version_configs
    )

    assert fresh_seeded is True
    assert set(layered.root.keys()) == {"v1", "v2", "v3"}
    assert created.backend_family is BackendEnum.SGLANG
    assert layered.root["v1"].image_name == "org-override:v1"
    assert layered.root["v2"].image_name == "img:v2"


@pytest.mark.asyncio
async def test_backend_family_redirect_cannot_write_before_authorization(monkeypatch):
    backend = _platform_community_backend()
    ctx = _org_ctx(42)
    ctx.org_role = OrgRole.MEMBER
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    create = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    backend_in = InferenceBackendUpdate(
        backend_name=backend.backend_name, backend_family="SGLang"
    )

    with pytest.raises(ForbiddenException):
        await ib_route.update_inference_backend(None, ctx, backend.id, backend_in)
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_backend_family_redirect_cannot_rename_builtin_backend(monkeypatch):
    backend = InferenceBackend(
        id=1,
        backend_name="vLLM",
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    create = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    backend_in = InferenceBackendUpdate(
        backend_name="vendor-custom", backend_family="SGLang"
    )

    with pytest.raises(ForbiddenException):
        await ib_route.update_inference_backend(
            None, _org_ctx(42), backend.id, backend_in
        )
    create.assert_not_awaited()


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

    result, fresh_seeded = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert result is existing
    assert fresh_seeded is False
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

    result, fresh_seeded = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), ctx, platform, backend_in
    )

    assert result is None
    assert fresh_seeded is False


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
    monkeypatch.setattr(Worker, "all_by_fields", AsyncMock(return_value=[]))
    method = "all_by_fields" if failing is Worker else "all"
    monkeypatch.setattr(failing, method, AsyncMock(side_effect=RuntimeError(db_error)))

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
@pytest.mark.parametrize(
    "versions,default,expected",
    [
        (True, "", None),
        (True, "default_version: v2-custom", "v2-custom"),
        (False, "", "v1-custom"),
    ],
)
async def test_yaml_custom_backend_version_selection(
    monkeypatch, versions, default, expected
):
    backend = _custom_backend_with_version(backend_id=41)
    backend.backend_name = "engine-custom"
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    content = "backend_name: engine-custom\ndescription: edited\n"
    if versions:
        content += (
            "version_configs:\n"
            "  v1-custom: {image_name: 'custom:v1'}\n"
            "  v2-custom: {image_name: 'custom:v2'}\n"
        )
    await ib_route.update_inference_backend_from_yaml(
        None, _all_mode_admin_ctx(), backend.id, {"content": content + default}
    )
    changes = update.await_args.args[1]
    assert changes.get("default_version", backend.default_version) == expected


@pytest.mark.asyncio
async def test_delete_backend_fails_closed_when_usage_query_fails(monkeypatch):
    """A failed usage lookup must not be treated as proof that deletion is safe."""
    backend = _custom_backend_with_version(backend_id=41)
    db_error = "usage lookup unavailable"

    monkeypatch.setattr(
        Model,
        "all_by_fields",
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
        AsyncMock(return_value=(None, False)),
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
    monkeypatch.setattr(Worker, 'all_by_fields', AsyncMock(return_value=[]))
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
async def test_kv_conductor_is_not_exposed_as_standalone_backend(monkeypatch):
    from gpustack.schemas.inference_backend import get_built_in_backend

    builtins = get_built_in_backend()
    assert all(row.backend_name != 'KV Conductor' for row in builtins)
    assert {row.backend_name for row in builtins} == {
        'vLLM',
        'SGLang',
        'MindIE',
        'VoxBox',
        'Custom',
        'Dynamo',
    }
    rows = [row for row in builtins if row.backend_name != 'Custom']
    for index, row in enumerate(rows, start=1):
        row.id = index
        row.enabled = True
        row.backend_source = BackendSourceEnum.BUILT_IN

    monkeypatch.setattr(
        ib_route, '_fetch_visible_backend_rows', AsyncMock(return_value=rows)
    )
    monkeypatch.setattr(Worker, 'all_by_fields', AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        ib_route,
        'merge_list_runners',
        lambda *args, **kwargs: ({}, VersionConfigDict(), None),
    )

    management = await ib_route.merge_runner_versions_to_db(MagicMock())
    deployment = (await ib_route.list_backend_configs(MagicMock(), None)).items
    for view in (management, deployment):
        assert all(row.backend_name != 'KV Conductor' for row in view)
        assert {row.backend_name for row in view}.isdisjoint(
            {'vLLM Router', 'sgl-router', 'SGLang Model Gateway', 'MindIE-Motor'}
        )


@pytest.mark.asyncio
async def test_init_built_in_backends_does_not_seed_builtin_pd_routers(
    monkeypatch,
):
    from gpustack.server.controllers import InferenceBackendController

    engine_vllm = InferenceBackend(
        id=1,
        backend_name='vLLM',
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        owner_principal_id=None,
    )
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda _session, query: (
                engine_vllm if query['backend_name'] == 'vLLM' else None
            )
        ),
    )
    create, update = AsyncMock(), AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'create', create)
    monkeypatch.setattr(InferenceBackend, 'update', update)

    await InferenceBackendController()._init_built_in_backends(MagicMock())

    created_names = [call.args[1].backend_name for call in create.await_args_list]
    assert set(created_names) == {'SGLang', 'MindIE', 'VoxBox', 'Dynamo'}
    assert set(created_names).isdisjoint(
        {'vLLM Router', 'sgl-router', 'SGLang Model Gateway', 'MindIE-Motor'}
    )
    update.assert_not_awaited()


def _scoped_backend(
    *,
    backend_id: int,
    owner_principal_id: int,
    backend_name: str = "vLLM",
    version_configs=None,
) -> InferenceBackend:
    return InferenceBackend(
        id=backend_id,
        backend_name=backend_name,
        owner_principal_id=owner_principal_id,
        backend_source=BackendSourceEnum.BUILT_IN,
        version_configs=version_configs,
    )


def _model(
    *,
    name: str,
    owner_principal_id: int,
    backend: str = "vLLM",
    backend_version=None,
    replicas: int = 1,
) -> Model:
    return Model(
        name=name,
        owner_principal_id=owner_principal_id,
        backend=backend,
        backend_version=backend_version,
        replicas=replicas,
    )


def _mock_model_usage(monkeypatch, models):
    def matching_models(fields):
        return [
            model
            for model in models
            if all(getattr(model, key) == value for key, value in fields.items())
        ]

    async def all_by_fields(session, fields, **kwargs):
        return matching_models(fields)

    async def all_by_field(session, field, value, **kwargs):
        return matching_models({field: value})

    monkeypatch.setattr(Model, "all_by_fields", all_by_fields)
    monkeypatch.setattr(Model, "all_by_field", all_by_field)


async def _delete_backend(monkeypatch, backend: InferenceBackend):
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    delete_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "delete", delete_mock)

    await ib_route.delete_inference_backend(
        MagicMock(), _org_ctx(backend.owner_principal_id or 1), backend.id
    )
    return delete_mock


@pytest.mark.asyncio
async def test_delete_scoped_backend_ignores_running_models_of_other_owners(
    monkeypatch,
):
    """Deleting owner 56's scoped row must not be blocked by owner 66's model."""
    backend = _scoped_backend(backend_id=39, owner_principal_id=56)
    _mock_model_usage(
        monkeypatch,
        [_model(name="owner-66-running", owner_principal_id=66)],
    )

    delete_mock = await _delete_backend(monkeypatch, backend)

    delete_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_scoped_backend_blocks_on_running_model_of_same_owner(
    monkeypatch,
):
    """A running model owned by the scoped backend's owner still blocks delete."""
    backend = _scoped_backend(backend_id=40, owner_principal_id=66)
    _mock_model_usage(
        monkeypatch,
        [_model(name="owner-66-running", owner_principal_id=66)],
    )
    delete_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "delete", delete_mock)
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())

    with pytest.raises(BadRequestException) as exc_info:
        await ib_route.delete_inference_backend(MagicMock(), _org_ctx(66), backend.id)

    assert exc_info.value.status_code == 400
    assert "owner-66-running" in exc_info.value.message
    delete_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_platform_custom_backend_checks_models_for_all_owners(
    monkeypatch,
):
    """Platform custom backends retain the global usage check."""
    backend = InferenceBackend(
        id=1,
        backend_name="platform-custom",
        owner_principal_id=None,
        backend_source=BackendSourceEnum.CUSTOM,
    )
    _mock_model_usage(
        monkeypatch,
        [
            _model(
                name="owner-66-running",
                owner_principal_id=66,
                backend="platform-custom",
            )
        ],
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    delete_mock = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "delete", delete_mock)

    with pytest.raises(BadRequestException) as exc_info:
        await ib_route.delete_inference_backend(MagicMock(), _org_ctx(1), backend.id)

    assert exc_info.value.status_code == 400
    assert "owner-66-running" in exc_info.value.message
    delete_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_platform_version_checks_models_for_all_owners(monkeypatch):
    """Platform version removal keeps the global usage check."""
    backend = InferenceBackend(
        id=1,
        backend_name="platform-custom",
        owner_principal_id=None,
        backend_source=BackendSourceEnum.CUSTOM,
        version_configs=VersionConfigDict(
            root={
                "v1-custom": VersionConfig(
                    image_name="custom:v1", built_in_frameworks=None
                )
            }
        ),
    )
    _mock_model_usage(
        monkeypatch,
        [
            _model(
                name="owner-66-running",
                owner_principal_id=66,
                backend="platform-custom",
                backend_version="v1-custom",
            )
        ],
    )

    with pytest.raises(BadRequestException) as exc_info:
        await ib_route._validate_version_removal(
            MagicMock(), backend, VersionConfigDict(root={})
        )

    assert exc_info.value.status_code == 400
    assert "owner-66-running" in exc_info.value.message


@pytest.mark.asyncio
async def test_delete_scoped_backend_without_models_succeeds(monkeypatch):
    """A scoped row with no association in its own owner scope is deletable."""
    backend = _scoped_backend(backend_id=39, owner_principal_id=56)
    _mock_model_usage(monkeypatch, [])

    delete_mock = await _delete_backend(monkeypatch, backend)

    delete_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_remove_scoped_version_blocks_on_same_owner_model(monkeypatch):
    """Removing a scoped custom version checks a running model of that owner."""
    backend = _scoped_backend(
        backend_id=40,
        owner_principal_id=66,
        version_configs=VersionConfigDict(
            root={
                "v1-custom": VersionConfig(
                    image_name="custom:v1", built_in_frameworks=None
                )
            }
        ),
    )
    _mock_model_usage(
        monkeypatch,
        [
            _model(
                name="owner-66-running",
                owner_principal_id=66,
                backend_version="v1-custom",
            )
        ],
    )

    with pytest.raises(BadRequestException) as exc_info:
        await ib_route._validate_version_removal(
            MagicMock(), backend, VersionConfigDict(root={})
        )

    assert exc_info.value.status_code == 400
    assert "owner-66-running" in exc_info.value.message
    assert "v1-custom" in exc_info.value.message


@pytest.mark.asyncio
async def test_remove_scoped_version_ignores_model_of_another_owner(monkeypatch):
    """Another owner's use of the same version must not block removal."""
    backend = _scoped_backend(
        backend_id=40,
        owner_principal_id=66,
        version_configs=VersionConfigDict(
            root={
                "v1-custom": VersionConfig(
                    image_name="custom:v1", built_in_frameworks=None
                )
            }
        ),
    )
    _mock_model_usage(
        monkeypatch,
        [
            _model(
                name="owner-56-running",
                owner_principal_id=56,
                backend_version="v1-custom",
            )
        ],
    )

    await ib_route._validate_version_removal(
        MagicMock(), backend, VersionConfigDict(root={})
    )


def _patch_runner_catalog(monkeypatch, catalog):
    """Stub the catalog read that decides which versions the catalog owns."""
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        ib_route,
        "get_runner_versions_and_configs",
        lambda *args, **kwargs: ({}, VersionConfigDict(root=dict(catalog)), None),
    )


def _built_in_engine_row() -> InferenceBackend:
    """A Platform built-in engine row: its versions are the packaged catalog's,
    stored separately from the user's own, and ``backend_source`` is BUILT_IN."""
    return InferenceBackend(
        id=20,
        backend_name="vLLM",
        owner_principal_id=None,
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        enabled=True,
        version_configs=VersionConfigDict(root={}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_put_cannot_demote_a_built_in_row_source(monkeypatch, from_yaml):
    """``backend_source`` is server-owned: a payload claiming CUSTOM or null
    must not turn a BUILT_IN engine row into one. Otherwise a caller could
    strip the row of its catalog identity and have the suffix rule apply to
    versions the catalog owns."""
    import yaml

    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    ctx = _all_mode_admin_ctx()
    payload = {
        "backend_name": backend.backend_name,
        "description": "edited",
        "backend_source": "custom",
    }

    if from_yaml:
        await ib_route.update_inference_backend_from_yaml(
            MagicMock(), ctx, backend.id, {"content": yaml.safe_dump(payload)}
        )
    else:
        await ib_route.update_inference_backend(
            MagicMock(), ctx, backend.id, InferenceBackendUpdate.model_validate(payload)
        )

    changed = update.await_args.args[1]
    assert changed["backend_source"] == BackendSourceEnum.BUILT_IN
    assert changed["description"] == "edited"


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_put_rejects_a_forged_catalog_marker_on_a_built_in_row(
    monkeypatch, from_yaml
):
    """A version that is not in the catalog cannot dodge the ``-custom`` suffix
    by claiming ``built_in_frameworks``. The marker is stripped after the
    suffix check, so trusting it would let a hand-added version be stored under
    a name the catalog never published."""
    import yaml

    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    _patch_runner_catalog(monkeypatch, {})
    ctx = _all_mode_admin_ctx()
    payload = {
        "backend_name": backend.backend_name,
        "version_configs": {
            "hand-added": {
                "image_name": "example/hand:1",
                "built_in_frameworks": ["vllm"],
            }
        },
    }

    with pytest.raises(BadRequestException) as error:
        if from_yaml:
            await ib_route.update_inference_backend_from_yaml(
                MagicMock(), ctx, backend.id, {"content": yaml.safe_dump(payload)}
            )
        else:
            await ib_route.update_inference_backend(
                MagicMock(),
                ctx,
                backend.id,
                InferenceBackendUpdate.model_validate(payload),
            )
    assert "built_in_frameworks" in error.value.message
    update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_put_accepts_a_genuine_catalog_version_marker(monkeypatch, from_yaml):
    """The catalog's own version may arrive with its marker — that is the
    ``GET /all`` -> ``PUT`` round trip — and must keep the name it was
    published under rather than be rejected for lacking ``-custom``."""
    import yaml

    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    _patch_runner_catalog(
        monkeypatch, {"0.34.0": VersionConfig(built_in_frameworks=["cann", "cuda"])}
    )
    ctx = _all_mode_admin_ctx()
    payload = {
        "backend_name": backend.backend_name,
        "version_configs": {
            "0.34.0": {
                "image_name": "example/vllm:0.34.0",
                "built_in_frameworks": ["cann", "cuda", "rocm"],
            },
        },
    }

    if from_yaml:
        await ib_route.update_inference_backend_from_yaml(
            MagicMock(), ctx, backend.id, {"content": yaml.safe_dump(payload)}
        )
    else:
        await ib_route.update_inference_backend(
            MagicMock(), ctx, backend.id, InferenceBackendUpdate.model_validate(payload)
        )

    versions = update.await_args.args[1]["version_configs"].root
    assert "0.34.0" in versions
    assert versions["0.34.0"].built_in_frameworks is None


@pytest.mark.asyncio
async def test_a_rejected_first_org_write_leaves_no_seeded_row(monkeypatch):
    """The seed is flushed, not committed, so a payload that fails a later
    validation must roll it back rather than leave a half-created Org row the
    next request would silently inherit from."""
    platform = InferenceBackend(
        id=10,
        backend_name="vLLM",
        owner_principal_id=None,
        is_built_in=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        enabled=True,
    )
    # A built-in backend may not pin a default_version; the check runs after
    # the redirect has already seeded the Org row.
    backend_in = InferenceBackendUpdate(
        backend_name="vLLM",
        default_version="0.34.0",
    )

    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=platform))
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    create = AsyncMock(side_effect=lambda session, obj, **kwargs: obj)
    monkeypatch.setattr(InferenceBackend, "create", create)
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)

    with pytest.raises(BadRequestException) as error:
        await ib_route.update_inference_backend(
            MagicMock(), _org_ctx(42), platform.id, backend_in
        )

    assert "cannot have default_version set" in error.value.message
    # The seed was flushed uncommitted; nothing committed it, and the update
    # never ran.
    assert create.await_args.kwargs["auto_commit"] is False
    update.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_concurrent_first_edit_continues_on_the_winner_row(monkeypatch):
    """Two first edits race the lookup, both insert, and the loser hits the
    ``(backend_name, owner_principal_id)`` unique index. It must re-read the
    winner and continue on it instead of surfacing a 500."""
    from sqlalchemy.exc import IntegrityError

    platform = _platform_community_backend()
    winner = InferenceBackend(
        id=77,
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
        InferenceBackend,
        "create",
        AsyncMock(side_effect=IntegrityError("insert", {}, Exception("duplicate"))),
    )
    session = MagicMock()
    session.rollback = AsyncMock()
    # After the rollback the lookup finds the row the winner committed.
    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(side_effect=[None, winner])
    )

    row, fresh_seeded = await ib_route._redirect_global_edit_to_org_row(
        session, _org_ctx(42), platform, backend_in
    )

    session.rollback.assert_awaited_once()
    assert row is winner
    # The row this request writes was created during this request, so its
    # versions are still an inheritance layer the payload must not replace.
    assert fresh_seeded is True


@pytest.mark.asyncio
async def test_first_write_keeps_inherited_versions_the_payload_omits(monkeypatch):
    """The seeded Org row inherits every Platform version. A first PUT that
    echoes only some of them must not drop the rest: nothing re-inherits them
    once the Org row exists, so the payload layers over the inheritance instead
    of replacing it."""
    platform = _platform_community_backend()
    platform.version_configs.root["platform-custom"] = VersionConfig(
        image_name="example/platform:1", custom_framework="cann"
    )
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        version_configs=VersionConfigDict(
            root={"v1": VersionConfig(image_name="org-override:v1")}
        ),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=platform))
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=lambda session, obj, **kwargs: obj),
    )
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    monkeypatch.setattr(
        ib_route, "check_backend_in_use", AsyncMock(return_value=(False, []))
    )

    await ib_route.update_inference_backend(
        MagicMock(), _org_ctx(42), platform.id, backend_in
    )

    written = update.await_args.args[1]["version_configs"].root
    assert set(written) == {"v1", "v2", "platform-custom"}
    assert written["v1"].image_name == "org-override:v1"
    assert written["v2"].image_name == "img:v2"


@pytest.mark.asyncio
async def test_first_write_omitting_an_in_use_inherited_version_is_not_a_removal(
    monkeypatch,
):
    """A first Org PUT that omits an inherited version cannot remove it — the
    write layers the payload over the seed, so the version survives. Checking
    removals against the payload alone rejected a valid edit with "Cannot
    remove version name ..." whenever a model in the Org already pinned that
    inherited version."""
    platform = _platform_community_backend()
    platform.version_configs.root["platform-custom"] = VersionConfig(
        image_name="example/platform:1", custom_framework="cann"
    )
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        # Omits "platform-custom", which a model in this Org is serving on.
        version_configs=VersionConfigDict(
            root={"v1": VersionConfig(image_name="org-override:v1")}
        ),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=platform))
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=lambda session, obj, **kwargs: obj),
    )
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    # The inherited version is in use: a removal check would reject the write.
    monkeypatch.setattr(
        ib_route, "check_backend_in_use", AsyncMock(return_value=(True, ["m1"]))
    )

    await ib_route.update_inference_backend(
        MagicMock(), _org_ctx(42), platform.id, backend_in
    )

    written = update.await_args.args[1]["version_configs"].root
    assert "platform-custom" in written


@pytest.mark.asyncio
async def test_a_non_race_integrity_error_keeps_its_cause(monkeypatch):
    """A NOT NULL / FK violation on the seed is not the concurrent-first-edit
    race and must not be reported as one; the original error stays chained so
    the real constraint failure is diagnosable."""
    from sqlalchemy.exc import IntegrityError

    platform = _platform_community_backend()
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
    )
    cause = Exception("null value in column backend_name violates not-null")
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=IntegrityError("insert", {}, cause)),
    )
    # No winner: not a race, so the retry fails the same way and the error
    # must surface with its cause rather than as a transient conflict.
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    session = MagicMock()
    session.rollback = AsyncMock()

    with pytest.raises(InternalServerErrorException) as error:
        await ib_route._redirect_global_edit_to_org_row(
            session, _org_ctx(42), platform, backend_in
        )

    assert error.value.__cause__ is not None
    assert "not-null" in str(error.value.__cause__)
    assert "Concurrent" not in error.value.message


def test_community_migration_moves_a_frameworkless_source_version():
    """A source version that declares no framework normalizes to ``[]``, which
    still marks it source-owned. The read-time migration must move it into
    ``built_in_version_configs`` like any other catalog version, otherwise it
    stays in ``version_configs`` and reads as a user version."""
    backend = _platform_community_backend()
    # v1 stays a user version; v2 is a source version declaring no framework.
    backend.version_configs.root["v1"].built_in_frameworks = None
    backend.version_configs.root["v1"].custom_framework = "cann"
    backend.version_configs.root["v2"].built_in_frameworks = []
    public = InferenceBackendPublic(**backend.model_dump())

    ib_route._migrate_community_built_in_versions(public)

    assert set(public.version_configs.root) == {"v1"}
    assert set(public.built_in_version_configs) == {"v2"}
    assert public.built_in_version_configs["v2"].built_in_frameworks == []


@pytest.mark.asyncio
async def test_race_loser_keeps_the_winners_in_use_version(monkeypatch):
    """The race loser continues on the winner's row, which may already carry a
    custom version a model pins. Its payload cannot remove that version either,
    so the removal check must stay off on that path too."""
    from sqlalchemy.exc import IntegrityError

    platform = _platform_community_backend()
    winner = InferenceBackend(
        id=77,
        backend_name="my-community",
        owner_principal_id=42,
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        version_configs=VersionConfigDict(
            root={
                "v1": VersionConfig(image_name="img:v1", built_in_frameworks=["vllm"]),
                "winner-custom": VersionConfig(
                    image_name="example/winner:1", custom_framework="cann"
                ),
            }
        ),
    )
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
        backend_source=BackendSourceEnum.COMMUNITY,
        enabled=True,
        # Omits "winner-custom", which the winner's Org is serving on.
        version_configs=VersionConfigDict(
            root={"v1": VersionConfig(image_name="org-override:v1")}
        ),
    )
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=platform))
    # First call: the Org lookup misses. Second: the post-rollback re-read
    # finds the row the winner committed.
    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(side_effect=[None, winner])
    )
    monkeypatch.setattr(
        InferenceBackend,
        "create",
        AsyncMock(side_effect=IntegrityError("insert", {}, Exception("duplicate"))),
    )
    session = MagicMock()
    session.rollback = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    monkeypatch.setattr(
        ib_route, "check_backend_in_use", AsyncMock(return_value=(True, ["m1"]))
    )

    await ib_route.update_inference_backend(
        session, _org_ctx(42), platform.id, backend_in
    )

    written = update.await_args.args[1]["version_configs"].root
    assert "winner-custom" in written
    assert written["v1"].image_name == "org-override:v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_put_accepts_a_frameworkless_catalog_version(monkeypatch, from_yaml):
    """A catalog version that declares no framework normalizes to ``[]``,
    which is still source-owned (see the community migration and the downgrade
    path). The suffix rule must treat it as catalog-owned too, or a valid
    round trip of such a version is rejected for lacking ``-custom``."""
    import yaml

    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    _patch_runner_catalog(
        monkeypatch, {"0.99.0": VersionConfig(built_in_frameworks=[])}
    )
    ctx = _all_mode_admin_ctx()
    payload = {
        "backend_name": backend.backend_name,
        "version_configs": {
            "0.99.0": {"image_name": "example/vllm:0.99.0", "built_in_frameworks": []},
        },
    }

    if from_yaml:
        await ib_route.update_inference_backend_from_yaml(
            MagicMock(), ctx, backend.id, {"content": yaml.safe_dump(payload)}
        )
    else:
        await ib_route.update_inference_backend(
            MagicMock(), ctx, backend.id, InferenceBackendUpdate.model_validate(payload)
        )

    versions = update.await_args.args[1]["version_configs"].root
    assert "0.99.0" in versions


@pytest.mark.asyncio
async def test_put_still_rejects_a_forged_empty_marker(monkeypatch):
    """Treating ``[]`` as catalog-owned must not let a client claim it on a
    version the catalog does not publish."""
    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    _patch_runner_catalog(monkeypatch, {})
    payload = {
        "backend_name": backend.backend_name,
        "version_configs": {
            "hand-added": {"image_name": "example/hand:1", "built_in_frameworks": []},
        },
    }

    with pytest.raises(BadRequestException) as error:
        await ib_route.update_inference_backend(
            MagicMock(),
            _all_mode_admin_ctx(),
            backend.id,
            InferenceBackendUpdate.model_validate(payload),
        )

    assert "built_in_frameworks" in error.value.message
    update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_yaml", [False, True])
async def test_a_catalog_version_put_twice_stays_accepted(monkeypatch, from_yaml):
    """The first PUT clears the marker before storing, so the row — and every
    later GET — no longer carries it. The suffix rule must key off the catalog
    rather than the marker, or the second write of the same version is
    rejected for lacking ``-custom``."""
    import yaml

    backend = _built_in_engine_row()
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=backend))
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    monkeypatch.setattr(ib_route, "assert_org_owned_writable", MagicMock())
    _patch_runner_catalog(
        monkeypatch, {"0.34.0": VersionConfig(built_in_frameworks=["cuda"])}
    )
    ctx = _all_mode_admin_ctx()

    async def put(version_configs):
        payload = {
            "backend_name": backend.backend_name,
            "version_configs": version_configs,
        }
        if from_yaml:
            await ib_route.update_inference_backend_from_yaml(
                MagicMock(), ctx, backend.id, {"content": yaml.safe_dump(payload)}
            )
        else:
            await ib_route.update_inference_backend(
                MagicMock(),
                ctx,
                backend.id,
                InferenceBackendUpdate.model_validate(payload),
            )

    # First write: the marker is present and gets stripped on the way in.
    await put({"0.34.0": {"image_name": "vllm:0.34", "built_in_frameworks": ["cuda"]}})
    # Second write: same version, no marker, as a GET after the first PUT returns it.
    await put({"0.34.0": {"image_name": "vllm:0.34"}})

    assert update.await_count == 2


def _worker_with_gpu_types(*gpu_types: str, has_status: bool = True):
    from types import SimpleNamespace

    if not has_status:
        return SimpleNamespace(status=None)
    return SimpleNamespace(
        status=SimpleNamespace(
            cpu=SimpleNamespace(total=8),
            memory=SimpleNamespace(total=32 * 1024**3),
            gpu_devices=[
                SimpleNamespace(type=gpu_type, vendor=None, arch_family=None)
                for gpu_type in gpu_types
            ],
        )
    )


@pytest.mark.asyncio
async def test_list_backend_configs_filters_custom_backend_versions_by_cluster_gpu_types(
    monkeypatch,
):
    custom_backend = InferenceBackend(
        id=101,
        backend_name="my-custom-vllm",
        is_built_in=False,
        enabled=True,
        backend_source=BackendSourceEnum.CUSTOM,
        default_version="v1-cann",
        version_configs=VersionConfigDict(
            root={
                "v1-cuda": VersionConfig(
                    image_name="custom/vllm:cuda", custom_framework="cuda"
                ),
                "v1-rocm": VersionConfig(
                    image_name="custom/vllm:rocm", custom_framework="rocm"
                ),
                "v1-cann": VersionConfig(
                    image_name="custom/vllm:cann", custom_framework="cann"
                ),
                "v1-cpu": VersionConfig(
                    image_name="custom/vllm:cpu", custom_framework="cpu"
                ),
                "v1-generic": VersionConfig(image_name="custom/vllm:generic"),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route,
        "_fetch_visible_backend_rows",
        AsyncMock(return_value=[custom_backend]),
    )
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))

    response = await ib_route.list_backend_configs(MagicMock(), None)
    item = next(
        entry for entry in response.items if entry.backend_name == "my-custom-vllm"
    )
    assert [v.version for v in item.versions] == ["v1-cuda", "v1-cpu", "v1-generic"]
    assert item.default_version == "v1-cuda"


@pytest.mark.asyncio
async def test_list_backend_configs_filters_custom_versions_on_builtin_backend(
    monkeypatch,
):
    vllm = InferenceBackend(
        id=1,
        backend_name="vLLM",
        is_built_in=True,
        enabled=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        default_version="0.11.0-rocm-custom",
        version_configs=VersionConfigDict(
            root={
                "0.11.0-cuda-custom": VersionConfig(
                    image_name="custom/vllm:0.11.0-cuda", custom_framework="cuda"
                ),
                "0.11.0-rocm-custom": VersionConfig(
                    image_name="custom/vllm:0.11.0-rocm", custom_framework="rocm"
                ),
                "0.11.0-cann-custom": VersionConfig(
                    image_name="custom/vllm:0.11.0-cann", custom_framework="cann"
                ),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route, "_fetch_visible_backend_rows", AsyncMock(return_value=[vllm])
    )
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        ib_route,
        "merge_list_runners",
        lambda *_args, **_kwargs: (
            {},
            VersionConfigDict(
                root={"0.11.0": VersionConfig(built_in_frameworks=["cuda"])}
            ),
            "0.11.0",
        ),
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    item = next(entry for entry in response.items if entry.backend_name == "vLLM")
    assert [v.version for v in item.versions] == ["0.11.0-cuda-custom", "0.11.0"]
    assert item.default_version == "0.11.0"


@pytest.mark.asyncio
async def test_list_backend_configs_mixed_cluster_and_cpu_only_filtering(monkeypatch):
    community = InferenceBackend(
        id=102,
        backend_name="community-multi",
        is_built_in=False,
        enabled=True,
        backend_source=BackendSourceEnum.COMMUNITY,
        version_configs=VersionConfigDict(
            root={
                "v-cuda": VersionConfig(image_name="img:cuda", custom_framework="cuda"),
                "v-rocm": VersionConfig(image_name="img:rocm", custom_framework="rocm"),
                "v-cann": VersionConfig(
                    image_name="img:cann", built_in_frameworks=["cann"]
                ),
                "v-cpu": VersionConfig(image_name="img:cpu", custom_framework="cpu"),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route, "_fetch_visible_backend_rows", AsyncMock(return_value=[community])
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))

    # Mixed CUDA + ROCm cluster keeps cuda, rocm, and cpu; hides cann.
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(
            return_value=[
                _worker_with_gpu_types("cuda"),
                _worker_with_gpu_types("rocm"),
            ]
        ),
    )
    mixed = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in mixed.items[0].versions] == [
        "v-cuda",
        "v-rocm",
        "v-cpu",
    ]

    # CPU-only cluster keeps only cpu.
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types()]),
    )
    cpu_only = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in cpu_only.items[0].versions] == ["v-cpu"]

    # Workers without reported status do not hide configured versions.
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types(has_status=False)]),
    )
    unreported = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in unreported.items[0].versions] == [
        "v-cuda",
        "v-rocm",
        "v-cann",
        "v-cpu",
    ]

    # Pending workers created with WorkerStatus.get_default_status() (cpu=0,
    # memory=0, gpu_devices=[]) also do not hide configured GPU versions.
    from types import SimpleNamespace
    from gpustack.schemas.workers import WorkerStateEnum, WorkerStatus

    pending_worker = SimpleNamespace(
        state=WorkerStateEnum.PENDING,
        status=WorkerStatus.get_default_status(),
    )
    monkeypatch.setattr(
        Worker, "all_by_fields", AsyncMock(return_value=[pending_worker])
    )
    pending = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in pending.items[0].versions] == [
        "v-cuda",
        "v-rocm",
        "v-cann",
        "v-cpu",
    ]


@pytest.mark.asyncio
async def test_list_backend_configs_does_not_readd_rejected_override_from_runners(
    monkeypatch,
):
    """An incompatible configured override sharing a version key with a built-in
    runner must stay excluded (and must not remain default_version)."""
    vllm = InferenceBackend(
        id=1,
        backend_name="vLLM",
        is_built_in=True,
        enabled=True,
        backend_source=BackendSourceEnum.BUILT_IN,
        default_version="0.11.0",
        version_configs=VersionConfigDict(
            root={
                "0.11.0": VersionConfig(
                    image_name="custom/vllm:0.11.0-rocm", custom_framework="rocm"
                ),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route, "_fetch_visible_backend_rows", AsyncMock(return_value=[vllm])
    )
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        ib_route,
        "merge_list_runners",
        lambda *_args, **_kwargs: (
            {},
            VersionConfigDict(
                root={
                    "0.11.0": VersionConfig(built_in_frameworks=["cuda"]),
                    "0.10.2": VersionConfig(built_in_frameworks=["cuda"]),
                }
            ),
            "0.11.0",
        ),
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    item = next(entry for entry in response.items if entry.backend_name == "vLLM")
    assert [v.version for v in item.versions] == ["0.10.2"]
    assert item.default_version == "0.10.2"


@pytest.mark.asyncio
async def test_list_backend_configs_skips_worker_with_unreported_gpu_devices(
    monkeypatch,
):
    """A READY worker that has reported CPU/memory but gpu_devices=None
    (initial registration or GPU detection failure) must not be treated as
    CPU-only and hide GPU-specific configured versions."""
    from types import SimpleNamespace
    from gpustack.schemas.workers import (
        CPUInfo,
        MemoryInfo,
        WorkerStateEnum,
        WorkerStatus,
    )

    custom_backend = InferenceBackend(
        id=1,
        backend_name="my-custom-backend",
        is_built_in=False,
        enabled=True,
        backend_source=BackendSourceEnum.CUSTOM,
        default_version="v-cuda",
        version_configs=VersionConfigDict(
            root={
                "v-cuda": VersionConfig(
                    image_name="custom/cuda:1", custom_framework="cuda"
                ),
                "v-cpu": VersionConfig(
                    image_name="custom/cpu:1", custom_framework="cpu"
                ),
            }
        ),
    )
    partial_worker = SimpleNamespace(
        state=WorkerStateEnum.READY,
        status=WorkerStatus(
            cpu=CPUInfo(total=16),
            memory=MemoryInfo(total=32 * 1024**3),
            gpu_devices=None,
        ),
    )
    monkeypatch.setattr(
        ib_route,
        "_fetch_visible_backend_rows",
        AsyncMock(return_value=[custom_backend]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        Worker, "all_by_fields", AsyncMock(return_value=[partial_worker])
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in response.items[0].versions] == ["v-cuda", "v-cpu"]
    assert response.items[0].default_version == "v-cuda"


@pytest.mark.asyncio
async def test_list_backend_configs_skips_untyped_gpu_devices(monkeypatch):
    """GPU device entries with empty or whitespace-only types do not establish
    a CPU-only inventory and must not hide GPU-specific configured versions."""
    custom_backend = InferenceBackend(
        id=103,
        backend_name="my-untyped-gpu-backend",
        is_built_in=False,
        enabled=True,
        backend_source=BackendSourceEnum.CUSTOM,
        default_version="v-cuda",
        version_configs=VersionConfigDict(
            root={
                "v-cuda": VersionConfig(
                    image_name="custom/cuda:1", custom_framework="cuda"
                ),
                "v-cpu": VersionConfig(
                    image_name="custom/cpu:1", custom_framework="cpu"
                ),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route,
        "_fetch_visible_backend_rows",
        AsyncMock(return_value=[custom_backend]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types("", "   ")]),
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in response.items[0].versions] == ["v-cuda", "v-cpu"]
    assert response.items[0].default_version == "v-cuda"


@pytest.mark.asyncio
async def test_list_backend_configs_clears_default_when_all_versions_filtered(
    monkeypatch,
):
    """When every configured version of a custom/community backend is filtered
    out by cluster GPU types, versions is empty and default_version is None."""
    community = InferenceBackend(
        id=104,
        backend_name="rocm-only-community",
        is_built_in=False,
        enabled=True,
        backend_source=BackendSourceEnum.COMMUNITY,
        default_version="v-rocm",
        version_configs=VersionConfigDict(
            root={
                "v-rocm": VersionConfig(image_name="img:rocm", custom_framework="rocm"),
                "v-cann": VersionConfig(
                    image_name="img:cann", built_in_frameworks=["cann"]
                ),
            }
        ),
    )
    monkeypatch.setattr(
        ib_route, "_fetch_visible_backend_rows", AsyncMock(return_value=[community])
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    assert response.items[0].versions == []
    assert response.items[0].default_version is None


@pytest.mark.asyncio
@pytest.mark.parametrize('from_put', [False, True])
@pytest.mark.parametrize('owner', ['[1]', '{id: 1}', 'not-an-id', '"1"', 'true', '1.5'])
async def test_yaml_owner_must_be_an_integer_or_null(monkeypatch, from_put, owner):
    backend = InferenceBackend(id=1, backend_name='my-custom')
    lookup = AsyncMock(return_value=None)
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    monkeypatch.setattr(InferenceBackend, 'update', update)
    ctx = _all_mode_admin_ctx()
    payload = {'content': f'backend_name: my-custom\nowner_principal_id: {owner}'}

    with pytest.raises(BadRequestException) as error:
        if from_put:
            await ib_route.update_inference_backend_from_yaml(None, ctx, 1, payload)
        else:
            await ib_route.create_inference_backend_from_yaml(None, ctx, payload)

    assert error.value.message == 'owner_principal_id must be an integer or null'
    lookup.assert_not_awaited()
    update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('from_yaml', [False, True])
@pytest.mark.parametrize(
    'owner_id, principal, exists',
    [
        (42, Principal(id=42, name='org', kind=PrincipalType.ORG), True),
        (42, None, False),
        (
            42,
            Principal(
                id=42,
                name='org',
                kind=PrincipalType.ORG,
                deleted_at=datetime.now(timezone.utc),
            ),
            False,
        ),
        # Does not fit the integer column, so it must not reach the database.
        (2**31, Principal(id=42, name='org', kind=PrincipalType.ORG), False),
    ],
)
async def test_create_requires_an_existing_owner(
    monkeypatch, from_yaml, owner_id, principal, exists
):
    monkeypatch.setattr(Principal, 'one_by_id', AsyncMock(return_value=principal))
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    create = AsyncMock(side_effect=lambda session, backend: backend)
    monkeypatch.setattr(InferenceBackend, 'create', create)

    async def create_backend():
        ctx = _all_mode_admin_ctx()
        if from_yaml:
            content = f'backend_name: my-custom\nowner_principal_id: {owner_id}'
            return await ib_route.create_inference_backend_from_yaml(
                None, ctx, {'content': content}
            )
        return await ib_route.create_inference_backend(
            None,
            ctx,
            InferenceBackendCreate(
                backend_name='my-custom', owner_principal_id=owner_id
            ),
        )

    if exists:
        assert (await create_backend()).owner_principal_id == owner_id
        return
    with pytest.raises(InvalidException) as error:
        await create_backend()
    assert error.value.message == f'Principal {owner_id} not found'
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('from_yaml', [False, True])
@pytest.mark.parametrize('from_put', [False, True])
async def test_database_error_is_not_returned(monkeypatch, caplog, from_put, from_yaml):
    failure = AsyncMock(
        side_effect=DBAPIError(
            'INSERT INTO inference_backends', {'env': 'QAMARKER'}, Exception('driver')
        )
    )
    backend = InferenceBackend(id=1, backend_name='my-custom')
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    monkeypatch.setattr(InferenceBackend, 'create', failure)
    monkeypatch.setattr(InferenceBackend, 'update', failure)
    ctx = _all_mode_admin_ctx()
    payload = {'content': 'backend_name: my-custom'}
    backend_in = InferenceBackendUpdate(backend_name='my-custom')

    with pytest.raises(InternalServerErrorException) as error:
        if from_yaml and from_put:
            await ib_route.update_inference_backend_from_yaml(None, ctx, 1, payload)
        elif from_yaml:
            await ib_route.create_inference_backend_from_yaml(None, ctx, payload)
        elif from_put:
            await ib_route.update_inference_backend(None, ctx, 1, backend_in)
        else:
            await ib_route.create_inference_backend(None, ctx, backend_in)

    action = 'update' if from_put else 'create'
    suffix = ' from YAML' if from_yaml else ''
    assert error.value.message == f'Failed to {action} inference backend{suffix}'
    assert 'driver' in caplog.text
    assert 'QAMARKER' not in caplog.text


@pytest.mark.asyncio
async def test_delete_error_is_not_returned(monkeypatch, caplog):
    failure = AsyncMock(
        side_effect=DBAPIError(
            'DELETE FROM inference_backends', {'env': 'QAMARKER'}, Exception('driver')
        )
    )
    backend = InferenceBackend(id=1, backend_name='my-custom')
    monkeypatch.setattr(InferenceBackend, 'one_by_id', AsyncMock(return_value=backend))
    monkeypatch.setattr(InferenceBackend, 'delete', failure)
    monkeypatch.setattr(
        ib_route, 'check_backend_in_use', AsyncMock(return_value=(False, []))
    )

    with pytest.raises(InternalServerErrorException) as error:
        await ib_route.delete_inference_backend(None, _all_mode_admin_ctx(), 1)

    assert error.value.message == 'Failed to delete inference backend'
    assert 'driver' in caplog.text
    assert 'QAMARKER' not in caplog.text


@pytest.mark.asyncio
async def test_failed_org_seed_does_not_log_parameters(monkeypatch, caplog):
    failure = AsyncMock(
        side_effect=IntegrityError(
            'INSERT INTO inference_backends', {'env': 'QAMARKER'}, Exception('driver')
        )
    )
    monkeypatch.setattr(InferenceBackend, 'create', failure)
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', AsyncMock(return_value=None))
    row = InferenceBackend(backend_name='vllm', owner_principal_id=7)

    with pytest.raises(InternalServerErrorException):
        await ib_route._seed_org_row(AsyncMock(), row)

    assert 'driver' in caplog.text
    assert 'QAMARKER' not in caplog.text


@pytest.mark.asyncio
async def test_other_org_seed_error_hides_parameters(monkeypatch):
    failure = AsyncMock(
        side_effect=DBAPIError(
            'INSERT INTO inference_backends', {'env': 'QAMARKER'}, Exception('driver')
        )
    )
    monkeypatch.setattr(InferenceBackend, 'create', failure)
    row = InferenceBackend(backend_name='vllm', owner_principal_id=7)

    with pytest.raises(DBAPIError) as error:
        await ib_route._seed_org_row(AsyncMock(), row)

    assert 'driver' in str(error.value)
    assert 'QAMARKER' not in str(error.value)
    failure.assert_awaited_once()


@pytest.mark.parametrize("model_cls", [InferenceBackendCreate, InferenceBackendUpdate])
@pytest.mark.parametrize("from_json", [False, True])
@pytest.mark.parametrize(
    "owner",
    [True, False, "1", "not-an-id", 1.0, 1.5, [1], {"id": 1}],
)
def test_json_owner_must_be_an_integer_or_null(model_cls, from_json, owner):
    payload = {"backend_name": "my-custom", "owner_principal_id": owner}

    with pytest.raises(ValidationError) as error:
        if from_json:
            model_cls.model_validate_json(json.dumps(payload))
        else:
            model_cls.model_validate(payload)

    assert "owner_principal_id must be an integer or null" in str(error.value)


@pytest.mark.parametrize("model_cls", [InferenceBackendCreate, InferenceBackendUpdate])
@pytest.mark.parametrize("from_json", [False, True])
@pytest.mark.parametrize("owner", [None, 1, 42])
def test_json_owner_accepts_integer_or_null(model_cls, from_json, owner):
    payload = {"backend_name": "my-custom", "owner_principal_id": owner}

    model = (
        model_cls.model_validate_json(json.dumps(payload))
        if from_json
        else model_cls.model_validate(payload)
    )

    assert model.owner_principal_id == owner
