"""Request-boundary validations for model create/update."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from gpustack.api.exceptions import BadRequestException, register_handlers
from gpustack.routes import models
from gpustack.routes import models as models_routes
from gpustack.routes.models import _validate_categories_update
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    LoraListEntry,
    Model,
    ModelUpdate,
    ModelCreate,
    RequestPriorityModeEnum,
    SourceEnum,
)
from gpustack.server.deps import get_session, get_tenant_context


@pytest.fixture(autouse=True)
def no_seeded_run_commands(monkeypatch):
    """The commands the backend versions seed are a database read; here the
    deployment's own words are all the gateway reads, as where none is
    loaded."""

    async def none(session, model, owner_principal_id=None, *, cached=True):
        return {}

    monkeypatch.setattr(models_routes, "load_model_backend_seeds", none)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["31231213", "3-model", "1", "org/model", "-model", "model_", "model\n"]
)
async def test_invalid_auto_route_name_returns_422_before_persistence(
    monkeypatch, name
):
    message = await _invalid_create_message(monkeypatch, name=name, backend="vLLM")
    assert "name must start with a letter," in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields", [{}, {"backend": None}, {"backend": ""}, {"backend": " \t\n"}]
)
async def test_create_requires_a_backend_before_persistence(monkeypatch, fields):
    message = await _invalid_create_message(monkeypatch, name="qwen", **fields)
    assert "backend" in message


async def _invalid_create_message(monkeypatch, **fields):
    session = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    ctx = SimpleNamespace(current_principal_id=1)
    persist = AsyncMock(side_effect=AssertionError("must not persist invalid input"))
    monkeypatch.setattr(models_routes, "_persist_model_create", persist)
    monkeypatch.setattr(models_routes, "_check_model_create", AsyncMock())
    monkeypatch.setattr(
        models_routes, "_resolve_target_org", AsyncMock(return_value=(1, None))
    )
    app = FastAPI()
    app.include_router(models_routes.router, prefix="/v2/models")
    register_handlers(app)
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v2/models",
            json={
                **fields,
                "source": "local_path",
                "local_path": "/models/qwen",
                "enable_model_route": True,
            },
        )

    assert response.status_code == 422
    persist.assert_not_awaited()
    session.commit.assert_not_awaited()
    return response.json()["message"]


def _update(categories) -> ModelUpdate:
    # model_validate (not plain construction) so ``model_fields_set`` says
    # the field was explicitly supplied, the way a request body does.
    return ModelUpdate.model_validate(_payload(categories))


def _payload(categories) -> dict:
    return {
        "name": "m",
        "source": "huggingface",
        "huggingface_repo_id": "x/y",
        "categories": categories,
    }


def _stored(categories) -> Model:
    return Model(id=1, name="m", categories=categories)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter",
    [
        {"local_path": "/models/base", "lora_repo_name": "/models/adapter"},
        {"lora_repo_name": "/models/base"},
        {"local_path": "/models/base/"},
    ],
)
async def test_local_lora_cannot_use_base_directory(adapter):
    model = ModelCreate(
        name="base",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/base",
        backend="vLLM",
        lora_list=[LoraListEntry(lora_name="v5", source="local_path", **adapter)],
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model)
    assert "v5" in error.value.message
    assert "different local path" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("as_dict", [False, True])
async def test_local_lora_checks_stored_adapters_on_base_path_update(as_dict):
    adapter = LoraListEntry(
        lora_name="base:v5", source="local_path", local_path="/models/v5"
    )
    stored = Model(
        id=1,
        name="base",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/base",
        backend="vLLM",
        lora_list=[adapter.model_dump() if as_dict else adapter],
    )
    update = ModelUpdate(name="base", source="local_path", local_path="/models/v5")
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), update, stored=stored)
    assert "different local path" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,repo_field,file_field",
    [
        ("huggingface", "huggingface_repo_id", "huggingface_filename"),
        ("model_scope", "model_scope_model_id", "model_scope_file_path"),
    ],
)
@pytest.mark.parametrize(
    "base_file,adapter_file,conflict",
    [
        ("base.safetensors", "base.safetensors", True),
        ("base.safetensors", "adapter.safetensors", False),
        (None, "", True),
        ("", None, True),
        (None, "adapter.safetensors", False),
    ],
)
async def test_remote_lora_must_use_different_source(
    source, repo_field, file_field, base_file, adapter_file, conflict
):
    model = ModelCreate(
        name="base",
        source=source,
        backend="vLLM",
        lora_list=[
            {
                "lora_name": "v5",
                "source": source,
                "lora_repo_name": "org/model",
                file_field: adapter_file,
            }
        ],
        **{repo_field: "org/model", file_field: base_file},
    )
    if conflict:
        with pytest.raises(BadRequestException) as error:
            await models.validate_model_in(MagicMock(), model)
        assert "different source" in error.value.message
    else:
        await models.validate_model_in(MagicMock(), model)


@pytest.mark.asyncio
@pytest.mark.parametrize("update", [False, True], ids=["create", "update"])
@pytest.mark.parametrize(
    "base,adapter_source,message",
    [
        (
            {"source": "local_path", "local_path": "/models/base"},
            "unknown",
            "Unsupported LoRA source: unknown",
        ),
        (
            {"source": "huggingface", "huggingface_repo_id": "org/base"},
            "local_path",
            "is required for local_path LoRA entries",
        ),
        (
            {"source": "model_scope", "model_scope_model_id": "org/base"},
            "local_path",
            "is required for local_path LoRA entries",
        ),
    ],
    ids=["unknown-source", "hf-missing-local-path", "ms-missing-local-path"],
)
async def test_invalid_lora_source_returns_400(base, adapter_source, message, update):
    model = ModelCreate(
        name="base",
        backend="vLLM",
        lora_list=[LoraListEntry(lora_name="adapter", source=adapter_source)],
        **base,
    )
    if update:
        stored = Model(id=1, **model.model_dump())
        incoming = ModelUpdate(name=model.name, replicas=2, **base)
    else:
        stored = None
        incoming = model

    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), incoming, stored=stored)

    assert error.value.status_code == 400
    assert message in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_source", ["unknown", "local_path"])
@pytest.mark.parametrize(
    "backend,declared_family,supports_lora",
    [
        ("Custom", None, False),
        ("independent", None, False),
        ("VoxBox", None, False),
        ("vllm", None, True),
        ("sglang", None, True),
        ("mindie", None, True),
        ("custom-vllm", BackendEnum.VLLM, True),
        ("custom-sglang", BackendEnum.SGLANG, True),
    ],
)
async def test_sparse_replica_update_validates_lora_by_backend_family(
    backend, declared_family, supports_lora, adapter_source
):
    base = {"name": "base", "source": "huggingface", "huggingface_repo_id": "org/base"}
    adapter = LoraListEntry(lora_name="base:adapter", source=adapter_source)
    stored = Model(id=1, backend=backend, lora_list=[adapter], **base)
    incoming = ModelUpdate(replicas=2, **base)
    backend_families = {backend: declared_family} if declared_family else {}

    if supports_lora:
        with pytest.raises(BadRequestException) as error:
            await models.validate_model_in(
                MagicMock(), incoming, stored=stored, backend_families=backend_families
            )
        assert error.value.status_code == 400
        assert "LoRA" in error.value.message
    else:
        await models.validate_model_in(
            MagicMock(), incoming, stored=stored, backend_families=backend_families
        )
        assert "lora_list" not in incoming.model_fields_set
        assert stored.lora_list == [adapter]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"replicas": 1},
        {"local_path": "/models/base/"},
        {
            "lora_list": [
                {
                    "lora_name": "new",
                    "source": "local_path",
                    "local_path": "/models/base",
                }
            ]
        },
    ],
    ids=["start", "base-path", "adapter"],
)
async def test_manual_stop_requires_unchanged_legacy_lora_config(change):
    stored = Model(
        id=1,
        name="base",
        source="local_path",
        local_path="/models/base",
        backend="vLLM",
        replicas=0 if change.get("replicas") else 1,
        lora_list=[
            LoraListEntry(
                lora_name="base:adapter", source="local_path", local_path="/models/base"
            )
        ],
    )
    payload = {
        "name": "base",
        "source": "local_path",
        "local_path": "/models/base",
        "replicas": 0,
        "pd_plan_commit": None,
    }
    incoming = ModelUpdate.model_validate(payload | change)

    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), incoming, stored=stored)

    assert "different local path" in error.value.message


@pytest.mark.asyncio
async def test_local_lora_uses_explicit_adapter_path_and_ignores_remote_paths():
    model = ModelUpdate(
        name="base",
        source="local_path",
        local_path="/models/base",
        backend="vLLM",
        lora_list=[
            LoraListEntry(
                lora_name="v5",
                source="local_path",
                local_path="/models/v5",
                lora_repo_name="/models/base",
            ),
            LoraListEntry(
                lora_name="remote",
                source="huggingface",
                local_path="/models/base",
                lora_repo_name="org/adapter",
            ),
        ],
    )
    await models.validate_model_in(MagicMock(), model)
    assert model.lora_list[0].local_path == "/models/v5"
    assert model.lora_list[0].lora_name == "base:v5"


@pytest.mark.parametrize(
    "update_categories,stored_categories",
    [
        # An unchanged echo passes — including the legacy free-form values
        # internal whole-object PUTs round-trip on every write.
        (["vqa"], ["vqa"]),
        # A change to known values passes.
        (["decision"], ["llm"]),
        ([], ["llm"]),
    ],
)
def test_unchanged_or_known_categories_pass(update_categories, stored_categories):
    _validate_categories_update(_update(update_categories), _stored(stored_categories))


def test_change_to_unknown_category_rejected():
    with pytest.raises(BadRequestException):
        _validate_categories_update(_update(["Decision"]), _stored(["llm"]))


def test_legacy_echo_passes_while_a_change_is_rejected():
    # The stored row holds a pre-whitelist value: keeping it must not block
    # the row's own updates, fixing it must go through known values only.
    stored = _stored(["vqa"])
    _validate_categories_update(_update(["vqa"]), stored)
    with pytest.raises(BadRequestException):
        _validate_categories_update(_update(["vqa", "decisions"]), stored)
    _validate_categories_update(_update(["llm"]), stored)


def test_absent_categories_field_passes():
    # A sparse update that does not touch categories says nothing about
    # them — nothing to validate.
    sparse = ModelUpdate.model_validate(
        {k: v for k, v in _payload(["llm"]).items() if k != "categories"}
        | {"replicas": 2}
    )
    _validate_categories_update(sparse, _stored(["vqa"]))


def test_create_schema_still_rejects_unknown_category():
    # The create-side half of the boundary stays in the schema: fresh
    # values with no stored row to compare against.
    from gpustack.schemas.models import ModelCreate

    with pytest.raises(ValidationError, match="Invalid category"):
        ModelCreate(backend="vLLM", **_payload(["Decision"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other", ["--data-parallel-multi-port-external-lb", "--data-parallel-hybrid-lb"]
)
async def test_vllm_conflicting_load_balancing_is_rejected_before_scheduling(
    monkeypatch, other
):
    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    model = ModelCreate(
        name="moe",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/moe",
        backend="vLLM",
        backend_parameters=["--data-parallel-external-lb", other],
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model)
    assert "load balancing" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameter', ['--headless', '--api-server-count=0', '--pcp=2', '--dp=1', '-dpn=0']
)
async def test_multi_port_external_invalid_parameters_are_rejected_before_scheduling(
    monkeypatch, parameter
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='moe',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/moe',
        backend='vLLM',
        backend_parameters=['-dpm', parameter],
    )
    with pytest.raises(BadRequestException):
        await models.validate_model_in(MagicMock(), model)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi-port-external'])
@pytest.mark.parametrize(
    'uds', [['--uds', '/tmp/model.sock'], ['--uds=/tmp/model.sock']]
)
async def test_managed_http_modes_reject_uds_before_scheduling(monkeypatch, mode, uds):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='moe',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/moe',
        backend='vLLM',
        backend_parameters=[f'--data-parallel-{mode}-lb', *uds],
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model)
    assert '--uds' in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi-port-external'])
async def test_manual_dp_preserves_native_parameters_without_managed_validation(
    monkeypatch, mode
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='manual',
        source='local_path',
        local_path='/models/moe',
        backend='vLLM',
        backend_parameters=[f'--data-parallel-{mode}-lb', '--uds=/tmp/model.sock'],
        env={'GPUSTACK_MANUAL_DP': '1'},
    )
    await models.validate_model_in(MagicMock(), model)


@pytest.mark.parametrize('backend', ['SGLang', 'custom'])
def test_manual_dp_rejects_other_backends(backend):
    model = ModelCreate(
        name='manual',
        source='local_path',
        local_path='/models/moe',
        backend=backend,
        env={'GPUSTACK_MANUAL_DP': '1'},
    )
    with pytest.raises(BadRequestException) as exc:
        models._validate_manual_dp_config(model)
    assert 'ordinary vLLM' in exc.value.message


@pytest.mark.parametrize('role_env', [False, True])
def test_manual_dp_rejects_pd_and_role_environment(role_env):
    from gpustack.schemas.models import RoleSpec

    model = ModelCreate(
        name='manual',
        source='local_path',
        local_path='/models/moe',
        backend='vLLM',
        env={} if role_env else {'GPUSTACK_MANUAL_DP': '1'},
        roles=[
            RoleSpec(
                name='prefill', env={'GPUSTACK_MANUAL_DP': '1'} if role_env else {}
            )
        ],
    )
    with pytest.raises(BadRequestException) as exc:
        models._validate_manual_dp_config(model)
    assert 'ordinary vLLM' in exc.value.message


def test_manual_dp_uses_merged_environment_for_sparse_updates():
    stored = Model(id=1, name='manual', backend='vLLM', env={'GPUSTACK_MANUAL_DP': '1'})
    assert models._validate_manual_dp_config(
        ModelUpdate(
            name='manual', source='local_path', local_path='/models/moe', replicas=2
        ),
        stored,
    )
    assert not models._validate_manual_dp_config(
        ModelUpdate(
            name='manual', source='local_path', local_path='/models/moe', env={}
        ),
        stored,
    )


def test_sparse_effective_spec_keeps_stored_values_for_omitted_fields():
    from gpustack.schemas.models import PlacementStrategyEnum
    from gpustack.validation.pd.common import effective_model_spec

    stored = Model(
        id=1,
        name="example",
        replicas=0,
        worker_selector={"zone": "inference"},
        placement_strategy=PlacementStrategyEnum.BINPACK,
        description="keep unless explicitly cleared",
    )
    request = ModelUpdate(
        name="example",
        source="local_path",
        local_path="/models/example",
        description=None,
    )
    effective = effective_model_spec(request, stored)

    assert effective.replicas == 0
    assert effective.worker_selector == {"zone": "inference"}
    assert effective.placement_strategy == PlacementStrategyEnum.BINPACK
    assert effective.description is None
    assert "replicas" not in request.model_fields_set


@pytest.mark.asyncio
@pytest.mark.parametrize('env', [{}, None, {'GPUSTACK_MANUAL_DP': '0'}])
@pytest.mark.parametrize(
    'parameters,message',
    [
        (['--data-parallel-external-lb', '--uds=/tmp/model.sock'], '--uds'),
        (
            ['--data-parallel-external-lb', '--data-parallel-hybrid-lb'],
            'load balancing',
        ),
        (['--data-parallel-multi-port-external-lb', '--dp=1'], 'data-parallel-size'),
    ],
)
async def test_disabling_manual_dp_validates_stored_parameters(
    monkeypatch, env, parameters, message
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    stored = Model(
        id=1,
        name='manual',
        backend='vLLM',
        backend_parameters=parameters,
        env={'GPUSTACK_MANUAL_DP': '1'},
    )
    update = ModelUpdate(
        name='manual', source='local_path', local_path='/models/moe', env=env
    )
    fields = update.model_fields_set.copy()

    with pytest.raises(BadRequestException) as exc:
        await models.validate_model_in(MagicMock(), update, stored=stored)

    assert message in exc.value.message
    assert update.model_fields_set == fields
    assert update.backend_parameters is None
    assert stored.env == {'GPUSTACK_MANUAL_DP': '1'}
    assert stored.backend_parameters == parameters


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'patch', [{'replicas': 2}, {'env': {}, 'backend_parameters': []}]
)
async def test_manual_dp_updates_validate_the_effective_parameter_override(
    monkeypatch, patch
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    stored = Model(
        id=1,
        name='manual',
        backend='vLLM',
        backend_parameters=['--data-parallel-external-lb', '--uds=/tmp/model.sock'],
        env={'GPUSTACK_MANUAL_DP': '1'},
    )
    update = ModelUpdate(
        name='manual', source='local_path', local_path='/models/moe', **patch
    )
    fields = update.model_fields_set.copy()

    await models.validate_model_in(MagicMock(), update, stored=stored)

    assert update.model_fields_set == fields


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameters,categories',
    [
        (['--policy=random'], None),
        (['--ep-size=8', '--policy=cache_aware'], None),
        (['--enable-dp-attention', '--dp-size=1', '--policy=random'], None),
        (['--dp=4', '--policy=consistent_hashing'], None),
        (['--dp=4', '--policy'], None),
        (['--dp=4', '--policy=random'], ['image']),
    ],
)
async def test_sglang_policy_requires_supported_paired_smg(
    monkeypatch, parameters, categories
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='sg',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=parameters,
        categories=categories or [],
    )
    with pytest.raises(BadRequestException):
        await models.validate_model_in(MagicMock(), model)


@pytest.mark.parametrize(
    'parameters',
    [
        ['--dp=4', '--policy=random'],
        ['--enable-dp-attention', '--dp-size=4', '--policy=manual'],
        ['--ep-size=8', '--dp-size=2', '--policy=cache_aware'],
    ],
)
def test_sglang_valid_policy_preserves_saved_argv(parameters):
    model = ModelCreate(
        name='sg',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=list(parameters),
    )
    models._validate_sglang_smg_policy(model)
    assert model.backend_parameters == parameters


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'version,policy',
    [
        (None, '--dp-rank-policy=round_robin'),
        ('', '--dp-rank-policy least_in_flight'),
        (None, '--policy=least_in_flight'),
        (None, '--policy=cache_aware'),
        (None, '--policy=session_aware --session-id-header=session-id'),
        (None, '--policy=cache_aware --dp-rank-policy=least_tokens'),
        (None, '--policy=cache_aware --policy=manual'),
    ],
)
async def test_sglang_auto_defers_policy_compatibility(monkeypatch, version, policy):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='sg',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version=version,
        backend_parameters=['--dp=2', policy],
    )
    await models.validate_model_in(MagicMock(), model)
    assert model.backend_parameters == ['--dp=2', policy]


@pytest.mark.parametrize(
    'version,image,policy',
    [
        (None, None, '--dp-rank-policy=random'),
        (None, None, '--policy=invalid'),
        ('0.5.23', None, '--dp-rank-policy=round_robin'),
        ('0.5.23', None, '--policy=least_in_flight'),
        ('1.0.0-custom', None, '--dp-rank-policy=round_robin'),
        (None, 'custom/sglang', '--policy=least_in_flight'),
        ('1.0.0', 'custom/sglang', '--dp-rank-policy=round_robin'),
        ('0.5.23', None, '--policy=session_aware'),
        ('0.5.23', None, '--dp-rank-policy=least_tokens'),
        (None, 'custom/sglang:1.0.0', '--dp-rank-policy=least_tokens'),
        (None, 'vendor/runner:cuda13.0-sglang1.0.0', '--policy=least_in_flight'),
    ],
)
def test_sglang_policy_respects_explicit_image_and_version(version, image, policy):
    model = ModelCreate(
        name='sg',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_version=version,
        image_name=image,
        backend_parameters=['--dp=2', policy],
    )
    with pytest.raises(BadRequestException):
        models._validate_sglang_smg_policy(model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'options,message',
    [
        (['--policy=manual', '--dp-rank-policy=round_robin'], 'manual'),
        (['--served-model-name=other'], '--served-model-name'),
    ],
)
async def test_sglang_auto_rejects_incompatible_options(monkeypatch, options, message):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelCreate(
        name='sg',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=2', *options],
    )
    with pytest.raises(BadRequestException) as exc:
        await models.validate_model_in(MagicMock(), model)
    assert message in exc.value.message


@pytest.mark.parametrize(
    "parallelism,options,expected",
    [
        (["--dp-size=2"], [], "least_in_flight"),
        (["--tp=2", "--attn-dp-size=2"], ["--policy round_robin"], "round_robin"),
        (["--dp=2"], ["--dp-rank-policy=round_robin"], "round_robin"),
        (["--dp=2"], ["--dp-rank-policy", "least_in_flight"], "least_in_flight"),
        (
            ["--dp=2"],
            ["--policy=least_in_flight --dp-rank-policy=round_robin"],
            "round_robin",
        ),
        (["--dp-size=2"], ["--policy=cache_aware"], "least_in_flight"),
        (
            ["--tp=2", "--attn-dp-size=2"],
            ["--policy=session_aware --session-id-header=session-id"],
            "least_in_flight",
        ),
        (["--dp=2"], ["--dp-rank-policy=least_tokens"], "least_tokens"),
        (
            ["--dp=2"],
            ["--dp-rank-policy=least_tokens", "--policy=cache_aware"],
            "least_tokens",
        ),
    ],
)
@pytest.mark.parametrize(
    "version,image",
    [("1.0.0", None), (None, "docker.io/gpustack/runner:cuda13.0-sglang1.0.0")],
)
def test_sglang_native_rank_policy(parallelism, options, expected, version, image):
    from gpustack.utils.model_instance_workers import parse_sglang_routing

    parameters = parallelism + options
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version=version,
        image_name=image,
        backend_parameters=list(parameters),
    )
    models._validate_sglang_smg_policy(model)
    engine, routing = parse_sglang_routing(parameters, native=True)
    assert engine == parallelism
    assert routing.rank_policy == expected
    assert model.backend_parameters == parameters
    assert model.image_name == image and model.backend_version == version


@pytest.mark.parametrize(
    "options,policy,rank,chat",
    [
        (
            "--dp-rank-policy=least_tokens --chat-routing legacy",
            None,
            "least_tokens",
            "legacy",
        ),
        (
            "--policy=cache_aware --dp-rank-policy round_robin",
            "cache_aware",
            "round_robin",
            "reorg",
        ),
        (
            "--dp-rank-policy round_robin --policy=cache_aware",
            "cache_aware",
            "round_robin",
            "reorg",
        ),
        (
            "--dp-rank-policy=least_in_flight --policy=round_robin",
            None,
            "round_robin",
            None,
        ),
    ],
)
def test_sglang_native_policy_and_rank_order(options, policy, rank, chat):
    from gpustack.utils.model_instance_workers import parse_sglang_routing

    engine, routing = parse_sglang_routing(
        ["--dp=2", options, "--schedule-policy=lpm"], native=True
    )
    assert engine == ["--dp=2", "--schedule-policy=lpm"]
    assert (routing.policy, routing.rank_policy, routing.chat_routing) == (
        policy,
        rank,
        chat,
    )


@pytest.mark.parametrize(
    "parameters,message",
    [
        (["--dp=2", "--dp-rank-policy=cache_aware"], "--policy=cache_aware"),
        (["--dp=2", "--policy=manual"], "manual"),
        (["--dp=2", "--policy=random"], "random"),
        (["--dp=2", "--policy=power_of_two"], "power_of_two"),
        (["--dp=2", "--policy=least_tokens"], "--dp-rank-policy=least_tokens"),
        (["--dp=2", "--session-id-header=session-id"], "session_aware"),
        (["--dp=2", "--policy=cache_aware --session-id-header=x-id"], "session_aware"),
        (["--dp=2", "--policy=session_aware --session-id-header=x:id"], "header"),
        (["--dp=2", "--policy=cache_aware --policy=session_aware"], "--policy"),
        (["--dp=2", "--policy=round_robin --policy=cache_aware"], "--dp-rank-policy"),
        (["--dp=2", "--policy=cache_aware --chat-routing=legacy"], "reorg"),
        (["--dp=2", "--chat-routing=arbitrary"], "--chat-routing"),
        (["--dp=2", "--policy=session_aware --session-id-header="], "nonempty"),
        (["--dp=2", "--policy=cache_aware --disable-radix-cache"], "radix"),
        (["--dp=2", "--policy=cache_aware --skip-tokenizer-init"], "tokenizer"),
        (["--dp=2", "--policy=cache_aware --tokenizer-path=/other"], "tokenizer"),
        (
            ["--dp=2", "--dp-rank-policy=least_tokens --kv-events-config={}"],
            "kv-events",
        ),
        (
            ["--dp=2", "--dp-rank-policy=least_tokens --load-publish-endpoint=off"],
            "load-publish",
        ),
        (["--dp-rank-policy=round_robin"], "multi-rank"),
        (["--enable-dp-attention"], "Remove --enable-dp-attention"),
        (["--dp=2", "--enable-dp-attention"], "--attn-dp-size 2"),
        (["--dp=2", "--attn-dp-size=2"], "--attn-dp-size"),
        (["--dp=2", "--nnodes=2"], "multi-node data parallel"),
        (["--tp=2", "--attn-dp-size=4"], "must be divisible"),
        (["--tp-size=2 --attn-dp-size=2 --attn-cp-size=2"], "must be divisible"),
        (["--tp=2", "--attn-cp-size=0"], "must be positive"),
        (
            ["--tensor-parallel-size=2", "--attention-context-parallel-size=4"],
            "must be divisible",
        ),
    ],
)
def test_sglang_native_rejects_incompatible_configuration(parameters, message):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version="1.0.0",
        backend_parameters=parameters,
    )
    with pytest.raises(BadRequestException) as exc:
        models._validate_sglang_smg_policy(model)
    assert message in exc.value.message
    if message == 'multi-rank':
        assert '--dp-rank-policy' in exc.value.message
    models._validate_sglang_smg_policy(model, stopping_only=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,policy,command,error",
    [
        ("1.0.0", "--policy=cache_aware", "--nnodes=2", "one worker"),
        (None, "--dp-rank-policy=least_tokens", "--nnodes=2", "one worker"),
        ("1.0.0", "--policy=session_aware", "--nnodes=2", None),
        ("0.5.23", "--policy=cache_aware", "--nnodes=2", None),
        ("1.0.0", "--policy=cache_aware", "--kv-events-config={}", "kv-events"),
        ("1.0.0", "--policy=cache_aware", "--tokenizer-revision=dev", "tokenizer"),
        ("1.0.0", "--policy=cache_aware", "--chat-template 'text --tokenizer'", None),
        ("1.0.0", "--policy=cache_aware", "--chat-routing=reorg", "Backend Parameters"),
        ("1.0.0", "--dp-rank-policy=least_tokens", "--tokenizer-path=/other", None),
        ("1.0.0", "--policy=cache_aware --nnodes 1", "--nnodes 2", None),
    ],
)
async def test_sglang_managed_routing_checks_effective_engine_command(
    version, policy, command, error
):
    from gpustack.scheduler import evaluator

    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        backend_version=version,
        run_command=command,
        backend_parameters=["--tp=2 --attn-dp-size=2", policy],
        scheduler_validation="warn",
    )
    session = MagicMock()
    if error:
        with pytest.raises(BadRequestException) as exc:
            await models.validate_model_in(session, model, backend_families={})
        assert error in exc.value.message
    else:
        await models.validate_model_in(session, model, backend_families={})
    accepted, messages = await evaluator.evaluate_model_input(
        session, model, backend_families={}
    )
    assert accepted == (error is None), messages
    if error:
        assert messages == [exc.value.message]


@pytest.mark.parametrize("version", ["0.5.15", "0.5.23", "1.0.0-custom", None])
def test_sglang_independent_dp_explicit_nodes(version):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version=version,
        backend_parameters=["--tp=2", "--dp=2", "--nnodes=2"],
    )
    with pytest.raises(BadRequestException) as error:
        models._validate_sglang_smg_policy(model)
    assert "multi-node data parallel" in error.value.message
    assert "--attn-dp-size" not in error.value.message
    model.backend_parameters.append("--enable-dp-attention")
    models._validate_sglang_smg_policy(model)
    model.backend_parameters.pop()
    model.run_command = "--model-path {{model_path}} --enable-dp-attention"
    models._validate_sglang_smg_policy(model)
    assert "--enable-dp-attention" not in model.backend_parameters


@pytest.mark.parametrize(
    "version,image",
    [
        (None, None),
        ("0.5.21", None),
        ("1.0.0-custom", None),
        ("1.0.0", "vendor/custom"),
    ],
)
def test_sglang_defers_attention_layout_for_legacy_or_unknown_engine(version, image):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version=version,
        image_name=image,
        backend_parameters=["--tp=2", "--attn-cp-size=4"],
    )
    models._validate_sglang_smg_policy(model)


@pytest.mark.parametrize("version", ["0.5.22", "0.5.23", "1.0.0"])
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_sglang_pd_checks_effective_engine_parameters(role, version):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version=version,
        backend_parameters=["--tp=2", "--attn-dp-size=2"],
        disaggregation={"mode": "sglang-mooncake"},
        roles=[{"name": name} for name in ("prefill", "decode", "router")],
    )
    member = next(r for r in model.roles if r.name == role)
    member.backend_parameters = ["--tp=2", "--dp=2", "--attn-dp-size=2"]
    with pytest.raises(BadRequestException) as error:
        models._validate_sglang_smg_policy(model)
    assert "cannot combine" in error.value.message

    member.scheduler_validation = "warn"
    warnings = []
    models._validate_sglang_smg_policy(model, validation_warnings=warnings)
    assert len(warnings) == 1
    assert warnings[0].startswith(f"{role}: ") and "cannot combine" in warnings[0]
    member.scheduler_validation = "strict"
    member.backend_parameters.append("--data-parallel-size=1")
    models._validate_sglang_smg_policy(model)
    member.backend_parameters = ["--tp=2", "--dp=2", "--enable-dp-attention"]
    if version == "1.0.0":
        with pytest.raises(BadRequestException) as error:
            models._validate_sglang_smg_policy(model)
        assert "--attn-dp-size 2" in error.value.message
    else:
        models._validate_sglang_smg_policy(model)


@pytest.mark.parametrize("version", ["0.5.22", "0.5.23", "1.0.0"])
def test_sglang_prefill_cp_defers_only_the_engine_derived_width(version):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version=version,
        backend_parameters=["--tp=2", "--attn-dp-size=2", "--attn-cp-size=4"],
    )
    with pytest.raises(BadRequestException) as error:
        models._validate_sglang_smg_policy(model)
    assert "must be divisible" in error.value.message
    model.backend_parameters.extend(["--enable-prefill-cp", "--cp-strategy=interleave"])
    models._validate_sglang_smg_policy(model)
    model.backend_parameters.append("--attn-dp-size=4")
    with pytest.raises(BadRequestException) as error:
        models._validate_sglang_smg_policy(model)
    assert "must be divisible" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,accepted",
    [
        ("--enable-prefill-cp --cp-strategy=interleave", True),
        ("{{PREFILL_OPTIONS}}", True),
        ("{{RUN_OPTIONS}}", False),
        ("--model-path {{model_path}}", False),
        ("--chat-template='quoted --enable-prefill-cp'", False),
    ],
)
async def test_sglang_preview_defers_cp_only_for_possible_prefill_cp(command, accepted):
    model = ModelCreate(
        name="sg",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/sg",
        backend="SGLang",
        backend_version="1.0.0",
        run_command=command,
        env={"RUN_OPTIONS": "--disable-overlap-schedule"},
        backend_parameters=["--tp=2", "--attn-cp-size=4"],
    )
    if accepted:
        await models.validate_model_in(MagicMock(), model, for_evaluation=True)
        model.backend_parameters.append("--attn-dp-size=4")
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model, for_evaluation=True)
    assert "must be divisible" in error.value.message


_LEGACY_DPA = "--enable-dp-attention"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,entry,seed,command,parameters,reason",
    [
        (
            "1.0.0",
            "",
            None,
            "--model-path {{model_path}} " + _LEGACY_DPA,
            [],
            _LEGACY_DPA,
        ),
        ("1.0.0", "", None, None, [_LEGACY_DPA], _LEGACY_DPA),
        ("1.0.0", "", _LEGACY_DPA, None, [], _LEGACY_DPA),
        ("1.0.0", _LEGACY_DPA, None, "--dp=1", [], _LEGACY_DPA),
        ("1.0.0", None, None, None, [], _LEGACY_DPA),
        ("1.0.0", "--dp=2", None, "--attn-dp-size=2", [], "cannot combine"),
        ("0.5.15", "", "--nnodes=2", None, ["--dp=2"], "multi-node"),
        ("0.5.21", "", None, "--attention-data-parallel-size 2", [], "0.5.22"),
        ("1.0.0", "--tp=2", "--attn-dp-size={{DPA}}", None, [], "must be divisible"),
        (
            "1.0.0",
            "--dp=2",
            _LEGACY_DPA,
            "--dp-size=1 --attn-dp-size=4",
            ["--attention-data-parallel-size 2 --tp=2"],
            None,
        ),
        ("1.0.0", "--tp=1", None, "--tp={{gpu_count}} --attn-dp-size=2", [], None),
        ("0.5.21", "", None, "--attn-dp-size={{gpu_count}}", [], None),
        ("1.0.0", "", None, "--chat-template 'text --enable-dp-attention'", [], None),
        ("1.0.0-custom", None, None, _LEGACY_DPA, [], None),
        (None, None, None, _LEGACY_DPA, [], None),
    ],
)
async def test_sglang_create_and_preview_check_launch_order(
    monkeypatch, version, entry, seed, command, parameters, reason
):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    # Only a missing version entrypoint inherits the incompatible default.
    entrypoint = f"sglang serve {entry}" if entry is not None else None
    definition = InferenceBackend(
        backend_name="SGLang",
        is_built_in=True,
        default_version=version or "1.0.0",
        default_entrypoint=f"sglang serve {_LEGACY_DPA}",
        version_configs=VersionConfigDict(
            root={version or "1.0.0": {"entrypoint": entrypoint, "run_command": seed}}
        ),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        backend_version=version,
        run_command=command,
        backend_parameters=parameters,
        env={"DPA": "4", "gpu_count": "1"},
    )
    session = MagicMock()
    if reason:
        with pytest.raises(BadRequestException) as error:
            await models.validate_model_in(
                session, model, owner_principal_id=17, backend_families={}
            )
        assert error.value.status_code == 400 and reason in error.value.message
        lookup.assert_awaited_once_with(session, "SGLang", 17, cached=True)
    else:
        await models.validate_model_in(session, model, backend_families={})
    accepted, messages = await evaluator.evaluate_model_input(
        session, model, backend_families={}
    )
    assert accepted == (reason is None), messages
    if reason:
        assert messages == [error.value.message]
        model.scheduler_validation = "warn"
        assert await evaluator.evaluate_model_input(
            session, model, backend_families={}
        ) == (True, messages)
    assert model.run_command == command and model.backend_parameters == parameters


@pytest.mark.asyncio
async def test_sglang_create_defers_unavailable_catalog(monkeypatch):
    from gpustack.scheduler import evaluator

    lookup = AsyncMock(side_effect=RuntimeError("catalog unavailable"))
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    model = ModelCreate(**_payload(["llm"]), backend="SGLang", backend_version="1.0.0")
    await models.validate_model_in(MagicMock(), model, backend_families={})
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_sglang_invalid_entrypoint_rejected_at_create_and_preview(monkeypatch):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    definition = InferenceBackend(
        backend_name="SGLang",
        version_configs=VersionConfigDict(
            root={"bad-custom": {"entrypoint": "sglang serve '"}}
        ),
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    model = ModelCreate(
        **_payload(["llm"]), backend="SGLang", backend_version="bad-custom"
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model, backend_families={})
    assert "No closing quotation" in error.value.message
    assert await evaluator.evaluate_model_input(
        MagicMock(), model, backend_families={}
    ) == (False, [error.value.message])


@pytest.mark.parametrize("category", ["image", "video"])
def test_diffusion_command_does_not_request_smg(category):
    from gpustack.utils.model_instance_workers import validate_sglang_smg_policy

    model = ModelCreate(
        **_payload([category]),
        backend="SGLang",
        image_name="vendor/sglang:unknown",
        run_command="--dp-size=2",
    )
    warnings = []
    validate_sglang_smg_policy(model, validation_warnings=warnings)
    assert not warnings
    model.backend_parameters = ["--policy=round_robin"]
    with pytest.raises(ValueError, match="ordinary multi-rank"):
        validate_sglang_smg_policy(model)


def test_sglang_pd_policy_is_outside_ordinary_component_validation():
    from types import SimpleNamespace
    from gpustack.utils.model_instance_workers import validate_sglang_smg_policy

    model = SimpleNamespace(
        backend='SGLang',
        disaggregation=object(),
        backend_parameters=['--policy=', '--dp=4'],
    )
    validate_sglang_smg_policy(model)
    assert model.backend_parameters == ['--policy=', '--dp=4']


@pytest.mark.parametrize(
    'version,image,rejected',
    [
        ('0.5.21', None, True),
        ('0.5.22', None, False),
        ('0.5.23', None, False),
        (None, None, False),
        ('custom', None, False),
        ('0.5.21', 'custom/sglang:latest', False),
        (None, 'gpustack/runner:cuda13.0-sglang0.5.21', True),
    ],
)
@pytest.mark.parametrize('alias', ['--attn-dp-size', '--attention-data-parallel-size'])
def test_sglang_dpa_version_is_checked_for_known_runner_images(
    version, image, rejected, alias
):
    from gpustack.routes import models
    from tests.utils.model import new_model

    model = new_model(
        1,
        'sglang',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_version=version,
        image_name=image,
        backend_parameters=[alias, '8', '--tp=8'],
    )
    if rejected:
        with pytest.raises(BadRequestException) as error:
            models._validate_sglang_smg_policy(model)
        assert '0.5.22' in error.value.message
    else:
        models._validate_sglang_smg_policy(model)


@pytest.mark.parametrize('alias', ['--attn-dp-size', '--attention-data-parallel-size'])
@pytest.mark.parametrize('reported', [1, 8])
def test_sglang_new_dpa_component_report_matches_effective_rank_count(alias, reported):
    from gpustack.routes.model_instances import _validate_sglang_component_layout
    from gpustack.schemas.models import ModelInstanceWorkload
    from tests.utils.model import new_model, new_model_instance

    model = new_model(
        1,
        'dpa',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_parameters=['--tp=8', f'{alias}=8'],
    )
    instance = new_model_instance(1, 'engine', 1, worker_id=1)
    instance.port, instance.ports = 40000, [40000]
    workload = ModelInstanceWorkload(
        name='engine',
        worker_id=1,
        state='pending',
        component={'kind': 'sglang_engine', 'api_port': 40000, 'dp_size': reported},
    )
    if reported == 8:
        _validate_sglang_component_layout(instance, model, [workload])
    else:
        with pytest.raises(BadRequestException):
            _validate_sglang_component_layout(instance, model, [workload])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameters',
    [['-ngl -1'], ['--gpu-layers=-2'], ['--gpu-layers', '0'], ['-ngl 999']],
)
async def test_gpu_layers_accepts_counts_and_the_llama_cpp_modes(
    monkeypatch, parameters
):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelSpec(
        name='gguf',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/gguf',
        huggingface_filename='*Q4_K_M*.gguf',
        backend_parameters=parameters,
    )
    await models.validate_model_in(MagicMock(), model, for_evaluation=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameters',
    [
        ['--gpu-layers=-3'],
        ['-ngl 1000'],
        ['-ngl all'],
        ['-ngl 1.5'],
        ['--n_gpu_layers 1000'],
        ['--gpu_layers \u00b2'],
        ['-ngl 8', '--n_gpu-layers=-3'],
    ],
)
async def test_gpu_layers_rejects_other_values(monkeypatch, parameters):
    monkeypatch.setattr(models, 'validate_pd_config', AsyncMock())
    model = ModelSpec(
        name='gguf',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/gguf',
        huggingface_filename='*Q4_K_M*.gguf',
        backend_parameters=parameters,
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model, for_evaluation=True)
    assert 'Invalid backend parameter --gpu-layers' in error.value.message


def _schedule_payload(*crons) -> dict:
    return {
        "name": "m",
        "source": "huggingface",
        "huggingface_repo_id": "x/y",
        "scaling_schedule": {
            "enabled": True,
            "baseline_replicas": 0,
            "rules": [
                {"start_cron": cron, "duration_seconds": 3600, "replicas": 1}
                for cron in crons
            ],
        },
    }


def _stored_schedule(*crons) -> Model:
    return Model(
        id=1,
        name="m",
        scaling_schedule=ModelUpdate.model_validate(
            _schedule_payload(*crons)
        ).scaling_schedule,
    )


def test_create_schema_rejects_a_six_field_cron():
    # croniter reads a sixth field as seconds after day-of-week, so the
    # Quartz-style "0 0 8 * * *" (08:00 daily) would open the window at 00:00
    # on the 8th of each month.
    with pytest.raises(ValidationError, match="five fields"):
        ModelCreate(backend="vLLM", **_schedule_payload("0 0 8 * * *"))
    ModelCreate(backend="vLLM", **_schedule_payload("0 8 * * *"))


def test_update_rejects_a_new_six_field_cron():
    with pytest.raises(BadRequestException) as exc_info:
        models_routes._validate_scaling_schedule_update(
            ModelUpdate.model_validate(_schedule_payload("0 0 8 * * *")),
            _stored_schedule("0 8 * * *"),
        )
    assert "five fields" in exc_info.value.message


def test_update_keeps_a_stored_six_field_cron_round_tripping():
    # Whole-object PUTs echo the stored schedule; a stored six-field rule must
    # not block the row's other updates.
    stored = _stored_schedule("0 0 8 * * *")
    models_routes._validate_scaling_schedule_update(
        ModelUpdate.model_validate(_schedule_payload("0 0 8 * * *")), stored
    )
    models_routes._validate_scaling_schedule_update(
        ModelUpdate.model_validate(_schedule_payload("0 0 8 * * *", "0 20 * * *")),
        stored,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_ids", [None, []])
async def test_validate_gpu_ids_rejects_gpus_per_replica_without_gpu_ids(gpu_ids):
    from gpustack.schemas.models import GPUSelector

    model = ModelCreate(
        name="count-only",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/qwen",
        backend="vLLM",
        gpu_selector=GPUSelector(gpu_ids=gpu_ids, gpus_per_replica=8),
    )
    with pytest.raises(BadRequestException) as exc_info:
        await models_routes.validate_gpu_ids(MagicMock(), model, cluster_id=1)
    assert "gpu_selector.gpu_ids" in exc_info.value.message


@pytest.mark.parametrize(
    "parameters,cpu_only",
    [
        (["--gpu_layers=0"], True),
        (["-ngl 8", "--gpu-layers 0"], True),
        (["-ngl 0", "--gpu-layers 8"], False),
        (["--n-gpu_layers=0", "--gpu_layers=8"], False),
    ],
)
def test_gpu_selection_uses_final_layer_count(parameters, cpu_only):
    from gpustack.schemas.models import GPUSelector

    model = ModelCreate(
        name="gguf",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/qwen.gguf",
        backend="llama-box",
        backend_parameters=parameters,
        gpu_selector=GPUSelector(gpu_ids=["worker:cuda:0"]),
    )
    if cpu_only:
        with pytest.raises(BadRequestException) as error:
            models_routes._validate_platform_backend_parameters(model)
        assert "Cannot set --gpu-layers to 0" in error.value.message
    else:
        models_routes._validate_platform_backend_parameters(model)


def test_validate_platform_backend_parameters_handles_null_gpu_ids():
    from gpustack.schemas.models import GPUSelector

    model = ModelCreate(
        name="cpu-only",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/qwen.gguf",
        backend="llama-box",
        backend_parameters=["--gpu-layers", "0"],
        gpu_selector=GPUSelector(gpu_ids=None, gpus_per_replica=1),
    )
    models_routes._validate_platform_backend_parameters(model)


@pytest.mark.asyncio
async def test_stored_count_only_gpu_selector_allows_sparse_updates_and_rejects_changes(
    monkeypatch,
):
    from gpustack.schemas.models import GPUSelector

    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    stored = Model(
        id=1,
        name="legacy-count-only",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/qwen",
        backend="vLLM",
        replicas=0,
        gpu_selector=GPUSelector(gpu_ids=None, gpus_per_replica=8),
    )

    # Sparse updates and equivalent empty-list echoes that do not alter the
    # stored selector remain allowed.
    for patch in (
        {"replicas": 1},
        {"env": {"A": "1"}},
        {"replicas": 1, "gpu_selector": {"gpu_ids": [], "gpus_per_replica": 8}},
    ):
        incoming = ModelUpdate.model_validate(
            {
                "name": stored.name,
                "source": stored.source,
                "local_path": stored.local_path,
                **patch,
            }
        )
        await models.validate_model_in(MagicMock(), incoming, stored=stored)

    # Changing a count-only selector without supplying gpu_ids is rejected.
    changed = ModelUpdate.model_validate(
        {
            "name": stored.name,
            "source": stored.source,
            "local_path": stored.local_path,
            "replicas": 1,
            "gpu_selector": {"gpu_ids": None, "gpus_per_replica": 4},
        }
    )
    with pytest.raises(BadRequestException) as exc_info:
        await models.validate_model_in(MagicMock(), changed, stored=stored)
    assert "gpu_selector.gpu_ids" in exc_info.value.message


def _priority_spec(**values) -> dict:
    return {
        "name": "prio",
        "source": "huggingface",
        "huggingface_repo_id": "org/moe",
        **values,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend, parameters, mode",
    [
        # vLLM reads the lower value as the more urgent one, SGLang the higher.
        ("vLLM", ["--scheduling-policy", "priority"], "INCREASE"),
        ("SGLang", ["--enable-priority-scheduling"], "DECREASE"),
        # No translation exists for an engine the gateway cannot name.
        ("custom", [], "AUTO"),
        # An inverted SGLang reads a priority the other way round: AUTO
        # follows it, the direction it does not read is refused.
        ("SGLang", ["--schedule-low-priority-values-first"], "INCREASE"),
    ],
)
async def test_a_request_priority_mode_no_parameter_would_put_right_is_rejected(
    monkeypatch, backend, parameters, mode
):
    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    model = ModelCreate(
        backend=backend,
        backend_parameters=parameters,
        request_priority_mode=mode,
        **{k: v for k, v in _priority_spec().items()},
    )

    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model)
    assert "request_priority_mode" in error.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend, mode",
    [
        ("vLLM", "AUTO"),
        ("vLLM", "DECREASE"),
        ("SGLang", "AUTO"),
        ("SGLang", "INCREASE"),
        # OFF translates nothing, so it fits every engine.
        ("vLLM", "OFF"),
        ("custom", "OFF"),
    ],
)
async def test_a_request_priority_mode_the_engine_reads_is_accepted(
    monkeypatch, backend, mode
):
    """Accepted though the engine is not started on priority scheduling yet:
    that parameter is the operator's to add afterwards, and the gateway says
    so in its log rather than the request being refused."""
    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    model = ModelCreate(
        backend=backend,
        request_priority_mode=mode,
        **{k: v for k, v in _priority_spec().items()},
    )

    await models.validate_model_in(MagicMock(), model)


@pytest.mark.asyncio
async def test_a_sparse_update_is_judged_against_the_stored_mode(monkeypatch):
    """An update that omits the mode inherits the stored one, so what it does
    change -- here, the engine's direction -- is judged against that."""
    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    inverted = _priority_spec(
        backend_parameters=["--schedule-low-priority-values-first"]
    )

    async def judged(mode):
        stored = Model(
            id=1,
            backend="SGLang",
            request_priority_mode=mode,
            **_priority_spec(),
        )
        await models.validate_model_in(
            MagicMock(), ModelUpdate.model_validate(inverted), stored=stored
        )

    # INCREASE stored: the update makes the engine read the other way.
    with pytest.raises(BadRequestException):
        await judged(RequestPriorityModeEnum.INCREASE)
    # AUTO stored: it follows the engine, so the update is fine.
    await judged(RequestPriorityModeEnum.AUTO)

    left_alone = ModelUpdate.model_validate(
        {**inverted, "request_priority_mode": "OFF"}
    )
    await models.validate_model_in(MagicMock(), left_alone, stored=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend, mode", [("vLLM", "AUTO"), ("SGLang", "AUTO")])
async def test_the_seeded_commands_are_read_in_the_callers_scope_with_families_preloaded(
    monkeypatch, backend, mode
):
    """The import path preloads the backend families, which used to leave the
    owner unresolved for the seeded commands' scope; a priority deployment
    must validate there as it does on the plain path."""
    monkeypatch.setattr(models, "validate_pd_config", AsyncMock())
    model = ModelCreate(
        backend=backend,
        request_priority_mode=mode,
        **{k: v for k, v in _priority_spec().items()},
    )

    await models.validate_model_in(MagicMock(), model, backend_families={})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'command,overrides,ranks',
    [
        (None, [], 4),
        ('--dp=2', [], 2),
        ('--dp=2', ['--data-parallel-size 1'], 1),
        ('--dp=1 --attn-dp-size=2', ['--attention-data-parallel-size=4'], 4),
        ("--chat-template 'text --dp-size=2'", [], 8),
    ],
)
async def test_sglang_command_routing_order(monkeypatch, command, overrides, ranks):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from gpustack.utils.sglang_port_layout import sglang_port_layout

    definition = InferenceBackend(
        backend_name="SGLang",
        is_built_in=True,
        version_configs=VersionConfigDict(
            root={
                "release-custom": {
                    "entrypoint": "sglang serve --dp-size=8",
                    "run_command": "--dp-size={{RANKS}}",
                    "image_name": "docker.io/gpustack/runner:cuda13.0-sglang1.0.0",
                }
            }
        ),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, 'load_backend_definition', lookup)
    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        backend_version="release-custom",
        run_command=command,
        env={"RANKS": "4"},
        backend_parameters=[*overrides, "--dp-rank-policy=least_tokens"],
    )
    original = model.model_dump()
    session = MagicMock()
    valid, messages = await evaluator.evaluate_model_input(
        session, model, backend_families={}
    )
    if ranks == 1:
        assert not valid and "multi-rank" in messages[0]
    else:
        assert valid, messages
        template = await evaluator._load_launch_template(session, model)
        view, _ = template.sglang_view(model)
        layout = sglang_port_layout(view, None, [ranks])
        assert layout.ranks == ranks
        assert layout.native_router
        assert ('_sglang_load', ranks, None) in layout.port_requests()
        assert ('_sglang_kv_events', ranks, None) in layout.port_requests()
    assert model.model_dump() == original


@pytest.mark.asyncio
async def test_unknown_sglang_image_does_not_gain_an_unverified_router(monkeypatch):
    from gpustack.scheduler import evaluator
    from gpustack.utils.model_instance_workers import SGLANG_UNKNOWN_COMMAND_ROUTER

    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        image_name="vendor/runner:cuda13.0-sglang1.0.0",
        run_command="--dp-size=2",
    )
    session = MagicMock()
    monkeypatch.setattr(
        evaluator, 'load_backend_definition', AsyncMock(return_value=None)
    )
    assert await evaluator.evaluate_model_input(
        session, model, backend_families={}
    ) == (True, [SGLANG_UNKNOWN_COMMAND_ROUTER])
    model.backend_parameters = ["--policy=round_robin"]
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(session, model, backend_families={})
    assert "known SGLang Runner" in error.value.message


@pytest.mark.asyncio
async def test_sglang_create_warns_when_command_router_is_unknown(monkeypatch):
    from fastapi import Response
    from gpustack.scheduler import evaluator
    from gpustack.utils.model_instance_workers import SGLANG_UNKNOWN_COMMAND_ROUTER

    session = AsyncMock()
    ctx = SimpleNamespace(current_principal_id=1, user=None)
    model = ModelCreate(
        **_payload(["llm"]),
        cluster_id=1,
        enable_model_route=False,
        backend="SGLang",
        image_name="vendor/sglang:unknown",
        run_command="--dp-size=2",
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        models, "_resolve_target_org", AsyncMock(return_value=(1, None))
    )
    monkeypatch.setattr(models, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(models, "_assert_model_name_available", AsyncMock())
    monkeypatch.setattr(
        models, "_persist_model_create", AsyncMock(return_value=SimpleNamespace(id=1))
    )
    response = Response()
    await models.create_model(session, ctx, model, response=response)
    assert SGLANG_UNKNOWN_COMMAND_ROUTER in response.headers["Warning"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image,warning",
    [
        ("vendor/sglang:unknown", True),
        ("gpustack/runner:cuda13.0-sglang1.0.0", False),
    ],
)
async def test_sglang_update_warns_from_merged_command(monkeypatch, image, warning):
    from fastapi import Response
    from gpustack.scheduler import evaluator
    from gpustack.utils.model_instance_workers import SGLANG_UNKNOWN_COMMAND_ROUTER

    session = AsyncMock()
    ctx = SimpleNamespace(current_principal_id=1, user=None)
    stored = Model(
        **_payload(["llm"]),
        id=1,
        cluster_id=1,
        backend="SGLang",
        image_name=image,
        backend_parameters=["--dp-size=2"],
    )
    incoming = ModelUpdate(
        **_payload(["llm"]), run_command="--dp-size=2", backend_parameters=[]
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(models, "lock_model", AsyncMock(return_value=stored))
    monkeypatch.setattr(models, "ensure_baseline", AsyncMock(return_value=None))
    monkeypatch.setattr(models, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(models, "assert_model_routes_accept_contract", AsyncMock())
    monkeypatch.setattr(
        models.ModelRoute, "one_by_fields", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(models.ModelService, "update", AsyncMock())
    monkeypatch.setattr(models, "revoke_model_access_cache", AsyncMock())
    response = Response()
    await models.update_model(session, ctx, stored.id, incoming, response=response)
    if warning:
        assert SGLANG_UNKNOWN_COMMAND_ROUTER in response.headers["Warning"]
    else:
        assert "Warning" not in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,entrypoint,seed,command,parameters",
    [
        ("0.5.21", None, "--attn-dp-size={{gpu_count}}", None, []),
        ("1.0.0", "--tp=1", "--attn-dp-size=2", "--tp={{gpu_count}}", []),
        ("1.0.0", "--tp=1", "--attn-dp-size=2", None, ["--tensor-parallel-size 2"]),
        ("1.0.0", "--dp=2", "--enable-dp-attention", "--dp-size=1", []),
        ("1.0.0-custom", "--enable-dp-attention", None, None, []),
        (None, "--enable-dp-attention", None, None, []),
    ],
)
async def test_sglang_pd_admission_defers_unknowns_and_honors_overrides(
    monkeypatch, version, entrypoint, seed, command, parameters
):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    definition = InferenceBackend(
        backend_name="SGLang",
        is_built_in=True,
        default_version=version or "1.0.0",
        version_configs=VersionConfigDict(
            root={version or "1.0.0": {"entrypoint": entrypoint, "run_command": seed}}
        ),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    monkeypatch.setattr(
        "gpustack.validation.pd.runtime.cluster_vendors", AsyncMock(return_value=set())
    )
    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        backend_version=version,
        disaggregation={"mode": "sglang-mooncake"},
        roles=[
            {
                "name": "prefill",
                "run_command": command,
                "backend_parameters": parameters,
            },
            {"name": "decode", "backend_version": "0.5.23"},
            {"name": "router"},
        ],
    )
    await models.validate_model_in(MagicMock(), model, backend_families={})
    assert lookup.await_count == 2
    assert await evaluator.evaluate_model_input(
        MagicMock(), model, backend_families={}
    ) == (True, [])


@pytest.mark.asyncio
async def test_sglang_pd_create_uses_own_command_when_catalog_is_unavailable(
    monkeypatch,
):
    from gpustack.scheduler import evaluator

    lookup = AsyncMock(side_effect=RuntimeError("catalog unavailable"))
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    monkeypatch.setattr(
        "gpustack.validation.pd.runtime.cluster_vendors", AsyncMock(return_value=set())
    )
    model = ModelCreate(
        **_payload(["llm"]),
        backend="SGLang",
        backend_version="1.0.0",
        disaggregation={"mode": "sglang-mooncake"},
        roles=[{"name": "prefill"}, {"name": "decode"}],
    )
    await models.validate_model_in(MagicMock(), model, backend_families={})
    assert lookup.await_count == 2
    model.roles[1].run_command = "--enable-dp-attention"
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), model, backend_families={})
    assert "--enable-dp-attention" in error.value.message


@pytest.mark.asyncio
async def test_pd_model_validation_rejects_top_level_gpu_selector_and_preserves_legacy(
    monkeypatch,
):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.models import DisaggregationSpec, GPUSelector, RoleSpec

    monkeypatch.setattr(
        "gpustack.validation.pd.runtime.cluster_vendors", AsyncMock(return_value=set())
    )
    monkeypatch.setattr(models, "validate_gpu_ids", AsyncMock(return_value=None))
    monkeypatch.setattr(
        models,
        "_validate_sglang_smg_policy",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        models,
        "_sglang_validation_template",
        AsyncMock(return_value=None),
    )

    new_pd = ModelCreate(
        **_payload(["llm"]),
        backend="vLLM",
        gpu_selector=GPUSelector(gpu_ids=["worker-1:cuda:0"], gpus_per_replica=1),
        disaggregation={"mode": "vllm-nixl"},
        roles=[{"name": "prefill"}, {"name": "decode"}, {"name": "router"}],
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(MagicMock(), new_pd, backend_families={})
    assert "PD deployments do not support top-level gpu_selector" in error.value.message

    compatible, messages = await evaluator.evaluate_model_input(
        MagicMock(), new_pd, backend_families={}
    )
    assert compatible is False
    assert any(
        "PD deployments do not support top-level gpu_selector" in msg
        for msg in messages
    )

    stored = Model(
        id=1,
        name="legacy-pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/qwen",
        backend="vLLM",
        replicas=1,
        gpu_selector=GPUSelector(gpu_ids=["worker-1:cuda:0"], gpus_per_replica=1),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode"),
            RoleSpec(name="router"),
        ],
    )

    # Sparse stop / env update and explicit clear on a legacy PD row succeed.
    for patch in (
        {"replicas": 0},
        {"env": {"FOO": "bar"}},
        {"gpu_selector": None},
    ):
        incoming = ModelUpdate.model_validate(
            {
                "name": stored.name,
                "source": stored.source,
                "local_path": stored.local_path,
                **patch,
            }
        )
        await models.validate_model_in(
            MagicMock(), incoming, stored=stored, backend_families={}
        )

    # Mutating the legacy top-level gpu_selector on PUT is rejected.
    changed = ModelUpdate.model_validate(
        {
            "name": stored.name,
            "source": stored.source,
            "local_path": stored.local_path,
            "gpu_selector": {"gpu_ids": ["worker-1:cuda:1"], "gpus_per_replica": 1},
        }
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(
            MagicMock(), changed, stored=stored, backend_families={}
        )
    assert "PD deployments do not support top-level gpu_selector" in error.value.message
