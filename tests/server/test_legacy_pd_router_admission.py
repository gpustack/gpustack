"""A PD deployment without a plan whose Router cannot start is refused."""

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.schemas.models import ModelSpecBase, PDModeEnum
from gpustack.server.pd.mode_resolver import resolve_pd_deployment
from gpustack.validation.pd import _refuse_a_legacy_router_that_cannot_start
from tests.server.test_sglang_pd_recipe import _deployment, _engine

GATEWAY_LESS = _engine(
    service_version='1.0.0',
    bundles=None,
    image_manifest_digest=None,
    dependencies={'sglang': '1.0.0', 'nixl': '1.0.0'},
)


@pytest.fixture(autouse=True)
def _no_role_images(monkeypatch):
    monkeypatch.setattr(
        'gpustack.schemas.role_images.embedded_role_images', lambda: None
    )


def _resolving_against(monkeypatch, runner, calls=None):
    async def load(session, deployment, **kwargs):
        if calls is not None:
            calls.append(deployment)
        return resolve_pd_deployment(deployment, {'nvidia'}, {}, {'SGLang': [runner]})

    monkeypatch.setattr(
        'gpustack.server.pd.mode_resolver.load_pd_deployment_resolution', load
    )


async def _admit(model):
    await _refuse_a_legacy_router_that_cannot_start(
        None, model, cluster_id=1, owner=1, stored=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sglang-nixl', 'sglang-mooncake'])
async def test_a_runner_without_the_gateway_refuses_a_deployment_without_a_plan(
    monkeypatch, mode
):
    _resolving_against(monkeypatch, GATEWAY_LESS)
    model = _deployment()
    model.backend_version = '1.0.0'
    model.disaggregation.mode = PDModeEnum(mode)
    with pytest.raises(BadRequestException) as refused:
        await _admit(model)
    assert 'POST /v2/pd-deployments/resolve' in refused.value.message
    assert 'pd_plan_commit' in refused.value.message


@pytest.mark.asyncio
async def test_a_runner_that_ships_the_gateway_is_admitted(monkeypatch):
    _resolving_against(monkeypatch, _engine())
    await _admit(_deployment())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'router', [{'image_name': 'my/router:1'}, {'run_command': 'my-router --port 1'}]
)
async def test_a_router_of_its_own_is_admitted(monkeypatch, router):
    calls = []
    _resolving_against(monkeypatch, GATEWAY_LESS, calls)
    model = _deployment()
    model.backend_version = '1.0.0'
    for field, value in router.items():
        setattr(model.roles[-1], field, value)
    await _admit(model)
    assert not calls


@pytest.mark.asyncio
async def test_a_vllm_deployment_without_a_plan_is_not_resolved(monkeypatch):
    calls = []
    _resolving_against(monkeypatch, GATEWAY_LESS, calls)
    model = ModelSpecBase.model_validate(
        {
            'name': 'model',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'disaggregation': {'mode': 'vllm-nixl', 'topology': 'pd'},
            'roles': [{'name': 'prefill'}, {'name': 'decode'}, {'name': 'router'}],
        }
    )
    await _admit(model)
    assert not calls


@pytest.mark.asyncio
async def test_a_resolution_that_fails_lets_the_deployment_through(monkeypatch, caplog):
    caplog.set_level('DEBUG', logger='gpustack.validation.pd')

    async def broken(*args, **kwargs):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(
        'gpustack.server.pd.mode_resolver.load_pd_deployment_resolution', broken
    )
    model = _deployment()
    model.backend_version = '1.0.0'
    await _admit(model)
    assert 'catalog unavailable' in caplog.text


@pytest.mark.asyncio
async def test_admission_refuses_it_before_anything_else(monkeypatch):
    from gpustack.validation.pd import validate_pd_config

    _resolving_against(monkeypatch, GATEWAY_LESS)
    model = _deployment()
    model.backend_version = '1.0.0'
    with pytest.raises(Exception) as refused:
        await validate_pd_config(None, model, cluster_id=1, owner_principal_id=1)
    assert isinstance(refused.value, BadRequestException), refused.value
    assert 'POST /v2/pd-deployments/resolve' in refused.value.message


@pytest.mark.asyncio
async def test_admission_uses_the_model_cluster_when_the_caller_omits_cluster_id(
    monkeypatch,
):
    from gpustack.schemas.models import Model, ModelCreate, ModelUpdate
    from gpustack.validation.pd import validate_pd_config

    seen_clusters = []

    async def load(session, deployment, **kwargs):
        seen_clusters.append(kwargs.get('cluster_id'))
        runners = {'SGLang': [GATEWAY_LESS]} if kwargs.get('cluster_id') == 7 else {}
        return resolve_pd_deployment(deployment, {'nvidia'}, {}, runners)

    monkeypatch.setattr(
        'gpustack.server.pd.mode_resolver.load_pd_deployment_resolution', load
    )

    create_spec = ModelCreate.model_validate(
        {
            'name': 'model',
            'cluster_id': 7,
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'SGLang',
            'backend_version': '1.0.0',
            'disaggregation': {'mode': 'sglang-nixl', 'topology': 'pd'},
            'roles': [
                {'name': 'prefill', 'replicas': 1},
                {'name': 'decode', 'replicas': 1},
                {'name': 'router', 'replicas': 1},
            ],
        }
    )
    with pytest.raises(BadRequestException):
        await validate_pd_config(None, create_spec, owner_principal_id=1)
    assert seen_clusters == [7]

    stored = Model.model_validate(
        {
            **create_spec.model_dump(),
            'owner_principal_id': 1,
        }
    )
    update_spec = ModelUpdate.model_validate(
        {'name': 'model', 'source': 'local_path', 'local_path': '/model', 'replicas': 1}
    )
    with pytest.raises(BadRequestException):
        await validate_pd_config(None, update_spec, stored=stored)
    assert seen_clusters == [7, 7]
