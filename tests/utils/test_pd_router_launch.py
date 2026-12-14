import pytest

from gpustack.schemas.models import DisaggregationSpec, Model, RoleSpec
from gpustack.utils.pd_router_launch import resolve_router_launch


def model_for(mode='vllm-nixl', **router):
    return Model(
        name='model',
        source='local_path',
        local_path='/model',
        backend='vLLM',
        backend_version='0.29.0',
        image_name='parent:engine',
        run_command='vllm serve /model',
        roles=[
            RoleSpec(name='prefill'),
            RoleSpec(name='decode'),
            RoleSpec(name='router', **router),
        ],
        disaggregation=DisaggregationSpec(mode=mode),
    )


def test_role_command_takes_precedence_and_clears_entrypoint():
    model = model_for(run_command='own-router --port {{port}}')
    plan = resolve_router_launch(model)
    assert (plan.source, plan.command, plan.entrypoint) == (
        'role',
        'own-router --port {{port}}',
        None,
    )


@pytest.mark.parametrize('mode', ['vllm-nixl', 'custom'])
@pytest.mark.parametrize('image', [None, 'own:router'])
def test_inheritance_and_image_only_overrides_never_reuse_parent_command(mode, image):
    model = model_for(mode, image_name=image)
    plan = resolve_router_launch(model)
    assert plan.command is None
    assert plan.source == 'recipe'
    assert plan.entrypoint is None


def test_blank_commands_fall_back_without_reusing_parent_command():
    plan = resolve_router_launch(model_for(run_command=' '))
    assert plan.source == 'recipe' and plan.command is None


@pytest.mark.asyncio
async def test_custom_mode_requires_its_own_command_instead_of_inheriting_parent(
    monkeypatch,
):
    from gpustack.api.exceptions import BadRequestException
    from gpustack.validation.pd import validate_pd_config

    with pytest.raises(BadRequestException) as exc:
        await validate_pd_config(None, model_for('custom'))
    assert 'Router requires a command' in exc.value.message


@pytest.mark.parametrize(
    ('backend', 'image_source', 'adapter', 'protocol', 'role_name', 'expected'),
    [
        ('sgl-router', 'role_catalog', None, 'two_hop', 'router', True),
        ('vLLM Router', 'role_catalog', None, 'two_hop', 'router', True),
        ('SGLang Model Gateway', 'role_catalog', None, 'two_hop', 'router', True),
        ('MindIE-Motor', 'role_catalog', 'motor_v1', 'two_hop', 'router', False),
        ('vLLM Router', 'role_catalog', 'motor_v1', 'two_hop', 'router', False),
        ('vLLM Router', 'role_catalog', None, 'user_provided', 'router', False),
        ('vLLM Router', 'engine', None, 'two_hop', 'router', False),
        ('vLLM Router', 'role', None, 'two_hop', 'router', False),
        ('vLLM Router', 'backend_version', None, 'two_hop', 'router', False),
        ('custom-gpu-router', 'role_catalog', None, 'two_hop', 'router', False),
        ('vLLM Router', 'role_catalog', None, 'two_hop', 'prefill', False),
    ],
)
def test_is_isolated_catalog_router_matches_non_motor_catalog_cpu_routers(
    backend, image_source, adapter, protocol, role_name, expected
):
    from types import SimpleNamespace

    from gpustack.schemas.pd_modes import PDRouterProtocolEnum
    from gpustack.utils.pd_router_launch import is_isolated_catalog_router

    frozen = SimpleNamespace(
        _frozen_pd_router=SimpleNamespace(backend=backend, image_source=image_source),
        _frozen_pd_mode=SimpleNamespace(
            router=SimpleNamespace(
                adapter=adapter,
                protocol=PDRouterProtocolEnum(protocol),
            )
        ),
    )
    assert is_isolated_catalog_router(frozen, role_name) is expected
