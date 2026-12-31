"""PD-mode catalog route checks.

The handlers are driven directly, like the other read-only catalog route
tests: the endpoint is the deployment form's single dropdown, so what
matters is that it serves every declared mode with its connection state
intact.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.routes.pd_modes import list_pd_modes
from gpustack.schemas.common import ListParams
from gpustack.schemas.models import PDModeEnum
from gpustack.server.pd.mode_catalog import load_pd_modes


def params(page=1, perPage=100):
    return ListParams(page=page, perPage=perPage, watch=False, sort_by=None)


@pytest.mark.asyncio
async def test_list_returns_the_whole_catalog():
    result = await list_pd_modes(params=params(), search=None)
    assert [item.name for item in result.items] == [
        mode.name for mode in load_pd_modes()
    ]
    assert {item.name for item in result.items} == {mode.value for mode in PDModeEnum}
    assert result.pagination.total == len(result.items)


@pytest.mark.asyncio
async def test_list_serves_the_connection_state_the_ui_never_asks_for():
    result = await list_pd_modes(params=params(), search=None)
    modes = {item.name: item for item in result.items}

    nixl = modes[PDModeEnum.VLLM_NIXL.value]
    assert nixl.display_name == "vLLM + NIXL"
    assert nixl.backends == ["vLLM"]
    assert nixl.role("prefill").connector["kv_connector"] == "NixlConnector"
    assert nixl.router.capabilities.metrics is True
    # The window is resolved onto the mode, not left as a reference the
    # client would have to dereference.
    assert nixl.kv_lease.param == "kv_lease_duration"
    assert nixl.kv_lease.engine_default == 30

    ascend = modes[PDModeEnum.VLLM_ASCEND_MOONCAKE.value]
    assert ascend.gpu_filters.vendor == ["ascend"]
    # The other direction: a recipe that only fits NVIDIA, which a single
    # "unconstrained or not declared" sentinel could not express.
    assert nixl.gpu_filters.vendor == ["nvidia"]
    # `custom` injects nothing and must stay selectable everywhere.
    custom = modes[PDModeEnum.CUSTOM.value]
    assert custom.gpu_filters is None or not custom.gpu_filters.vendor
    # The Ascend recipe's router is vllm-router, which serves a Prometheus
    # exposition.
    assert ascend.router.capabilities.metrics is True
    assert ascend.kv_lease.engine_default == 480


@pytest.mark.asyncio
async def test_list_search_and_pagination():
    matched = await list_pd_modes(params=params(), search="  SGLang ")
    assert {item.name for item in matched.items} == {
        PDModeEnum.SGLANG_MOONCAKE.value,
        PDModeEnum.SGLANG_NIXL.value,
    }

    first_page = await list_pd_modes(params=params(page=1, perPage=2), search=None)
    assert len(first_page.items) == 2
    assert first_page.pagination.total == len(load_pd_modes())
    assert first_page.pagination.totalPage == 3

    unpaged = await list_pd_modes(params=params(page=0, perPage=0), search=None)
    assert len(unpaged.items) == len(load_pd_modes())
    assert unpaged.pagination.totalPage == 1


@pytest.mark.asyncio
async def test_recipe_search_matches_flat_recipes_and_derives_facets():
    from gpustack.routes.pd_modes import list_pd_recipes

    recipes = await list_pd_recipes(
        hardware='nvidia', version='vLLM 0.29.0', transport='NIXL'
    )
    assert [recipe.mode for recipe in recipes.items] == ['vllm-nixl']
    assert recipes.items[0].status == 'active'
    assert recipes.facets['role'] == {'decode': 1, 'prefill': 1, 'router': 1}
    epd = await list_pd_recipes(topology='epd', engine='vLLM', transport='NIXL')
    assert [(recipe.mode, recipe.router) for recipe in epd.items] == [
        ('vllm-nixl', 'vLLM Router')
    ]
    events = await list_pd_recipes(
        topology='epd', engine='vLLM', transport='NIXL', feature='kv_event_routing'
    )
    assert [(recipe.mode, recipe.router) for recipe in events.items] == [
        ('vllm-nixl', 'vLLM Router')
    ]
    assert 'kv_event_routing' in events.items[0].features
    sglang_epd = await list_pd_recipes(topology='epd', engine='SGLang')
    assert {(recipe.mode, recipe.router) for recipe in sglang_epd.items} == {
        ('sglang-nixl', 'SGLang Model Gateway'),
        ('sglang-mooncake', 'SGLang Model Gateway'),
        ('sglang-nixl', 'sgl-router'),
        ('sglang-mooncake', 'sgl-router'),
    }


def _preview_request():
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest

    return PDDeploymentResolveRequest.model_validate(
        {
            'deployment': {
                'name': 'draft',
                'source': 'local_path',
                'local_path': '/model',
                'backend': 'vLLM',
                'image_name': 'example/engine:release',
                'env': {'AUTH_TOKEN': 'confidential'},
                'roles': [{'name': 'prefill'}, {'name': 'decode'}, {'name': 'router'}],
                'disaggregation': {'mode': 'vllm-nixl', 'topology': 'pd'},
            }
        }
    )


def _resolve_preview(request):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment

    return resolve_pd_deployment(
        request.deployment,
        {'nvidia'},
        {},
        {},
        router_platforms={'linux/amd64'},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['vllm', ' vLlM '])
async def test_confirm_pd_update_derives_distributed_default_from_canonical_backend(
    monkeypatch, backend
):
    from gpustack.routes import models
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        ModelUpdate,
        PDCommitContext,
        RoleSpec,
        SourceEnum,
    )

    model = Model(
        id=7,
        name='pd',
        source=SourceEnum.LOCAL_PATH,
        local_path='/model',
        backend='vLLM',
        owner_principal_id=12,
        cluster_id=None,
        replicas=0,
        disaggregation=DisaggregationSpec(mode='vllm-nixl'),
        roles=[RoleSpec(name='prefill'), RoleSpec(name='decode')],
        distributed_inference_across_workers=None,
    )
    update = ModelUpdate.model_validate(
        {
            **model.model_dump(),
            'backend': backend,
            'distributed_inference_across_workers': None,
            'pd_plan_commit': {'preview_token': 'tok'},
        }
    )
    seen = {}

    async def confirm(_session, deployment, _context, **_kwargs):
        seen['deployment'] = deployment
        return SimpleNamespace(model_dump=lambda mode='json': {})

    monkeypatch.setattr(models, 'assert_cluster_belongs_to_org', AsyncMock())
    monkeypatch.setattr(
        models, 'pd_commit_context', AsyncMock(return_value=PDCommitContext())
    )
    monkeypatch.setattr(models, 'confirm_pd_plan', confirm)

    await models._confirm_pd_model_update(None, SimpleNamespace(), model, update)

    assert update.distributed_inference_across_workers is True
    assert seen['deployment'].distributed_inference_across_workers is True


@pytest.mark.asyncio
async def test_deployment_preview_token_verifies_for_create_spec(config, monkeypatch):
    from gpustack.routes import pd_modes
    from gpustack.schemas.models import ModelCreate
    from gpustack.schemas.pd_mode_resolution import (
        PDDeploymentResolveRequest,
        PDResolutionReason,
    )
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.plan_commit import confirm_pd_plan

    draft = {
        'name': 'draft',
        'source': 'local_path',
        'local_path': '/model',
        'backend': 'vllm',
        'image_name': 'example/engine:release',
        'roles': [
            {
                'name': 'prefill',
                'backend': 'vLLM',
                'image_name': 'example/engine:release',
            },
            {
                'name': 'decode',
                'backend': 'vLLM',
                'image_name': 'example/engine:release',
            },
            {'name': 'router'},
        ],
        'disaggregation': {'mode': 'vllm-nixl', 'topology': 'pd'},
    }
    request = PDDeploymentResolveRequest.model_validate({'deployment': draft})
    assert request.deployment.backend == 'vLLM'

    internal = _resolve_preview(request)
    assert internal.status == 'needs_confirmation'
    internal.reasons = [
        PDResolutionReason(
            code='connector_dependency_unconfirmed',
            role='prefill',
            message='Confirm NIXL availability.',
        )
    ]
    monkeypatch.setattr(
        pd_modes,
        'load_pd_deployment_resolution',
        AsyncMock(return_value=internal.model_copy(deep=True)),
    )
    response = await pd_modes.resolve_pd_deployment(
        None, SimpleNamespace(current_principal_id=12), request
    )
    assert response.preview_token
    assert response.commit_context

    create = ModelCreate.model_validate(
        {
            **draft,
            'pd_plan_commit': {
                **response.commit_context.model_dump(),
                'preview_token': response.preview_token,
            },
        }
    )
    assert create.backend == 'vLLM'
    monkeypatch.setattr(
        pd_plan_commit,
        'load_pd_deployment_resolution',
        AsyncMock(return_value=internal.model_copy(deep=True)),
    )

    plan = await confirm_pd_plan(
        None,
        create,
        response.commit_context,
        owner_principal_id=12,
        cluster_id=None,
    )

    assert plan is not None


@pytest.mark.asyncio
async def test_sparse_preview_and_confirm_match_for_inherited_legacy_backend(
    config, monkeypatch
):
    from gpustack.routes import pd_modes
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        ModelUpdate,
        PDCommitContext,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.plan_commit import confirm_pd_plan
    from gpustack.validation.pd.common import effective_model_spec

    stored = Model(
        id=7,
        name='legacy-pd',
        source=SourceEnum.LOCAL_PATH,
        local_path='/model',
        backend='vllm',
        image_name='example/engine:release',
        owner_principal_id=12,
        cluster_id=None,
        disaggregation=DisaggregationSpec(mode='vllm-nixl', topology='pd'),
        roles=[
            RoleSpec(
                name='prefill', backend='vLLM', image_name='example/engine:release'
            ),
            RoleSpec(
                name='decode', backend='vLLM', image_name='example/engine:release'
            ),
            RoleSpec(name='router'),
        ],
    )
    request = PDDeploymentResolveRequest.model_validate(
        {
            'model_id': 7,
            'deployment': {
                'name': 'legacy-pd',
                'source': 'local_path',
                'local_path': '/model',
                'image_name': 'example/engine:release',
                'roles': [
                    {
                        'name': 'prefill',
                        'backend': 'vLLM',
                        'image_name': 'example/engine:release',
                    },
                    {
                        'name': 'decode',
                        'backend': 'vLLM',
                        'image_name': 'example/engine:release',
                    },
                    {'name': 'router'},
                ],
                'disaggregation': {'mode': 'vllm-nixl', 'topology': 'pd'},
            },
        }
    )
    internal = _resolve_preview(_preview_request())
    seen = []

    async def resolve(_session, deployment, **_kwargs):
        seen.append(deployment.backend)
        return internal.model_copy(deep=True)

    monkeypatch.setattr(pd_modes.Model, 'one_by_id', AsyncMock(return_value=stored))
    monkeypatch.setattr(pd_modes, 'assert_resource_visible', lambda *_a, **_kw: None)
    monkeypatch.setattr(pd_modes, 'load_pd_deployment_resolution', resolve)
    monkeypatch.setattr(
        pd_modes, 'pd_commit_context', AsyncMock(return_value=PDCommitContext())
    )
    response = await pd_modes.resolve_pd_deployment(
        None, SimpleNamespace(current_principal_id=12), request
    )
    assert seen == ['vLLM']
    assert response.preview_token

    update = ModelUpdate.model_validate(
        {
            'name': 'legacy-pd',
            'source': 'local_path',
            'local_path': '/model',
            'pd_plan_commit': {
                **response.commit_context.model_dump(),
                'preview_token': response.preview_token,
            },
        }
    )
    monkeypatch.setattr(
        pd_plan_commit,
        'load_pd_deployment_resolution',
        AsyncMock(return_value=internal.model_copy(deep=True)),
    )

    plan = await confirm_pd_plan(
        None,
        effective_model_spec(update, stored),
        response.commit_context,
        owner_principal_id=12,
        cluster_id=None,
        model_id=7,
        stored=stored,
    )

    assert plan is not None


@pytest.mark.asyncio
async def test_import_preview_and_confirm_match_for_legacy_backend(config, monkeypatch):
    from gpustack.routes import models
    from gpustack.schemas.deployment_document import (
        DeploymentActionEnum,
        DeploymentImportRequest,
        DeploymentPlanEntry,
        load_deployments,
        preserve_unchanged_import_backends,
    )
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        PDCommitContext,
        PDPlanCommit,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.plan_commit import confirm_pd_plan

    stored = Model(
        id=7,
        name='legacy-pd',
        source=SourceEnum.LOCAL_PATH,
        local_path='/model',
        backend='vllm',
        image_name='example/engine:release',
        owner_principal_id=12,
        cluster_id=None,
        disaggregation=DisaggregationSpec(mode='vllm-nixl', topology='pd'),
        roles=[
            RoleSpec(
                name='prefill', backend='vLLM', image_name='example/engine:release'
            ),
            RoleSpec(
                name='decode', backend='vLLM', image_name='example/engine:release'
            ),
            RoleSpec(name='router'),
        ],
    )
    loaded = load_deployments(
        """
- name: legacy-pd
  source: local_path
  local_path: /model
  backend: vllm
  image_name: example/engine:release
  roles:
  - name: prefill
    backend: vLLM
    image_name: example/engine:release
  - name: decode
    backend: vLLM
    image_name: example/engine:release
  - name: router
  disaggregation:
    mode: vllm-nixl
    topology: pd
"""
    )[0]
    assert loaded.entry is not None
    preserve_unchanged_import_backends(
        loaded.entry,
        raw_backend=loaded.raw_backend,
        raw_role_backends=loaded.raw_role_backends,
        stored=stored,
    )
    assert loaded.entry.backend == 'vllm'
    plan_entry = DeploymentPlanEntry(
        index=0, name='legacy-pd', action=DeploymentActionEnum.UPDATE
    )
    internal = _resolve_preview(_preview_request())
    seen = []

    async def resolve(_session, deployment, **_kwargs):
        seen.append(deployment.backend)
        return internal.model_copy(deep=True)

    monkeypatch.setattr(models, 'load_pd_deployment_resolution', resolve)
    monkeypatch.setattr(
        models, 'pd_commit_context', AsyncMock(return_value=PDCommitContext())
    )

    await models._prepare_import_pd_plan(
        None,
        DeploymentImportRequest(
            content='name: legacy-pd', dry_run=True, versioned_pd=True
        ),
        plan_entry,
        loaded.entry,
        stored,
        12,
    )
    preview = plan_entry.pd_preview
    assert seen == ['vLLM']
    assert preview is not None and preview.preview_token

    deployment = loaded.entry.model_copy(
        deep=True,
        update={
            'pd_plan_commit': PDPlanCommit(
                **preview.commit_context.model_dump(),
                preview_token=preview.preview_token,
            )
        },
    )
    monkeypatch.setattr(
        pd_plan_commit,
        'load_pd_deployment_resolution',
        AsyncMock(return_value=internal.model_copy(deep=True)),
    )

    plan = await confirm_pd_plan(
        None,
        deployment,
        preview.commit_context,
        owner_principal_id=12,
        cluster_id=None,
        model_id=7,
        stored=stored,
    )

    assert plan is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmable", [True, False])
async def test_deployment_preview_hides_env_and_signs_confirmable_plans(
    config, monkeypatch, confirmable
):
    from gpustack.routes import pd_modes
    from gpustack.schemas.pd_mode_resolution import PDResolutionReason
    from gpustack.server.pd.mode_resolver import verify_pd_preview_token

    request = _preview_request()
    internal = _resolve_preview(request)
    assert internal.status == "needs_confirmation"
    if confirmable:
        internal.reasons = [
            PDResolutionReason(
                code="connector_dependency_unconfirmed",
                role="prefill",
                message="Confirm NIXL availability.",
            )
        ]
    else:
        internal.plan = None
        internal.status = "mismatch"
    resolve = AsyncMock(return_value=internal.model_copy(deep=True))
    monkeypatch.setattr(pd_modes, 'load_pd_deployment_resolution', resolve)
    ctx = SimpleNamespace(current_principal_id=12)
    response = await pd_modes.resolve_pd_deployment(None, ctx, request)
    if confirmable:
        assert response.plan.roles['router'].env == {}
        assert response.plan.roles['router'].env_sources['AUTH_TOKEN'] == 'deployment'
    assert 'confidential' not in response.model_dump_json()
    assert response.can_commit is confirmable
    if confirmable:
        assert verify_pd_preview_token(
            response.preview_token,
            request.deployment,
            internal.plan,
            owner_principal_id=12,
            cluster_id=None,
            context=response.commit_context,
            resolution=internal,
        )
    else:
        assert response.preview_token is None
        assert response.commit_context is None
    resolve.assert_awaited_once_with(
        None, request.deployment, owner_principal_id=12, cluster_id=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, target, error",
    [
        ("Docker", "duplicate", "Duplicate volume mount_path '/output'"),
        ("Docker", "pvc", "only supported on Kubernetes clusters"),
        (None, "pvc", "valid target cluster is required"),
        ("Docker", "router", "isolated container"),
        ("Kubernetes", "pvc", None),
    ],
)
async def test_deployment_preview_validates_mounts_before_signing(
    config, monkeypatch, provider, target, error
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import pd_modes
    from gpustack.schemas.clusters import ClusterProvider
    from gpustack.schemas.models import VolumeMount, find_role
    from gpustack.schemas.principals import Principal, PrincipalType

    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=None,
    )
    request = _preview_request()
    deployment = request.deployment
    if provider:
        deployment.cluster_id = 3
        cluster = SimpleNamespace(
            owner_principal_id=12, provider=ClusterProvider(provider)
        )
        monkeypatch.setattr(
            pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster)
        )
    mount = VolumeMount(host_path="/data", mount_path="/output")
    if target == "router":
        find_role(deployment, "router").volume_mounts = [mount]
    elif target == "pvc":
        deployment.volume_mounts = [
            VolumeMount(type="pvc", claim_name="results", mount_path="/output")
        ]
    else:
        deployment.volume_mounts = [
            mount,
            VolumeMount(host_path="/other", mount_path="/output/"),
        ]
    resolved = _resolve_preview(request)
    assert resolved.plan is not None
    monkeypatch.setattr(
        pd_modes, "load_pd_deployment_resolution", AsyncMock(return_value=resolved)
    )

    preview = await pd_modes.resolve_pd_deployment(None, ctx, request)
    if error is None:
        assert preview.can_commit
        assert preview.preview_token
        return
    assert preview.status == "mismatch"
    assert preview.plan is None
    assert not preview.can_commit
    assert preview.preview_token is None
    assert preview.commit_context is None
    assert any(
        reason.code == "invalid_volume_mounts" and error in reason.message
        for reason in preview.reasons
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("env_patch", [{}, {"env": None}])
@pytest.mark.parametrize("mandate", [None, "strict"])
async def test_edit_preview_can_save_with_omitted_fields(
    config, monkeypatch, env_patch, mandate
):
    from gpustack.api.exceptions import ConflictException
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import models, pd_modes
    from gpustack.schemas.models import Model, ModelUpdate, PDCommitContext
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    draft = {
        "name": "qwen",
        "source": "local_path",
        "local_path": "/model",
        "replicas": 0,
        "backend": "vLLM",
        "backend_version": "0.30.0",
        "disaggregation": {
            "mode": "vllm-ascend-mooncake",
            "topology": "pd",
            "features": ["kv_event_routing"],
        },
        "roles": [
            {"name": "prefill"},
            {"name": "decode", "scheduler_validation": None},
            {"name": "router", "backend": "MindIE-Motor"},
        ],
        **env_patch,
    }
    saved_env = {"VLLM_LOGGING_LEVEL": "DEBUG"}
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    model = Model.model_validate(
        {
            **draft,
            "id": 7,
            "cluster_id": 3,
            "owner_principal_id": 12,
            "description": "existing deployment",
            "distributed_inference_across_workers": True,
            "env": saved_env,
            "scheduler_validation": "warn",
            "roles": [
                {**role, "scheduler_validation": "strict"} for role in draft["roles"]
            ],
        }
    )
    cluster = SimpleNamespace(id=3, owner_principal_id=12, deleted_at=None)
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )
    engine = SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        service_version="0.30.0",
        platform="linux/arm64",
        docker_image="example/runner:cann-vllm0.30.0",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "0.3.11.post1"},
    )

    async def resolve(
        _session, deployment, *, owner_principal_id, cluster_id, **_kwargs
    ):
        assert (owner_principal_id, cluster_id) == (12, 3)
        assert deployment.scheduler_validation == "warn"
        assert deployment.roles[0].scheduler_validation == "strict"
        assert deployment.roles[1].scheduler_validation == (
            "strict" if mandate else None
        )
        return resolve_pd_deployment(
            deployment, {"ascend"}, {}, {"vLLM": [engine]}, role_catalog=role_catalog()
        )

    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolve)
    context = PDCommitContext(expected_saved_revision=1)
    monkeypatch.setattr(pd_modes, "pd_commit_context", AsyncMock(return_value=context))
    monkeypatch.setattr(models, "pd_commit_context", AsyncMock(return_value=context))

    request = PDDeploymentResolveRequest.model_validate(
        {"model_id": 7, "deployment": draft}
    )
    preview = await pd_modes.resolve_pd_deployment(None, ctx, request)
    assert preview.status == "satisfied"
    assert preview.preview_token
    update = ModelUpdate.model_validate(
        {
            **draft,
            "pd_plan_commit": {
                **preview.commit_context.model_dump(),
                "preview_token": preview.preview_token,
            },
        }
    )
    plan = await models._confirm_pd_model_update(None, ctx, model, update)
    assert plan.router == "MindIE-Motor"
    assert plan.roles["prefill"].env.get("VLLM_LOGGING_LEVEL") == (
        None if env_patch else "DEBUG"
    )
    assert "description" not in update.model_fields_set
    assert request.deployment.description is None
    assert "scheduler_validation" not in update.roles[0].model_fields_set
    update.pd_plan_commit.expected_saved_revision = 2
    with pytest.raises(ConflictException) as exc:
        await models._confirm_pd_model_update(None, ctx, model, update)
    assert "deployment revision changed" in exc.value.message


@pytest.mark.asyncio
async def test_deployment_preview_checks_cluster_visibility_before_loading_facts(
    monkeypatch,
):
    from gpustack.api.exceptions import NotFoundException
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import pd_modes
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType

    request = PDDeploymentResolveRequest.model_validate(
        {
            'deployment': {
                'name': 'draft',
                'source': 'local_path',
                'local_path': '/model',
                'cluster_id': 99,
            }
        }
    )
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )
    monkeypatch.setattr(
        pd_modes.Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(id=99, owner_principal_id=13)),
    )
    resolve = AsyncMock()
    monkeypatch.setattr(pd_modes, 'load_pd_deployment_resolution', resolve)
    with pytest.raises(NotFoundException):
        await pd_modes.resolve_pd_deployment(None, ctx, request)
    resolve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'backend,canonical,expected',
    [
        ('vllm', 'vLLM', 'vllm-nixl'),
        ('sglang', 'SGLang', 'sglang-mooncake'),
        (' vLlM ', 'vLLM', 'vllm-nixl'),
    ],
)
async def test_resolve_matches_canonical_builtin_backend(backend, canonical, expected):
    from gpustack.routes import pd_modes

    ctx = SimpleNamespace(current_principal_id=12)
    result = await pd_modes.resolve(None, ctx, backend=backend, vendor='nvidia')
    assert result.mode == expected
    assert result == await pd_modes.resolve(
        None, ctx, backend=canonical, vendor='nvidia'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'principal,expected', [(12, 'vllm-nixl'), (None, 'sglang-mooncake'), (14, None)]
)
async def test_resolve_uses_callers_family_on_shared_cluster(
    monkeypatch, principal, expected
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import pd_modes
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.principals import Principal, PrincipalType

    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=principal is None,
        current_principal_id=principal,
        org_role=None,
        accessible_cluster_ids={3},
    )
    cluster = SimpleNamespace(id=3, owner_principal_id=13)
    monkeypatch.setattr(pd_modes.Cluster, 'one_by_id', AsyncMock(return_value=cluster))
    monkeypatch.setattr(pd_modes, 'cluster_vendors', AsyncMock(return_value={'nvidia'}))

    async def lookup(session, fields):
        owner = fields['owner_principal_id']
        family = {12: 'vLLM', 13: 'SGLang'}.get(owner)
        if family:
            return InferenceBackend(
                backend_name='vendor', owner_principal_id=owner, backend_family=family
            )

    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    result = await pd_modes.resolve(None, ctx, cluster_id=3, backend='vendor')
    assert result.mode == expected


def test_route_is_registered_under_the_versioned_prefix():
    """The dropdown is fetched by every user who can deploy a model, so the
    route sits on the same read-only catalog surface as cache providers."""
    from gpustack.routes import routes

    paths = {
        route.path
        for route in routes.api_router.routes
        if getattr(route, "path", "").startswith("/v2/pd-modes")
    }
    assert paths == {
        "/v2/pd-modes",
        "/v2/pd-modes/resolve",
    }
    versioned_paths = {
        route.path for route in routes.api_router.routes if getattr(route, 'path', None)
    }
    assert {'/v2/pd-recipes', '/v2/pd-deployments/resolve'} <= versioned_paths


def test_the_classified_router_parts_survive_the_endpoint():
    """The form renders the editor from these, so a field lost in the response
    is a field the user cannot see — and `connection_args` doubly so, because
    the read-only half of the editor is what tells them which flags are not
    theirs."""
    from gpustack.schemas.pd_modes import PDMode, PDRouterProtocolEnum
    from gpustack.server.pd.mode_catalog import get_pd_modes

    for mode in get_pd_modes():
        router = mode.router
        if router is None or router.protocol == PDRouterProtocolEnum.USER_PROVIDED:
            continue
        served = PDMode.model_validate(mode.model_dump()).router
        assert served.entrypoint == router.entrypoint, mode.name
        assert served.connection_args == router.connection_args, mode.name
        assert [a.flag for a in served.tunable_args] == [
            a.flag for a in router.tunable_args
        ], mode.name
        # Options and bounds drive the select and the number field.
        assert [a.options for a in served.tunable_args] == [
            a.options for a in router.tunable_args
        ], mode.name


@pytest.mark.asyncio
async def test_pd_preview_and_commit_forward_stored_for_unchanged_count_only_role(
    config, monkeypatch
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import models, pd_modes
    from gpustack.schemas.models import (
        DisaggregationSpec,
        GPUSelector,
        Model,
        ModelUpdate,
        PDCommitContext,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
    from gpustack.server.pd import plan_commit as pd_plan_commit
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    count_only = GPUSelector(gpu_ids=None, gpus_per_replica=8)
    model = Model(
        id=7,
        name="legacy-pd",
        owner_principal_id=12,
        cluster_id=3,
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vLLM",
        backend_version="0.30.0",
        replicas=1,
        distributed_inference_across_workers=True,
        disaggregation=DisaggregationSpec(mode="vllm-ascend-mooncake", topology="pd"),
        roles=[
            RoleSpec(name="prefill", replicas=1, gpu_selector=count_only),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, backend="MindIE-Motor"),
        ],
    )
    cluster = SimpleNamespace(id=3, owner_principal_id=12, deleted_at=None)
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )
    engine = SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        service_version="0.30.0",
        platform="linux/arm64",
        docker_image="example/runner:cann-vllm0.30.0",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "0.3.11.post1"},
    )

    async def resolve(
        _session, deployment, *, owner_principal_id, cluster_id, stored=None, **_kwargs
    ):
        assert (owner_principal_id, cluster_id) == (12, 3)
        return resolve_pd_deployment(
            deployment,
            {"ascend"},
            {},
            {"vLLM": [engine]},
            role_catalog=role_catalog(),
            stored=stored,
        )

    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolve)
    context = PDCommitContext(expected_saved_revision=1)
    monkeypatch.setattr(pd_modes, "pd_commit_context", AsyncMock(return_value=context))
    monkeypatch.setattr(models, "pd_commit_context", AsyncMock(return_value=context))

    # Stopping (or editing unrelated fields) while keeping the stored selector resolves and commits.
    draft = {
        "name": "legacy-pd",
        "cluster_id": 3,
        "source": "local_path",
        "local_path": "/model",
        "backend": "vLLM",
        "backend_version": "0.30.0",
        "replicas": 0,
        "disaggregation": {"mode": "vllm-ascend-mooncake", "topology": "pd"},
        "roles": [
            {
                "name": "prefill",
                "replicas": 1,
                "gpu_selector": {"gpu_ids": None, "gpus_per_replica": 8},
            },
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1, "backend": "MindIE-Motor"},
        ],
    }
    preview = await pd_modes.resolve_pd_deployment(
        None,
        ctx,
        PDDeploymentResolveRequest.model_validate({"model_id": 7, "deployment": draft}),
    )
    assert preview.status == "satisfied"
    assert preview.preview_token
    assert "kv_event_routing" in preview.available_features

    # Import dry-run preview also forwards stored so re-importing over the same
    # stored deployment keeps an unchanged count-only selector resolvable.
    from gpustack.schemas.deployment_document import (
        DeploymentActionEnum,
        DeploymentImportRequest,
        DeploymentPlanEntry,
    )
    from gpustack.schemas.models import ModelCreate

    monkeypatch.setattr(models, "load_pd_deployment_resolution", resolve)
    import_entry = DeploymentPlanEntry(
        index=0,
        name="legacy-pd",
        action=DeploymentActionEnum.UPDATE,
    )
    import_request = DeploymentImportRequest(
        content="name: legacy-pd", dry_run=True, versioned_pd=True
    )
    await models._prepare_import_pd_plan(
        None,
        import_request,
        import_entry,
        ModelCreate.model_validate(draft),
        model,
        12,
    )
    assert import_entry.errors == []
    assert import_entry.pd_preview is not None
    assert import_entry.pd_preview.status == "satisfied"
    assert "kv_event_routing" in import_entry.pd_preview.available_features

    update = ModelUpdate.model_validate(
        {
            **draft,
            "pd_plan_commit": {
                **preview.commit_context.model_dump(),
                "preview_token": preview.preview_token,
            },
        }
    )
    plan = await models._confirm_pd_model_update(None, ctx, model, update)
    assert plan is not None

    # Changing the count-only selector fails resolution with invalid_roles.
    changed_draft = {
        **draft,
        "roles": [
            {
                "name": "prefill",
                "replicas": 1,
                "gpu_selector": {"gpu_ids": None, "gpus_per_replica": 4},
            },
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1, "backend": "MindIE-Motor"},
        ],
    }
    rejected = await pd_modes.resolve_pd_deployment(
        None,
        ctx,
        PDDeploymentResolveRequest.model_validate(
            {"model_id": 7, "deployment": changed_draft}
        ),
    )
    assert rejected.status == "mismatch"
    assert any(r.code == "invalid_roles" for r in rejected.reasons)


@pytest.mark.asyncio
async def test_list_pd_modes_uses_default_recipe_policy_and_keeps_legacy_mode():
    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server.pd.mode_catalog import get_pd_mode

    result = await list_pd_modes(params=params(), search=None)
    listed = {item.name: item for item in result.items}

    for mode_name in (
        PDModeEnum.SGLANG_MOONCAKE.value,
        PDModeEnum.SGLANG_NIXL.value,
    ):
        assert (
            listed[mode_name].router.membership_update
            == PDRouterMembershipUpdateEnum.RESTART
        )
        assert not listed[mode_name].router_variants
        mode = get_pd_mode(mode_name)
        assert mode.router.membership_update == PDRouterMembershipUpdateEnum.RESTART
        assert (
            mode.router_for_version("0.5.23").membership_update
            == PDRouterMembershipUpdateEnum.DYNAMIC
        )


def _sglang_test_engine():
    return SimpleNamespace(
        service_version="0.5.23",
        platform="linux/amd64",
        docker_image="gpustack/runner:cuda13.0-sglang0.5.23",
        image_manifest_digest="sha256:" + "b" * 64,
        bundles=[
            {
                "name": "sgl-router",
                "version": "0.1.0",
                "entrypoint": "/usr/local/bin/sgl-router",
                "launch_mode": "native_binary",
                "args": [],
                "cli_flags": [
                    "--model-id",
                    "--no-tokenizer",
                    "--host",
                    "--port",
                    "--worker-urls",
                ],
            },
            {
                "name": "sglang-router",
                "version": "0.3.2",
                "entrypoint": "python3",
                "args": ["-m", "sglang_router.launch_router"],
                "cli_flags": [
                    "--pd-disaggregation",
                    "--host",
                    "--port",
                    "--prefill",
                    "--decode",
                    "--prometheus-host",
                    "--prometheus-port",
                ],
            },
        ],
        dependencies={
            "nixl": "1.0.0",
            "mooncake-transfer-engine": "0.3.10",
            "sgl-router": "0.1.0",
            "sglang-router": "0.3.2",
        },
    )


@pytest.mark.parametrize(
    "mode_name,topology,backend,vendor,router_overrides,expected",
    [
        ("sglang-mooncake", "pd", "SGLang", "nvidia", {}, "restart"),
        (
            "sglang-mooncake",
            "pd",
            "SGLang",
            "nvidia",
            {"backend": "SGLang Model Gateway"},
            "dynamic",
        ),
        ("sglang-mooncake", "epd", "SGLang", "nvidia", {}, "restart"),
        (
            "sglang-mooncake",
            "epd",
            "SGLang",
            "nvidia",
            {"backend": "SGLang Model Gateway"},
            "dynamic",
        ),
        ("sglang-nixl", "pd", "SGLang", "nvidia", {}, "restart"),
        (
            "sglang-nixl",
            "pd",
            "SGLang",
            "nvidia",
            {"backend": "SGLang Model Gateway"},
            "dynamic",
        ),
        ("sglang-nixl", "epd", "SGLang", "nvidia", {}, "restart"),
        (
            "sglang-nixl",
            "epd",
            "SGLang",
            "nvidia",
            {"backend": "SGLang Model Gateway"},
            "dynamic",
        ),
        ("vllm-nixl", "pd", "vLLM", "nvidia", {}, "dynamic"),
        (
            "vllm-nixl",
            "pd",
            "vLLM",
            "nvidia",
            {
                "image_name": "example/vllm-router:custom",
                "run_command": "vllm-router --enable-igw",
            },
            "dynamic",
        ),
        (
            "vllm-nixl",
            "pd",
            "vLLM",
            "nvidia",
            {"backend_parameters": ["--enable-igw"]},
            "restart",
        ),
        ("vllm-nixl", "epd", "vLLM", "nvidia", {}, "restart"),
        ("vllm-mooncake", "pd", "vLLM", "nvidia", {}, "restart"),
        ("vllm-ascend-mooncake", "pd", "vLLM", "ascend", {}, "dynamic"),
        (
            "vllm-ascend-mooncake",
            "pd",
            "vLLM",
            "ascend",
            {
                "image_name": "example/vllm-router:custom",
                "run_command": "vllm-router --enable-igw",
            },
            "dynamic",
        ),
        ("vllm-ascend-mooncake", "epd", "vLLM", "ascend", {}, "restart"),
        (
            "custom",
            "pd",
            "vLLM",
            "nvidia",
            {"run_command": "router --peers {{prefill_urls | join(',')}}"},
            "restart",
        ),
        (
            "custom",
            "pd",
            "vLLM",
            "nvidia",
            {"run_command": "router --port 8080"},
            "manual",
        ),
    ],
)
def test_reported_membership_policy_equals_bound_recipe_policy(
    mode_name, topology, backend, vendor, router_overrides, expected
):
    from datetime import datetime, timezone
    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import (
        DisaggregationSpec,
        ModelPublic,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.server.model_revisions import (
        model_pd_membership_update,
        public_pd_plan,
    )
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.server.pd.router_membership import membership_policy
    from gpustack.worker.pd_execution import project_pd_execution_model

    roles = (
        [RoleSpec(name="encoder"), RoleSpec(name="prefill"), RoleSpec(name="decode")]
        if topology == "epd"
        else [RoleSpec(name="prefill"), RoleSpec(name="decode")]
    )
    roles.append(RoleSpec(name="router", **router_overrides))
    now = datetime.now(timezone.utc)
    model = ModelPublic(
        id=1,
        name="pd-model",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend=backend,
        image_name=None if backend == "SGLang" else "example/engine:release",
        disaggregation=DisaggregationSpec(mode=mode_name, topology=topology),
        roles=roles,
        created_at=now,
        updated_at=now,
    )
    runners = {"SGLang": [_sglang_test_engine()]} if backend == "SGLang" else {}
    resolution = resolve_pd_deployment(
        model,
        {vendor},
        {},
        runners,
        router_platforms={"linux/amd64"},
    )
    assert resolution.plan is not None, resolution.reasons
    projected = project_pd_execution_model(
        model,
        PDExecutionConfig(
            revision=1,
            spec=model.model_dump(mode="json"),
            plan=resolution.plan,
        ),
    )
    runtime_policy = membership_policy(projected)
    plan_data = resolution.plan.model_dump(mode="json")

    assert runtime_policy.value == expected
    assert resolution.membership_update == runtime_policy
    assert public_pd_plan(plan_data).membership_update == runtime_policy
    assert model_pd_membership_update(model, plan_data) == runtime_policy


@pytest.mark.asyncio
async def test_model_api_reports_bound_recipe_and_legacy_membership_policy(
    monkeypatch, caplog
):
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from sqlalchemy import event
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.routes import models as model_routes
    from gpustack.schemas.common import PaginatedList, Pagination
    from gpustack.schemas.model_revisions import ModelRevision, PDExecutionConfig
    from gpustack.schemas.models import (
        DisaggregationSpec,
        Model,
        ModelPublic,
        PDRevisionState,
        RoleDefaultSuppressions,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server.deps import get_session, get_tenant_context
    from gpustack.server.model_revisions import (
        list_pd_revision_summaries,
        model_pd_membership_update,
    )
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.server.pd.router_membership import membership_policy
    from gpustack.worker.pd_execution import project_pd_execution_model

    now = datetime.now(timezone.utc)
    sglang_roles = [
        RoleSpec(name="prefill"),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    sglang_draft = ModelPublic(
        id=1,
        name="sglang-bound",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="SGLang",
        disaggregation=DisaggregationSpec(mode="sglang-mooncake", topology="pd"),
        roles=sglang_roles,
        created_at=now,
        updated_at=now,
    )
    sglang_plan = resolve_pd_deployment(
        sglang_draft,
        {"nvidia"},
        {},
        {"SGLang": [_sglang_test_engine()]},
        router_platforms={"linux/amd64"},
    ).plan
    assert sglang_plan is not None

    epd_roles = [
        RoleSpec(name="encoder"),
        RoleSpec(name="prefill"),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    epd_draft = ModelPublic(
        id=2,
        name="vllm-epd-starting",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vLLM",
        image_name="example/engine:release",
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="epd"),
        roles=epd_roles,
        created_at=now,
        updated_at=now,
    )
    epd_plan = resolve_pd_deployment(
        epd_draft,
        {"nvidia"},
        {},
        {},
        router_platforms={"linux/amd64"},
    ).plan
    assert epd_plan is not None

    suppressed_roles = [
        RoleSpec(name="prefill"),
        RoleSpec(name="decode"),
        RoleSpec(
            name="router",
            default_suppressions=RoleDefaultSuppressions(
                backend_parameters=["--decode"]
            ),
        ),
    ]
    suppressed_draft = ModelPublic(
        id=5,
        name="vllm-suppressed",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vLLM",
        image_name="example/engine:release",
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
        roles=suppressed_roles,
        created_at=now,
        updated_at=now,
    )
    suppressed_resolution = resolve_pd_deployment(
        suppressed_draft,
        {"nvidia"},
        {},
        {},
        router_platforms={"linux/amd64"},
    )
    assert suppressed_resolution.plan is not None
    assert (
        suppressed_resolution.membership_update == PDRouterMembershipUpdateEnum.RESTART
    )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(
                SQLModel.metadata.create_all,
                tables=[Model.__table__, ModelRevision.__table__],
            )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            bound = Model(
                id=1,
                name="sglang-bound",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="SGLang",
                replicas=1,
                disaggregation=DisaggregationSpec(
                    mode="sglang-mooncake", topology="pd"
                ),
                roles=sglang_roles,
                pd_revision_state=PDRevisionState(running_revision_id=10),
            )
            starting = Model(
                id=2,
                name="vllm-epd-starting",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="vLLM",
                image_name="example/engine:release",
                replicas=1,
                disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="epd"),
                roles=epd_roles,
                pd_revision_state=PDRevisionState(target_revision_id=20),
            )
            legacy = Model(
                id=3,
                name="sglang-legacy",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="SGLang",
                backend_version="0.5.23",
                replicas=1,
                disaggregation=DisaggregationSpec(
                    mode="sglang-mooncake", topology="pd"
                ),
                roles=sglang_roles,
                pd_revision_state=None,
            )
            stopped = Model(
                id=4,
                name="sglang-stopped",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="SGLang",
                replicas=0,
                disaggregation=DisaggregationSpec(
                    mode="sglang-mooncake", topology="pd"
                ),
                roles=sglang_roles,
                pd_revision_state=PDRevisionState(),
            )
            suppressed = Model(
                id=5,
                name="vllm-suppressed",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="vLLM",
                image_name="example/engine:release",
                replicas=1,
                disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
                roles=suppressed_roles,
                pd_revision_state=PDRevisionState(running_revision_id=50),
            )
            corrupt = Model(
                id=6,
                name="sglang-corrupt-plan",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="SGLang",
                replicas=1,
                disaggregation=DisaggregationSpec(
                    mode="sglang-mooncake", topology="pd"
                ),
                roles=sglang_roles,
                pd_revision_state=PDRevisionState(running_revision_id=60),
            )
            plain = Model(
                id=7,
                name="non-pd",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="vLLM",
                replicas=1,
            )
            stale_rev1_roles = [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(
                    name="router",
                    default_suppressions=RoleDefaultSuppressions(
                        backend_parameters=["--enable-igw"]
                    ),
                ),
            ]
            stale_rev2_roles = [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode"),
                RoleSpec(name="router"),
            ]
            stale_rev1_draft = ModelPublic(
                id=8,
                name="vllm-stale-running",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="vLLM",
                image_name="example/engine:release",
                disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
                roles=stale_rev1_roles,
                created_at=now,
                updated_at=now,
            )
            stale_rev1_plan = resolve_pd_deployment(
                stale_rev1_draft,
                {"nvidia"},
                {},
                {},
                router_platforms={"linux/amd64"},
            ).plan
            assert stale_rev1_plan is not None
            stale_rev2_plan = resolve_pd_deployment(
                stale_rev1_draft.model_copy(update={"roles": stale_rev2_roles}),
                {"nvidia"},
                {},
                {},
                router_platforms={"linux/amd64"},
            ).plan
            assert stale_rev2_plan is not None
            stale_running = Model(
                id=8,
                name="vllm-stale-running",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend="vLLM",
                image_name="example/engine:release",
                replicas=1,
                disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
                roles=stale_rev2_roles,
                pd_revision_state=PDRevisionState(running_revision_id=80),
            )
            stale_rev1_spec = stale_rev1_draft.model_dump(mode="json")
            native_planless = [
                Model(
                    id=model_id,
                    name=name,
                    source=SourceEnum.LOCAL_PATH,
                    local_path="/model",
                    backend="SGLang",
                    backend_version=version,
                    replicas=1,
                    disaggregation=DisaggregationSpec(
                        mode="sglang-mooncake", topology="pd"
                    ),
                    roles=sglang_roles,
                    pd_revision_state=None,
                )
                for model_id, name, version in (
                    (9, "sglang-native-pinned", "1.0.0"),
                    (10, "sglang-native-unpinned", None),
                )
            ]
            all_models = [
                bound,
                starting,
                legacy,
                stopped,
                suppressed,
                corrupt,
                plain,
                stale_running,
                *native_planless,
            ]
            session.add_all(
                [
                    *all_models,
                    ModelRevision(
                        id=10,
                        model_id=1,
                        revision=1,
                        spec={
                            "roles": [r.model_dump(mode="json") for r in sglang_roles]
                        },
                        plan=sglang_plan.model_dump(mode="json"),
                    ),
                    ModelRevision(
                        id=20,
                        model_id=2,
                        revision=1,
                        spec={"roles": [r.model_dump(mode="json") for r in epd_roles]},
                        plan=epd_plan.model_dump(mode="json"),
                    ),
                    ModelRevision(
                        id=40,
                        model_id=4,
                        revision=1,
                        spec={
                            "roles": [r.model_dump(mode="json") for r in sglang_roles]
                        },
                        plan=sglang_plan.model_dump(mode="json"),
                    ),
                    ModelRevision(
                        id=50,
                        model_id=5,
                        revision=1,
                        spec={
                            "roles": [
                                r.model_dump(mode="json") for r in suppressed_roles
                            ]
                        },
                        plan=suppressed_resolution.plan.model_dump(mode="json"),
                    ),
                    ModelRevision(
                        id=60,
                        model_id=6,
                        revision=1,
                        spec={},
                        plan={
                            "invalid": True,
                            "roles": {"router": {"env": {"TOKEN": "super-secret-val"}}},
                        },
                    ),
                    ModelRevision(
                        id=80,
                        model_id=8,
                        revision=1,
                        spec=stale_rev1_spec,
                        plan=stale_rev1_plan.model_dump(mode="json"),
                    ),
                    ModelRevision(
                        id=81,
                        model_id=8,
                        revision=2,
                        spec={
                            "roles": [
                                r.model_dump(mode="json") for r in stale_rev2_roles
                            ]
                        },
                        plan=stale_rev2_plan.model_dump(mode="json"),
                    ),
                ]
            )
            await session.commit()

            queries = []

            @event.listens_for(engine.sync_engine, "before_cursor_execute")
            def count_queries(_, __, statement, *args):
                queries.append(statement)

            _, statuses, active_plans, active_specs = await list_pd_revision_summaries(
                session, [bound, starting, legacy, stopped, suppressed, corrupt, plain]
            )
            assert len(queries) == 2
            assert "model_revisions.spec" not in " ".join(queries)
            assert set(statuses) == {1, 2, 4, 5, 6}
            assert active_plans[1] == sglang_plan.model_dump(mode="json")
            assert active_plans[2] == epd_plan.model_dump(mode="json")
            assert active_plans[4] == sglang_plan.model_dump(mode="json")
            assert active_specs == {}

            _, _, _, stale_specs = await list_pd_revision_summaries(session, all_models)
            assert set(stale_specs) == {8}

            ctx = SimpleNamespace(
                is_admin=True,
                is_org_admin=True,
                user=SimpleNamespace(kind="user"),
            )
            monkeypatch.setattr(
                model_routes, "assert_resource_visible", lambda *a, **k: None
            )
            monkeypatch.setattr(
                model_routes, "tenant_list_conditions", lambda *a, **k: []
            )
            monkeypatch.setattr(
                model_routes, "cluster_scoped_system", lambda _ctx: False
            )
            monkeypatch.setattr(
                model_routes, "model_members_stale", AsyncMock(return_value=False)
            )
            monkeypatch.setattr(
                model_routes, "is_lora_list_stale", lambda _model: False
            )

            @asynccontextmanager
            async def fake_async_session():
                yield session

            monkeypatch.setattr(model_routes, "async_session", fake_async_session)
            monkeypatch.setattr(
                Model,
                "paginated_by_query",
                AsyncMock(
                    return_value=PaginatedList(
                        items=all_models,
                        pagination=Pagination(
                            page=1,
                            perPage=20,
                            total=len(all_models),
                            totalPage=1,
                        ),
                    )
                ),
            )

            with caplog.at_level("WARNING", logger="gpustack.server.model_revisions"):
                listed = await model_routes.get_models(
                    ctx=ctx,
                    params=params(),
                    search=None,
                    categories=None,
                    cluster_id=None,
                    state=None,
                    backend=None,
                    include_pd_status=True,
                )
            by_id = {item.id: item for item in listed.items}
            assert by_id[1].pd_membership_update == PDRouterMembershipUpdateEnum.RESTART
            assert by_id[2].pd_membership_update == PDRouterMembershipUpdateEnum.RESTART
            assert by_id[3].pd_membership_update == PDRouterMembershipUpdateEnum.DYNAMIC
            assert by_id[4].pd_membership_update == PDRouterMembershipUpdateEnum.RESTART
            assert by_id[5].pd_membership_update == PDRouterMembershipUpdateEnum.RESTART
            assert by_id[6].pd_membership_update is None
            assert by_id[7].pd_membership_update is None
            assert by_id[8].pd_membership_update == PDRouterMembershipUpdateEnum.RESTART
            assert "Invalid persisted PD plan for model 6" in caplog.text
            assert "super-secret-val" not in caplog.text

            async def one_by_id(sess, model_id, **_kwargs):
                return await sess.get(Model, model_id)

            monkeypatch.setattr(
                Model,
                "one_by_id",
                classmethod(lambda cls, s, mid, **kw: one_by_id(s, mid, **kw)),
            )

            for item in all_models:
                item.instances = []
            bound_detail = await model_routes.get_model(session, ctx, 1)
            starting_detail = await model_routes.get_model(session, ctx, 2)
            legacy_detail = await model_routes.get_model(session, ctx, 3)
            stopped_detail = await model_routes.get_model(session, ctx, 4)
            suppressed_detail = await model_routes.get_model(session, ctx, 5)
            corrupt_detail = await model_routes.get_model(session, ctx, 6)
            plain_detail = await model_routes.get_model(session, ctx, 7)
            stale_detail = await model_routes.get_model(session, ctx, 8)

            app = FastAPI()
            app.include_router(model_routes.router, prefix="/v2/models")
            app.dependency_overrides[get_tenant_context] = lambda: ctx
            app.dependency_overrides[get_session] = lambda: session
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.get("/v2/models?include_pd_status=true")
                assert response.status_code == 200
                policies = {
                    row["id"]: row["pd_membership_update"]
                    for row in response.json()["items"]
                }
                for model in [legacy, *native_planless]:
                    expected = (
                        PDRouterMembershipUpdateEnum.DYNAMIC
                        if model is legacy
                        else PDRouterMembershipUpdateEnum.RESTART
                    )
                    assert model_pd_membership_update(model) == expected
                    assert policies[model.id] == expected.value
                    detail = await client.get(f"/v2/models/{model.id}")
                    assert detail.status_code == 200
                    assert detail.json()["pd_membership_update"] == expected.value

            stale_runtime = membership_policy(
                project_pd_execution_model(
                    ModelPublic.model_validate(stale_running),
                    PDExecutionConfig(
                        revision=1,
                        spec=stale_rev1_spec,
                        plan=stale_rev1_plan,
                    ),
                )
            )

            assert (
                bound_detail.pd_membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert bound_detail.pd_running_plan is not None
            assert (
                bound_detail.pd_running_plan.membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert (
                starting_detail.pd_membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert starting_detail.pd_running_plan is None
            assert (
                legacy_detail.pd_membership_update
                == PDRouterMembershipUpdateEnum.DYNAMIC
            )
            assert (
                stopped_detail.pd_membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert stopped_detail.pd_running_plan is None
            assert (
                suppressed_detail.pd_membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert (
                suppressed_detail.pd_running_plan.membership_update
                == PDRouterMembershipUpdateEnum.RESTART
            )
            assert corrupt_detail.pd_membership_update is None
            assert plain_detail.pd_membership_update is None
            assert stale_runtime == PDRouterMembershipUpdateEnum.RESTART
            assert stale_detail.pd_membership_update == stale_runtime
            assert stale_detail.pd_running_plan.membership_update == stale_runtime
            assert by_id[8].pd_membership_update == stale_runtime
    finally:
        await engine.dispose()
