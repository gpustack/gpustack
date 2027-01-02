from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack.schemas.models import ModelCreate, PDCommitContext, PDPlanCommit
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.server.pd import (
    mode_resolver as pd_mode_resolver,
    plan_commit as pd_plan_commit,
)
from gpustack.server.pd.mode_catalog import parse_pd_mode_catalog, search_pd_recipes
from tests.pd_role_catalog import use_test_role_catalog  # noqa: F401

pytestmark = pytest.mark.usefixtures('use_test_role_catalog')


@pytest.fixture
def epd_catalog(monkeypatch):
    path = Path(__file__).parents[2]
    raw = yaml.safe_load((path / "gpustack/assets/pd-modes.yaml").read_text())
    fixture = yaml.safe_load(
        (path / "tests/fixtures/vllm_nixl_epd_recipe.yaml").read_text()
    )
    mode = next(item for item in raw["modes"] if item["name"] == "vllm-nixl")
    mode["recipes"] = [
        recipe for recipe in mode["recipes"] if recipe["topology"] != "epd"
    ] + [fixture]
    catalog = parse_pd_mode_catalog(raw)
    monkeypatch.setattr(pd_mode_resolver, "load_pd_mode_catalog", lambda: catalog)
    return catalog


def _draft(*, mode="vllm-nixl", meta=None, router=None):
    roles = [{"name": role} for role in ("encoder", "prefill", "decode")] + [
        {"name": "router", **(router or {})}
    ]
    return ModelCreate.model_validate(
        dict(
            name="vision",
            source="local_path",
            local_path="/model",
            backend="vLLM",
            disaggregation={"mode": mode, "topology": "epd"},
            meta=meta if meta is not None else {"input_modalities": ["image"]},
            roles=roles,
        )
    )


def _runner(tag="0.33.0", platform="linux/amd64", dependencies=None, digest=None):
    return SimpleNamespace(
        service_version=tag,
        docker_image=f"example/engine:{tag}",
        platform=platform,
        image_manifest_digest=digest or ("sha256:" + "2" * 64),
        dependencies=(
            dependencies
            if dependencies is not None
            else {"nixl-cu12": "1", "mooncake-transfer-engine": "0.3.9"}
        ),
        bundles=[],
    )


def test_epd_keeps_independent_version_keys_without_comparing_them_as_releases():
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    draft = _draft()
    draft.backend = 'vendor'
    draft.backend_version = 'prefill-build'
    draft.roles[0].backend_version = 'encoder-build'
    backend = InferenceBackend(
        backend_name='vendor',
        backend_family='vLLM',
        version_configs=VersionConfigDict(
            root={
                key: {'image_name': f'example/vendor:{key}'}
                for key in ('encoder-build', 'prefill-build')
            }
        ),
    )
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {'nvidia'}, {'vendor': backend}, {}
    )
    assert result.plan is not None, result.reasons
    assert result.status == 'needs_confirmation'
    for role in ('encoder', 'prefill'):
        assert result.plan.roles[role].backend_version == f'{role}-build'
        assert any(
            reason.role == role and reason.code == 'version_unconfirmed'
            for reason in result.reasons
        )


def test_epd_uses_compact_standalone_router_for_the_router_worker_platform():
    from tests.pd_role_catalog import role_catalog

    images = role_catalog()
    for image in images.images:
        for program in image.programs:
            if program.name == 'vLLM Router':
                program.cli_flags = None
    draft = _draft(mode='vllm-mooncake')
    runner = _runner(dependencies={'mooncake-transfer-engine': '0.3.9'})
    result = pd_mode_resolver.resolve_pd_deployment(
        draft,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=images,
        router_platforms={'linux/arm64'},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.image_source == 'role_catalog'
    assert router.bundle.version == '0.1.17'
    assert router.artifact.platform == 'linux/arm64'
    assert router.bundle.cli_flags is None


@pytest.mark.parametrize(
    ('packaged_version', 'compact'),
    [(None, False), ('0.1.17', False), ('0.1.18', False), ('0.1.18', True)],
)
def test_published_mooncake_epd_uses_distinct_kv_and_ec_ports(
    packaged_version, compact
):
    import json
    import shlex

    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic
    from gpustack.worker.pd_execution import project_pd_execution_model
    from gpustack.worker.pd_router import PeerAddress, apply_managed_router

    draft = _draft(mode="vllm-mooncake")
    runner = _runner(dependencies={"mooncake-transfer-engine": "0.3.9"})
    if packaged_version:
        runner.dependencies["vllm-router-native"] = packaged_version
        if compact:
            runner.image_index_digest = 'sha256:' + 'b' * 64
            runner.bundles = [
                {
                    'name': 'vllm-router',
                    'version': packaged_version,
                    'entrypoint': '/usr/local/bin/vllm-router',
                }
            ]
        else:
            runner.image_manifest_digest = None
            runner.bundles = None
    result = pd_mode_resolver.resolve_pd_deployment(
        draft,
        {"nvidia"},
        {},
        {"vLLM": [runner]},
        role_catalog=(
            RoleImageCatalog(schema_version=1, images=[]) if packaged_version else None
        ),
    )
    assert pd_mode_resolver.resolution_can_commit(result), result.reasons
    plan = result.plan
    assert plan.topology == "epd"
    assert any(
        item.mode == "vllm-mooncake"
        for item in search_pd_recipes(topology="epd", transport="Mooncake").items
    )
    assert set(plan.roles) == {"encoder", "prefill", "decode", "router"}
    assert plan.roles["router"].bundle.launch_mode == (
        None if compact else "native_binary"
    )
    assert plan.roles["prefill"].required_env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == (
        "{{ports.bootstrap}}"
    )
    assert {port.name for port in plan.roles["prefill"].ports} == {
        "bootstrap",
        "ec_control",
    }
    assert (
        plan.mode_spec.role("decode").connector["kv_connector"] == "MooncakeConnector"
    )

    spec = draft.model_dump(mode="json")
    model = ModelPublic.model_validate(
        {
            **spec,
            "id": 1,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
    )
    model = project_pd_execution_model(
        model, PDExecutionConfig(revision=1, spec=spec, plan=plan)
    )
    router = apply_managed_router(
        model,
        "router",
        peers={
            "encoder": [PeerAddress("10.0.0.1", 8001)],
            "prefill": [
                PeerAddress("10.0.0.2", 8002, {"ec_control": 8003, "bootstrap": 8004})
            ],
            "decode": [PeerAddress("10.0.0.3", 8005)],
        },
        variables={"worker_ip": "10.0.0.4", "port": 8006, "ports.prometheus": 8007},
    )
    argv = shlex.split(router.run_command) + router._rendered_router_parameters
    if packaged_version:
        assert router.image_name == runner.docker_image
        if compact:
            assert (
                plan.roles['router'].artifact.manifest_digest
                == runner.image_manifest_digest
            )
        assert plan.roles['router'].bundle.version == packaged_version
        assert argv[0] == "/usr/local/bin/vllm-router"
    assert argv[argv.index("--kv-connector") + 1] == "mooncake"
    assert argv[argv.index("--prefill") + 1 : argv.index("--prefill") + 3] == [
        "http://10.0.0.2:8002",
        "8004",
    ]
    assert json.loads(argv[argv.index("--epd-config") + 1]) == {
        "encoder_urls": ["http://10.0.0.1:8001"],
        "consumer_zmq_addrs": {"http://10.0.0.2:8002": "tcp://10.0.0.2:8003"},
    }


@pytest.mark.parametrize("packaged", [False, True])
def test_published_ascend_epd_uses_npu_ec_and_ascend_kv(packaged):
    import json

    draft = _draft(mode="vllm-ascend-mooncake")
    runner = _runner(
        tag="0.32.0",
        platform="linux/arm64",
        dependencies={"mooncake-transfer-engine-npu": "0.3.14"},
    )
    if packaged:
        runner.dependencies["vllm-router-native"] = "0.1.17"
        runner.bundles = None
    result = pd_mode_resolver.resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [runner]},
        role_catalog=(
            RoleImageCatalog(schema_version=1, images=[]) if packaged else None
        ),
    )
    assert result.status == "satisfied", result.reasons
    plan = result.plan
    router = plan.roles["router"]
    assert router.bundle.launch_mode == "native_binary"
    assert router.entrypoint == ["/usr/local/bin/vllm-router"]
    assert (router.image_name == runner.docker_image) == packaged
    args = router.required_args
    assert args[args.index("--kv-connector") + 1] == "nixl"
    encoder_args = plan.roles["encoder"].required_args
    ec = json.loads(encoder_args[encoder_args.index("--ec-transfer-config") + 1])
    assert ec["ec_buffer_device"] == "npu"
    assert ec["ec_connector_extra_config"]["mooncake_protocol"] == "ascend"
    assert {port.name for port in plan.roles["prefill"].ports} == {
        "kv_port",
        "ec_control",
    }
    assert plan.mode_spec.role("decode").connector["kv_connector"] == (
        "MooncakeConnectorV1"
    )
    assert plan.roles["prefill"].required_env["HCCL_INTRA_ROCE_ENABLE"] == "1"


def test_published_nixl_epd_declares_dp_sized_kv_side_channel_ports():
    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic, role_effective_model
    from gpustack.utils.model_ports import connector_port_requests
    from gpustack.worker.pd_execution import project_pd_execution_model

    draft = _draft(mode="vllm-nixl")
    for role in draft.roles:
        if role.name in ("prefill", "decode"):
            role.backend_parameters = ["--tp=2", "--data-parallel-size", "2"]

    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    plan = result.plan
    for role in ("prefill", "decode"):
        plan_band = next(
            port for port in plan.roles[role].ports if port.name == "kv_side_channel"
        )
        spec_band = next(
            port
            for port in plan.mode_spec.role(role).ports
            if port.name == "kv_side_channel"
        )
        assert plan_band.count == "{{data_parallel_size}}"
        assert spec_band.count == "{{data_parallel_size}}"

    spec = draft.model_dump(mode="json")
    model = ModelPublic.model_validate(
        {
            **spec,
            "id": 1,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
    )
    projected = project_pd_execution_model(
        model, PDExecutionConfig(revision=1, spec=spec, plan=plan)
    )
    for role in ("prefill", "decode"):
        effective = role_effective_model(projected, role)
        assert (
            dict(connector_port_requests(effective, role, [4]))["kv_side_channel"] == 2
        )


@pytest.mark.parametrize(
    'platform, version_tag',
    [('linux/amd64', 'v0.1.18-x86_64'), ('linux/arm64', 'v0.1.17')],
)
def test_epd_selects_a_native_independent_router_and_every_engine(
    epd_catalog, platform, version_tag
):
    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(), {"nvidia"}, {}, {"vLLM": [_runner(platform=platform)]}
    )
    assert result.status == "satisfied", result.reasons
    assert set(result.plan.roles) == {"encoder", "prefill", "decode", "router"}
    assert result.plan.roles["encoder"].backend_parameters == [
        "--tensor-parallel-size",
        "1",
    ]
    for role in ("prefill", "decode"):
        assert not result.plan.roles[role].backend_parameters
    native = result.plan.roles["router"]
    assert native.bundle.launch_mode == "native_binary"
    assert "--epd-config" in native.bundle.cli_flags
    assert native.artifact.platform == platform
    assert native.image_name == f'gpustack/mirrored-vllm-router:{version_tag}'
    assert native.artifact.manifest_digest
    assert native.entrypoint == ["/usr/local/bin/vllm-router"]
    assert native.image_name != result.plan.roles["prefill"].image_name


def test_epd_recipe_cannot_select_an_image_withdrawn_from_the_role_catalog(epd_catalog):
    from gpustack.schemas.role_images import RoleImageCatalog

    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(),
        {'nvidia'},
        {},
        {'vLLM': [_runner()]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )

    assert result.plan is None
    assert result.reasons[0].code == 'router_catalog_image_unavailable'


@pytest.mark.parametrize(
    ("pinned", "latest_verified", "fallback_verified", "expected", "status"),
    [
        (None, False, True, "0.33.0", "satisfied"),
        (None, True, True, "0.34.0", "satisfied"),
        ("0.34.0", False, True, "0.34.0", "needs_confirmation"),
        (None, False, False, "0.34.0", "needs_confirmation"),
    ],
)
def test_epd_auto_retries_only_with_verified_runner_evidence(
    epd_catalog, pinned, latest_verified, fallback_verified, expected, status
):
    draft = _draft()
    draft.backend_version = pinned
    latest = _runner("0.34.0")
    fallback = _runner("0.33.0")
    if not latest_verified:
        latest.image_manifest_digest = None
        latest.dependencies = {"mooncake-transfer-engine": "0.3.9"}
    if not fallback_verified:
        fallback.dependencies = {"mooncake-transfer-engine": "0.3.9"}
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [latest, fallback]}
    )

    assert result.status == status, result.reasons
    assert {
        result.plan.roles[name].backend_version
        for name in ("encoder", "prefill", "decode")
    } == {expected}
    assert draft.backend_version == pinned
    assert all(role.backend_version is None for role in draft.roles)


def test_epd_verified_auto_fallback_preserves_a_pinned_role(epd_catalog):
    draft = _draft()
    decode = next(role for role in draft.roles if role.name == "decode")
    decode.backend_version = "0.32.0"
    latest = _runner("0.34.0", dependencies={"mooncake-transfer-engine": "0.3.9"})
    latest.image_manifest_digest = None

    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [latest, _runner(), _runner("0.32.0")]}
    )

    assert result.status == "satisfied", result.reasons
    assert {
        name: result.plan.roles[name].backend_version
        for name in ("encoder", "prefill", "decode")
    } == {"encoder": "0.33.0", "prefill": "0.33.0", "decode": "0.32.0"}


@pytest.mark.parametrize("modalities", [["image"], ["text"]])
def test_epd_custom_router_image_requires_confirmation(epd_catalog, modalities):
    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(
            meta={"input_modalities": modalities},
            router={"image_name": "example/unknown:0.1.17"},
        ),
        {"nvidia"},
        {},
        {"vLLM": [_runner()]},
    )
    assert result.status == "needs_confirmation", result.reasons
    assert result.plan is not None
    assert pd_mode_resolver.resolution_can_commit(result)
    codes = {reason.code for reason in result.reasons}
    assert "epd_native_router_required" not in codes
    assert {
        "version_unconfirmed",
        "router_bundle_unconfirmed",
    } <= codes


def test_epd_nixl_override_preserves_required_ec_configuration(epd_catalog):
    draft = _draft()
    prefill = next(role for role in draft.roles if role.name == "prefill")
    prefill.backend_parameters = [
        '--kv-transfer-config={"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    ]
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )

    assert result.status == "satisfied", result.reasons
    role = result.plan.roles["prefill"]
    assert role.parameter_sources["--kv-transfer-config"] == "role"
    assert "--ec-transfer-config" in role.required_args
    assert "--enable-mm-embeds" in role.required_args


def test_epd_preview_and_bound_router_share_editable_defaults(epd_catalog):
    import shlex

    from gpustack.schemas.model_revisions import PDExecutionConfig
    from gpustack.schemas.models import ModelPublic
    from gpustack.worker.pd_execution import project_pd_execution_model
    from gpustack.worker.pd_router import PeerAddress, apply_managed_router

    draft = _draft(
        router={
            "backend_parameters": ["--host 127.0.0.1", "--decode http://custom:8000"],
            "default_suppressions": {"backend_parameters": ["--prometheus-host"]},
        }
    )
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    router = result.plan.roles["router"]
    assert "--host" in router.required_args
    assert "--prometheus-host" in router.required_args
    assert "--decode" in router.peer_defaults
    assert "--epd-config" in router.peer_defaults
    assert router.parameter_sources["--host"] == "role"
    assert "--prometheus-host" not in router.parameter_sources

    spec = draft.model_dump(mode="json")
    model = ModelPublic.model_validate(
        {
            **spec,
            "id": 1,
            "created_at": "2026-11-01T00:00:00Z",
            "updated_at": "2026-11-01T00:00:00Z",
        }
    )
    # An authored entrypoint can carry its own flags ahead of the recipe.
    # Keep user overrides and generated recipe bindings singular.
    router.entrypoint += ["--prometheus-port", "9999", "--decode", "http://old:9000"]
    saved = PDExecutionConfig(revision=1, spec=spec, plan=result.plan)
    model = project_pd_execution_model(model, saved)
    projected = apply_managed_router(
        model,
        "router",
        peers={
            "encoder": [PeerAddress("10.0.0.1", 8001)],
            "prefill": [PeerAddress("10.0.0.2", 8002, {"ec_control": 8003})],
            "decode": [PeerAddress("10.0.0.3", 8004)],
        },
        variables={"worker_ip": "10.0.0.4", "port": 8005, "ports.prometheus": 8006},
    )
    argv = shlex.split(projected.run_command) + projected._rendered_router_parameters
    assert argv.count("--host") == 1
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv.count("--decode") == 1
    assert argv[argv.index("--decode") + 1] == "http://custom:8000"
    assert "--prometheus-host" not in argv
    assert argv.count("--prometheus-port") == 1
    assert argv[argv.index("--prometheus-port") + 1] == "8006"


@pytest.mark.parametrize(
    "metadata,advisory",
    [
        ({"input_modalities": ["image"]}, None),
        ({}, "image_input_unconfirmed"),
        ({"input_modalities": ["text"]}, "image_input_unsupported"),
    ],
)
def test_epd_model_modality_is_advisory_in_preview(epd_catalog, metadata, advisory):
    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(meta=metadata), {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    assert result.plan and result.plan.topology == "epd"
    assert [reason.code for reason in result.reasons] == (
        [advisory] if advisory else []
    )


@pytest.mark.asyncio
async def test_epd_independent_backend_reads_selected_worker_for_preview_and_save(
    monkeypatch, tmp_path
):
    from gpustack.scheduler import calculator
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from gpustack.schemas.workers import Worker, WorkerStatus
    from tests.pd_role_catalog import role_catalog

    draft = _draft(meta={})
    draft.backend = 'vendor'
    draft.local_path = str(tmp_path / 'worker-only')
    draft.worker_selector = {'pool': 'vision'}
    draft.disaggregation.vendor = 'nvidia'
    worker = Worker(
        name='selected',
        labels={'pool': 'vision'},
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={'name': 'Linux', 'architecture': 'x86_64'},
            pd_execution_versions=[1],
            pd_execution_features=['frozen_backend_family'],
        ),
    )
    backend = InferenceBackend(
        backend_name='vendor',
        owner_principal_id=7,
        backend_family='vLLM',
        version_configs=VersionConfigDict(
            root={'build': {'image_name': 'example/vendor:build'}}
        ),
    )
    monkeypatch.setattr(
        InferenceBackend, 'all_by_fields', AsyncMock(return_value=[backend])
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, 'all_by_fields', AsyncMock(return_value=[worker])
    )
    client = AsyncMock()
    read = client.__aenter__.return_value.read_model_config
    read.return_value = {'model_type': 'llama', 'architectures': ['LlamaForCausalLM']}
    monkeypatch.setattr(calculator, 'WorkerFilesystemClient', lambda: client)
    context = pd_mode_resolver.PDResolutionContext(
        workers_by_cluster={1: [worker]},
        backends_by_scope={('vendor', 7): backend},
        overrides=[],
        role_catalog=role_catalog(),
    )
    preview = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=7, cluster_id=1, resolution_context=context
    )
    assert 'image_input_unsupported' in [reason.code for reason in preview.reasons]
    probe = await pd_mode_resolver.prepare_pd_plan_probe(
        None, draft, owner_principal_id=7, cluster_id=1
    )
    assert probe.image_input_supported is False
    assert read.await_count == 2


@pytest.mark.asyncio
async def test_epd_negative_detection_allows_signed_admission(
    epd_catalog, monkeypatch, config
):
    from gpustack.routes.models import validate_model_in
    from gpustack.scheduler import calculator
    from gpustack.validation.pd import runtime

    source_config = {"architectures": ["LlamaForCausalLM"]}
    monkeypatch.setattr(
        calculator,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=source_config),
    )
    monkeypatch.setattr(
        runtime, "resolve_pairing_model_config", AsyncMock(return_value=source_config)
    )

    newest = _runner("0.34.0", dependencies={"mooncake-transfer-engine": "0.3.9"})
    newest.image_manifest_digest = None

    async def resolve_with_model_facts(_session, draft, **_scope):
        effective = await pd_mode_resolver._resolve_epd_model_facts(draft, [], {})
        return pd_mode_resolver.resolve_pd_deployment(
            effective, {"nvidia"}, {}, {"vLLM": [newest, _runner()]}
        )

    monkeypatch.setattr(
        pd_plan_commit, "load_pd_deployment_resolution", resolve_with_model_facts
    )
    draft = _draft(meta={})
    draft.roles[0].backend_parameters = ["--pipeline-parallel-size", "2"]
    draft.roles[1].backend_parameters = ["--tensor-parallel-size", "2"]
    draft.backend_parameters = ["--data-parallel-size", "2"]
    scope = {"owner_principal_id": 5, "cluster_id": 2, "context": PDCommitContext()}
    preview = await resolve_with_model_facts(None, draft)
    assert preview.status == "satisfied", preview.reasons
    assert "image_input_unsupported" in [reason.code for reason in preview.reasons]
    token = pd_mode_resolver.prepare_pd_preview_token(
        draft, preview.plan, resolution=preview, **scope
    )
    draft.pd_plan_commit = PDPlanCommit(preview_token=token)
    plan = await pd_plan_commit.confirm_pd_plan(None, draft, **scope)

    await validate_model_in(None, draft, owner_principal_id=5, plan_verified=True)
    assert plan == preview.plan
    assert plan.roles["encoder"].backend_version == "0.33.0"
    assert plan.roles["encoder"].backend_parameters == ["--pipeline-parallel-size", "2"]
    assert plan.roles["prefill"].backend_parameters == ["--tensor-parallel-size", "2"]
    assert plan.roles["decode"].backend_parameters == ["--data-parallel-size", "2"]


@pytest.mark.parametrize("from_selector", [True, False])
def test_epd_does_not_inject_encoder_tp_when_the_operator_chooses_resources(
    epd_catalog, from_selector
):
    from gpustack.schemas.models import GPUSelector

    draft = _draft()
    if from_selector:
        draft.roles[0].gpu_selector = GPUSelector(
            gpu_ids=["worker-1:cuda:0", "worker-1:cuda:1"],
            gpus_per_replica=2,
        )
    else:
        draft.run_command = "vllm serve /model --tensor-parallel-size 2"
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    assert not result.plan.roles["encoder"].backend_parameters


def test_epd_rejects_new_top_level_gpu_selector_and_keeps_legacy_stored_compatibility(
    epd_catalog,
):
    from gpustack.schemas.models import GPUSelector

    selector = GPUSelector(
        gpu_ids=["worker-1:cuda:0", "worker-1:cuda:1"],
        gpus_per_replica=2,
    )
    draft = _draft()
    draft.gpu_selector = selector

    rejected = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert rejected.status == "mismatch"
    assert any(
        reason.code == "invalid_roles" and "top-level gpu_selector" in reason.message
        for reason in rejected.reasons
    )

    stored = draft.model_copy(deep=True)
    legacy = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}, stored=stored
    )
    assert legacy.status == "satisfied", legacy.reasons
    assert not legacy.plan.roles["encoder"].backend_parameters


def test_epd_encoder_short_parallelism_flags_preempt_the_single_gpu_default(
    epd_catalog,
):
    draft = _draft()
    draft.roles[0].backend_parameters = ["-tp", "2"]
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    assert result.plan.roles["encoder"].backend_parameters == ["-tp", "2"]


def test_epd_covers_mooncake_on_encoder_and_prefill(epd_catalog):
    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(), {"nvidia"}, {}, {"vLLM": [_runner(dependencies={"nixl-cu12": "1"})]}
    )
    assert result.status == "needs_confirmation"
    reasons = [
        reason
        for reason in result.reasons
        if reason.code == "connector_dependency_unconfirmed"
    ]
    assert {reason.role for reason in reasons} == {"encoder", "prefill"}


def test_pd_preview_accepts_the_existing_custom_router_image_override(epd_catalog):
    draft = _draft(router={"backend": "Custom", "image_name": "example/independent:1"})
    draft.disaggregation.topology = "pd"
    draft.roles.pop(0)
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert (
        result.plan
        and result.plan.roles["router"].image_name == "example/independent:1"
    )
