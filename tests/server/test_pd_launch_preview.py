import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    ModelCreate,
    ModelSpecBase,
    PDCommitContext,
    PDPlanCommit,
    RoleDefaultSuppressions,
)
from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus
from gpustack.server.pd import (
    mode_resolver as pd_mode_resolver,
    plan_commit as pd_plan_commit,
)
from gpustack.server.pd.mode_resolver import (
    load_pd_deployment_resolution,
    resolve_pd_deployment,
)
from gpustack.utils.pd_router_launch import LEGACY_NATIVE_VLLM_ROUTER_IMAGE
from tests.pd_role_catalog import role_catalog, use_test_role_catalog  # noqa: F401

pytestmark = pytest.mark.usefixtures("use_test_role_catalog")


def _assert_no_templates(plan) -> None:
    assert plan is not None
    for role_name, role in plan.roles.items():
        assert role.launch_preview, f"role {role_name!r} has empty launch_preview"
        for token in role.launch_preview:
            assert "{{" not in token, f"placeholder leaked in {role_name}: {token!r}"
            assert "{%" not in token, f"jinja tag leaked in {role_name}: {token!r}"


def _flag_value(argv, flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _ascend_runner(version: str = "0.30.0"):
    return SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        backend_version="8.0",
        service="vllm",
        service_version=version,
        docker_image=f"docker.io/gpustack/runner:cann9.2-910b-vllm{version}",
        platform="linux/arm64",
        image_manifest_digest="sha256:" + "a" * 64,
        dependencies={
            "mooncake-transfer-engine": "0.3.11.post1",
            "vllm-ascend": version,
        },
        bundles=[],
    )


def _cuda_vllm_runner(
    version: str = "0.33.0",
    *,
    discovery: bool = True,
    router_version: str = None,
):
    manifest = "sha256:" + "1" * 64
    dependencies = {"nixl-cu12": "1", "mooncake-transfer-engine": "0.3.9"}
    probe = None
    if discovery:
        dependencies["gpustack-kv-event-sources"] = "1.0.0"
        probe = {
            "schema_version": 1,
            "status": "complete",
            "checked": ["gpustack-kv-event-sources"],
            "mapping_digest": "fixture",
            "image_manifest_digest": manifest,
            "platform": "linux/amd64",
            "source_revision": "fixture",
        }
    if router_version:
        dependencies["vllm-router-native"] = router_version
    return SimpleNamespace(
        backend="cuda",
        backend_variant=None,
        backend_version="12.4",
        service="vllm",
        service_version=version,
        docker_image=f"example/vllm:{version}",
        platform="linux/amd64",
        image_manifest_digest=manifest,
        dependencies=dependencies,
        dependency_probe=probe,
        bundles=[],
    )


def _sglang_runner(version: str = "0.5.23"):
    manifest = "sha256:" + "2" * 64
    return SimpleNamespace(
        backend="cuda",
        backend_variant=None,
        backend_version="12.4",
        service="sglang",
        service_version=version,
        docker_image=f"example/sglang:{version}",
        platform="linux/amd64",
        image_manifest_digest=manifest,
        image_index_digest="sha256:" + "3" * 64,
        dependencies={
            "mooncake-transfer-engine": "0.3.9",
            "nixl-cu12": "1",
            "sglang-router": "0.3.2",
            "sgl-router": "0.1.0",
        },
        bundles=[
            {
                "name": "sgl-router",
                "version": "0.1.0",
                "entrypoint": "/usr/local/bin/sgl-router",
            },
            {
                "name": "sglang-router",
                "version": "0.3.2",
                "entrypoint": "/usr/bin/python3",
                "args": ["-m", "sglang_router.launch_router"],
                "launch_mode": "python_module",
                "cli_flags": ["--pd-disaggregation"],
            },
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_type", "expected_connector"),
    [
        ("deepseek_v4", "MooncakeHybridConnector"),
        ("qwen3", "MooncakeConnectorV1"),
        (None, "MooncakeHybridConnector"),
    ],
)
async def test_ascend_motor_kv_events_launch_preview(
    monkeypatch, model_type, expected_connector
):
    from gpustack.scheduler import scheduler

    draft = ModelSpecBase(
        name="ascend-motor-model",
        source="local_path",
        local_path="/models/ascend",
        backend="vLLM",
        backend_version="0.30.0",
        backend_parameters=['--chat-template="example --dp=4 --tokenizer=custom"'],
        disaggregation=DisaggregationSpec(
            mode="vllm-ascend-mooncake",
            topology="pd",
            features=["kv_event_routing"],
        ),
        roles=[
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "MindIE-Motor"},
        ],
    )
    worker = Worker(
        id=1,
        name="npu-1",
        ip="10.0.0.10",
        cluster_id=1,
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={"name": "Linux", "architecture": "aarch64"},
            pd_execution_versions=[pd_mode_resolver.PD_EXECUTION_SCHEMA_VERSION],
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="Ascend 910B",
                    vendor="ascend",
                    type="cann",
                    arch_family="910b",
                    runtime_version="8.0",
                )
            ],
        ),
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_runner("0.30.0")]},
    )
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    loader = AsyncMock(
        return_value=SimpleNamespace(model_type=model_type),
        side_effect=ValueError("unavailable") if model_type is None else None,
    )
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", loader)

    result = await load_pd_deployment_resolution(
        None, draft, owner_principal_id=1, cluster_id=1
    )
    assert result.status == "satisfied", result.reasons
    plan = result.plan
    _assert_no_templates(plan)

    prefill = plan.roles["prefill"].launch_preview
    assert prefill[:2] == ["vllm", "serve"]
    assert "--chat-template=example --dp=4 --tokenizer=custom" in prefill
    assert "--max-model-len" not in prefill
    assert _flag_value(prefill, "--disable-access-log-for-endpoints") == "/metrics"
    assert "--enable-prompt-tokens-details" in prefill
    assert _flag_value(prefill, "--block-size") == "128"
    assert "--enable-prefix-caching" in prefill
    assert _flag_value(prefill, "--prefix-caching-hash-algo") == "sha256_cbor"
    assert json.loads(_flag_value(prefill, "--kv-events-config")) == {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "topic": "",
    }
    assert json.loads(_flag_value(prefill, "--kv-transfer-config")) == {
        "kv_connector": expected_connector,
        "kv_role": "kv_producer",
    }
    assert _flag_value(prefill, "--served-model-name") == "ascend-motor-model"
    assert "--host" not in prefill
    assert "--port" not in prefill

    decode = plan.roles["decode"].launch_preview
    assert decode[:2] == ["vllm", "serve"]
    assert _flag_value(decode, "--block-size") == "128"
    assert json.loads(_flag_value(decode, "--kv-transfer-config")) == {
        "kv_connector": expected_connector,
        "kv_role": "kv_consumer",
    }
    assert _flag_value(decode, "--served-model-name") == "ascend-motor-model"

    router = plan.roles["router"].launch_preview
    assert router[:3] == ["python3", "-m", "motor.coordinator.main"]
    assert _flag_value(router, "--log-level") == "INFO"
    assert "--host" not in router
    assert "--port" not in router
    assert "--prefill" not in router

    conductor = plan.roles["kv-conductor"].launch_preview
    assert conductor[:3] == ["python3", "-m", "motor.kv_conductor"]
    assert "--host" not in conductor
    assert "--port" not in conductor
    assert _flag_value(conductor, "--maintenance-interval-secs") == "30"


@pytest.mark.parametrize(
    ("meta", "user_params", "expected_len"),
    [
        ({"max_position_embeddings": 32768}, [], "8192"),
        ({"max_model_len": 16384}, [], "8192"),
        ({"text_config": {"max_position_embeddings": 131072}}, [], "8192"),
        ({"language_config": {"max_position_embeddings": 16384}}, [], "8192"),
        ({"max_position_embeddings": 8192}, [], None),
        ({"max_position_embeddings": 4096}, [], None),
        ({}, [], None),
        (None, [], None),
        ({"max_position_embeddings": 32768}, ["--max-model-len", "16384"], "16384"),
    ],
)
def test_vllm_max_model_len_preview_only_when_known_and_gt_8192(
    meta, user_params, expected_len
):
    draft = ModelSpecBase(
        name="len-test",
        source="local_path",
        local_path="/models/len",
        backend="vLLM",
        backend_version="0.33.0",
        meta=meta,
        disaggregation={"mode": "vllm-nixl", "topology": "pd"},
        roles=[
            {"name": "prefill", "backend_parameters": user_params},
            {"name": "decode"},
            {"name": "router"},
        ],
    )
    res = resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_cuda_vllm_runner("0.33.0")]}
    )
    assert res.plan is not None
    _assert_no_templates(res.plan)
    prefill = res.plan.roles["prefill"].launch_preview
    if expected_len is None:
        assert "--max-model-len" not in prefill
    else:
        assert _flag_value(prefill, "--max-model-len") == expected_len
        assert prefill.count("--max-model-len") == 1


@pytest.mark.asyncio
async def test_nixl_preview_commits_decode_only_mtp_despite_warning(monkeypatch):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import models, pd_modes
    from gpustack.scheduler import evaluator
    from gpustack.schemas.model_evaluations import ModelSpec
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType

    flag = "--speculative-config"
    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    draft = {
        "name": "qwen",
        "source": "local_path",
        "local_path": "/models/qwen",
        "cluster_id": 2,
        "backend": "vLLM",
        "backend_version": "0.33.0",
        "backend_parameters": [flag, json.dumps(mtp)],
        "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
        "roles": [
            {"name": "prefill", "backend_parameters": []},
            {"name": "decode", "backend_parameters": None},
            {"name": "router"},
        ],
    }
    config = {
        "model_type": "qwen3_5",
        "layer_types": ["linear_attention", "full_attention"],
    }
    monkeypatch.setattr(
        evaluator, "get_pretrained_config_with_workers", AsyncMock(return_value=config)
    )
    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, ModelSpec.model_validate(draft), []
    )
    assert not compatible
    assert "MTP enabled only on decode" in messages[0]

    async def resolve(_session, deployment, **kwargs):
        return resolve_pd_deployment(
            deployment, {"nvidia"}, {}, {"vLLM": [_cuda_vllm_runner()]}
        )

    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolve)
    cluster = SimpleNamespace(id=2, owner_principal_id=5, deleted_at=None)
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=5,
        org_role=OrgRole.OWNER,
    )
    monkeypatch.setattr(pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    preview = await pd_modes.resolve_pd_deployment(
        None, ctx, PDDeploymentResolveRequest(deployment=draft)
    )
    assert preview.can_commit and preview.preview_token, preview.reasons

    commit = PDPlanCommit(
        preview_token=preview.preview_token, **preview.commit_context.model_dump()
    )
    persist = AsyncMock()
    monkeypatch.setattr(models.Model, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(models, "_persist_model_create", persist)
    session = SimpleNamespace(commit=AsyncMock(), rollback=AsyncMock())
    await models.create_model(session, ctx, ModelCreate(**draft, pd_plan_commit=commit))
    roles = persist.await_args.kwargs["plan"].roles
    assert flag not in roles["prefill"].backend_parameters
    assert json.loads(_flag_value(roles["decode"].backend_parameters, flag)) == mtp


@pytest.mark.parametrize("role_name", ["prefill", "decode", "router"])
@pytest.mark.parametrize("value", ["it's", "two words"])
def test_resolved_pd_parameters_preserve_quoted_values(role_name, value):
    deployment = ModelCreate.model_validate(
        {
            "name": "nixl-pd",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
            "roles": [
                {
                    "name": name,
                    "backend_parameters": (
                        [f'--chat-template="{value}"'] if name == role_name else []
                    ),
                }
                for name in ("prefill", "decode", "router")
            ],
        }
    )
    result = resolve_pd_deployment(
        deployment,
        {"nvidia"},
        {},
        {"vLLM": [_cuda_vllm_runner("0.33.0", router_version="0.1.18")]},
    )
    assert result.status == "satisfied", result.reasons
    role = result.plan.roles[role_name]
    assert f"--chat-template={value}" in role.backend_parameters
    assert f"--chat-template={value}" in role.launch_preview


def test_vllm_nixl_pd_and_kv_events_launch_preview():
    # Standard vLLM NIXL PD without kv_event_routing
    base = ModelCreate.model_validate(
        {
            "name": "nixl-pd",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
            "roles": [{"name": "prefill"}, {"name": "decode"}, {"name": "router"}],
        }
    )
    res = resolve_pd_deployment(
        base,
        {"nvidia"},
        {},
        {"vLLM": [_cuda_vllm_runner("0.33.0", router_version="0.1.18")]},
    )
    assert res.status == "satisfied", res.reasons
    _assert_no_templates(res.plan)

    prefill = res.plan.roles["prefill"].launch_preview
    assert prefill[:2] == ["vllm", "serve"]
    assert json.loads(_flag_value(prefill, "--kv-transfer-config")) == {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"kv_lease_duration": 60},
    }
    assert _flag_value(prefill, "--served-model-name") == "nixl-pd"

    router = res.plan.roles["router"].launch_preview
    assert router[0].endswith("vllm-router")
    assert "--enable-igw" in router
    assert "--vllm-pd-disaggregation" in router
    assert _flag_value(router, "--kv-connector") == "nixl"
    assert _flag_value(router, "--policy") == "cache_aware"
    assert "--prefill-policy" not in router
    assert "--decode-policy" not in router
    assert "--host" not in router
    assert "--port" not in router
    assert "--prometheus-host" not in router
    assert "--prometheus-port" not in router
    assert "--prefill" not in router
    assert "--decode" not in router

    from gpustack.validation.pd.roles import validate_roles

    # Submitting the resolved router backend_parameters back through model
    # validation must succeed without stage-policy rejection.
    submitted = ModelCreate.model_validate(
        {
            "name": "nixl-pd-submit",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {
                    "name": "router",
                    "backend_parameters": list(
                        res.plan.roles["router"].backend_parameters
                    ),
                },
            ],
        }
    )
    validate_roles(submitted)

    # Explicit --policy override renders once in launch_preview; a stored or
    # custom-command role carrying legacy stage-policy flags normalizes to
    # --policy in build_role_launch_preview to match worker runtime behavior.
    override_igw = ModelCreate.model_validate(
        {
            "name": "nixl-pd-policy",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {
                    "name": "router",
                    "backend_parameters": ["--policy=consistent_hash"],
                },
            ],
        }
    )
    override_res = resolve_pd_deployment(
        override_igw,
        {"nvidia"},
        {},
        {"vLLM": [_cuda_vllm_runner("0.33.0", router_version="0.1.18")]},
    )
    assert override_res.status == "satisfied", override_res.reasons
    override_router = override_res.plan.roles["router"].launch_preview
    assert override_router.count("--policy") == 1
    assert _flag_value(override_router, "--policy") == "consistent_hash"
    assert "--prefill-policy" not in override_router
    assert "--decode-policy" not in override_router

    from gpustack.server.pd.launch_preview import build_role_launch_preview

    legacy_role = res.plan.roles["router"].model_copy(
        update={
            "backend_parameters": [
                "--decode-policy=round_robin",
                "--policy=consistent_hash",
            ]
        }
    )
    legacy_preview = build_role_launch_preview("router", legacy_role, res.plan, base)
    assert legacy_preview.count("--policy") == 1
    assert _flag_value(legacy_preview, "--policy") == "consistent_hash"
    assert "--prefill-policy" not in legacy_preview
    assert "--decode-policy" not in legacy_preview

    # Legacy KV event wrapper
    legacy_events = ModelCreate.model_validate(
        {
            "name": "nixl-pd",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {
                "mode": "vllm-nixl",
                "topology": "pd",
                "features": ["kv_event_routing"],
            },
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {
                    "name": "router",
                    "backend": "vLLM Router",
                    "image_name": LEGACY_NATIVE_VLLM_ROUTER_IMAGE,
                },
            ],
        }
    )
    legacy_res = resolve_pd_deployment(
        legacy_events, {"nvidia"}, {}, {"vLLM": [_cuda_vllm_runner("0.33.0")]}
    )
    assert legacy_res.status == "satisfied", legacy_res.reasons
    _assert_no_templates(legacy_res.plan)
    assert legacy_res.plan.roles["prefill"].launch_preview[:2] == [
        "gpustack-vllm-kv-events",
        "serve",
    ]
    assert json.loads(
        _flag_value(
            legacy_res.plan.roles["prefill"].launch_preview, "--kv-events-config"
        )
    ) == {"enable_kv_cache_events": True, "publisher": "zmq", "topic": ""}
    assert (
        _flag_value(legacy_res.plan.roles["router"].launch_preview, "--policy")
        == "kv_aware"
    )

    # Stock vLLM KV event discovery (vllm-router >= 0.1.18)
    stock_events = base.model_copy(
        update={
            "backend_parameters": ['--chat-template="text --disable-scale-out"'],
            "disaggregation": DisaggregationSpec(
                mode="vllm-nixl", topology="pd", features=["kv_event_routing"]
            ),
        }
    )
    stock_res = resolve_pd_deployment(
        stock_events,
        {"nvidia"},
        {},
        {
            "vLLM": [
                _cuda_vllm_runner("0.33.0", discovery=False, router_version="0.1.18")
            ]
        },
    )
    assert stock_res.status == "satisfied", stock_res.reasons
    _assert_no_templates(stock_res.plan)
    stock_prefill = stock_res.plan.roles["prefill"].launch_preview
    assert stock_prefill[:2] == ["vllm", "serve"]
    assert "--chat-template=text --disable-scale-out" in stock_prefill
    assert "--enable-scale-out" in stock_prefill
    assert _flag_value(stock_prefill, "--prefix-caching-hash-algo") == "sha256_cbor"
    assert json.loads(_flag_value(stock_prefill, "--kv-events-config")) == {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
    }


def test_vllm_epd_launch_preview_prunes_unquoted_json_placeholders():
    draft = ModelSpecBase(
        name="epd-vlm",
        source="local_path",
        local_path="/models/vlm",
        backend="vLLM",
        backend_version="0.33.0",
        meta={"input_modalities": ["image"]},
        disaggregation={"mode": "vllm-nixl", "topology": "epd"},
        roles=[
            {
                "name": "encoder",
                "backend_parameters": ['--chat-template="text --tp=4"'],
            },
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router"},
        ],
    )
    res = resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_cuda_vllm_runner("0.33.0")]}
    )
    assert res.plan is not None
    _assert_no_templates(res.plan)

    encoder = res.plan.roles["encoder"].launch_preview
    assert encoder[:2] == ["vllm", "serve"]
    assert json.loads(_flag_value(encoder, "--ec-transfer-config")) == {
        "ec_connector": "ECMooncakeConnector",
        "ec_role": "ec_producer",
        "ec_connector_extra_config": {"mooncake_protocol": "rdma"},
    }
    assert _flag_value(encoder, "--tensor-parallel-size") == "1"
    assert "--chat-template=text --tp=4" in encoder

    prefill = res.plan.roles["prefill"].launch_preview
    assert "--enable-mm-embeds" in prefill
    # ec_ip ("{{worker_ip}}") and unquoted ec_port ({{ports.ec_control}}) are both pruned.
    assert json.loads(_flag_value(prefill, "--ec-transfer-config")) == {
        "ec_connector": "ECMooncakeConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {"mooncake_protocol": "rdma"},
    }

    router = res.plan.roles["router"].launch_preview
    assert "--epd-config" not in router
    assert "--vllm-pd-disaggregation" in router
    assert _flag_value(router, "--prefill-policy") == "cache_aware"


def test_sglang_pd_launch_preview_for_gateway_and_native_router():
    # SGLang + Mooncake (SGLang Model Gateway)
    mooncake_draft = ModelSpecBase(
        name="sglang-mc",
        source="local_path",
        local_path="/models/sglang",
        backend="SGLang",
        backend_version="0.5.23",
        meta={"max_position_embeddings": 32768},
        disaggregation={"mode": "sglang-mooncake", "topology": "pd"},
        roles=[
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "SGLang Model Gateway"},
        ],
    )
    mc_res = resolve_pd_deployment(
        mooncake_draft, {"nvidia"}, {}, {"SGLang": [_sglang_runner("0.5.23")]}
    )
    assert mc_res.status == "satisfied", mc_res.reasons
    _assert_no_templates(mc_res.plan)

    prefill = mc_res.plan.roles["prefill"].launch_preview
    assert prefill[:3] == ["python3", "-m", "sglang.launch_server"]
    assert "--model-path" not in prefill
    assert _flag_value(prefill, "--context-length") == "8192"
    assert "--enable-metrics" in prefill
    assert _flag_value(prefill, "--uvicorn-access-log-exclude-prefixes") == "/metrics"
    assert "--enable-cache-report" in prefill
    assert _flag_value(prefill, "--disaggregation-mode") == "prefill"
    assert _flag_value(prefill, "--disaggregation-transfer-backend") == "mooncake"
    assert "--disaggregation-bootstrap-port" not in prefill
    assert _flag_value(prefill, "--served-model-name") == "sglang-mc"

    gw_router = mc_res.plan.roles["router"].launch_preview
    assert gw_router[:3] == ["/usr/bin/python3", "-m", "sglang_router.launch_router"]
    assert "--pd-disaggregation" in gw_router
    assert _flag_value(gw_router, "--prefill-policy") == "cache_aware"
    assert "--host" not in gw_router
    assert "--port" not in gw_router

    # SGLang + NIXL + sgl-router + kv_event_routing
    nixl_draft = ModelSpecBase(
        name="sglang-nixl-kv",
        backend_parameters=['--chat-template="text --tokenizer=custom"'],
        source="local_path",
        local_path="/models/sglang",
        backend="SGLang",
        backend_version="0.5.23",
        disaggregation={
            "mode": "sglang-nixl",
            "topology": "pd",
            "features": ["kv_event_routing"],
        },
        roles=[
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "sgl-router"},
        ],
    )
    nixl_res = resolve_pd_deployment(
        nixl_draft, {"nvidia"}, {}, {"SGLang": [_sglang_runner("0.5.23")]}
    )
    assert nixl_res.status == "satisfied", nixl_res.reasons
    _assert_no_templates(nixl_res.plan)
    assert "--chat-template=text --tokenizer=custom" in (
        nixl_res.plan.roles["prefill"].launch_preview
    )

    sgl_router = nixl_res.plan.roles["router"].launch_preview
    assert sgl_router[0].endswith("sgl-router")
    assert _flag_value(sgl_router, "--model-id") == "sglang-nixl-kv"
    assert _flag_value(sgl_router, "--chat-routing") == "reorg"
    assert _flag_value(sgl_router, "--policy") == "cache_aware"
    assert "--tokenizer-path" not in sgl_router
    assert "--worker-urls" not in sgl_router
    assert "--host" not in sgl_router
    assert "--port" not in sgl_router


def test_custom_jinja_run_command_launch_preview_strips_templates():
    draft = ModelSpecBase(
        name="custom-pd",
        source="local_path",
        local_path="/models/custom",
        backend="vLLM",
        image_name="example/vllm:latest",
        disaggregation={"mode": "custom", "topology": "pd"},
        roles=[
            {
                "name": "prefill",
                "run_command": (
                    "vllm serve {{model_path}} --port {{port}} "
                    "--enable-chunked-prefill"
                ),
            },
            {"name": "decode"},
            {
                "name": "router",
                "backend": "Custom",
                "image_name": "example/router:latest",
                "run_command": (
                    "my-router --host {{worker_ip}} --port {{port}} "
                    "{% for p in prefill %}--prefill {{p.url}} {% endfor %}"
                    "--workers {{ prefill_urls | join(',') }} --timeout 30"
                ),
            },
        ],
    )
    res = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert res.plan is not None
    _assert_no_templates(res.plan)

    prefill = res.plan.roles["prefill"].launch_preview
    assert prefill[:2] == ["vllm", "serve"]
    assert "--enable-chunked-prefill" in prefill
    assert "--port" not in prefill

    router = res.plan.roles["router"].launch_preview
    assert router == ["my-router", "--timeout", "30"]


@pytest.mark.parametrize(
    "backend_parameters", [[], ["--prefill-policy=round_robin"]], ids=["none", "stage"]
)
def test_suppressed_router_policy_stays_out_of_the_preview(backend_parameters):
    """The router discards stage policies, so one of them does not bring back a
    global policy the user suppressed: the preview shows what the worker runs."""
    from gpustack.server.pd.launch_preview import build_role_launch_preview
    from gpustack.worker.pd_router import PeerAddress, render_router

    suppressed = ["--policy"]
    deployment = ModelCreate.model_validate(
        {
            "name": "nixl-pd",
            "source": "local_path",
            "local_path": "/models/nixl",
            "backend": "vLLM",
            "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {
                    "name": "router",
                    "default_suppressions": {"backend_parameters": suppressed},
                },
            ],
        }
    )
    plan = resolve_pd_deployment(
        deployment,
        {"nvidia"},
        {},
        {"vLLM": [_cuda_vllm_runner("0.33.0", router_version="0.1.18")]},
    ).plan
    role = plan.roles["router"].model_copy(
        update={"backend_parameters": backend_parameters}
    )
    preview = build_role_launch_preview("router", role, plan, deployment)
    rendered = render_router(
        plan.mode_spec,
        {
            "worker_ip": "10.0.0.3",
            "port": 40030,
            "ports.prometheus": 40040,
            "runner_image": "runner:test",
            "model_name": "nixl-pd",
            "group_id": "1",
        },
        {
            "prefill": [PeerAddress("10.0.0.1", 41000)],
            "decode": [PeerAddress("10.0.0.2", 42000)],
        },
        parameters=backend_parameters,
        suppressed=set(suppressed),
    ).command

    for argv in (preview, rendered):
        flags = {token.partition("=")[0] for token in argv}
        assert "--enable-igw" in flags
        assert not flags & {"--policy", "--prefill-policy", "--decode-policy"}


@pytest.mark.asyncio
async def test_user_connector_override_and_suppression_in_launch_preview(monkeypatch):
    from gpustack.scheduler import scheduler

    draft = ModelSpecBase(
        name="override-test",
        source="local_path",
        local_path="/models/qwen3",
        backend="vLLM",
        backend_version="0.30.0",
        disaggregation={"mode": "vllm-ascend-mooncake", "topology": "pd"},
        roles=[
            {
                "name": "prefill",
                "default_suppressions": RoleDefaultSuppressions(
                    backend_parameters=["--kv-transfer-config"]
                ),
            },
            {
                "name": "decode",
                "backend_parameters": [
                    "--kv-transfer-config",
                    (
                        '{"kv_connector":"{{pd_connector}}",'
                        '"kv_port":{{ports.kv_port}},'
                        '"kv_connector_extra_config":{"custom_timeout":45}}'
                    ),
                ],
            },
            {"name": "router", "backend": "MindIE-Motor"},
        ],
    )
    worker = Worker(
        id=1,
        name="npu-1",
        ip="10.0.0.10",
        cluster_id=1,
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={"name": "Linux", "architecture": "aarch64"},
            pd_execution_versions=[pd_mode_resolver.PD_EXECUTION_SCHEMA_VERSION],
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="Ascend 910B",
                    vendor="ascend",
                    type="cann",
                    arch_family="910b",
                    runtime_version="8.0",
                )
            ],
        ),
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_runner("0.30.0")]},
    )
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=SimpleNamespace(model_type="qwen3")),
    )

    res = await load_pd_deployment_resolution(
        None, draft, owner_principal_id=1, cluster_id=1
    )
    assert res.status == "satisfied", res.reasons
    _assert_no_templates(res.plan)

    assert "--kv-transfer-config" not in res.plan.roles["prefill"].launch_preview
    decode_kv = json.loads(
        _flag_value(res.plan.roles["decode"].launch_preview, "--kv-transfer-config")
    )
    assert decode_kv == {
        "kv_connector": "MooncakeConnectorV1",
        "kv_connector_extra_config": {"custom_timeout": 45},
    }


@pytest.mark.asyncio
async def test_preview_commit_token_remains_deterministic_with_launch_preview(
    monkeypatch,
):
    from gpustack.scheduler import scheduler

    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )
    draft = ModelCreate(
        name="commit-preview-test",
        source="local_path",
        local_path="/models/deepseek",
        cluster_id=2,
        backend="vLLM",
        backend_version="0.30.0",
        disaggregation={
            "mode": "vllm-ascend-mooncake",
            "topology": "pd",
            "features": ["kv_event_routing"],
        },
        roles=[
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1, "backend": "MindIE-Motor"},
        ],
    )
    worker = Worker(
        id=1,
        name="npu-1",
        ip="10.0.0.10",
        cluster_id=2,
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={"name": "Linux", "architecture": "aarch64"},
            pd_execution_versions=[pd_mode_resolver.PD_EXECUTION_SCHEMA_VERSION],
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="Ascend 910B",
                    vendor="ascend",
                    type="cann",
                    arch_family="910b",
                    runtime_version="8.0",
                )
            ],
        ),
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_runner("0.30.0")]},
    )
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    probed_config = SimpleNamespace(
        model_type="deepseek_v4", max_position_embeddings=32768
    )
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=probed_config),
    )

    context = PDCommitContext(expected_saved_revision=1)
    preview_res = await load_pd_deployment_resolution(
        None, draft, owner_principal_id=5, cluster_id=2
    )
    assert preview_res.status == "satisfied", preview_res.reasons
    _assert_no_templates(preview_res.plan)
    assert (
        _flag_value(preview_res.plan.roles["prefill"].launch_preview, "--max-model-len")
        == "8192"
    )

    token = pd_mode_resolver.prepare_pd_preview_token(
        draft,
        preview_res.plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=context,
        resolution=preview_res,
    )
    draft.pd_plan_commit = PDPlanCommit(preview_token=token, **context.model_dump())

    probe = await pd_plan_commit.prepare_pd_plan_probe(
        None, draft, owner_principal_id=5, cluster_id=2
    )
    committed = await pd_plan_commit.confirm_pd_plan(
        None,
        draft,
        context,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        probe=probe,
    )
    assert committed == preview_res.plan
