from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack.schemas.models import ModelCreate, PDCommitContext, PDPlanCommit
from gpustack.server import pd_mode_resolver, pd_plan_commit
from gpustack.server.pd_mode_catalog import parse_pd_mode_catalog, search_pd_recipes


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


@pytest.mark.parametrize("packaged_version", [None, '0.1.17', '0.1.18'])
def test_published_mooncake_epd_uses_distinct_kv_and_ec_ports(packaged_version):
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
        runner.image_manifest_digest = None
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [runner]}
    )
    assert pd_mode_resolver.resolution_can_commit(result), result.reasons
    plan = result.plan
    assert plan.topology == "epd"
    assert any(
        item.mode == "vllm-mooncake"
        for item in search_pd_recipes(topology="epd", transport="Mooncake").items
    )
    assert set(plan.roles) == {"encoder", "prefill", "decode", "router"}
    assert plan.roles["router"].bundle.launch_mode == "native_binary"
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
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"ascend"}, {}, {"vLLM": [runner]}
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


@pytest.mark.parametrize("platform", ["linux/amd64", "linux/arm64"])
def test_epd_selects_a_native_independent_router_and_every_engine(
    epd_catalog, platform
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
    assert native.image_name == "vllm/vllm-router:v0.1.18"
    assert native.artifact.manifest_digest is None
    assert native.entrypoint == ["/usr/local/bin/vllm-router"]
    assert native.image_name != result.plan.roles["prefill"].image_name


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
def test_epd_disallows_unknown_router_binary(epd_catalog, modalities):
    result = pd_mode_resolver.resolve_pd_deployment(
        _draft(
            meta={"input_modalities": modalities},
            router={"image_name": "example/unknown:0.1.17"},
        ),
        {"nvidia"},
        {},
        {"vLLM": [_runner()]},
    )
    assert result.plan is None
    assert result.reasons[0].code == "epd_native_router_required"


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
        effective = await pd_mode_resolver._resolve_epd_model_facts(draft, [])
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
    token = pd_mode_resolver.prepare_pd_preview_token(draft, preview.plan, **scope)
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
        draft.gpu_selector = GPUSelector(gpus_per_replica=2)
    else:
        draft.run_command = "vllm serve /model --tensor-parallel-size 2"
    result = pd_mode_resolver.resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [_runner()]}
    )
    assert result.status == "satisfied", result.reasons
    assert not result.plan.roles["encoder"].backend_parameters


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
