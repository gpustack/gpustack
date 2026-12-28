"""Manual E/P/D uses the same authored connections from preview through launch."""

import shlex
from types import SimpleNamespace

import pytest

from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import ModelCreate, ModelPublic
from gpustack.server.pd.mode_resolver import (
    prepare_pd_preview_token,
    resolve_pd_deployment,
    resolution_can_commit,
    verify_pd_preview_token,
)
from gpustack.worker.pd_execution import project_pd_execution_model
from gpustack.worker.pd_injection import render_pd_injection
from gpustack.worker.pd_router import PeerAddress, apply_managed_router


def _draft() -> ModelCreate:
    return ModelCreate.model_validate(
        {
            "name": "vision",
            "source": "local_path",
            "local_path": "/model",
            "backend": "vLLM",
            "disaggregation": {"mode": "custom", "topology": "epd"},
            "meta": {"input_modalities": ["image"]},
            "roles": [
                {
                    "name": name,
                    "backend": "Custom",
                    "image_name": f"example/{name}:1",
                    "run_command": (
                        "router --encoders {{ encoder_urls | join(',') }} "
                        "{% for peer in prefill %}--prefill {{ peer.url }} {% endfor %}"
                        "--decode {{ decode_urls | join(',') }}"
                        if name == "router"
                        else f"run-{name}"
                        " --model {{model_path}} --http-port {{port}}"
                    ),
                    "env": {"TEST_ROLE": name},
                }
                for name in ("encoder", "prefill", "decode", "router")
            ],
        }
    )


def test_custom_epd_signs_authored_launches_and_renders_router_peers(config):
    draft = _draft()
    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert result.status == "satisfied", result.reasons
    assert resolution_can_commit(result)
    plan = result.plan
    for role in draft.roles:
        resolved = plan.roles[role.name]
        assert resolved.run_command == role.run_command
        assert resolved.image_name == role.image_name
        assert resolved.env == {"TEST_ROLE": role.name}
        assert resolved.required_args == resolved.backend_parameters == []
        assert resolved.required_env == {}
        assert resolved.peer_defaults == []
    signed_for = {"owner_principal_id": 1, "cluster_id": 2, "resolution": result}
    token = prepare_pd_preview_token(draft, plan, **signed_for)
    assert verify_pd_preview_token(token, draft, plan, **signed_for)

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
    for role in projected.roles:
        if role.name == "router":
            continue
        instance = SimpleNamespace(role=role.name)
        assert render_pd_injection(projected, instance, {}) is None

    router = apply_managed_router(
        projected,
        "router",
        peers={
            "encoder": [PeerAddress("10.0.0.1", 8001)],
            "prefill": [PeerAddress("10.0.0.2", 8002)],
            "decode": [PeerAddress("10.0.0.3", 8003)],
        },
        variables={"runner_image": "example/unused:1"},
    )
    assert shlex.split(router.run_command) == [
        "router",
        "--encoders",
        "http://10.0.0.1:8001",
        "--prefill",
        "http://10.0.0.2:8002",
        "--decode",
        "http://10.0.0.3:8003",
    ]


@pytest.mark.parametrize(
    ("backend", "version"), [("vLLM", "0.33.0"), ("SGLang", "0.5.23")]
)
def test_custom_epd_keeps_builtin_encoder_launch_defaults(backend, version):
    draft = _draft()
    encoder = draft.roles[0]
    encoder.backend = backend
    encoder.run_command = None
    encoder.image_name = None
    encoder.backend_version = version
    runner = SimpleNamespace(
        service_version=version,
        docker_image=f"example/engine:{version}",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "2" * 64,
        dependencies={},
        bundles=[],
    )

    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {backend: [runner]})

    assert result.status == "satisfied", result.reasons
    assert result.plan.roles["encoder"].backend == backend
    assert result.plan.roles["encoder"].backend_parameters == []
    assert result.plan.roles["encoder"].required_args == []
    assert result.plan.roles["encoder"].required_env == {}


@pytest.mark.parametrize("name", ["encoder", "router"])
def test_custom_epd_requires_explicit_encoder_and_router_roles(name):
    draft = _draft()
    draft.roles = [role for role in draft.roles if role.name != name]
    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert result.status == "mismatch"
    assert result.reasons[0].code == "invalid_roles"
    assert name in result.reasons[0].message.lower()


def test_custom_epd_preserves_authored_nixl_state_layout():
    from gpustack.worker.backends.vllm import VLLMServer

    model = _draft()
    model.backend_version = "0.33.0"
    server = VLLMServer.__new__(VLLMServer)
    server._model = server._model_spec = model
    server._model_instance = SimpleNamespace(role="prefill")
    server._get_pretrained_config = lambda: {
        "text_config": {"layer_types": ["full_attention", "linear_attention"]}
    }
    env = {}

    server._set_epd_nixl_conv_state_layout(
        env, ["--kv-transfer-config", '{"kv_connector":"NixlConnector"}']
    )

    assert "VLLM_SSM_CONV_STATE_LAYOUT" not in env
