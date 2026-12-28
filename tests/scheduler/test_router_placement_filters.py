"""Which Workers a Router may land on depends on where its image comes from.

A Router claims no card either way. One that launches the engine's Runner
image still needs a Worker whose accelerator that image is built for; one with
its own image only needs a Worker its platform runs on.
"""

import pytest

from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.worker_filters.local_path_filter import LocalPathFilter
from gpustack.policies.worker_filters.pd_mode_filter import PDModeRuntimeFilter
from gpustack.scheduler.scheduler import (
    placement_worker_filters,
    router_image_is_standalone,
)
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    Model,
    PDModeEnum,
    RoleSpec,
    role_effective_model,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole


def _router_model(mode=PDModeEnum.VLLM_NIXL, *, encoder: bool = False, **router):
    roles = []
    if encoder:
        roles.append(RoleSpec(name="encoder", replicas=1))
    roles.extend(
        [
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, **router),
        ]
    )
    model = Model(
        id=1,
        name="pd",
        source="local_path",
        local_path="/models/m",
        backend=BackendEnum.VLLM.value,
        replicas=1,
        roles=roles,
        disaggregation=DisaggregationSpec(mode=mode),
    )
    return role_effective_model(model, "router")


def _kinds(filters):
    return {type(f) for f in filters}


def _framework(filters):
    return next(f for f in filters if isinstance(f, BackendFrameworkFilter))


@pytest.mark.parametrize(
    "mode", [PDModeEnum.VLLM_NIXL, PDModeEnum.SGLANG_MOONCAKE, PDModeEnum.CUSTOM]
)
def test_an_embedded_runner_image_router_keeps_the_engine_filters(mode):
    router = _router_model(mode)

    filters = placement_worker_filters(router, "router")

    assert not router_image_is_standalone(router)
    assert {PDModeRuntimeFilter, LocalPathFilter} <= _kinds(filters)
    assert not _framework(filters)._accelerator_free


@pytest.mark.parametrize(
    "mode, router",
    [
        (PDModeEnum.VLLM_NIXL, {"backend": "vLLM Router"}),
        (PDModeEnum.VLLM_ASCEND_MOONCAKE, {"backend": "vLLM Router"}),
        (PDModeEnum.SGLANG_MOONCAKE, {"backend": "sgl-router"}),
        (PDModeEnum.SGLANG_MOONCAKE, {"backend": "SGLang Model Gateway"}),
    ],
)
def test_unbound_embedded_built_in_routers_keep_the_engine_filters(mode, router):
    projected = _router_model(mode, **router)

    filters = placement_worker_filters(projected, "router")

    assert not router_image_is_standalone(projected)
    assert {PDModeRuntimeFilter, LocalPathFilter} <= _kinds(filters)
    assert not _framework(filters)._accelerator_free


@pytest.mark.parametrize(
    "mode, encoder, router",
    [
        (PDModeEnum.VLLM_ASCEND_MOONCAKE, False, {"backend": "MindIE-Motor"}),
        (PDModeEnum.VLLM_NIXL, True, {"backend": "vLLM Router"}),
        (
            PDModeEnum.VLLM_NIXL,
            False,
            {"backend": BackendEnum.CUSTOM.value, "image_name": "corp/router:1"},
        ),
        (PDModeEnum.VLLM_NIXL, False, {"image_name": "corp/router:1"}),
    ],
)
def test_a_router_with_its_own_image_is_placed_without_engine_filters(
    mode, encoder, router
):
    projected = _router_model(mode, encoder=encoder, **router)

    filters = placement_worker_filters(projected, "router")

    assert router_image_is_standalone(projected)
    assert PDModeRuntimeFilter not in _kinds(filters)
    assert _framework(filters)._accelerator_free


@pytest.mark.parametrize(
    "backend, image_source, standalone",
    [
        ("vLLM Router", "engine", False),
        ("vLLM Router", None, False),
        ("vLLM Router", "role_catalog", True),
        ("vLLM Router", "role", True),
        ("MindIE-Motor", "role_catalog", True),
    ],
)
def test_a_bound_router_follows_its_frozen_image_source(
    backend, image_source, standalone
):
    projected = _router_model(backend=backend, image_name="vllm/router@x")
    projected._frozen_pd_router = PDResolvedRole(
        backend=backend, command_source="recipe", image_source=image_source
    )

    filters = placement_worker_filters(projected, "router")

    assert router_image_is_standalone(projected) is standalone
    assert (PDModeRuntimeFilter in _kinds(filters)) is not standalone


@pytest.mark.parametrize(
    "backend", ["vLLM Router", "SGLang Model Gateway", "sgl-router", "MindIE-Motor"]
)
@pytest.mark.parametrize("files, required", [("tokenizer", True), ("none", False)])
def test_a_standalone_router_reading_the_tokenizer_needs_the_local_path(
    monkeypatch, backend, files, required
):
    from gpustack.utils import pd_router_launch

    projected = _router_model(backend=backend, image_name="corp/router@x")
    projected._frozen_pd_router = PDResolvedRole(
        backend=backend, command_source="recipe", image_source="role_catalog"
    )
    monkeypatch.setattr(
        pd_router_launch, "standalone_router_model_files", lambda *args: files
    )

    filters = placement_worker_filters(projected, "router")

    local = [f for f in filters if isinstance(f, LocalPathFilter)]
    assert router_image_is_standalone(projected)
    assert bool(local) is required
    assert all(f._require_local_path for f in local)


@pytest.mark.asyncio
async def test_mindie_motor_filter_honors_role_image_catalog_override(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from gpustack.policies.worker_filters import backend_framework_filter as bff
    from gpustack.schemas.motor_artifacts import MotorVariant
    from gpustack.schemas.role_images import (
        RoleImage,
        RoleImageCatalog,
        RoleProgram,
    )

    @asynccontextmanager
    async def fake_session():
        yield SimpleNamespace()

    catalog = RoleImageCatalog(
        schema_version=1,
        images=[
            RoleImage(
                image="corp/mindie-motor:3.3.0-amd64",
                platform="linux/amd64",
                manifest_digest="sha256:" + "a" * 64,
                release="3.3.0",
                motor=MotorVariant(
                    engine="vllm",
                    engine_version="0.11.0",
                    chip="910b",
                    os="openeuler22.03",
                    python="py311",
                ),
                programs=[
                    RoleProgram(
                        name="MindIE-Motor",
                        version="3.3.0",
                        entrypoint=["python3", "-m", "motor.coordinator"],
                    )
                ],
            )
        ],
    )

    async def fake_role_images(_session):
        return catalog

    monkeypatch.setattr(bff, "async_session", fake_session)
    monkeypatch.setattr(bff, "active_role_images", fake_role_images)

    amd64_worker = SimpleNamespace(
        name="amd64-node",
        status=SimpleNamespace(
            kernel=SimpleNamespace(name="Linux", architecture="amd64"),
        ),
    )
    arm64_worker = SimpleNamespace(
        name="arm64-node",
        status=SimpleNamespace(
            kernel=SimpleNamespace(name="Linux", architecture="arm64"),
        ),
    )

    projected = _router_model(
        PDModeEnum.VLLM_ASCEND_MOONCAKE, backend="MindIE-Motor", backend_version="3.3.0"
    )
    filt = bff.BackendFrameworkFilter(projected, accelerator_free=True)
    matched, messages = await filt.filter([amd64_worker, arm64_worker])

    assert [w.name for w in matched] == ["amd64-node"]
    assert messages and "linux/amd64" in messages[0]
