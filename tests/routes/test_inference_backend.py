from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import BadRequestException, InternalServerErrorException
from gpustack.api.tenant import TenantContext
from gpustack.routes import inference_backend as ib_route
from gpustack.schemas import Worker
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    InferenceBackendUpdate,
    VersionConfig,
    VersionConfigDict,
)
from gpustack.schemas.models import BackendSourceEnum, Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.runner_source import RunnerOverrideEntry


def _org_ctx(current_principal_id: int) -> TenantContext:
    """An Org-scoped context (member or admin acting-as an Org)."""
    user = Principal(id=1, name="u1", kind=PrincipalType.USER, is_admin=False)
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=current_principal_id,
        org_role=None,
        current_is_personal_scope=False,
    )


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
        AsyncMock(side_effect=lambda session, obj: obj),
    )

    created = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert created.owner_principal_id == 42
    assert created.backend_source == BackendSourceEnum.COMMUNITY
    assert set(created.version_configs.root.keys()) == {"v1", "v2"}
    assert created.version_configs.root["v1"].image_name == "img:v1"

    # The seed is a deep copy: mutating the Org row must not leak back
    # into the Platform row it inherited from.
    created.version_configs.root["v1"].image_name = "mutated"
    assert platform.version_configs.root["v1"].image_name == "img:v1"


@pytest.mark.asyncio
async def test_redirect_payload_versions_override_platform_versions(monkeypatch):
    """When the payload does carry versions, they layer on top of the
    inherited Platform versions (Org wins on key collisions)."""
    platform = _platform_community_backend()
    backend_in = InferenceBackendUpdate(
        backend_name="my-community",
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
        AsyncMock(side_effect=lambda session, obj: obj),
    )

    created = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert set(created.version_configs.root.keys()) == {"v1", "v2", "v3"}
    assert created.version_configs.root["v1"].image_name == "org-override:v1"
    assert created.version_configs.root["v2"].image_name == "img:v2"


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

    result = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), _org_ctx(42), platform, backend_in
    )

    assert result is existing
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

    result = await ib_route._redirect_global_edit_to_org_row(
        MagicMock(), ctx, platform, backend_in
    )

    assert result is None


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
    monkeypatch.setattr(failing, "all", AsyncMock(side_effect=RuntimeError(db_error)))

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
async def test_delete_backend_fails_closed_when_usage_query_fails(monkeypatch):
    """A failed usage lookup must not be treated as proof that deletion is safe."""
    backend = _custom_backend_with_version(backend_id=41)
    db_error = "usage lookup unavailable"

    monkeypatch.setattr(
        Model,
        "all_by_field",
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
        AsyncMock(return_value=None),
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
        "all_by_field",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))

    response = await ib_route.list_backend_configs(MagicMock(), None, cluster_id=1)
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
        "all",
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
        "all",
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
        "all",
        AsyncMock(return_value=[_worker_with_gpu_types()]),
    )
    cpu_only = await ib_route.list_backend_configs(MagicMock(), None)
    assert [v.version for v in cpu_only.items[0].versions] == ["v-cpu"]

    # Workers without reported status do not hide configured versions.
    monkeypatch.setattr(
        Worker,
        "all",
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
    monkeypatch.setattr(Worker, "all", AsyncMock(return_value=[pending_worker]))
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
        "all",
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
    monkeypatch.setattr(Worker, "all", AsyncMock(return_value=[partial_worker]))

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
        "all",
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
        "all",
        AsyncMock(return_value=[_worker_with_gpu_types("cuda")]),
    )

    response = await ib_route.list_backend_configs(MagicMock(), None)
    assert response.items[0].versions == []
    assert response.items[0].default_version is None
