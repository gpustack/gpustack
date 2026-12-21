from unittest.mock import patch, AsyncMock, MagicMock

import pytest
from gpustack_runner.runner import Runner

from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.schemas.models import Model, BackendEnum
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfig
from gpustack.schemas.router_source import RouterOverrideEntry
from gpustack.schemas.runner_source import RunnerOverrideEntry
from gpustack.schemas.source import SourceTypeEnum
from tests.fixtures.workers.fixtures import (
    linux_nvidia_4_4080_16gx4,
    linux_cpu_1,
    linux_ascend_1_910b_64gx8,
    linux_nvidia_3_4090_24gx1,
)


def create_model(backend="vLLM", backend_version=None, **kwargs) -> Model:
    """Create a test model with specified backend configuration."""
    return Model(
        id=1,
        name="test-model",
        replicas=1,
        ready_replicas=0,
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend=backend,
        backend_version=backend_version,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, "", BackendEnum.CUSTOM])
async def test_gguf_custom_backend_needs_no_catalog_runner(backend):
    model = create_model(backend=backend, huggingface_filename="model.gguf")
    workers = [linux_cpu_1()]
    assert await BackendFrameworkFilter(model).filter(workers) == (workers, [])


def create_inference_backend(
    backend_name="vLLM",
    version_configs=None,
    is_built_in=False,
    id=1,
    owner_principal_id=None,
):
    """Create a test inference backend."""
    if version_configs is None:
        version_configs = {
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda", "rocm"],
                custom_framework="",
            )
        }

    backend = InferenceBackend(
        id=id,
        backend_name=backend_name,
        version_configs=version_configs,
        default_version="0.11.0",
        is_built_in=is_built_in,
        owner_principal_id=owner_principal_id,
    )
    # Simulate database deserialization - version_configs should be a VersionConfigDict with root attribute
    from gpustack.schemas.inference_backend import VersionConfigDict

    backend.version_configs = VersionConfigDict(root=version_configs)
    return backend


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, "3.3.0"])
async def test_built_in_motor_router_requires_arm64_not_a_cann_runner(version):
    model = create_model(backend="MindIE-Motor", backend_version=version)
    arm = linux_ascend_1_910b_64gx8()
    arm.status.kernel.architecture = "aarch64"
    x86 = arm.model_copy(deep=True)
    x86.status.kernel.architecture = "x86_64"
    x86.name = "ascend-on-x86"
    with (
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session"
        ) as session_factory,
        patch.object(InferenceBackend, "all", AsyncMock(return_value=[])),
        patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=[])),
        patch.object(RouterOverrideEntry, "all", AsyncMock(return_value=[])),
        patch("gpustack.schemas.role_images.embedded_role_images", return_value=None),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners",
            return_value=[],
        ),
    ):
        session_factory.return_value.__aenter__.return_value = AsyncMock()
        workers, messages = await BackendFrameworkFilter(model).filter([arm, x86])

    assert workers == [arm]
    assert any("linux/arm64" in message for message in messages)


@pytest.mark.asyncio
async def test_built_in_motor_router_uses_embedded_catalog_platforms():
    model = create_model(backend="MindIE-Motor", backend_version="3.3.0")
    arm = linux_ascend_1_910b_64gx8()
    arm.status.kernel.architecture = "aarch64"
    x86 = arm.model_copy(deep=True)
    x86.status.kernel.architecture = "x86_64"
    x86.name = "ascend-on-x86"
    other = arm.model_copy(deep=True)
    other.status.kernel.architecture = "ppc64le"
    other.name = "ascend-on-ppc64le"
    with (
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session"
        ) as session_factory,
        patch.object(InferenceBackend, "all", AsyncMock(return_value=[])),
        patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=[])),
        patch.object(RouterOverrideEntry, "all", AsyncMock(return_value=[])),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners",
            return_value=[],
        ),
    ):
        session_factory.return_value.__aenter__.return_value = AsyncMock()
        workers, messages = await BackendFrameworkFilter(model).filter(
            [arm, x86, other]
        )

    assert workers == [arm, x86]
    assert any(
        "linux/amd64" in message and "linux/arm64" in message for message in messages
    )


@pytest.mark.asyncio
async def test_built_in_motor_router_unknown_version_does_not_fall_through_to_cann():
    model = create_model(backend="MindIE-Motor", backend_version="9.9.9")
    arm = linux_ascend_1_910b_64gx8()
    arm.status.kernel.architecture = "aarch64"
    with (
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session"
        ) as session_factory,
        patch.object(InferenceBackend, "all", AsyncMock(return_value=[])),
        patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=[])),
        patch.object(RouterOverrideEntry, "all", AsyncMock(return_value=[])),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners",
            return_value=[{"version": "9.9.9", "backend": "cann"}],
        ) as mock_runners,
    ):
        session_factory.return_value.__aenter__.return_value = AsyncMock()
        workers, messages = await BackendFrameworkFilter(model).filter([arm])

    assert workers == []
    assert messages == ["No role-image platform found for MindIE-Motor version 9.9.9."]
    mock_runners.assert_not_called()


@pytest.mark.asyncio
async def test_cuda_gpu_worker_passes():
    """
    Test 1: Worker with CUDA GPU should pass the filter (basic functionality).
    """
    model = create_model(backend="vLLM", backend_version=None)
    workers = [linux_nvidia_4_4080_16gx4()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.2": VersionConfig(
                image_name="test:0.11.2",
                built_in_frameworks=["cuda"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    # Mock only the database query, not _has_supported_runners
    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        # Create a mock session that returns the backend
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        assert len(filtered_workers) == 1
        assert filtered_workers[0].name == "host-4-4080"
        assert len(messages) == 0


@pytest.mark.asyncio
async def test_cuda_gpu_worker_with_specified_version_passes():
    """
    Test 2: Worker with CUDA GPU should pass when backend version is specified.
    """
    model = create_model(backend="vLLM", backend_version="0.11.0")
    workers = [linux_nvidia_4_4080_16gx4()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        assert len(filtered_workers) == 1
        assert filtered_workers[0].name == "host-4-4080"
        assert len(messages) == 0


@pytest.mark.asyncio
async def test_cpu_only_worker_filtered_out():
    """
    Test 3: Worker with only CPU should be filtered out when CPU is not in supported frameworks.
    """
    model = create_model(backend="vLLM", backend_version=None)
    workers = [linux_cpu_1()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],  # Only CUDA is supported, not CPU
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            # CPU worker should be filtered out since CPU is not in supported frameworks
            assert len(filtered_workers) == 0
            assert len(messages) == 1
            assert "host-cpu-1" in messages[0]
            assert "filtered out" in messages[0]


@pytest.mark.asyncio
async def test_custom_backend_with_cpu_support():
    """
    Test 4: Custom backend with CPU framework support allows CPU worker to pass.
    """
    model = create_model(backend="vLLM", backend_version="1.0.0")
    workers = [linux_cpu_1()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "1.0.0": VersionConfig(
                image_name="test:1.0.0",
                built_in_frameworks=None,
                custom_framework="cpu",
            )
        },
        is_built_in=False,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.first.return_value = backend
        mock_result.all.return_value = [backend]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 1
            assert filtered_workers[0].name == "host-cpu-1"
            assert len(messages) == 0


@pytest.mark.asyncio
async def test_mixed_gpu_types():
    """
    Test 5: Worker with mixed GPU types should pass if at least one type is supported.
    """
    model = create_model(backend="vLLM", backend_version=None)

    # Create a worker with mixed GPU types (simulate by modifying the worker)
    worker = linux_nvidia_4_4080_16gx4()
    # Modify first GPU to simulate ROCm
    if worker.status and worker.status.gpu_devices:
        worker.status.gpu_devices[0].type = "rocm"
        worker.status.gpu_devices[0].vendor = "amd"

    workers = [worker]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda", "rocm"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        assert len(filtered_workers) == 1
        assert len(messages) == 0


@pytest.mark.asyncio
async def test_version_mismatch():
    """
    Test 6: Worker with CUDA GPU should be filtered out when version doesn't match.
    """
    model = create_model(backend="vLLM", backend_version="11.8")
    workers = [linux_nvidia_4_4080_16gx4()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "12.4": VersionConfig(
                image_name="test:12.4",
                built_in_frameworks=["cuda"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 0
            assert len(messages) == 1
            assert "host-4-4080" in messages[0]
            assert "11.8" in messages[0] or "backend version" in messages[0]


@pytest.mark.asyncio
async def test_ascend_gpu_variant_handling():
    """
    Test 7: Worker with Ascend GPU should handle variant (CANN version) correctly.
    """
    model = create_model(backend="MindIE", backend_version=None)
    workers = [linux_ascend_1_910b_64gx8()]

    backend = create_inference_backend(
        backend_name="MindIE",
        version_configs={
            "1.0.0": VersionConfig(
                image_name="test:1.0.0",
                built_in_frameworks=["cann"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        assert len(filtered_workers) == 1
        assert filtered_workers[0].name == "ascend_0"
        assert len(messages) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arch_family, expected_variant",
    [
        ("Ascend910B2", "910b"),
        ("AscendUnknownSoC", None),
    ],
)
async def test_ascend_soc_name_drives_cann_variant(arch_family, expected_variant):
    """
    Test 7b: The SoC name gates the runner query by CANN variant, and an
    unmapped SoC keeps the worker schedulable instead of failing the filter.
    """

    def set_arch_family(worker):
        for gpu in worker.status.gpu_devices:
            gpu.arch_family = arch_family

    model = create_model(backend="MindIE", backend_version=None)
    workers = [linux_ascend_1_910b_64gx8(callback=set_arch_family)]

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        # No version configs, so the check falls through to merged_service_runners.
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = None
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners'
        ) as mock_list:
            mock_list.return_value = [{"version": "2.1.RC1", "backend": "cann"}]

            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 1
            assert filtered_workers[0].name == "ascend_0"
            assert len(messages) == 0

            call_kwargs = mock_list.call_args[1]
            assert call_kwargs["backend"] == "cann"
            if expected_variant is None:
                # Absent, not passed as None, so the query stays unfiltered.
                assert "backend_variant" not in call_kwargs
            else:
                assert call_kwargs["backend_variant"] == expected_variant


@pytest.mark.asyncio
async def test_empty_gpu_list_treated_as_cpu():
    """
    Test 8: Worker with empty GPU list should be treated as CPU worker - should be filtered out when CPU is not in supported frameworks.
    """
    model = create_model(backend="vLLM", backend_version=None)

    # Create a worker with empty GPU list
    worker = linux_cpu_1()
    worker.status.gpu_devices = []

    workers = [worker]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],  # Only CUDA is supported, not CPU
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            # CPU worker should be filtered out since CPU is not in supported frameworks
            assert len(filtered_workers) == 0
            assert len(messages) == 1


@pytest.mark.asyncio
async def test_custom_backend_skip_filter():
    """
    Test 9: Custom backend should skip framework compatibility filter.
    """
    model = create_model(backend=BackendEnum.CUSTOM, backend_version=None)
    workers = [linux_cpu_1(), linux_nvidia_4_4080_16gx4()]

    filter_instance = BackendFrameworkFilter(model)

    # No mocking needed for custom backend
    filtered_workers, messages = await filter_instance.filter(workers)

    # All workers should pass
    assert len(filtered_workers) == 2
    assert len(messages) == 0


@pytest.mark.asyncio
async def test_multiple_workers_filtering():
    """
    Test 10: Multiple workers should be filtered correctly - only CUDA worker passes when CPU is not in supported frameworks.
    """
    model = create_model(backend="vLLM", backend_version="0.11.0")
    workers = [
        linux_nvidia_4_4080_16gx4(),
        linux_cpu_1(),
        linux_nvidia_3_4090_24gx1(),
    ]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],  # Only CUDA is supported
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        # Only CUDA worker should pass
        assert len(filtered_workers) == 2
        assert filtered_workers[0].name == "host-4-4080"
        # CPU and Ascend workers should be filtered out
        assert len(messages) == 1


@pytest.mark.asyncio
async def test_no_backend_name_skips_filter():
    """
    Test 11: When backend name cannot be determined, filter should skip.
    """
    # Create a model that will result in backend_name being None
    # We need to bypass get_backend's default behavior by directly setting backend_name
    model = create_model(backend=None, backend_version=None)

    # Create filter instance and manually set backend_name to None to test the skip logic
    filter_instance = BackendFrameworkFilter(model)
    filter_instance.backend_name = None

    workers = [linux_nvidia_4_4080_16gx4(), linux_cpu_1()]

    # No mocking needed - filter should skip
    filtered_workers, messages = await filter_instance.filter(workers)

    # All workers should pass (filter skipped)
    assert len(filtered_workers) == 2
    assert len(messages) == 0


@pytest.mark.asyncio
async def test_auto_matching_mode():
    """
    Test 12: Auto matching mode (no backend_version specified) should check for any available version.
    """
    model = create_model(backend="vLLM", backend_version=None)
    workers = [linux_nvidia_4_4080_16gx4()]

    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        assert len(filtered_workers) == 1
        assert len(messages) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, supported",
    [
        (VersionConfig(custom_framework="CUDA"), True),
        (VersionConfig(custom_framework=" CuDa "), True),
        (VersionConfig(built_in_frameworks=["rocm", " CUDA "]), True),
        (VersionConfig(custom_framework=" CPU "), True),
        (VersionConfig(built_in_frameworks=["RoCm"]), False),
        (VersionConfig(custom_framework=" ", built_in_frameworks=[]), False),
        (VersionConfig(), False),
    ],
)
async def test_declared_frameworks_match_cuda_worker(config, supported):
    model = create_model(backend="vendor-custom", backend_version="v1-custom")
    backend = create_inference_backend(
        backend_name=model.backend, version_configs={model.backend_version: config}
    )
    with patch(
        "gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners",
        return_value=[],
    ) as runners:
        result = await BackendFrameworkFilter(model)._has_supported_runners(
            [backend], [], "cuda", model.backend_version, None
        )
    assert result is supported
    if supported:
        runners.assert_not_called()
    else:
        runners.assert_called_once()


@pytest.mark.asyncio
async def test_has_supported_runners_with_merged_service_runners():
    """
    Test 13: Test _has_supported_runners method when using merged_service_runners.
    """
    model = create_model(backend="vLLM", backend_version=None)
    workers = [linux_nvidia_4_4080_16gx4()]

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        # Return None for backend (no version configs in database)
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = None
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        # Mock merged_service_runners to return a runner
        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners'
        ) as mock_list:
            mock_list.return_value = [
                {
                    "version": "0.11.0",
                    "backend": "cuda",
                }
            ]

            filtered_workers, messages = await filter_instance.filter(workers)

            # Worker should pass because merged_service_runners returned a runner
            assert len(filtered_workers) == 1
            assert filtered_workers[0].name == "host-4-4080"
            assert len(messages) == 0

            # Verify merged_service_runners was called with correct parameters
            mock_list.assert_called_once()
            call_kwargs = mock_list.call_args[1]
            assert call_kwargs["backend"] == "cuda"
            assert call_kwargs["service"] == "vllm"
            assert call_kwargs["with_deprecated"] is False
            # Runtime (CUDA) version is no longer used to gate runners.
            assert "backend_version" not in call_kwargs


@pytest.mark.asyncio
async def test_cpu_worker_with_built_in_cpu_support():
    """
    Test 13: CPU worker should pass when CPU is in built_in_frameworks.
    """
    model = create_model(backend="llama.cpp", backend_version=None)
    workers = [linux_nvidia_4_4080_16gx4()]

    backend = create_inference_backend(
        backend_name="llama.cpp",
        version_configs={
            "cpu-version": VersionConfig(
                image_name="test:cpu",
                custom_framework="cpu",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.first.return_value = backend
        mock_result.all.return_value = [backend]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            # CPU worker should pass since CPU is in built_in_frameworks
            assert len(filtered_workers) == 1
            assert filtered_workers[0].name == "host-4-4080"
            assert len(messages) == 0


@pytest.mark.asyncio
async def test_low_cuda_runtime_no_longer_filtered():
    """
    issue #5674: a worker whose driver only reports CUDA 12.4 must NOT be
    filtered out when requesting a newer backend version. Runner selection is
    no longer gated by the detected GPU runtime (CUDA) version, so the worker
    passes as long as a runner exists for its GPU type.
    """
    model = create_model(backend="vLLM", backend_version="0.13.0")

    # Worker reports only CUDA 12.4 (a "too old" driver under the old logic).
    worker = linux_nvidia_4_4080_16gx4()
    if worker.status and worker.status.gpu_devices:
        for gpu in worker.status.gpu_devices:
            gpu.runtime_version = "12.4"

    workers = [worker]

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        # No version configs in database.
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = None
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[{"version": "0.13.0", "backend": "cuda"}],
        ) as mock_list:
            filtered_workers, messages = await filter_instance.filter(workers)

        # Worker passes: the low CUDA runtime no longer gates runner selection.
        assert len(filtered_workers) == 1
        assert filtered_workers[0].name == "host-4-4080"
        assert len(messages) == 0

        # The detected runtime (CUDA) version must not be passed as a filter.
        assert mock_list.call_count > 0
        for call in mock_list.call_args_list:
            assert "backend_version" not in call.kwargs


@pytest.mark.asyncio
async def test_non_cuda_runtime_no_longer_gated():
    """
    issue #5674: runner selection is no longer gated by the detected runtime
    version for any GPU type, ROCm included — backend_version is not passed to
    merged_service_runners.
    """
    model = create_model(backend="vLLM", backend_version=None)

    worker = linux_nvidia_4_4080_16gx4()
    if worker.status and worker.status.gpu_devices:
        for gpu in worker.status.gpu_devices:
            gpu.type = "rocm"
            gpu.vendor = "amd"
            gpu.runtime_version = "6.2"

    workers = [worker]

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = None
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[{"version": "0.11.0", "backend": "rocm"}],
        ) as mock_list:
            filtered_workers, messages = await filter_instance.filter(workers)

        # ROCm worker passes and the detected runtime version is NOT used as a
        # filter — backend_version must be absent.
        assert len(filtered_workers) == 1
        assert mock_list.call_count > 0
        for call in mock_list.call_args_list:
            assert "backend_version" not in call.kwargs


@pytest.mark.asyncio
async def test_org_scoped_backend_version_visible_to_owner():
    """
    Test 16: A custom version defined on an Org-scoped backend row must be
    found when the deploying model belongs to that Org, even though the
    Platform row of the same backend doesn't carry the version.
    """
    org_id = 42
    model = create_model(
        backend="vLLM",
        backend_version="0.11.0-custom",
        owner_principal_id=org_id,
    )
    workers = [linux_nvidia_4_4080_16gx4()]

    platform_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={},
        is_built_in=True,
        id=1,
        owner_principal_id=None,
    )
    org_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0-custom": VersionConfig(
                image_name="test:0.11.0-custom",
                built_in_frameworks=None,
                custom_framework="cuda",
            )
        },
        is_built_in=True,
        id=2,
        owner_principal_id=org_id,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = [platform_row, org_row]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 1
            assert filtered_workers[0].name == "host-4-4080"
            assert len(messages) == 0


@pytest.mark.asyncio
async def test_model_spec_without_owner_does_not_crash():
    """The evaluator drives this filter with ModelSpec (no
    owner_principal_id); it must fall back to Platform-only visibility
    instead of raising AttributeError."""
    from gpustack.schemas.model_sets import ModelSpec

    spec = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend="vLLM",
        backend_version="0.11.0",
        replicas=1,
    )
    workers = [linux_nvidia_4_4080_16gx4()]

    platform_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=["cuda"],
                custom_framework="",
            )
        },
        is_built_in=True,
        id=1,
        owner_principal_id=None,
    )
    org_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0-custom": VersionConfig(
                image_name="test:0.11.0-custom",
                built_in_frameworks=None,
                custom_framework="cuda",
            )
        },
        is_built_in=True,
        id=2,
        owner_principal_id=42,
    )

    filter_instance = BackendFrameworkFilter(spec)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = [platform_row, org_row]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            # Platform version visible — worker passes, no crash.
            assert len(filtered_workers) == 1
            assert len(messages) == 0


@pytest.mark.asyncio
async def test_model_spec_with_stamped_owner_sees_org_version():
    """The evaluation route stamps owner_principal_id onto the spec so
    compatibility checks resolve the same Org-scoped backend versions a
    real deploy would."""
    from gpustack.schemas.model_sets import ModelSpec

    spec = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend="vLLM",
        backend_version="0.11.0-custom",
        replicas=1,
        owner_principal_id=42,
    )
    workers = [linux_nvidia_4_4080_16gx4()]

    platform_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={},
        is_built_in=True,
        id=1,
        owner_principal_id=None,
    )
    org_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0-custom": VersionConfig(
                image_name="test:0.11.0-custom",
                built_in_frameworks=None,
                custom_framework="cuda",
            )
        },
        is_built_in=True,
        id=2,
        owner_principal_id=42,
    )

    filter_instance = BackendFrameworkFilter(spec)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = [platform_row, org_row]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 1
            assert len(messages) == 0


@pytest.mark.asyncio
async def test_org_scoped_backend_version_hidden_from_other_org():
    """
    Test 17: A custom version defined on another Org's backend row must NOT
    be visible to a model owned by a different Org.
    """
    model = create_model(
        backend="vLLM",
        backend_version="0.11.0-custom",
        owner_principal_id=7,
    )
    workers = [linux_nvidia_4_4080_16gx4()]

    platform_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={},
        is_built_in=True,
        id=1,
        owner_principal_id=None,
    )
    other_org_row = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0-custom": VersionConfig(
                image_name="test:0.11.0-custom",
                built_in_frameworks=None,
                custom_framework="cuda",
            )
        },
        is_built_in=True,
        id=2,
        owner_principal_id=42,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = [platform_row, other_org_row]
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        with patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ):
            filtered_workers, messages = await filter_instance.filter(workers)

            assert len(filtered_workers) == 0
            assert len(messages) == 1


@pytest.mark.asyncio
async def test_cpu_offloading_with_incompatible_gpu():
    """
    Test 15: Worker with incompatible GPU should pass when model has cpu_offloading=True and CPU runner exists.

    This test verifies that when a model has cpu_offloading enabled, a worker with an incompatible GPU
    can still be considered a valid candidate if a CPU runner is available.
    """
    model = create_model(backend="vLLM", backend_version="0.11.0", cpu_offloading=True)

    # Create a worker with ROCm GPU (incompatible with vLLM in this test scenario)
    worker = linux_nvidia_4_4080_16gx4()
    if worker.status and worker.status.gpu_devices:
        for gpu in worker.status.gpu_devices:
            gpu.type = "rocm"
            gpu.vendor = "amd"

    workers = [worker]

    # Backend only supports CUDA, not ROCm
    backend = create_inference_backend(
        backend_name="vLLM",
        version_configs={
            "0.11.0": VersionConfig(
                image_name="test:0.11.0",
                built_in_frameworks=[
                    "cuda",
                    "cpu",
                ],  # Supports CUDA and CPU, but not ROCm
                custom_framework="",
            )
        },
        is_built_in=True,
    )

    filter_instance = BackendFrameworkFilter(model)

    async def mock_session_exec(statement):
        mock_result = MagicMock()
        mock_result.all.return_value = []
        mock_result.first.return_value = backend
        return mock_result

    with patch(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session'
    ) as mock_async_session:
        mock_session = AsyncMock()
        mock_session.exec = mock_session_exec
        mock_async_session.return_value.__aenter__.return_value = mock_session

        filtered_workers, messages = await filter_instance.filter(workers)

        # Worker should pass because cpu_offloading=True adds CPU as a query condition,
        # and CPU is in the built_in_frameworks
        assert len(filtered_workers) == 1
        assert filtered_workers[0].name == "host-4-4080"
        assert len(messages) == 0


def _packaged_runner(service_version: str) -> Runner:
    return Runner(
        backend="cuda",
        backend_version="12.4",
        original_backend_version="12.4",
        backend_variant="",
        service="vllm",
        service_version=service_version,
        platform="linux/amd64",
        docker_image=f"packaged:{service_version}",
        deprecated=False,
    )


def _override(source_type: SourceTypeEnum) -> RunnerOverrideEntry:
    return RunnerOverrideEntry(
        backend="cuda",
        backend_version="12.4",
        original_backend_version="12.4",
        backend_variant="",
        service="vllm",
        service_version="0.12.0",
        platform="linux/amd64",
        docker_image="override:0.12.0",
        deprecated=False,
        source_name="custom",
        source_type=source_type,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source_type", [SourceTypeEnum.OFFICIAL, SourceTypeEnum.URL])
async def test_a_remote_document_replaces_the_packaged_runner_catalog(source_type):
    """The real merge, not a stand-in for it.

    Every other case here patches ``merged_service_runners``, so none of them can
    tell layering from replacement. A remote document carries the *whole* catalog
    — the official slot as much as an admin's own — so a coordinate it omits is
    really gone rather than falling through to the packaged one. That is what makes
    a forgotten coordinate unschedulable, so the filter has to see it through the
    merge itself.
    """
    # The override publishes 0.12.0 only; the packaged catalog is what carries the
    # 0.11.0 this model pins.
    model = create_model(backend="vLLM", backend_version="0.11.0")

    async def filter_with(overrides):
        with (
            patch(
                'gpustack.policies.worker_filters.backend_framework_filter.async_session'
            ),
            patch.object(InferenceBackend, "all", AsyncMock(return_value=[])),
            patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=overrides)),
            patch(
                'gpustack.schemas.runner_source.list_runners',
                lambda **_: [_packaged_runner("0.11.0")],
            ),
        ):
            return await BackendFrameworkFilter(model).filter(
                [linux_nvidia_4_4080_16gx4()]
            )

    # No remote document in service: the packaged catalog serves, so 0.11.0 is
    # available — without this the replacement below proves nothing.
    workers, messages = await filter_with([])
    assert len(workers) == 1 and not messages

    workers, messages = await filter_with([_override(source_type)])
    assert not workers and messages


@pytest.mark.asyncio
async def test_a_custom_image_bypasses_the_runner_catalog():
    """A user-supplied image has no entry in the runner catalog, so the filter
    has nothing to match it against and must let the worker through.

    The same model without an image is the control: it is filtered out against
    the same empty catalog, which is what makes the second assertion mean
    anything.
    """

    async def filter_with(model):
        with (
            patch(
                'gpustack.policies.worker_filters.backend_framework_filter.async_session'
            ),
            patch.object(InferenceBackend, "all", AsyncMock(return_value=[])),
            patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=[])),
            patch('gpustack.schemas.runner_source.list_runners', lambda **_: []),
        ):
            return await BackendFrameworkFilter(model).filter(
                [linux_nvidia_4_4080_16gx4()]
            )

    workers, messages = await filter_with(create_model(backend="vLLM"))
    assert not workers and messages

    workers, messages = await filter_with(
        create_model(backend="vLLM", image_name="vllm/vllm-openai:nightly")
    )
    assert len(workers) == 1 and not messages


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.asyncio
@pytest.mark.parametrize("owner, supported", [(42, True), (7, False)])
@pytest.mark.parametrize("family", [BackendEnum.VLLM, BackendEnum.SGLANG])
async def test_community_family_keeps_framework_matching_scoped_to_backend_identity(
    owner, supported, family
):
    model = create_model(
        backend="vendor-engine", backend_version="nightly", owner_principal_id=owner
    )
    workers = [linux_nvidia_4_4080_16gx4()]
    vendor_backend = create_inference_backend(
        backend_name=model.backend,
        owner_principal_id=42,
        version_configs={
            "nightly": VersionConfig(
                image_name="vendor/engine:nightly", built_in_frameworks=["cuda"]
            ),
        },
    )
    with (
        patch.object(InferenceBackend, "all", AsyncMock(return_value=[vendor_backend])),
        patch.object(RunnerOverrideEntry, "all", AsyncMock(return_value=[])),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session'
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.merged_service_runners',
            return_value=[],
        ) as runners,
    ):
        filtered, _ = await BackendFrameworkFilter(model).filter(workers)
    assert filtered == (workers if supported else [])
    if supported:
        runners.assert_not_called()
    else:
        assert all(
            call.kwargs["service"] == "vendor-engine" for call in runners.call_args_list
        )
