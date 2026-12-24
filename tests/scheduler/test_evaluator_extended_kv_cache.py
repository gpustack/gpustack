"""Compatibility reporting for vLLM's local extended KV cache.

``evaluate_local_extended_kv_cache`` answers the model evaluation the UI
runs before a deploy: it must name the same reason the worker skips the
connector for, so an accelerator or backend version that cannot carry the
cache is refused at configuration time instead of starting degraded.
"""

import types
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler.evaluator import (
    evaluate_environment,
    evaluate_local_extended_kv_cache,
)
from gpustack.schemas.model_evaluations import ModelSpec
from gpustack.schemas.models import BackendEnum, ExtendedKVCacheConfig, KVCacheModeEnum


def _worker(*gpus, name="worker-1", labels=None):
    def _make_gpu(index, spec):
        vendor, arch_family = spec[0], spec[1]
        runtime_version = spec[2] if len(spec) > 2 else None
        gpu_type = (
            "cann" if vendor == "ascend" else "rocm" if vendor == "amd" else "cuda"
        )
        return types.SimpleNamespace(
            vendor=vendor,
            arch_family=arch_family,
            runtime_version=runtime_version,
            type=gpu_type,
            index=index,
        )

    return types.SimpleNamespace(
        name=name,
        labels=labels,
        status=types.SimpleNamespace(
            gpu_devices=[_make_gpu(index, spec) for index, spec in enumerate(gpus)]
        ),
    )


def _model(
    extended_kv_cache,
    backend_version=None,
    gpu_ids=None,
    backend_parameters=None,
):
    return types.SimpleNamespace(
        backend=BackendEnum.VLLM,
        extended_kv_cache=extended_kv_cache,
        backend_version=backend_version,
        backend_parameters=backend_parameters,
        gpu_selector=(
            types.SimpleNamespace(gpu_ids=gpu_ids) if gpu_ids is not None else None
        ),
    )


def _local():
    return ExtendedKVCacheConfig(enabled=True, ram_size=20)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["strict", "warn"])
@pytest.mark.parametrize("grouped", [False, True])
async def test_local_cache_skips_310p_before_scoring_or_group_capacity(
    config, monkeypatch, mode, grouped
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.scheduler.group_capacity import GroupCapacity
    from gpustack.scheduler.scheduler import find_candidate
    from gpustack.schemas.models import DisaggregationSpec, RoleSpec
    from tests.fixtures.workers.fixtures import (
        linux_ascend_1_910b_64gx8,
        linux_ascend_2_910b_64gx8,
    )
    from tests.utils.model import new_model

    first = linux_ascend_1_910b_64gx8(return_device=1)
    second = linux_ascend_2_910b_64gx8(return_device=1)
    first.status.gpu_devices[0].arch_family = "Ascend310P3"
    second.status.gpu_devices[0].arch_family = "Ascend910B3"
    workers = [first, second]
    model = new_model(
        1,
        "cache",
        huggingface_repo_id="org/model",
        backend=BackendEnum.VLLM,
        image_name="custom-vllm",
        backend_version="0.23.0",
        cluster_id=first.cluster_id,
        scheduler_validation=mode,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 * 1024**3)},
        extended_kv_cache=None if grouped else _local(),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    metadata = types.SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        hidden_size=1024,
        vocab_size=32768,
        max_position_embeddings=2048,
        torch_dtype="bfloat16",
    )
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
        AsyncMock(return_value=metadata),
    )
    view = ResourceView([])
    if grouped:
        model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
        model.roles = [
            RoleSpec(name="prefill", extended_kv_cache=_local()),
            RoleSpec(name="decode"),
        ]
        capacity = GroupCapacity(config, model, workers, [], resource_view=view)
        ids = [first.id, second.id]
        assert await capacity("prefill", ids, []) == {first.id: 0, second.id: 1}
        assert await capacity("decode", ids, []) == {first.id: 1, second.id: 1}
    else:
        winner, messages = await find_candidate(
            None,
            config,
            model,
            workers,
            [],
            resource_view=view,
            backend_families={},
            families_by_owner={},
        )
        assert winner and winner.worker.id == second.id, messages
        assert not winner.validation_warnings
        assert "310P" not in " ".join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,command,params,expected,reads",
    [
        ("strict", None, [], [1], 1),
        ("warn", None, [], [0, 1], 0),
        ("warn", None, ["--no-enable-prefix-caching"], [0], 0),
        ("warn", "vllm serve /m --no-enable-prefix-caching", [], [0], 0),
        (
            "warn",
            "vllm serve /m --no-enable-prefix-caching",
            ["--enable-prefix-caching"],
            [0, 1],
            0,
        ),
        ("warn", "vllm serve /m --no-enable-prefix-caching={{disable}}", [], [0, 1], 0),
    ],
)
async def test_local_cache_narrows_mixed_worker_using_auto_runner_snapshot(
    monkeypatch, mode, command, params, expected, reads
):
    from gpustack.policies.base import WorkerFilterChain
    from gpustack.policies.worker_filters.backend_framework_filter import (
        BackendFrameworkFilter,
    )
    from gpustack.scheduler import evaluator, scheduler
    from gpustack.schemas.runner_source import RunnerOverrideEntry
    from tests.fixtures.workers.fixtures import linux_nvidia_4_4080_16gx4
    from tests.utils.mock import mock_async_session
    from tests.utils.model import new_model

    worker = linux_nvidia_4_4080_16gx4()
    worker.status.gpu_devices = worker.status.gpu_devices[:2]
    for gpu, runtime in zip(worker.status.gpu_devices, ("12.9", "13.0")):
        gpu.runtime_version = runtime
    model = new_model(
        1,
        "hybrid",
        huggingface_repo_id="org/model",
        backend=BackendEnum.VLLM,
        cluster_id=worker.cluster_id,
        scheduler_validation=mode,
        run_command=command,
        backend_parameters=params,
        extended_kv_cache=_local(),
    )
    monkeypatch.setattr(
        "gpustack.policies.worker_filters.backend_framework_filter.async_session",
        mock_async_session,
    )
    monkeypatch.setattr(
        BackendFrameworkFilter, "_has_supported_runners", AsyncMock(return_value=True)
    )
    overrides = [object()]
    fetch = AsyncMock(return_value=overrides)
    monkeypatch.setattr(RunnerOverrideEntry, "all", fetch)

    def resolve(_model, _worker, gpu, runner_overrides=None):
        assert runner_overrides is overrides
        return "0.32.0" if gpu.runtime_version == "12.9" else "0.34.0"

    monkeypatch.setattr(evaluator, "_resolve_target_vllm_version", resolve)
    metadata = AsyncMock(
        return_value={"layer_types": ["linear_attention", "full_attention"]}
    )
    monkeypatch.setattr(evaluator, "get_pretrained_config_with_workers", metadata)
    chain = WorkerFilterChain(scheduler.placement_worker_filters(model, None))
    kept, messages = await chain.filter([worker])
    assert len(kept) == 1, messages
    assert [g.index for g in kept[0].status.gpu_devices] == expected
    assert [g.index for g in worker.status.gpu_devices] == [0, 1]
    fetch.assert_awaited_once()
    assert metadata.await_count == reads


@pytest.mark.parametrize(
    "gpus, backend_version",
    [
        ((("nvidia", None),), None),
        ((("nvidia", None),), "0.29.0"),
        ((("nvidia", None),), "0.30.0"),
        ((("nvidia", None),), "0.34.0"),
        ((("amd", None),), None),
        ((("amd", None),), "0.29.0"),
        ((("amd", None),), "0.30.0"),
        ((("amd", None),), "0.34.0"),
        ((("ascend", "Ascend910B3"),), None),
        ((("ascend", "Ascend910B3"),), "0.23.0"),
        # One capable NPU in the cluster is enough: the deployment can land
        # on it even though the 310P beside it cannot carry the cache.
        ((("ascend", "Ascend310P3"), ("ascend", "Ascend910B3")), "0.23.0"),
    ],
)
def test_supported_targets_report_no_incompatibility(gpus, backend_version):
    assert (
        evaluate_local_extended_kv_cache(
            _model(_local(), backend_version), [_worker(*gpus)]
        )
        is None
    )


def test_ascend_backend_version_below_floor_is_reported():
    message = evaluate_local_extended_kv_cache(
        _model(_local(), "0.20.2"), [_worker(("ascend", "Ascend910B3"))]
    )

    assert message is not None
    assert "vLLM Ascend 0.21.0" in message
    assert "0.20.2" in message


def test_warn_allows_ascend_version_floor_but_requires_prefix_caching():
    from gpustack.validation.scheduler import EngineValidation

    model = _model(_local(), "0.20.2-custom")
    workers = [_worker(("ascend", "Ascend910B3"))]
    validation = EngineValidation(mode="warn")
    assert (
        evaluate_local_extended_kv_cache(model, workers, validation=validation) is None
    )
    assert len(validation.warnings) == 1
    assert "vLLM Ascend 0.21.0" in validation.warnings[0]

    model.scheduler_validation = "warn"
    model.backend_parameters = ["--no-enable-prefix-caching"]
    assert "prefix caching" in evaluate_local_extended_kv_cache(model, workers)


@pytest.mark.parametrize(
    "gpu, backend_version",
    [
        (("ascend", "Ascend910B3"), "V0.32.0-custom"),
        (("ascend", "Ascend910B3"), "0.33.0"),
        (("ascend", "Ascend910B3"), "0.34.0"),
        (("ascend", "Ascend910B3"), "0.34.0-rc1-custom"),
        (("ascend", "Ascend910B3"), "0.35.0-custom"),
        (("ascend", "Ascend910B3"), "nightly-custom"),
        (("ascend", "Ascend910B3"), None),
        (("nvidia", None), "0.33.0"),
        (("nvidia", None), "0.34.0"),
        (("amd", None), "0.33.0"),
        (("nvidia", None), "0.32.0"),
        (("amd", None), "0.32.0"),
    ],
)
@pytest.mark.parametrize("pp_args", [["--pipeline-parallel-size", "2"], ["-pp", "2"]])
def test_pipeline_parallel_does_not_block_deployment(gpu, backend_version, pp_args):
    model = _model(_local(), backend_version, backend_parameters=pp_args)
    if backend_version is None:
        model.image_name = "custom/ascend:latest"
    assert evaluate_local_extended_kv_cache(model, [_worker(gpu)]) is None


@pytest.mark.parametrize(
    "gpu, backend_version, params, blocked",
    [
        (("nvidia", None), "0.34.0", ["--no-enable-prefix-caching"], True),
        (("nvidia", None), "0.34.0", ["--enable-prefix-caching=false"], True),
        (("amd", None), "0.33.0", ["--no-enable-prefix-caching"], True),
        (("ascend", "Ascend910B3"), "0.23.0", ["--no-enable-prefix-caching"], True),
        # Last-wins override re-enabling prefix caching is allowed.
        (
            ("nvidia", None),
            "0.34.0",
            ["--no-enable-prefix-caching", "--enable-prefix-caching"],
            False,
        ),
        # Legacy LMCacheConnectorV1 (< 0.33.0) is not gated by this rule.
        (("nvidia", None), "0.32.0", ["--no-enable-prefix-caching"], False),
    ],
)
def test_prefix_caching_disabled_conflict_is_reported(
    gpu, backend_version, params, blocked
):
    message = evaluate_local_extended_kv_cache(
        _model(_local(), backend_version, backend_parameters=params), [_worker(gpu)]
    )

    if blocked:
        assert message is not None
        assert "prefix caching" in message
    else:
        assert message is None


@pytest.mark.parametrize(
    "gpu, params, expected_substring",
    [
        # Auto on CANN 9.0 resolves to vLLM 0.20.2, below Ascend's 0.21.0 floor.
        (("ascend", "Ascend910B3", "9.0"), None, "0.21.0"),
        # Auto on CANN 9.3 resolves to vLLM 0.34.0, which meets the floor.
        (("ascend", "Ascend910B3", "9.3"), None, None),
        (("ascend", "Ascend910B3", "9.3"), ["--pp=3"], None),
        # Auto on CUDA 12.9 resolves to vLLM 0.32.0 (legacy LMCacheConnectorV1).
        (("nvidia", None, "12.9"), None, None),
        (("nvidia", None, "12.9"), ["--pipeline-parallel-size", "2"], None),
        # Auto on CUDA 13.0 resolves to vLLM 0.34.0: OK with PP, blocks disabled prefix caching.
        (("nvidia", None, "13.0"), ["--pipeline-parallel-size", "2"], None),
        (("nvidia", None, "13.0"), ["--no-enable-prefix-caching"], "prefix caching"),
        (("ascend", "Ascend910B3", "9.2"), ["--pipeline-parallel-size", "2"], None),
    ],
)
def test_auto_selected_runner_version_enforces_the_same_floor(
    gpu, params, expected_substring
):
    worker = _worker(gpu, labels={"os": "linux", "arch": "amd64"})
    message = evaluate_local_extended_kv_cache(
        _model(_local(), backend_version=None, backend_parameters=params), [worker]
    )

    if expected_substring is None:
        assert message is None
    else:
        assert message is not None
        assert expected_substring in message


def test_ascend_310p_is_reported():
    message = evaluate_local_extended_kv_cache(
        _model(_local(), "0.23.0"), [_worker(("ascend", "Ascend310P3"))]
    )

    assert message is not None
    assert "310P" in message


@pytest.mark.parametrize(
    "gpus",
    [
        (("ascend", "Ascend310P3"), ("ascend", "Ascend910B3")),
        (("ascend", "Ascend910B3"), ("ascend", "Ascend310P3")),
    ],
)
def test_every_blocking_reason_is_reported(gpus):
    """A 310P beside a 910B below the version floor blocks for two different
    reasons; naming only the card that happens to come first would send the
    user after hardware when a version bump is also needed. The verdict does
    not depend on the order the cards are listed in."""
    message = evaluate_local_extended_kv_cache(
        _model(_local(), "0.20.2"), [_worker(*gpus)]
    )

    assert message is not None
    assert "310P" in message
    assert "0.21.0" in message


def test_pinned_gpu_outside_the_evaluated_workers_reports_nothing():
    """The selected GPU's worker is not in the evaluated set (it is down, say).
    Scheduling reports that accurately, and this check runs first — a verdict
    here would replace it with a claim about the fleet's accelerators."""
    workers = [_worker(("nvidia", None), name="worker-up")]

    assert (
        evaluate_local_extended_kv_cache(
            _model(_local(), gpu_ids=["worker-down:cann:0"]), workers
        )
        is None
    )


def test_manual_selection_is_judged_on_the_picked_gpus():
    """A deployment pinned to a 310P is refused even though the cluster holds
    a capable NPU the deployment can never land on."""
    workers = [_worker(("ascend", "Ascend310P3"), ("ascend", "Ascend910B3"))]

    message = evaluate_local_extended_kv_cache(
        _model(_local(), "0.23.0", gpu_ids=["worker-1:cann:0"]), workers
    )

    assert message is not None
    assert "310P" in message


def test_manual_selection_of_a_capable_gpu_reports_nothing():
    workers = [_worker(("ascend", "Ascend310P3"), ("ascend", "Ascend910B3"))]

    assert (
        evaluate_local_extended_kv_cache(
            _model(_local(), "0.23.0", gpu_ids=["worker-1:cann:1"]), workers
        )
        is None
    )


def test_other_vendor_is_reported():
    message = evaluate_local_extended_kv_cache(
        _model(_local()), [_worker(("mthreads", None))]
    )

    assert message is not None
    assert "NVIDIA, AMD or Ascend" in message


@pytest.mark.parametrize(
    "extended_kv_cache",
    [
        None,
        ExtendedKVCacheConfig(enabled=False),
        # Shared mode is the provider catalog's call, not this check's.
        ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=3
        ),
    ],
)
def test_cache_not_locally_enabled_reports_nothing(extended_kv_cache):
    assert (
        evaluate_local_extended_kv_cache(
            _model(extended_kv_cache, "0.20.2"), [_worker(("ascend", "Ascend310P3"))]
        )
        is None
    )


@pytest.mark.parametrize(
    "mode, gpu",
    [
        ("vllm-nixl", ("nvidia", None)),
        ("vllm-nixl", ("amd", None)),
        ("vllm-ascend-mooncake", ("ascend", "Ascend910B3")),
    ],
)
@pytest.mark.parametrize("version", ["0.20.2", "0.20.2-custom", None])
def test_pd_explicit_engine_range_is_advisory_for_local_cache(mode, gpu, version):
    from gpustack.schemas.models import DisaggregationSpec

    model = _model(_local(), version)
    model.disaggregation = DisaggregationSpec(mode=mode)
    assert evaluate_local_extended_kv_cache(model, [_worker(gpu)]) is None


def test_pd_advisory_engine_range_keeps_accelerator_incompatibility():
    from gpustack.schemas.models import DisaggregationSpec

    model = _model(_local(), "0.20.2")
    model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    message = evaluate_local_extended_kv_cache(
        model, [_worker(("ascend", "Ascend310P3"))]
    )
    assert "310P" in message
    assert "0.21.0" not in message


@pytest.mark.parametrize("version", ["0.32.0", "0.33.0", "0.34.0", "nightly-custom"])
def test_ascend_pd_allows_pipeline_parallelism(version):
    from gpustack.schemas.models import DisaggregationSpec

    model = _model(_local(), version, backend_parameters=["--pp=3"])
    model.disaggregation = DisaggregationSpec(mode="vllm-ascend-mooncake")
    assert (
        evaluate_local_extended_kv_cache(model, [_worker(("ascend", "Ascend910B3"))])
        is None
    )


def test_auto_runner_resolution_falls_back_when_runtime_version_is_missing(
    monkeypatch,
):
    """When a worker does not report runtime_version, Auto still resolves the
    available runner the same way InferenceServer._resolve_image does."""
    from types import SimpleNamespace
    import gpustack.schemas.runner_source as runner_source
    from gpustack.utils.vllm_kv_cache import resolve_auto_vllm_version

    single_runner = SimpleNamespace(
        versions=[
            SimpleNamespace(
                version="12.9",
                variants=[
                    SimpleNamespace(
                        services=[
                            SimpleNamespace(
                                versions=[SimpleNamespace(version="0.32.0")]
                            )
                        ]
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(
        runner_source, "merged_backend_runners", lambda *_, **__: [single_runner]
    )

    assert (
        resolve_auto_vllm_version("nvidia", None, None, platform_arch="linux/amd64")
        == "0.32.0"
    )


@pytest.mark.asyncio
async def test_blank_backend_version_loads_runner_overrides_as_auto(monkeypatch):
    """An empty-string backend_version is equivalent to Auto (None) and must
    load RunnerOverrideEntry rows during evaluation."""
    from unittest.mock import AsyncMock, MagicMock
    from gpustack.scheduler.evaluator import _load_vllm_local_cache_runner_overrides
    from gpustack.schemas.runner_source import RunnerOverrideEntry

    sentinel = [object()]
    fetch = AsyncMock(return_value=sentinel)
    monkeypatch.setattr(RunnerOverrideEntry, "all", fetch)

    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend=BackendEnum.VLLM,
        backend_version="",
        extended_kv_cache=_local(),
    )
    result = await _load_vllm_local_cache_runner_overrides(MagicMock(), model)
    assert result == sentinel
    fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_local_cache_evaluation_uses_the_independent_role_configuration():
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend=BackendEnum.SGLANG,
        roles=[
            {
                "name": "prefill",
                "backend": "community-vllm",
                "backend_version": "0.24.0",
                "extended_kv_cache": _local(),
            },
            {"name": "decode"},
        ],
    )
    backend_families = {"community-vllm": BackendEnum.VLLM}

    compatible, messages = await evaluate_environment(
        model, [_worker(("ascend", "Ascend310P3"))], backend_families=backend_families
    )

    assert not compatible
    assert "310P" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version", [None, "nightly", "0.20.0", "0.23.0-custom", "26.0.0"]
)
@pytest.mark.parametrize(
    "arch,supported", [("Ascend910B3", True), ("Ascend310P3", False)]
)
async def test_local_cache_evaluation_uses_independent_hardware_not_version_key(
    version, arch, supported
):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend="community-vllm",
        backend_version=version,
        extended_kv_cache=_local(),
    )
    backend_families = {"community-vllm": BackendEnum.VLLM}

    compatible, messages = await evaluate_environment(
        model, [_worker(("ascend", arch))], backend_families=backend_families
    )

    assert compatible is supported
    if not supported:
        assert "310P" in messages[0]
