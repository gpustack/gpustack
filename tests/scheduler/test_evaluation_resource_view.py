from io import BytesIO
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import httpx2
import pytest
import requests

from gpustack.scheduler import evaluator
from gpustack.policies import utils as policy_utils
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    DisaggregationSpec,
    DistributedServers,
    ModelConfigSnapshot,
    ModelInstanceLaunchIdentity,
    ModelInstanceSubordinateWorker,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import CPUInfo, WorkerStateEnum
from tests.fixtures.workers.fixtures import (
    linux_ascend_1_910b_64gx8,
    linux_nvidia_22_H100_80gx8,
)
from tests.utils.mock import mock_async_session
from tests.utils.model import make_model, new_model_instance


def mock_evaluation_inventory(monkeypatch, workers):
    monkeypatch.setattr(
        evaluator.Worker, "all_by_fields", AsyncMock(return_value=workers)
    )
    monkeypatch.setattr(
        evaluator.ModelInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "prioritize_workers_with_model_files",
        AsyncMock(return_value=workers),
    )
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(evaluator, "evaluate_model_limiter", evaluator.AsyncLimiter(10))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_defaults", [False, True])
async def test_evaluation_failure_logs_model_and_redacts_secrets(
    monkeypatch, caplog, use_defaults
):
    config = SimpleNamespace(huggingface_token="private-hub-value")
    model = ModelSpec(
        name="evaluation-model" if use_defaults else None,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        env=None if use_defaults else {"PROVIDER_KEY": "private-env-value"},
    )
    error = RuntimeError(
        "could not read configuration from https://user:private-password@example.test "
        "with private-hub-value and private-env-value"
    )
    if use_defaults:
        mock_evaluation_inventory(monkeypatch, [])
        monkeypatch.setattr(
            evaluator.scheduler,
            "scheduling_backend_context",
            AsyncMock(return_value=({}, {})),
        )
        monkeypatch.setattr(
            evaluator, "_visible_cache_services", AsyncMock(return_value={})
        )

        async def apply_defaults(session, prepared, workers, **kwargs):
            prepared.env = {"PROVIDER_KEY": "private-env-value"}
            return True

        monkeypatch.setattr(evaluator, "set_default_spec", apply_defaults)
        monkeypatch.setattr(evaluator, "evaluate_model", AsyncMock(side_effect=error))
    else:
        monkeypatch.setattr(
            evaluator.scheduler,
            "resolve_scheduling_backend_families",
            AsyncMock(side_effect=error),
        )

    result = await evaluator.evaluate_model_with_cache(
        config, None, model, [], [], families_by_owner={} if use_defaults else None
    )

    assert result.error and not result.compatible
    assert (
        f"Model evaluation failed for {model.name or 'org/model'} (RuntimeError)"
        in caplog.text
    )
    assert "could not read configuration" in caplog.text
    assert "private-" not in caplog.text
    assert "could not read configuration" in result.error_message
    assert "private-" not in result.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("tp", ["3", "bad"])
async def test_mindie_manual_gpu_sizing_distinguishes_engine_rules(
    config, monkeypatch, tp
):
    worker = linux_ascend_1_910b_64gx8()
    mock_evaluation_inventory(monkeypatch, [worker])
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="MindIE",
        backend_parameters=[f"--tensor-parallel-size={tp}"],
        gpu_selector={"gpu_ids": [f"{worker.name}:cann:{i}" for i in range(3)]},
    )

    (result,) = await evaluator.evaluate_models(
        config, None, [model], worker_visible=lambda _: False
    )

    assert not result.compatible
    if tp == "bad":
        assert result.error
        assert result.error_message == "Failed to evaluate model compatibility."
    else:
        assert not result.error
        assert "power of 2" in " ".join(result.compatibility_messages)
        assert not result.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
async def test_opt_out_keeps_preview_defaults_and_input_validation(monkeypatch, pd):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        roles=(
            [RoleSpec(name=role) for role in ("prefill", "decode", "router")]
            if pd
            else None
        ),
        disaggregation=DisaggregationSpec(mode="vllm-nixl") if pd else None,
    )
    params = ["--port=18000"]
    catalog_spec = model.model_copy(update={"backend_parameters": params})
    mock_evaluation_inventory(monkeypatch, [])
    monkeypatch.setattr(
        evaluator,
        "get_catalog_spec_by_source_key",
        AsyncMock(return_value=catalog_spec),
    )
    monkeypatch.setattr(evaluator, "set_gguf_model_file_path", AsyncMock())
    metadata = AsyncMock()
    monkeypatch.setattr(evaluator, "evaluate_model_metadata", metadata)

    (result,) = await evaluator.evaluate_models(None, None, [model])

    assert result.default_spec.backend_parameters == params
    assert not result.compatible
    assert any("--port" in msg for msg in result.compatibility_messages)
    metadata.assert_not_awaited()


def _local_vllm_evaluation(
    monkeypatch, tmp_path, mode, pd, fits, tolerate_metadata_errors
):
    fixtures = Path(__file__).parents[1] / 'fixtures' / 'model_configs'
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setattr(
        evaluator.scheduler,
        "get_diffusers_model_index_with_workers",
        AsyncMock(return_value=None),
    )
    shutil.copyfile(fixtures / 'qwen3_moe.json', tmp_path / 'config.json')
    worker = linux_nvidia_22_H100_80gx8()
    worker.status.cpu = CPUInfo(total=16)
    if not fits:
        worker.status.gpu_devices = worker.status.gpu_devices[:1]
    worker.cluster_id = 1
    worker.state = WorkerStateEnum.READY
    worker.system_principal_id = 101
    parameters = [
        '--distributed-executor-backend=mp',
        '--data-parallel-backend=mp',
        '--tensor-parallel-size=1',
        '--data-parallel-size=2',
    ]
    if mode != 'internal':
        parameters.append(f'--data-parallel-{mode}-lb')
    if mode == 'hybrid':
        parameters.append('--data-parallel-size-local=2')
    model = ModelSpec(
        source=SourceEnum.LOCAL_PATH,
        local_path=str(tmp_path),
        backend='vLLM',
        backend_version='0.32.0',
        cluster_id=1,
        env=(
            {'GPUSTACK_SKIP_MODEL_EVALUATION': '0'}
            if tolerate_metadata_errors
            else None
        ),
        backend_parameters=[] if pd else parameters,
        roles=(
            [
                RoleSpec(name='prefill', backend_parameters=parameters),
                RoleSpec(name='decode', backend_parameters=parameters),
                RoleSpec(name='router'),
            ]
            if pd
            else None
        ),
        disaggregation=DisaggregationSpec(mode='vllm-nixl') if pd else None,
    )
    monkeypatch.setattr(
        evaluator, 'get_catalog_spec_by_source_key', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        evaluator.Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(topology=None)),
    )
    monkeypatch.setattr(
        'gpustack.validation.pd.runtime.cluster_vendors',
        AsyncMock(return_value=['nvidia']),
    )
    monkeypatch.setattr(
        policy_utils,
        'get_local_model_weight_size',
        AsyncMock(return_value=20 * 1024**3),
    )
    monkeypatch.setattr(
        'gpustack.policies.worker_filters.backend_framework_filter.async_session',
        mock_async_session,
    )
    monkeypatch.setattr(
        'gpustack.policies.worker_filters.backend_framework_filter.BackendFrameworkFilter._has_supported_runners',
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr('gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE', 0)
    mock_evaluation_inventory(monkeypatch, [worker])
    return model, worker


def _mock_local_workers(monkeypatch, workers):
    from gpustack.scheduler import port_budget

    snapshots = {
        worker.id: WorkerPortAvailability(
            worker_id=worker.id, generation=uuid4(), port_range='40000-40255'
        )
        for worker in workers
    }
    monkeypatch.setattr(
        port_budget, 'worker_port_snapshots', AsyncMock(return_value=snapshots)
    )
    # Workers mount the fixture at the same path as the server.
    path_exists = AsyncMock(return_value=SimpleNamespace(exists=True))
    monkeypatch.setattr(evaluator.WorkerFilesystemClient, 'path_exists', path_exists)
    return path_exists


@pytest.mark.asyncio
@pytest.mark.parametrize('fits', [False, True])
@pytest.mark.parametrize('tolerate_metadata_errors', [False, True])
@pytest.mark.parametrize(
    'mode,pd',
    [
        ('internal', False),
        ('external', False),
        ('hybrid', False),
        ('multi-port-external', False),
        ('external', True),
        ('hybrid', True),
    ],
)
async def test_unsaved_spec_completes_real_resource_evaluation(
    config, monkeypatch, tmp_path, mode, pd, fits, tolerate_metadata_errors
):
    model, worker = _local_vllm_evaluation(
        monkeypatch, tmp_path, mode, pd, fits, tolerate_metadata_errors
    )
    path_exists = _mock_local_workers(monkeypatch, [worker])
    preview = not tolerate_metadata_errors
    (result,) = await evaluator.evaluate_models(
        config, None, [model], cluster_id=1, include_placement=preview
    )

    assert not result.error, result.error_message
    assert result.compatible == fits, (
        result.compatibility_messages,
        result.scheduling_messages,
    )
    assert not hasattr(model, 'id')
    assert model.name is None
    if not fits:
        assert result.resource_claim is None
        assert result.scheduling_messages
        assert all('has no attribute' not in msg for msg in result.scheduling_messages)
        return
    assert result.resource_claim is not None
    assert result.resource_claim.vram > 0
    path_exists.assert_awaited_once_with(worker, str(tmp_path))
    if preview:
        instances = result.placement_preview.instances
        assert {item.role for item in instances} == (
            {"prefill", "decode"} if pd else {None}
        )
        assert sum(i.vram for i in instances) == result.resource_claim.vram
        for item in instances:
            assert item.parallelism == {"tp": 1, "pp": 1, "dp": 2}
            assert len(item.workers[0].gpu_indexes) == 2
    else:
        assert result.placement_preview is None
    if pd:
        assert {claim.role for claim in result.role_resource_claims} == {
            'prefill',
            'decode',
            'router',
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["executor", "snapshot", "managed", "follower"])
async def test_cached_evaluation_tracks_ray_workers(
    config, monkeypatch, tmp_path, change
):
    model, worker = _local_vllm_evaluation(
        monkeypatch,
        tmp_path,
        "internal",
        pd=False,
        fits=False,
        tolerate_metadata_errors=False,
    )
    model.backend_parameters = ["--tp=2", "--distributed-executor-backend=ray"]
    workers = [
        worker,
        worker.model_copy(update={"id": 99, "name": "second"}, deep=True),
    ]
    _mock_local_workers(monkeypatch, workers)
    existing = new_model_instance(2, "existing", 1, worker_id=333)
    existing.cluster_id = 1
    existing.model = make_model(backend="vLLM")
    existing.backend = "vLLM"
    existing.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=worker.id)]
    )

    async def evaluate():
        return await evaluator.evaluate_model_with_cache(
            config, None, model, workers, [existing], cluster_id=1
        )

    blocked = await evaluate()
    assert not blocked.compatible and not blocked.error, blocked.error_message
    assert any("Ray" in message for message in blocked.scheduling_messages)
    assert await evaluate() is blocked

    # The instance ID, backend family and resource claims stay unchanged.
    mp = ["--distributed-executor-backend=mp"]
    if change == "executor":
        existing.model.backend_parameters = mp
    elif change == "snapshot":
        existing.pid = 123
        existing.model_config_snapshot = ModelConfigSnapshot(
            backend_parameters=mp,
            launch_identity=ModelInstanceLaunchIdentity.from_instance(existing),
        )
    elif change == "managed":
        existing.distributed_servers.workloads = []
    else:
        existing.distributed_servers.subordinate_workers[0].worker_id = 334

    fit = await evaluate()
    assert fit.compatible and not fit.error, fit.scheduling_messages
    assert await evaluate() is fit
    if change == "snapshot":
        existing.model.backend_parameters = ["--distributed-executor-backend=ray"]
        assert await evaluate() is fit
        existing.restart_count = 1
        assert await evaluate() is blocked


@pytest.mark.asyncio
async def test_cached_evaluation_uses_the_same_reservations_as_its_cache_key(
    monkeypatch,
):
    first = [SimpleNamespace(worker_id=1, computed_resource_claim={"ram": 10})]
    changed = [SimpleNamespace(worker_id=1, computed_resource_claim={"ram": 20})]
    model = ModelSpec(source=SourceEnum.LOCAL_PATH, local_path="/models/model")
    evaluate = AsyncMock(return_value=evaluator.ModelEvaluationResult())
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(
        evaluator, "visible_cache_service", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        evaluator,
        "cache_instances_in",
        AsyncMock(
            side_effect=[first, first, changed],
        ),
    )
    monkeypatch.setattr(evaluator, "evaluate_model", evaluate)
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))

    workers = [SimpleNamespace(id=1, model_dump=lambda **kwargs: {"id": 1})]
    for _ in range(3):
        await evaluator.evaluate_model_with_cache(
            SimpleNamespace(), None, model, workers, []
        )

    assert evaluator.cache_instances_in.call_args.kwargs["worker_ids"] == [1]
    assert evaluate.await_count == 2
    for call, rows, ram in zip(evaluate.await_args_list, [first, changed], [10, 20]):
        assert call.kwargs["cache_instances"] is rows
        assert call.kwargs["resource_view"].allocated(1).ram == ram


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_id", [None, 3])
async def test_cache_reservations_are_scoped_to_evaluation_workers(
    monkeypatch, cluster_id
):
    from gpustack.scheduler.group_schedule import cache_instances_in
    from gpustack.schemas.cache_services import CacheServiceInstance

    rows = AsyncMock(return_value=[])
    monkeypatch.setattr(CacheServiceInstance, "all_by_fields", rows)
    await cache_instances_in(object(), cluster_id, worker_ids=[1, 2])
    rows.assert_awaited_once()
    assert rows.call_args.args[1] == ({"cluster_id": 3} if cluster_id else {})
    condition = rows.call_args.kwargs["extra_conditions"][0]
    assert next(iter(condition.compile().params.values())) == [1, 2]
    rows.reset_mock()
    assert await cache_instances_in(object(), cluster_id, worker_ids=[]) == []
    rows.assert_not_awaited()


def _cached_metadata_check(monkeypatch, config, model, *, cached):
    """Run the real metadata and cache path without scheduling or a database."""
    mock_evaluation_inventory(monkeypatch, [])
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: cached)
    monkeypatch.setattr(
        evaluator, "evaluate_environment", AsyncMock(return_value=(False, ["No GPU"]))
    )

    async def check():
        return await evaluator.evaluate_model_with_cache(
            config, None, model, [], [], families_by_owner={}
        )

    return check


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [False, True])
async def test_vllm_catalog_outage_retries_before_caching_verdict(
    monkeypatch, config, skip
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="custom",
        categories=["llm"],
        gpu_selector={"gpu_ids": ["w:cuda:0", "w:cuda:1"]},
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"} if skip else {},
    )
    check = _cached_metadata_check(monkeypatch, config, model, cached=True)
    monkeypatch.setattr(
        evaluator.scheduler,
        "_evaluate_pretrained_config_core",
        AsyncMock(return_value=False),
    )
    lookup = AsyncMock(side_effect=[TimeoutError("catalog unavailable"), None])
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)

    unavailable = await check()
    assert unavailable.error and not unavailable.compatible
    assert "vLLM backend version" in unavailable.error_message
    assert not evaluator.evaluate_cache
    assert model.gpu_selector.gpus_per_replica is None

    verdict = await check()
    assert not verdict.error and verdict.compatibility_messages == ["No GPU"]
    assert await check() is verdict
    assert lookup.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [408, 429, 503, "exhausted", 403, 404])
async def test_modelscope_auth_cache(monkeypatch, config, tmp_path, status):
    sdk = pytest.importorskip("modelscope_hub.config")
    settings = sdk.HubConfig(cache_dir=tmp_path, config_dir=tmp_path, token="")
    monkeypatch.setattr(sdk, "_default_config", settings)

    def response(code):
        result = requests.Response()
        result.status_code = code
        result._content = b'{"Data":{"Files":[]}}'
        return result

    failure = (
        requests.exceptions.RetryError("retry limit")
        if status == "exhausted"
        else response(status)
    )
    request = Mock(side_effect=[failure, response(200)])
    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(evaluator.scheduler, "evaluate_pretrained_config", AsyncMock())
    model = ModelSpec(source=SourceEnum.MODEL_SCOPE, model_scope_model_id="org/model")
    check = _cached_metadata_check(monkeypatch, config, model, cached=False)

    first = await check()
    assert request.call_count == 1
    if status in (403, 404):
        assert not first.error and not first.compatible
        assert await check() is first
        assert request.call_count == 1
        return

    assert first.error and not evaluator.evaluate_cache
    assert "ModelScope" in first.error_message and "Files" not in first.error_message
    verdict = await check()
    assert verdict.compatibility_messages == ["No GPU"]
    assert await check() is verdict
    assert request.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fallback, overrides",
    [
        ("missing", {}),
        ("wrapped", {}),
        ("empty", {}),
        ("malformed", {}),
        ("readable", {}),
        ("malformed", {"backend_parameters": ["--tokenizer-mode=mistral"]}),
        ("empty", {"backend_version": "v1"}),
        ("empty", {"image_name": "org/inference:v1"}),
    ],
)
async def test_diffusers_timeout_only_retries_when_fallback_fails(
    monkeypatch, config, caplog, fallback, overrides
):
    caplog.set_level("DEBUG", logger=evaluator.scheduler.__name__)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        **overrides,
    )
    check = _cached_metadata_check(monkeypatch, config, model, cached=True)
    error = TimeoutError()
    if fallback == "wrapped":
        error = RuntimeError("index timeout at https://192.0.2.1/model_index.json")
        error.__context__ = TimeoutError()
    index = Mock(side_effect=[error, True])
    monkeypatch.setattr("gpustack.utils.hub.HfApi.file_exists", index)
    monkeypatch.setattr(
        "gpustack.utils.hub.HfFileSystem.open",
        Mock(
            return_value=BytesIO(
                b'{"_diffusers_version":"1","_class_name":"FluxPipeline"}'
            )
        ),
    )
    configs = {
        "missing": FileNotFoundError("missing config.json"),
        "wrapped": FileNotFoundError("missing config.json"),
        "empty": ({}, {}),
        "malformed": ValueError("malformed content at https://192.0.2.2/config.json"),
        "readable": ({"architectures": ["LlamaForCausalLM"]}, {}),
    }
    root_config = Mock(side_effect=[configs[fallback]])
    monkeypatch.setattr(
        "gpustack.utils.hub.PretrainedConfig.get_config_dict", root_config
    )

    verdict = await check()
    if fallback != "readable":
        assert verdict.error and not evaluator.evaluate_cache
        assert verdict.error_message == "Unable to fetch model metadata. Please retry."
        assert "192.0.2." not in caplog.text
        if isinstance(configs[fallback], Exception):
            assert (
                f"fallback failed ({type(configs[fallback]).__name__})" in caplog.text
            )
        verdict = await check()
    assert verdict.compatibility_messages == ["No GPU"]
    assert await check() is verdict
    assert index.call_count == (1 if fallback == "readable" else 2)
    root_config.assert_called_once()


@pytest.mark.asyncio
async def test_raw_config_error_survives_diffusers_timeout(monkeypatch):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/model", backend="vLLM"
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "get_diffusers_model_index_with_workers",
        AsyncMock(side_effect=TimeoutError("index timeout")),
    )
    failure = ValueError("invalid config")
    monkeypatch.setattr(
        evaluator.scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(side_effect=failure),
    )

    with pytest.raises(ValueError) as raised:
        await evaluator.scheduler.evaluate_pretrained_config(model, raise_raw=True)
    assert raised.value is failure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        TimeoutError(),
        httpx.ReadTimeout("response timed out"),
        httpx2.ConnectError("connection lost"),
        requests.ConnectionError("connection lost"),
        requests.exceptions.RetryError("retry limit reached at https://192.0.2.1"),
        requests.HTTPError("unavailable", response=SimpleNamespace(status_code=503)),
    ],
)
async def test_unavailable_hub_retries_then_caches_compatibility(
    monkeypatch, config, error
):
    model = ModelSpec(source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/model")
    check = _cached_metadata_check(monkeypatch, config, model, cached=False)
    monkeypatch.setattr(evaluator, "run_in_thread", AsyncMock())
    # Config readers wrap transport errors with model-specific context.
    failed = error
    if not isinstance(error, TimeoutError):
        failed = RuntimeError("Failed to read model metadata")
        failed.__cause__ = error
    fetch = AsyncMock(side_effect=[failed, True])
    monkeypatch.setattr(evaluator.scheduler, "evaluate_pretrained_config", fetch)

    unavailable = await check()
    assert unavailable.error and not unavailable.compatible
    assert unavailable.error_message
    assert "192.0.2.1" not in unavailable.error_message
    assert not evaluator.evaluate_cache
    verdict = await check()
    assert not verdict.error and verdict.compatibility_messages == ["No GPU"]
    assert await check() is verdict
    assert fetch.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("failure", ["status", "transport"])
async def test_hub_failure_omits_signed_urls(
    monkeypatch, config, caplog, skip, failure
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"} if skip else {},
    )
    check = _cached_metadata_check(monkeypatch, config, model, cached=False)
    url = "https://example.org/model?X-Amz-Signature=synthetic-signature"
    if failure == "status":
        error = requests.HTTPError(url, response=SimpleNamespace(status_code=503))
    else:
        error = httpx.ReadTimeout(url)
    monkeypatch.setattr(evaluator, "run_in_thread", AsyncMock(side_effect=error))

    result = await check()
    assert "synthetic-signature" not in (result.error_message or "") + caplog.text
    if skip:
        assert result.compatibility_messages == ["No GPU"]
    else:
        assert result.error and not evaluator.evaluate_cache
        assert result.error_message == "Unable to fetch model metadata. Please retry."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr, retry",
    [
        (
            b'failed to parse GGUF file: open http file: stat: do head request: '
            b'do request: Head "https://huggingface.co/org/model/resolve/main/q2.gguf": '
            b'lookup huggingface.co on 192.0.2.1:53: dial udp 192.0.2.1:53: i/o timeout',
            True,
        ),
        (b"failed to parse GGUF file: open http file: status 408", True),
        (
            b'failed to parse GGUF file: open http file: stat: do head request: '
            b'do request: Head "https://example.org/q2.gguf": EOF\n',
            True,
        ),
        (
            b'failed to parse GGUF file: open http file: stat: do get request: '
            b'do request: Get "https://example.org/q2.gguf": '
            b'net/http: HTTP/1.x transport connection broken: unexpected EOF',
            True,
        ),
        (
            b"failed to parse GGUF file: open http file: stat: do head request: "
            b"stat: status code 429",
            True,
        ),
        (
            b"failed to parse GGUF file: open http file: stat: do get request: "
            b"stat: status code 503",
            True,
        ),
        (b"failed to parse GGUF file: read magic: context deadline exceeded", True),
        (
            b"failed to parse GGUF file: read magic: read tcp 192.0.2.1:443: i/o timeout",
            True,
        ),
        (b"failed to parse GGUF file: read magic: 503 Service Unavailable", True),
        (b"failed to parse GGUF file: read magic: 503 Backend unavailable", True),
        (b"failed to parse GGUF file: read magic: 524 A Timeout Occurred", True),
        (b"failed to parse GGUF file: read magic: 503 bytes", False),
        (b"failed to parse GGUF file: read metadata: 503", True),
        (b"failed to parse GGUF file: read magic: 503\n", True),
        (b"failed to parse GGUF file: read magic: 429 \n", True),
        (b"failed to parse GGUF file: read magic: 408\r\n", True),
        (b"failed to parse GGUF file: read magic: 404\n", False),
        (b"failed to parse GGUF file: read metadata: 503 bytes missing", False),
        (b"failed to parse GGUF file: read version: 408 Request Timeout", True),
        (
            b"failed to parse GGUF file: read key: read uint64: 429 Too Many Requests",
            True,
        ),
        (
            b'failed to parse GGUF file: read magic: Get "https://example.org/q2.gguf": EOF',
            True,
        ),
        (b"failed to parse GGUF file: read magic: 404 Not Found", False),
        (b"failed to parse GGUF file: read magic: EOF", False),
        (b"failed to parse GGUF file: invalid magic number", False),
        (b"failed to parse GGUF file: read tensor data: unexpected EOF", False),
        (b"failed to parse GGUF file: open http file: invalid header: EOF", False),
        (b"failed to parse GGUF file: open http file: status 404", False),
        (
            b"failed to parse GGUF file: open http file: stat: do head request: "
            b"stat: status code 403",
            False,
        ),
        (b"failed to parse GGUF file: invalid metadata: status 503", False),
        (b"failed to parse GGUF file: open http file: size 503 exceeds limit", False),
    ],
)
async def test_gguf_parser_retries_transport_failure_only(
    monkeypatch, config, caplog, stderr, retry
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model-GGUF",
        huggingface_filename="q2.gguf",
    )
    check = _cached_metadata_check(monkeypatch, config, model, cached=True)
    caplog.set_level("TRACE", logger="gpustack.scheduler.calculator")
    monkeypatch.setattr(
        "gpustack.scheduler.calculator._gguf_parser_command",
        AsyncMock(return_value=["gguf-parser", "--rpc", "192.0.2.10:5000"]),
    )
    success = (
        b'{"estimate":{"architecture":"llama","items":[{"fullOffloaded":true,'
        b'"ram":{"uma":0,"nonuma":0},"vrams":[]}]}}'
    )
    parse = AsyncMock(
        side_effect=[
            SimpleNamespace(
                returncode=1, communicate=AsyncMock(return_value=(b"", stderr))
            ),
            SimpleNamespace(
                returncode=0, communicate=AsyncMock(return_value=(success, b""))
            ),
        ]
    )
    monkeypatch.setattr("asyncio.create_subprocess_exec", parse)

    first = await check()
    assert "192.0.2." not in caplog.text
    if retry:
        assert first.error and not evaluator.evaluate_cache
        assert "GGUF" in first.error_message
        assert "192.0.2.1" not in first.error_message
        assert "https://" not in first.error_message + caplog.text
        assert (await check()).compatibility_messages == ["No GPU"]
        assert parse.await_count == 2
    else:
        assert not first.error and first.compatibility_messages == [stderr.decode()]
        assert await check() is first
        parse.assert_awaited_once()


@pytest.mark.asyncio
async def test_metadata_error_redacts_secrets_from_compatibility_messages(monkeypatch):
    config = SimpleNamespace(huggingface_token="hub-credential-for-test")
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        env={"PRIVATE_TOKEN": "spec-credential-for-test"},
    )
    mock_evaluation_inventory(monkeypatch, [])
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: False)
    monkeypatch.setattr(
        evaluator,
        "run_in_thread",
        AsyncMock(
            side_effect=ValueError(
                "Metadata refused hub-credential-for-test and spec-credential-for-test"
            )
        ),
    )
    result = await evaluator.evaluate_model_with_cache(
        config, None, model, [], [], families_by_owner={}
    )
    assert not result.error and not result.compatible
    assert result.compatibility_messages[0].startswith("Metadata refused")
    assert "credential-for-test" not in result.compatibility_messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
@pytest.mark.parametrize("blocker", [None, "model", "cache", "listener"])
async def test_replacement_preview_reuses_only_retiring_ports(
    config, monkeypatch, tmp_path, pd, blocker
):
    from gpustack.scheduler import port_budget

    mode = "external" if pd else "multi-port-external"
    model, worker = _local_vllm_evaluation(monkeypatch, tmp_path, mode, pd, True, False)
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        evaluator.WorkerFilesystemClient,
        "path_exists",
        AsyncMock(return_value=SimpleNamespace(exists=True)),
    )
    from gpustack.schemas.models import role_effective_model

    model.name = "replacement-preview"
    model.owner_principal_id = 17
    roles = ["prefill", "decode", "router"] if pd else [None]
    width = sum(
        port_budget.member_port_demand(
            role_effective_model(model, role), role, 0 if role == "router" else 2
        )
        for role in roles
    )
    start = 40000
    ports = list(range(start, start + width))
    retiring = [
        new_model_instance(index, f"retiring-{index}", 42, worker_id=worker.id)
        for index in (1, 2)
    ]
    for instance, owned in zip(retiring, (ports[:1], ports[1:])):
        instance.cluster_id = 1
        instance.ports = owned
    unrelated = new_model_instance(5, "unrelated", 43, worker_id=worker.id)
    unrelated.cluster_id = 1
    unrelated.port = start
    caches = (
        [SimpleNamespace(worker_id=worker.id, cluster_id=1, port=start, ports={})]
        if blocker == "cache"
        else []
    )
    monkeypatch.setattr(
        evaluator.ModelInstance,
        "all_by_fields",
        AsyncMock(return_value=retiring + ([unrelated] if blocker == "model" else [])),
    )
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=caches))
    monkeypatch.setattr(
        port_budget.CacheServiceInstance,
        "all_by_fields",
        AsyncMock(return_value=caches),
    )

    async def snapshot(*, params, **kwargs):
        assert kwargs["path"] == "port-reservations"
        assert kwargs["worker"].id == worker.id
        ids = set((params or {}).get("retiring_instance_ids", []))
        assert not ids or ids == {1, 2}
        busy = {
            port
            for instance in retiring
            if instance.id not in ids
            for port in instance.ports
        }
        if blocker == "listener":
            busy.add(start)
        return (
            None,
            WorkerPortAvailability(
                worker_id=worker.id,
                generation=uuid4(),
                port_range=f"{start}-{ports[-1]}",
                unavailable_ports=sorted(busy),
            ).model_dump_json(),
        )

    monkeypatch.setattr(
        port_budget, "request_to_worker", AsyncMock(side_effect=snapshot)
    )
    session = await mock_async_session().__aenter__()
    # Standalone admission reads cache reservations through the live candidate path.
    monkeypatch.setattr(
        evaluator.scheduler,
        "resolve_scheduling_backend_families",
        AsyncMock(return_value={}),
    )
    (occupied,) = await evaluator.evaluate_models(
        config,
        session,
        [model],
        cluster_id=1,
        include_placement=True,
    )
    assert not occupied.error, occupied.error_message
    assert not occupied.compatible
    (replacement,) = await evaluator.evaluate_models(
        config,
        session,
        [model],
        cluster_id=1,
        include_placement=True,
        replacement_model_id=42,
    )
    assert not replacement.error, replacement.error_message
    assert replacement.compatible == (blocker is None), replacement.scheduling_messages
    if blocker is None:
        assert replacement.placement_preview


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["shared", "mixed", "owner", "admin"])
async def test_shared_cluster_path_checks_use_full_capacity_with_scoped_diagnostics(
    config, monkeypatch, tmp_path, access
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes.model_evaluations import create_model_evaluation
    from gpustack.schemas.model_evaluations import ModelEvaluationRequest
    from gpustack.schemas.principals import PrincipalType

    model, absent = _local_vllm_evaluation(
        monkeypatch, tmp_path, "internal", False, True, False
    )
    absent.name = "other-organization-worker"
    absent.owner_principal_id = 77
    present = absent.model_copy(
        deep=True, update={"id": absent.id + 1, "name": "own-worker"}
    )
    if access == "mixed":
        present.owner_principal_id = 17
    workers = [absent, present]
    mock_evaluation_inventory(monkeypatch, workers)
    monkeypatch.setattr(
        evaluator.Cluster,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(id=1, owner_principal_id=77, topology=None)
        ),
    )
    mount_available = True

    async def path_exists(worker, path):
        assert path == str(tmp_path)
        return SimpleNamespace(exists=mount_available and worker.id == absent.id)

    probe = AsyncMock(side_effect=path_exists)
    monkeypatch.setattr(evaluator.WorkerFilesystemClient, "path_exists", probe)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(server_config=config))
    )
    spec = ModelEvaluationRequest(cluster_id=1, model_specs=[model])
    assert not spec.include_placement and not model.gpu_selector
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER),
        current_principal_id={"admin": None, "owner": 77}.get(access, 17),
        is_platform_admin=access == "admin",
        org_role=None,
        accessible_cluster_ids={1},
    )

    response = await create_model_evaluation(request, None, ctx, spec)
    (fit,) = response.results
    assert fit.compatible and fit.resource_claim.vram > 0
    assert fit.placement_preview is None
    assert {call.args[0].id for call in probe.await_args_list} == {
        absent.id,
        present.id,
    }

    mount_available = False
    evaluator.evaluate_cache.clear()
    response = await create_model_evaluation(request, None, ctx, spec)
    (failed,) = response.results
    assert not failed.compatible and not failed.error
    messages = "\n".join(failed.scheduling_messages)
    assert (absent.name in messages) == (access in {"owner", "admin"})
    assert (present.name in messages) == (access != "shared")
    assert ("does not exist" in messages) == (access != "shared")
    if access == "shared":
        # The same model and inventory produce caller-scoped diagnostics.
        ctx.is_platform_admin = True
        ctx.current_principal_id = None
        (admin_result,) = (
            await create_model_evaluation(request, None, ctx, spec)
        ).results
        assert absent.name in " ".join(admin_result.scheduling_messages)
        ctx.is_platform_admin = False
        ctx.current_principal_id = 17
        (shared_result,) = (
            await create_model_evaluation(request, None, ctx, spec)
        ).results
        assert not shared_result.scheduling_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_tp", [True, False])
async def test_vision_tp_preview_placement_and_vllm_launch(
    config, monkeypatch, tmp_path, explicit_tp, caplog
):
    import json
    from gpustack.policies.resource_view import ResourceView
    from gpustack.scheduler import port_budget, scheduler
    from datetime import datetime, timezone
    from gpustack.schemas.workers import GPUDeviceConfig
    from gpustack.utils.gpu_config import gpu_primary_key
    from gpustack.schemas.models import (
        GPUSelector,
        Model,
        ModelInstance,
        ModelInstancePublic,
    )
    from gpustack.worker.backends.vllm import VLLMServer
    from gpustack.utils.vllm_topology import parse_user_parallelism

    spec, worker = _local_vllm_evaluation(
        monkeypatch, tmp_path, 'internal', False, True, False
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_attention_heads": 12,
                "hidden_size": 768,
                "vision_config": {"num_attention_heads": 16},
                "vocab_size": 12000,
            }
        )
    )
    spec.backend_parameters = ["--tensor-parallel-size=3"] if explicit_tp else []
    if not explicit_tp:
        spec.gpu_selector = GPUSelector(
            label_selector={"pool": "test"}, gpus_per_replica=3
        )
        worker.gpu_device_configs = {
            gpu_primary_key(gpu): GPUDeviceConfig(labels={"pool": "test"})
            for gpu in worker.status.gpu_devices
        }
    spec.scheduler_validation = "warn"
    monkeypatch.setattr(
        evaluator.WorkerFilesystemClient,
        "path_exists",
        AsyncMock(return_value=SimpleNamespace(exists=True)),
    )
    monkeypatch.setattr(
        port_budget,
        "worker_port_snapshots",
        AsyncMock(
            return_value={
                worker.id: WorkerPortAvailability(
                    worker_id=worker.id, generation=uuid4(), port_range="40000-40255"
                )
            }
        ),
    )

    async def preview():
        (result,) = await evaluator.evaluate_models(
            config, None, [spec], cluster_id=1, include_placement=True
        )
        return result

    monkeypatch.setattr(config, "scheduler_validation", "strict")
    strict = await preview()
    assert not strict.compatible and not strict.error
    assert "vision attention heads (16)" in str(strict.model_dump()), strict
    assert not strict.validation_warnings
    monkeypatch.setattr(config, "scheduler_validation", None)
    result = await preview()
    assert result.compatible and not result.error, result
    assert len(result.validation_warnings) == 1
    assert "vision attention heads (16)" in result.validation_warnings[0]
    assert result.placement_preview.instances[0].parallelism["tp"] == 3

    model = Model.model_validate(
        {**spec.model_dump(), "id": 1, "name": "vision", "cluster_id": 1}
    )
    candidate, messages = await scheduler.find_candidate(
        None,
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    assert candidate, messages
    instance = new_model_instance(1, "vision-0", 1)
    instance.cluster_id = 1
    instance.source = model.source
    instance.local_path = model.local_path
    save = AsyncMock()
    monkeypatch.setattr(
        scheduler, "ModelInstanceService", lambda _: SimpleNamespace(update=save)
    )
    assert await scheduler.apply_candidate_to_instance(
        None, model, instance, candidate, admission={1: instance}, backend_families={}
    )
    save.assert_awaited_once_with(instance)
    assert "vision-0" in caplog.text and "vision attention heads (16)" in caplog.text
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    public = ModelInstancePublic.model_validate(instance)
    assert public.scheduler_validation_result.warnings == result.validation_warnings
    assert len(public.gpu_indexes) == 3

    backend = VLLMServer.__new__(VLLMServer)
    backend.inference_backend = None
    backend._model = model
    backend._model_instance = ModelInstance.model_validate(
        public.model_dump(mode="json")
    )
    assert (
        backend._model_instance.scheduler_validation_result
        == public.scheduler_validation_result
    )
    backend._worker = worker
    backend._model_path = model.local_path
    backend._get_selected_gpu_devices = lambda: worker.status.gpu_devices[:3]
    argv, injected = backend._build_command_args(4000, False)
    assert parse_user_parallelism(argv, last_wins=True).tp == 3
    assert sum(arg.split("=")[0] == "--tensor-parallel-size" for arg in argv) == 1
    assert ("--tensor-parallel-size" in injected) != explicit_tp
    assert scheduler._retry_failed_placement(instance, [worker])
    assert instance.scheduler_validation_result is None


@pytest.mark.asyncio
async def test_preflight_warnings_are_unique_when_environment_rejects(monkeypatch):
    spec = ModelSpec(source=SourceEnum.LOCAL_PATH, local_path="/model", backend="vLLM")
    warning = "prefill and decode declare different KV cache layouts"
    warning_stage = AsyncMock(return_value=(True, [warning]))
    monkeypatch.setattr(evaluator, "evaluate_model_input", warning_stage)
    monkeypatch.setattr(evaluator, "evaluate_model_metadata", warning_stage)
    monkeypatch.setattr(
        evaluator, "evaluate_environment", AsyncMock(return_value=(False, ["No GPU"]))
    )
    result = await evaluator.evaluate_model(
        None,
        None,
        spec,
        [],
        [],
        defaults_applied=False,
        backend_families={},
        families_by_owner={},
    )
    assert warning_stage.await_count == 2
    assert not result.compatible
    assert result.compatibility_messages == ["No GPU"]
    assert result.validation_warnings == [warning]
