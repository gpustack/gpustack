"""read_local_path_file_from_workers must not leave broadcast tasks running
after it has already returned a result to its caller."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest

from gpustack.policies.worker_filters.local_path_filter import LocalPathFilter
from gpustack.schemas.filesystem import FileExistsResponse
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    DisaggregationSpec,
    GPUSelector,
    Model,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.scheduler import calculator, evaluator, scheduler
from gpustack.schemas.model_evaluations import ModelEvaluationResult
from gpustack.scheduler.calculator import read_local_path_file_from_workers
from gpustack.scheduler.evaluator import evaluate_model_metadata
from gpustack.server.worker_selector import WorkerPathCheckError, WorkerSelector


def make_local_path_model() -> Model:
    return Model(
        name="test-model",
        replicas=1,
        source=SourceEnum.LOCAL_PATH,
        local_path="/mnt/models/foo",
    )


@pytest.mark.asyncio
async def test_remote_gguf_claim_uses_family_for_worker_filter(monkeypatch, tmp_path):
    from gpustack.policies.worker_filters import label_matching_filter

    model = make_local_path_model()
    model.backend = "vendor-vllm"
    model.local_path = str(tmp_path / "remote.gguf")
    model.worker_selector = {"zone": "gpu"}
    workers = [SimpleNamespace(labels={"zone": "gpu"}), SimpleNamespace(labels={})]
    monkeypatch.setattr(
        LocalPathFilter, "filter", AsyncMock(return_value=(workers[:1], []))
    )
    parse = AsyncMock()
    monkeypatch.setattr(calculator, "_try_parse_on_workers", parse)
    label_filter = Mock(wraps=label_matching_filter.LabelMatchingFilter)
    monkeypatch.setattr(label_matching_filter, "LabelMatchingFilter", label_filter)

    claim = await calculator.calculate_gguf_model_resource_claim(
        model, workers=workers, backend_family=BackendEnum.VLLM
    )

    assert claim is parse.return_value
    label_filter.assert_called_once_with(model, backend_family=BackendEnum.VLLM)
    parse.assert_awaited_once_with(model, workers[:1], calculator.GPUOffloadEnum.Full)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend, family, fallback",
    [
        ("community-asr", BackendEnum.VLLM, True),
        ("community-asr", "community-asr", False),
        (BackendEnum.VLLM, None, True),
    ],
)
async def test_auto_audio_metadata_fallback_uses_bound_family(
    monkeypatch, config, backend, family, fallback
):
    model = Model(
        name="audio",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="test/audio",
        backend=backend,
        categories=[CategoryEnum.SPEECH_TO_TEXT],
    )
    failure = ValueError("configuration could not be loaded")
    monkeypatch.setattr(calculator, "get_pretrained_config", Mock(side_effect=failure))
    read_json = Mock(return_value={"architectures": ["AudioForConditionalGeneration"]})
    monkeypatch.setattr(calculator, "read_repo_file_content", read_json)

    if fallback:
        metadata = await calculator.get_pretrained_config_with_workers(
            model, backend_family=family
        )
        assert metadata.architectures == ["AudioForConditionalGeneration"]
        read_json.assert_called_once_with(
            model, "config.json", token=config.huggingface_token
        )
    else:
        with pytest.raises(ValueError, match="configuration could not be loaded"):
            await calculator.get_pretrained_config_with_workers(
                model, backend_family=family
            )
        read_json.assert_not_called()


@pytest.mark.parametrize(
    "error, runtime",
    [
        (ValueError("unreadable config"), {"backend_version": "custom"}),
        (ValueError("unreadable config"), {"image_name": "custom:latest"}),
        (ImportError("config class unavailable"), {}),
        (ValueError("Transformers does not recognize this architecture"), {}),
    ],
)
def test_config_json_fallbacks_require_valid_local_directory(tmp_path, error, runtime):
    model = make_local_path_model()
    model.backend = "undeclared-engine"
    for name, value in runtime.items():
        setattr(model, name, value)
    directory = tmp_path / "model"
    model.local_path = str(directory)

    assert not calculator.should_fallback_load_config_json(
        error, model, backend_family=model.backend
    )
    directory.mkdir()
    assert calculator.should_fallback_load_config_json(
        error, model, backend_family=model.backend
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pd, deployment_flag, role_env, tolerate_error",
    [
        (True, "0", {"ROLE_VAR": "decode"}, True),
        (True, "false", {}, True),
        (True, None, {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"}, True),
        (True, None, {}, False),
        (False, "1", {}, False),
    ],
)
async def test_projected_pd_metadata_read_honors_deployment_opt_out(
    monkeypatch, tmp_path, pd, deployment_flag, role_env, tolerate_error
):
    model = make_local_path_model()
    model.owner_principal_id = 1
    model.local_path = str(tmp_path / "model")
    model.disaggregation = DisaggregationSpec(mode="vllm-nixl") if pd else None
    model.env = (
        {"GPUSTACK_SKIP_MODEL_EVALUATION": deployment_flag} if deployment_flag else None
    )
    model.roles = [RoleSpec(name="prefill"), RoleSpec(name="decode", env=role_env)]
    read_config = AsyncMock(side_effect=ValueError("metadata unavailable"))
    monkeypatch.setattr(calculator, "get_pretrained_config_from_workers", read_config)

    projected = role_effective_model(model, "decode").model_copy()

    assert projected.env == role_env
    assert projected.model_dump()["env"] == role_env
    if tolerate_error:
        assert await calculator.get_pretrained_config_with_workers(projected) is None
    else:
        with pytest.raises(ValueError, match="metadata unavailable"):
            await calculator.get_pretrained_config_with_workers(projected)
    read_config.assert_awaited_once()


@pytest.mark.asyncio
async def test_read_local_path_file_from_workers_cancels_losers():
    model = make_local_path_model()
    workers = [SimpleNamespace(name=f"worker-{i}") for i in range(5)]

    async def fake_read_model_config(self, worker, path, *, missing_ok=False):
        if worker.name == "worker-0":
            return {"ok": True}
        await asyncio.sleep(2)
        return {"ok": True}

    before = asyncio.all_tasks()
    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=fake_read_model_config,
    ):
        result = await read_local_path_file_from_workers(model, "config.json", workers)

    spawned = asyncio.all_tasks() - before
    assert result == {"ok": True}
    assert all(t.done() for t in spawned)


@pytest.mark.asyncio
async def test_read_local_path_file_from_workers_reports_all_errors():
    model = make_local_path_model()
    workers = [SimpleNamespace(name=f"worker-{i}") for i in range(3)]

    async def fake_read_model_config(self, worker, path, *, missing_ok=False):
        raise RuntimeError(f"boom from {worker.name}")

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=fake_read_model_config,
    ):
        with pytest.raises(ValueError, match="Failed to read 'config.json'"):
            await read_local_path_file_from_workers(model, "config.json", workers)


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", [False, True])
async def test_negative_index_result_requires_every_worker_to_confirm_absence(
    unavailable,
):
    model = make_local_path_model()
    workers = [SimpleNamespace(name=f"worker-{i}") for i in range(2)]

    async def read(self, worker, path, *, missing_ok=False):
        assert missing_ok
        if unavailable and worker.name == "worker-1":
            raise TimeoutError("worker unavailable")
        return None

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=read,
    ):
        if unavailable:
            with pytest.raises(ValueError, match="Failed to read 'model_index.json'"):
                await read_local_path_file_from_workers(
                    model, "model_index.json", workers, missing_ok=True
                )
        else:
            assert (
                await read_local_path_file_from_workers(
                    model, "model_index.json", workers, missing_ok=True
                )
                is None
            )


@pytest.mark.asyncio
async def test_null_index_and_missing_peer_do_not_confirm_absence():
    workers = [SimpleNamespace(name="invalid"), SimpleNamespace(name="missing")]

    async def request(*, worker, **kwargs):
        if worker.name == "invalid":
            return Mock(status=200), b'null'
        return Mock(status=404), b'{}'

    with patch("gpustack.client.worker_filesystem_client.request_to_worker", request):
        with pytest.raises(ValueError, match="JSON null"):
            await read_local_path_file_from_workers(
                make_local_path_model(), "model_index.json", workers, missing_ok=True
            )


@pytest.mark.asyncio
async def test_empty_metadata_is_a_successful_read():
    workers = [SimpleNamespace(name="worker")]
    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=AsyncMock(return_value={}),
    ):
        assert (
            await read_local_path_file_from_workers(
                make_local_path_model(), "model_index.json", workers, missing_ok=True
            )
            == {}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        aiohttp.ClientConnectionError("connection refused"),
        asyncio.TimeoutError(),
        aiohttp.ClientError("Worker returned HTTP 403"),
        ValueError("Invalid filesystem response"),
    ],
)
async def test_local_path_filter_distinguishes_failed_checks_from_missing_paths(error):
    model = make_local_path_model()
    model.gpu_selector = GPUSelector(gpu_ids=["ready:cuda:0"])
    workers = [SimpleNamespace(name=name) for name in ("ready", "missing", "unchecked")]
    probe = AsyncMock(
        side_effect=[
            FileExistsResponse(exists=True, path=model.local_path),
            FileExistsResponse(exists=False, path=model.local_path),
            error,
        ]
    )

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        probe,
    ):
        candidates, messages = await LocalPathFilter(model).filter(workers)

    assert candidates == workers[:1]
    assert len(messages) == 2
    missing = next(m for m in messages if "does not exist" in m)
    failed = next(m for m in messages if "could not be checked" in m)
    assert "missing" in missing and "unchecked" not in missing
    assert "unchecked" in failed and "missing" not in failed
    assert "Worker connectivity" in failed
    assert probe.await_count == len(workers)


@pytest.mark.asyncio
async def test_workers_without_a_path_are_told_from_those_that_did_not_answer():
    from gpustack.policies.worker_filters.local_path_filter import (
        reuse_path_checks,
        unanswered_path_checks,
        workers_without_path,
    )

    model = make_local_path_model()
    model.gpu_selector = GPUSelector(gpu_ids=["w1:cuda:0"])
    workers = [SimpleNamespace(id=id, name=f"w{id}") for id in (1, 2, 3)]
    probe = AsyncMock(
        side_effect=[
            FileExistsResponse(exists=True, path=model.local_path),
            FileExistsResponse(exists=False, path=model.local_path),
            OSError("connection refused"),
        ]
    )
    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        probe,
    ):
        with reuse_path_checks():
            await LocalPathFilter(model).filter(workers)
            assert workers_without_path(model.local_path) == {2}
            assert workers_without_path("/another") == set()
            assert workers_without_path(None) == set()
            assert unanswered_path_checks() == {3}
    assert workers_without_path(model.local_path) == set()
    assert workers_without_path(None) == set()


@pytest.mark.asyncio
async def test_local_path_filter_recovers_when_the_worker_filesystem_api_is_ready():
    model = make_local_path_model()
    model.gpu_selector = GPUSelector(gpu_ids=["worker-0:cuda:0"])
    workers = [SimpleNamespace(name="worker-0")]
    probe = AsyncMock(
        side_effect=[
            aiohttp.ClientConnectionError("connection refused"),
            FileExistsResponse(exists=True, path=model.local_path),
        ]
    )
    path_filter = LocalPathFilter(model)

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        probe,
    ):
        first_candidates, first_messages = await path_filter.filter(workers)
        candidates, messages = await path_filter.filter(workers)

    assert first_candidates == []
    assert len(first_messages) == 1
    assert "could not be checked" in first_messages[0]
    assert "does not exist" not in first_messages[0]
    assert candidates == workers
    assert messages == []
    assert probe.await_count == 2


@pytest.mark.asyncio
async def test_local_path_filter_summarizes_missing_and_unchecked_workers_separately():
    model = make_local_path_model()
    model.gpu_selector = GPUSelector(gpu_ids=["missing-0:cuda:0"])
    workers = [
        SimpleNamespace(name=f"{kind}-{i}")
        for kind in ("missing", "unchecked")
        for i in reversed(range(4))
    ]

    async def probe(worker, path):
        if worker.name.startswith("unchecked"):
            raise aiohttp.ClientConnectionError("connection refused")
        return FileExistsResponse(exists=False, path=path)

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        AsyncMock(side_effect=probe),
    ):
        candidates, messages = await LocalPathFilter(model).filter(workers)

    assert candidates == []
    assert len(messages) == 2
    assert "missing-0, missing-1, missing-2... (+1 more)" in messages[0]
    assert "unchecked" not in messages[0]
    assert "unchecked-0, unchecked-1, unchecked-2... (+1 more)" in messages[1]
    assert "missing" not in messages[1]


@pytest.mark.asyncio
async def test_config_broadcast_preserves_worker_path_check_failure_reason():
    model = make_local_path_model()
    model.gpu_selector = GPUSelector(gpu_ids=["worker-0:cuda:0"])
    workers = [SimpleNamespace(name="worker-0")]
    probe = AsyncMock(side_effect=aiohttp.ClientConnectionError("connection refused"))
    read_config = AsyncMock()
    with (
        patch(
            "gpustack.scheduler.calculator.GPUMatchingFilter.filter",
            AsyncMock(return_value=(workers, [])),
        ),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
            probe,
        ),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
            read_config,
        ),
    ):
        with pytest.raises(ValueError) as exc:
            await read_local_path_file_from_workers(model, "config.json", workers)

    assert "could not be checked" in str(exc.value)
    assert "does not exist" not in str(exc.value)
    read_config.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("specified_worker", [False, True])
async def test_worker_path_selector_reports_failed_checks(specified_worker):
    workers = [SimpleNamespace(id=1, name="worker-0")]
    filesystem = SimpleNamespace(
        path_exists=AsyncMock(side_effect=aiohttp.ClientConnectionError("unavailable"))
    )
    selector = WorkerSelector(filesystem)
    with pytest.raises(RuntimeError, match="Failed to check path"):
        await selector.find_worker_with_path(
            workers, worker_id=1 if specified_worker else None, path="/models/foo"
        )


@pytest.mark.asyncio
async def test_worker_path_selector_finishes_pending_probes_before_returning():
    workers = [SimpleNamespace(id=i, name=f"worker-{i}") for i in range(2)]
    started = asyncio.Event()
    finished = asyncio.Event()

    async def probe(worker, path):
        if worker.id == 0:
            await started.wait()
            return FileExistsResponse(exists=True, path=path)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    selector = WorkerSelector(SimpleNamespace(path_exists=probe))
    found = await selector.find_worker_with_path(workers, path="/models/foo")
    assert found is workers[0]
    assert finished.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_evaluation", [False, True])
@pytest.mark.parametrize(
    "outcomes",
    [
        [False, False],
        [False, aiohttp.ClientConnectionError("unavailable")],
        [aiohttp.ClientConnectionError("unavailable"), asyncio.TimeoutError()],
        [False, True],
        [aiohttp.ClientConnectionError("unavailable"), True],
    ],
)
async def test_metadata_check_preserves_missing_unknown_and_accessible_paths(
    outcomes, skip_evaluation
):
    model = make_local_path_model()
    model.env = {"GPUSTACK_SKIP_MODEL_EVALUATION": "1"} if skip_evaluation else {}
    workers = [SimpleNamespace(id=i, name=f"worker-{i}") for i in range(2)]

    async def probe(worker, path):
        result = outcomes[worker.id]
        if isinstance(result, Exception):
            raise result
        return FileExistsResponse(exists=result, path=path)

    with (
        patch("gpustack.scheduler.evaluator.os.path.exists", return_value=False),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
            AsyncMock(side_effect=probe),
        ),
        patch(
            "gpustack.scheduler.evaluator.scheduler.evaluate_pretrained_config",
            AsyncMock(),
        ),
    ):
        if not any(x is True for x in outcomes) and any(
            isinstance(x, Exception) for x in outcomes
        ):
            if skip_evaluation:
                assert await evaluate_model_metadata(
                    SimpleNamespace(), model, workers
                ) == (True, [])
            else:
                with pytest.raises(WorkerPathCheckError, match="could not be checked"):
                    await evaluate_model_metadata(SimpleNamespace(), model, workers)
            return
        valid, messages = await evaluate_model_metadata(
            SimpleNamespace(), model, workers
        )

    if True in outcomes:
        assert valid and messages == []
    else:
        assert not valid and len(messages) == 1
        assert "does not exist" in messages[0]


@pytest.mark.asyncio
async def test_metadata_check_without_workers_does_not_claim_the_path_is_missing():
    with patch("gpustack.scheduler.evaluator.os.path.exists", return_value=False):
        with pytest.raises(WorkerPathCheckError, match="could not be checked"):
            await evaluate_model_metadata(
                SimpleNamespace(), make_local_path_model(), []
            )


@pytest.mark.asyncio
async def test_cancelling_worker_path_selection_finishes_the_probe():
    started = asyncio.Event()
    finished = asyncio.Event()

    async def probe(worker, path):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    selector = WorkerSelector(SimpleNamespace(path_exists=probe))
    task = asyncio.create_task(
        selector.find_worker_with_path(
            [SimpleNamespace(id=1, name="worker-0")], path="/models/foo"
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


@pytest.mark.asyncio
async def test_worker_path_check_failure_is_not_cached_as_model_incompatibility(
    monkeypatch,
):
    model = make_local_path_model()
    workers = [SimpleNamespace(id=1, name="worker-0")]
    probe = AsyncMock(
        side_effect=[
            aiohttp.ClientConnectionError("unavailable"),
            FileExistsResponse(exists=True, path=model.local_path),
        ]
    )

    async def evaluate(*args, **kwargs):
        compatible, messages = await evaluate_model_metadata(
            SimpleNamespace(), model, workers
        )
        return ModelEvaluationResult(
            compatible=compatible, compatibility_messages=messages
        )

    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(evaluator, "make_hashable_key", lambda *a, **kw: "same-input")
    monkeypatch.setattr(
        evaluator, "visible_cache_service", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(evaluator, "evaluate_model", evaluate)
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(evaluator.os.path, "exists", lambda path: False)
    monkeypatch.setattr(evaluator.scheduler, "evaluate_pretrained_config", AsyncMock())
    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
        probe,
    ):
        failed = await evaluator.evaluate_model_with_cache(
            None, None, model, workers, []
        )
        assert failed.error and not failed.compatible
        assert "could not be checked" in failed.error_message
        assert evaluator.evaluate_cache == {}
        recovered = await evaluator.evaluate_model_with_cache(
            None, None, model, workers, []
        )
        cached = await evaluator.evaluate_model_with_cache(
            None, None, model, workers, []
        )

    assert recovered.compatible and not recovered.error
    assert cached is recovered
    assert probe.await_count == 2


@pytest.mark.asyncio
async def test_automatic_placement_checks_local_path_on_each_worker():
    from gpustack.policies.worker_filters.local_path_filter import reuse_path_checks

    model = make_local_path_model()
    model.backend = BackendEnum.VLLM
    workers = [SimpleNamespace(name=name) for name in ("present", "absent")]
    probe = AsyncMock(
        side_effect=[
            FileExistsResponse(exists=found, path=model.local_path)
            for found in (True, False, True, True)
        ]
    )
    with patch.object(evaluator.WorkerFilesystemClient, "path_exists", probe):
        with reuse_path_checks():
            for _ in range(2):
                filters = scheduler.placement_worker_filters(model, None)
                rule = next(f for f in filters if isinstance(f, LocalPathFilter))
                selected, _ = await rule.filter(workers)
                assert selected == workers[:1]
        assert probe.await_count == 2
        assert (await rule.filter(workers))[0] == workers


@pytest.mark.asyncio
async def test_read_local_path_file_probes_in_bounded_batches_with_early_stop():
    """Probing stops after the first successful batch without touching later workers."""
    model = make_local_path_model()
    workers = [SimpleNamespace(id=i, name=f"worker-{i}") for i in range(25)]
    touched = []

    async def fake_read(self, worker, path, *, missing_ok=False):
        touched.append(worker.name)
        if worker.name == "worker-2":
            return {"architectures": ["Qwen3ForCausalLM"]}
        await asyncio.sleep(1)
        return None

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=fake_read,
    ):
        result = await read_local_path_file_from_workers(model, "config.json", workers)

    assert result == {"architectures": ["Qwen3ForCausalLM"]}
    assert len(touched) <= 8
    assert all(int(name.split("-")[1]) < 8 for name in touched)


@pytest.mark.asyncio
async def test_get_local_model_weight_size_advances_batches_until_hit():
    """When batch 1 fails, probing moves to batch 2 and stops before batch 3."""
    from gpustack.policies.utils import get_local_model_weight_size

    workers = [SimpleNamespace(id=i, name=f"worker-{i}") for i in range(25)]
    touched = []

    async def fake_size(self, worker, path):
        touched.append(worker.id)
        if worker.id == 10:
            return 123456
        raise RuntimeError("missing")

    with (
        patch("gpustack.policies.utils.os.path.exists", return_value=False),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.get_model_weight_size",
            new=fake_size,
        ),
    ):
        size = await get_local_model_weight_size("/models/remote", workers=workers)

    assert size == 123456
    assert all(wid < 16 for wid in touched)
    assert 10 in touched


@pytest.mark.asyncio
async def test_probe_workers_sliding_window_does_not_stall_on_hung_hosts():
    """Hung workers in early slots must not block later workers from being probed."""
    import time

    from gpustack.client.worker_filesystem_client import probe_workers_until_first

    workers = [SimpleNamespace(id=i, name=f"worker-{i}") for i in range(40)]
    hung_ids = {0, 8, 16, 24}
    cancelled = []

    async def probe(worker):
        if worker.id in hung_ids:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(worker.id)
                raise
        if worker.id == 35:
            return {"found": True}
        return None

    t0 = time.monotonic()
    result = await probe_workers_until_first(
        workers, probe, lambda r: r is not None, batch_size=8
    )
    elapsed = time.monotonic() - t0

    assert result == {"found": True}
    assert elapsed < 0.5
    assert set(cancelled) == hung_ids


@pytest.mark.asyncio
async def test_probe_workers_tries_ready_workers_before_non_ready():
    """READY workers are probed ahead of NOT_READY workers."""
    from gpustack.client.worker_filesystem_client import probe_workers_until_first
    from gpustack.schemas.workers import WorkerStateEnum

    workers = [
        SimpleNamespace(id=1, name="w-offline", state=WorkerStateEnum.NOT_READY),
        SimpleNamespace(id=2, name="w-ready", state=WorkerStateEnum.READY),
    ]
    order = []

    async def probe(worker):
        order.append(worker.name)
        return {"ok": True} if worker.name == "w-ready" else None

    result = await probe_workers_until_first(
        workers, probe, lambda r: r is not None, batch_size=1
    )

    assert result == {"ok": True}
    assert order == ["w-ready"]


@pytest.mark.asyncio
async def test_read_local_path_file_from_workers_scopes_to_model_cluster():
    """read_local_path_file_from_workers only queries workers in the model's cluster."""
    model = make_local_path_model()
    model.cluster_id = 1
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1)
    foreign_worker = SimpleNamespace(id=2, name="cluster-2-worker", cluster_id=2)

    contacted = []

    async def fake_read_model_config(self, worker, path, *, missing_ok=False):
        contacted.append(worker.cluster_id)
        if worker.cluster_id == 2:
            return {"architectures": ["ForeignSecretArch"]}
        return None

    with patch(
        "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
        new=fake_read_model_config,
    ):
        with pytest.raises(ValueError):
            await read_local_path_file_from_workers(
                model, "config.json", [own_worker, foreign_worker]
            )

    assert contacted == [1]


@pytest.mark.asyncio
async def test_read_local_path_file_filters_cluster_before_local_path_probe():
    """Cluster filtering runs before LocalPathFilter probes worker filesystems."""
    model = make_local_path_model()
    model.cluster_id = 1
    model.gpu_selector = GPUSelector(gpu_ids=["cluster-2-worker:cuda:0"])
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1)
    foreign_worker = SimpleNamespace(id=2, name="cluster-2-worker", cluster_id=2)

    path_probe = AsyncMock(
        return_value=FileExistsResponse(exists=True, path=model.local_path)
    )
    read_config = AsyncMock(return_value={"architectures": ["ForeignSecretArch"]})

    with (
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
            new=path_probe,
        ),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_model_config",
            new=read_config,
        ),
    ):
        with pytest.raises(
            ValueError, match="No workers are available after filtering"
        ):
            await read_local_path_file_from_workers(
                model, "config.json", [own_worker, foreign_worker]
            )

    path_probe.assert_not_awaited()
    read_config.assert_not_awaited()


@pytest.mark.asyncio
async def test_calculate_gguf_claim_scopes_to_model_cluster(monkeypatch):
    """GGUF remote parsing only targets workers belonging to the model's cluster."""
    model = make_local_path_model()
    model.cluster_id = 1
    model.local_path = "/data/private.gguf"
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1, labels={})
    foreign_worker = SimpleNamespace(
        id=2, name="cluster-2-worker", cluster_id=2, labels={}
    )
    parse = AsyncMock(return_value="ok")
    monkeypatch.setattr(calculator, "_try_parse_on_workers", parse)

    result = await calculator.calculate_gguf_model_resource_claim(
        model, workers=[own_worker, foreign_worker]
    )

    assert result == "ok"
    parse.assert_awaited_once()
    assert parse.await_args.args[1] == [own_worker]


@pytest.mark.asyncio
async def test_calculate_gguf_claim_filters_cluster_before_local_path_probe(
    monkeypatch,
):
    """GGUF remote parsing filters by cluster before LocalPathFilter opens a client or probes paths."""
    model = make_local_path_model()
    model.cluster_id = 1
    model.local_path = "/data/private.gguf"
    model.gpu_selector = GPUSelector(gpu_ids=["cluster-2-worker:cuda:0"])
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1, labels={})
    foreign_worker = SimpleNamespace(
        id=2, name="cluster-2-worker", cluster_id=2, labels={}
    )
    parse = AsyncMock(return_value="ok")
    client_cls = Mock(
        side_effect=AssertionError("WorkerFilesystemClient should not open for []")
    )
    monkeypatch.setattr(calculator, "_try_parse_on_workers", parse)
    monkeypatch.setattr(
        "gpustack.policies.worker_filters.local_path_filter.WorkerFilesystemClient",
        client_cls,
    )

    with pytest.raises(ValueError, match="No workers are available after filtering"):
        await calculator.calculate_gguf_model_resource_claim(
            model, workers=[own_worker, foreign_worker]
        )

    client_cls.assert_not_called()
    parse.assert_not_awaited()


@pytest.mark.asyncio
async def test_read_lookup_tensors_scopes_to_model_cluster():
    """Safetensors header reads only probe workers in the model's cluster."""
    from gpustack.policies.lookup_table import _read_lookup_tensors

    model = make_local_path_model()
    model.cluster_id = 1
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1)
    foreign_worker = SimpleNamespace(id=2, name="cluster-2-worker", cluster_id=2)
    contacted = []

    async def fake_read_tensors(self, worker, path, **kwargs):
        contacted.append(worker.cluster_id)
        if worker.cluster_id == 2:
            return {"weight": {"shape": [1]}}
        return None

    with (
        patch("gpustack.policies.lookup_table.os.path.exists", return_value=False),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.read_safetensors_tensors",
            new=fake_read_tensors,
        ),
    ):
        with pytest.raises(FileNotFoundError):
            await _read_lookup_tensors(
                model, "embed", None, [own_worker, foreign_worker]
            )

    assert contacted == [1]

    client_cls = Mock(
        side_effect=AssertionError("WorkerFilesystemClient should not open for []")
    )
    with (
        patch("gpustack.policies.lookup_table.os.path.exists", return_value=False),
        patch("gpustack.policies.lookup_table.WorkerFilesystemClient", client_cls),
    ):
        with pytest.raises(FileNotFoundError):
            await _read_lookup_tensors(model, "embed", None, [foreign_worker])

    client_cls.assert_not_called()


@pytest.mark.asyncio
async def test_evaluate_model_metadata_scopes_local_path_probe_to_model_cluster(config):
    """evaluate_model_metadata only probes LOCAL_PATH on workers in the model's cluster."""
    model = make_local_path_model()
    model.cluster_id = 1
    own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1)
    foreign_worker = SimpleNamespace(id=2, name="cluster-2-worker", cluster_id=2)
    probed = []

    async def fake_path_exists(self, worker, path):
        probed.append(worker.cluster_id)
        return FileExistsResponse(exists=(worker.cluster_id == 2), path=path)

    with (
        patch("gpustack.scheduler.evaluator.os.path.exists", return_value=False),
        patch(
            "gpustack.client.worker_filesystem_client.WorkerFilesystemClient.path_exists",
            new=fake_path_exists,
        ),
    ):
        ok, messages = await evaluate_model_metadata(
            config, model, [own_worker, foreign_worker]
        )

    assert ok is False
    assert probed == [1]
    assert messages


@pytest.mark.asyncio
async def test_scheduler_evaluate_instance_scopes_worker_query_to_cluster(
    monkeypatch,
):
    """Metadata evaluation queries only model.cluster_id and skips querying when cluster_id is None."""
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone
    from gpustack.schemas.models import ModelInstance, ModelInstanceStateEnum

    now = datetime.now(timezone.utc)

    async def run_eval(cluster_id):
        model = make_local_path_model()
        model.id = 1
        model.cluster_id = cluster_id
        instance = ModelInstance(
            id=10,
            name="local-inst-1",
            model_id=1,
            model_name=model.name,
            state=ModelInstanceStateEnum.PENDING,
            created_at=now,
            updated_at=now,
        )

        @asynccontextmanager
        async def fake_session_cm():
            yield SimpleNamespace(in_transaction=lambda: False)

        own_worker = SimpleNamespace(id=1, name="cluster-1-worker", cluster_id=1)
        worker_query = AsyncMock(return_value=[own_worker])
        captured_workers = []

        async def fake_eval(m, *, workers=None, **kwargs):
            captured_workers.append(workers)
            return False

        monkeypatch.setattr(scheduler, "async_session", fake_session_cm)
        monkeypatch.setattr(
            ModelInstance, "one_by_id", AsyncMock(return_value=instance)
        )
        monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
        monkeypatch.setattr(
            scheduler, "load_model_backend_families", AsyncMock(return_value={})
        )
        monkeypatch.setattr(
            scheduler,
            "ModelInstanceService",
            lambda _s: SimpleNamespace(update=AsyncMock()),
        )
        monkeypatch.setattr(scheduler.Worker, "all_by_fields", worker_query)
        monkeypatch.setattr(
            scheduler,
            "prioritize_workers_with_model_files",
            AsyncMock(side_effect=lambda _s, _m, ws: ws),
        )
        monkeypatch.setattr(scheduler, "is_gguf_model", lambda _m: False)
        monkeypatch.setattr(scheduler, "evaluate_pretrained_config", fake_eval)
        monkeypatch.setattr(scheduler, "_record_pd_connector_variant", lambda *a: False)
        monkeypatch.setattr(
            scheduler, "_claim_forming_group_siblings", AsyncMock(return_value=False)
        )

        sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
        sched._config = SimpleNamespace()
        sched._queue = SimpleNamespace(put=AsyncMock())

        await sched._evaluate_instance(instance)
        return worker_query, captured_workers, own_worker

    unscoped_query, unscoped_workers, _ = await run_eval(None)
    unscoped_query.assert_not_awaited()
    assert unscoped_workers == [[]]

    scoped_query, scoped_workers, own_worker = await run_eval(1)
    scoped_query.assert_awaited_once()
    assert scoped_query.await_args.kwargs["fields"] == {"cluster_id": 1}
    assert scoped_workers == [[own_worker]]
