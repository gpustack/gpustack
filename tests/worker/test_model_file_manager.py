import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from filelock import Timeout

from gpustack.schemas.model_files import ModelFile, ModelFileStateEnum
from gpustack.schemas.models import SourceEnum
from gpustack.worker import model_file_manager


@pytest.mark.asyncio
async def test_model_file_watch_opts_in_to_tokenizer_only_rows(monkeypatch):
    watch = AsyncMock(side_effect=asyncio.CancelledError)
    clientset = SimpleNamespace(model_files=SimpleNamespace(awatch=watch))
    manager = model_file_manager.ModelFileManager(1, clientset, MagicMock())
    monkeypatch.setattr(manager, "_prerun", lambda: None)

    await manager.watch_model_files()

    watch.assert_awaited_once_with(
        callback=manager._handle_model_file_event,
        params={"worker_id": 1, "include_tokenizer_only": True},
    )


@pytest.fixture
def lora_task():
    task = object.__new__(model_file_manager.ModelFileDownloadTask)
    task._model_file = ModelFile(
        id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/adapter",
        base_model="Qwen/Qwen3-8B",
    )
    task._update_model_file = MagicMock()
    task._write_to_instance_download_logs = MagicMock()
    return task


@pytest.mark.parametrize(
    "adapter_config",
    [
        {"base_model_name_or_path": "/training/models/base"},
        {"base_model_name": "other/model"},
        {"base_model_name_or_path": None, "base_model_name": "other/model"},
        {"base_model_name_or_path": None},
        {},
    ],
)
def test_lora_resolution_accepts_base_metadata(lora_task, tmp_path, adapter_config):
    (tmp_path / "adapter_config.json").write_text(json.dumps(adapter_config))

    assert lora_task._resolve_lora_state([str(tmp_path)]) == {
        "is_lora": True,
        "base_model": "Qwen/Qwen3-8B",
    }
    assert lora_task._model_file.is_lora is True
    lora_task._update_model_file.assert_not_called()


@pytest.mark.parametrize(
    "adapter_config,expected",
    [
        ({"base_model_name_or_path": "org/base"}, "org/base"),
        ({"base_model_name_or_path": None, "base_model_name": "org/base"}, "org/base"),
        ({"base_model_name_or_path": "", "base_model_name": "org/base"}, "org/base"),
        ({"base_model_name_or_path": None}, None),
    ],
)
def test_lora_resolution_backfills_empty_base(
    lora_task, tmp_path, adapter_config, expected
):
    lora_task._model_file.base_model = None
    (tmp_path / "adapter_config.json").write_text(json.dumps(adapter_config))

    assert lora_task._resolve_lora_state([str(tmp_path)]) == {
        "is_lora": True,
        "base_model": expected,
    }
    assert lora_task._model_file.base_model == expected
    lora_task._update_model_file.assert_not_called()


@pytest.mark.parametrize("contents", ["{", "[]"])
def test_lora_resolution_rejects_invalid_config(lora_task, tmp_path, contents):
    (tmp_path / "adapter_config.json").write_text(contents)

    assert lora_task._resolve_lora_state([str(tmp_path)]) is None

    lora_task._update_model_file.assert_called_once()
    update = lora_task._update_model_file.call_args
    assert update.args == (1,)
    assert update.kwargs["state"] == ModelFileStateEnum.ERROR
    assert "adapter_config.json" in update.kwargs["state_message"]


@pytest.mark.parametrize("user_hint", [False, True])
def test_lora_resolution_without_adapter_config(lora_task, tmp_path, user_hint):
    lora_task._model_file.is_lora = user_hint

    result = lora_task._resolve_lora_state([str(tmp_path)])

    assert result == (
        {"is_lora": True, "base_model": "Qwen/Qwen3-8B"} if user_hint else {}
    )
    assert lora_task._model_file.is_lora is user_hint
    lora_task._update_model_file.assert_not_called()


def test_download_children_use_spawn_context(monkeypatch):
    """The pool workers and the shared Manager both start from the spawn
    context so no download-related child inherits the worker's pooled
    sockets: a forked child keeps half-closed fds alive even after the
    parent closes its own copies."""
    manager = model_file_manager.ModelFileManager(1, MagicMock(), MagicMock())
    pool_factory = MagicMock()
    manager_factory = MagicMock()
    spawn = model_file_manager.get_context("spawn")
    monkeypatch.setattr(model_file_manager, "ProcessPoolExecutor", pool_factory)
    monkeypatch.setattr(model_file_manager, "SyncManager", manager_factory)

    manager._prerun()

    manager_factory.assert_called_once_with(ctx=spawn)
    assert pool_factory.call_args.kwargs["mp_context"] is spawn


def _bare_download_task(**attrs):
    task = object.__new__(model_file_manager.ModelFileDownloadTask)
    task._model_file = ModelFile(
        id=1,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
    )
    task._write_to_instance_download_logs = MagicMock()
    task._update_model_file = MagicMock()
    task.prerun = MagicMock()
    for name, value in attrs.items():
        setattr(task, name, value)
    return task


@pytest.mark.parametrize("outcome", ["success", "error", "cancelled", "timeout"])
def test_download_task_closes_clientsets_on_every_exit_path(outcome, tmp_path):
    """Whatever way a download task ends, its ClientSets are closed so their
    pooled connections do not linger in CLOSE-WAIT until process exit."""

    def download():
        if outcome == "error":
            raise RuntimeError("download failed")
        if outcome == "cancelled":
            raise asyncio.CancelledError()
        if outcome == "timeout":
            raise Timeout("lock busy")

    task = _bare_download_task(
        _config=SimpleNamespace(cache_dir=str(tmp_path)),
        _download_model_file=download,
    )
    task._clientset = MagicMock()
    task._progress_clientset = MagicMock()

    task.run()

    task._clientset.http_client.close.assert_called_once()
    task._progress_clientset.http_client.close.assert_called_once()
    if outcome == "error":
        task._update_model_file.assert_called_once()
    else:
        task._update_model_file.assert_not_called()


def test_download_task_teardown_survives_close_failure(caplog):
    """A failing close must not mask the task's own outcome."""
    task = _bare_download_task()
    task._clientset = MagicMock()
    task._clientset.http_client.close.side_effect = RuntimeError("close failed")

    task._close_clientsets()

    task._clientset.http_client.close.assert_called_once()
    assert "close failed" in caplog.text


def test_download_task_teardown_tolerates_missing_clientsets():
    """prerun() may fail before any ClientSet is constructed."""
    task = _bare_download_task()

    task._close_clientsets()


@pytest.mark.asyncio
@pytest.mark.parametrize('blocked_operation', ['glob', 'delete', 'log_cleanup'])
async def test_model_file_deletion_keeps_event_loop_responsive(
    monkeypatch, tmp_path, config, blocked_operation
):
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    weights = model_dir / 'weights.safetensors'
    weights.write_bytes(b'weights')
    model_config = model_dir / 'config.json'
    model_config.write_text('{}')
    log_dir = tmp_path / 'logs'
    (log_dir / 'serve').mkdir(parents=True)
    download_log = log_dir / 'serve' / 'model_file_1.download.log'
    download_log.write_text('download complete')
    manager_config = config.model_copy(
        update={'cache_dir': str(tmp_path), 'log_dir': str(log_dir)}
    )
    clientset = MagicMock()
    manager = model_file_manager.ModelFileManager(1, clientset, manager_config)
    model_file = ModelFile(
        id=1,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/model',
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[
            (
                str(model_dir / '*.safetensors')
                if blocked_operation == 'glob'
                else str(model_dir)
            )
        ],
    )
    target, name = {
        'glob': (model_file_manager.glob, 'glob'),
        'delete': (model_file_manager, 'delete_path'),
        'log_cleanup': (model_file_manager, '_cleanup_download_log'),
    }[blocked_operation]
    original = getattr(target, name)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    responsive = []

    def slow_operation(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        responsive.append(release.wait(2))
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, slow_operation)
    deletion = asyncio.create_task(manager._handle_deletion(model_file))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        release.set()
        await asyncio.wait_for(deletion, timeout=5)

    assert responsive and all(responsive)
    assert not weights.exists()
    assert not download_log.exists()
    if blocked_operation == 'glob':
        assert model_config.exists()
    else:
        assert not model_dir.exists()
    clientset.model_files.update.assert_not_called()


@pytest.mark.parametrize('cpus, expected_workers', [(2, 2), (8, 5)])
def test_prerun_names_manager_and_download_processes(
    monkeypatch, config, cpus, expected_workers
):
    import setproctitle

    sync_manager = MagicMock()
    manager_factory = MagicMock(return_value=sync_manager)
    pool_factory = MagicMock()
    monkeypatch.setattr(model_file_manager, 'SyncManager', manager_factory)
    monkeypatch.setattr(model_file_manager, 'ProcessPoolExecutor', pool_factory)
    monkeypatch.setattr(model_file_manager, 'cpu_count', lambda: cpus)
    manager = model_file_manager.ModelFileManager(1, MagicMock(), config)

    manager._prerun()

    manager_factory.assert_called_once_with(ctx=model_file_manager.get_context("spawn"))
    assert manager._mp_manager is sync_manager
    sync_manager.start.assert_called_once_with(
        initializer=setproctitle.setproctitle,
        initargs=('gpustack_model_file_manager',),
    )
    pool_factory.assert_called_once_with(
        max_workers=expected_workers,
        mp_context=model_file_manager.get_context("spawn"),
        initializer=setproctitle.setproctitle,
        initargs=('gpustack_model_file_download',),
    )
    assert manager._download_pool is pool_factory.return_value


def test_tokenizer_model_file_uses_its_small_download_task(monkeypatch, tmp_path):
    from gpustack.schemas.model_files import TOKENIZER_ONLY_SOURCE_INDEX_PREFIX

    model_file = ModelFile(
        id=4,
        worker_id=2,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='example/model',
        source_index=TOKENIZER_ONLY_SOURCE_INDEX_PREFIX + 'a' * 64,
    )
    config = SimpleNamespace(cache_dir=str(tmp_path), huggingface_token='token')
    task = model_file_manager.ModelFileDownloadTask(
        model_file, config, threading.Event()
    )
    task._update_model_file = MagicMock()
    path = tmp_path / '_tokenizers' / f"{'a' * 64}-{model_file.id}"
    fetch = MagicMock(return_value=(path, 25))
    monkeypatch.setattr(model_file_manager.downloaders, 'download_tokenizer', fetch)

    task._download_model_file()

    fetch.assert_called_once_with(
        model_file, str(tmp_path), 'token', task._check_cancelled
    )
    task._update_model_file.assert_called_once_with(
        model_file.id,
        state=ModelFileStateEnum.READY,
        download_progress=100,
        resolved_paths=[str(path)],
        size=25,
    )
    assert task._download_completed is True


def test_cancelled_tokenizer_download_is_not_reported_ready(monkeypatch, tmp_path):
    from gpustack.schemas.model_files import TOKENIZER_ONLY_SOURCE_INDEX_PREFIX

    model_file = ModelFile(
        id=4,
        worker_id=2,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='example/model',
        source_index=TOKENIZER_ONLY_SOURCE_INDEX_PREFIX + 'a' * 64,
    )
    cancel = threading.Event()
    config = SimpleNamespace(cache_dir=str(tmp_path), huggingface_token=None)
    task = model_file_manager.ModelFileDownloadTask(model_file, config, cancel)
    task._update_model_file = MagicMock()

    def fetch(*_args):
        cancel.set()
        return tmp_path / '_tokenizers' / 'key', 25

    monkeypatch.setattr(model_file_manager.downloaders, 'download_tokenizer', fetch)

    with pytest.raises(asyncio.CancelledError):
        task._download_model_file()

    task._update_model_file.assert_not_called()
    assert task._download_completed is False


@pytest.mark.asyncio
async def test_delete_tokenizer_record_only_removes_its_cache(tmp_path):
    from gpustack.schemas.model_files import TOKENIZER_ONLY_SOURCE_INDEX_PREFIX

    unrelated = tmp_path / 'model.safetensors'
    unrelated.write_bytes(b'model')
    cache = tmp_path / '_tokenizers'
    cache.mkdir()
    file = ModelFile(
        id=4,
        worker_id=2,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='example/model',
        source_index=TOKENIZER_ONLY_SOURCE_INDEX_PREFIX + 'a' * 64,
        resolved_paths=[str(unrelated)],
        cleanup_on_delete=True,
    )
    path = cache / f"{'a' * 64}-{file.id}"
    path.symlink_to(unrelated)
    replacement = cache / f"{'a' * 64}-{file.id + 1}"
    replacement.mkdir()
    config = SimpleNamespace(cache_dir=str(tmp_path), log_dir=str(tmp_path))
    manager = model_file_manager.ModelFileManager(2, MagicMock(), config)

    await manager._handle_deletion(file)

    assert not path.is_symlink()
    assert replacement.is_dir()
    assert unrelated.read_bytes() == b'model'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'partial_name',
    [
        'model-q4.gguf.incomplete',
        'model-q4.gguf.parallel_tmp',
        'model-q4.gguf_0_167772159',
    ],
)
async def test_delete_modelscope_file_removes_partial_download(
    tmp_path, config, partial_name
):
    model_dir = tmp_path / 'm[1]'
    partial = model_dir / partial_name
    model_dir.mkdir()
    partial.write_bytes(b'partial')
    others = [
        model_dir / 'model-q8.gguf',
        model_dir / 'model-q8.gguf.incomplete',
        model_dir / 'model-q4.gguf_v2_0_99',
        model_dir / 'model-q4.gguf_1_2' / 'config.json',
        tmp_path / 'm1' / 'model-q4.gguf.incomplete',
    ]
    for other in others:
        other.parent.mkdir(exist_ok=True)
        other.write_bytes(b'other')
    manager_config = config.model_copy(update={'cache_dir': str(tmp_path)})
    manager = model_file_manager.ModelFileManager(1, MagicMock(), manager_config)

    await manager._handle_deletion(
        ModelFile(
            id=1,
            worker_id=1,
            source=SourceEnum.MODEL_SCOPE,
            model_scope_model_id='test/model',
            model_scope_file_path='*q4*.gguf',
            state=ModelFileStateEnum.DOWNLOADING,
            cleanup_on_delete=True,
            resolved_paths=[str(model_dir / 'model-q4.gguf')],
        )
    )

    assert not partial.exists()
    assert all(other.exists() for other in others)


@pytest.mark.asyncio
async def test_handle_deletion_never_deletes_local_path_files(tmp_path, config):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    outside_file = tmp_path / 'external.gguf'
    outside_file.write_bytes(b'external')
    in_cache_file = cache_dir / 'local.gguf'
    in_cache_file.write_bytes(b'in-cache')
    log_dir = tmp_path / 'logs'
    (log_dir / 'serve').mkdir(parents=True)
    download_log = log_dir / 'serve' / 'model_file_7.download.log'
    download_log.write_text('log')

    manager_config = config.model_copy(
        update={'cache_dir': str(cache_dir), 'log_dir': str(log_dir)}
    )
    manager = model_file_manager.ModelFileManager(1, MagicMock(), manager_config)
    model_file = ModelFile(
        id=7,
        worker_id=1,
        source=SourceEnum.LOCAL_PATH,
        local_path=str(outside_file),
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[str(outside_file), str(in_cache_file)],
    )

    await manager._handle_deletion(model_file)

    assert outside_file.exists()
    assert in_cache_file.exists()
    assert not download_log.exists()


@pytest.mark.asyncio
async def test_handle_deletion_confines_cleanup_to_cache_dir(tmp_path, config):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    outside_dir = tmp_path / 'outside'
    outside_dir.mkdir()
    outside_file = outside_dir / 'canary.txt'
    outside_file.write_text('keep')
    outside_glob_file = outside_dir / 'other.bin'
    outside_glob_file.write_text('keep')

    in_cache_dir = cache_dir / 'huggingface' / 'repo'
    in_cache_dir.mkdir(parents=True)
    in_cache_blob = cache_dir / 'huggingface' / 'blob.bin'
    in_cache_blob.write_bytes(b'blob')
    in_cache_link = in_cache_dir / 'weights.bin'
    in_cache_link.symlink_to(in_cache_blob)
    escaping_link = in_cache_dir / 'escape.bin'
    escaping_link.symlink_to(outside_file)

    log_dir = tmp_path / 'logs'
    (log_dir / 'serve').mkdir(parents=True)
    manager_config = config.model_copy(
        update={'cache_dir': str(cache_dir), 'log_dir': str(log_dir)}
    )
    manager = model_file_manager.ModelFileManager(1, MagicMock(), manager_config)
    model_file = ModelFile(
        id=8,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/model',
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[
            str(outside_file),
            str(outside_dir / '*'),
            str(cache_dir),
            str(cache_dir / '..' / 'outside' / 'canary.txt'),
            str(in_cache_dir),
        ],
    )

    await manager._handle_deletion(model_file)

    assert outside_file.exists()
    assert outside_glob_file.exists()
    assert cache_dir.exists()
    assert not in_cache_dir.exists()
    assert not in_cache_blob.exists()


@pytest.mark.asyncio
async def test_handle_deletion_skips_custom_local_dir(tmp_path, config):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    custom_dir = tmp_path / 'custom_models'
    custom_dir.mkdir()
    weights = custom_dir / 'model.gguf'
    weights.write_bytes(b'weights')
    log_dir = tmp_path / 'logs'
    (log_dir / 'serve').mkdir(parents=True)

    manager_config = config.model_copy(
        update={'cache_dir': str(cache_dir), 'log_dir': str(log_dir)}
    )
    manager = model_file_manager.ModelFileManager(1, MagicMock(), manager_config)
    model_file = ModelFile(
        id=9,
        worker_id=1,
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id='test/model',
        local_dir=str(custom_dir),
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[str(custom_dir)],
    )

    await manager._handle_deletion(model_file)

    assert weights.exists()


@pytest.mark.asyncio
async def test_handle_deletion_supports_symlinked_source_cache_subdir(tmp_path, config):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    volume_hf = tmp_path / 'nvme_hf'
    volume_hf.mkdir()
    hf_link = cache_dir / 'huggingface'
    hf_link.symlink_to(volume_hf)

    repo_dir = volume_hf / 'models--test--model'
    repo_dir.mkdir()
    weights = repo_dir / 'model.safetensors'
    weights.write_bytes(b'weights')
    outside_file = tmp_path / 'outside.txt'
    outside_file.write_text('keep')
    escaping_link = repo_dir / 'escape.txt'
    escaping_link.symlink_to(outside_file)

    log_dir = tmp_path / 'logs'
    (log_dir / 'serve').mkdir(parents=True)
    manager_config = config.model_copy(
        update={'cache_dir': str(cache_dir), 'log_dir': str(log_dir)}
    )
    manager = model_file_manager.ModelFileManager(1, MagicMock(), manager_config)
    model_file = ModelFile(
        id=10,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/model',
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[str(hf_link / 'models--test--model')],
    )

    await manager._handle_deletion(model_file)

    assert hf_link.is_symlink()
    assert volume_hf.exists()
    assert not repo_dir.exists()
    assert outside_file.exists()


def test_glob_base_within_dir_edge_cases(tmp_path, monkeypatch):
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    monkeypatch.chdir(outside)

    assert model_file_manager._glob_base_within_dir(
        str(cache_dir / 'huggingface' / '*.gguf'), str(cache_dir)
    )
    assert not model_file_manager._glob_base_within_dir('relative/*', str(cache_dir))
    assert not model_file_manager._glob_base_within_dir(
        str(outside / '*'), str(cache_dir)
    )
    assert not model_file_manager._glob_base_within_dir(
        str(cache_dir / '..' / 'outside' / '*'), str(cache_dir)
    )
    assert not model_file_manager._glob_base_within_dir(
        str(cache_dir) + '*', str(cache_dir)
    )
    assert not model_file_manager._glob_base_within_dir('', str(cache_dir))
    assert not model_file_manager._glob_base_within_dir(
        f'{cache_dir}/\x00*', str(cache_dir)
    )


@pytest.mark.asyncio
async def test_delete_model_file_error_updates_status_off_event_loop(
    monkeypatch, tmp_path, config
):
    """A deletion error reports ERROR through a worker thread without blocking
    the event loop or awaiting a synchronous None return value."""
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    (model_dir / 'weights.safetensors').write_bytes(b'weights')
    manager_config = config.model_copy(
        update={'cache_dir': str(tmp_path), 'log_dir': str(tmp_path / 'logs')}
    )
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    responsive = []

    existing = ModelFile(
        id=11,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/model',
        state=ModelFileStateEnum.READY,
        cleanup_on_delete=True,
        resolved_paths=[str(model_dir)],
    )

    def blocking_get(id):
        loop.call_soon_threadsafe(entered.set)
        responsive.append(release.wait(2))
        return existing

    update = MagicMock()
    clientset = SimpleNamespace(
        model_files=SimpleNamespace(get=blocking_get, update=update)
    )
    manager = model_file_manager.ModelFileManager(1, clientset, manager_config)
    monkeypatch.setattr(
        model_file_manager,
        'delete_path',
        MagicMock(side_effect=PermissionError('read-only filesystem')),
    )

    task = asyncio.create_task(manager._delete_model_file(existing))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=5)

    assert responsive == [True]
    update.assert_called_once()
    assert update.call_args.kwargs['id'] == 11
    updated_payload = update.call_args.kwargs['model_update']
    assert updated_payload.state == ModelFileStateEnum.ERROR
    assert 'Deletion failed: read-only filesystem' in updated_payload.state_message


@pytest.mark.asyncio
async def test_broken_download_pool_reports_error_and_recreates_pool(
    monkeypatch, config
):
    """A crashed download pool marks the failed download ERROR without raising
    TypeError and replaces the executor so subsequent downloads succeed."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    existing = ModelFile(
        id=21,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/broken-first',
        state=ModelFileStateEnum.DOWNLOADING,
    )
    second = ModelFile(
        id=22,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/recovered-second',
        state=ModelFileStateEnum.DOWNLOADING,
    )

    updates = []

    def record_update(id, model_update):
        updates.append((id, model_update.state, model_update.state_message))

    clientset = SimpleNamespace(
        model_files=SimpleNamespace(
            get=lambda id: existing if id == 21 else second,
            update=record_update,
        )
    )
    manager = model_file_manager.ModelFileManager(1, clientset, config)

    broken_future = Future()
    broken_future.set_exception(
        BrokenProcessPool('A process in the process pool was terminated abruptly')
    )
    ok_future = Future()
    ok_future.set_result(None)

    first_pool = MagicMock()
    first_pool.submit.side_effect = [
        broken_future,
        BrokenProcessPool('A child process terminated abruptly'),
    ]
    second_pool = MagicMock()
    second_pool.submit.return_value = ok_future
    third_pool = MagicMock()
    third_pool.submit.return_value = ok_future

    created_pools = [first_pool, second_pool, third_pool]
    pool_factory = MagicMock(side_effect=lambda **kwargs: created_pools.pop(0))
    sync_manager = MagicMock()
    sync_manager.Event.return_value = MagicMock()
    monkeypatch.setattr(model_file_manager, 'ProcessPoolExecutor', pool_factory)
    monkeypatch.setattr(
        model_file_manager, 'SyncManager', MagicMock(return_value=sync_manager)
    )

    created_tasks = []
    real_create_task = asyncio.create_task

    def track_task(coro):
        t = real_create_task(coro)
        created_tasks.append(t)
        return t

    monkeypatch.setattr(model_file_manager.asyncio, 'create_task', track_task)

    manager._prerun()
    assert manager._download_pool is first_pool

    # Case 1: in-flight future fails with BrokenProcessPool.
    manager._create_download_task(existing)
    await asyncio.gather(*created_tasks)
    created_tasks.clear()

    assert updates == [
        (
            21,
            ModelFileStateEnum.ERROR,
            'A process in the process pool was terminated abruptly',
        )
    ]
    first_pool.shutdown.assert_called_once()
    assert manager._download_pool is second_pool

    # Case 2: submit() itself raises BrokenProcessPool before returning a future.
    second_pool.submit.side_effect = BrokenProcessPool('pool broke before submit')
    manager._create_download_task(second)
    await asyncio.gather(*created_tasks)

    second_pool.shutdown.assert_called_once()
    assert manager._download_pool is third_pool
    third_pool.submit.assert_called_once()
    assert len(updates) == 1


@pytest.mark.asyncio
async def test_broken_sync_manager_and_submit_failure_handled_safely(
    monkeypatch, config
):
    """Broken SyncManager shuts down before recreation, and unrecoverable submit
    errors mark the model file ERROR without escaping _create_download_task."""
    from concurrent.futures import Future

    first_file = ModelFile(
        id=31,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/broken-manager',
        state=ModelFileStateEnum.DOWNLOADING,
    )
    second_file = ModelFile(
        id=32,
        worker_id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='test/unrecoverable-submit',
        state=ModelFileStateEnum.DOWNLOADING,
    )

    updates = []

    def record_update(id, model_update):
        updates.append((id, model_update.state, model_update.state_message))

    clientset = SimpleNamespace(
        model_files=SimpleNamespace(
            get=lambda id: first_file if id == 31 else second_file,
            update=record_update,
        )
    )
    manager = model_file_manager.ModelFileManager(1, clientset, config)

    ok_future = Future()
    ok_future.set_result(None)

    first_sync_manager = MagicMock()
    first_sync_manager.Event.side_effect = EOFError('manager pipe closed')
    second_sync_manager = MagicMock()
    second_sync_manager.Event.return_value = MagicMock()
    sync_managers = [first_sync_manager, second_sync_manager]

    first_pool = MagicMock()
    first_pool.submit.return_value = ok_future
    second_pool = MagicMock()
    second_pool.submit.side_effect = RuntimeError('pool shut down permanently')
    pools = [first_pool, second_pool]

    monkeypatch.setattr(
        model_file_manager,
        'SyncManager',
        MagicMock(side_effect=lambda **kwargs: sync_managers.pop(0)),
    )
    monkeypatch.setattr(
        model_file_manager,
        'ProcessPoolExecutor',
        MagicMock(side_effect=lambda **kwargs: pools.pop(0)),
    )

    manager._prerun()

    # Broken SyncManager shuts down the old instance and recreates a working one.
    manager._create_download_task(first_file)
    await asyncio.gather(*list(manager._background_tasks))
    first_sync_manager.shutdown.assert_called_once()
    assert manager._mp_manager is second_sync_manager
    assert updates == []

    # RuntimeError on submit recreates the pool, and if the retry also fails,
    # marks the model file ERROR instead of propagating out of _create_download_task.
    first_pool.submit.side_effect = RuntimeError('cannot schedule new futures')
    manager._create_download_task(second_file)
    await asyncio.gather(*list(manager._background_tasks))

    first_pool.shutdown.assert_called_once()
    assert updates == [
        (32, ModelFileStateEnum.ERROR, 'pool shut down permanently'),
    ]


@pytest.mark.asyncio
async def test_one_pool_break_replaces_the_pool_once(monkeypatch, config):
    """All downloads in flight fail when their pool breaks. Only the first
    replaces it, so a download already running on the new pool is left alone."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    def model_file(id):
        return ModelFile(
            id=id,
            worker_id=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id=f'test/file-{id}',
            state=ModelFileStateEnum.DOWNLOADING,
        )

    pools = []

    def create_pool(**kwargs):
        pool = MagicMock()
        pool.futures = []

        def submit(_):
            pool.futures.append(Future())
            return pool.futures[-1]

        pool.submit.side_effect = submit
        pools.append(pool)
        return pool

    monkeypatch.setattr(model_file_manager, 'ProcessPoolExecutor', create_pool)
    monkeypatch.setattr(model_file_manager, 'SyncManager', MagicMock())
    update = MagicMock()
    clientset = SimpleNamespace(
        model_files=SimpleNamespace(get=model_file, update=update)
    )
    manager = model_file_manager.ModelFileManager(1, clientset, config)
    manager._prerun()

    for id in (41, 42, 43):
        manager._create_download_task(model_file(id))
    in_flight = list(manager._background_tasks)
    await asyncio.sleep(0)
    for future in pools[0].futures:
        future.set_exception(BrokenProcessPool('terminated abruptly'))
    await asyncio.wait_for(asyncio.gather(*in_flight), timeout=5)

    assert len(pools) == 2
    assert manager._download_pool is pools[1]
    pools[0].shutdown.assert_called_once()
    pools[1].shutdown.assert_not_called()
    assert sorted(call.kwargs['id'] for call in update.call_args_list) == [41, 42, 43]
