"""Route behavior for paged worker serving logs."""

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.api.exceptions import BadRequestException, NotFoundException
from gpustack.routes.model_instances import _exact_length_chunks
from gpustack.routes.worker.logs import (
    get_serve_log_options,
    get_serve_logs,
    merged_log_generator,
)
from gpustack.worker import logs as worker_logs
from gpustack.worker.logs import LogOptions
from gpustack.worker.log_sources import (
    ContainerLogSource,
    main_log_path,
    container_log_path,
    sidecar_container_log_path,
)

MODULE = "gpustack.routes.worker.logs"


@pytest.mark.asyncio
@pytest.mark.parametrize('paged', [False, True])
async def test_explicit_round_does_not_fall_back_to_follower_local_latest(
    tmp_path, paged
):
    directory = tmp_path / 'serve'
    main = main_log_path(directory, 'model', 7, 7)
    main.parent.mkdir(parents=True)
    main.write_text('old startup\n')
    container_log_path(directory, 'model', 7, 7).write_text('old engine\n')
    options = LogOptions(offset=0 if paged else None)
    with pytest.raises(NotFoundException) as error:
        await get_serve_logs(
            _request(tmp_path),
            7,
            options,
            current_restart_count=8,
            container_name=None,
            model_file_id=None,
        )
    assert error.value.details == {"code": "logs_not_ready"}
    options.previous = True
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        options,
        current_restart_count=8,
        container_name=None,
        model_file_id=None,
    )
    body = b''.join(
        [
            chunk if isinstance(chunk, bytes) else chunk.encode()
            async for chunk in response.body_iterator
        ]
    )
    assert b'old startup' in body
    assert b'old engine' in body


@pytest.mark.asyncio
@pytest.mark.parametrize('paged', [False, True])
@pytest.mark.parametrize('container', [None, 'default'])
async def test_explicit_round_keeps_download_logs_before_preparation_exists(
    tmp_path, paged, container
):
    directory = tmp_path / 'serve'
    directory.mkdir()
    (directory / 'model_file_9.download.log').write_text('preparing model\n')
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(offset=0 if paged else None),
        current_restart_count=8,
        container_name=container,
        model_file_id=9,
    )
    body = b''.join(
        [
            chunk if isinstance(chunk, bytes) else chunk.encode()
            async for chunk in response.body_iterator
        ]
    )
    assert b'preparing model' in body


@pytest.mark.asyncio
@pytest.mark.parametrize('paged', [False, True])
@pytest.mark.parametrize('previous', [False, True])
@pytest.mark.parametrize(
    'existing,requested',
    [
        ('router', None),
        ('router', 'default'),
        ('main', 'ray-head'),
        ('router', 'ray-head'),
    ],
)
async def test_explicit_round_requires_the_requested_stream(
    tmp_path, paged, previous, existing, requested
):
    directory = tmp_path / 'serve'
    path = (
        main_log_path(directory, 'model', 7, 8 - int(previous))
        if existing == 'main'
        else sidecar_container_log_path(
            directory, 'model', 7, existing, 8 - int(previous)
        )
    )
    path.parent.mkdir(parents=True)
    path.write_text('unrelated output\n')
    (directory / 'model_file_9.download.log').write_text('download output\n')

    with pytest.raises(NotFoundException) as error:
        await get_serve_logs(
            _request(tmp_path),
            7,
            LogOptions(offset=0 if paged else None, previous=previous),
            current_restart_count=8,
            container_name=requested,
            model_file_id=9 if requested == 'ray-head' else None,
        )
    assert error.value.details == {
        "code": "historical_logs_unavailable" if previous else "logs_not_ready"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize('paged', [False, True])
@pytest.mark.parametrize('previous', [False, True])
async def test_explicit_round_streams_only_the_requested_sidecar(
    tmp_path, paged, previous
):
    directory = tmp_path / 'serve'
    restart = 8 - int(previous)
    main = main_log_path(directory, 'model', 7, restart)
    main.parent.mkdir(parents=True)
    main.write_text('startup output\n')
    (directory / 'model_file_9.download.log').write_text('download output\n')
    sidecar_container_log_path(directory, 'model', 7, 'ray-head', restart).write_text(
        'ray output\n'
    )
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(offset=0 if paged else None, previous=previous),
        current_restart_count=8,
        container_name='ray-head',
        model_file_id=9,
    )
    body = b''.join(
        [
            chunk if isinstance(chunk, bytes) else chunk.encode()
            async for chunk in response.body_iterator
        ]
    )
    assert body == b'ray output\n'


def _request(log_dir):
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(config=SimpleNamespace(log_dir=log_dir))
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("available", ["download", "container", "main", "shard"])
async def test_follow_starts_from_available_current_output(tmp_path, available):
    directory = tmp_path / "serve"
    main = main_log_path(directory, "model", 7, 0)
    main.parent.mkdir(parents=True)
    if available != "download":
        main.touch()
    path = {
        "download": directory / "model_file_9.download.log",
        "container": main.with_name("container.log"),
        "main": main,
        "shard": main.with_name("main.log.1"),
    }[available]
    path.write_text("ready\n")
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(follow=True),
        current_restart_count=0,
        restart_count=0,
        model_file_id=9,
        check_log_readiness=True,
    )
    stream = response.body_iterator
    try:
        assert await asyncio.wait_for(anext(stream), 2) == "ready\n"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["main", "download"])
async def test_follow_adds_late_preparation_file_before_container(tmp_path, first):
    directory = tmp_path / "serve"
    main = main_log_path(directory, "model", 7, 1)
    download = directory / "model_file_9.download.log"
    main.parent.mkdir(parents=True)
    startup = "Preparing model files\n"
    progress = "\x1b[1;1H\x1b[2K10%\r"
    early, late = (main, startup), (download, progress)
    if first == "download":
        early, late = late, early
    early[0].write_text(early[1])
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(tail=-1, follow=True),
        current_restart_count=1,
        restart_count=1,
        model_file_id=9,
        check_log_readiness=True,
    )
    stream = response.body_iterator
    try:
        assert await asyncio.wait_for(anext(stream), 2) == early[1]
        other = main_log_path(directory, "model", 7, 2)
        other.parent.mkdir()
        other.write_text("different startup\n")
        other.with_name("container.log").write_text("different container\n")
        late[0].write_text(late[1])
        assert await asyncio.wait_for(anext(stream), 3) == late[1]
        with download.open("a") as output:
            output.write("\x1b[1;1H\x1b[2K100%\r")
        assert await asyncio.wait_for(anext(stream), 2) == "\x1b[1;1H\x1b[2K100%\r"
        main.with_name("container.log").write_text("engine ready\n")
        assert await asyncio.wait_for(anext(stream), 3) == "engine ready\n"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [-1, 1])
async def test_container_handoff_drains_unread_preparation_once(
    tmp_path, monkeypatch, tail
):
    directory = tmp_path / "serve"
    main = main_log_path(directory, "model", 7, 1)
    main.parent.mkdir(parents=True)
    download = directory / "model_file_9.download.log"
    main.write_bytes(b"starting\n")
    download.write_bytes(b"\x1b[1;1H10%\r")
    container = main.with_name("container.log")
    final_main = "准备完成\n".encode()
    final_download = b"\x1b[1;1H\x1b[2K100%\r"
    following = set()
    follow_file = worker_logs.follow_file

    async def paused_reader(file, stop_event, path, **kwargs):
        # Both readers are between EOF checks when the container takes over.
        if stop_event is not None:
            following.add(path)
            await stop_event.wait()
        async for line in follow_file(file, stop_event, path, **kwargs):
            yield line

    async def container_ready(self):
        if len(following) < 2:
            return False
        assert following == {str(main), str(download)}
        with main.open("ab") as output:
            output.write(final_main)
        with download.open("ab") as output:
            output.write(final_download)
        container.write_bytes(b"engine ready\n")
        return True

    monkeypatch.setattr(worker_logs, "follow_file", paused_reader)
    monkeypatch.setattr(ContainerLogSource, "has_content", container_ready)
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(tail=tail, follow=True),
        current_restart_count=1,
        restart_count=1,
        model_file_id=9,
        check_log_readiness=True,
    )
    stream = response.body_iterator

    async def take():
        chunk = await asyncio.wait_for(anext(stream), 3)
        return chunk.encode() if isinstance(chunk, str) else chunk

    try:
        assert {await take(), await take()} == {b"starting\n", b"\x1b[1;1H10%\r"}
        pending = {final_main, final_download}
        for _ in range(2):
            chunk = await take()
            assert chunk in pending
            pending.remove(chunk)
        assert await take() == b"engine ready\n"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("eligible", [False, True])
async def test_follow_checks_late_download_once_when_container_arrives(
    tmp_path, eligible
):
    directory = tmp_path / "serve"
    main = main_log_path(directory, "model", 7, 1)
    main.parent.mkdir(parents=True)
    main.write_text("startup\n")
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(follow=True),
        current_restart_count=1,
        model_file_id=9 if eligible else None,
        check_log_readiness=True,
    )
    stream = response.body_iterator
    try:
        assert await asyncio.wait_for(anext(stream), 2) == "startup\n"
        (directory / "model_file_9.download.log").write_text("last progress\n")
        main.with_name("container.log").write_text("ready\n")
        if eligible:
            assert await asyncio.wait_for(anext(stream), 3) == "last progress\n"
        assert await asyncio.wait_for(anext(stream), 3) == "ready\n"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_client_disconnect_stops_pending_discovery_and_readers(tmp_path, cancel):
    main = main_log_path(tmp_path / "serve", "model", 7, 1)
    main.parent.mkdir(parents=True)
    main.write_text("startup\n")
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(follow=True),
        current_restart_count=1,
        model_file_id=9,
        check_log_readiness=True,
    )
    stream = response.body_iterator
    existing = asyncio.all_tasks()
    assert await asyncio.wait_for(anext(stream), 2) == "startup\n"
    active = asyncio.all_tasks() - existing
    assert active
    if cancel:
        read = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    else:
        await stream.aclose()
    assert all(task.done() for task in active)


@pytest.mark.asyncio
@pytest.mark.parametrize("current", [None, 1])
async def test_previous_follow_returns_only_the_historical_snapshot(tmp_path, current):
    directory = tmp_path / "serve"
    for count in (0, 1):
        path = main_log_path(directory, "model", 7, count)
        path.parent.mkdir(parents=True)
        path.write_text(f"round {count}\n")
    (directory / "model_file_9.download.log").write_text("live download\n")
    response = await get_serve_logs(
        _request(tmp_path),
        7,
        LogOptions(previous=True, follow=True),
        current_restart_count=current,
        model_file_id=9,
    )
    async with asyncio.timeout(2):
        assert [line async for line in response.body_iterator] == ["round 0\n"]


@pytest.mark.asyncio
async def test_log_options_advertise_absolute_rounds_even_before_current_exists(
    tmp_path,
):
    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=2)
    previous = main_log_path(tmp_path / 'serve', 'model', 7, 0)
    previous.parent.mkdir(parents=True)
    previous.write_text('previous\n')
    options = await get_serve_log_options(request, 7, current_restart_count=1)
    assert options.current_restart_count == 1
    assert [(r.restart_count, r.previous) for r in options.restarts] == [(0, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("container", [None, "ray-head"])
async def test_probe_follow_and_page_stay_pinned_across_restart(tmp_path, container):
    directory = tmp_path / 'serve'
    for restart in (0, 1):
        path = (
            sidecar_container_log_path(directory, 'model', 7, container, restart)
            if container
            else main_log_path(directory, 'model', 7, restart)
        )
        path.parent.mkdir(parents=True)
        path.write_text(f"round {restart}\n")
    (directory / "model_file_9.download.log").write_text("current download\n")
    for current, options in (
        (0, LogOptions(tail=1)),
        (1, LogOptions(tail=1, follow=True)),
        (1, LogOptions(offset=0, limit=1)),
    ):
        response = await get_serve_logs(
            _request(tmp_path),
            7,
            options,
            current_restart_count=current,
            restart_count=0,
            container_name=container,
            model_file_id=9 if current else None,
        )
        assert response.headers["x-log-restart-count"] == "0"
        if options.offset is not None:
            assert response.headers["x-log-total-lines"] == "1"
        data = b"".join(
            [
                c if isinstance(c, bytes) else c.encode()
                async for c in response.body_iterator
            ]
        )
        assert data == b"round 0\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "restart,code",
    [
        (2, "logs_not_ready"),
        (1, "historical_logs_unavailable"),
        (0, "historical_logs_unavailable"),
    ],
)
async def test_missing_or_expired_round_fails_before_follow(tmp_path, restart, code):
    expired = main_log_path(tmp_path / 'serve', 'model', 7, 0)
    expired.parent.mkdir(parents=True)
    expired.write_text("expired\n")
    with pytest.raises(NotFoundException) as raised:
        await get_serve_logs(
            _request(tmp_path),
            7,
            LogOptions(follow=True),
            current_restart_count=2,
            restart_count=restart,
        )
    assert raised.value.status_code == 404
    assert raised.value.details == {"code": code}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current,restart,previous,source",
    [
        (None, 0, False, None),
        (1, 2, False, None),
        (1, 0, True, None),
        (1, 0, False, "s"),
    ],
)
async def test_worker_rejects_invalid_round_selector(
    tmp_path, current, restart, previous, source
):
    with pytest.raises(BadRequestException):
        await get_serve_logs(
            _request(tmp_path),
            7,
            LogOptions(previous=previous),
            current_restart_count=current,
            restart_count=restart,
            source=source,
        )


@pytest.mark.asyncio
async def test_a_range_page_reports_the_merged_stream_total(tmp_path):
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    (serve_dir / "model_file_9.download.log").write_bytes(b"download\n")
    head = serve_dir / "main.log"
    head.write_bytes(b"h1\nh2\n")
    marker = serve_dir / "main.log.truncated"
    marker.write_bytes(b"... omitted ...\n")
    shard = serve_dir / "main.log.1"
    shard.write_bytes(b"s1\ns2\n")

    with (
        patch(f"{MODULE}.resolve_restart_count", AsyncMock(return_value=0)),
        patch(
            f"{MODULE}.serve_log_paths",
            AsyncMock(return_value=[head, marker, shard]),
        ),
    ):
        response = await get_serve_logs(
            _request(tmp_path),
            7,
            LogOptions(offset=2, limit=3),
            model_file_id=9,
            container_name="default",
        )
        body = b"".join([chunk async for chunk in response.body_iterator])

    assert body == b"h2\n... omitted ...\ns1\n"
    assert response.headers["x-log-offset"] == "2"
    assert response.headers["x-log-line-count"] == "3"
    assert response.headers["x-log-total-lines"] == "6"
    assert "x-log-total-bytes" not in response.headers


@pytest.mark.asyncio
async def test_a_whole_range_reports_its_exact_byte_length(tmp_path):
    head = tmp_path / "main.log"
    head.write_bytes(b"one\ntwo\n")

    with (
        patch(f"{MODULE}.resolve_restart_count", AsyncMock(return_value=0)),
        patch(f"{MODULE}.serve_log_paths", AsyncMock(return_value=[head])),
    ):
        response = await get_serve_logs(
            _request(tmp_path), 7, LogOptions(offset=0, limit=100)
        )
        body = b"".join([chunk async for chunk in response.body_iterator])

    assert body == b"one\ntwo\n"
    assert response.headers["x-log-total-lines"] == "2"
    assert response.headers["x-log-total-bytes"] == str(len(body))


@pytest.mark.asyncio
@pytest.mark.parametrize("option", [{"tail": 1}, {"follow": True}])
async def test_a_range_rejects_tail_and_follow(tmp_path, option):
    with pytest.raises(BadRequestException) as raised:
        await get_serve_logs(_request(tmp_path), 7, LogOptions(offset=0, **option))

    assert raised.value.status_code == 400
    assert raised.value.message == "offset cannot be combined with tail or follow"


@pytest.mark.asyncio
async def test_a_measured_download_fails_when_its_file_cannot_open(tmp_path):
    head = tmp_path / "main.log"
    head.write_bytes(b"important failure details\n")

    with (
        patch(f"{MODULE}.resolve_restart_count", AsyncMock(return_value=0)),
        patch(f"{MODULE}.serve_log_paths", AsyncMock(return_value=[head])),
    ):
        response = await get_serve_logs(
            _request(tmp_path), 7, LogOptions(offset=0, limit=100)
        )
    expected = int(response.headers["x-log-total-bytes"])
    chunks = []

    with (
        patch.object(
            worker_logs, "open", side_effect=OSError("disk error"), create=True
        ),
        pytest.raises(OSError, match="disk error"),
    ):
        async for chunk in _exact_length_chunks(response.body_iterator, expected):
            chunks.append(chunk)

    assert chunks == []
    assert expected == len(head.read_bytes())


@pytest.mark.asyncio
async def test_a_measured_download_fails_when_its_file_stops_reading(tmp_path):
    head = tmp_path / "main.log"
    head.write_bytes(b"one\ntwo\nthree\n")

    with (
        patch(f"{MODULE}.resolve_restart_count", AsyncMock(return_value=0)),
        patch(f"{MODULE}.serve_log_paths", AsyncMock(return_value=[head])),
    ):
        response = await get_serve_logs(
            _request(tmp_path), 7, LogOptions(offset=0, limit=100)
        )
    expected = int(response.headers["x-log-total-bytes"])

    class FailingReader:
        def __init__(self):
            self.file = head.open("rb")
            self.lines_read = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

        def seek(self, *args):
            return self.file.seek(*args)

        def readline(self, *args):
            self.lines_read += 1
            if self.lines_read == 3:
                raise OSError("disk error")
            return self.file.readline(*args)

        def close(self):
            self.file.close()

    chunks = []
    with (
        patch.object(worker_logs, "_open_reads", return_value=[FailingReader()]),
        patch.object(worker_logs, "_SLICE_CHUNK_BYTES", 4),
        pytest.raises(OSError, match="disk error"),
    ):
        async for chunk in _exact_length_chunks(response.body_iterator, expected):
            chunks.append(chunk)

    assert chunks == [b"one\n", b"two\n"]


@pytest.mark.asyncio
async def test_rank_readiness_uses_filtered_output_and_preserves_eof(tmp_path):
    from tests.worker.test_logs import _rank_source_archive

    _, directory, sources = _rank_source_archive(tmp_path / 'serve')
    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=7)
    selector = next(s.descriptor.id for s in sources if s.descriptor.dp_rank == 0)
    path = directory / "container.log"
    path.write_text("[dp1-node1] another rank\n")
    query = dict(source=selector, current_restart_count=3, check_log_readiness=True)
    with pytest.raises(NotFoundException) as raised:
        await get_serve_logs(request, 42, LogOptions(follow=True), **query)
    assert raised.value.details == {"code": "logs_not_ready"}
    path.write_text("[dp0-node0] ready\n")
    response = await get_serve_logs(request, 42, LogOptions(offset=1), **query)
    assert response.headers["x-log-total-lines"] == "1"
    assert [chunk async for chunk in response.body_iterator] == []


@pytest.mark.asyncio
async def test_explicit_rank_source_reads_the_same_filtered_window_and_length(tmp_path):
    from tests.worker.test_logs import _rank_source_archive

    _, _, sources = _rank_source_archive(tmp_path / 'serve')
    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=7)
    source = next(
        s.descriptor
        for s in sources
        if s.descriptor.kind == 'rank' and s.descriptor.dp_rank == 0
    )
    with patch(f'{MODULE}.instance_log_files') as legacy_walk:
        options = await get_serve_log_options(request, 42, current_restart_count=3)
    legacy_walk.assert_not_called()
    assert all(entry.started_at is not None for entry in options.restarts)
    assert any(s.id == source.id for entry in options.restarts for s in entry.sources)
    response = await get_serve_logs(
        request,
        42,
        LogOptions(offset=0, limit=100),
        container_name=None,
        model_file_id=None,
        source=source.id,
        current_restart_count=3,
    )
    data = b''.join([chunk async for chunk in response.body_iterator])
    assert data == b'[dp0-node0] first\n[dp0-node0] last\n'
    assert response.headers['x-log-total-bytes'] == str(len(data))
    assert response.headers['x-log-total-lines'] == '2'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'restart,container,previous,message',
    [
        (None, None, False, 'source requires current_restart_count'),
        (None, 'default', False, 'source requires current_restart_count'),
        (3, 'default', False, 'A source cannot be combined with container or previous'),
        (3, None, True, 'A source cannot be combined with container or previous'),
    ],
)
async def test_source_selector_reports_the_invalid_parameter(
    tmp_path, restart, container, previous, message
):
    with pytest.raises(BadRequestException) as raised:
        await get_serve_logs(
            _request(tmp_path),
            7,
            LogOptions(previous=previous),
            source='opaque',
            current_restart_count=restart,
            container_name=container,
            model_file_id=None,
        )
    assert raised.value.status_code == 400
    assert raised.value.message == message


@pytest.mark.asyncio
@pytest.mark.parametrize("current", [3, 4])
async def test_unavailable_managed_source_uses_its_own_round(tmp_path, current):
    from tests.worker.test_logs import _rank_source_archive

    _, directory, sources = _rank_source_archive(tmp_path / 'serve')
    source = next(s.descriptor for s in sources if s.descriptor.kind == 'workload')
    (directory / 'container.log').unlink()
    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=7)
    with pytest.raises(NotFoundException) as raised:
        await get_serve_logs(
            request, 42, LogOptions(), source=source.id, current_restart_count=current
        )
    assert raised.value.details["code"] == (
        "logs_not_ready" if current == 3 else "historical_logs_unavailable"
    )


@pytest.mark.asyncio
async def test_missing_previous_source_never_reads_current(tmp_path):
    from tests.worker.test_logs import _rank_source_archive
    from gpustack.api.exceptions import NotFoundException

    _rank_source_archive(tmp_path / 'serve')
    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=7)
    with pytest.raises(NotFoundException):
        await get_serve_logs(
            request,
            42,
            LogOptions(previous=True),
            source=None,
            model_file_id=None,
            container_name=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'failure',
    [
        FileNotFoundError('missing'),
        OSError('Log source changed while reading'),
        OSError('Log source was truncated while reading'),
    ],
)
async def test_source_removed_during_planning_reports_expiration(tmp_path, failure):
    from gpustack.api.exceptions import NotFoundException
    from gpustack.routes.worker.logs import _serve_source

    request = _request(tmp_path)
    request.app.state.serve_manager = SimpleNamespace(_worker_id=7)
    missing = tmp_path / 'main.log.1'
    source = SimpleNamespace(
        paths=[missing], descriptor=SimpleNamespace(kind='rank', previous=True)
    )
    with (
        patch(f'{MODULE}.resolve_log_source', return_value=source),
        patch(f'{MODULE}.plan_source_window', side_effect=failure) as plan,
    ):
        with pytest.raises(NotFoundException) as error:
            await _serve_source(request, tmp_path, 42, 'rank', 3, LogOptions(offset=0))
    assert error.value.status_code == 404
    assert 'expired' in error.value.message
    assert error.value.details == {"code": "historical_logs_unavailable"}
    assert plan.call_args.args[-1].is_set()


@pytest.mark.asyncio
async def test_single_replay_closes_while_a_batch_is_partly_consumed():
    events = []

    async def reader(path, options):
        try:
            yield ["first\n", "second\n"]
            events.append("next")
        finally:
            events.append("closed")

    with patch(f"{MODULE}.log_generator", reader):
        async with aclosing(merged_log_generator([["main"]], LogOptions())) as lines:
            assert await anext(lines) == "first\n"
            await asyncio.sleep(0)  # Let any scheduled read run.
            assert events == []
        assert events == ["closed"]


@pytest.mark.asyncio
async def test_single_replay_stops_at_reader_error(caplog):
    async def reader(path, options):
        yield f"{path}\n"
        if path == "second":
            raise OSError("read failed")

    with patch(f"{MODULE}.log_generator", reader):
        lines = merged_log_generator([["first", "second", "third"]], LogOptions())
        assert [line async for line in lines] == ["first\n", "second\n"]
    assert "Error reading logs: read failed" in caplog.text


@pytest.mark.asyncio
async def test_single_replay_overlaps_one_batch_and_closes_reader(
    tmp_path, monkeypatch
):
    path = tmp_path / "startup.log"
    path.write_text("ready\n" + ("x" * 2048 + "\n") * 4)
    started, closed = asyncio.Event(), asyncio.Event()
    reads = 0
    original = worker_logs.AsyncTextIOWrapper.readlines

    async def read_batch(file, hint):
        nonlocal reads
        reads += 1
        if reads == 2:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()
        return await original(file, hint)

    monkeypatch.setattr(worker_logs.AsyncTextIOWrapper, "readlines", read_batch)
    stream = merged_log_generator([[str(path)]], LogOptions())
    async with aclosing(stream) as lines:
        assert await anext(lines) == "ready\n"
        await asyncio.sleep(0)
        assert reads == 1
        assert await anext(lines) == "x" * 2048 + "\n"
        # I/O overlaps delivery, even if a long line fills an entire batch.
        await asyncio.wait_for(started.wait(), timeout=2)
        assert reads == 2
    assert closed.is_set()


@pytest.mark.asyncio
async def test_single_replay_does_not_read_eof_before_last_line(tmp_path, monkeypatch):
    path = tmp_path / "startup.log"
    path.write_text("A\nB\nC\n")
    reads = []
    original = worker_logs.AsyncTextIOWrapper.readlines

    async def read_batch(file, hint):
        reads.append(hint)
        return await original(file, hint)

    monkeypatch.setattr(worker_logs.AsyncTextIOWrapper, "readlines", read_batch)
    async with aclosing(merged_log_generator([[str(path)]], LogOptions())) as lines:
        assert await anext(lines) == "A\n"
        assert await anext(lines) == "B\n"
        # C is still buffered. Reading the next batch now could observe EOF
        # before the producer appends D.
        await asyncio.sleep(0)
        assert len(reads) == 1
        with path.open("a") as writer:
            writer.write("D\n")
        assert [line async for line in lines] == ["C\n", "D\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize("close_early", [False, True])
async def test_single_replay_reports_failed_prefetch(
    tmp_path, monkeypatch, caplog, close_early
):
    path = tmp_path / "startup.log"
    path.write_text("A\nB\n")
    original = worker_logs.AsyncTextIOWrapper.readlines
    reported = asyncio.Event()
    log_error = worker_logs.logger.error

    def report(*args, **kwargs):
        log_error(*args, **kwargs)
        reported.set()

    monkeypatch.setattr(worker_logs.logger, "error", report)
    files = []

    async def read_batch(file, hint):
        files.append(file)
        if len(files) == 2:
            raise OSError("prefetch failed")
        return await original(file, hint)

    monkeypatch.setattr(worker_logs.AsyncTextIOWrapper, "readlines", read_batch)
    async with aclosing(merged_log_generator([[str(path)]], LogOptions())) as lines:
        assert await anext(lines) == "A\n"
        assert await anext(lines) == "B\n"
        # A paused client must not delay reporting the error or closing the file.
        await asyncio.wait_for(reported.wait(), timeout=2)
        assert files[-1].closed
        assert caplog.text.count("prefetch failed") == 1
        if not close_early:
            assert await anext(lines, None) is None
    assert files[-1].closed
    assert caplog.text.count("prefetch failed") == 1
