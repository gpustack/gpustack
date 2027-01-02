"""Route tests for downloading a model instance's serving logs.

The endpoint's shape follows how many (worker, container) log streams it finds,
so these drive the route directly with the worker calls faked. The body is
consumed inside the patch scope: past the first answer a single stream needs
for its length, it only talks to the workers once iterated.
"""

import asyncio
import contextlib
import io
import json
import sys
import zipfile
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import get_tenant_context
from gpustack.routes import model_instances
from gpustack.routes.worker import logs as worker_logs
from gpustack.routes.model_instances import (
    _worker_log_chunks,
    _worker_log_download,
    download_serving_logs,
    get_serving_logs,
)
from gpustack.schemas.models import (
    BackendEnum,
    ModelInstanceLogRestartEntry,
    ModelInstanceStateEnum,
    ServeLogOptionsResponse,
)
from gpustack.server import worker_request
from gpustack.worker.logs import LogOptions

MODULE = "gpustack.routes.model_instances"


@contextlib.asynccontextmanager
async def _fake_async_session():
    yield MagicMock()


def _instance(name="llama-abc"):
    return SimpleNamespace(
        id=7,
        name=name,
        worker_id=1,
        restart_count=0,
        cluster_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        model_files=[],
        backend=BackendEnum.VLLM,
        model=None,
        distributed_servers=None,
    )


def _target(worker_id, name, present=True):
    worker = SimpleNamespace(id=worker_id, name=name, cluster_id=1) if present else None
    return (worker_id, name, worker)


async def _download(instance, targets, *, options, logs, calls=None):
    """Run the endpoint and return (response, body).

    ``options`` maps a worker name to its container list or to the exception its
    discovery raises; ``logs`` maps (worker name, internal container name) to
    (status, chunks) or (status, chunks, headers) — the main workload's internal
    name is "default", and an exception among the chunks is raised there.
    ``calls`` collects every kwargs dict the worker was called with. A body
    that breaks off is returned as far as it got, with the error on
    ``response.transfer_error``.
    """

    async def fake_options(_request, worker, _instance_id, **kwargs):
        planned = options[worker.name]
        if isinstance(planned, Exception):
            raise planned
        if isinstance(planned, ServeLogOptionsResponse):
            return planned
        return ServeLogOptionsResponse(
            restarts=[
                ModelInstanceLogRestartEntry(previous=False, containers=planned),
                ModelInstanceLogRestartEntry(previous=True, containers=["stale"]),
            ]
        )

    fetched = []

    async def fake_stream(**kwargs):
        container = kwargs["params"].get("source") or kwargs["params"].get(
            "container_name"
        )
        fetched.append((kwargs["worker"].name, container))
        if calls is not None:
            calls.append(kwargs)
        status_code, chunks, *headers = logs[(kwargs["worker"].name, container)]
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk, (headers[0] if headers else {}), status_code

    with (
        patch(f"{MODULE}.async_session", _fake_async_session),
        patch(f"{MODULE}.fetch_model_instance", AsyncMock(return_value=instance)),
        patch(
            f"{MODULE}.resolve_instance_log_worker_targets",
            AsyncMock(return_value=targets),
        ),
        patch(f"{MODULE}.fetch_serve_log_options_from_worker", fake_options),
        patch(f"{MODULE}.stream_to_worker", fake_stream),
    ):
        response = await download_serving_logs(
            request=MagicMock(), ctx=MagicMock(), id=7
        )
        # At most a single stream's first answer, which carries its length:
        # iterating the body is what pulls each log.
        assert len(fetched) <= 1
        chunks = []
        response.transfer_error = None
        try:
            async for chunk in response.body_iterator:
                chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode())
        except Exception as e:
            response.transfer_error = e
    return response, b"".join(chunks)


async def _serve_logs(instance, *, follow, chunks, status_code=200, consume=True):
    """Run the serving-logs endpoint and return (response, body, fetch journal).

    The body is consumed inside the patch scope: nothing reaches the worker
    until it is iterated, which is what "streamed rather than buffered" means
    from the caller's side. Pass consume=False to drive the response through
    ASGI instead, which is the only path that promotes the status code.
    """
    fetched = []
    request = MagicMock()
    request.app.state.server_config.log_stream_timeout_seconds = 1800

    async def fake_stream(**kwargs):
        fetched.append(kwargs["params"])
        for chunk in chunks:
            yield chunk, {"content-type": "application/octet-stream"}, status_code

    with (
        patch(f"{MODULE}.async_session", _fake_async_session),
        patch(f"{MODULE}.fetch_model_instance", AsyncMock(return_value=instance)),
        patch(
            f"{MODULE}.fetch_worker",
            AsyncMock(return_value=_target(1, "worker-a")[2]),
        ),
        patch(f"{MODULE}.stream_to_worker", fake_stream),
    ):
        response = await get_serving_logs(
            request=request,
            ctx=MagicMock(),
            id=7,
            log_options=LogOptions(tail=-1, follow=follow),
        )
        assert fetched == []
        body = b""
        if consume:
            async for chunk, _headers, _status in response.body_iterator:
                body += chunk
    return response, body, fetched


@pytest.mark.asyncio
@pytest.mark.parametrize("follow", [False, True])
async def test_serving_logs_are_streamed_not_buffered(follow):
    """A full read used to be pulled into the server process before any of it
    reached the client, which puts a whole serving log in memory. Both modes
    now hand the worker's bytes straight through, unchanged."""
    response, body, fetched = await _serve_logs(
        _instance(),
        follow=follow,
        chunks=[b"first chunk\n", b"second chunk\n"],
    )

    assert body == b"first chunk\nsecond chunk\n"
    assert fetched[0]["follow"] is follow
    assert response.media_type == "application/octet-stream"


@pytest.mark.asyncio
async def test_legacy_log_view_and_download_use_the_server_round_for_every_worker():
    instance = _instance()
    instance.restart_count = 8
    _, _, fetched = await _serve_logs(instance, follow=False, chunks=[b'current\n'])
    assert fetched[0]['current_restart_count'] == 8
    calls = []
    response, body = await _download(
        instance,
        [_target(1, 'main'), _target(2, 'follower')],
        options={'main': ['default'], 'follower': ['default']},
        logs={
            ('main', 'default'): (200, [b'main round 8\n']),
            ('follower', 'default'): (200, [b'follower round 8\n']),
        },
        calls=calls,
    )
    assert response.transfer_error is None
    assert len(calls) == 2
    assert all(call['params']['current_restart_count'] == 8 for call in calls)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        content = b''.join(archive.read(name) for name in archive.namelist())
    assert b'main round 8' in content
    assert b'follower round 8' in content


async def _send_asgi(response) -> Tuple[int, bytes]:
    """Drive the response through ASGI and return its status and body.

    The status rides the first yielded chunk and is only promoted once the
    response is actually sent, so reading body_iterator alone would never see it.
    """
    messages = []

    async def send(message):
        messages.append(message)

    await response.stream_response(send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    return start["status"], body


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 500])
async def test_serving_logs_keep_a_worker_failure_intact(status_code):
    """The status and the body the worker answered with both have to survive the
    extra hop, or a caller cannot tell a failure from an empty log."""
    response, _body, _fetched = await _serve_logs(
        _instance(),
        follow=False,
        chunks=[b'{"message":"Log file not found"}'],
        status_code=status_code,
        consume=False,
    )

    sent_status, sent_body = await _send_asgi(response)

    assert sent_status == status_code
    assert sent_body == b'{"message":"Log file not found"}'


class _FakeWorkerResponse:
    """Stand-in for the worker's aiohttp response, yielding fixed chunks."""

    def __init__(self, status_code: int, chunks: list):
        self.status = status_code
        self.headers = {"content-type": "application/octet-stream"}
        self._chunks = chunks

    @property
    def content(self):
        outer = self

        class _Content:
            async def iter_any(self):
                for chunk in outer._chunks:
                    yield chunk

        return _Content()

    async def read(self):
        return b"".join(self._chunks)


async def _serve_logs_for_real(
    instance, *, chunks, status_code=200, headers=None, restart_count=None, options=None
):
    """Run the endpoint over the real stream_to_worker, faking only the HTTP hop.

    The guarantee under test lives inside stream_to_worker, so a test that
    replaces it -- as the others here do -- cannot see this class of bug at all.
    """

    @contextlib.asynccontextmanager
    async def fake_request(**_kwargs):
        response = _FakeWorkerResponse(status_code, chunks)
        response.headers.update(headers or {})
        yield response

    with (
        patch(f"{MODULE}.async_session", _fake_async_session),
        patch(f"{MODULE}.fetch_model_instance", AsyncMock(return_value=instance)),
        patch(
            f"{MODULE}.fetch_worker",
            AsyncMock(return_value=_target(1, "worker-a")[2]),
        ),
        patch.object(worker_request, "_request_to_worker", fake_request),
    ):
        request = MagicMock()
        request.app.state.server_config.log_stream_timeout_seconds = 1800
        response = await get_serving_logs(
            request=request,
            ctx=MagicMock(),
            id=7,
            log_options=options or LogOptions(),
            restart_count=restart_count,
        )
        return await _send_asgi(response)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [LogOptions(tail=1), LogOptions(follow=True), LogOptions(offset=0)]
)
@pytest.mark.parametrize("headers", [{}, {"x-log-restart-count": "1"}])
async def test_explicit_round_rejects_unconfirmed_success(options, headers):
    instance = _instance()
    instance.restart_count = 1
    status, body = await _serve_logs_for_real(
        instance,
        chunks=[b"wrong round\n"],
        restart_count=0,
        headers=headers,
        options=options,
    )
    assert status == 502
    assert json.loads(body)["code"] == 502
    assert b"wrong round" not in body


@pytest_asyncio.fixture
async def log_viewer(monkeypatch):
    from gpustack.schemas.models import DistributedServers

    instance = _instance()
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[dict(worker_id=2)]
    )
    targets = [_target(1, "main"), _target(2, "follower")]
    app = FastAPI()
    app.include_router(model_instances.router, prefix="/v2/model-instances")
    register_handlers(app)
    app.dependency_overrides[get_tenant_context] = lambda: MagicMock()
    app.state.server_config = SimpleNamespace(log_stream_timeout_seconds=1800)
    app.state.http_client = app.state.http_client_no_proxy = None
    monkeypatch.setattr(model_instances, "async_session", _fake_async_session)
    monkeypatch.setattr(
        model_instances, "fetch_model_instance", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(
        model_instances,
        "fetch_worker",
        AsyncMock(side_effect=lambda _, wid: targets[wid - 1][2]),
    )
    monkeypatch.setattr(
        model_instances,
        "resolve_instance_log_worker_targets",
        AsyncMock(return_value=targets),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app),
        base_url="http://server/v2/model-instances/7/",
    ) as client:
        yield client, instance


@pytest.fixture
def follower_logs(tmp_path, monkeypatch):
    return _mount_log_worker(tmp_path, monkeypatch, 2)


def _mount_log_worker(tmp_path, monkeypatch, worker_id):
    app = FastAPI()
    app.state.config = SimpleNamespace(log_dir=tmp_path)
    app.state.serve_manager = SimpleNamespace(_worker_id=worker_id)
    app.include_router(worker_logs.router)
    register_handlers(app)

    @contextlib.asynccontextmanager
    async def worker_request_context(**kwargs):
        assert kwargs["worker"].id == worker_id
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://worker"
        ) as client:
            result = await client.get(kwargs["path"], params=kwargs["params"])
        response = _FakeWorkerResponse(result.status_code, [result.content])
        response.headers = dict(result.headers)
        yield response

    monkeypatch.setattr(worker_request, "_request_to_worker", worker_request_context)
    directory = tmp_path / "serve"
    directory.mkdir()
    return directory


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [0, 1])
async def test_absolute_selection_through_worker_http_and_server_stream(
    follower_logs, restart, log_viewer
):
    client, instance = log_viewer
    instance.restart_count = 1
    params = dict(worker_id=2, container_name="ray-head", restart_count=restart)
    response = await client.get("logs", params=dict(params, follow=True))
    assert response.status_code == 404
    assert response.json()["details"]["code"] == (
        "logs_not_ready" if restart else "historical_logs_unavailable"
    )
    for n in (0, 1):
        (follower_logs / f"7.container.ray-head.{n}.log").write_text(f"round {n}\n")
    for options in (dict(tail=1), dict(offset=0, limit=1)):
        response = await client.get("logs", params={**params, **options})
        assert response.status_code == 200
        assert response.headers["x-log-restart-count"] == str(restart)
        assert response.content == f"round {restart}\n".encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["default", "absolute", "source"])
@pytest.mark.parametrize(
    "options", [dict(tail=1), dict(follow=True), dict(offset=0, limit=1)]
)
async def test_current_empty_log_is_retryable_until_first_write(
    follower_logs, log_viewer, selection, options
):
    from gpustack.worker.log_sources import main_log_path, list_log_sources

    client, instance = log_viewer
    instance.state = ModelInstanceStateEnum.STARTING
    path = main_log_path(follower_logs, instance.name, instance.id, 0)
    path.parent.mkdir(parents=True)
    path.touch()
    params = dict(worker_id=2)
    if selection == "source":
        params["source"] = list_log_sources(follower_logs, 7, 2, 0)[0].descriptor.id
    elif selection == "absolute":
        params["restart_count"] = 0
    response = await asyncio.wait_for(
        client.get("logs", params={**params, **options}), 2
    )
    assert response.status_code == 404
    assert response.json()["details"] == {"code": "logs_not_ready"}
    path.write_bytes(b"starting\n")
    response = await client.get("logs", params=dict(params, tail=1))
    assert response.status_code == 200
    assert response.content == b"starting\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("by_source", [False, True])
@pytest.mark.parametrize(
    "state",
    [
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.RUNNING,
    ],
)
async def test_empty_terminal_or_historical_log_keeps_empty_page(
    follower_logs, log_viewer, state, by_source
):
    from gpustack.worker.log_sources import main_log_path, list_log_sources

    client, instance = log_viewer
    instance.state = state
    instance.restart_count = int(state == ModelInstanceStateEnum.RUNNING)
    path = main_log_path(follower_logs, instance.name, 7, 0)
    path.parent.mkdir(parents=True)
    path.touch()
    params = dict(worker_id=2)
    if by_source:
        params["source"] = list_log_sources(
            follower_logs, 7, 2, instance.restart_count
        )[0].descriptor.id
    else:
        params["restart_count"] = 0
    response = await client.get("logs", params=dict(params, offset=0, limit=1))
    assert response.status_code == 200 and response.content == b""
    assert response.headers["x-log-total-lines"] == "0"
    response = await asyncio.wait_for(
        client.get("logs", params=dict(params, follow=True)), 2
    )
    assert response.status_code == 200 and response.content == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("main_exists", [False, True])
async def test_preparation_can_read_download_before_startup_output(
    follower_logs, log_viewer, main_exists
):
    from gpustack.worker.log_sources import list_log_sources, write_log_sources
    from tests.utils.model import new_model_instance

    client, instance = log_viewer
    instance.state = ModelInstanceStateEnum.DOWNLOADING
    instance.model_files = [SimpleNamespace(id=9, state="downloading")]
    directory = write_log_sources(
        follower_logs, new_model_instance(7, instance.name, 1, 2), 2
    )
    if main_exists:
        (directory / "main.log").touch()
    (follower_logs / "model_file_9.download.log").write_text("downloading\n")
    preparation = next(
        s.descriptor.id
        for s in list_log_sources(follower_logs, 7, 2, 0)
        if s.descriptor.kind == "preparation"
    )
    for params in (dict(source=preparation), dict(restart_count=0)):
        response = await client.get("logs", params=dict(params, worker_id=2, tail=1))
        assert response.status_code == 200
        assert response.content == b"downloading\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("expiration", ["restart", "delete"])
async def test_unlisted_physical_source_cannot_identify_the_requested_round(
    log_viewer, tmp_path, monkeypatch, expiration
):
    from gpustack.worker.log_sources import container_log_path

    client, instance = log_viewer
    instance.restart_count = 1
    directory = _mount_log_worker(tmp_path, monkeypatch, 1)
    monkeypatch.setattr(
        model_instances,
        "resolve_instance_log_worker_targets",
        AsyncMock(return_value=[_target(1, "main")]),
    )
    old = container_log_path(directory, "model", 7, 0)
    old.parent.mkdir(parents=True)
    output = "".join(f"qa-round0-line{n:04d}\n" for n in range(1, 2106))
    old.write_text(output)
    current = container_log_path(directory, "model", 7, 1)
    current.parent.mkdir()
    current.write_text("round 1\n")
    options = (await client.get("log-options")).json()
    previous = next(r for r in options["workers"][0]["restarts"] if r["previous"])
    source = previous["sources"][0]["id"]
    params = dict(follow=False, limit=1, offset=0, source=source, tail=0, worker_id=1)
    if expiration == "restart":
        probe = await client.get("logs", params=params)
        assert probe.status_code == 200
        assert probe.headers["x-log-total-lines"] == "2105"
        params.update(limit=1000)
        page = await client.get("logs", params=dict(params, offset=2000))
        assert page.status_code == 200
        assert page.text.splitlines()[0] == "qa-round0-line2001"
        instance.restart_count = 2
        latest = container_log_path(directory, "model", 7, 2)
        latest.parent.mkdir()
        latest.write_text("round 2\n")
    else:
        old.unlink()

    # No descriptor or manifest now ties the opaque selector to this instance.
    with patch.object(model_instances, "stream_to_worker") as stream:
        missing = await client.get("logs", params=params)
        unknown = await client.get("logs", params=dict(params, source="unknown"))
        assert missing.status_code == unknown.status_code == 404
        assert (
            missing.json()
            == unknown.json()
            == {
                "code": 404,
                "reason": "NotFound",
                "message": "Log source is unavailable",
            }
        )
        stream.assert_not_called()

    if expiration == "restart":
        assert old.read_text() == output
    else:
        assert not list(old.parent.iterdir())

    params.pop("source")
    numbered = await client.get("logs", params=dict(params, restart_count=0))
    assert numbered.status_code == 404
    assert numbered.json()["details"] == {"code": "historical_logs_unavailable"}


@pytest.mark.asyncio
async def test_historical_container_removed_during_page_planning(
    follower_logs, log_viewer, monkeypatch
):
    client, instance = log_viewer
    instance.restart_count = 1
    selected = follower_logs / "7.container.a.0.log"
    selected.write_text("old a\n")
    (follower_logs / "7.container.b.0.log").write_text("old b\n")
    plan = worker_logs.plan_line_window

    def retire(*args):
        selected.unlink()
        return plan(*args)

    monkeypatch.setattr(worker_logs, "plan_line_window", retire)
    response = await client.get(
        "logs", params=dict(worker_id=2, container_name="a", restart_count=0, offset=1)
    )
    assert response.status_code == 404
    assert response.json()["details"] == {"code": "historical_logs_unavailable"}


@pytest.mark.asyncio
@pytest.mark.parametrize("by_source", [False, True])
async def test_historical_page_keeps_the_exact_engine_after_cleanup(
    follower_logs, log_viewer, by_source
):
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from gpustack.worker.log_sources import (
        list_log_sources,
        write_log_sources,
        engine_log_targets,
    )
    from tests.utils.model import new_model_instance_workload

    client, instance = log_viewer
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[dict(worker_id=2)],
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    name=f"engine-{rank}",
                    worker_id=2,
                    dp_rank_placements=[
                        dict(
                            dp_rank=rank,
                            node_rank=0,
                            gpu_indexes=[rank],
                            api_port=40000 + rank,
                        )
                    ],
                )
            )
            for rank in (0, 1)
        ],
    )
    directory = write_log_sources(follower_logs, instance, 2)
    container = engine_log_targets(instance, 2)[1][1]
    selected = directory / f"container.{container}.log"
    selected.write_text("one\ntwo\n")
    (directory / "container.log").write_text("other engine\n")
    instance.restart_count = 1
    current = directory.parent / "1"
    current.mkdir()
    (current / selected.name).write_text("new round\n")
    params = dict(worker_id=2, offset=1, limit=1)
    if by_source:
        params["source"] = next(
            s.descriptor.id
            for s in list_log_sources(follower_logs, 7, 2, 1)
            if s.descriptor.previous and s.descriptor.container_name == container
        )
    else:
        params.update(restart_count=0, container_name=container)
    response = await client.get("logs", params=params)
    assert response.status_code == 200
    assert response.content == b"two\n"
    assert response.headers["x-log-offset"] == "1"
    assert response.headers["x-log-total-lines"] == "2"
    eof = await client.get("logs", params=dict(params, offset=2))
    assert eof.status_code == 200 and eof.content == b""
    selected.unlink()
    for offset in (1, 2):
        missing = await client.get("logs", params=dict(params, offset=offset))
        assert missing.status_code == 404
        assert missing.json()["details"] == {"code": "historical_logs_unavailable"}


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [None, 0, 1])
async def test_unassigned_visible_instance_reports_log_availability(restart):
    from gpustack.api.exceptions import NotFoundException

    instance = _instance()
    instance.restart_count = 1
    instance.worker_id = None
    with (
        patch(f"{MODULE}.async_session", _fake_async_session),
        patch.object(
            model_instances.ModelInstance,
            "one_by_id_with_model_files",
            AsyncMock(return_value=instance),
        ),
        patch(f"{MODULE}.assert_resource_visible") as visible,
        pytest.raises(NotFoundException) as raised,
    ):
        await get_serving_logs(
            MagicMock(), MagicMock(), 7, LogOptions(), restart_count=restart
        )
    visible.assert_called_once()
    assert raised.value.details["code"] == (
        "historical_logs_unavailable" if restart == 0 else "logs_not_ready"
    )


@pytest.mark.asyncio
async def test_options_only_advertise_rounds_confirmed_by_each_worker(log_viewer):
    client, _ = log_viewer
    payloads = [
        {"current_restart_count": 0, "restarts": [{"restart_count": 0}]},
        {"restart_counts": [0]},
    ]
    with patch(
        f"{MODULE}.request_to_worker",
        AsyncMock(
            side_effect=[
                (SimpleNamespace(status=200), json.dumps(payload).encode())
                for payload in payloads
            ]
        ),
    ):
        result = await client.get("log-options")
    assert result.status_code == 200
    assert [
        (w["current_restart_count"], w["restarts"][0]["restart_count"])
        for w in result.json()["workers"]
    ] == [(0, 0), (None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", [{"source": "opaque"}, {"restart_count": 0}])
@pytest.mark.parametrize(
    "error,status,code",
    [
        (ConnectionRefusedError, 502, "worker_unreachable"),
        (TimeoutError, 504, "worker_timeout"),
    ],
)
async def test_log_viewer_connection_failures(
    log_viewer, monkeypatch, selector, error, status, code
):
    client, _ = log_viewer

    @contextlib.asynccontextmanager
    async def disconnected(**kwargs):
        assert kwargs["path"] == (
            "serveLogOptions/7" if "source" in selector else "serveLogs/7"
        )
        raise error("private-host")
        yield

    monkeypatch.setattr(worker_request, "_request_to_worker", disconnected)
    response = await client.get("logs", params=dict(worker_id=1, **selector))
    assert response.status_code == status
    assert response.json()["details"] == {"code": code}
    assert "private-host" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params,status",
    [
        (dict(restart_count=-1), 422),
        (dict(restart_count=1), 400),
        (dict(restart_count=0, previous=True), 400),
        (dict(restart_count=0, source="opaque", worker_id=1), 400),
        (dict(restart_count=0, worker_id=3), 404),
    ],
)
async def test_log_round_validation_precedes_worker_rpc(log_viewer, params, status):
    client, _ = log_viewer
    with patch.object(worker_request, "_request_to_worker") as rpc:
        response = await client.get("logs", params=params)
    assert response.status_code == status
    rpc.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"worker_id": 2, "restart_count": 1},
        {"worker_id": 2, "previous": True},
        {"worker_id": 2, "source": "opaque"},
    ],
)
async def test_log_viewer_rejects_cross_cluster_worker_before_rpc(log_viewer, params):
    client, instance = log_viewer
    instance.restart_count = 1
    instance.cluster_id = 99
    with (
        patch(f"{MODULE}.fetch_serve_log_options_from_worker") as options,
        patch(f"{MODULE}.stream_to_worker") as stream,
    ):
        response = await client.get("logs", params=params)
    assert response.status_code == 404
    assert response.json()["message"] == "Log Worker does not belong to this cluster"
    options.assert_not_called()
    stream.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, live",
    [
        ({}, True),
        ({"previous": True}, False),
        ({"restart_count": 0}, False),
        ({"restart_count": 1}, True),
        ({"source": "current"}, True),
        ({"source": "previous"}, False),
    ],
)
async def test_log_viewer_uses_snapshot_timeout_for_history(
    log_viewer, follower_logs, params, live
):
    from gpustack.worker.log_sources import list_log_sources, main_log_path

    client, instance = log_viewer
    instance.restart_count = 1
    if "source" in params:
        restart = 0 if params["source"] == "previous" else 1
        path = main_log_path(follower_logs, instance.name, 7, restart)
        path.parent.mkdir(parents=True)
        path.write_text("output")
        params = {"source": list_log_sources(follower_logs, 7, 2, 1)[0].descriptor.id}

    async def stream():
        yield b"output", {"x-log-restart-count": str(params.get("restart_count"))}, 200

    with patch(f"{MODULE}.stream_to_worker", return_value=stream()) as proxy:
        response = await client.get(
            "logs", params=dict(params, worker_id=2, follow=True)
        )
    assert response.status_code == 200
    assert response.content == b"output"
    captured = proxy.call_args.kwargs
    assert captured["params"]["follow"] is live
    assert captured["params"].get("check_log_readiness", False) is live
    assert captured["timeout"] == worker_request.build_log_stream_timeout(live, 1800)


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["previous", "absolute", "source"])
async def test_historical_follow_does_not_bypass_range_validation(
    log_viewer, follower_logs, selection
):
    from gpustack.worker.log_sources import list_log_sources, main_log_path

    client, instance = log_viewer
    instance.restart_count = 1
    archive = main_log_path(follower_logs, instance.name, 7, 0)
    archive.parent.mkdir(parents=True)
    archive.write_text("old first\nold last\n")
    params = dict(worker_id=2)
    if selection == "source":
        params["source"] = list_log_sources(follower_logs, 7, 2, 1)[0].descriptor.id
    elif selection == "absolute":
        params["restart_count"] = 0
    else:
        params["previous"] = True

    invalid = await client.get("logs", params=dict(params, offset=0, follow=True))
    assert invalid.status_code == 400
    assert invalid.json()["message"] == "offset cannot be combined with tail or follow"

    page = await client.get(
        "logs", params=dict(params, offset=1, limit=1, follow=False)
    )
    assert page.status_code == 200
    assert page.content == b"old last\n"
    assert page.headers["x-log-total-lines"] == "2"
    snapshot = await asyncio.wait_for(
        client.get("logs", params=dict(params, follow=True)), 2
    )
    assert snapshot.status_code == 200
    assert snapshot.content == archive.read_bytes()


@pytest.mark.asyncio
async def test_an_empty_log_reads_as_an_empty_log():
    """An instance whose log file exists but holds nothing yet answers 200 with
    no bytes. Streaming that as zero chunks leaves the response with nothing to
    take a status from, which surfaces as "service unavailable" -- the everyday
    case of opening the logs of a freshly started instance."""
    sent_status, sent_body = await _serve_logs_for_real(_instance(), chunks=[])

    assert sent_status == 200
    assert sent_body == b""


@pytest.mark.asyncio
async def test_a_non_empty_log_still_streams_every_chunk():
    sent_status, sent_body = await _serve_logs_for_real(
        _instance(), chunks=[b"first\n", b"second\n"]
    )

    assert sent_status == 200
    assert sent_body == b"first\nsecond\n"


@pytest.mark.asyncio
async def test_serving_logs_pass_bytes_no_decode_can_mangle():
    """Logs carry whatever the backend printed. Decoding them on the way through
    would raise on the first invalid sequence; streaming bytes cannot."""
    _response, body, _fetched = await _serve_logs(
        _instance(),
        follow=False,
        chunks=[b"before \xff\xfe after\n"],
    )

    assert body == b"before \xff\xfe after\n"


@pytest.mark.asyncio
async def test_single_stream_downloads_plain_text_log():
    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={("worker-a", "default"): (200, [b"first chunk\n", b"second chunk\n"])},
    )

    assert response.media_type == "text/plain; charset=utf-8"
    assert (
        response.headers["content-disposition"]
        == 'attachment; filename="llama-abc.log"'
    )
    assert body == b"first chunk\nsecond chunk\n"


@pytest.mark.asyncio
async def test_non_ascii_instance_name_stays_header_encodable():
    # Starlette encodes headers as latin-1, so a bare filename= would raise.
    response, _ = await _download(
        _instance(name="模型-abc"),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={("worker-a", "default"): (200, [b"log\n"])},
    )

    disposition = response.headers["content-disposition"]
    assert disposition == (
        "attachment; filename=\"__-abc.log\"; filename*=UTF-8''%E6%A8%A1%E5%9E%8B-abc.log"
    )
    disposition.encode("latin-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'backend,role_parameters,family,executor,display',
    [
        (
            'vendor-vllm',
            ['--distributed-executor-backend=ray'],
            BackendEnum.VLLM,
            None,
            'ray-worker',
        ),
        (
            'vendor-vllm',
            ['--distributed-executor-backend=mp'],
            BackendEnum.VLLM,
            None,
            'sub-vendor-vllm',
        ),
        (
            'vendor-vllm',
            ['--distributed-executor-backend=ray'],
            None,
            None,
            'sub-vendor-vllm',
        ),
        (BackendEnum.CUSTOM, [], None, None, 'sub-Custom'),
        ('vendor-vllm', [], None, 'ray', 'ray-worker'),
        (BackendEnum.VLLM, [], BackendEnum.VLLM, 'mp', 'sub-vLLM'),
    ],
)
async def test_legacy_subordinate_container_names_use_scoped_role_executor(
    monkeypatch, backend, role_parameters, family, executor, display
):
    from gpustack.routes import model_instances as routes
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import DistributedServers, RoleSpec
    from tests.utils.model import new_model

    instance = _instance()
    instance.backend = backend
    instance.role = 'decode'
    instance.model = new_model(
        17,
        'model',
        huggingface_repo_id='org/model',
        backend=BackendEnum.VLLM,
        backend_parameters=['--distributed-executor-backend=mp'],
        owner_principal_id=41,
        roles=[
            RoleSpec(name='decode', backend=backend, backend_parameters=role_parameters)
        ],
    )
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[dict(worker_id=2)], vllm_executor_backend=executor
    )
    targets = [_target(1, 'main'), _target(2, 'follower')]

    async def definition(_session, fields):
        assert fields['backend_name'] == backend
        if fields['owner_principal_id'] == 41 and family:
            return InferenceBackend(backend_name=backend, backend_family=family)

    lookup = AsyncMock(side_effect=definition)
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    monkeypatch.setattr(routes, 'async_session', _fake_async_session)
    monkeypatch.setattr(
        routes, 'fetch_model_instance', AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(
        routes, 'resolve_instance_log_worker_targets', AsyncMock(return_value=targets)
    )
    monkeypatch.setattr(routes, 'fetch_worker', AsyncMock(return_value=targets[1][2]))
    monkeypatch.setattr(
        routes,
        'fetch_serve_log_options_from_worker',
        AsyncMock(
            side_effect=lambda *a, **kw: ServeLogOptionsResponse(
                restarts=[ModelInstanceLogRestartEntry(containers=['default'])]
            )
        ),
    )
    stream = MagicMock(return_value=iter(()))
    monkeypatch.setattr(routes, 'stream_to_worker', stream)
    archive = MagicMock()
    monkeypatch.setattr(routes, '_stream_zipped_worker_logs', archive)

    options = await routes.get_model_instance_log_options(
        MagicMock(), MagicMock(), instance.id
    )
    assert options.workers[0].restarts[0].containers == [backend]
    assert options.workers[1].restarts[0].containers == [display]
    await get_serving_logs(
        MagicMock(),
        MagicMock(),
        instance.id,
        LogOptions(),
        worker_id=2,
        container_name=display,
    )
    assert stream.call_args.kwargs['params']['container_name'] == 'default'
    await download_serving_logs(MagicMock(), MagicMock(), instance.id)
    assert [
        (entry['container_internal'], entry['container_display'])
        for entry in archive.call_args.args[2]
    ] == [('default', backend), ('default', display)]
    if backend == BackendEnum.CUSTOM or executor:
        lookup.assert_not_awaited()
    else:
        assert [
            call.args[1]['owner_principal_id'] for call in lookup.await_args_list
        ] == [None, 41] * 3


@pytest.mark.asyncio
async def test_multiple_streams_download_as_a_zip_with_failures_captured():
    instance = _instance()
    targets = [
        _target(1, "worker-a"),
        _target(2, "worker-b"),
        _target(3, "worker-c", present=False),
    ]
    response, body = await _download(
        instance,
        targets,
        options={
            # "default" displays as the backend name, so this label collides.
            "worker-a": ["default", "vLLM"],
            "worker-b": ValueError("HTTP 404: no log options"),
        },
        logs={
            ("worker-a", "default"): (200, [b"main\n"]),
            ("worker-a", "vLLM"): (200, [b"sidecar\n"]),
            ("worker-b", "default"): (500, [b"boom"]),
        },
    )

    assert response.media_type == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(body))
    assert archive.testzip() is None
    assert archive.namelist() == [
        "worker-a.vLLM.log",
        "worker-a.vLLM.1.log",
        "worker-b.ray-worker.log",
        "worker-c.default.log",
    ]
    assert archive.read("worker-a.vLLM.log") == b"main\n"
    assert archive.read("worker-a.vLLM.1.log") == b"sidecar\n"
    # A failed discovery is noted, and an error body must not read as real log
    # output.
    worker_b_log = archive.read("worker-b.ray-worker.log")
    assert worker_b_log.startswith(b"Note: container discovery failed (HTTP 404: ")
    assert b"Failed to fetch logs: HTTP 500: boom" in worker_b_log
    assert b"Worker not found in database" in archive.read("worker-c.default.log")


@pytest.mark.asyncio
async def test_discovery_failure_still_serves_the_main_workload():
    # Discovery is only how containers are found: losing it falls back to the
    # main workload, whose logs a single worker can still serve on its own.
    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ValueError("HTTP 404: no log options")},
        logs={("worker-a", "default"): (200, [b"real log\n"])},
    )

    assert response.media_type == "text/plain; charset=utf-8"
    # Noted inline, so a sidecar log missing from the download can't pass for
    # one that never existed.
    assert body == (
        b"Note: container discovery failed (HTTP 404: no log options); "
        b"this log covers the main workload only.\n"
        b"real log\n"
    )


@pytest.mark.asyncio
async def test_no_proxyable_worker_fails_with_502():
    # Not in the database, so nothing can be proxied and no fallback can help.
    with pytest.raises(HTTPException) as raised:
        await _download(
            _instance(), [_target(1, "worker-a", present=False)], options={}, logs={}
        )

    assert raised.value.status_code == 502
    assert "Failed to fetch logs from all workers" in raised.value.detail


_MEASURED = {"x-log-total-bytes": "5"}


@pytest.mark.asyncio
async def test_a_download_states_the_length_the_worker_measured():
    """A browser can only show a progress bar for a download whose size it was
    told. The worker measures the whole stream on the same look at its files
    that its reads are pinned to, so the length it states is the body's."""
    calls = []

    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={("worker-a", "default"): (200, [b"a\n", b"bb\n"], _MEASURED)},
        calls=calls,
    )

    assert response.headers["content-length"] == "5"
    assert body == b"a\nbb\n"
    params = calls[0]["params"]
    assert (params["offset"], params["limit"]) == (0, sys.maxsize)


@pytest.mark.asyncio
async def test_a_download_cut_short_is_filled_out_rather_than_left_hanging():
    """A file rewritten under the reads leaves the body shorter than the length
    already sent -- which a client reads as a broken connection rather than
    as a log that moved."""
    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={
            ("worker-a", "default"): (200, [b"a\n"], {"X-Log-Total-Bytes": "80"}),
        },
    )

    assert response.headers["content-length"] == "80"
    assert len(body) == 80
    assert b"the log changed while it was downloading" in body


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [8 * 1024, 4 * 1024 * 1024])
async def test_a_download_that_dies_midway_breaks_rather_than_pads(length):
    """Filling a failed transfer out, or writing the failure into it, would
    hand back a file the client cannot tell from a whole one, however small
    the log; stopping short of the promised length is what tells it the
    download failed."""
    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={
            ("worker-a", "default"): (
                200,
                [b"a\n", ConnectionResetError("worker went away")],
                {"x-log-total-bytes": str(length)},
            ),
        },
    )

    assert response.headers["content-length"] == str(length)
    assert isinstance(response.transfer_error, ConnectionResetError)
    assert body == b"a\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "discovery, answer",
    [
        # A worker from before the range read streams the whole log unmeasured.
        (["default"], (200, [b"a\n", b"bb\n"])),
        # Discovery failed, so a note of its own goes into the file first.
        (ValueError("worker down"), (200, [b"a\n", b"bb\n"], _MEASURED)),
        # The worker refused: its answer is labelled, not passed off as a log.
        (["default"], (500, [b"boom"])),
        # A length that is not one is no length at all.
        (["default"], (200, [b"a\n", b"bb\n"], {"x-log-total-bytes": "-5"})),
    ],
    ids=["older-worker", "discovery-failed", "worker-error", "unreadable-length"],
)
async def test_a_download_that_cannot_be_measured_streams_without_a_length(
    discovery, answer
):
    """Better no progress bar than a wrong one: a length that does not match
    what arrives breaks the download outright."""
    response, body = await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": discovery},
        logs={("worker-a", "default"): answer},
    )

    assert "content-length" not in response.headers
    assert response.transfer_error is None
    if answer[0] >= 400:
        assert body == b"Failed to fetch logs: HTTP 500: boom"
    else:
        assert body.endswith(b"a\nbb\n")


@pytest.mark.asyncio
async def test_a_worker_error_releases_the_single_download_stream():
    closed = False

    async def fake_stream(*_args, **_kwargs):
        nonlocal closed
        try:
            yield b"worker error", {}, 500
        finally:
            closed = True

    stream = {"worker": _target(1, "worker-a")[2], "error": None}
    with patch(f"{MODULE}._stream_worker_log", fake_stream):
        length, body = await _worker_log_download(MagicMock(), _instance(), stream)
        chunks = [chunk async for chunk in body]

    assert length is None
    assert chunks == [b"Failed to fetch logs: HTTP 500: worker error"]
    assert closed


@pytest.mark.asyncio
async def test_a_worker_error_releases_the_zip_member_stream():
    closed = False

    async def fake_stream(*_args, **_kwargs):
        nonlocal closed
        try:
            yield b"worker error", {}, 500
        finally:
            closed = True

    stream = {"worker": _target(1, "worker-a")[2], "error": None}
    with patch(f"{MODULE}._stream_worker_log", fake_stream):
        body = _worker_log_chunks(MagicMock(), _instance(), stream)
        first = await anext(body)
        assert closed
        await body.aclose()

    assert first == b"Failed to fetch logs: HTTP 500: worker error"


@pytest.mark.asyncio
async def test_a_download_waits_on_liveness_rather_than_on_a_deadline():
    """A log past the size cap's reach takes longer to transfer than any total
    timeout worth setting; what a stalled transfer looks like is silence."""
    calls = []

    await _download(
        _instance(),
        [_target(1, "worker-a")],
        options={"worker-a": ["default"]},
        logs={("worker-a", "default"): (200, [b"a\n"])},
        calls=calls,
    )

    timeout = calls[0]["timeout"]
    assert timeout.total is None
    assert timeout.sock_read == 120


@pytest.mark.asyncio
async def test_whole_download_uses_each_physical_source_not_rank_views():
    from gpustack.schemas.models import ModelInstanceLogSource

    physical = [
        ModelInstanceLogSource(
            id=name,
            worker_id=1,
            restart_count=0,
            kind='workload',
            label=name,
            available=True,
        )
        for name in ('engine', 'smg')
    ]
    derived = [
        ModelInstanceLogSource(
            id='rank0',
            worker_id=1,
            restart_count=0,
            kind='rank',
            label='rank0',
            available=True,
        )
    ]
    payload = ServeLogOptionsResponse(
        restarts=[ModelInstanceLogRestartEntry(sources=physical + derived)]
    )
    response, body = await _download(
        _instance(),
        [_target(1, 'worker')],
        options={'worker': payload},
        logs={
            ('worker', 'engine'): (200, [b'engine-line\n']),
            ('worker', 'smg'): (200, [b'smg-line\n']),
        },
    )
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        contents = [archive.read(name) for name in archive.namelist()]
    assert contents == [b'engine-line\n', b'smg-line\n']


@pytest.mark.asyncio
@pytest.mark.parametrize('measured', [False, True])
@pytest.mark.parametrize('multiple_streams', [False, True])
@pytest.mark.parametrize('source_based', [False, True])
async def test_download_labels_empty_engine_output(
    measured, multiple_streams, source_based
):
    from gpustack.schemas.models import ModelInstanceLogSource

    sources = [
        ModelInstanceLogSource(
            id='engine',
            worker_id=1,
            restart_count=0,
            kind='workload',
            label='Engine',
            available=True,
        )
    ]
    logs = {
        ('worker', 'engine'): (
            200,
            [b''],
            {'X-Log-Total-Bytes': '0'} if measured else {},
        )
    }
    if multiple_streams:
        sources.insert(
            0,
            ModelInstanceLogSource(
                id='preparation',
                worker_id=1,
                restart_count=0,
                kind='preparation',
                label='Preparation',
                available=True,
            ),
        )
        logs[('worker', 'preparation')] = (200, [b'Starting model instance\n'])
    options = ServeLogOptionsResponse(
        restarts=[ModelInstanceLogRestartEntry(sources=sources)]
    )
    display = 'Engine'
    additional = 'Preparation'
    if not source_based:
        options = ['default', 'sidecar'] if multiple_streams else ['default']
        logs[('worker', 'default')] = logs.pop(('worker', 'engine'))
        if multiple_streams:
            logs[('worker', 'sidecar')] = logs.pop(('worker', 'preparation'))
        display, additional = 'vLLM', 'sidecar'
    response, body = await _download(
        _instance(),
        [_target(1, 'worker')],
        options={'worker': options},
        logs=logs,
    )
    if multiple_streams:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            assert (
                archive.read(f'worker.{additional}.log') == b'Starting model instance\n'
            )
            body = archive.read(f'worker.{display}.log')
    else:
        assert response.status_code == 200
        if measured:
            assert int(response.headers['content-length']) == len(body)
    assert f'No output has been captured for {display}'.encode() in body


@pytest.mark.asyncio
@pytest.mark.parametrize('multiple_streams', [False, True])
async def test_unavailable_source_download_does_not_fetch_worker(multiple_streams):
    from gpustack.schemas.models import ModelInstanceLogSource

    sources = [
        ModelInstanceLogSource(
            id='engine',
            worker_id=1,
            restart_count=0,
            kind='workload',
            label='Engine',
            available=False,
        )
    ]
    logs, calls = {}, []
    if multiple_streams:
        sources.insert(
            0,
            ModelInstanceLogSource(
                id='preparation',
                worker_id=1,
                restart_count=0,
                kind='preparation',
                label='Preparation',
                available=True,
            ),
        )
        logs[('worker', 'preparation')] = (200, [b'preparation\n'])
    _, body = await _download(
        _instance(),
        [_target(1, 'worker')],
        options={
            'worker': ServeLogOptionsResponse(
                restarts=[ModelInstanceLogRestartEntry(sources=sources)]
            )
        },
        logs=logs,
        calls=calls,
    )
    if multiple_streams:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            assert archive.read('worker.Preparation.log') == b'preparation\n'
            body = archive.read('worker.Engine.log')
    assert body == b'Failed to fetch logs: Log source is unavailable\n'
    assert [call['params'].get('source') for call in calls] == (
        ['preparation'] if multiple_streams else []
    )


@pytest.mark.asyncio
async def test_preparation_only_download_reports_missing_engine():
    from gpustack.schemas.models import ModelInstanceLogSource

    preparation = ModelInstanceLogSource(
        id='preparation',
        worker_id=1,
        restart_count=0,
        kind='preparation',
        label='Preparation',
        available=True,
    )
    _, body = await _download(
        _instance(),
        [_target(1, 'worker')],
        options={
            'worker': ServeLogOptionsResponse(
                restarts=[ModelInstanceLogRestartEntry(sources=[preparation])]
            )
        },
        logs={('worker', 'preparation'): (200, [b'GPUStack startup\n'])},
    )
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        assert archive.read('worker.Preparation.log') == b'GPUStack startup\n'
        assert b'Engine log source is unavailable' in archive.read('worker.Engine.log')


@pytest.mark.asyncio
@pytest.mark.parametrize('missing_engine', [False, True])
async def test_download_reads_each_managed_engine_archive(tmp_path, missing_engine):
    from gpustack.routes.worker.logs import get_serve_logs
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from gpustack.worker.log_sources import (
        container_log_path,
        engine_log_targets,
        list_log_sources,
        sidecar_container_log_path,
        write_log_sources,
    )
    from tests.utils.model import new_model_instance_workload

    instance = _instance()
    instance.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    name=f'engine-rank-{rank}',
                    dp_rank_placements=[
                        dict(
                            dp_rank=rank,
                            node_rank=0,
                            gpu_indexes=[rank],
                            api_port=40000 + rank,
                        )
                    ],
                )
            )
            for rank in range(2)
        ]
    )
    directory = tmp_path / 'serve'
    write_log_sources(directory, instance, 1)
    for name, archive_name in engine_log_targets(instance, 1):
        path = (
            sidecar_container_log_path(directory, instance.name, 7, archive_name, 0)
            if archive_name
            else container_log_path(directory, instance.name, 7, 0)
        )
        path.write_bytes(f'{name}: backend output\n'.encode())
    sources = [
        s
        for s in list_log_sources(directory, 7, 1, 0)
        if s.descriptor.kind == 'workload'
    ]
    if missing_engine:
        sources = sources[:1]
    request = MagicMock()
    request.app.state.config.log_dir = str(tmp_path)
    request.app.state.serve_manager._worker_id = 1
    logs = {}
    for source in sources:
        response = await get_serve_logs(
            request,
            7,
            LogOptions(offset=0, limit=sys.maxsize),
            container_name=None,
            model_file_id=None,
            source=source.descriptor.id,
            current_restart_count=0,
        )
        logs[('worker', source.descriptor.id)] = (
            200,
            [chunk async for chunk in response.body_iterator],
            response.headers,
        )
    _, body = await _download(
        instance,
        [_target(1, 'worker')],
        options={
            'worker': ServeLogOptionsResponse(
                restarts=[
                    ModelInstanceLogRestartEntry(
                        sources=[s.descriptor for s in sources]
                    )
                ]
            )
        },
        logs=logs,
    )
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        contents = [archive.read(name) for name in archive.namelist()]
        assert b'engine-rank-0: backend output\n' in contents
        assert len(contents) == 2
        if missing_engine:
            assert any(
                b'Engine log source is unavailable for engine-rank-1' in content
                for content in contents
            )
        else:
            assert b'engine-rank-1: backend output\n' in contents


def test_missing_component_logs_keep_the_smg_label():
    from gpustack.routes.model_instances import _missing_workload_log_streams
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload

    instance = _instance()
    instance.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name='smg-attempt-1',
                worker_id=1,
                state='pending',
                component=dict(kind='sglang_smg', api_port=40000, metrics_port=40001),
            )
        ]
    )
    streams = _missing_workload_log_streams(instance, 1, 'worker', [])
    assert len(streams) == 1
    assert streams[0]['container_display'] == 'SMG · smg-attempt-1'
    assert streams[0]['error'] == 'SMG log source is unavailable for smg-attempt-1'


@pytest.mark.asyncio
async def test_source_authorization_rejects_wrong_worker_generation_and_selector():
    from gpustack.routes.model_instances import _resolve_visible_log_source
    from gpustack.schemas.models import ModelInstanceLogSource
    from gpustack.api.exceptions import NotFoundException

    instance = _instance()
    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=1,
        restart_count=0,
        kind='workload',
        label='Engine',
        available=True,
    )
    payload = ServeLogOptionsResponse(
        restarts=[ModelInstanceLogRestartEntry(sources=[source])]
    )
    worker = SimpleNamespace(id=1, name='worker', cluster_id=1)
    with (
        patch(f'{MODULE}.fetch_worker', AsyncMock(return_value=worker)),
        patch(
            f'{MODULE}.fetch_serve_log_options_from_worker',
            AsyncMock(return_value=payload),
        ),
    ):
        resolved, _ = await _resolve_visible_log_source(
            MagicMock(), instance, worker, 'opaque'
        )
        assert resolved is worker
        for worker_id, selector in ((2, 'opaque'), (1, '../../secret'), (1, 'unknown')):
            with pytest.raises(NotFoundException):
                await _resolve_visible_log_source(
                    MagicMock(),
                    instance,
                    SimpleNamespace(id=worker_id, cluster_id=1),
                    selector,
                )
        source.restart_count = 9
        with pytest.raises(NotFoundException):
            await _resolve_visible_log_source(MagicMock(), instance, worker, 'opaque')


@pytest.mark.asyncio
async def test_download_rejects_worker_filter_without_source_after_visibility():
    from gpustack.api.exceptions import BadRequestException

    with (
        patch(f'{MODULE}.async_session', _fake_async_session),
        patch(
            f'{MODULE}.fetch_model_instance', AsyncMock(return_value=_instance())
        ) as lookup,
        patch(f'{MODULE}.resolve_instance_log_worker_targets', AsyncMock()) as targets,
    ):
        with pytest.raises(BadRequestException) as error:
            await download_serving_logs(MagicMock(), MagicMock(), 7, worker_id=1)
        assert error.value.status_code == 400
        lookup.assert_awaited_once()
        targets.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('download', [False, True])
async def test_source_requests_check_instance_visibility_before_source_lookup(download):
    from gpustack.api.exceptions import NotFoundException

    with (
        patch(f'{MODULE}.async_session', _fake_async_session),
        patch(
            f'{MODULE}.fetch_model_instance',
            AsyncMock(
                side_effect=NotFoundException(message='Model instance not found')
            ),
        ),
        patch(f'{MODULE}.fetch_serve_log_options_from_worker', AsyncMock()) as options,
    ):
        with pytest.raises(NotFoundException):
            if download:
                await download_serving_logs(
                    MagicMock(), MagicMock(), 7, worker_id=1, source='opaque'
                )
            else:
                await get_serving_logs(
                    MagicMock(),
                    MagicMock(),
                    7,
                    LogOptions(),
                    worker_id=1,
                    source='opaque',
                )
        options.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['read', 'download', 'options'])
async def test_source_worker_rpc_starts_only_after_database_session_exits(operation):
    from gpustack.routes.model_instances import get_model_instance_log_options
    from gpustack.schemas.models import ModelInstanceLogSource

    state = {'in_session': False, 'rpc': 0}

    @contextlib.asynccontextmanager
    async def session():
        state['in_session'] = True
        try:
            yield MagicMock()
        finally:
            state['in_session'] = False

    worker = SimpleNamespace(id=1, name='worker', cluster_id=1)
    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=1,
        restart_count=0,
        kind='workload',
        label='Engine',
        available=True,
    )

    async def options(*args, **kwargs):
        assert not state['in_session']
        state['rpc'] += 1
        return ServeLogOptionsResponse(
            restarts=[ModelInstanceLogRestartEntry(sources=[source])]
        )

    with (
        patch(f'{MODULE}.async_session', session),
        patch(f'{MODULE}.fetch_model_instance', AsyncMock(return_value=_instance())),
        patch(f'{MODULE}.fetch_worker', AsyncMock(return_value=worker)),
        patch(
            f'{MODULE}.resolve_instance_log_worker_targets',
            AsyncMock(return_value=[(1, 'worker', worker)]),
        ),
        patch(f'{MODULE}.fetch_serve_log_options_from_worker', options),
        patch(f'{MODULE}._stream_single_worker_log', AsyncMock(return_value=object())),
    ):
        if operation == 'read':
            await get_serving_logs(
                MagicMock(), MagicMock(), 7, LogOptions(), worker_id=1, source='opaque'
            )
        elif operation == 'download':
            await download_serving_logs(
                MagicMock(), MagicMock(), 7, worker_id=1, source='opaque'
            )
        else:
            await get_model_instance_log_options(MagicMock(), MagicMock(), 7)
    assert state['rpc'] == 1


def _hybrid_log_instance():
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from tests.worker.test_runtime_metrics import _hybrid_tasks

    instance = _instance()
    instance.restart_count = 3
    instance.distributed_servers = DistributedServers(
        workloads=_hybrid_tasks(),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=i) for i in (2, 3, 4)
        ],
    )
    return instance


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['options', 'read', 'download', 'archive'])
@pytest.mark.parametrize('workload_name', [None, 'unregistered', 'hybrid-1'])
async def test_current_managed_log_sources_require_registered_workload(
    operation, workload_name
):
    from gpustack.api.exceptions import NotFoundException
    from gpustack.routes.model_instances import (
        _plan_log_streams,
        get_model_instance_log_options,
    )
    from gpustack.schemas.models import ModelInstanceLogSource

    instance = _hybrid_log_instance()
    worker = SimpleNamespace(id=1, name='worker', cluster_id=1)
    targets = [(1, 'worker', worker)]
    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=1,
        restart_count=3,
        kind='workload',
        workload_name=workload_name,
        label='Engine',
        available=True,
    )
    payload = ServeLogOptionsResponse(
        restarts=[ModelInstanceLogRestartEntry(sources=[source])]
    )
    allowed = workload_name == 'hybrid-1'
    with (
        patch(f'{MODULE}.async_session', _fake_async_session),
        patch(f'{MODULE}.fetch_model_instance', AsyncMock(return_value=instance)),
        patch(f'{MODULE}.fetch_worker', AsyncMock(return_value=worker)),
        patch(
            f'{MODULE}.resolve_instance_log_worker_targets',
            AsyncMock(return_value=targets),
        ),
        patch(
            f'{MODULE}.fetch_serve_log_options_from_worker',
            AsyncMock(return_value=payload),
        ),
        patch(f'{MODULE}._stream_single_worker_log', AsyncMock()) as stream,
    ):
        if operation == 'options':
            result = await get_model_instance_log_options(MagicMock(), MagicMock(), 7)
            assert result.workers[0].restarts[0].sources == (
                [source] if allowed else []
            )
        elif operation == 'archive':
            streams = await _plan_log_streams(MagicMock(), instance, targets)
            assert [s.get('source') for s in streams if s.get('source')] == (
                ['opaque'] if allowed else []
            )
            if not allowed:
                assert streams[0]['error'] == 'No trusted log sources are available'
        else:

            async def selected_source():
                if operation == 'read':
                    return await get_serving_logs(
                        MagicMock(),
                        MagicMock(),
                        7,
                        LogOptions(),
                        worker_id=1,
                        source='opaque',
                    )
                return await download_serving_logs(
                    MagicMock(), MagicMock(), 7, worker_id=1, source='opaque'
                )

            if allowed:
                result = await selected_source()
                if operation == 'download':
                    stream.assert_awaited_once()
                else:
                    assert result.status_code == 200
            else:
                with pytest.raises(NotFoundException):
                    await selected_source()
                stream.assert_not_awaited()


@pytest.mark.parametrize('kind,previous', [('preparation', False), ('workload', True)])
def test_unnamed_log_sources_keep_preparation_and_previous_generation(kind, previous):
    from gpustack.routes.model_instances import _log_source_visible
    from gpustack.schemas.models import ModelInstanceLogSource

    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=1,
        restart_count=2 if previous else 3,
        previous=previous,
        kind=kind,
        label='Logs',
        available=True,
    )
    assert _log_source_visible(_hybrid_log_instance(), 1, source)


@pytest.mark.parametrize('registered', [False, True])
def test_unnamed_smg_log_source_requires_registered_component(registered):
    from gpustack.routes.model_instances import _log_source_visible
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceLogSource,
        ModelInstanceWorkload,
    )

    instance = _instance()
    instance.distributed_servers = DistributedServers(
        workloads=(
            [
                ModelInstanceWorkload(
                    name='smg',
                    worker_id=1,
                    state='running',
                    component={
                        'kind': 'sglang_smg',
                        'api_port': 40000,
                        'metrics_port': 40001,
                    },
                )
            ]
            if registered
            else []
        )
    )
    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=1,
        restart_count=0,
        kind='workload',
        component_kind='sglang_smg',
        label='SMG',
        available=True,
    )
    assert _log_source_visible(instance, 1, source) is registered


@pytest.mark.asyncio
async def test_hybrid_download_includes_every_api_and_compute_worker_once():
    from gpustack.schemas.models import ModelInstanceLogSource

    instance = _hybrid_log_instance()
    options = {}
    logs = {}
    for worker_id in (1, 2, 3, 4):
        source = ModelInstanceLogSource(
            id=f'engine-{worker_id}',
            worker_id=worker_id,
            restart_count=3,
            kind='workload',
            component_kind='vllm_hybrid',
            workload_name=f'hybrid-{worker_id}',
            label='Engine',
            available=True,
        )
        options[f'worker-{worker_id}'] = ServeLogOptionsResponse(
            restarts=[ModelInstanceLogRestartEntry(sources=[source])]
        )
        logs[(f'worker-{worker_id}', source.id)] = (
            200,
            [f'worker-{worker_id}\n'.encode()],
        )
    response, body = await _download(
        instance,
        [_target(i, f'worker-{i}') for i in (1, 2, 3, 4)],
        options=options,
        logs=logs,
    )
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        assert sorted(archive.read(name) for name in archive.namelist()) == [
            f'worker-{i}\n'.encode() for i in (1, 2, 3, 4)
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2, 3, 4])
@pytest.mark.parametrize('previous', [False, True])
async def test_hybrid_selected_logs_bind_worker_current_or_previous_generation(
    worker_id, previous
):
    from gpustack.schemas.models import ModelInstanceLogSource
    from gpustack.routes.model_instances import _resolve_visible_log_source
    from gpustack.api.exceptions import NotFoundException

    instance = _hybrid_log_instance()
    source = ModelInstanceLogSource(
        id='opaque',
        worker_id=worker_id,
        restart_count=2 if previous else 3,
        previous=previous,
        kind='workload',
        label='Engine',
        available=True,
        component_kind='vllm_hybrid',
        workload_name=f'hybrid-{worker_id}',
    )
    payload = ServeLogOptionsResponse(
        restarts=[ModelInstanceLogRestartEntry(previous=previous, sources=[source])]
    )
    worker = SimpleNamespace(id=worker_id, cluster_id=1)
    with patch(
        f'{MODULE}.fetch_serve_log_options_from_worker', AsyncMock(return_value=payload)
    ):
        _, descriptor = await _resolve_visible_log_source(
            MagicMock(), instance, worker, 'opaque'
        )
        assert descriptor == source
        source.available = False
        with pytest.raises(NotFoundException) as raised:
            await _resolve_visible_log_source(
                MagicMock(), instance, worker, 'opaque', for_view=True
            )
        assert raised.value.details["code"] == (
            "historical_logs_unavailable" if previous else "logs_not_ready"
        )
        source.available = True
        for changes in (
            {'worker_id': 9},
            {'restart_count': 0},
            {'previous': not previous},
        ):
            invalid = source.model_copy(update=changes)
            payload.restarts[0].sources = [invalid]
            with pytest.raises(NotFoundException) as hidden:
                await _resolve_visible_log_source(
                    MagicMock(), instance, worker, 'opaque', for_view=True
                )
            assert hidden.value.details is None
