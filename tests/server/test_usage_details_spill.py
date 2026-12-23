"""Spill and replay of usage-detail rows evicted from the ingest buffer.

The details buffer is capped so a persistent flush failure cannot grow memory
without bound. The rows past the cap used to be dropped, which left a hole in
the audit trail. They are now written to a spill directory and replayed into
``model_usage_details`` after the database accepts a write again.

Replay bypasses the rollup on purpose: the rollup counted the report when it
was first accepted, so replaying through accumulation would bill the request
twice.
"""

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import metrics_collector as mc
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    accumulate_gateway_metrics,
    flush_gateway_metrics,
    gateway_details_buffer,
    gateway_details_request_ids,
    gateway_metrics_buffer,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)
REQUEST_ID = "f333e8fa-2a54-4c1c-8d57-8360efbd5010"
OTHER_REQUEST_ID = "40ca0508-afb2-4243-a0cb-b97a883c3b11"


def _metric(request_id=None, *, input_token=10, output_token=5):
    return ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=7,
        model_route_id=1,
        completed=True,
        input_token=input_token,
        output_token=output_token,
        request_id=request_id,
    )


def _spill_path(spill_dir, seq):
    return spill_dir / f"spill-{seq}.jsonl"


def _track_spill_files(*spill_files):
    mc._spill_files = list(spill_files)
    mc._spill_total_bytes = sum(spill_file.size for spill_file in spill_files)


def _write_spill_file(spill_dir, seq, metrics):
    path = _spill_path(spill_dir, seq)
    path.write_bytes(
        b"".join(metric.model_dump_json().encode("utf-8") + b"\n" for metric in metrics)
    )
    return path


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


async def _wait_for_spill_writer():
    queue = mc._spill_pending
    if queue is not None:
        await asyncio.wait_for(queue.join(), timeout=5)


@pytest.fixture(autouse=True)
def reset_state():
    for buffers in (
        gateway_metrics_buffer,
        gateway_details_buffer,
        gateway_details_request_ids,
    ):
        buffers.clear()
    mc._usage_details_spill_dir = None
    mc._spill_files = []
    mc._spill_next_seq = 1
    mc._spill_total_bytes = 0
    mc._spill_pending = None
    mc._spill_writer_task = None
    mc._spill_pending_rows = 0
    mc._spill_writing_batch = None
    mc._SPILL_OVERFLOW_THROTTLE.reset()
    mc._SPILL_WRITE_FAILURE_THROTTLE.reset()
    mc._SPILL_REPLAY_FAILURE_THROTTLE.reset()
    mc._SPILL_BACKLOG_THROTTLE.reset()
    yield
    for buffers in (
        gateway_metrics_buffer,
        gateway_details_buffer,
        gateway_details_request_ids,
    ):
        buffers.clear()
    mc._usage_details_spill_dir = None
    mc._spill_files = []
    mc._spill_next_seq = 1
    mc._spill_total_bytes = 0
    mc._spill_pending = None
    mc._spill_writer_task = None
    mc._spill_pending_rows = 0
    mc._spill_writing_batch = None


@pytest_asyncio.fixture
async def db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Model,
            ModelProvider,
            Principal,
            ApiKey,
            ModelRoute,
            Cluster,
            ModelUsage,
            ModelUsageDetails,
        ):
            await conn.run_sync(table.__table__.create)

    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Model(
                id=1,
                name="qwen3-0.6b",
                source="huggingface",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        s.add(
            Principal(
                id=7,
                kind=PrincipalType.USER,
                name="alice",
                source="local",
                is_admin=False,
                is_active=True,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await s.commit()

        @asynccontextmanager
        async def _session():
            yield s

        monkeypatch.setattr("gpustack.server.metrics_collector.async_session", _session)
        yield SimpleNamespace(session=s)
    await engine.dispose()


async def _details(db):
    return (await db.session.exec(select(ModelUsageDetails))).all()


async def _rollups(db):
    return (await db.session.exec(select(ModelUsage))).all()


@pytest.fixture
def spill_dir(tmp_path, monkeypatch):
    """Configure spill under a temporary data directory."""
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    assert mc.configure_usage_details_spill(str(tmp_path), "test") is True
    return tmp_path / "usage-details-spill" / "test"


def test_configure_creates_the_default_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True
    assert (tmp_path / "usage-details-spill" / "server").is_dir()


def test_configure_separates_the_two_processes_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True
    server_dir = mc._usage_details_spill_dir
    assert mc.configure_usage_details_spill(str(tmp_path), "usage-ingest") is True

    assert server_dir == tmp_path / "usage-details-spill" / "server"
    assert mc._usage_details_spill_dir == (
        tmp_path / "usage-details-spill" / "usage-ingest"
    )


def test_configure_honors_an_explicit_directory(tmp_path, monkeypatch):
    explicit = tmp_path / "elsewhere"
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", str(explicit))

    assert mc.configure_usage_details_spill(str(tmp_path / "unused"), "server") is True
    assert explicit.is_dir()
    assert not (tmp_path / "unused").exists()


def test_configure_failure_disables_spill(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("a file where a directory should go")

    with caplog.at_level("CRITICAL"):
        assert mc.configure_usage_details_spill(str(blocked), "server") is False

    assert mc._usage_details_spill_dir is None
    assert "Cannot use the usage-details spill directory" in caplog.text


def test_configure_deletes_incomplete_tmp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    (spill_dir / "spill-3.jsonl.tmp").write_bytes(b'{"model": "m"}\n')
    (spill_dir / "spill-4.jsonl").write_bytes(
        _metric(REQUEST_ID).model_dump_json().encode("utf-8") + b"\n"
    )

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert not (spill_dir / "spill-3.jsonl.tmp").exists()
    assert [spill_file.seq for spill_file in mc._spill_files] == [4]
    assert mc._spill_next_seq == 5


@pytest.mark.asyncio
async def test_trim_spills_evicted_rows_as_json_lines(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()

    # The buffer stays bounded and the evicted row is on disk, not in memory.
    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert [path.name for path in spill_dir.iterdir()] == ["spill-1.jsonl"]
    (row,) = _jsonl(_spill_path(spill_dir, 1))
    assert row["request_id"] == REQUEST_ID
    assert row["input_token"] == 10
    assert row["output_token"] == 5
    # A spilled row is out of the dedup window, so a retry is accepted again
    # and may count the rollup a second time; replay restores the audit row.
    assert gateway_details_request_ids == {OTHER_REQUEST_ID}


@pytest.mark.asyncio
async def test_trim_never_leaves_a_tmp_file_behind(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()

    assert list(spill_dir.glob("*.tmp")) == []
    assert list(spill_dir.glob("*.jsonl")) == [_spill_path(spill_dir, 1)]


@pytest.mark.asyncio
async def test_disk_full_falls_back_to_dropping(spill_dir, monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mc.os, "replace", no_space)

    with caplog.at_level("CRITICAL"):
        await accumulate_gateway_metrics([_metric(REQUEST_ID)])
        await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
        await _wait_for_spill_writer()

    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert list(spill_dir.iterdir()) == []
    # The row is truly gone, so its id has to let a retry through.
    assert gateway_details_request_ids == {OTHER_REQUEST_ID}
    assert "could not be spilled" in caplog.text


@pytest.mark.asyncio
async def test_a_retry_after_spill_is_accepted_and_replay_restores_the_audit_row(
    spill_dir, db, monkeypatch
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()
    # The original is already spilled, so the retry is outside the dedup
    # window: it is accepted and the rollup counts the request again. Replay
    # restores the original audit row afterwards.
    await accumulate_gateway_metrics([_metric(REQUEST_ID, input_token=99)])
    await _wait_for_spill_writer()
    # The retry itself evicts OTHER_REQUEST_ID, so both originals are on disk.
    assert _spill_path(spill_dir, 1).exists()
    assert _spill_path(spill_dir, 2).exists()
    (rollup,) = gateway_metrics_buffer.values()
    assert rollup.request_count == 3
    assert rollup.input_token == 119
    assert gateway_details_request_ids == {REQUEST_ID}

    await flush_gateway_metrics()

    rows = await _details(db)
    # The retry's audit row and both replayed originals.
    assert len(rows) == 3
    assert {row.request_id for row in rows} == {REQUEST_ID, OTHER_REQUEST_ID}
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 3
    assert rollup.prompt_token_count == 119
    assert rollup.completion_token_count == 15
    assert list(spill_dir.iterdir()) == []
    assert gateway_details_request_ids == set()


@pytest.mark.asyncio
async def test_replay_writes_details_but_never_a_rollup(spill_dir, db):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))

    assert await mc.replay_usage_details_spill() == 1

    rows = await _details(db)
    assert [row.request_id for row in rows] == [REQUEST_ID]
    assert await _rollups(db) == []


@pytest.mark.asyncio
async def test_replay_failure_keeps_the_file_for_the_next_flush(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    store = mc.store_usage_metrics
    attempts = SimpleNamespace(count=0)

    async def failing_once(rollups, details):
        attempts.count += 1
        if attempts.count == 1:
            raise RuntimeError("database is down")
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", failing_once)

    await flush_gateway_metrics()
    assert path.exists()
    assert mc._spill_files[0].in_use is False

    await flush_gateway_metrics()

    assert not path.exists()
    assert [row.request_id for row in await _details(db)] == [REQUEST_ID]


@pytest.mark.asyncio
async def test_replay_skips_bad_lines(spill_dir, db):
    path = spill_dir / "spill-1.jsonl"
    path.write_bytes(
        b"not json at all\n"
        + _metric(REQUEST_ID).model_dump_json().encode("utf-8")
        + b"\n"
    )
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))

    assert await mc.replay_usage_details_spill() == 1

    assert [row.request_id for row in await _details(db)] == [REQUEST_ID]
    assert not path.exists()


@pytest.mark.asyncio
async def test_replay_orders_files_oldest_first(spill_dir, db, monkeypatch):
    first = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    second = _write_spill_file(spill_dir, 2, [_metric(OTHER_REQUEST_ID)])
    _track_spill_files(
        mc._SpillFile(seq=1, path=first, size=first.stat().st_size),
        mc._SpillFile(seq=2, path=second, size=second.stat().st_size),
    )
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_REPLAY_BATCH_SIZE", 1)
    written = []
    store = mc.store_usage_metrics

    async def recording_store(rollups, details):
        written.append([metric.request_id for metric in details])
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", recording_store)

    assert await mc.replay_usage_details_spill() == 1
    assert not first.exists()
    assert second.exists()
    assert await mc.replay_usage_details_spill() == 1
    assert not second.exists()
    assert written == [[REQUEST_ID], [OTHER_REQUEST_ID]]


@pytest.mark.asyncio
async def test_replay_reads_one_batch_per_attempt(spill_dir, db, monkeypatch):
    path = _write_spill_file(spill_dir, 1, [_metric("a"), _metric("b"), _metric("c")])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_REPLAY_BATCH_SIZE", 2)
    original = path.read_bytes()

    assert await mc.replay_usage_details_spill() == 2
    assert path.exists()
    assert path.read_bytes() == original
    assert [row.request_id for row in await _details(db)] == ["a", "b"]

    assert await mc.replay_usage_details_spill() == 1
    assert not path.exists()
    assert [row.request_id for row in await _details(db)] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_spill_cap_drops_the_oldest_file(spill_dir, monkeypatch, caplog):
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    second = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    _track_spill_files(
        mc._SpillFile(seq=1, path=first, size=first.stat().st_size),
        mc._SpillFile(seq=2, path=second, size=second.stat().st_size),
    )
    mc._spill_next_seq = 3
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    # Room for two of the three files, so the oldest has to go.
    monkeypatch.setattr(
        mc.envs,
        "USAGE_DETAILS_SPILL_MAX_BYTES",
        2 * second.stat().st_size,
    )
    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics([_metric("c" * 36)])
        await accumulate_gateway_metrics([_metric("d" * 36)])
        await _wait_for_spill_writer()

    assert not first.exists()
    assert second.exists()
    assert _spill_path(spill_dir, 3).exists()
    assert "spill reached its" in caplog.text
    # Ring eviction owns files, not dedup ids: the ids of a spilled row were
    # released when it left the buffer.
    assert gateway_details_request_ids == {"d" * 36}


@pytest.mark.asyncio
async def test_restart_replays_spilled_rows(spill_dir, db, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()
    assert _spill_path(spill_dir, 1).exists()

    # A restart loses the in-memory buffer, dedup set and file index; the
    # startup scan is what brings the backlog back.
    gateway_details_buffer.clear()
    gateway_details_request_ids.clear()
    gateway_metrics_buffer.clear()
    mc._spill_files = []
    mc._spill_next_seq = 1
    mc._spill_total_bytes = 0
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 100000)
    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True

    await flush_gateway_metrics()

    rows = await _details(db)
    assert [row.request_id for row in rows] == [REQUEST_ID]
    assert list(spill_dir.iterdir()) == []


def test_configure_deletes_a_fully_consumed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    (spill_dir / "spill-1.jsonl").write_bytes(b"")
    (spill_dir / "spill-1.jsonl.offset").write_text("0")

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert mc._spill_files == []
    assert list(spill_dir.iterdir()) == []


def test_configure_deletes_an_orphan_offset_sidecar(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    (spill_dir / "spill-1.jsonl.offset").write_text("999")

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert mc._spill_files == []
    assert list(spill_dir.iterdir()) == []


def test_configure_deletes_an_offset_tmp_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    (spill_dir / "spill-7.jsonl.offset.tmp").write_text("10")

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert list(spill_dir.iterdir()) == []
    assert mc._spill_next_seq == 8


@pytest.mark.asyncio
async def test_a_new_spill_does_not_inherit_an_orphan_offset(
    spill_dir, db, monkeypatch
):
    (spill_dir / "spill-1.jsonl.offset").write_text("999")
    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True
    # The deleted sidecar still reserves its sequence for this run.
    assert mc._spill_next_seq == 2

    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()
    assert _spill_path(spill_dir, 2).exists()

    # A restart must not read the leftover sidecar as "this file is consumed".
    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True
    assert [spill_file.seq for spill_file in mc._spill_files] == [2]
    assert mc._spill_files[0].offset == 0

    await flush_gateway_metrics()

    assert {row.request_id for row in await _details(db)} == {
        REQUEST_ID,
        OTHER_REQUEST_ID,
    }


@pytest.mark.asyncio
async def test_spill_disk_work_runs_off_the_event_loop(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    seen = {}
    real = mc._spill_dropped_details

    def spy(dropped):
        seen["thread"] = threading.get_ident()
        seen["lock_held"] = mc.gateway_buffers_lock.locked()
        return real(dropped)

    monkeypatch.setattr(mc, "_spill_dropped_details", spy)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()

    assert seen["thread"] != threading.main_thread().ident
    assert seen["lock_held"] is False


@pytest.mark.asyncio
async def test_replay_disk_work_runs_off_the_event_loop(spill_dir, db, monkeypatch):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    seen = {}
    real_read = mc._read_spill_batch
    real_advance = mc._advance_spill_file

    def read_spy(path, offset, limit=None):
        seen["read_thread"] = threading.get_ident()
        seen["read_lock"] = mc.gateway_buffers_lock.locked()
        return real_read(path, offset, limit)

    def advance_spy(spill_file, next_offset):
        seen["advance_thread"] = threading.get_ident()
        seen["advance_lock"] = mc.gateway_buffers_lock.locked()
        return real_advance(spill_file, next_offset)

    monkeypatch.setattr(mc, "_read_spill_batch", read_spy)
    monkeypatch.setattr(mc, "_advance_spill_file", advance_spy)

    assert await mc.replay_usage_details_spill() == 1

    assert seen["read_thread"] != threading.main_thread().ident
    assert seen["advance_thread"] != threading.main_thread().ident
    assert seen["read_lock"] is False
    assert seen["advance_lock"] is False


@pytest.mark.asyncio
async def test_replay_persists_an_offset_instead_of_rewriting_the_file(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric("a"), _metric("b"), _metric("c")])
    original = path.read_bytes()
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=len(original), offset=0))
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_REPLAY_BATCH_SIZE", 1)

    assert await mc.replay_usage_details_spill() == 1

    assert path.read_bytes() == original
    offset = mc._spill_files[0].offset
    assert offset > 0
    assert int(mc._spill_offset_path(path).read_text()) == offset

    assert await mc.replay_usage_details_spill() == 1
    assert await mc.replay_usage_details_spill() == 1

    assert not path.exists()
    assert not mc._spill_offset_path(path).exists()
    assert mc._spill_files == []


@pytest.mark.asyncio
async def test_restart_resumes_from_the_persisted_offset(spill_dir, db):
    path = _write_spill_file(spill_dir, 1, [_metric("a"), _metric("b")])
    first_line = path.read_bytes().splitlines(keepends=True)[0]
    mc._spill_offset_path(path).write_text(str(len(first_line)))

    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True
    assert mc._spill_files[0].offset == len(first_line)

    assert await mc.replay_usage_details_spill() == 1

    assert [row.request_id for row in await _details(db)] == ["b"]
    assert not path.exists()


@pytest.mark.asyncio
async def test_replay_does_not_release_a_retry_registered_after_the_spill(
    spill_dir, db
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    # A retry of the spilled report, buffered by this process after the spill
    # released the original's id.
    gateway_details_request_ids.add(REQUEST_ID)

    assert await mc.replay_usage_details_spill() == 1

    assert gateway_details_request_ids == {REQUEST_ID}


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"", b"\n", b"   \n\n"])
async def test_an_empty_spill_file_is_removed_by_replay(spill_dir, db, payload):
    path = spill_dir / "spill-1.jsonl"
    path.write_bytes(payload)
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=len(payload)))

    assert await mc.replay_usage_details_spill() == 0

    assert not path.exists()
    assert mc._spill_files == []


@pytest.mark.asyncio
async def test_a_failed_ring_deletion_rejects_the_new_spill(
    spill_dir, monkeypatch, caplog
):
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    _track_spill_files(mc._SpillFile(seq=1, path=first, size=first.stat().st_size))
    mc._spill_next_seq = 2
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", first.stat().st_size)
    monkeypatch.setattr(mc, "_remove_spill_file", lambda spill_file: False)

    with caplog.at_level("CRITICAL"):
        await accumulate_gateway_metrics([_metric("b" * 36)])
        await accumulate_gateway_metrics([_metric("c" * 36)])
        await _wait_for_spill_writer()

    assert first.exists()
    assert not _spill_path(spill_dir, 2).exists()
    assert mc._spill_files[0].path == first
    assert "could not be spilled" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_flush_keeps_the_rollup_of_a_spilled_row(
    spill_dir, db, monkeypatch
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()
    # REQUEST_ID is spilled; only OTHER_REQUEST_ID remains in the details
    # buffer, so a rebuild from details alone would lose the first rollup.
    assert _spill_path(spill_dir, 1).exists()

    store = mc.store_usage_metrics
    attempts = SimpleNamespace(count=0)

    async def failing_once(rollups, details):
        attempts.count += 1
        if attempts.count == 1:
            raise RuntimeError("database is down")
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", failing_once)

    await flush_gateway_metrics()
    (restored,) = gateway_metrics_buffer.values()
    assert restored.request_count == 2

    await flush_gateway_metrics()

    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2
    assert {row.request_id for row in await _details(db)} == {
        REQUEST_ID,
        OTHER_REQUEST_ID,
    }


@pytest.mark.asyncio
async def test_a_failed_unlink_does_not_replay_the_last_batch_again(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    monkeypatch.setattr(mc, "_remove_spill_file", lambda spill_file: False)

    assert await mc.replay_usage_details_spill() == 1
    assert mc._spill_files[0].offset == path.stat().st_size

    # The file is still there, but its committed batch is past the offset.
    assert await mc.replay_usage_details_spill() == 0

    assert [row.request_id for row in await _details(db)] == [REQUEST_ID]


@pytest.mark.asyncio
async def test_a_cancelled_request_does_not_lose_the_spill_write(
    spill_dir, monkeypatch
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    started = threading.Event()
    release = threading.Event()
    real = mc._spill_dropped_details

    def blocked_write(dropped):
        started.set()
        release.wait(timeout=5)
        return real(dropped)

    monkeypatch.setattr(mc, "_spill_dropped_details", blocked_write)

    request = asyncio.create_task(
        accumulate_gateway_metrics([_metric(REQUEST_ID), _metric(OTHER_REQUEST_ID)])
    )
    while not started.is_set():
        await asyncio.sleep(0)
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)

    # The collector owns the row, so cancelling the request leaves its id
    # held until the write resolves.
    assert gateway_details_request_ids == {REQUEST_ID, OTHER_REQUEST_ID}

    release.set()
    await _wait_for_spill_writer()

    assert _spill_path(spill_dir, 1).exists()
    assert gateway_details_request_ids == {OTHER_REQUEST_ID}


@pytest.mark.asyncio
async def test_a_full_spill_backlog_drops_the_batch_and_releases_ids(
    spill_dir, monkeypatch, caplog
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_PENDING_MAX_ROWS", 1)
    started = threading.Event()
    release = threading.Event()
    real = mc._spill_dropped_details

    def blocked_write(dropped):
        started.set()
        release.wait(timeout=5)
        return real(dropped)

    monkeypatch.setattr(mc, "_spill_dropped_details", blocked_write)

    await accumulate_gateway_metrics([_metric(REQUEST_ID), _metric(OTHER_REQUEST_ID)])
    while not started.is_set():
        await asyncio.sleep(0)

    # The first overflow holds the single pending slot and keeps its id.
    assert mc._spill_pending_rows == 1
    assert gateway_details_request_ids == {REQUEST_ID, OTHER_REQUEST_ID}

    with caplog.at_level("CRITICAL"):
        await accumulate_gateway_metrics([_metric("c" * 36)])

    assert "spill backlog is full" in caplog.text
    # The dropped batch released its id; the queued one is still owned.
    assert gateway_details_request_ids == {REQUEST_ID, "c" * 36}

    release.set()
    await _wait_for_spill_writer()

    assert _spill_path(spill_dir, 1).exists()
    assert gateway_details_request_ids == {"c" * 36}
    assert mc._spill_pending_rows == 0


@pytest.mark.asyncio
async def test_stop_timeout_releases_the_queued_spill_ids(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    started = threading.Event()
    release = threading.Event()
    real = mc._spill_dropped_details

    def blocked_write(dropped):
        started.set()
        release.wait(timeout=5)
        return real(dropped)

    monkeypatch.setattr(mc, "_spill_dropped_details", blocked_write)

    await accumulate_gateway_metrics([_metric(REQUEST_ID), _metric(OTHER_REQUEST_ID)])
    while not started.is_set():
        await asyncio.sleep(0)
    # Queue a second batch behind the blocked write.
    await accumulate_gateway_metrics([_metric("c" * 36)])
    assert mc._spill_pending_rows == 2
    assert gateway_details_request_ids == {REQUEST_ID, OTHER_REQUEST_ID, "c" * 36}

    await mc.stop_usage_details_spill_writer(timeout=0.01)

    # The in-flight and queued batches are released; the buffered row remains.
    assert gateway_details_request_ids == {"c" * 36}
    assert mc._spill_pending_rows == 0
    release.set()


@pytest.mark.asyncio
async def test_start_releases_ids_left_by_a_dead_writer(spill_dir):
    queue = asyncio.Queue()
    queue.put_nowait([_metric(REQUEST_ID)])
    mc._spill_pending = queue
    mc._spill_pending_rows = 1
    mc._spill_writing_batch = [_metric(OTHER_REQUEST_ID)]
    gateway_details_request_ids.update({REQUEST_ID, OTHER_REQUEST_ID})
    mc._spill_writer_task = None

    await mc.start_usage_details_spill_writer()

    assert gateway_details_request_ids == set()
    assert mc._spill_pending_rows == 0
    assert mc._spill_writing_batch is None
    await mc.stop_usage_details_spill_writer()


@pytest.mark.asyncio
async def test_an_undeletable_orphan_sidecar_reserves_its_sequence(
    spill_dir, db, monkeypatch
):
    sidecar = spill_dir / "spill-1.jsonl.offset"
    sidecar.write_text("999")
    real_unlink = Path.unlink

    def stubborn_unlink(self, *args, **kwargs):
        if self.name == "spill-1.jsonl.offset":
            raise OSError(1, "permission denied")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", stubborn_unlink)

    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True
    assert sidecar.exists()
    assert mc._spill_next_seq == 2

    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await _wait_for_spill_writer()

    assert _spill_path(spill_dir, 2).exists()
    assert not _spill_path(spill_dir, 1).exists()


@pytest.mark.asyncio
async def test_a_failed_flush_does_not_attempt_spill_replay(spill_dir, db, monkeypatch):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])

    async def failing_store(rollups, details):
        raise RuntimeError("database is down")

    monkeypatch.setattr(mc, "store_usage_metrics", failing_store)
    replay = AsyncMock()
    monkeypatch.setattr(mc, "replay_usage_details_spill", replay)

    await flush_gateway_metrics()

    replay.assert_not_awaited()
    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]

    monkeypatch.setattr(mc, "store_usage_metrics", AsyncMock())
    await flush_gateway_metrics()

    replay.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_final_unlink_does_not_replay_after_restart(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    real_unlink = Path.unlink

    def stubborn_unlink(self, *args, **kwargs):
        if self.name == "spill-1.jsonl":
            raise OSError(1, "permission denied")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", stubborn_unlink)

    assert await mc.replay_usage_details_spill() == 1
    assert path.exists()
    assert int(mc._spill_offset_path(path).read_text()) == path.stat().st_size

    # A clean restart sees EOF and skips the already-committed batch.
    gateway_details_buffer.clear()
    gateway_details_request_ids.clear()
    gateway_metrics_buffer.clear()
    mc._spill_files = []
    mc._spill_total_bytes = 0
    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True

    # The undeletable file stays tracked and counted so the cap still holds.
    assert [spill_file.seq for spill_file in mc._spill_files] == [1]
    assert mc._spill_files[0].offset == path.stat().st_size
    assert mc._spill_total_bytes == path.stat().st_size
    assert await mc.replay_usage_details_spill() == 0
    assert [row.request_id for row in await _details(db)] == [REQUEST_ID]
    # The data file and its sidecar stay together until the unlink works.
    assert path.exists()
    assert mc._spill_offset_path(path).exists()


def test_configure_sets_the_spill_byte_total(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    second = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])

    assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert mc._spill_total_bytes == first.stat().st_size + second.stat().st_size


@pytest.mark.asyncio
async def test_spill_byte_total_tracks_insert_and_delete(spill_dir, monkeypatch):
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    second = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    first_size = first.stat().st_size
    second_size = second.stat().st_size
    _track_spill_files(
        mc._SpillFile(seq=1, path=first, size=first_size),
        mc._SpillFile(seq=2, path=second, size=second_size),
    )
    mc._spill_next_seq = 3
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", 2 * second_size)
    before = mc._spill_total_bytes

    await accumulate_gateway_metrics([_metric("c" * 36)])
    await accumulate_gateway_metrics([_metric("d" * 36)])
    await _wait_for_spill_writer()

    third_size = _spill_path(spill_dir, 3).stat().st_size
    assert mc._spill_total_bytes == before - first_size + third_size
    assert mc._spill_total_bytes == sum(
        spill_file.size for spill_file in mc._spill_files
    )


@pytest.mark.asyncio
async def test_a_failed_ring_deletion_keeps_the_byte_total(spill_dir, monkeypatch):
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    _track_spill_files(mc._SpillFile(seq=1, path=first, size=first.stat().st_size))
    mc._spill_next_seq = 2
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", first.stat().st_size)
    before = mc._spill_total_bytes
    monkeypatch.setattr(mc, "_remove_spill_file", lambda spill_file: False)

    await accumulate_gateway_metrics([_metric("b" * 36)])
    await accumulate_gateway_metrics([_metric("c" * 36)])

    assert mc._spill_total_bytes == before
    assert mc._spill_files[0].path == first


def test_an_undeletable_offset_tmp_reserves_its_sequence(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill" / "server"
    spill_dir.mkdir(parents=True)
    tmp = spill_dir / "spill-1.jsonl.offset.tmp"
    tmp.write_text("10")
    real_unlink = Path.unlink

    def stubborn_unlink(self, *args, **kwargs):
        if self.name == "spill-1.jsonl.offset.tmp":
            raise OSError(1, "permission denied")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", stubborn_unlink)

    with caplog.at_level("WARNING"):
        assert mc.configure_usage_details_spill(str(tmp_path), "server") is True

    assert tmp.exists()
    assert mc._spill_next_seq == 2
    assert "incomplete usage-details spill file" not in caplog.text


def test_persist_spill_offset_uses_the_tmp_name_the_scan_expects(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    path = tmp_path / "spill-1.jsonl"
    path.write_bytes(b"x")
    mc._usage_details_spill_dir = tmp_path
    spill_file = mc._SpillFile(seq=1, path=path, size=1)

    assert mc._persist_spill_offset(spill_file, 1) is True

    assert (tmp_path / "spill-1.jsonl.offset").read_text() == "1"
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_concurrent_starts_create_one_writer(spill_dir, monkeypatch):
    calls = []
    real_loop = mc._spill_writer_loop

    async def counting_loop(queue):
        calls.append(queue)
        await real_loop(queue)

    monkeypatch.setattr(mc, "_spill_writer_loop", counting_loop)

    await asyncio.gather(
        mc.start_usage_details_spill_writer(),
        mc.start_usage_details_spill_writer(),
    )

    assert len(calls) == 1
    await mc.stop_usage_details_spill_writer()


@pytest.mark.asyncio
async def test_an_undeletable_consumed_file_stays_accounted_and_does_not_block(
    spill_dir, db, monkeypatch
):
    first = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    second = _write_spill_file(spill_dir, 2, [_metric(OTHER_REQUEST_ID)])
    mc._spill_offset_path(first).write_text(str(first.stat().st_size))
    real_unlink = Path.unlink

    def stubborn_unlink(self, *args, **kwargs):
        if self.name == "spill-1.jsonl":
            raise OSError(1, "permission denied")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", stubborn_unlink)

    assert mc.configure_usage_details_spill(str(spill_dir.parents[1]), "test") is True
    assert [spill_file.seq for spill_file in mc._spill_files] == [1, 2]
    assert mc._spill_total_bytes == first.stat().st_size + second.stat().st_size

    assert await mc.replay_usage_details_spill() == 1

    assert [row.request_id for row in await _details(db)] == [OTHER_REQUEST_ID]
    assert first.exists()
    assert not second.exists()
    assert mc._spill_total_bytes == first.stat().st_size

    monkeypatch.setattr(Path, "unlink", real_unlink)
    mc._spill_files[0].delete_retry_at = 0.0
    assert await mc.replay_usage_details_spill() == 0

    assert not first.exists()
    assert mc._spill_files == []
    assert mc._spill_total_bytes == 0


def test_a_spill_that_cannot_fit_is_rejected_before_evicting(spill_dir, monkeypatch):
    pinned_path = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    unpinned_path = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    pinned = mc._SpillFile(seq=1, path=pinned_path, size=90, in_use=True)
    unpinned = mc._SpillFile(seq=2, path=unpinned_path, size=10)
    _track_spill_files(pinned, unpinned)
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", 100)

    assert mc._make_spill_room(20) is False

    assert unpinned_path.exists()
    assert mc._spill_total_bytes == 100


@pytest.mark.asyncio
async def test_replay_drains_several_small_files_in_one_tick(
    spill_dir, db, monkeypatch
):
    paths = [_write_spill_file(spill_dir, i, [_metric(f"r{i}")]) for i in range(1, 4)]
    _track_spill_files(
        *[
            mc._SpillFile(seq=i, path=path, size=path.stat().st_size)
            for i, path in enumerate(paths, 1)
        ]
    )
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_REPLAY_BATCH_SIZE", 3)

    assert await mc.replay_usage_details_spill() == 3

    assert all(not path.exists() for path in paths)
    assert len(await _details(db)) == 3


@pytest.mark.asyncio
async def test_replay_caps_files_per_tick(spill_dir, db, monkeypatch):
    paths = [_write_spill_file(spill_dir, i, [_metric(f"r{i}")]) for i in range(1, 4)]
    _track_spill_files(
        *[
            mc._SpillFile(seq=i, path=path, size=path.stat().st_size)
            for i, path in enumerate(paths, 1)
        ]
    )
    monkeypatch.setattr(mc, "_REPLAY_MAX_FILES_PER_TICK", 2)

    assert await mc.replay_usage_details_spill() == 2

    assert not paths[0].exists()
    assert not paths[1].exists()
    assert paths[2].exists()


def test_consumed_files_are_deleted_before_retained_files(spill_dir, monkeypatch):
    retained = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    consumed = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    consumed_size = consumed.stat().st_size
    retained_size = retained.stat().st_size
    _track_spill_files(
        mc._SpillFile(seq=1, path=retained, size=retained_size),
        mc._SpillFile(seq=2, path=consumed, size=consumed_size, offset=consumed_size),
    )
    monkeypatch.setattr(
        mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", consumed_size + retained_size
    )

    assert mc._make_spill_room(retained_size) is True

    assert retained.exists()
    assert not consumed.exists()
    assert mc._spill_total_bytes == retained_size


def test_a_failed_delete_is_logged_once_and_retried_later(
    spill_dir, monkeypatch, caplog
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    size = path.stat().st_size
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=size, offset=size))
    real_unlink = Path.unlink
    attempts = []

    def stubborn_unlink(self, *args, **kwargs):
        if self.name == "spill-1.jsonl":
            attempts.append(self)
            raise OSError(1, "permission denied")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", stubborn_unlink)

    with caplog.at_level("WARNING"):
        assert mc._claim_spill_file() is None
        assert mc._claim_spill_file() is None

    assert len(attempts) == 1
    assert caplog.text.count("Could not remove usage-details spill file") == 1
    assert mc._spill_files[0].delete_failed is True
    assert mc._spill_files[0].delete_retry_at > time.monotonic()


def test_an_undeletable_consumed_file_is_pinned_with_the_retained_bytes(
    spill_dir, monkeypatch
):
    consumed_path = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    retained_path = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    _track_spill_files(
        mc._SpillFile(
            seq=1,
            path=consumed_path,
            size=60,
            offset=60,
            delete_failed=True,
            delete_warned=True,
        ),
        mc._SpillFile(seq=2, path=retained_path, size=40),
    )
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", 100)

    assert mc._make_spill_room(50) is False

    assert consumed_path.exists()
    assert retained_path.exists()
    assert [spill_file.seq for spill_file in mc._spill_files] == [1, 2]
    assert mc._spill_total_bytes == 100


@pytest.mark.asyncio
async def test_a_cancelled_flusher_does_not_leave_a_file_in_use(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    _track_spill_files(mc._SpillFile(seq=1, path=path, size=path.stat().st_size))
    started = threading.Event()
    claimed = threading.Event()
    real_claim = mc._claim_spill_file

    def blocking_claim():
        started.set()
        spill_file = real_claim()
        claimed.set()
        return spill_file

    monkeypatch.setattr(mc, "_claim_spill_file", blocking_claim)

    mc._spill_disk_lock.acquire()
    try:
        replay = asyncio.create_task(mc.replay_usage_details_spill())
        while not started.is_set():
            await asyncio.sleep(0)
        replay.cancel()
        await asyncio.gather(replay, return_exceptions=True)
    finally:
        mc._spill_disk_lock.release()

    for _ in range(500):
        if claimed.is_set():
            break
        await asyncio.sleep(0.01)
    assert claimed.is_set()
    for _ in range(500):
        if not mc._spill_files[0].in_use:
            break
        await asyncio.sleep(0.01)
    assert mc._spill_files[0].in_use is False


def test_a_payload_that_already_fits_does_not_scan_the_ring(spill_dir, monkeypatch):
    class NoScanList(list):
        def __iter__(self):
            raise AssertionError(
                "the ring must not be scanned when the payload already fits"
            )

    path = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    mc._spill_files = NoScanList([mc._SpillFile(seq=1, path=path, size=50)])
    mc._spill_total_bytes = 50
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_MAX_BYTES", 100)

    assert mc._make_spill_room(20) is True

    assert path.exists()
