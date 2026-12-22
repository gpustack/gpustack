"""Spill and replay of usage-detail rows evicted from the ingest buffer.

The details buffer is capped so a persistent flush failure cannot grow memory
without bound. The rows past the cap used to be dropped, which left a hole in
the audit trail. They are now written to a spill directory and replayed into
``model_usage_details`` after the database accepts a write again.

Replay bypasses the rollup on purpose: the rollup counted the report when it
was first accepted, so replaying through accumulation would bill the request
twice.
"""

import json
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace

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


def _write_spill_file(spill_dir, seq, metrics):
    path = _spill_path(spill_dir, seq)
    path.write_bytes(
        b"".join(metric.model_dump_json().encode("utf-8") + b"\n" for metric in metrics)
    )
    return path


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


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
    mc._SPILL_OVERFLOW_THROTTLE.reset()
    mc._SPILL_WRITE_FAILURE_THROTTLE.reset()
    mc._SPILL_REPLAY_FAILURE_THROTTLE.reset()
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
    assert mc.configure_usage_details_spill(str(tmp_path)) is True
    return tmp_path / "usage-details-spill"


def test_configure_creates_the_default_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")

    assert mc.configure_usage_details_spill(str(tmp_path)) is True
    assert (tmp_path / "usage-details-spill").is_dir()


def test_configure_honors_an_explicit_directory(tmp_path, monkeypatch):
    explicit = tmp_path / "elsewhere"
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", str(explicit))

    assert mc.configure_usage_details_spill(str(tmp_path / "unused")) is True
    assert explicit.is_dir()
    assert not (tmp_path / "unused").exists()


def test_configure_failure_disables_spill(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("a file where a directory should go")

    with caplog.at_level("CRITICAL"):
        assert mc.configure_usage_details_spill(str(blocked)) is False

    assert mc._usage_details_spill_dir is None
    assert "Cannot use the usage-details spill directory" in caplog.text


def test_configure_deletes_incomplete_tmp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_SPILL_DIR", "")
    spill_dir = tmp_path / "usage-details-spill"
    spill_dir.mkdir()
    (spill_dir / "spill-3.jsonl.tmp").write_bytes(b'{"model": "m"}\n')
    (spill_dir / "spill-4.jsonl").write_bytes(
        _metric(REQUEST_ID).model_dump_json().encode("utf-8") + b"\n"
    )

    assert mc.configure_usage_details_spill(str(tmp_path)) is True

    assert not (spill_dir / "spill-3.jsonl.tmp").exists()
    assert [spill_file.seq for spill_file in mc._spill_files] == [4]
    assert mc._spill_next_seq == 5


@pytest.mark.asyncio
async def test_trim_spills_evicted_rows_as_json_lines(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])

    # The buffer stays bounded and the evicted row is on disk, not in memory.
    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert [path.name for path in spill_dir.iterdir()] == ["spill-1.jsonl"]
    (row,) = _jsonl(_spill_path(spill_dir, 1))
    assert row["request_id"] == REQUEST_ID
    assert row["input_token"] == 10
    assert row["output_token"] == 5
    # A spilled row is still inside the dedup window, so a retry is dropped.
    assert gateway_details_request_ids == {REQUEST_ID, OTHER_REQUEST_ID}


@pytest.mark.asyncio
async def test_trim_never_leaves_a_tmp_file_behind(spill_dir, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])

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

    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert list(spill_dir.iterdir()) == []
    # The row is truly gone, so its id has to let a retry through.
    assert gateway_details_request_ids == {OTHER_REQUEST_ID}
    assert "could not be spilled" in caplog.text


@pytest.mark.asyncio
async def test_replay_restores_a_spilled_row_without_recounting_the_rollup(
    spill_dir, db, monkeypatch
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)

    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    # The retry races the flush while the original is already spilled: it is
    # dropped by the request-id window, and the spilled row comes back on
    # replay. The rollup counted the original once and never the retry.
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(REQUEST_ID, input_token=99)])

    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 2
    assert {row.request_id for row in rows} == {REQUEST_ID, OTHER_REQUEST_ID}
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2
    assert rollup.prompt_token_count == 20
    assert rollup.completion_token_count == 10
    assert list(spill_dir.iterdir()) == []
    assert gateway_details_request_ids == set()


@pytest.mark.asyncio
async def test_replay_writes_details_but_never_a_rollup(spill_dir, db):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    mc._spill_files = [mc._SpillFile(seq=1, path=path, size=path.stat().st_size)]

    assert await mc.replay_usage_details_spill() == 1

    rows = await _details(db)
    assert [row.request_id for row in rows] == [REQUEST_ID]
    assert await _rollups(db) == []


@pytest.mark.asyncio
async def test_replay_failure_keeps_the_file_for_the_next_flush(
    spill_dir, db, monkeypatch
):
    path = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    mc._spill_files = [mc._SpillFile(seq=1, path=path, size=path.stat().st_size)]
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
    mc._spill_files = [mc._SpillFile(seq=1, path=path, size=path.stat().st_size)]

    assert await mc.replay_usage_details_spill() == 1

    assert [row.request_id for row in await _details(db)] == [REQUEST_ID]
    assert not path.exists()


@pytest.mark.asyncio
async def test_replay_orders_files_oldest_first(spill_dir, db, monkeypatch):
    first = _write_spill_file(spill_dir, 1, [_metric(REQUEST_ID)])
    second = _write_spill_file(spill_dir, 2, [_metric(OTHER_REQUEST_ID)])
    mc._spill_files = [
        mc._SpillFile(seq=1, path=first, size=first.stat().st_size),
        mc._SpillFile(seq=2, path=second, size=second.stat().st_size),
    ]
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
    mc._spill_files = [mc._SpillFile(seq=1, path=path, size=path.stat().st_size)]
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_REPLAY_BATCH_SIZE", 2)

    assert await mc.replay_usage_details_spill() == 2
    assert path.exists()
    assert [row.request_id for row in await _details(db)] == ["a", "b"]

    assert await mc.replay_usage_details_spill() == 1
    assert not path.exists()
    assert [row.request_id for row in await _details(db)] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_spill_cap_drops_the_oldest_file(spill_dir, monkeypatch, caplog):
    first = _write_spill_file(spill_dir, 1, [_metric("a" * 36)])
    second = _write_spill_file(spill_dir, 2, [_metric("b" * 36)])
    mc._spill_files = [
        mc._SpillFile(seq=1, path=first, size=first.stat().st_size),
        mc._SpillFile(seq=2, path=second, size=second.stat().st_size),
    ]
    mc._spill_next_seq = 3
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    # Room for two of the three files, so the oldest has to go.
    monkeypatch.setattr(
        mc.envs,
        "USAGE_DETAILS_SPILL_MAX_BYTES",
        2 * second.stat().st_size,
    )
    gateway_details_request_ids.update({"a" * 36, "b" * 36})

    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics([_metric("c" * 36)])
        await accumulate_gateway_metrics([_metric("d" * 36)])

    assert not first.exists()
    assert second.exists()
    assert _spill_path(spill_dir, 3).exists()
    assert "spill reached its" in caplog.text
    # The dropped file's ids no longer answer for it.
    assert "a" * 36 not in gateway_details_request_ids
    assert "b" * 36 in gateway_details_request_ids


@pytest.mark.asyncio
async def test_restart_replays_spilled_rows(spill_dir, db, monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(OTHER_REQUEST_ID)])
    assert _spill_path(spill_dir, 1).exists()

    # A restart loses the in-memory buffer, dedup set and file index; the
    # startup scan is what brings the backlog back.
    gateway_details_buffer.clear()
    gateway_details_request_ids.clear()
    gateway_metrics_buffer.clear()
    mc._spill_files = []
    mc._spill_next_seq = 1
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 100000)
    assert mc.configure_usage_details_spill(str(spill_dir.parent)) is True

    await flush_gateway_metrics()

    rows = await _details(db)
    assert [row.request_id for row in rows] == [REQUEST_ID]
    assert list(spill_dir.iterdir()) == []
