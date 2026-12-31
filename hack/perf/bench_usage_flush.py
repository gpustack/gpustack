#!/usr/bin/env python3
"""
Benchmark the gateway usage flush against a real database.

The script migrates a dedicated database, seeds users, API keys, models and
routes, then sends synthetic usage reports through the same buffer and flush the
server and the usage-ingest service run. Each scenario is flushed twice: the
first flush inserts the daily rollup rows it needs, the second one updates them.

For every flush it prints the duration, the Python CPU time, the longest pause of
the event loop and the statements that took the most time, and checks that the
stored rows account for every report.

Use a throwaway database. A database that holds anything but the data of this
script is refused.

```bash
docker run -d --name bench-pg -p 5432:5432 \
  -e POSTGRES_PASSWORD=bench -e POSTGRES_DB=usage_bench postgres:17

uv run python hack/perf/bench_usage_flush.py \
  --database-url postgresql://postgres:bench@127.0.0.1:5432/usage_bench

# 20000 requests over 10000 user and model pairs, all billed to one organization
uv run python hack/perf/bench_usage_flush.py \
  --database-url mysql://root:bench@127.0.0.1:3306/usage_bench \
  --requests 20000 --cells 10000 --single-consumer
```
"""

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import time
from typing import Dict, List
import uuid

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import event, func, inspect, select, update

import gpustack
from gpustack import envs
from gpustack.logging import setup_logging
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import db, metrics_collector
from gpustack.server.init_db import connect_db

USERS = 2000
MODELS = 20
# Apart from the ids the migrations seed.
BASE_ID = 100000
MARKER = "usage-flush-bench"
REPORT_BATCH_SIZE = 1000
INPUT_TOKENS = 500
OUTPUT_TOKENS = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--database-url",
        required=True,
        help="postgresql:// or mysql:// URL of a throwaway database.",
    )
    parser.add_argument(
        "--requests", type=int, default=10000, help="Usage reports per flush."
    )
    parser.add_argument(
        "--cells",
        type=int,
        default=1000,
        help="Distinct user and model pairs, one daily rollup row each "
        f"(at most {USERS * MODELS}).",
    )
    parser.add_argument(
        "--single-consumer",
        action="store_true",
        help="Bill every API key to one principal instead of its own user.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print one JSON object per flush."
    )
    args = parser.parse_args()
    if not 0 < args.cells <= USERS * MODELS:
        parser.error(f"--cells must be between 1 and {USERS * MODELS}")
    if not args.cells <= args.requests <= envs.USAGE_DETAILS_BUFFER_MAX_SIZE:
        parser.error(
            "--requests must be at least --cells and at most the buffer limit "
            f"({envs.USAGE_DETAILS_BUFFER_MAX_SIZE})"
        )
    return args


def migrate(database_url: str) -> None:
    config = AlembicConfig()
    package_dir = Path(gpustack.__file__).parent
    config.set_main_option("script_location", str(package_dir / "migrations"))
    url = re.sub(r"^mysql://", "mysql+pymysql://", database_url)
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")


async def is_seeded() -> bool:
    """Whether an earlier run prepared the database.

    Raises:
        SystemExit: The database holds something else.
    """
    async with db.engine.connect() as conn:
        tables = await conn.run_sync(lambda c: inspect(c).get_table_names())
        if not tables:
            return False
        if Cluster.__tablename__ in tables:
            marker = await conn.scalar(
                select(Cluster.id).where(Cluster.id == BASE_ID, Cluster.name == MARKER)
            )
            if marker is not None:
                return True
    raise SystemExit("The database is not empty. Use one created for this benchmark.")


async def seed() -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    stamps = {"created_at": now, "updated_at": now}
    async with db.async_session() as session:
        session.add_all(
            Principal(
                id=BASE_ID + i,
                kind=PrincipalType.USER,
                name=f"bench-user-{i}",
                source="Local",
                is_admin=False,
                is_active=True,
                **stamps,
            )
            for i in range(USERS)
        )
        await session.flush()
        session.add(
            Cluster(id=BASE_ID, name=MARKER, owner_principal_id=BASE_ID, **stamps)
        )
        await session.flush()
        session.add_all(
            Model(
                id=BASE_ID + i,
                name=f"bench-model-{i}",
                source="huggingface",
                huggingface_repo_id="bench/model",
                distributed_inference_across_workers=True,
                restart_on_error=True,
                cluster_id=BASE_ID,
                owner_principal_id=BASE_ID,
                **stamps,
            )
            for i in range(MODELS)
        )
        await session.flush()
        session.add_all(
            ModelRoute(
                id=BASE_ID + i,
                name=f"bench-model-{i}",
                created_model_id=BASE_ID + i,
                owner_principal_id=BASE_ID,
                **stamps,
            )
            for i in range(MODELS)
        )
        session.add_all(
            ApiKey(
                id=BASE_ID + i,
                name="bench",
                access_key=access_key(i),
                hashed_secret_key=f"bench-{i}",
                user_id=BASE_ID + i,
                owner_principal_id=BASE_ID + i,
                **stamps,
            )
            for i in range(USERS)
        )
        await session.commit()


async def set_consumers(single: bool) -> None:
    owner = BASE_ID if single else ApiKey.user_id
    async with db.async_session() as session:
        await session.exec(
            update(ApiKey).where(ApiKey.id >= BASE_ID).values(owner_principal_id=owner)
        )
        await session.commit()


def access_key(user: int) -> str:
    return f"bench{user:06d}"


def build_reports(requests: int, cells: int):
    now_ms = int(time.time() * 1000)
    reports = []
    for i in range(requests):
        model, user = divmod(i % cells, USERS)
        reports.append(
            metrics_collector.ModelUsageMetrics(
                model=f"bench-model-{model}",
                model_id=BASE_ID + model,
                model_route_id=BASE_ID + model,
                cluster_id=BASE_ID,
                user_id=BASE_ID + user,
                api_key_id=BASE_ID + user,
                access_key=access_key(user),
                input_token=INPUT_TOKENS,
                output_token=OUTPUT_TOKENS,
                total_token=INPUT_TOKENS + OUTPUT_TOKENS,
                completed=True,
                status_code=200,
                started_at=now_ms - 3000,
                completed_at=now_ms,
                ttft_ms=120,
                request_id=str(uuid.uuid4()),
                upstream_response_id=f"chatcmpl-{uuid.uuid4().hex}",
                request_path="/v1/chat/completions",
                request_method="POST",
                attributes={"user-agent": "usage-flush-bench"},
            )
        )
    return reports


class StatementTimer:
    """Count and time the statements by verb and table."""

    def __init__(self) -> None:
        self.stats: Dict[str, List[float]] = defaultdict(lambda: [0, 0.0])
        engine = db.engine.sync_engine
        event.listen(engine, "before_cursor_execute", self._before)
        event.listen(engine, "after_cursor_execute", self._after)

    def _before(self, conn, cursor, statement, parameters, context, executemany):
        conn.info["bench_started"] = time.perf_counter()

    def _after(self, conn, cursor, statement, parameters, context, executemany):
        table = re.search(r"\b(?:FROM|INTO|UPDATE)\s+(\w+)", statement)
        verb = statement.split(None, 1)[0].upper()
        stat = self.stats[f"{verb} {table.group(1)}" if table else verb]
        stat[0] += 1
        stat[1] += time.perf_counter() - conn.info["bench_started"]

    def slowest(self, count: int) -> List[dict]:
        ranked = sorted(self.stats.items(), key=lambda item: -item[1][1])
        return [
            {"statement": name, "count": int(calls), "seconds": round(seconds, 3)}
            for name, (calls, seconds) in ranked[:count]
        ]


async def watch_event_loop(pauses: List[float]) -> None:
    interval = 0.005
    while True:
        started = time.perf_counter()
        await asyncio.sleep(interval)
        pauses.append(time.perf_counter() - started - interval)


async def stored_requests() -> Dict[str, int]:
    async with db.engine.connect() as conn:
        details = await conn.scalar(select(func.count()).select_from(ModelUsageDetails))
        rollups = await conn.scalar(select(func.sum(ModelUsage.request_count)))
    return {"details": int(details), "rollups": int(rollups or 0)}


async def measure_flush(requests: int, cells: int, timer: StatementTimer) -> dict:
    """Flush one batch and return what it took.

    Raises:
        SystemExit: The database does not account for every report.
    """
    before = await stored_requests()
    reports = build_reports(requests, cells)
    for start in range(0, requests, REPORT_BATCH_SIZE):
        await metrics_collector.accumulate_gateway_metrics(
            reports[start : start + REPORT_BATCH_SIZE]
        )

    pauses: List[float] = [0.0]
    watcher = asyncio.create_task(watch_event_loop(pauses))
    await asyncio.sleep(0.02)
    timer.stats.clear()
    cpu, started = time.process_time(), time.perf_counter()
    await metrics_collector.flush_gateway_metrics()
    seconds = time.perf_counter() - started
    cpu = time.process_time() - cpu
    slowest = timer.slowest(4)
    # Let the watcher see a pause that lasted until the end of the flush.
    await asyncio.sleep(0.02)
    watcher.cancel()

    after = await stored_requests()
    written = {name: after[name] - before[name] for name in after}
    if set(written.values()) != {requests}:
        raise SystemExit(f"Flushed {requests} reports, but stored {written}")
    return {
        "requests": requests,
        "cells": cells,
        "seconds": round(seconds, 3),
        "python_cpu_seconds": round(cpu, 3),
        "max_event_loop_pause_ms": round(max(pauses) * 1000),
        "requests_per_second": round(requests / seconds),
        "slowest_statements": slowest,
    }


def report(result: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result), flush=True)
        return
    print(
        "flush {flush}: {seconds:.2f}s ({requests_per_second} requests/s), "
        "python cpu {python_cpu_seconds:.2f}s, "
        "longest event loop pause {max_event_loop_pause_ms}ms".format(**result)
    )
    for item in result["slowest_statements"]:
        print("  {seconds:>8.3f}s  {count:>6}x  {statement}".format(**item))


async def prepare(database_url: str) -> None:
    await connect_db(database_url)
    try:
        if not await is_seeded():
            await asyncio.to_thread(migrate, database_url)
            await seed()
    finally:
        await db.engine.dispose()


async def run(args: argparse.Namespace) -> None:
    await prepare(args.database_url)
    try:
        await set_consumers(args.single_consumer)
        timer = StatementTimer()
        for number in (1, 2):
            result = await measure_flush(args.requests, args.cells, timer)
            report({"flush": number, **result}, args.json)
    finally:
        await db.engine.dispose()


def main() -> None:
    args = parse_args()
    setup_logging()
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
