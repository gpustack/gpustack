"""``GET /v2/models?scaling_mode=`` and its watch-stream mirror.

The SQL and the Python mirror are two implementations of one filter, so they
have to admit the same rows, whichever way "no policy" is stored.
"""

from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes.model_common import (
    ScalingModeFilterEnum,
    scaling_mode_condition,
    scaling_mode_stream_filter,
)
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ScalingSchedule,
    SourceEnum,
)

RULE = {"start_cron": "0 9 * * *", "duration_seconds": 60, "replicas": 2}
ROWS = {
    "plain": (None, None),
    "policy-off": (AutoscalingPolicy(), None),
    "auto": (AutoscalingPolicy(enabled=True), None),
    "auto-paused": (AutoscalingPolicy(enabled=True, paused=True), None),
    "off-but-paused": (AutoscalingPolicy(paused=True), None),
    "schedule": (
        None,
        ScalingSchedule(enabled=True, baseline_replicas=1, rules=[RULE]),
    ),
    "schedule-off": (None, ScalingSchedule(enabled=False, rules=[RULE])),
    # The schedule is only a floor there.
    "auto-with-schedule": (
        AutoscalingPolicy(enabled=True),
        ScalingSchedule(enabled=True, baseline_replicas=1, rules=[RULE]),
    ),
}
EXPECTED = {
    None: {*ROWS, "json-null", "padded-auto"},
    ScalingModeFilterEnum.AUTOSCALING: {
        "auto",
        "auto-paused",
        "padded-auto",
        "auto-with-schedule",
    },
    ScalingModeFilterEnum.AUTOSCALING_PAUSED: {"auto-paused"},
    ScalingModeFilterEnum.SCHEDULED: {"schedule"},
    ScalingModeFilterEnum.MANUAL: {
        "plain",
        "policy-off",
        "off-but-paused",
        "schedule-off",
        "json-null",
    },
}


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Model.__table__.create)
    async with AsyncSession(engine) as s:
        for name, (policy, schedule) in {
            **ROWS,
            "json-null": (None, None),
            "padded-auto": (None, None),
        }.items():
            s.add(
                Model(
                    name=name,
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/repo",
                    owner_principal_id=1,
                    autoscaling_policy=policy,
                    scaling_schedule=schedule,
                )
            )
        await s.commit()
        await s.exec(
            text(
                "UPDATE models SET autoscaling_policy = 'null', "
                "scaling_schedule = 'null' WHERE name = 'json-null'"
            )
        )
        await s.exec(
            text(
                "UPDATE models SET autoscaling_policy = '  {\"enabled\": true}', "
                "scaling_schedule = 'null' WHERE name = 'padded-auto'"
            )
        )
        await s.commit()
        yield s
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(EXPECTED))
async def test_the_list_and_the_stream_admit_the_same_rows(session, mode):
    condition = scaling_mode_condition(mode)
    statement = select(Model.name)
    if condition is not None:
        statement = statement.where(condition)
    assert set((await session.exec(statement)).all()) == EXPECTED[mode]
    streamed = {
        name
        for name, (policy, schedule) in ROWS.items()
        if scaling_mode_stream_filter(
            SimpleNamespace(autoscaling_policy=policy, scaling_schedule=schedule), mode
        )
    }
    assert streamed == EXPECTED[mode] - {"json-null", "padded-auto"}


def test_a_deletion_passes_every_filter():
    for mode in ScalingModeFilterEnum:
        assert scaling_mode_stream_filter(SimpleNamespace(id=1), mode)


@pytest.mark.parametrize(
    "dialect, expression",
    [
        (postgresql.dialect(), "autoscaling_policy ->> "),
        (mysql.dialect(), "JSON_UNQUOTE(JSON_EXTRACT(models.autoscaling_policy"),
    ],
)
def test_the_condition_reads_the_flag_as_text(dialect, expression):
    condition = scaling_mode_condition(ScalingModeFilterEnum.AUTOSCALING)
    assert expression in str(condition.compile(dialect=dialect))


def test_opengauss_can_run_the_condition():
    """It fails on an element of a JSON null, and takes an empty string for NULL."""
    condition = scaling_mode_condition(ScalingModeFilterEnum.MANUAL)
    options = {"literal_binds": True}
    sql = str(condition.compile(dialect=postgresql.dialect(), compile_kwargs=options))
    reads = sql.count("->>")
    assert reads == 2
    assert sql.count("ltrim(CAST(") == reads
    assert sql.count("LIKE '{%%') THEN CAST(") == reads
    assert "''" not in sql
