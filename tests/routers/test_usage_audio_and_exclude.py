from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlmodel import SQLModel, create_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.ext.asyncio import create_async_engine

from gpustack.api import middlewares
from gpustack.api.exceptions import InvalidException
from gpustack.routes.resource_usage import usage_summary
from gpustack.routes.usage import get_usage_breakdown, get_usage_meta
from gpustack.schemas.model_usage import ModelUsage, OperationEnum
from gpustack.schemas.usage import (
    USAGE_METRIC_AUDIO_CHARACTERS,
    USAGE_METRIC_AUDIO_SECONDS,
    UsageBreakdownRequest,
    UsageFilterRequest,
)
from gpustack.schemas.users import User
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _merge_rollup,
    _sanitize_media_units,
    operation_from_path,
)
from gpustack.utils.usage_export import build_export_columns, export_column_keys


def test_usage_filter_request_rejects_both_operations_and_exclude_operations():
    with pytest.raises(ValidationError):
        UsageFilterRequest(
            operations=[OperationEnum.IMAGE_GENERATION],
            exclude_operations=[OperationEnum.VIDEO_GENERATION],
        )


def test_operation_from_path_includes_audio_translations():
    assert (
        operation_from_path("/v1/audio/translations", "POST")
        == OperationEnum.AUDIO_TRANSCRIPTION
    )


def test_sanitize_and_merge_audio_units():
    a = ModelUsageMetrics(model="tts-1", input_characters=-10, input_duration_ms=2500)
    b = ModelUsageMetrics(model="tts-1", input_characters=300, input_duration_ms=1500)
    _sanitize_media_units(a)
    assert a.input_characters == 0
    assert a.input_duration_ms == 2500
    _merge_rollup(a, b)
    assert a.input_characters == 300
    assert a.input_duration_ms == 4000


def test_export_columns_include_audio_metrics():
    keys = export_column_keys(["route"])
    titles = build_export_columns(["route"])
    assert USAGE_METRIC_AUDIO_CHARACTERS in keys
    assert USAGE_METRIC_AUDIO_SECONDS in keys
    assert "Audio Characters" in titles
    assert "Audio Seconds" in titles


def test_middleware_records_audio_speech_characters_and_transcription_duration(
    monkeypatch,
):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)

    user = SimpleNamespace(id=7, username="alice", is_admin=True)

    @app.post("/v1/audio/speech")
    async def tts(request: Request):
        request.state.user = user
        request.state.model = SimpleNamespace(id=11, name="cosyvoice")
        request.state.audio_speech_characters = 42
        return Response(content=b"ID3", media_type="audio/mpeg")

    @app.post("/v1/audio/transcriptions")
    async def stt(request: Request):
        request.state.user = user
        request.state.model = SimpleNamespace(id=12, name="whisper-large-v3")
        return JSONResponse({"text": "hello", "duration": 14.25})

    @app.post("/v1/audio/translations")
    async def translate(request: Request):
        request.state.user = user
        request.state.model = SimpleNamespace(id=12, name="whisper-large-v3")
        return JSONResponse(
            {"text": "hello", "usage": {"type": "duration", "seconds": 8.5}}
        )

    client = TestClient(app)
    assert client.post("/v1/audio/speech").status_code == 200
    assert client.post("/v1/audio/transcriptions").status_code == 200
    assert client.post("/v1/audio/translations").status_code == 200

    assert collect.await_count == 3
    tts_metric = collect.await_args_list[0].args[0][0]
    stt_metric = collect.await_args_list[1].args[0][0]
    tr_metric = collect.await_args_list[2].args[0][0]

    assert tts_metric.operation == OperationEnum.AUDIO_SPEECH
    assert tts_metric.input_characters == 42
    assert tts_metric.input_duration_ms is None

    assert stt_metric.operation == OperationEnum.AUDIO_TRANSCRIPTION
    assert stt_metric.input_characters == 0
    assert stt_metric.input_duration_ms == 14250

    assert tr_metric.operation == OperationEnum.AUDIO_TRANSCRIPTION
    assert tr_metric.input_duration_ms == 8500


@pytest.mark.asyncio
async def test_usage_meta_and_breakdown_exclude_operations_and_audio_metrics(tmp_path):
    db_file = tmp_path / "usage_audio.db"
    sync_engine = create_engine(f"sqlite:///{db_file}")
    SQLModel.metadata.create_all(sync_engine)
    sync_engine.dispose()

    async_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    admin = User(id=1, username="admin", hashed_password="x", is_admin=True)
    ctx = SimpleNamespace(
        current_principal_id=None,
        is_org_owner=False,
        is_org_manager=False,
        org_role=None,
    )

    rows = [
        # Legacy row with operation=NULL (must remain in Tokens view!)
        ModelUsage(
            user_id=1,
            user_name="admin",
            model_id=1,
            model_name="legacy-llm",
            model_route_id=101,
            model_route_name="legacy-llm",
            date=date(2026, 12, 20),
            prompt_token_count=100,
            completion_token_count=50,
            request_count=2,
            operation=None,
        ),
        ModelUsage(
            user_id=1,
            user_name="admin",
            model_id=2,
            model_name="qwen3",
            model_route_id=102,
            model_route_name="qwen3",
            date=date(2026, 12, 20),
            prompt_token_count=300,
            completion_token_count=200,
            request_count=5,
            operation=OperationEnum.CHAT_COMPLETION,
        ),
        ModelUsage(
            user_id=1,
            user_name="admin",
            model_id=3,
            model_name="cosyvoice",
            model_route_id=103,
            model_route_name="cosyvoice",
            date=date(2026, 12, 20),
            prompt_token_count=0,
            completion_token_count=0,
            request_count=4,
            input_characters=1250,
            operation=OperationEnum.AUDIO_SPEECH,
        ),
        ModelUsage(
            user_id=1,
            user_name="admin",
            model_id=4,
            model_name="whisper-v3",
            model_route_id=104,
            model_route_name="whisper-v3",
            date=date(2026, 12, 20),
            prompt_token_count=0,
            completion_token_count=0,
            request_count=3,
            input_duration_ms=45250,
            operation=OperationEnum.AUDIO_TRANSCRIPTION,
        ),
    ]

    async with AsyncSession(async_engine, expire_on_commit=False) as session:
        session.add(admin)
        for row in rows:
            session.add(row)
        await session.commit()

        media_ops = [
            OperationEnum.IMAGE_GENERATION,
            OperationEnum.VIDEO_GENERATION,
            OperationEnum.AUDIO_SPEECH,
            OperationEnum.AUDIO_TRANSCRIPTION,
        ]

        # 1. Tokens view: exclude media operations, keep NULL + chat_completion.
        tokens_meta = await get_usage_meta(
            session=session,
            user=admin,
            ctx=ctx,
            scope="all",
            operations=None,
            exclude_operations=media_ops,
        )
        token_route_labels = {opt.label for opt in tokens_meta.filters.routes}
        assert token_route_labels == {"legacy-llm", "qwen3"}
        metric_keys = {m.key for m in tokens_meta.metrics}
        assert USAGE_METRIC_AUDIO_CHARACTERS in metric_keys
        assert USAGE_METRIC_AUDIO_SECONDS in metric_keys

        tokens_res = await get_usage_breakdown(
            session=session,
            user=admin,
            ctx=ctx,
            request=UsageBreakdownRequest(
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 31),
                group_by=["route"],
                filters=UsageFilterRequest(exclude_operations=media_ops),
            ),
        )
        assert tokens_res.summary.api_requests == 7
        assert tokens_res.summary.total_tokens == 650
        assert {item.route.label for item in tokens_res.items} == {
            "legacy-llm",
            "qwen3",
        }

        # 2. Media view: only audio_speech & audio_transcription.
        audio_ops = [OperationEnum.AUDIO_SPEECH, OperationEnum.AUDIO_TRANSCRIPTION]
        audio_meta = await get_usage_meta(
            session=session,
            user=admin,
            ctx=ctx,
            scope="all",
            operations=audio_ops,
            exclude_operations=None,
        )
        assert {opt.label for opt in audio_meta.filters.routes} == {
            "cosyvoice",
            "whisper-v3",
        }
        # Meta operations declare their domain ("tokens" vs "media") so the UI
        # does not hardcode media operations.
        domains = {opt.key: opt.domain for opt in audio_meta.operations}
        assert domains["chat_completion"] == "tokens"
        assert domains["image_generation"] == "media"
        assert domains["video_generation"] == "media"
        assert domains["audio_speech"] == "media"
        assert domains["audio_transcription"] == "media"

        audio_res = await get_usage_breakdown(
            session=session,
            user=admin,
            ctx=ctx,
            request=UsageBreakdownRequest(
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 31),
                group_by=["route"],
                sort_by="-audio_seconds",
                filters=UsageFilterRequest(operations=audio_ops),
            ),
        )
        assert audio_res.summary.api_requests == 7
        assert audio_res.summary.audio_characters == 1250
        assert audio_res.summary.audio_seconds == 45.25
        assert audio_res.items[0].route.label == "whisper-v3"
        assert audio_res.items[0].audio_seconds == 45.25
        assert audio_res.items[1].route.label == "cosyvoice"
        assert audio_res.items[1].audio_characters == 1250

        # 3. Group by date + operation for stacked media request chart.
        grouped_res = await get_usage_breakdown(
            session=session,
            user=admin,
            ctx=ctx,
            request=UsageBreakdownRequest(
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 31),
                group_by=["date", "operation"],
                sort_by="date",
                filters=UsageFilterRequest(operations=audio_ops),
            ),
        )
        assert {item.operation.value for item in grouped_res.items} == {
            "audio_speech",
            "audio_transcription",
        }

        # 4. /usage/summary honors exclude_operations so media rows that carry
        # tokens or user_ids do not leak into the Summary Tokens totals.
        session.add(
            ModelUsage(
                user_id=99,
                model_id=6,
                model_route_id=25,
                model_name="media-with-tokens",
                provider_name="local",
                access_key="ak-media-tok",
                operation=OperationEnum.VIDEO_GENERATION,
                date=date(2026, 12, 16),
                prompt_token_count=999,
                completion_token_count=111,
                request_count=1,
                media_count=1,
                output_duration_ms=5000,
            )
        )
        await session.commit()

        summary_all = await usage_summary(
            session=session,
            user=admin,
            ctx=ctx,
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 31),
            scope="all",
        )
        summary_tokens_only = await usage_summary(
            session=session,
            user=admin,
            ctx=ctx,
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 31),
            scope="all",
            exclude_operations=",".join(op.value for op in media_ops),
        )
        assert summary_all["total_tokens"] == 650 + 1110
        assert summary_tokens_only["total_tokens"] == 650
        assert summary_tokens_only["token_active_users"] == 1

        # 5. /usage/summary strictly validates exclude_operations values.
        with pytest.raises(InvalidException):
            await usage_summary(
                session=session,
                user=admin,
                ctx=ctx,
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 31),
                scope="all",
                exclude_operations="video_generaton",
            )

        # 6. Legacy NULL-operation image rows with size=auto (media_pixels=0)
        # still credit image_count in breakdown summaries.
        session.add(
            ModelUsage(
                user_id=2,
                model_id=7,
                model_route_id=26,
                model_name="legacy-img-auto",
                model_route_name="legacy-img-auto",
                provider_name="local",
                access_key="ak-img-auto",
                operation=None,
                date=date(2026, 12, 17),
                prompt_token_count=0,
                completion_token_count=0,
                request_count=1,
                media_count=3,
                media_pixels=0,
            )
        )
        await session.commit()
        legacy_img_res = await get_usage_breakdown(
            session=session,
            user=admin,
            ctx=ctx,
            request=UsageBreakdownRequest(
                start_date=date(2026, 12, 17),
                end_date=date(2026, 12, 17),
                group_by=["route"],
            ),
        )
        assert legacy_img_res.summary.image_count == 3
        assert legacy_img_res.summary.image_pixels == 0

    await async_engine.dispose()
