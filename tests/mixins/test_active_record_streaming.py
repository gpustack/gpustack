"""A soft delete has to reach a ``deleted_at IS NULL`` watch stream.

``streaming(fields={"deleted_at": None})`` means "stream the rows that are
live". Callers read that as a query filter, but ``_match_fields`` re-applies it
to every bus event — and a soft delete is published with ``deleted_at`` already
set (``ActiveRecordMixin.delete`` registers the DELETED event, then stamps the
column), so the one event that says "this row is gone" was the one being
dropped. An open page kept rendering the row until a reload.

``GPUInstanceType`` stands in for every model with the shape; the fix is in the
mixin, so ``clusters``, ``cloud_credentials``, ``model_provider`` and
``organizations`` inherit it.
"""

import json
from datetime import datetime

import pytest

from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
from gpustack.server.bus import Event, EventType

RETIRED_AT = datetime(2020, 1, 1)


def _row(*, cluster_id=1, name="a10g", deleted_at=None):
    row = GPUInstanceType(
        cluster_id=cluster_id,
        name=name,
        spec=GPUInstanceTypeSpec.model_validate({"unitResources": {"ram": "1Mi"}}),
    )
    row.snapshot = row.compute_snapshot()
    row.id = 7
    row.deleted_at = deleted_at
    return row


def _event(event_type, row):
    return Event(type=event_type, data=row)


LIVE_ROWS_ONLY = {"deleted_at": None}


def test_a_soft_delete_reaches_a_live_rows_only_stream():
    # The regression: this returned False, so the client was never told.
    event = _event(EventType.DELETED, _row(deleted_at=RETIRED_AT))
    assert GPUInstanceType._match_fields(event, LIVE_ROWS_ONLY) is True


def test_a_live_row_still_reaches_it():
    # Positive control — the exemption must not be doing all the work.
    event = _event(EventType.CREATED, _row())
    assert GPUInstanceType._match_fields(event, LIVE_ROWS_ONLY) is True


def test_an_update_that_sets_deleted_at_is_still_filtered():
    # Only DELETED is exempt. An UPDATED carrying a set deleted_at is not the
    # "row is gone" notification and stays filtered, as before.
    event = _event(EventType.UPDATED, _row(deleted_at=RETIRED_AT))
    assert GPUInstanceType._match_fields(event, LIVE_ROWS_ONLY) is False


def test_a_soft_delete_outside_the_streams_cluster_is_still_rejected():
    # The exemption is per-key, not per-event: a stream scoped to one cluster
    # must not learn about another cluster's deletions. Exempting the whole
    # fields match on DELETED would leak them.
    event = _event(EventType.DELETED, _row(cluster_id=5, deleted_at=RETIRED_AT))
    assert (
        GPUInstanceType._match_fields(event, {"deleted_at": None, "cluster_id": 3})
        is False
    )


def test_a_soft_delete_under_a_name_filter_still_matches_only_that_name():
    event = _event(EventType.DELETED, _row(name="a10g", deleted_at=RETIRED_AT))
    assert (
        GPUInstanceType._match_fields(event, {"deleted_at": None, "name": "l40s"})
        is False
    )


def test_the_exemption_only_applies_when_the_filter_asks_for_live_rows():
    # ``deleted_at: <timestamp>`` is nobody's filter today, but it would mean
    # "this exact retirement", not "live rows" — so it keeps matching literally
    # rather than waving every deletion through.
    event = _event(EventType.DELETED, _row(deleted_at=RETIRED_AT))
    assert (
        GPUInstanceType._match_fields(event, {"deleted_at": datetime(1999, 1, 1)})
        is False
    )


@pytest.mark.asyncio
async def test_a_definition_change_streams_the_retirement_then_the_replacement(
    monkeypatch,
):
    """End to end over the real ``streaming()``, at the level a client sees.

    A definition change makes the controller retire the active row and insert a
    new one under the same name. Before the fix only the CREATED frame arrived,
    so an open page rendered two rows under one name until reload.
    """
    retired = _row(deleted_at=RETIRED_AT)
    replacement = _row()
    replacement.id = 8

    async def fake_subscribe(*args, **kwargs):
        yield _event(EventType.DELETED, retired)
        yield _event(EventType.CREATED, replacement)

    monkeypatch.setattr(GPUInstanceType, "subscribe", fake_subscribe)

    frames = [
        json.loads(frame)
        async for frame in GPUInstanceType.streaming(fields=LIVE_ROWS_ONLY)
    ]

    # The wire carries EventType's value, not its name: CREATED=1, DELETED=3.
    assert [f["type"] for f in frames] == [
        EventType.DELETED.value,
        EventType.CREATED.value,
    ]
    assert [f["data"]["id"] for f in frames] == [7, 8]
    assert all("changes_unknown" not in frame for frame in frames)


@pytest.mark.asyncio
async def test_seen_row_leaving_query_is_removed_by_id(monkeypatch):
    async def subscribe(**kwargs):
        yield _event(EventType.UPDATED, _row())
        yield _event(EventType.DELETED, _row(name="hidden"))
        yield _event(EventType.DELETED, {"id": 7})
        yield _event(EventType.CREATED, _row())
        yield _event(EventType.DELETED, _row())

    monkeypatch.setattr(GPUInstanceType, "subscribe", subscribe)
    frames = [
        json.loads(frame)
        async for frame in GPUInstanceType.streaming(
            fuzzy_fields={"name": "a10"}, send_delete_for_previously_delivered=True
        )
    ]
    assert [f["type"] for f in frames] == [2, 3, 1, 3]
    assert frames[1]["data"] == {"id": 7}
    assert frames[3]["data"]["name"] == "a10g"


@pytest.mark.asyncio
async def test_seen_id_only_delete_needs_no_row_for_the_predicate(monkeypatch):
    async def subscribe(**kwargs):
        yield _event(EventType.CREATED, _row())
        yield _event(EventType.DELETED, {"id": 7})

    monkeypatch.setattr(GPUInstanceType, "subscribe", subscribe)
    frames = [
        json.loads(frame)
        async for frame in GPUInstanceType.streaming(
            filter_func=lambda row: row.cluster_id == 1,
            send_delete_for_previously_delivered=True,
        )
    ]
    assert frames[-1]["type"] == EventType.DELETED.value
    assert frames[-1]["data"] == {"id": 7}


@pytest.mark.asyncio
async def test_streaming_shares_serialized_frame_for_cacheable_events(monkeypatch):
    from gpustack.server.coordinator import base as coordinator_base

    shared_event = _event(EventType.UPDATED, _row())
    convert_calls = 0
    encode_calls = 0
    orig_convert = GPUInstanceType._convert_to_public_class
    orig_encode = coordinator_base.encode_watch_event

    def counting_convert(cls, data):
        nonlocal convert_calls
        convert_calls += 1
        return orig_convert(data)

    def counting_encode(event):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(event)

    async def subscribe(**kwargs):
        yield shared_event

    monkeypatch.setattr(GPUInstanceType, "subscribe", subscribe)
    monkeypatch.setattr(
        GPUInstanceType, "_convert_to_public_class", classmethod(counting_convert)
    )
    monkeypatch.setattr(
        "gpustack.mixins.active_record.encode_watch_event", counting_encode
    )

    frames_a = [frame async for frame in GPUInstanceType.streaming()]
    frames_b = [frame async for frame in GPUInstanceType.streaming()]
    assert frames_a == frames_b
    assert convert_calls == 1
    assert encode_calls == 1

    # Non-cacheable per-subscriber event_transform must not reuse the shared frame.
    seen_transforms = 0

    async def per_caller_transform(event):
        nonlocal seen_transforms
        seen_transforms += 1

    frames_c = [
        frame
        async for frame in GPUInstanceType.streaming(
            event_transform=per_caller_transform
        )
    ]
    frames_d = [
        frame
        async for frame in GPUInstanceType.streaming(
            event_transform=per_caller_transform
        )
    ]
    assert frames_c == frames_d
    assert seen_transforms == 2


def test_encode_watch_event_matches_jsonable_encoder_wire_format():
    from fastapi.encoders import jsonable_encoder
    from gpustack.server.coordinator.base import encode_watch_event

    row = _row()
    public = GPUInstanceType._convert_to_public_class(row)
    event = Event(
        type=EventType.UPDATED,
        data=public,
        changed_fields={"name": (["old"], ["a10g"])},
        id=row.id,
        changes_unknown=True,
    )
    encoded = encode_watch_event(event)
    assert encoded.endswith("\n\n")
    expected = jsonable_encoder(event, exclude={"changes_unknown"})
    assert json.loads(encoded) == expected


@pytest.mark.asyncio
async def test_tenant_streaming_derives_route_key_for_scoped_callers(monkeypatch):
    from types import SimpleNamespace
    from gpustack.api.streaming import tenant_streaming
    from gpustack.api.tenant import TenantContext
    from gpustack.schemas.models import ModelInstance
    from gpustack.schemas.principals import PrincipalType

    captured = []

    async def fake_subscribe(**kwargs):
        captured.append(kwargs)
        if False:
            yield None

    monkeypatch.setattr(ModelInstance, "subscribe", fake_subscribe)

    worker_ctx = TenantContext(
        user=SimpleNamespace(id=10, kind=PrincipalType.SYSTEM, is_admin=False),
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=7,
        scoped_cluster_owner_id=3,
    )
    _ = [frame async for frame in tenant_streaming(ModelInstance, worker_ctx)]
    assert captured[-1]["route_key"] == ("cluster_id", 7)

    # Explicit worker_id field takes precedence over cluster_id when deletions do
    # not need to escape the filter scope.
    _ = [
        frame
        async for frame in tenant_streaming(
            ModelInstance, worker_ctx, fields={"worker_id": 99}
        )
    ]
    assert captured[-1]["route_key"] == ("worker_id", 99)

    # Custom visibility filters stay unindexed so shared rows are never missed.
    _ = [
        frame
        async for frame in tenant_streaming(
            ModelInstance, worker_ctx, visibility_filter=lambda _row: True
        )
    ]
    assert "route_key" not in captured[-1]


@pytest.mark.asyncio
async def test_watch_frame_cache_preserves_transformed_event_type_and_id():
    async def rewrite_to_delete(ev: Event):
        ev.type = EventType.DELETED
        ev.id = 999

    rewrite_to_delete._cacheable = True
    cache_key = (GPUInstanceType, rewrite_to_delete)
    shared_event = Event(type=EventType.UPDATED, data=_row(), id=7)

    first = await GPUInstanceType._stream_one_event(
        shared_event, None, None, None, None, rewrite_to_delete, cache_key
    )
    second = await GPUInstanceType._stream_one_event(
        shared_event, None, None, None, None, rewrite_to_delete, cache_key
    )
    assert first == second
    assert second[1] == EventType.DELETED
    assert second[2] == 999


@pytest.mark.asyncio
async def test_tenant_streaming_disables_indexing_for_transfer_then_delete_tombstone(
    monkeypatch,
):
    """When ``send_delete_for_previously_delivered=True``, tenant streaming must
    stay unindexed so a row transferred to another org and then deleted with a
    full payload still reaches the original org as an ID-only tombstone."""
    import asyncio
    from types import SimpleNamespace

    from gpustack.api.streaming import tenant_streaming
    from gpustack.api.tenant import TenantContext
    from gpustack.mixins import active_record as ar
    from gpustack.schemas.gpu_instances import GPUInstance, GPUInstanceSpec
    from gpustack.schemas.principals import PrincipalType
    from gpustack.server.bus import EventBus

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(GPUInstance, "cached_all", lambda **_: _async_empty())

    org_a_ctx = TenantContext(
        user=SimpleNamespace(id=100, kind=PrincipalType.USER, is_admin=False),
        is_platform_admin=False,
        current_principal_id=10,
        org_role=None,
    )

    stream = tenant_streaming(
        GPUInstance,
        org_a_ctx,
        send_delete_for_previously_delivered=True,
    )

    received = []

    async def reader():
        async for frame in stream:
            received.append(json.loads(frame))
            if len(received) == 2:
                break

    task = asyncio.create_task(reader())
    await asyncio.sleep(0)

    # Confirm subscription was not placed into an owner_principal_id index.
    topic = GPUInstance.__name__.lower()
    assert topic not in bus._indexed_subscribers

    row_a = GPUInstance(
        id=42,
        name="gpu-x",
        owner_principal_id=10,
        cluster_id=1,
        spec=GPUInstanceSpec(type_="gpu", image="busybox"),
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )
    await bus.publish(topic, Event(type=EventType.CREATED, data=row_a, id=row_a.id))

    row_b = GPUInstance(
        id=42,
        name="gpu-x",
        owner_principal_id=20,
        cluster_id=1,
        spec=GPUInstanceSpec(type_="gpu", image="busybox"),
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )
    await bus.publish(topic, Event(type=EventType.DELETED, data=row_b, id=row_b.id))

    await asyncio.wait_for(task, timeout=2.0)
    await stream.aclose()

    assert [ev["type"] for ev in received] == [
        EventType.CREATED.value,
        EventType.DELETED.value,
    ]
    assert received[1]["data"] == {"id": row_a.id}


async def _async_empty():
    return []
