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

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from gpustack.mixins.active_record import _REPLAY_END
from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
from gpustack.server.bus import Event, EventBus, EventType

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


@pytest.mark.asyncio
async def test_streaming_strips_non_public_and_retyped_changed_fields(monkeypatch):
    """SSE changed_fields omits non-public columns and retyped secret fields."""
    from gpustack.schemas.clusters import CloudCredential, ClusterProvider
    from gpustack.schemas.model_provider import (
        ModelProvider,
        ModelProviderTypeEnum,
        OpenAIConfig,
    )

    cred = CloudCredential(
        id=1,
        name="prod-aws",
        provider=ClusterProvider.DigitalOcean,
        key="AKIA_PUBLIC",
        secret="raw-cloud-secret-value",
        owner_principal_id=10,
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )

    async def fake_cred_subscribe(*args, **kwargs):
        yield Event(
            type=EventType.UPDATED,
            data=cred,
            changed_fields={
                "name": ("old-aws", "prod-aws"),
                "secret": ("old-secret", "raw-cloud-secret-value"),
            },
            id=cred.id,
        )

    monkeypatch.setattr(CloudCredential, "subscribe", fake_cred_subscribe)
    cred_frames = [json.loads(frame) async for frame in CloudCredential.streaming()]
    assert len(cred_frames) == 1
    assert cred_frames[0]["changed_fields"] == {"name": ["old-aws", "prod-aws"]}
    assert "raw-cloud-secret-value" not in json.dumps(cred_frames[0])

    provider = ModelProvider(
        id=2,
        name="openai-prod",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        api_tokens=["sk-raw-provider-secret-123456"],
        owner_principal_id=10,
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )

    async def fake_provider_subscribe(*args, **kwargs):
        yield Event(
            type=EventType.UPDATED,
            data=provider,
            changed_fields={
                "name": ("old-openai", "openai-prod"),
                "api_tokens": (
                    ["sk-old-secret"],
                    ["sk-raw-provider-secret-123456"],
                ),
            },
            id=provider.id,
        )

    monkeypatch.setattr(ModelProvider, "subscribe", fake_provider_subscribe)
    provider_frames = [json.loads(frame) async for frame in ModelProvider.streaming()]
    assert len(provider_frames) == 1
    assert provider_frames[0]["changed_fields"] == {
        "name": ["old-openai", "openai-prod"]
    }
    assert "sk-raw-provider-secret-123456" not in json.dumps(provider_frames[0])


@pytest.mark.asyncio
async def test_streaming_strips_relationship_orms_excluded_fields_and_isolates_dict(
    monkeypatch,
):
    """SSE changed_fields strips ORM relationships, Field(exclude=True) fields,
    ID-only payloads, and avoids sharing a mutable dict with event_transform."""
    from gpustack.schemas.clusters import Cluster, ClusterProvider
    from gpustack.schemas.model_routes import ModelRouteTarget
    from gpustack.schemas.workers import Worker

    worker = Worker(
        id=11,
        name="worker-1",
        hostname="worker-1.local",
        ip="10.0.0.2",
        ifname="eth0",
        port=10150,
        cluster_id=3,
        token="raw-worker-secret-token",
        machine_id="internal-machine-id",
        worker_uuid="internal-worker-uuid",
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )
    cluster = Cluster(
        id=3,
        name="prod-cluster",
        provider=ClusterProvider.Docker,
        registration_token="raw-cluster-reg-token",
        owner_principal_id=10,
        created_at=RETIRED_AT,
        updated_at=RETIRED_AT,
    )

    # 1. Relationship key carrying raw ORM instances must be stripped while
    # public scalar keys stay intact.
    cluster_event = Event(
        type=EventType.UPDATED,
        data=cluster,
        changed_fields={
            "name": ("old-cluster", "prod-cluster"),
            "registration_token": ("old-reg", "raw-cluster-reg-token"),
            "cluster_workers": ([], [worker]),
        },
        id=cluster.id,
    )
    formatted, _, _ = await Cluster._stream_one_event(
        cluster_event, None, None, None, None, None, None
    )
    cluster_payload = json.loads(formatted)
    assert cluster_payload["changed_fields"] == {
        "name": ["old-cluster", "prod-cluster"]
    }
    assert "raw-worker-secret-token" not in formatted
    assert "raw-cluster-reg-token" not in formatted

    # 2. Field(exclude=True) columns on WorkerPublic must be stripped.
    worker_event = Event(
        type=EventType.UPDATED,
        data=worker,
        changed_fields={
            "name": ("worker-0", "worker-1"),
            "machine_id": ("old-mid", "internal-machine-id"),
            "worker_uuid": ("old-uuid", "internal-worker-uuid"),
        },
        id=worker.id,
    )
    worker_formatted, _, _ = await Worker._stream_one_event(
        worker_event, None, None, None, None, None, None
    )
    worker_payload = json.loads(worker_formatted)
    assert worker_payload["changed_fields"] == {"name": ["worker-0", "worker-1"]}
    assert "internal-machine-id" not in worker_formatted
    assert "internal-worker-uuid" not in worker_formatted

    # 3. Relationship key holding a plain-dict projected summary is preserved.
    sanitized_target = ModelRouteTarget._sanitize_public_changed_fields(
        {
            "model": ({}, {"id": 5, "ready_replicas": 2}),
            "provider": (None, worker),
        },
        ModelRouteTarget(id=1, name="t1", route_id=2),
    )
    assert sanitized_target == {"model": ({}, {"id": 5, "ready_replicas": 2})}

    # 4. ID-only dict payload strips changed_fields completely.
    assert (
        Cluster._sanitize_public_changed_fields(
            {"registration_token": ("a", "b")}, {"id": 3}
        )
        == {}
    )

    # 5. Mutating public_event.changed_fields inside event_transform does not
    # leak back into the shared source Event.changed_fields.
    original_changed = {"name": ("a", "b")}
    shared_event = Event(
        type=EventType.UPDATED,
        data=_row(),
        changed_fields=original_changed,
        id=7,
    )

    async def mutate_changed_fields(ev: Event):
        ev.changed_fields["injected"] = ("x", "y")

    await GPUInstanceType._stream_one_event(
        shared_event, None, None, None, None, mutate_changed_fields, None
    )
    assert shared_event.changed_fields == {"name": ("a", "b")}


def test_copy_event_data_preserves_private_summary_counts():
    from datetime import datetime, timezone
    from gpustack.mixins.active_record import _copy_event_data
    from gpustack.schemas.clusters import (
        Cluster,
        ClusterPublic,
        WorkerPool,
        WorkerPoolPublic,
    )

    now = datetime.now(timezone.utc)
    cluster = Cluster(
        id=1, name="c1", owner_principal_id=1, created_at=now, updated_at=now
    )
    cluster._workers = 5
    cluster._ready_workers = 4
    cluster._gpus = 32
    cluster._models = 2

    copied_cluster = _copy_event_data(cluster)
    public_cluster = ClusterPublic.model_validate(copied_cluster)
    assert public_cluster.workers == 5
    assert public_cluster.ready_workers == 4
    assert public_cluster.gpus == 32
    assert public_cluster.models == 2

    pool = WorkerPool(
        id=2,
        name="p1",
        cluster_id=1,
        owner_principal_id=1,
        instance_type="gpu-1",
        os_image="ubuntu-22.04",
        image_name="gpustack/gpustack:dev",
        created_at=now,
        updated_at=now,
    )
    pool._workers = 3
    pool._ready_workers = 2

    copied_pool = _copy_event_data(pool)
    public_pool = WorkerPoolPublic.model_validate(copied_pool)
    assert public_pool.workers == 3
    assert public_pool.ready_workers == 2


@pytest.mark.asyncio
async def test_heartbeat_wheel_delivers_heartbeats_and_cleans_up_task(monkeypatch):
    import asyncio
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import Subscriber

    monkeypatch.setattr(ar, "_HEARTBEAT_TICK_SECONDS", 0.01)
    monkeypatch.setattr(ar, "_HEARTBEAT_INTERVAL_SECONDS", 0.03)

    loop = asyncio.get_running_loop()
    wheel = ar._HeartbeatWheel(loop)
    sub = Subscriber(topic="test", source="unit")

    wheel.register(sub)
    assert wheel._task is not None and not wheel._task.done()
    try:
        ev = await asyncio.wait_for(sub.receive(), timeout=1.0)
        assert ev.type == EventType.HEARTBEAT
        assert ev.data is None
    finally:
        wheel.unregister(sub)
        await asyncio.sleep(0)

    assert wheel._task is None
    assert not wheel._deadlines


@pytest.mark.asyncio
async def test_heartbeat_wheel_dedupes_pending_and_skips_closed_subscribers(
    monkeypatch,
):
    import asyncio
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import Subscriber

    monkeypatch.setattr(ar, "_HEARTBEAT_TICK_SECONDS", 0.01)
    monkeypatch.setattr(ar, "_HEARTBEAT_INTERVAL_SECONDS", 0.02)

    loop = asyncio.get_running_loop()
    wheel = ar._HeartbeatWheel(loop)
    idle_sub = Subscriber(topic="test", source="idle")
    closed_sub = Subscriber(topic="test", source="closed")
    closed_sub.close()

    wheel.register(idle_sub)
    wheel.register(closed_sub)
    try:
        await asyncio.sleep(0.08)
        # Only one heartbeat is queued while unread (no duplicate buildup).
        assert idle_sub.queue.qsize() == 1
        assert (await idle_sub.receive()).type == EventType.HEARTBEAT
        assert closed_sub.queue.empty()
    finally:
        wheel.unregister(idle_sub)
        wheel.unregister(closed_sub)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_heartbeat_wheel_reschedules_to_deadline_after_activity(monkeypatch):
    import asyncio
    import time
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import Subscriber

    monkeypatch.setattr(ar, "_HEARTBEAT_TICK_SECONDS", 0.01)
    monkeypatch.setattr(ar, "_HEARTBEAT_INTERVAL_SECONDS", 0.08)

    loop = asyncio.get_running_loop()
    wheel = ar._HeartbeatWheel(loop)
    sub = Subscriber(topic="test", source="reschedule")
    wheel.register(sub)
    try:
        await asyncio.sleep(0.03)
        activity_at = time.monotonic()
        wheel.mark_activity(sub)

        ev = await asyncio.wait_for(sub.receive(), timeout=1.0)
        elapsed = time.monotonic() - activity_at
        assert ev.type == EventType.HEARTBEAT
        # Should fire near 1x interval (~0.08s), not wait a full second cycle (~0.16s).
        assert 0.06 <= elapsed <= 0.12
    finally:
        wheel.unregister(sub)
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("filter_period", [0.025, 0.065])
async def test_streaming_heartbeats_not_starved_by_periodic_filtered_events(
    monkeypatch, filter_period
):
    """Periodic events filtered out by streaming() must not reset the
    heartbeat deadline or starve idle clients of heartbeat frames."""
    import asyncio
    import time
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import EventBus

    interval = 0.06
    monkeypatch.setattr(ar, "_HEARTBEAT_TICK_SECONDS", 0.01)
    monkeypatch.setattr(ar, "_HEARTBEAT_INTERVAL_SECONDS", interval)
    monkeypatch.setattr(ar, "_HEARTBEAT_WHEELS", ar.weakref.WeakKeyDictionary())

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(
        GPUInstanceType, "cached_all", classmethod(lambda cls, **kw: _async_list([]))
    )

    stream = GPUInstanceType.streaming(filter_func=lambda row: row.cluster_id == 999)
    frames = []
    timestamps = []
    stop_publishing = asyncio.Event()

    async def publish_filtered():
        while not stop_publishing.is_set():
            await bus.publish(
                GPUInstanceType.__name__.lower(),
                Event(type=EventType.UPDATED, data=_row(cluster_id=1)),
            )
            await asyncio.sleep(filter_period)

    pub_task = asyncio.create_task(publish_filtered())
    start = time.monotonic()
    try:
        async for frame in stream:
            frames.append(frame)
            timestamps.append(time.monotonic())
            if len(frames) >= 3:
                break
    finally:
        stop_publishing.set()
        await pub_task
        await stream.aclose()

    assert frames == ["\n\n", "\n\n", "\n\n"]
    gaps = [timestamps[0] - start] + [
        timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))
    ]
    assert all(
        gap <= interval * 2.0 for gap in gaps
    ), f"heartbeat gaps too large: {gaps}"


async def _async_list(items):
    return items


@pytest.mark.asyncio
async def test_cache_service_instances_worker_id_zero_leaves_route_key_unset(
    monkeypatch,
):
    from types import SimpleNamespace
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import cache_service_instances as route
    from gpustack.schemas.common import ListParams
    from gpustack.schemas.principals import PrincipalType

    captured = {}

    def fake_tenant_streaming(model, ctx, **kwargs):
        captured.update(kwargs)

        async def _empty():
            if False:
                yield ""

        return _empty()

    monkeypatch.setattr(route, "tenant_streaming", fake_tenant_streaming)
    ctx = TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER, is_admin=True),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    await route.get_cache_service_instances(
        ctx=ctx,
        params=ListParams(watch=True),
        worker_id=0,
    )
    assert captured["fields"] == {}
    assert captured["route_key"] is None


@pytest.mark.asyncio
async def test_tenant_streaming_honors_explicit_route_key_with_delete_tracking(
    monkeypatch,
):
    from types import SimpleNamespace
    from gpustack.api.streaming import tenant_streaming
    from gpustack.api.tenant import TenantContext
    from gpustack.schemas.cache_services import CacheServiceInstance
    from gpustack.schemas.principals import PrincipalType

    captured = []

    async def fake_subscribe(**kwargs):
        captured.append(kwargs)
        if False:
            yield None

    monkeypatch.setattr(CacheServiceInstance, "subscribe", fake_subscribe)

    worker_ctx = TenantContext(
        user=SimpleNamespace(id=10, kind=PrincipalType.SYSTEM, is_admin=False),
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=7,
        scoped_cluster_owner_id=3,
    )
    _ = [
        frame
        async for frame in tenant_streaming(
            CacheServiceInstance,
            worker_ctx,
            fields={"worker_id": 42},
            visibility_filter=lambda _row: True,
            send_delete_for_previously_delivered=True,
            route_key=("worker_id", 42),
        )
    ]
    assert captured[-1]["route_key"] == ("worker_id", 42)


@pytest.mark.asyncio
async def test_subscribe_yields_the_replay_end_marker_after_the_snapshot(
    monkeypatch,
):
    bus = EventBus()
    monkeypatch.setattr("gpustack.mixins.active_record.event_bus", bus)
    monkeypatch.setattr(GPUInstanceType, "cached_all", AsyncMock(return_value=[_row()]))

    events = GPUInstanceType.subscribe(source="test", mark_replay_end=True)
    try:
        replay = await asyncio.wait_for(anext(events), timeout=1)
        marker = await asyncio.wait_for(anext(events), timeout=1)
    finally:
        await events.aclose()

    assert replay.type is EventType.CREATED
    assert marker is _REPLAY_END


@pytest.mark.asyncio
async def test_subscribe_omits_the_marker_by_default(monkeypatch):
    bus = EventBus()
    monkeypatch.setattr("gpustack.mixins.active_record.event_bus", bus)
    monkeypatch.setattr(GPUInstanceType, "cached_all", AsyncMock(return_value=[_row()]))

    events = GPUInstanceType.subscribe(source="test")
    try:
        assert (await asyncio.wait_for(anext(events), timeout=1)).type is (
            EventType.CREATED
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(anext(events), timeout=0.05)
    finally:
        await events.aclose()


@pytest.mark.asyncio
async def test_streaming_emits_the_wire_marker_between_replay_and_live_events(
    monkeypatch,
):
    async def subscribe(**kwargs):
        assert kwargs["mark_replay_end"] is True
        yield _event(EventType.CREATED, _row())
        yield _REPLAY_END
        yield _event(EventType.UPDATED, _row())

    monkeypatch.setattr(GPUInstanceType, "subscribe", subscribe)
    raw_frames = [
        frame async for frame in GPUInstanceType.streaming(mark_replay_end=True)
    ]
    frames = [json.loads(frame) for frame in raw_frames]

    assert [frame["type"] for frame in frames] == [
        EventType.CREATED.value,
        "REPLAY_END",
        EventType.UPDATED.value,
    ]
    assert frames[1] == {"type": "REPLAY_END"}
    assert raw_frames[1] == '{"type": "REPLAY_END"}\n\n'


@pytest.mark.asyncio
async def test_streaming_does_not_ask_for_the_marker_by_default(monkeypatch):
    captured = {}

    async def subscribe(**kwargs):
        captured.update(kwargs)
        yield _event(EventType.CREATED, _row())

    monkeypatch.setattr(GPUInstanceType, "subscribe", subscribe)
    frames = [json.loads(frame) async for frame in GPUInstanceType.streaming()]

    assert "mark_replay_end" not in captured
    assert [frame["type"] for frame in frames] == [EventType.CREATED.value]
