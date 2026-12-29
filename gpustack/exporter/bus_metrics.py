"""Prometheus metrics for the in-process event bus, pulled at scrape time."""

from typing import Dict, Iterator, Tuple

from prometheus_client.registry import Collector
from prometheus_client.core import (
    CounterMetricFamily,
    GaugeMetricFamily,
    Metric,
)

from gpustack.server.bus import event_bus
from gpustack.utils.name import metric_name


def _aggregate_bus_snapshot(
    snapshot: Dict[str, list],
    events_sum: Dict[Tuple[str, str, str, str], int],
) -> Dict[Tuple[str, str], list]:
    """Aggregate subscriber metrics per ``(topic, source)`` into one bucket per key."""
    # Bucket layout: [count, depth_max, capacity, full, saturation_max, latest_keys_max]
    buckets: Dict[Tuple[str, str], list] = {}
    for topic, subs in snapshot.items():
        for sub in subs:
            # A subscriber attached to auxiliary topics (e.g. worker_status)
            # is accounted once under its primary topic so counters stay
            # aligned with unsubscribe retirement and never reset on detach.
            if sub.topic != topic:
                continue
            source = sub.source or ""
            key = (topic, source)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = [0, 0, 0, False, 0.0, 0]
                buckets[key] = bucket
            qsize = sub.queue.qsize()
            maxsize = sub.queue.maxsize
            bucket[0] += 1
            if qsize > bucket[1]:
                bucket[1] = qsize
            if maxsize > bucket[2]:
                bucket[2] = maxsize
            if maxsize > 0 and qsize > 0:
                if qsize >= maxsize:
                    bucket[3] = True
                sat = qsize / maxsize
                if sat > bucket[4]:
                    bucket[4] = sat
            latest_by_key = sub.latest_by_key
            if latest_by_key:
                latest_len = len(latest_by_key)
                if latest_len > bucket[5]:
                    bucket[5] = latest_len
            # Copy the items only when non-empty: ``enqueue`` mutates
            # ``event_counts`` on the event loop while ``/metrics`` collects
            # from the scrape thread, so iterating the live dict can raise
            # "dictionary changed size during iteration".
            event_counts = sub.event_counts
            if event_counts:
                for (kind, event_type_name), c in list(event_counts.items()):
                    ekey = (topic, source, kind.value, event_type_name)
                    events_sum[ekey] = events_sum.get(ekey, 0) + c
    return buckets


class BusMetricsCollector(Collector):
    """Expose event-bus health as Prometheus metrics.

    A ``(topic, source)`` pair does NOT uniquely identify a subscriber:
    every open watch/SSE stream subscribes with ``source="streaming"``, so a
    hot topic routinely carries several subscribers sharing one label set.
    Emitting one series per subscriber would then produce duplicate label sets
    (invalid exposition, see #5902), and adding a per-subscriber label would
    blow up cardinality as ephemeral streams come and go. So metrics are
    aggregated per ``(topic, source)``: the worst-case (max) subscriber for the
    gauges — which is what "is a consumer backpressuring?" cares about — and
    the sum for cumulative event counts. ``bus_subscribers`` additionally gains
    a ``source`` dimension so the collapsed subscriber count stays visible.

    The event counter sum spans both live subscribers and the bus-level
    ``retired_event_counts`` accumulator (counts of already-unsubscribed
    subscribers). Without the retired term, a short-lived source's series
    would drop as streams close and Prometheus would read the drop as a
    counter reset, so ``bus_events_total`` stays monotonic.
    """

    def collect(self) -> Iterator[Metric]:
        subscribers = GaugeMetricFamily(
            metric_name("bus_subscribers"),
            "Number of active bus subscribers per topic and source. "
            "Several may share source=streaming (one per open watch stream).",
            labels=["topic", "source"],
        )
        queue_depth = GaugeMetricFamily(
            metric_name("bus_queue_depth"),
            "Max queue depth at scrape time across subscribers sharing "
            "topic+source (worst-case consumer).",
            labels=["topic", "source"],
        )
        queue_capacity = GaugeMetricFamily(
            metric_name("bus_queue_capacity"),
            "Per-subscriber queue maxsize (identical across subscribers "
            "sharing topic+source).",
            labels=["topic", "source"],
        )
        queue_full = GaugeMetricFamily(
            metric_name("bus_queue_full"),
            "1 if any subscriber sharing topic+source has a full queue at "
            "scrape time, 0 otherwise. A sustained 1 indicates a slow "
            "consumer holding back the bus.",
            labels=["topic", "source"],
        )
        queue_saturation = GaugeMetricFamily(
            metric_name("bus_queue_saturation_ratio"),
            "Max queue depth as a fraction of capacity (qsize / maxsize) "
            "across subscribers sharing topic+source.",
            labels=["topic", "source"],
        )
        latest_keys = GaugeMetricFamily(
            metric_name("bus_subscriber_latest_keys"),
            "Max number of distinct ids pending coalesced UPDATED delivery "
            "(size of latest_by_key) across subscribers sharing topic+source.",
            labels=["topic", "source"],
        )
        events = CounterMetricFamily(
            metric_name("bus_events"),
            "Cumulative event counts summed across subscribers sharing "
            "topic+source. Kinds: received, filtered, coalesced, enqueued, "
            "backpressured (see EventCountKind).",
            labels=["topic", "source", "kind", "event_type"],
        )

        # Copy in case subscribe/unsubscribe races with collection.
        snapshot = {topic: list(subs) for topic, subs in event_bus.subscribers.items()}

        # Seed with the counts of already-unsubscribed subscribers so the
        # counter never drops when a subscriber departs. list() copies in
        # case unsubscribe folds a new entry in mid-collection.
        events_sum: Dict[Tuple[str, str, str, str], int] = dict(
            list(event_bus.retired_event_counts.items())
        )
        # Aggregate per (topic, source) so subscribers sharing a label set
        # (notably source="streaming", one per open watch stream) collapse to
        # a single series instead of emitting duplicate lines.
        buckets = _aggregate_bus_snapshot(snapshot, events_sum)

        for (topic, source), bucket in buckets.items():
            subscribers.add_metric([topic, source], bucket[0])
            queue_depth.add_metric([topic, source], bucket[1])
            queue_capacity.add_metric([topic, source], bucket[2])
            queue_full.add_metric([topic, source], 1.0 if bucket[3] else 0.0)
            queue_saturation.add_metric([topic, source], bucket[4])
            latest_keys.add_metric([topic, source], bucket[5])

        for (topic, source, kind, event_type_name), total in events_sum.items():
            events.add_metric([topic, source, kind, event_type_name], total)

        yield subscribers
        yield queue_depth
        yield queue_capacity
        yield queue_full
        yield queue_saturation
        yield latest_keys
        yield events
