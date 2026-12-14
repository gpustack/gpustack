"""Request accounting for measured points and their sampling boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from gpustack.schemas.benchmark import BenchmarkMetrics


def _request_field(point: dict | BenchmarkMetrics, name: str) -> Any:
    return point.get(name) if isinstance(point, dict) else getattr(point, name, None)


def _termination(point: dict | BenchmarkMetrics) -> Optional[dict]:
    raw = _request_field(point, "raw_metrics")
    if not isinstance(raw, dict):
        return None
    termination = raw.get("termination")
    if termination is None:
        # A single wrapped point identifies the representative unambiguously.
        benchmarks = raw.get("benchmarks")
        if isinstance(benchmarks, list) and len(benchmarks) == 1:
            benchmark = benchmarks[0]
            if isinstance(benchmark, dict):
                termination = benchmark.get("termination")
    return termination if isinstance(termination, dict) else None


def cancelled_at_boundary(point: dict | BenchmarkMetrics) -> int:
    """Return verified sampling cancellations without excluding server errors."""
    termination = _termination(point)
    if termination is None or termination.get("reason") != "min_requests":
        return 0
    cancelled = termination.get("cancelled_at_boundary")
    if not isinstance(cancelled, int) or isinstance(cancelled, bool):
        return 0
    incomplete = _request_field(point, "request_incomplete") or 0
    available = (_request_field(point, "request_total") or 0) - (
        (_request_field(point, "request_successful") or 0)
        + (_request_field(point, "request_errored") or 0)
    )
    return cancelled if 0 <= cancelled <= min(incomplete, available) else 0


def unplanned_incomplete(point: dict | BenchmarkMetrics) -> int:
    """Count incomplete requests that still indicate a partial failure."""
    return max(
        0,
        (_request_field(point, "request_incomplete") or 0)
        - cancelled_at_boundary(point),
    )


def success_rate(point: dict | BenchmarkMetrics) -> Optional[float]:
    """Return evaluated success fraction, or None when no requests are evaluable."""
    total = (_request_field(point, "request_total") or 0) - cancelled_at_boundary(point)
    if total <= 0:
        return None
    return (_request_field(point, "request_successful") or 0) / total
