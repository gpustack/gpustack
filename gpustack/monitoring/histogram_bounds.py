"""Identify quantiles that a histogram cannot resolve."""

import math
from collections import defaultdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from gpustack.schemas.model_metrics import MetricDimensions, MetricSeries, ModelMetric

from .queries import MetricQueryScope, histogram_statistics

QUANTILES = {'p50': 0.5, 'p95': 0.95, 'p99': 0.99}
FIRST_BUCKET_UNRESOLVED = 'histogram_first_bucket_unresolved'
QUANTILE_OUT_OF_RANGE = 'histogram_quantile_out_of_range'
# Covers rounding of summed bucket increases only. A looser tolerance would treat
# neighboring ranks of a large population as equal.
_RANK_TOLERANCE = 1e-12


def histogram_tail(
    profiles: Mapping[object, Mapping[float, float]], *, count: float
) -> Optional[Tuple[float, float]]:
    if not histogram_statistics(profiles, count=count, total=math.nan)[1]:
        return None
    bounds = next(iter(profiles.values()))
    finite = [bound for bound in bounds if math.isfinite(bound)]
    if not finite or max(finite) < 0:
        return None
    ceiling = max(finite)
    return ceiling, sum(profile[ceiling] for profile in profiles.values()) / count


def histogram_lower_bounds(
    profiles: Mapping[object, Mapping[float, float]], *, count: float
) -> Dict[str, float]:
    tail = histogram_tail(profiles, count=count)
    if tail is None:
        return {}
    ceiling, fraction = tail
    return {
        stat: ceiling
        for stat, quantile in QUANTILES.items()
        if quantile > fraction
        and not math.isclose(quantile, fraction, rel_tol=_RANK_TOLERANCE)
    }


def first_bucket_ceiling(
    profiles: Mapping[object, Mapping[float, float]],
) -> Optional[float]:
    """Find the first positive ceiling of a nonnegative histogram."""
    bounds = next(iter(profiles.values()), {})
    bound = min((bound for bound in bounds if bound != 0), default=math.inf)
    return bound if 0 < bound < math.inf else None


def quantile_corrections(
    profiles: Mapping[object, Mapping[float, float]], count: float
) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """Replace percentiles that bucket interpolation misreports.

    A rank inside the first positive bucket is only bounded from above, so
    interpolation reflects the bucket width rather than the observations. A rank
    that lands on a cumulative count is the ceiling of that bucket; rounding can
    otherwise push it past empty buckets into the next populated one.

    Args:
        profiles: Validated cumulative buckets with equal bounds, by source.
        count: Observations across all sources.

    Returns:
        A (value, upper bound) pair for each percentile to replace. The value is
        None when only the bound is known.
    """
    ceiling = first_bucket_ceiling(profiles)
    if ceiling is None or count <= 0:
        return {}
    merged = {
        bound: sum(profile[bound] for profile in profiles.values())
        for bound in sorted(next(iter(profiles.values())))
        if math.isfinite(bound)
    }
    corrections = {}
    for stat, quantile in QUANTILES.items():
        rank = quantile * count
        edge = next(
            (
                b
                for b, below in merged.items()
                if math.isclose(below, rank, rel_tol=_RANK_TOLERANCE)
            ),
            None,
        )
        if edge is not None:
            corrections[stat] = edge, None
        elif merged.get(0, 0) < rank < merged[ceiling]:
            corrections[stat] = None, ceiling
    return corrections


def mark_first_bucket_unresolved(metric: ModelMetric) -> None:
    """Explain upper bounds unless a more serious reason is already set."""
    if metric.reason in (
        None,
        'no_samples',
        'zero_observations',
        QUANTILE_OUT_OF_RANGE,
    ):
        metric.reason = FIRST_BUCKET_UNRESOLVED


def refresh_bound_reason(metric: ModelMetric) -> None:
    """Match a bound reason to the observations left after filtering or merging.

    Reasons unrelated to bounds, such as a failed query, are kept.
    """
    if metric.has_upper_bounds:
        mark_first_bucket_unresolved(metric)
    elif metric.reason in (FIRST_BUCKET_UNRESOLVED, QUANTILE_OUT_OF_RANGE):
        if metric.has_lower_bounds:
            metric.reason = QUANTILE_OUT_OF_RANGE
        else:
            metric.reason = None if metric.observed else 'no_samples'


def group_key(dimensions: MetricDimensions, view: str) -> object:
    role = dimensions.role or ''
    return (role, dimensions.model_instance_id) if view == 'instances' else role


def trend_ceilings(groups: Mapping[object, dict]) -> Dict[object, float]:
    return {
        key: tail[0]
        for key, group in groups.items()
        if not group.get('ambiguous_bounds')
        and (tail := histogram_tail(group['profiles'], count=group['count']))
        is not None
    }


def ceiling_scopes(
    scope: MetricQueryScope, ceilings: Mapping[object, float], buckets: Sequence[dict]
) -> List[Tuple[MetricQueryScope, float, Tuple[str, ...]]]:
    populations = defaultdict(set)
    for key, bound in ceilings.items():
        role, identity = key if isinstance(key, tuple) else (key, None)
        if role in scope.roles:
            ids = (identity,) if identity is not None else scope.instance_ids
            populations[role, bound].update(i for i in ids if i in scope.instance_ids)
    aliases = defaultdict(set)
    for row in buckets:
        label = (row.get('metric') or {}).get('le', '')
        try:
            bound = float(label)
        except (TypeError, ValueError):
            continue
        if math.isfinite(bound):
            aliases[bound].add(label)
    return [
        (
            MetricQueryScope(
                scope.cluster_id,
                scope.model_id,
                tuple(sorted(ids)),
                (role,),
                scope.view,
                scope.launches,
                scope.source_identities,
                scope.sample_start,
            ),
            bound,
            tuple(sorted(aliases[bound])),
        )
        for (role, bound), ids in sorted(populations.items())
        if ids
    ]


def requires_bound_check(
    series: Sequence[MetricSeries], ceilings: Mapping[object, float], view: str
) -> bool:
    return any(
        line.statistic in QUANTILES
        and (bound := ceilings.get(group_key(line.dimensions, view))) is not None
        and any(value is not None and value >= bound for _, value in line.points)
        for line in series
    )


def _cdf_fractions(rows, ceilings, view):
    fractions = {}
    for row in rows:
        labels = row.get('metric') or {}
        role = labels.get('role', '')
        try:
            identity = int(labels['model_instance_id']) if view == 'instances' else None
            key = (role, identity) if view == 'instances' else role
            bound = float(labels['histogram_upper_bound'])
        except (KeyError, TypeError, ValueError):
            continue
        if key not in ceilings or bound != ceilings[key]:
            continue
        for timestamp, value in row.get('values') or []:
            try:
                timestamp, value = float(timestamp), float(value)
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(timestamp)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                continue
            sample = key, timestamp
            if sample in fractions and fractions[sample] != value:
                fractions[sample] = None
            else:
                fractions[sample] = value
    return fractions


def apply_lower_bounds(
    series: Sequence[MetricSeries],
    ceilings: Mapping[object, float],
    rows: Sequence[dict],
    *,
    view: str,
) -> Tuple[bool, bool]:
    fractions = _cdf_fractions(rows, ceilings, view)
    censored, incomplete = False, False
    for line in series:
        quantile, key = QUANTILES.get(line.statistic), group_key(line.dimensions, view)
        bound = ceilings.get(key)
        if quantile is None or bound is None:
            continue
        points, limits = [], []
        for timestamp, value in line.points:
            if value is None or value < bound:
                points.append((timestamp, value))
                continue
            fraction = fractions.get((key, timestamp))
            if fraction is None:
                incomplete = True
                points.append((timestamp, None))
            elif quantile > fraction and not math.isclose(
                quantile, fraction, rel_tol=_RANK_TOLERANCE
            ):
                censored = True
                points.append((timestamp, None))
                limits.append((timestamp, bound))
            else:
                points.append((timestamp, value))
        line.points = points
        line.lower_bounds = limits or None
    return censored, incomplete
