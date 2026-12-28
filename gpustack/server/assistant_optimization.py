"""Summarize metrics, compare benchmark runs and prepare benchmark proposals.

Reuse the benchmark API validation before presenting a plan.
"""

import re
from decimal import Decimal
from math import isfinite
from statistics import mean
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterable,
    Optional,
    Protocol,
    Sequence,
    TypeGuard,
)
from urllib.parse import quote

import httpx

from gpustack.api.exceptions import BadRequestException, NotFoundException
from gpustack.monitoring.prometheus import parse_window
from gpustack.routes.benchmarks import supports_benchmark, validate_benchmark_plan
from gpustack.schemas.assistant import AssistantBenchmarkAction
from gpustack.schemas.benchmark import (
    BenchmarkCreate,
    BenchmarkMetricsLite,
    DATASET_RANDOM,
    DATASET_SHAREGPT,
)
from gpustack.schemas.models import Model, ModelStateEnum, is_llm_model
from gpustack.server.db import async_session
from gpustack.utils.command import find_last_int_parameter
from gpustack.utils.redaction import collect_secrets, redact_parameters, redact_text

if TYPE_CHECKING:
    from gpustack.server.assistant_tools import (
        AssistantTools,
        _BenchmarkPlan,
        _BenchmarkProposal,
    )


class ReadJSON(Protocol):
    def __call__(
        self, path: str, *, params: Optional[dict] = None
    ) -> Awaitable[dict]: ...


SecretsFn = Callable[[Any], tuple[str, ...]]

_BENCHMARK_FIELDS = (
    'id name model_id model_name cluster_id profile dataset_name request_rate '
    'total_requests state state_message created_at'
).split()
_WORKLOAD_FIELDS = (
    'target_mode load_type request_rate total_requests max_seconds auto_tune '
    'lower_bound upper_bound max_points max_total_seconds dataset_name '
    'dataset_input_tokens dataset_output_tokens dataset_seed dataset_seed_increment '
    'dataset_input_stdev dataset_input_min dataset_input_max dataset_output_stdev '
    'dataset_output_min dataset_output_max turns warmup cooldown max_errors '
    'max_error_rate stop_on_saturation slo_met_rate recommended_rate peak_rate'
).split()
_CONFIG_FIELDS = ('backend', 'backend_version', 'backend_parameters')


def _is_number(value: Any) -> TypeGuard[int | float]:
    return type(value) in (int, float) and isfinite(value)


def summarize_series_points(
    points: Optional[Iterable[Sequence[Optional[float]]]],
) -> dict[str, Optional[float] | int]:
    """Summarize API timestamp/value pairs using linear interpolation for p95."""
    samples = [
        (timestamp, value)
        for timestamp, value in points or ()
        if _is_number(timestamp) and _is_number(value)
    ]
    if not samples:
        return dict(latest=None, avg=None, p95=None, max=None, min=None, samples=0)
    values = sorted(value for _, value in samples)
    position = (len(values) - 1) * 0.95
    index = int(position)
    fraction = position - index
    p95 = (
        values[index] * (1 - fraction)
        + values[min(index + 1, len(values) - 1)] * fraction
    )
    return {
        'latest': round(float(max(samples, key=lambda point: point[0])[1]), 3),
        'avg': round(float(mean(values)), 3),
        'p95': round(float(p95), 3),
        'max': round(float(values[-1]), 3),
        'min': round(float(values[0]), 3),
        'samples': len(values),
    }


def _project(row: dict, fields: Iterable[str]) -> dict:
    return {field: row[field] for field in fields if row.get(field) is not None}


def _monitoring_summary(data: dict) -> dict:
    metrics = {}
    for key, metric in (data.get('metrics') or {}).items():
        stats = []
        for series in metric.get('series') or []:
            summary = summarize_series_points(series.get('points'))
            if summary['samples']:
                stats.append(
                    {**_project(series, ('name', 'statistic', 'dimensions')), **summary}
                )
        # Preserve range summaries, including censored quantile bounds.
        ranges = [
            entry
            for entry in metric.get('summaries') or []
            if any(
                entry.get(field) is not None
                for field in ('value', 'lower_bound', 'upper_bound')
            )
        ]
        if stats or ranges:
            metrics[key] = {
                **_project(metric, ('unit', 'status', 'measurement_scope')),
                'series': stats,
                'range_summaries': ranges,
            }
    available = bool(metrics) and data.get('available', True)
    return {
        'available': available,
        'warnings': [] if available else [data.get('reason') or 'no_samples'],
        'metrics': metrics,
    }


async def _read_metrics(read_json: ReadJSON, path: str, params: dict) -> dict:
    try:
        return await read_json(path, params=params)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (502, 503, 504):
            raise
    except (httpx.RequestError, TimeoutError):
        pass
    return {'reason': 'monitoring_unavailable'}


async def fetch_resource_metrics(
    *,
    worker_id: Optional[int] = None,
    gpu_device_id: Optional[str] = None,
    window: str = '1h',
    read_json: ReadJSON,
) -> dict:
    """Read GPU or worker history for a validated resource monitoring window."""
    if worker_id is None and gpu_device_id is None:
        raise ValueError('Specify worker_id or gpu_device_id.')
    parse_window(window)

    if gpu_device_id is not None:
        path = f'/v2/gpu-devices/{quote(gpu_device_id, safe="")}/metrics'
        target = {'gpu_device_id': gpu_device_id}
    else:
        path = f'/v2/workers/{worker_id}/metrics'
        target = {'worker_id': worker_id}
    data = await _read_metrics(read_json, path, {'window': window})

    target.update(_project(data, ('worker_id', 'selected_device_id')))
    devices = [_project(device, ('id', 'name')) for device in data.get('devices') or []]
    result = {'target': target, 'window': window, **_monitoring_summary(data)}
    if devices:
        result['devices'] = devices
    return result


async def fetch_model_metrics(
    *,
    model_id: int,
    window: str = '1h',
    instance_ids: Optional[list[int]] = None,
    role: str = 'all',
    start: Optional[float] = None,
    end: Optional[float] = None,
    read_json: ReadJSON,
) -> dict:
    """Summarize engine metrics for an authorized model and time range.

    Args:
        model_id: Deployment to read.
        window: Relative lookback when no absolute range is specified.
        instance_ids: Optional subset of the deployment's instances.
        role: Instance role to include.
        start: Optional Unix timestamp for the beginning of the range.
        end: Optional Unix timestamp for the end of the range.
        read_json: Authorized platform API reader.

    Returns:
        Monitoring summary and model, filter, and time range context.
    """
    if type(model_id) is not int or model_id <= 0:
        raise ValueError('model_id must be a positive integer.')
    if start is None and end is None:
        parse_window(window)

    params = {'window': window, 'role': role}
    if instance_ids is not None:
        params['instance_ids'] = ','.join(map(str, instance_ids))
    params.update(_project({'start': start, 'end': end}, ('start', 'end')))
    data = await _read_metrics(read_json, f'/v2/models/{model_id}/metrics', params)

    return {
        'model_id': model_id,
        'window': window,
        'role': role,
        **_project({'instance_ids': instance_ids}, ('instance_ids',)),
        **_project(data, ('start', 'end', 'history_scope')),
        **_monitoring_summary(data),
    }


def _headline_metrics(row: dict) -> dict:
    metrics = {
        field: row[field]
        for field in BenchmarkMetricsLite.model_fields
        if _is_number(row.get(field))
    }
    if total := metrics.get('request_total'):
        for count, rate in (
            ('request_successful', 'success_rate'),
            ('request_errored', 'error_rate'),
        ):
            if count in metrics:
                metrics[rate] = metrics[count] / total
    return metrics


def _benchmark_summary(row: dict, secrets: tuple[str, ...]) -> dict:
    return {
        **_masked_fields(row, _BENCHMARK_FIELDS, secrets),
        'metrics': _headline_metrics(row),
    }


def _masked_fields(row: dict, fields: Iterable[str], secrets: tuple[str, ...]) -> dict:
    result = _project(row, fields)
    for field, value in result.items():
        if isinstance(value, str):
            result[field] = redact_text(value, secrets)
    return result


async def _list_benchmarks(
    model_id: Optional[int],
    limit: int,
    read_json: ReadJSON,
    secrets_fn: SecretsFn,
) -> dict:
    params = {'perPage': min(max(limit, 1), 20)}
    if model_id is not None:
        params['model_id'] = model_id
    data = await read_json('/v2/benchmarks', params=params)
    items = [_benchmark_summary(row, secrets_fn(row)) for row in data['items']]
    result = {'items': items}
    if not items:
        result['next_action'] = (
            "No benchmark records exist yet. Call plan_benchmark(model_id=...) "
            "to check missing preferences or prepare a validated benchmark plan."
        )
    return result


def _distinct(values: Iterable[Any]) -> list:
    distinct = []
    for value in values:
        if value not in distinct:
            distinct.append(value)
    return sorted(distinct, key=repr)


def _model_snapshot(row: dict, secrets: tuple[str, ...]) -> Optional[dict]:
    instances = (row.get('snapshot') or {}).get('instances') or {}
    if not instances:
        return None
    configs = []
    for instance in instances.values():
        config = _masked_fields(
            instance, ('role', 'backend', 'backend_version'), secrets
        )
        if instance.get('backend_parameters') is not None:
            config['backend_parameters'] = redact_parameters(
                instance['backend_parameters'], secrets
            )
        configs.append(config)

    # An instance-target run can capture only one replica of the deployment.
    snapshot = {'captured_instances': len(configs)}
    for field in _CONFIG_FIELDS:
        values = _distinct(config.get(field) for config in configs)
        snapshot[field] = values[0] if len(values) == 1 else values
    if any('role' in config for config in configs):
        snapshot['roles'] = [
            {**config, 'captured_instances': configs.count(config)}
            for config in _distinct(configs)
        ]
    return snapshot


def _benchmark_detail(row: dict, secrets: tuple[str, ...]) -> dict:
    workload = _masked_fields(row, _WORKLOAD_FIELDS, secrets)
    if row.get('stages'):
        workload['stages'] = [
            _project(stage, ('rate', 'max_requests', 'max_seconds'))
            for stage in row['stages']
        ]
    return {
        **_benchmark_summary(row, secrets),
        'workload': workload,
        'model_snapshot': _model_snapshot(row, secrets),
    }


async def _benchmark_monitoring(path: str, read_json: ReadJSON) -> dict:
    try:
        data = await read_json(path)
    except httpx.HTTPStatusError as exc:
        data = {'reason': f'monitoring_http_{exc.response.status_code}'}
    except (httpx.RequestError, TimeoutError):
        data = {'reason': 'monitoring_unavailable'}
    return _monitoring_summary(data)


def _metric_deltas(baseline: dict, candidate: dict) -> dict:
    deltas = {}
    for key in sorted(baseline.keys() & candidate.keys()):
        before, after = baseline[key], candidate[key]
        delta = Decimal(str(after)) - Decimal(str(before))
        pct = float(delta * 100 / Decimal(str(before))) if before else None
        deltas[key] = {
            'baseline': before,
            'candidate': after,
            'delta': float(delta),
            'delta_pct': round(pct, 6) if pct is not None else None,
        }
    return deltas


async def fetch_benchmarks(
    *,
    model_id: Optional[int] = None,
    benchmark_id: Optional[int] = None,
    compare_with_benchmark_id: Optional[int] = None,
    limit: int = 10,
    read_json: ReadJSON,
    secrets_fn: SecretsFn = collect_secrets,
) -> dict:
    """List benchmark headlines, inspect one run, or compare two captured runs."""
    if benchmark_id is None:
        return await _list_benchmarks(model_id, limit, read_json, secrets_fn)

    path = f'/v2/benchmarks/{benchmark_id}'
    row = await read_json(path)
    if compare_with_benchmark_id is None:
        detail = _benchmark_detail(row, secrets_fn(row))
        detail['engine_metrics'] = await _benchmark_monitoring(
            f'{path}/metrics', read_json
        )
        detail['resource_metrics'] = await _benchmark_monitoring(
            f'{path}/resource-metrics', read_json
        )
        return detail

    baseline_row = await read_json(f'/v2/benchmarks/{compare_with_benchmark_id}')
    secrets = secrets_fn([baseline_row, row])
    baseline = _benchmark_detail(baseline_row, secrets)
    candidate = _benchmark_detail(row, secrets)
    before = baseline['model_snapshot']
    after = candidate['model_snapshot']
    config_diff = None
    if before is not None and after is not None:
        config_diff = {
            key: {'baseline': before.get(key), 'candidate': after.get(key)}
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)
        }
    return {
        'baseline_id': compare_with_benchmark_id,
        'candidate_id': benchmark_id,
        'baseline': baseline,
        'candidate': candidate,
        'metric_deltas': _metric_deltas(baseline['metrics'], candidate['metrics']),
        'config_diff': config_diff,
    }


_QUICK_BENCHMARK_LOADS = {
    # Output tokens, requests per second, and total requests.
    "latency": (128, 1, 50),
    "throughput": (256, 10, 200),
    "custom": (128, 5, 50),
}

_BENCHMARK_LOAD_FIELDS = frozenset(
    {
        "load_type",
        "request_rate",
        "total_requests",
        "dataset_input_tokens",
        "dataset_output_tokens",
    }
)


def _benchmark_model_error(row: dict) -> Optional[str]:
    model = Model.model_construct(
        categories=row.get("categories") or [], backend=row.get("backend")
    )
    if not is_llm_model(model) or not supports_benchmark(model):
        return "Select an LLM. The target model does not support benchmarking."
    if (
        row.get("state", ModelStateEnum.RUNNING) != ModelStateEnum.RUNNING
        or (row.get("ready_replicas") or 0) <= 0
    ):
        return (
            "The target model is not ready yet. "
            "Wait until it is running with a ready replica, then retry."
        )
    return None


def _quick_benchmark_load(goal: str, dataset: Optional[str]) -> dict:
    output_tokens, rate, requests = _QUICK_BENCHMARK_LOADS[goal]
    load = {
        "profile": "Custom",
        "auto_tune": False,
        "request_rate": rate,
        "total_requests": requests,
    }
    if dataset in (None, DATASET_RANDOM):
        load.update(dataset_input_tokens=512, dataset_output_tokens=output_tokens)
    return load


def _fit_benchmark_context(load: dict, model: dict, fields: set[str]) -> list[str]:
    input_key, output_key = "dataset_input_tokens", "dataset_output_tokens"
    if input_key not in load:
        return []
    limit = find_last_int_parameter(
        model.get("backend_parameters"),
        ["max-model-len", "context-length", "max-seq-len"],
    )
    if not limit or limit < 0 or load[input_key] + load[output_key] <= limit:
        return []
    # Reserve explicitly requested tokens and keep at least one token on each side.
    for key, other in ((input_key, output_key), (output_key, input_key)):
        if key not in fields:
            reserved = load[other] if other in fields else min(load[other], limit - 1)
            load[key] = min(load[key], max(1, limit - reserved))
    if load[input_key] + load[output_key] > limit:
        raise ValueError(
            f"The Random dataset token lengths cannot fit the model context of {limit} tokens."
        )
    return [
        f"Reduced Random dataset to {load[input_key]} input and {load[output_key]} "
        f"output tokens to fit the model context of {limit} tokens."
    ]


def _benchmark_name(model_name: str, model_id: int, profile: str) -> str:
    stem = re.sub(r"[^a-z0-9-]+", "-", model_name.lower()).strip("-")
    stem = stem or f"model-{model_id}"
    suffix = f"-{profile.lower().replace(' ', '-')}-bench"
    return f"{stem[:120 - len(suffix)].rstrip('-')}{suffix}"


async def plan_benchmark(
    tools: "AssistantTools",
    api: httpx.AsyncClient,
    args: "_BenchmarkPlan",
    *,
    stateless: bool = False,
) -> dict:
    model_id = args.model_id
    if model_id is None:
        models = await tools._pages(
            api, "/models", 50, {"state": "ready"}, all_pages=True
        )
        ready = [row for row in models["items"] if _benchmark_model_error(row) is None]
        if not ready:
            return {
                "status": "incompatible",
                "error": "No running LLM is ready to benchmark.",
                "next_action": "Deploy or start an LLM first.",
            }
        if len(ready) > 1:
            return tools._needs_choice(
                "select a model, then retry plan_benchmark with its model_id.",
                stateless=stateless,
                models=[_project(row, ("id", "name")) for row in ready[:4]],
            )
        model_id = ready[0]["id"]

    row = await tools._read(api, f"/models/{model_id}")
    if error := _benchmark_model_error(row):
        return {"status": "incompatible", "error": error}

    overrides = args.model_dump(include=_BENCHMARK_LOAD_FIELDS, exclude_none=True)
    if not args.profile and args.goal == "auto" and not overrides:
        return tools._needs_choice(
            "choose a goal and any unspecified dataset in separate questions, "
            "then retry plan_benchmark with the selected settings.",
            stateless=stateless,
            model_id=model_id,
            presets=[
                {"goal": goal, **_quick_benchmark_load(goal, args.dataset_name)}
                for goal in _QUICK_BENCHMARK_LOADS
            ],
            datasets=(
                [args.dataset_name]
                if args.dataset_name
                else [DATASET_RANDOM, DATASET_SHAREGPT]
            ),
        )
    return await _prepare_benchmark_plan(
        tools, api, args, row, overrides, stateless=stateless
    )


async def _benchmark_workload(
    tools: "AssistantTools",
    api: httpx.AsyncClient,
    args: "_BenchmarkPlan",
    overrides: dict,
) -> tuple[dict, list[str]]:
    fixes = []
    # The auto-tuner chooses both the rate and the sample count. A fixed
    # workload must run as a single point for those inputs to take effect.
    if args.profile and not ({"request_rate", "total_requests"} & overrides.keys()):
        config = await tools._read(api, "/benchmark-profiles/default-config")
        preset = next(
            (p for p in config["profiles"] if p["name"] == args.profile), None
        )
        if preset is None:
            raise ValueError(f"Benchmark preset {args.profile!r} is unavailable.")
        load = {k: v for k, v in preset.items() if k not in ("name", "description")}
        load["profile"] = args.profile
    else:
        goal = "custom" if args.goal == "auto" else args.goal
        load = _quick_benchmark_load(goal, args.dataset_name)
        if args.profile:
            fixes.append("Used a Custom single run to honor the fixed workload.")
    load["dataset_name"] = args.dataset_name or load.get("dataset_name", DATASET_RANDOM)
    load.update(overrides)
    if load["dataset_name"] == DATASET_SHAREGPT:
        # ShareGPT supplies prompt lengths and accepts an output cap.
        load.pop("dataset_input_tokens", None)
        if "dataset_input_tokens" in overrides:
            fixes.append("ShareGPT uses the dataset's own input token lengths.")
        if "dataset_output_tokens" not in overrides:
            load.pop("dataset_output_tokens", None)
    return load, fixes


async def _prepare_benchmark_plan(
    tools,
    api,
    args: "_BenchmarkPlan",
    row: dict,
    overrides: dict,
    *,
    stateless: bool = False,
) -> dict:
    model_id = row["id"]
    model_name = row["name"]
    load, fixes = await _benchmark_workload(tools, api, args, overrides)
    fixes.extend(_fit_benchmark_context(load, row, set(overrides)))
    profile = load["profile"]
    if profile == "Custom" and args.goal != "auto":
        profile = args.goal
    explicit_name = (args.name or "").strip()
    name = explicit_name or _benchmark_name(model_name, model_id, profile)
    unused = await _unused_benchmark_name(tools, api, name)
    if explicit_name and unused != explicit_name:
        return {
            "error": "A benchmark with that name already exists.",
            "next_action": f"Retry plan_benchmark with name {unused!r}.",
        }

    description = (
        redact_text(args.description, tools._secrets(row))[:400]
        if args.description
        else None
    )
    benchmark = BenchmarkCreate.model_validate(
        {
            "name": unused,
            "model_id": model_id,
            "model_name": model_name,
            "target_mode": args.target_mode,
            "description": description,
            **load,
        }
    )
    try:
        async with async_session() as session:
            _, instance, route_name = await validate_benchmark_plan(
                session, benchmark, tools.ctx
            )
            if route_name:
                benchmark.route_name = route_name
            else:
                benchmark.model_instance_name = instance.name
    except (BadRequestException, NotFoundException) as exc:
        return {
            "status": "incompatible",
            "error": redact_text(exc.message, tools._secrets(row))[:400],
        }
    payload = benchmark.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    if stateless:
        return {"status": "ready", "payload": payload, "auto_fixes": fixes}
    plan_id = f"benchmark_plan_{len(tools._planned_benchmarks) + 1}"
    tools._planned_benchmarks[plan_id] = (payload, row, description)
    return {
        "status": "ready",
        "plan_id": plan_id,
        "summary": {k: v for k, v in payload.items() if k != "description"},
        "auto_fixes": fixes,
        "next_action": (
            f"Call propose_benchmark(plan_id={plan_id!r}) to prepare "
            "the benchmark confirmation card."
        ),
    }


async def propose_benchmark(
    tools: "AssistantTools", api: httpx.AsyncClient, args: "_BenchmarkProposal"
) -> dict:
    plan_id = args.plan_id
    if plan_id is None:
        plan = await plan_benchmark(tools, api, args.to_plan())
        if plan.get("status") != "ready":
            return plan
        plan_id = plan["plan_id"]

    planned = tools._planned_benchmarks.get(plan_id)
    if planned is None:
        return {
            "error": "Unknown benchmark plan ID for this turn.",
            "next_action": "Call plan_benchmark and use the returned plan_id.",
        }
    payload, row, description = planned
    model_name = row["name"]
    if not description:
        description = f"Run the {payload['profile']} benchmark on {model_name}."
        if not payload.get("auto_tune") and "request_rate" in payload:
            unit = (
                "in-flight requests"
                if payload.get("load_type") == "concurrency"
                else "requests per second"
            )
            description = (
                f"Run the {payload['profile']} benchmark on {model_name} "
                f"at {payload['request_rate']} {unit}."
            )
    tools.actions.append(
        AssistantBenchmarkAction(
            type="create_benchmark",
            title=f"Benchmark {model_name}",
            description=description,
            model_id=payload["model_id"],
            model_name=model_name,
            payload=payload,
        )
    )
    tools.questions.clear()
    return {
        "proposed": "create_benchmark",
        "name": payload["name"],
        "model": model_name,
        "requires_confirmation": True,
    }


async def _unused_benchmark_name(tools, api, name: str) -> str:
    candidate = name
    index = 2
    while True:
        matches = await tools._pages(
            api, "/benchmarks", 50, {"search": candidate}, all_pages=True
        )
        if all(
            row["name"].casefold() != candidate.casefold() for row in matches["items"]
        ):
            return candidate
        suffix = f"-{index}"
        candidate = f"{name[:120 - len(suffix)]}{suffix}"
        index += 1
