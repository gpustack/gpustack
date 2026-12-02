"""Shipped presets and Custom load shapes retain their execution semantics."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from gpustack.routes.benchmark_profiles import get_builtin_profiles_config_file_path
from gpustack.routes.benchmarks import _validate_load_config
from gpustack.schemas.benchmark import (
    Benchmark,
    BenchmarkCreate,
    BenchmarkDeploymentMetadata,
    BenchmarkLoadModeEnum,
    SLO_THRESHOLDS,
    benchmark_load_mode,
)
from gpustack.worker.benchmark.runner import BenchmarkRunner


def _presets():
    config = yaml.safe_load(Path(get_builtin_profiles_config_file_path()).read_text())
    return config['profiles']


def _benchmark(**fields):
    payload = {
        'name': 'profile-test',
        'model_instance_name': 'instance',
        'model_name': 'model',
        'dataset_name': 'Random',
        'dataset_input_tokens': 128,
        'dataset_output_tokens': 128,
        'dataset_seed': 42,
        'total_requests': 123,
        'max_seconds': 9,
        **fields,
    }
    validated = BenchmarkCreate(**payload)
    _validate_load_config(validated)
    return Benchmark(id=1, **validated.model_dump())


def _args(benchmark):
    runner = object.__new__(BenchmarkRunner)
    runner._benchmark = benchmark
    runner._model_name = 'model'
    runner._model_endpoint = 'http://127.0.0.1:8000'
    runner._model_path = '/models/model'
    runner._model_backend_parameters = []
    runner._benchmark_dir = '/benchmarks'
    runner._api_url = 'http://127.0.0.1:9000/v2/benchmarks/1/state'
    runner._api_key = 'test-token'
    runner._progress_insecure_skip_tls_verify = False
    return runner._build_command_args()


def test_image_workload_preserves_text_settings_and_seed():
    args = _args(
        _benchmark(
            dataset_name="SyntheticImageText",
            dataset_image={
                "image_request_percent": 40,
                "images_per_request": 2,
                "width": 448,
                "height": 336,
                "format": "PNG",
            },
            dataset_input_stdev=12,
            dataset_output_min=32,
            prefix_buckets=[{"prefix_tokens": 8, "count": 1, "weight": 1}],
        )
    )
    assert args[args.index("--random-seed") + 1] == "42"
    assert "--seed-increment" in args
    assert json.loads(args[args.index("--data") + 1]) == {
        "kind": "synthetic_image_text",
        "prompt_tokens": 128,
        "output_tokens": 128,
        "prompt_tokens_stdev": 12,
        "output_tokens_min": 32,
        "prefix_buckets": [{"prefix_tokens": 8, "count": 1, "weight": 1}],
        "image_request_percent": 40,
        "images_per_request": 2,
        "width": 448,
        "height": 336,
        "format": "png",
    }


@pytest.mark.parametrize('preset', _presets(), ids=lambda preset: preset['name'])
def test_shipped_presets_forward_their_axis_budget_and_actual_slo(preset):
    fields = {**preset, 'profile': preset['name']}
    fields.pop('name')
    benchmark = _benchmark(**fields)
    args = _args(benchmark)

    assert benchmark_load_mode(benchmark) is BenchmarkLoadModeEnum.AUTO_TUNE
    assert '--auto-tune' in args
    expected_axis = 'rate' if preset['load_type'] == 'fixed_rate' else 'concurrency'
    assert args[args.index('--axis') + 1] == expected_axis
    for field in ('lower_bound', 'upper_bound', 'max_points', 'max_total_seconds'):
        assert (
            float(args[args.index('--' + field.replace('_', '-')) + 1]) == preset[field]
        )
    for threshold in SLO_THRESHOLDS:
        if threshold.attr in preset:
            assert float(args[args.index(threshold.flag) + 1]) == preset[threshold.attr]
        else:
            assert getattr(benchmark, threshold.attr) is None
            assert threshold.flag not in args
    assert '--max-requests' not in args and '--max-seconds' not in args
    assert '--profile' not in args and '--stages' not in args
    assert args[args.index('--data') + 1] == (
        f"prompt_tokens={preset['dataset_input_tokens']},"
        f"output_tokens={preset['dataset_output_tokens']}"
    )


@pytest.mark.parametrize('axis', ['fixed_rate', 'concurrency'])
@pytest.mark.parametrize('mode', list(BenchmarkLoadModeEnum))
def test_custom_shapes_preserve_load_axis_and_per_stage_constraints(axis, mode):
    rate = 0.5 if axis == 'fixed_rate' else 4
    stages = [
        {'rate': rate, 'max_requests': 12},
        {'rate': rate * 2, 'max_seconds': 3.5},
    ]
    fields = {'profile': 'Custom', 'load_type': axis, 'request_rate': 4}
    if mode is BenchmarkLoadModeEnum.AUTO_TUNE:
        fields.update(auto_tune=True, lower_bound=rate, upper_bound=16)
    elif mode is BenchmarkLoadModeEnum.STAGES:
        fields['stages'] = stages
    benchmark = _benchmark(**fields)
    args = _args(benchmark)

    assert benchmark_load_mode(benchmark) is mode
    if mode is BenchmarkLoadModeEnum.SINGLE:
        assert args[args.index('--profile') + 1] == (
            'constant' if axis == 'fixed_rate' else 'concurrent'
        )
        assert args[args.index('--rate') + 1] == '4'
        assert args[args.index('--max-requests') + 1] == '123'
        assert args[args.index('--max-seconds') + 1] == '9.0'
    else:
        assert args[args.index('--axis') + 1] == (
            'rate' if axis == 'fixed_rate' else 'concurrency'
        )
        assert '--max-requests' not in args and '--max-seconds' not in args
        assert '--profile' not in args and '--rate' not in args
        if mode is BenchmarkLoadModeEnum.STAGES:
            assert json.loads(args[args.index('--stages') + 1]) == stages
        else:
            assert '--auto-tune' in args and '--stages' not in args


@pytest.mark.parametrize(
    ('reference', 'digest', 'reject'),
    [
        ('quay.io/gpustack/benchmark-runner:v0.0.4.post1', False, True),
        ('quay.io/gpustack/benchmark-runner:v0.0.11', False, True),
        ('quay.io/gpustack/benchmark-runner:v0.0.12', False, True),
        ('quay.io/gpustack/benchmark-runner:v0.0.13', False, True),
        ('registry.example:5000/gpustack/benchmark-runner:v0.0.11', True, True),
        ('registry.example:5000/gpustack/benchmark-runner', True, False),
        ('registry.example:5000/custom/benchmark-runner:v0.0.11', True, False),
    ],
)
def test_image_workload_checks_stock_runner_versions_before_deploying(
    monkeypatch,
    reference,
    digest,
    reject,
):
    from gpustack.worker.benchmark import runner as module

    subject = object.__new__(BenchmarkRunner)
    image = f"{reference}@sha256:{'a' * 64}" if digest else reference
    subject._config = SimpleNamespace(
        benchmark_image_repo=image, system_default_container_registry=None
    )
    subject._benchmark = SimpleNamespace(dataset_name="SyntheticImageText")
    subject._model_path = None
    deployment = BenchmarkDeploymentMetadata(name='benchmark', labels={})
    workloads = []
    monkeypatch.setattr(
        module, 'transform_workload_plan', lambda _config, plan, _fallback: plan
    )
    monkeypatch.setattr(module, 'create_workload', workloads.append)

    if reject:
        with pytest.raises(
            ValueError, match='requires an updated Benchmark Runner image'
        ):
            subject._create_workload(deployment, None, [], {})
        assert not workloads
        return

    subject._create_workload(deployment, None, [], {})
    [workload] = workloads
    assert workload.containers[0].image == image
