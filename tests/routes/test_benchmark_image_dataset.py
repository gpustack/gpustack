from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from pydantic import ValidationError

from gpustack.api.exceptions import BadRequestException
from gpustack.routes import benchmarks
from gpustack.routes.benchmarks import (
    _validate_benchmark_dataset,
    _validate_load_config,
)
from gpustack.schemas.benchmark import (
    DATASET_IMAGE_TEXT,
    DATASET_RANDOM,
    Benchmark,
    BenchmarkCreate,
    BenchmarkImageDataset,
    BenchmarkResult,
    BenchmarkResultCreate,
)

_IMAGE = dict(
    image_request_percent=45, images_per_request=2, width=720, height=448, format="JPEG"
)


def _draft(**overrides):
    settings = dict(
        name="mixed-workload",
        dataset_name=DATASET_IMAGE_TEXT,
        dataset_input_tokens=128,
        dataset_output_tokens=32,
        dataset_image=_IMAGE,
    )
    return BenchmarkCreate(**{**settings, **overrides})


@pytest.mark.parametrize(
    "invalid",
    [
        {"image_request_percent": True},
        {"image_request_percent": 0},
        {"image_request_percent": 101},
        {"images_per_request": 9},
        {"width": 4097},
        {"height": 4096, "width": 4096},
        {"height": 0},
        {"format": "gif"},
    ],
)
def test_image_payload_has_bounded_validated_settings(invalid):
    with pytest.raises(ValidationError):
        BenchmarkImageDataset(**{**_IMAGE, **invalid})


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"dataset_image": None}, "dataset_image"),
        ({"dataset_input_tokens": None}, "dataset_input_tokens"),
        ({"turns": 2}, "single turn"),
        ({"dataset_name": DATASET_RANDOM}, "dataset_image"),
    ],
)
def test_dataset_fields_must_match_selected_image_workload(overrides, reason):
    with pytest.raises(BadRequestException) as captured:
        _validate_benchmark_dataset(_draft(**overrides), SimpleNamespace(meta={}))
    assert reason in captured.value.message


@pytest.mark.parametrize(
    "mode,meta,accepted",
    [
        ("model_instance", {"input_modalities": ["text", "Image"]}, True),
        ("model_instance", {"input_modalities": ["text"]}, False),
        ("model_instance", {"architectures": ["Unknown"]}, True),
        ("route", {"input_modalities": ["text"]}, True),
    ],
)
def test_known_image_input_and_weighted_route_preflight(mode, meta, accepted):
    draft = _draft(target_mode=mode)
    if not accepted:
        with pytest.raises(BadRequestException) as captured:
            _validate_benchmark_dataset(draft, SimpleNamespace(meta=meta))
        assert "image input support" in captured.value.message
        return
    _validate_benchmark_dataset(draft, SimpleNamespace(meta=meta))
    assert draft.dataset_image.format == "jpeg"


def test_image_workload_seed_has_the_same_bound_as_text():
    with pytest.raises(BadRequestException) as captured:
        _validate_load_config(_draft(dataset_seed=-1))
    assert "dataset_seed" in captured.value.message


@pytest.mark.parametrize(
    "classified",
    [
        {"audio": {"request_total": 1}},
        {"image": {"request_total": -1}},
        {"image": {"image_bytes": False}},
        {"image": {"request_latency_p99": float("inf")}},
        {"image": {"data": "data:image/jpeg;base64,encoded-data"}},
    ],
)
def test_per_modality_results_accept_only_scalar_aggregate_statistics(classified):
    with pytest.raises(ValidationError):
        BenchmarkResultCreate(raw_metrics={"request_modalities": classified})


@pytest.mark.asyncio
async def test_image_export_keeps_every_points_seed_and_modality_totals(monkeypatch):
    draft = _draft(dataset_seed=40, cluster_id=1, model_instance_name="router")
    image = Benchmark.model_validate(draft, update={"id": 1})
    text = Benchmark(id=2, name="text", dataset_name=DATASET_RANDOM)
    stages = [
        BenchmarkResult(
            id=sequence + 1,
            benchmark_id=1,
            sequence=sequence,
            rate=sequence + 1,
            raw_metrics={
                "image_workload": {"generator_version": "v1", "seed": 40 + sequence},
                "request_modalities": {"image": {"request_total": sequence + 2}},
                "samples": ["data:image/jpeg;base64,encoded-data"],
            },
        )
        for sequence in (1, 0)
    ]
    monkeypatch.setattr(
        Benchmark, "all_by_fields", AsyncMock(return_value=[image, text])
    )
    read_results = AsyncMock(return_value=stages)
    monkeypatch.setattr(BenchmarkResult, "all_by_fields", read_results)
    monkeypatch.setattr(benchmarks, "tenant_list_conditions", lambda *args: [])

    response = await benchmarks.export_benchmarks(MagicMock(), MagicMock(), [1, 2, 3])

    [condition] = read_results.await_args.kwargs["extra_conditions"]
    assert condition.right.value == [1]
    image_export, text_export = yaml.safe_load(response.body)["benchmarks"]
    assert image_export["dataset_seed"] == 40
    assert [point["rate"] for point in image_export["stage_results"]] == [1, 2]
    assert [
        point["image_workload"]["seed"] for point in image_export["stage_results"]
    ] == [40, 41]
    assert [
        point["request_modalities"]["image"]["request_total"]
        for point in image_export["stage_results"]
    ] == [2, 3]
    assert b"data:image" not in response.body
    assert "stage_results" not in text_export
