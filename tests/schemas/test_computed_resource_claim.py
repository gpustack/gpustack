import json
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import mysql, postgresql

from gpustack.schemas.common import pydantic_column_type
from gpustack.schemas.models import (
    ComputedResourceClaim,
    GPUTypeSelector,
    instance_gpu_type_selector,
)


@pytest.fixture(params=[postgresql.dialect, mysql.dialect], ids=["postgresql", "mysql"])
def column_processors(request):
    dialect = request.param()
    column_type = pydantic_column_type(ComputedResourceClaim)().dialect_impl(dialect)
    result = column_type.result_processor(dialect, None)
    native_json = column_type.impl.result_processor(dialect, None) is None

    def read_stored_json(value):
        # Native JSON drivers decode database values before the column processor.
        return result(json.loads(value) if native_json else value)

    return column_type.bind_processor(dialect), read_stored_json


@pytest.mark.parametrize(
    "non_model,cpu,ram",
    [
        (True, None, 2 * 1024**3),
        (True, 1.5, 2 * 1024**3),
        (True, None, 64 * 1024**2),
        (True, 0.25, 4 * 1024**3),
        (False, None, 1024**3),
        (None, None, 1024**3),
    ],
)
def test_resource_requirements_survive_json_column_round_trip(
    column_processors, non_model, cpu, ram
):
    bind, result = column_processors
    claim = ComputedResourceClaim(
        ram=ram,
        vram={} if non_model else {0: 3 * 1024**3},
        non_model_workload=non_model,
        cpu=cpu,
    )

    stored = bind(claim)
    restored = result(stored)

    record = json.loads(stored)
    assert record["cpu"] == cpu
    assert record["ram"] == ram
    assert record["non_model_workload"] is non_model
    assert record["gpu_type_selector"] is None
    assert "memory" not in record
    assert "container_resources" not in record
    assert isinstance(restored, ComputedResourceClaim)
    assert restored == claim


@pytest.mark.parametrize(
    "selector",
    [
        {
            "type": "sliced-pool",
            "accelerator_sliced_memory_percentage": 25,
            "accelerator_sliced_cores_percentage": 40,
            "accelerator_partitioned_profile": None,
        },
        {
            "type": "partitioned-pool",
            "accelerator_sliced_memory_percentage": None,
            "accelerator_sliced_cores_percentage": None,
            "accelerator_partitioned_profile": "1g.5gb",
        },
    ],
    ids=["sliced", "partitioned"],
)
def test_gpu_type_selection_survives_json_column_round_trip(
    column_processors, selector
):
    bind, result = column_processors
    claim = ComputedResourceClaim(
        ram=2 * 1024**3,
        vram={0: 5 * 1024**3},
        non_model_workload=False,
        gpu_type_selector=GPUTypeSelector(**selector),
    )

    stored = bind(claim)
    restored = result(stored)

    assert json.loads(stored)["gpu_type_selector"] == selector
    assert isinstance(restored.gpu_type_selector, GPUTypeSelector)
    assert restored == claim


@pytest.mark.parametrize("vram", [{}, {"0": 3 * 1024**3}])
def test_legacy_json_claim_defaults_to_unknown_workload_mode(column_processors, vram):
    _, result = column_processors
    stored = json.dumps({"ram": 2 * 1024**3, "vram": vram})

    restored = result(stored)

    assert restored.non_model_workload is None
    assert restored.cpu is None
    assert restored.gpu_type_selector is None
    assert restored.ram == 2 * 1024**3
    assert restored.vram == {int(key): value for key, value in vram.items()}


@pytest.mark.parametrize("non_model", [True, False, None])
@pytest.mark.parametrize("role", [None, "router", "decode"])
def test_gpu_type_selection_respects_workload_mode_and_role(non_model, role):
    scheduled_selector = GPUTypeSelector(type="scheduled-pool")
    current_selector = GPUTypeSelector(type="current-pool")
    instance = SimpleNamespace(
        role=role,
        computed_resource_claim=ComputedResourceClaim(
            non_model_workload=non_model,
            gpu_type_selector=scheduled_selector,
        ),
    )
    model = SimpleNamespace(gpu_type_selector=current_selector)

    selected = instance_gpu_type_selector(instance, model)

    if role is not None or non_model is None:
        assert selected == current_selector
    elif non_model:
        assert selected is None
    else:
        assert selected == scheduled_selector


def test_recorded_whole_gpu_allocation_does_not_use_current_type_selection():
    instance = SimpleNamespace(
        role=None,
        computed_resource_claim=ComputedResourceClaim(non_model_workload=False),
    )
    model = SimpleNamespace(gpu_type_selector=GPUTypeSelector(type="current-pool"))

    assert instance_gpu_type_selector(instance, model) is None


def test_instance_without_resource_claim_uses_current_type_selection():
    instance = SimpleNamespace(role=None, computed_resource_claim=None)
    model = SimpleNamespace(gpu_type_selector=GPUTypeSelector(type="current-pool"))

    assert instance_gpu_type_selector(instance, model) == model.gpu_type_selector
