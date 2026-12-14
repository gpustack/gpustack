from types import SimpleNamespace

import pytest

from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.workers import Worker


def _session(dialect):
    return SimpleNamespace(bind=SimpleNamespace(dialect=SimpleNamespace(name=dialect)))


@pytest.mark.parametrize(
    ("model", "field_expression", "expected", "identifier"),
    [
        (
            Worker,
            "status.cpu.utilization_rate",
            "(status #>> '{\"cpu\",\"utilization_rate\"}')::numeric",
            "status#",
        ),
        (
            Worker,
            "status.memory::text",
            "(status #>> '{\"memory\"}')::text",
            "status#",
        ),
        (
            GPUDevice,
            "memory.utilization_rate",
            "(memory #>> '{\"utilization_rate\"}')::numeric",
            "memory#",
        ),
    ],
)
def test_postgresql_nested_field_expression(
    model, field_expression, expected, identifier
):
    expression = model._parse_nested_field_expression(
        _session("postgresql"), field_expression
    )

    rendered = str(expression)
    assert rendered == expected
    assert identifier not in rendered


def test_mysql_nested_field_expression_is_unchanged():
    expression = Worker._parse_nested_field_expression(
        _session("mysql"), "status.cpu.utilization_rate"
    )

    assert str(expression) == "JSON_VALUE(status, '$.cpu.utilization_rate')"


def test_postgresql_array_length_expression_is_unchanged():
    expression = Worker._parse_nested_field_expression(
        _session("postgresql"), "status.gpu_devices[]"
    )

    assert (
        str(expression)
        == "COALESCE(jsonb_array_length((status->'gpu_devices')::jsonb), 0)"
    )
