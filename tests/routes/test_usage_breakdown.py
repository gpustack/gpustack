"""The model-usage breakdown reads model rows only."""

from gpustack.routes.usage import _base_statement


def test_the_breakdown_reads_model_rows_only():
    where = str(_base_statement().whereclause)

    assert "model_usages.call_type" in where
