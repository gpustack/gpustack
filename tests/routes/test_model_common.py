import pytest
from sqlalchemy.dialects import mysql
from sqlalchemy.dialects.postgresql import asyncpg

from gpustack.routes.model_common import (
    build_mysql_category_condition,
    build_pg_category_condition,
)
from gpustack.schemas.models import Model


@pytest.mark.parametrize(
    ("condition", "dialect", "expected", "unexpected"),
    [
        pytest.param(
            build_pg_category_condition(Model, ""),
            asyncpg.dialect(),
            ["jsonb_typeof", "= CAST('[]' AS JSONB)"],
            ["@>", "'\"[]\"'"],
            id="postgresql",
        ),
        pytest.param(
            build_mysql_category_condition(Model, ""),
            mysql.dialect(),
            [
                "json_length(models.categories) = 0",
                "json_type(models.categories) = 'NULL'",
            ],
            [],
            id="mysql",
        ),
    ],
)
def test_empty_category_condition_matches_only_uncategorized_values(
    condition, dialect, expected, unexpected
):
    rendered = str(
        condition.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    )

    assert "IS NULL" in rendered
    for fragment in expected:
        assert fragment in rendered
    for fragment in unexpected:
        assert fragment not in rendered


def test_pg_nonempty_category_condition_uses_category_operator_and_bind():
    dialect = asyncpg.dialect()
    compiled = build_pg_category_condition(Model, "image").compile(dialect=dialect)

    assert " ? " in str(compiled)
    assert compiled.construct_params() == {"category_image": "image"}
