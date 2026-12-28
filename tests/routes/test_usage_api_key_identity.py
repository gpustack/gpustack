import pytest
from sqlalchemy import create_engine, event
from sqlmodel import select

from gpustack.routes.usage import _exclude_incomplete_api_key_identity
from gpustack.schemas.model_usage import ModelUsage


@pytest.mark.parametrize(
    "mode, expected_ids",
    [
        ("standard", [1, 6]),
        ("empty_string_is_null", [1, 6]),
        ("pad_space", [1]),
    ],
)
def test_usage_api_key_filter_keeps_complete_identities(mode, expected_ids):
    engine = create_engine("sqlite://")
    collation = "RTRIM" if mode == "pad_space" else "BINARY"
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE model_usages "
            f"(id INTEGER PRIMARY KEY, api_key_name TEXT COLLATE {collation}, "
            f"access_key TEXT COLLATE {collation})"
        )
        rows = [
            (1, "named key", "fixture-key"),
            (2, None, "fixture-key"),
            (3, "", "fixture-key"),
            (4, "named key", None),
            (5, "named key", ""),
            (6, " ", "fixture-key"),
        ]
        if mode == "empty_string_is_null":
            rows = [
                tuple(None if value == "" else value for value in row) for row in rows
            ]
        connection.exec_driver_sql("INSERT INTO model_usages VALUES (?, ?, ?)", rows)

        if mode == "empty_string_is_null":
            # Model openGauss A-mode empty-string binding without a database service.
            @event.listens_for(connection, "before_cursor_execute", retval=True)
            def empty_bindings_as_null(
                conn, cursor, statement, parameters, context, executemany
            ):
                return statement, tuple(
                    None if value == "" else value for value in parameters
                )

        statement = _exclude_incomplete_api_key_identity(select(ModelUsage.id))
        ids = connection.execute(statement.order_by(ModelUsage.id)).scalars().all()
        assert ids == expected_ids
