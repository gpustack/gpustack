"""VARCHAR- and JSON-backed enum columns hydrate typed Enum values on load.

Columns stored as VARCHAR (with no native database enum type) or JSON must
convert persisted strings back into their declared Python Enum types at the
SQLAlchemy load boundary so serialization via ``model_dump()``,
``model_dump_json()``, and ``jsonable_encoder()`` emits no
``PydanticSerializationUnexpectedValue`` warnings.
"""

from datetime import datetime, timezone
import warnings

from fastapi.encoders import jsonable_encoder
import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.schema import CreateColumn
from sqlmodel import Session, create_engine, select

from gpustack.routes.cache_services import _detached_public
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.benchmark import (
    Benchmark,
    BenchmarkLoadTypeEnum,
    BenchmarkTargetModeEnum,
)
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceConfig,
    CacheServiceInstance,
    CacheServiceL2Storage,
    CacheServiceStateEnum,
)
from gpustack.schemas.models import Model, ModelStateEnum, SourceEnum


def _collect_pydantic_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    messages = [
        str(w.message)
        for w in caught
        if "PydanticSerializationUnexpectedValue" in str(w.message)
        or "Pydantic serializer warnings" in str(w.message)
    ]
    return result, messages


def _assert_clean_serialization(row):
    for label, fn in (
        ("model_dump()", lambda: row.model_dump()),
        ("model_dump(mode='json')", lambda: row.model_dump(mode="json")),
        ("model_dump_json()", lambda: row.model_dump_json()),
        ("jsonable_encoder()", lambda: jsonable_encoder(row)),
    ):
        _, messages = _collect_pydantic_warnings(fn)
        assert messages == [], f"{type(row).__name__}.{label} warned: {messages}"


@pytest.fixture
def db_engine():
    engine = create_engine("sqlite:///:memory:")
    for cls in (Model, CacheService, CacheServiceInstance, Benchmark, ApiKey):
        cls.__table__.create(engine)
    yield engine
    engine.dispose()


def test_model_state_round_trip_and_serialization(db_engine):
    now = datetime.now(timezone.utc)
    with Session(db_engine) as session:
        session.add(
            Model(
                name="pd-model",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo",
                cluster_id=1,
                backend="vllm",
                state=ModelStateEnum.PARTIAL,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            Model(
                name="null-state-model",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/repo-2",
                cluster_id=1,
                backend="vllm",
                state=None,
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()

    with Session(db_engine) as session:
        partial_row = session.exec(select(Model).where(Model.name == "pd-model")).one()
        assert type(partial_row.state) is ModelStateEnum
        assert partial_row.state is ModelStateEnum.PARTIAL
        _assert_clean_serialization(partial_row)

        # Filtering with both enum members and plain strings matches the row.
        assert (
            session.exec(select(Model).where(Model.state == ModelStateEnum.PARTIAL))
            .one()
            .id
            == partial_row.id
        )
        assert (
            session.exec(select(Model).where(Model.state == "partial")).one().id
            == partial_row.id
        )
        assert (
            session.exec(
                select(Model).where(
                    Model.state.in_([ModelStateEnum.RUNNING, ModelStateEnum.PARTIAL])
                )
            )
            .one()
            .id
            == partial_row.id
        )

        null_row = session.exec(
            select(Model).where(Model.name == "null-state-model")
        ).one()
        assert null_row.state is None
        _assert_clean_serialization(null_row)


def test_cache_service_and_instance_state_round_trip_and_detached_public(db_engine):
    now = datetime.now(timezone.utc)
    with Session(db_engine) as session:
        session.add(
            CacheService(
                id=1,
                name="cs-1",
                cluster_id=1,
                provider_name="mooncake",
                owner_principal_id=1,
                state=CacheServiceStateEnum.RUNNING,
                config=CacheServiceConfig(
                    fields={"token": "secret"},
                    l2_storages=[
                        CacheServiceL2Storage(backend="s3", params={"key": "val"})
                    ],
                ),
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            CacheServiceInstance(
                id=1,
                name="csi-1",
                cache_service_id=1,
                worker_id=1,
                cluster_id=1,
                state=CacheServiceStateEnum.STARTING,
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()

    with Session(db_engine) as session:
        service = session.exec(select(CacheService)).one()
        assert type(service.state) is CacheServiceStateEnum
        assert service.state is CacheServiceStateEnum.RUNNING
        _assert_clean_serialization(service)

        public, messages = _collect_pydantic_warnings(lambda: _detached_public(service))
        assert messages == []
        assert public.state is CacheServiceStateEnum.RUNNING

        instance = session.exec(select(CacheServiceInstance)).one()
        assert type(instance.state) is CacheServiceStateEnum
        assert instance.state is CacheServiceStateEnum.STARTING
        _assert_clean_serialization(instance)


def test_benchmark_enum_columns_round_trip_and_nullable_load_type(db_engine):
    with Session(db_engine) as session:
        session.add(
            Benchmark(
                name="bm-1",
                cluster_id=1,
                model_instance_name="mi-1",
                target_mode=BenchmarkTargetModeEnum.ROUTE,
                load_type=BenchmarkLoadTypeEnum.CONCURRENCY,
            )
        )
        session.add(
            Benchmark(
                name="bm-null-load-type",
                cluster_id=1,
                model_instance_name="mi-2",
                target_mode=BenchmarkTargetModeEnum.INSTANCE,
                load_type=None,
            )
        )
        session.commit()

    with Session(db_engine) as session:
        bm = session.exec(select(Benchmark).where(Benchmark.name == "bm-1")).one()
        assert type(bm.target_mode) is BenchmarkTargetModeEnum
        assert bm.target_mode is BenchmarkTargetModeEnum.ROUTE
        assert type(bm.load_type) is BenchmarkLoadTypeEnum
        assert bm.load_type is BenchmarkLoadTypeEnum.CONCURRENCY
        _assert_clean_serialization(bm)

        bm_null = session.exec(
            select(Benchmark).where(Benchmark.name == "bm-null-load-type")
        ).one()
        assert type(bm_null.target_mode) is BenchmarkTargetModeEnum
        assert bm_null.target_mode is BenchmarkTargetModeEnum.INSTANCE
        assert bm_null.load_type is None
        _assert_clean_serialization(bm_null)


def test_api_key_scope_round_trip_and_edge_cases(db_engine):
    with Session(db_engine) as session:
        session.add(
            ApiKey(
                name="k-all",
                access_key="ak-all",
                hashed_secret_key="h-all",
                user_id=1,
                scope=[PermissionScope.ALL],
            )
        )
        session.add(
            ApiKey(
                name="k-multi-str",
                access_key="ak-multi",
                hashed_secret_key="h-multi",
                user_id=1,
                scope=["inference", "management"],
            )
        )
        session.add(
            ApiKey(
                name="k-empty",
                access_key="ak-empty",
                hashed_secret_key="h-empty",
                user_id=1,
                scope=[],
            )
        )
        session.commit()

    with Session(db_engine) as session:
        k_all = session.exec(select(ApiKey).where(ApiKey.name == "k-all")).one()
        assert k_all.scope == [PermissionScope.ALL]
        assert all(type(item) is PermissionScope for item in k_all.scope)
        _assert_clean_serialization(k_all)

        k_multi = session.exec(select(ApiKey).where(ApiKey.name == "k-multi-str")).one()
        assert k_multi.scope == [
            PermissionScope.INFERENCE,
            PermissionScope.MANAGEMENT,
        ]
        assert all(type(item) is PermissionScope for item in k_multi.scope)
        _assert_clean_serialization(k_multi)

        k_empty = session.exec(select(ApiKey).where(ApiKey.name == "k-empty")).one()
        assert k_empty.scope == []
        _assert_clean_serialization(k_empty)


@pytest.mark.parametrize(
    ("column", "expected_length"),
    [
        (Model.__table__.c.state, 64),
        (CacheService.__table__.c.state, 64),
        (CacheServiceInstance.__table__.c.state, 64),
        (Benchmark.__table__.c.target_mode, 255),
        (Benchmark.__table__.c.load_type, 255),
    ],
)
@pytest.mark.parametrize(
    "dialect",
    [postgresql.asyncpg.dialect(), mysql.dialect(), sqlite.dialect()],
)
def test_str_enum_columns_compile_to_varchar_without_check_constraint(
    column, expected_length, dialect
):
    assert isinstance(column.type, sa.Enum)
    assert isinstance(column.type, sa.String)
    assert not column.type.native_enum
    assert not column.type.create_constraint

    ddl = str(CreateColumn(column).compile(dialect=dialect))
    assert f"VARCHAR({expected_length})" in ddl
    assert "CHECK" not in ddl.upper()


@pytest.mark.parametrize(
    ("model_cls", "column", "enum_value", "str_value", "forbidden_cast"),
    [
        (
            Model,
            Model.state,
            ModelStateEnum.PARTIAL,
            "partial",
            "::modelstateenum",
        ),
        (
            CacheService,
            CacheService.state,
            CacheServiceStateEnum.RUNNING,
            "running",
            "::cacheservicestateenum",
        ),
        (
            CacheServiceInstance,
            CacheServiceInstance.state,
            CacheServiceStateEnum.RUNNING,
            "running",
            "::cacheservicestateenum",
        ),
        (
            Benchmark,
            Benchmark.target_mode,
            BenchmarkTargetModeEnum.INSTANCE,
            "model_instance",
            "::benchmarktargetmodeenum",
        ),
        (
            Benchmark,
            Benchmark.load_type,
            BenchmarkLoadTypeEnum.FIXED_RATE,
            "fixed_rate",
            "::benchmarkloadtypeenum",
        ),
    ],
)
def test_asyncpg_queries_omit_native_enum_casts(
    model_cls, column, enum_value, str_value, forbidden_cast
):
    dialect = postgresql.asyncpg.dialect()
    for stmt in (
        select(model_cls).where(column == enum_value),
        select(model_cls).where(column == str_value),
        select(model_cls).where(column.in_([enum_value])),
        select(model_cls).where(column.in_([str_value])),
    ):
        compiled = stmt.compile(
            dialect=dialect, compile_kwargs={"render_postcompile": True}
        )
        assert forbidden_cast not in str(compiled)

    sa_col = model_cls.__table__.c[column.key]
    type_impl = sa_col.type.dialect_impl(dialect)
    bind = type_impl.bind_processor(dialect)
    read = type_impl.result_processor(dialect, None)
    assert bind(enum_value) == str_value
    assert bind(str_value) == str_value
    assert read(str_value) is enum_value
    assert read(None) is None


@pytest.mark.parametrize(
    "dialect",
    [postgresql.asyncpg.dialect(), mysql.dialect(), sqlite.dialect()],
)
def test_api_key_scope_column_compiles_to_json(dialect):
    ddl = str(CreateColumn(ApiKey.__table__.c.scope).compile(dialect=dialect))
    assert "JSON" in ddl.upper()
