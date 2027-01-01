from datetime import timezone, datetime
from enum import Enum
import json
import math
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Generic,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
)

from fastapi import Query
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, TypeAdapter, computed_field, field_validator, Field
import sqlalchemy as sa
from sqlalchemy import JSON as SQLAlchemyJSON, TypeDecorator
from sqlmodel.sql.sqltypes import AutoString

from gpustack.api.exceptions import InvalidException

T = TypeVar("T", bound=BaseModel)

# SQL INTEGER keys are signed 32-bit. Filters treating all nonpositive values
# as "all" only bind positive IDs to the database.
MAX_DATABASE_ID = 2**31 - 1
MIN_DATABASE_ID = -(2**31)
DatabaseIdOrAll = Annotated[int, Field(le=MAX_DATABASE_ID)]
DatabaseId = Annotated[DatabaseIdOrAll, Field(ge=MIN_DATABASE_ID)]


class PublicFields:
    id: int
    created_at: datetime
    updated_at: datetime
    deleted_at: Optional[datetime] = None


class Pagination(BaseModel):
    page: int
    perPage: int
    total: int
    totalPage: int


class ListParams(BaseModel):
    page: int = Query(default=1)
    # FIXME It uses camelCase but most APIs use snake_case. We might want to migrate to snake_case later.
    perPage: int = Query(default=100)
    watch: bool = Query(default=False)
    sort_by: Optional[str] = Query(
        default=None,
        description="Sorting in the format: field1,-field2,field3. A leading '-' indicates descending order.",
    )

    sortable_fields: ClassVar[List[str]] = []

    @field_validator('sort_by')
    def validate_sort_by(cls, v: Optional[str]) -> Optional[str]:
        """Validates the sort_by string format."""
        if not v:
            return v

        if not cls.sortable_fields:
            return v

        for field in v.split(','):
            field = field.strip()
            if not field:
                continue

            field_name = field[1:] if field.startswith('-') else field

            # Verify if the field is in the allowed sortable fields
            if field_name not in cls.sortable_fields:
                raise InvalidException(
                    f"Field '{field_name}' is not sortable. "
                    f"Allowed fields: {', '.join(cls.sortable_fields)}"
                )

        return v

    @computed_field
    @property
    def order_by(self) -> Optional[List[Tuple[str, str]]]:
        """
        Parses the sort_by string into a list of (field, direction) tuples.

        For example, "name,-created_at,status" will be parsed to:
        [("name", "asc"), ("created_at", "desc"), ("status", "asc")]

        Returns None if sort_by is not set.
        """
        if self.sort_by is None:
            return None

        order_by = []
        for field in self.sort_by.split(','):
            field = field.strip()
            if not field:
                continue

            if field.startswith('-'):
                direction = "desc"
                field_name = field[1:]
            else:
                direction = "asc"
                field_name = field

            order_by.append((field_name, direction))

        return order_by


class ItemList(BaseModel, Generic[T]):
    items: list[T] = Field(default_factory=list)


class PaginatedList(ItemList[T]):
    pagination: Pagination


class JSON(SQLAlchemyJSON):
    pass


class UTCDateTime(sa.TypeDecorator):
    impl = sa.TIMESTAMP(timezone=False)

    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            # Ensure the datetime is in UTC and clear tzinfo before storing
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        if value is not None:
            # Assume stored datetime is in UTC and attach tzinfo
            value = value.replace(tzinfo=timezone.utc)
        return value


class NullToEmptyString(sa.TypeDecorator):
    """AutoString column that maps SQL NULL back to ``""`` on read.

    openGauss with default ``sql_compatibility = A`` stores empty strings
    (``""``) as ``NULL``, which violates ``NOT NULL`` constraints on insert and
    returns ``None`` on select. Pairing this type with ``nullable=True`` lets
    empty strings persist on openGauss while keeping ORM attributes, Pydantic
    models, and API payloads as plain ``str`` (``""``) across all dialects.

    Note: columns using this type should not rely on SQL ``= ''`` or ``!= ''``
    predicates on openGauss A-compatibility (where ``""`` is stored as ``NULL``
    and equality comparisons evaluate to unknown). Filter in Python or handle
    ``IS NULL`` explicitly when querying at the SQL layer.
    """

    impl = AutoString

    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return ""
        return value

    def process_result_value(self, value, dialect):
        if value is None:
            return ""
        return value


class PreSerializedJSON:
    """Wrapper for a JSON string already serialized off the event loop via pydantic-core."""

    __slots__ = ("raw_json",)

    def __init__(self, raw_json: str):
        self.raw_json = raw_json


def has_non_finite_float(obj: Any) -> bool:
    """Return True if ``obj`` contains ``NaN`` or ``Infinity`` float values."""
    obj_type = type(obj)
    if obj_type is float:
        return not math.isfinite(obj)
    if obj_type is int or obj_type is str or obj_type is bool or obj is None:
        return False
    if obj_type is list or obj_type is tuple:
        for item in obj:
            if has_non_finite_float(item):
                return True
        return False
    if obj_type is dict:
        for val in obj.values():
            if has_non_finite_float(val):
                return True
        return False
    if isinstance(obj, BaseModel):
        for val in obj.__dict__.values():
            if has_non_finite_float(val):
                return True
        return False
    return False


def _dump_pydantic_column_json(
    adapter: TypeAdapter,
    value: Any,
    pydantic_type: Any,
    is_direct_type: bool,
    exclude_defaults: bool,
    exclude_none: bool,
    exclude_unset: bool,
) -> Optional[str]:
    """Serialize directly to a JSON string via pydantic-core, avoiding
    intermediate Python dicts/lists and pure-Python ``json.dumps``."""
    value_to_dump = (
        value
        if (is_direct_type and isinstance(value, pydantic_type))
        else adapter.validate_python(value)
    )
    # Reject NaN/Infinity explicitly rather than letting pydantic-core coerce
    # them into JSON null (which breaks required float fields on readback).
    if has_non_finite_float(value_to_dump):
        raise ValueError("Out of range float values are not JSON compliant")
    try:
        if isinstance(value_to_dump, BaseModel):
            return value_to_dump.model_dump_json(
                by_alias=True,
                exclude_defaults=exclude_defaults,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
            )
        return adapter.dump_json(
            value_to_dump,
            by_alias=True,
            exclude_defaults=exclude_defaults,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
        ).decode("utf-8")
    except (TypeError, ValueError):
        return None


def _dump_pydantic_column_value(
    adapter: TypeAdapter,
    value: Any,
    pydantic_type: Any,
    is_direct_type: bool,
    exclude_defaults: bool,
    exclude_none: bool,
    exclude_unset: bool,
) -> Any:
    value_to_dump = (
        value
        if (is_direct_type and isinstance(value, pydantic_type))
        else adapter.validate_python(value)
    )
    try:
        if isinstance(value_to_dump, BaseModel):
            # Use the instance's own serializer so subclass fields are preserved.
            return value_to_dump.model_dump(
                mode="json",
                by_alias=True,
                exclude_defaults=exclude_defaults,
                exclude_none=exclude_none,
                exclude_unset=exclude_unset,
            )
        return adapter.dump_python(
            value_to_dump,
            mode="json",
            by_alias=True,
            exclude_defaults=exclude_defaults,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
        )
    except (TypeError, ValueError):
        return jsonable_encoder(
            value_to_dump,
            exclude_defaults=exclude_defaults,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
        )


def pydantic_column_type(  # noqa: C901
    pydantic_type: Type[T],
    exclude_defaults: bool = False,
    exclude_none: bool = False,
    exclude_unset: bool = False,
    null_factory: Optional[Callable[[], T]] = None,
):
    _adapter: Optional[TypeAdapter] = None
    _is_direct_type = isinstance(pydantic_type, type)

    def _get_adapter() -> TypeAdapter:
        nonlocal _adapter
        if _adapter is None:
            _adapter = TypeAdapter(pydantic_type)
        return _adapter

    class PydanticJSONType(TypeDecorator, Generic[T]):
        impl = JSON()

        # https://docs.sqlalchemy.org/en/20/core/type_api.html#sqlalchemy.types.ExternalType.cache_ok
        cache_ok = True

        def __init__(self, json_encoder=json):
            self.json_encoder = json_encoder
            super(PydanticJSONType, self).__init__()

        def bind_processor(self, dialect):
            impl_processor = self.impl.bind_processor(dialect)
            dumps = self.json_encoder.dumps
            use_direct_json = (
                self.json_encoder is json
                and getattr(dialect, "_json_serializer", None) is None
            )

            def process(value: T):
                if value is None or value is JSON.NULL:
                    return impl_processor(value) if impl_processor else dumps(value)
                if isinstance(value, PreSerializedJSON):
                    if use_direct_json:
                        return value.raw_json
                    dumped = json.loads(value.raw_json)
                    return impl_processor(dumped) if impl_processor else dumps(dumped)
                if use_direct_json:
                    serialized = _dump_pydantic_column_json(
                        _get_adapter(),
                        value,
                        pydantic_type,
                        _is_direct_type,
                        exclude_defaults,
                        exclude_none,
                        exclude_unset,
                    )
                    if serialized is not None:
                        return serialized
                dumped = _dump_pydantic_column_value(
                    _get_adapter(),
                    value,
                    pydantic_type,
                    _is_direct_type,
                    exclude_defaults,
                    exclude_none,
                    exclude_unset,
                )
                return impl_processor(dumped) if impl_processor else dumps(dumped)

            return process

        def result_processor(self, dialect, coltype) -> Callable[[Any], Optional[T]]:
            impl_processor = self.impl.result_processor(dialect, coltype)

            def process(value):
                if impl_processor:
                    value = impl_processor(value)
                if value is None:
                    return null_factory() if null_factory is not None else None
                return _get_adapter().validate_python(value)

            return process

        def compare_values(self, x, y):
            return x == y

        def __repr__(self):
            return "JSON()"

        def __str__(self):
            return "JSON()"

    return PydanticJSONType


def str_enum_column_type(
    enum_cls: Type[Enum],
    *,
    length: int = 64,
) -> sa.Enum:
    """Non-native ``VARCHAR``-backed ``sa.Enum`` storing and loading enum values.

    Persists each member's ``.value`` (not its member name) in a plain
    ``VARCHAR(length)`` column with no database enum type and no ``CHECK``
    constraint, while hydrating rows back as ``enum_cls`` instances at the
    SQLAlchemy load boundary.
    """
    return sa.Enum(
        enum_cls,
        native_enum=False,
        values_callable=lambda members: [member.value for member in members],
        length=length,
        create_constraint=False,
    )


_IGNORE_CAMEL_CASE_FIELDS = {
    "owner_principal_id",
    "creator_id",
    "created_at",
    "updated_at",
    "deleted_at",
}


def pydantic_camel_case_generator(s: str) -> str:
    """
    Converts snake_case string to camelCase,
    but leaves fields in _IGNORE_CAMEL_CASE_FIELDS unchanged.

    E.g., "image_pull_policy" -> "imagePullPolicy",
          "created_at" -> "created_at",
          "type_" -> "type".
    """
    if s in _IGNORE_CAMEL_CASE_FIELDS:
        return s
    if s.endswith("_"):
        return s[:-1]
    return ''.join(w.capitalize() if i else w for i, w in enumerate(s.split('_')))
