"""One searchable entry span. Complete traces live in Tempo."""

from typing import Optional

from sqlalchemy import BigInteger, Index, SmallInteger, String, text
from sqlalchemy.dialects.mysql import VARCHAR
from sqlmodel import Field, SQLModel

# Request identifiers are opaque, case-sensitive strings on every backend.
_REQUEST_ID = String(255).with_variant(VARCHAR(255, collation="utf8mb4_bin"), "mysql")
_ORDER = ("started_ns", "trace_id", "entry_span_id")


class RequestTraceEntry(SQLModel, table=True):
    __tablename__ = "request_trace_entries"
    __table_args__ = (
        Index("ix_trace_page", "model_id", "scope", *_ORDER),
        # Partial indexes only store disconnects. Other engines need the
        # equality key before the ordering columns to avoid scanning all rows.
        Index(
            "ix_trace_disconnect",
            "model_id",
            "scope",
            *_ORDER,
            postgresql_where=text("disconnected"),
        ).ddl_if(dialect="postgresql"),
        Index(
            "ix_trace_disconnect", "model_id", "scope", "disconnected", *_ORDER
        ).ddl_if(dialect=("mysql", "sqlite")),
        # Keep successful requests and spans without an HTTP status out of
        # the partial index. The page index already serves recent 2xx entries.
        Index(
            "ix_trace_status",
            "model_id",
            "scope",
            "status_class",
            *_ORDER,
            postgresql_where=text("status_class IS NOT NULL AND status_class <> 2"),
        ).ddl_if(dialect="postgresql"),
        # Equality on the HTTP class keeps all matching codes in time order.
        Index(
            "ix_trace_status", "model_id", "scope", "status_class", "started_ns"
        ).ddl_if(dialect="mysql"),
        Index(
            "ix_trace_instance", "model_id", "scope", "instance_id", "started_ns"
        ).ddl_if(dialect="mysql"),
        Index("ix_trace_request", "request_id"),
        Index("ix_trace_expiry", "started_ns"),
    )

    trace_id: str = Field(primary_key=True, max_length=32)
    entry_span_id: str = Field(primary_key=True, max_length=16)
    model_id: int
    scope: str = Field(max_length=8)
    started_ns: int = Field(sa_type=BigInteger)
    duration_ns: int = Field(sa_type=BigInteger)
    request_id: Optional[str] = Field(default=None, sa_type=_REQUEST_ID)
    instance_id: Optional[int] = None
    instance_name: Optional[str] = Field(default=None, max_length=255)
    engine_phase: Optional[str] = Field(default=None, max_length=8)
    observed_by: str = Field(max_length=255)
    path: Optional[str] = Field(default=None, max_length=255)
    status_code: Optional[int] = None
    status_class: Optional[int] = Field(default=None, sa_type=SmallInteger)
    response_flags: Optional[str] = Field(default=None, max_length=255)
    disconnected: bool
    stream: Optional[bool] = None
