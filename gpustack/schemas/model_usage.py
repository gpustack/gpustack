from datetime import date
from enum import Enum
from typing import Optional

from pydantic import ConfigDict
from sqlalchemy import BigInteger, Column, Integer, String
from sqlmodel import Field, SQLModel
from gpustack.mixins.active_record import ActiveRecordMixin


# Largest value the BIGINT usage quantity columns hold on every supported
# database. Quantities derived from client or reporter input are clamped to
# it: one out-of-range value would fail the whole usage flush batch.
USAGE_QUANTITY_MAX = 2**63 - 1


class OperationEnum(str, Enum):
    COMPLETION = "completion"
    CHAT_COMPLETION = "chat_completion"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    IMAGE_GENERATION = "image_generation"
    AUDIO_SPEECH = "audio_speech"
    AUDIO_TRANSCRIPTION = "audio_transcription"
    MCP_TOOL_CALL = "mcp_tool_call"


class ModelUsage(SQLModel, ActiveRecordMixin, table=True):
    __tablename__ = 'model_usages'
    id: Optional[int] = Field(default=None, primary_key=True)
    # FK-less on purpose — the whole table mirrors ``model_usage_details`` /
    # ``metered_usage``: a usage row is an attribution / audit record that must
    # outlive every entity it references. A ``SET NULL`` on parent delete would
    # erase which user / tenant / model / key the usage belongs to; keeping the
    # raw ids preserves attribution, and the read path resolves "does this still
    # exist?" live (marking gone entities ``(Deleted)``). The ``*_name`` columns
    # hold display snapshots alongside for when an id no longer resolves.
    user_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    user_name: Optional[str] = Field(default=None)
    model_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_name: str = Field(default=...)
    model_route_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    model_route_name: Optional[str] = Field(default=None)
    provider_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    provider_name: Optional[str] = Field(default=None)
    provider_type: Optional[str] = Field(default=None)
    cluster_name: Optional[str] = Field(default=None)
    cluster_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    api_key_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    api_key_name: Optional[str] = Field(default=None)
    access_key: Optional[str] = Field(default=None)
    api_key_is_custom: Optional[bool] = Field(default=None)
    # Tenant scope. Denormalized from the api_key/model used for the request.
    # This is the model/deployment owner principal.
    # NULL = global (admin acting in "All" mode). FK-less — see ``user_id``.
    owner_principal_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    # Consumer tenant scope, denormalized from the API key used for the request.
    # This can differ from owner_principal_id when one Org calls another Org's
    # shared models. FK-less — see ``user_id``.
    consumer_principal_id: Optional[int] = Field(
        default=None, sa_column=Column(Integer)
    )
    # Display-name + kind snapshot of the consumer principal, captured at
    # ingest so the Organization breakdown keeps showing the real name / can
    # tag personal (USER-kind) rows even after the principal is hard-deleted —
    # the same denormalization the ``*_name`` columns give the other
    # dimensions. ``kind`` is the ``PrincipalType`` value (``org`` / ``user`` /
    # ``group``). NULL on pre-upgrade rows (no backfill); the read path falls
    # back to a live principal lookup then.
    consumer_name: Optional[str] = Field(default=None)
    consumer_principal_kind: Optional[str] = Field(default=None)
    date: date
    prompt_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    completion_token_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    prompt_cached_token_count: int = Field(
        default=0, sa_column=Column(BigInteger, nullable=False, default=0)
    )
    request_count: int = Field(
        default=..., sa_column=Column(BigInteger, nullable=False)
    )
    # Media generation units — see ``ImageRequestParams`` and
    # ``compute_image_usage`` in ``gpustack/schemas/images.py`` for how they
    # are derived. Image generation is metered per image and per pixel, not
    # per token, so these are the quantities that make an
    # ``image_generation`` row meaningful; they stay 0 for text operations.
    image_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    # Sum of width x height over every generated image. 0 when the request
    # did not carry a parseable ``size`` (e.g. ``auto``); ``image_count`` is
    # still authoritative then.
    image_pixel_count: int = Field(
        default=0,
        sa_column=Column(BigInteger, nullable=False, default=0, server_default='0'),
    )
    operation: Optional[OperationEnum] = Field(default=None)
    # ``model`` for an inference request, ``mcp_tool`` for an MCP tools/call.
    # The MCP rows live in the same table so the same dashboard and export
    # read both. NULL on a model row for the server and tool dimensions.
    call_type: str = Field(
        default="model",
        sa_column=Column(String(32), nullable=False, server_default="model"),
    )
    mcp_server_id: Optional[int] = Field(default=None, sa_column=Column(Integer))
    tool_name: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )

    model_config = ConfigDict(protected_namespaces=())
