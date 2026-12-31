from datetime import datetime
from enum import Enum
from hashlib import sha256
from typing import ClassVar, List, Optional
from sqlmodel import (
    JSON,
    BigInteger,
    Column,
    Field,
    ForeignKey,
    Integer,
    Relationship,
    SQLModel,
    Text,
)

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import ListParams, PaginatedList
from gpustack.schemas.links import (
    ModelInstanceDraftModelFileLink,
    ModelInstanceModelFileLink,
)
from gpustack.schemas.models import ModelSource, ModelInstance

TOKENIZER_ONLY_SOURCE_INDEX_PREFIX = "tokenizer-only:"


def tokenizer_only_source_index(source: ModelSource, worker_id: int) -> str:
    """A tokenizer file is reusable independently of full model files on the Worker."""
    key = f"{worker_id}:{source.model_source_index}"
    return TOKENIZER_ONLY_SOURCE_INDEX_PREFIX + sha256(key.encode()).hexdigest()


class ModelFileStateEnum(str, Enum):
    ERROR = "error"
    DOWNLOADING = "downloading"
    READY = "ready"


class ModelFileBase(SQLModel, ModelSource):
    local_dir: Optional[str] = None
    worker_id: Optional[int] = None
    cleanup_on_delete: Optional[bool] = None

    is_lora: bool = Field(default=False, nullable=False)
    base_model: Optional[str] = Field(default=None, nullable=True)

    size: Optional[int] = Field(sa_column=Column(BigInteger), default=None)
    download_progress: Optional[float] = None
    resolved_paths: List[str] = Field(sa_column=Column(JSON), default=[])
    state: ModelFileStateEnum = ModelFileStateEnum.DOWNLOADING
    state_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )


class ModelFile(ModelFileBase, BaseModelMixin, table=True):
    __tablename__ = 'model_files'
    id: Optional[int] = Field(default=None, primary_key=True)

    # Unique index of the model source
    source_index: Optional[str] = Field(index=True, unique=True, default=None)

    @property
    def tokenizer_only(self) -> bool:
        return bool(
            self.source_index
            and self.source_index.startswith(TOKENIZER_ONLY_SOURCE_INDEX_PREFIX)
        )

    # Tenant scope. Server-derived from worker→cluster on creation; not
    # exposed on the create payload to avoid clients smuggling overrides.
    cluster_id: Optional[int] = Field(default=None)
    owner_principal_id: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, ForeignKey("principals.id"), nullable=True),
    )

    instances: list[ModelInstance] = Relationship(
        sa_relationship_kwargs={"lazy": "noload"},
        back_populates="model_files",
        link_model=ModelInstanceModelFileLink,
    )

    draft_instances: list[ModelInstance] = Relationship(
        back_populates="draft_model_files",
        link_model=ModelInstanceDraftModelFileLink,
        sa_relationship_kwargs={"lazy": "noload"},
    )


class ModelFileListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "source",
        "worker_id",
        "state",
        "resolved_paths",
        "created_at",
        "updated_at",
    ]


class ModelFileCreate(ModelFileBase):
    pass


class ModelFileUpdate(ModelFileBase):
    pass


class ModelFilePublic(
    ModelFileBase,
):
    id: int
    # Server-owned index preserved by GET and model file watch events.
    source_index: Optional[str] = None
    # Server-derived cluster scope denormalized from worker on create; kept
    # off ModelFileBase / Create / Update so clients cannot smuggle overrides.
    cluster_id: Optional[int] = None
    # Hydrated on read and watch from Worker.name (not stored on model_files).
    worker_name: Optional[str] = None
    # The owning Org, denormalized from worker → cluster on create.
    # Lives on the row but is intentionally absent from ModelFileBase
    # (and therefore from Create / Update payloads) since clients
    # must not smuggle their own tenant override. Surfaced here so
    # list / get responses can render which Org owns the file.
    owner_principal_id: Optional[int] = None
    created_at: datetime
    updated_at: datetime


ModelFilesPublic = PaginatedList[ModelFilePublic]
