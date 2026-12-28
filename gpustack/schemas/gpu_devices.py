from typing import ClassVar, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, field_validator
from sqlmodel import SQLModel, Column, Field

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import ListParams, PaginatedList, pydantic_column_type
from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.schemas.workers import (
    GPUCoreInfo,
    GPUDeviceStatus,
    GPUMaintenance,
    GPUNetworkInfo,
    MemoryInfo,
)

# GPUDevice is a view created from the `workers` table.


class GPUDeviceBase(GPUDeviceStatus, BaseModel):
    # Each row of this view is projected out of the workers.status JSON, and
    # the driver hands those columns back as plain dicts. Declaring them with
    # pydantic_column_type validates each row once at the load boundary, so
    # every reader of the view holds the declared models and serializes typed
    # values instead of dicts.
    core: Optional[GPUCoreInfo] = Field(
        default=None, sa_column=Column(pydantic_column_type(GPUCoreInfo))
    )
    memory: Optional[MemoryInfo] = Field(
        default=None, sa_column=Column(pydantic_column_type(MemoryInfo))
    )
    network: Optional[GPUNetworkInfo] = Field(
        default=None, sa_column=Column(pydantic_column_type(GPUNetworkInfo))
    )
    id: str
    worker_id: int
    worker_name: str
    worker_ip: str
    worker_ifname: str
    cluster_id: int
    # NULL = belongs to a worker on a global cluster.
    owner_principal_id: Optional[int] = None


class GPUDevice(GPUDeviceBase, SQLModel, BaseModelMixin, table=True):
    __tablename__ = "gpu_devices_view"
    __mapper_args__ = {'primary_key': ["id"]}


class GPUDeviceListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "name",
        "index",
        "cluster_id",
        "worker_name",
        "vendor",
        "temperature",
        "core.utilization_rate",
        "memory.utilization_rate",
        "created_at",
        "updated_at",
    ]


class GPUDeviceLabelOption(BaseModel):
    """Existing values for one exact GPU device label key."""

    key: str
    values: List[str]


class GPUDeviceUpdate(BaseModel):
    """Editable control-plane fields for a single GPU device.

    Omitted fields preserve their current values.
    """

    labels: Optional[Dict[str, str]] = None
    maintenance: Optional[GPUMaintenance] = None

    @field_validator("labels")
    @classmethod
    def validate_labels(
        cls, value: Optional[Dict[str, str]]
    ) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        from gpustack.utils.gpu_config import validate_gpu_label_map

        return validate_gpu_label_map(value)


class GPUDeviceLabelsUpdate(BaseModel):
    """Labels to add or overwrite on every selected GPU device.

    Unspecified keys are preserved. An empty labels dictionary makes no changes.
    """

    gpu_ids: List[str] = Field(min_length=1)
    labels: Dict[str, str]

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, value: Dict[str, str]) -> Dict[str, str]:
        from gpustack.utils.gpu_config import validate_gpu_label_map

        return validate_gpu_label_map(value)


class GPUDevicePublic(GPUDeviceBase):
    # Unlike WorkerPublic (SQLModel-based, from_attributes=True), this class
    # is plain pydantic — without from_attributes the streaming path's
    # _convert_to_public_class(GPUDevice) raises ValidationError and kills
    # the watch stream on the first replayed event.
    model_config = ConfigDict(from_attributes=True)

    labels: Dict[str, str] = Field(default_factory=dict)
    maintenance: Optional[GPUMaintenance] = Field(default=None)


class GPUDeviceAllocation(BaseModel):
    """VRAM that one model instance holds on a GPU device."""

    model_id: int
    model_name: str
    model_instance_id: int
    model_instance_name: str
    state: ModelInstanceStateEnum
    vram: int = Field(description="Bytes held on this GPU, whatever the state.")


class GPUDeviceAllocations(BaseModel):
    """How the scheduler accounts for the VRAM of a GPU device, in bytes."""

    total: Optional[int] = None
    system_reserved: int = 0
    allocated: int = 0
    allocatable: Optional[int] = Field(
        default=None,
        description=(
            "VRAM the scheduler may still allocate. With unified memory it is "
            "also limited by the remaining host memory."
        ),
    )
    items: List[GPUDeviceAllocation] = Field(default_factory=list)
    hidden_vram: int = Field(
        default=0,
        description="VRAM held by model instances the caller may not view.",
    )


GPUDevicesPublic = PaginatedList[GPUDevicePublic]
