from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from gpustack.schemas.models import (
    ModelSource,
    ModelSpecBase,
    canonical_builtin_backend_name,
    canonicalize_role_backends,
)
from gpustack.schemas.source import SourceTypeEnum
from gpustack.schemas.gpu_filters import GPUFilters

# Re-exported: the model-catalog code and its tests import GPUFilters from
# this module.
__all__ = ["GPUFilters"]


class ModelSpec(ModelSpecBase):
    name: Optional[str] = None

    @field_validator("backend", mode="before")
    @classmethod
    def _canonicalize_backend(cls, v):
        return canonical_builtin_backend_name(v)

    @field_validator("roles")
    @classmethod
    def _canonicalize_role_backends(cls, v):
        return canonicalize_role_backends(v)

    quantization: Optional[str] = None
    mode: Optional[str] = "standard"
    gpu_filters: Optional[GPUFilters] = None
    # The principal the model would be created under, stamped
    # server-side by the evaluation route from the caller's context
    # (never trusted from the client). Lets compatibility checks see
    # the same Org-scoped backend versions a real deploy would —
    # BackendFrameworkFilter resolves Hybrid backend rows by it, and
    # make_hashable_key adds it to the evaluation cache key explicitly
    # so results don't leak across Orgs. None = Platform-only view
    # (catalog specs, admin in "All" mode).
    #
    # ``exclude=True`` keeps it out of every serialized response: the
    # UI merges the evaluation result's default_spec back into the
    # model-create payload, and ModelCreate.owner_principal_id is a
    # non-nullable int — echoing ``null`` there fails validation with
    # a 422.
    owner_principal_id: Optional[int] = Field(default=None, exclude=True)

    # The cluster the model would be evaluated against, stamped
    # server-side by the evaluation route from the request's top-level
    # cluster_id (never trusted from the client). ``ModelSpecBase``
    # deliberately has no cluster_id, but vGPU/InstanceType checks
    # resolve pools per cluster. Excluded from responses for the same
    # merge-back reason as owner_principal_id.
    cluster_id: Optional[int] = Field(default=None, exclude=True)


class SizeUnit(str, Enum):
    MILLION = "M"
    BILLION = "B"
    TRILLION = "T"


class ModelSetBase(BaseModel):
    name: str
    id: Optional[int] = None
    description: Optional[str] = None
    order: Optional[int] = None
    home: Optional[str] = None
    icon: Optional[str] = None
    categories: Optional[List[str]] = None
    capabilities: Optional[List[str]] = None
    size: Optional[float] = None
    activated_size: Optional[float] = None
    size_unit: Optional[SizeUnit] = None
    licenses: Optional[List[str]] = None
    release_date: Optional[date] = None
    experimental: Optional[bool] = None

    model_config = ConfigDict(protected_namespaces=())


class ModelSetPublic(ModelSetBase):
    # Source-origin display: which source this set came from (None for the
    # packaged built-in catalog, which the UI shows without a badge).
    source_name: Optional[str] = None
    source_type: Optional[SourceTypeEnum] = None
    # The deployment recipe the set is deployed through. A model only
    # upstream recipes cover is listed with no id and no specs of its own.
    recipe_id: Optional[str] = None


class ModelSet(ModelSetBase):
    specs: List[ModelSpec]


class DraftModel(ModelSource):
    name: str
    algorithm: str
    description: Optional[str] = None


class Catalog(BaseModel):
    model_sets: List[ModelSet]
    draft_models: List[DraftModel]
    # Deployment recipes a catalog of an admin's own carries, replacing the
    # platform's. A catalog listing none leaves the platform's serving.
    recipes: Optional[List[Dict[str, Any]]] = None
    # A catalog of an admin's own layered over the platform's (the official
    # one once fetched, else the packaged one) rather than replacing it: its
    # model sets, draft models and recipes join the platform's by name, its own
    # winning, and the platform's keep updating.
    include_platform_entries: bool = False
