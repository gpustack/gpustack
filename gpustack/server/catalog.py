from datetime import date
import logging
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from pathlib import Path
from fastapi import APIRouter
import requests
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.schemas.model_sets import (
    ModelSet,
    DraftModel,
    ModelSetPublic,
    ModelSpec,
)
from gpustack.schemas.catalog_source import (
    CatalogModelEntry,
    KIND_DRAFT,
    KIND_MODEL_SET,
)
from gpustack.schemas.models import SourceEnum
from gpustack.schemas.workers import GPUDeviceStatus
from gpustack.utils import file
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.model_catalog import filter_specs_by_gpu

logger = logging.getLogger(__name__)

router = APIRouter()

# Bounded because this read is on the start-up path, and on every leader start.
_CATALOG_FETCH_TIMEOUT = 30


def sort_model_sets(model_sets: List[ModelSet]) -> List[ModelSet]:
    """
    Sort model sets by order asc, then by release_date desc
    """
    return sorted(
        model_sets,
        key=lambda x: (
            x.order if x.order is not None else float('inf'),
            -(x.release_date.toordinal() if x.release_date else date.min.toordinal()),
        ),
    )


# ---- DB-backed catalog accessors ----
# The catalog is materialized into CatalogModelEntry by CatalogSourceController
# (from managed CatalogSource rows). These accessors read that table; the
# catalog is small (hundreds of rows) so loading + Python filtering per request
# is cheap and mirrors the previous in-memory behavior.


def _entry_to_model_set(entry: CatalogModelEntry) -> ModelSet:
    """Reconstruct a ModelSet (specs inline) from an entry, with its stable id."""
    model_set = ModelSet(**entry.payload)
    model_set.id = entry.id
    return model_set


def _entry_to_public(entry: CatalogModelEntry) -> ModelSetPublic:
    """Public model set (no specs) with the stable id and source stamp."""
    data = {
        **entry.payload,
        "id": entry.id,
        "source_name": entry.source_name,
        "source_type": entry.source_type,
    }
    return ModelSetPublic(**data)


async def _model_set_entries(session: AsyncSession) -> List[CatalogModelEntry]:
    return await CatalogModelEntry.all_by_fields(session, {"kind": KIND_MODEL_SET})


async def catalog_entry_marks(session: AsyncSession, kind: str) -> Tuple:
    """What identifies the state of the catalog rows of ``kind``: each one's
    id, payload hash and source, read without their payloads. The source
    decides whether a configuration shows as GPUStack's or an admin's, and
    moves alone when another catalog carries the same record."""
    rows = await session.exec(
        select(
            CatalogModelEntry.id,
            CatalogModelEntry.payload_hash,
            CatalogModelEntry.source_name,
            CatalogModelEntry.source_type,
        )
        .where(CatalogModelEntry.kind == kind)
        .order_by(CatalogModelEntry.id)
    )
    return tuple(tuple(row) for row in rows.all())


def only_modelscope(model_sets: List[ModelSet]) -> bool:
    """Whether every spec of ``model_sets`` deploys from ModelScope, as the
    catalog GPUStack serves where Hugging Face is out of reach does."""
    specs = [spec for model_set in model_sets for spec in model_set.specs]
    return bool(specs) and all(spec.source == SourceEnum.MODEL_SCOPE for spec in specs)


# The model set rows ``catalog_on_modelscope`` last read, by their marks, and
# what it made of them.
_on_modelscope: Dict[str, Any] = {}


async def catalog_on_modelscope(session: AsyncSession) -> bool:
    """Whether the catalog in service deploys from ModelScope: the hub a model
    without one of its own, such as a local path, takes its draft model from.

    Asked on every scheduling pass and instance sync of such a model, so the
    model sets are read and parsed again only when a row of them changed.
    """
    marks = await catalog_entry_marks(session, KIND_MODEL_SET)
    if _on_modelscope.get("marks") != marks:
        entries = await _model_set_entries(session)
        _on_modelscope.update(
            marks=marks,
            value=only_modelscope([_entry_to_model_set(entry) for entry in entries]),
        )
    return _on_modelscope["value"]


async def get_model_sets(session: AsyncSession) -> List[ModelSetPublic]:
    """All catalog model sets as public objects, in catalog display order."""
    entries = await _model_set_entries(session)
    return sort_model_sets([_entry_to_public(entry) for entry in entries])


async def get_model_set_specs(session: AsyncSession, id: int) -> List[ModelSpec]:
    """The specs of one model set, or [] when the id is not a model set."""
    entry = await CatalogModelEntry.one_by_id(session, id)
    if entry is None or entry.kind != KIND_MODEL_SET:
        return []
    return ModelSet(**entry.payload).specs


async def get_catalog_draft_models(session: AsyncSession) -> List[DraftModel]:
    entries = await CatalogModelEntry.all_by_fields(session, {"kind": KIND_DRAFT})
    return [DraftModel(**entry.payload) for entry in entries]


async def get_catalog_spec_by_source_key(
    session: AsyncSession,
    model_source_key: str,
    gpus: Optional[List[GPUDeviceStatus]] = None,
    backend: Optional[str] = None,
) -> Optional[ModelSpec]:
    """Find a default recipe compatible with the candidate GPUs and backend.

    Catalog display order takes precedence across model sets. Within a set,
    use the catalog's first matching recipe per mode, preferring standard mode.
    Without GPUs, only unrestricted recipes are eligible. If candidate GPUs
    select different deployment settings, leave the choice to the caller.
    """
    model_sets = sort_model_sets(
        [_entry_to_model_set(entry) for entry in await _model_set_entries(session)]
    )
    for model_set in model_sets:
        specs = [
            spec
            for spec in model_set.specs
            if spec.model_source_key == model_source_key
            and (backend is None or spec.backend == backend)
        ]
        if specs:
            return _default_spec_for_gpus(specs, gpus or [])
    return None


def _default_spec_for_gpus(
    specs: List[ModelSpec], gpus: List[GPUDeviceStatus]
) -> Optional[ModelSpec]:
    selected = None
    excluded = {"gpu_filters", "mode", "name"}
    # Evaluate each GPU separately so a mixed fleet cannot lend one device's
    # vendor and another device's compute capability to the same recipe.
    gpu_groups = [[gpu] for gpu in gpus] or [[]]
    for devices in gpu_groups:
        matches = filter_specs_by_gpu(devices, specs)
        if not matches:
            return None
        candidate = next(
            (spec for spec in matches if spec.mode == "standard"), matches[-1]
        )
        if selected is not None and selected.model_dump(
            exclude=excluded
        ) != candidate.model_dump(exclude=excluded):
            return None
        selected = candidate
    return selected


def prepare_chat_templates(data_dir: str):
    source_dir = pkg_resources.files("gpustack").joinpath("assets/chat_templates")
    target_dir = Path(data_dir).joinpath("chat_templates")

    if not os.path.exists(source_dir):
        return

    file.copy_with_owner(source_dir, target_dir)


def read_builtin_catalog_text(model_catalog_file: Optional[str] = None) -> str:
    """Read the raw catalog YAML text from a local file or URL.

    An explicit ``model_catalog_file`` (path or URL) wins, else the packaged
    file with HF/ModelScope variant detection. Blocking I/O (and the variant
    network probe) — the leader seed calls it via ``asyncio.to_thread``.
    """
    if model_catalog_file is None:
        model_catalog_file = get_builtin_model_catalog_file()

    parsed_url = urlparse(model_catalog_file)
    if parsed_url.scheme in ("http", "https"):
        response = requests.get(model_catalog_file, timeout=_CATALOG_FETCH_TIMEOUT)
        response.raise_for_status()
        return response.text
    with open(model_catalog_file, "r") as f:
        return f.read()


def configured_catalog_hub() -> Optional[SourceEnum]:
    """The explicitly selected hub, or None for automatic detection."""
    if envs.MODEL_CATALOG_SOURCE in ("modelscope", "model_scope"):
        return SourceEnum.MODEL_SCOPE
    if envs.MODEL_CATALOG_SOURCE == "huggingface":
        return SourceEnum.HUGGING_FACE
    return None


def get_builtin_model_catalog_file() -> str:
    """Select the packaged catalog, probing the hubs only in automatic mode."""
    hub = configured_catalog_hub()
    if hub is None and envs.MODEL_CATALOG_SOURCE not in ("", "auto"):
        logger.warning(
            "Invalid GPUSTACK_MODEL_CATALOG_SOURCE. Expected auto, huggingface "
            "or modelscope. Falling back to automatic detection."
        )

    use_modelscope = hub == SourceEnum.MODEL_SCOPE
    if hub is None:
        use_modelscope = not can_access("https://huggingface.co") and can_access(
            "https://modelscope.cn"
        )
        if use_modelscope:
            logger.info(
                "Cannot access https://huggingface.co, using ModelScope model catalog."
            )
    filename = (
        "model-catalog-modelscope.yaml" if use_modelscope else "model-catalog.yaml"
    )
    return str(pkg_resources.files("gpustack.assets").joinpath(filename))


def can_access(url: str) -> bool:
    """
    Check if the URL is accessible
    """
    try:
        response = requests.get(url, timeout=3)
        return response.status_code >= 200 and response.status_code < 300
    except requests.RequestException:
        return False
