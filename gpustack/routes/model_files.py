import logging
from typing import Optional, Tuple
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlmodel import String, cast, func, or_
from pathlib import Path
from sqlalchemy.orm import selectinload
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import (
    TenantContext,
    assert_cluster_visible,
    assert_cluster_writable,
    assert_org_owned_writable,
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.routes.worker_identity import fetch_worker_names
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import DatabaseId
from gpustack.schemas.models import ModelSource, SourceEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server.bus import Event, EventType, is_id_only
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.schemas.model_files import (
    ModelFile,
    ModelFileCreate,
    ModelFileListParams,
    ModelFilePublic,
    ModelFileStateEnum,
    ModelFileUpdate,
    ModelFilesPublic,
)

logger = logging.getLogger(__name__)

router = APIRouter()
_TOKENIZER_FILE_IDENTITY_FIELDS = frozenset(ModelSource.model_fields) | {
    "local_dir",
    "is_lora",
    "base_model",
}
_WORKER_MANAGED_FIELDS = frozenset(
    {
        "size",
        "download_progress",
        "resolved_paths",
        "state",
        "state_message",
    }
)
_EXTERNAL_PATH_CLEANUP_UNSUPPORTED_MESSAGE = (
    "Disk cleanup on delete is not supported for local_path or custom local_dir "
    "model files."
)


def _is_system_principal(ctx: TenantContext) -> bool:
    return getattr(ctx.user, "kind", None) == PrincipalType.SYSTEM


def _has_external_disk_location(
    source: Optional[SourceEnum], local_dir: Optional[str]
) -> bool:
    return source == SourceEnum.LOCAL_PATH or bool((local_dir or "").strip())


def _to_model_file_public(
    model_file: ModelFile,
    worker_name: Optional[str] = None,
) -> ModelFilePublic:
    return ModelFilePublic.model_validate(model_file, from_attributes=True).model_copy(
        update={"worker_name": worker_name}
    )


async def _hydrate_model_file_event(event: Event) -> None:
    if event.type == EventType.DELETED:
        return
    data = event.data
    if isinstance(data, dict):
        if is_id_only(data):
            return
        worker_id = data.get("worker_id")
    else:
        worker_id = getattr(data, "worker_id", None)
    worker_name: Optional[str] = None
    if worker_id is not None:
        try:
            async with async_session() as session:
                worker_names = await fetch_worker_names(session, [worker_id])
            worker_name = worker_names.get(worker_id)
        except Exception as e:
            logger.warning(
                f"Failed to resolve worker name for model file watch event "
                f"(worker_id={worker_id}): {e}"
            )
    if isinstance(data, ModelFilePublic):
        event.data = data.model_copy(update={"worker_name": worker_name})
    elif isinstance(data, dict):
        event.data = {**data, "worker_name": worker_name}
    else:
        event.data = _to_model_file_public(data, worker_name)


_hydrate_model_file_event._cacheable = True  # caller-independent hydration


async def _authorize_model_file_worker(
    session: AsyncSession, ctx: TenantContext, worker_id: Optional[int]
) -> Tuple[Worker, Cluster]:
    if worker_id is None:
        raise InvalidException(message="A target worker is required")

    not_found = f"Worker {worker_id} not found"
    worker = await Worker.one_by_id(session, worker_id)
    if worker is None or worker.deleted_at is not None or worker.cluster_id is None:
        raise NotFoundException(message=not_found)

    cluster = await Cluster.one_by_id(session, worker.cluster_id)
    assert_cluster_visible(ctx, cluster, not_found_message=not_found)
    if cluster.deleted_at is not None:
        raise NotFoundException(message=not_found)
    # Visibility constrains SYSTEM accounts to their cluster; shared access
    # alone does not grant permission to manage files on its workers.
    assert_cluster_writable(ctx, cluster)
    return worker, cluster


def _model_file_search_clause(search: str):
    lower_search = search.lower()
    return or_(
        *[
            func.lower(cast(ModelFile.resolved_paths, String)).like(
                f"%{lower_search}%"
            ),
            func.lower(ModelFile.huggingface_repo_id).like(f"%{lower_search}%"),
            func.lower(ModelFile.huggingface_filename).like(f"%{lower_search}%"),
            func.lower(ModelFile.model_scope_model_id).like(f"%{lower_search}%"),
            func.lower(ModelFile.model_scope_file_path).like(f"%{lower_search}%"),
            func.lower(ModelFile.local_path).like(f"%{lower_search}%"),
        ]
    )


def _normalize_model_file_order_by(order_by):
    if not order_by:
        return order_by
    new_order_by = []
    for field, direction in order_by:
        if field == "source":
            # add additional sorting fields for deterministic ordering
            new_order_by.append((field, direction))
            new_order_by.append(("huggingface_repo_id", direction))
            new_order_by.append(("huggingface_filename", direction))
            new_order_by.append(("model_scope_model_id", direction))
            new_order_by.append(("model_scope_file_path", direction))
            new_order_by.append(("local_path", direction))
        elif field == "resolved_paths":
            # resolved_paths is a JSON field; replace ordering with expression
            new_order_by.append((cast(ModelFile.resolved_paths, String), direction))
        else:
            new_order_by.append((field, direction))
    return new_order_by


@router.get("", response_model=ModelFilesPublic)
async def get_model_files(
    ctx: TenantContextDep,
    params: ModelFileListParams = Depends(),
    search: str = None,
    worker_id: DatabaseId = None,
    include_tokenizer_only: bool = False,
):
    fields = {"worker_id": worker_id} if worker_id else {}

    if params.watch:
        # Old Worker clients treat all replayed files as full weight downloads.
        # Require an explicit protocol opt-in even when the Worker previously
        # advertised support and has just been downgraded.
        include_tokenizers = include_tokenizer_only or (
            getattr(ctx.user, "kind", None) != PrincipalType.SYSTEM
        )

        def filter_func(data: ModelFile) -> bool:
            return (include_tokenizers or not data.tokenizer_only) and (
                not search or search_model_file_filter(data, search)
            )

        return StreamingResponse(
            tenant_streaming(
                ModelFile,
                ctx,
                fields=fields,
                filter_func=filter_func,
                event_transform=_hydrate_model_file_event,
            ),
            media_type="text/event-stream",
        )

    extra_conditions = list(tenant_list_conditions(ctx, ModelFile))
    if search:
        extra_conditions.append(_model_file_search_clause(search))

    async with async_session() as session:
        result = await ModelFile.paginated_by_query(
            session=session,
            fields=fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=_normalize_model_file_order_by(params.order_by),
        )
        worker_names = await fetch_worker_names(
            session, (item.worker_id for item in result.items)
        )
        items = [
            _to_model_file_public(item, worker_names.get(item.worker_id))
            for item in result.items
        ]
        return ModelFilesPublic(items=items, pagination=result.pagination)


def search_model_file_filter(data: ModelFile, search: str) -> bool:
    if (
        (
            data.huggingface_repo_id
            and search.lower() in data.huggingface_repo_id.lower()
        )
        or (
            data.huggingface_filename
            and search.lower() in data.huggingface_filename.lower()
        )
        or (
            data.model_scope_model_id
            and search.lower() in data.model_scope_model_id.lower()
        )
        or (
            data.model_scope_file_path
            and search.lower() in data.model_scope_file_path.lower()
        )
        or (data.local_path and search.lower() in data.local_path.lower())
        or (data.resolved_paths and search.lower() in data.resolved_paths[0].lower())
    ):
        return True

    return False


@router.get("/{id}", response_model=ModelFilePublic)
async def get_model_file(session: SessionDep, ctx: TenantContextDep, id: int):
    model_file = await ModelFile.one_by_id(session, id)
    assert_resource_visible(
        ctx, model_file, not_found_message=f"Model file {id} not found"
    )
    worker_names = await fetch_worker_names(session, [model_file.worker_id])
    return _to_model_file_public(model_file, worker_names.get(model_file.worker_id))


@router.post(
    "",
    response_model=ModelFilePublic,
)
async def create_model_file(
    session: SessionDep, ctx: TenantContextDep, model_file_in: ModelFileCreate
):
    worker, cluster = await _authorize_model_file_worker(
        session, ctx, model_file_in.worker_id
    )
    if (
        _has_external_disk_location(model_file_in.source, model_file_in.local_dir)
        and model_file_in.cleanup_on_delete
    ):
        raise InvalidException(message=_EXTERNAL_PATH_CLEANUP_UNSUPPORTED_MESSAGE)
    fields = {
        "worker_id": model_file_in.worker_id,
        "source_index": model_file_in.model_source_index,
        "local_dir": model_file_in.local_dir,
    }
    existing = await ModelFile.one_by_fields(session, fields)
    if existing:
        raise AlreadyExistsException(
            message="Model file with the same model source already exists on the worker."
        )

    if model_file_in.local_dir is not None:
        fields = {
            "worker_id": model_file_in.worker_id,
            "local_dir": model_file_in.local_dir,
        }
        worker_existing_files = await ModelFile.all_by_field(
            session, field="worker_id", value=model_file_in.worker_id
        )
        if worker_existing_files:
            for file in worker_existing_files:
                if (
                    file.local_dir is not None
                    and file.huggingface_filename is None
                    and file.model_scope_file_path is None
                    and Path(file.local_dir).resolve()
                    == Path(model_file_in.local_dir).resolve()
                ):
                    raise AlreadyExistsException(
                        message=f"The local directory {model_file_in.local_dir} is already occupied by {file.readable_source} on this worker."
                    )
    try:
        create_data = model_file_in.model_dump(exclude=_WORKER_MANAGED_FIELDS)
        model_file = ModelFile(
            **create_data,
            resolved_paths=[],
            source_index=model_file_in.model_source_index,
            cluster_id=cluster.id,
            owner_principal_id=cluster.owner_principal_id,
        )
        model_file = await ModelFile.create(session, model_file)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to create model file: {e}")

    return _to_model_file_public(model_file, worker.name)


@router.put(
    "/{id}",
    response_model=ModelFilePublic,
)
async def update_model_file(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    model_file_in: ModelFileUpdate,
):
    model_file = await ModelFile.one_by_id(session, id)
    assert_resource_visible(
        ctx, model_file, not_found_message=f"Model file {id} not found"
    )
    assert_org_owned_writable(ctx, model_file, resource_label="model file")
    # The target worker fixes both the tenant scope and the event destination.
    if (
        "worker_id" in model_file_in.model_fields_set
        and model_file_in.worker_id != model_file.worker_id
    ):
        raise InvalidException(message="The target worker cannot be changed")
    if model_file.tokenizer_only and any(
        getattr(model_file_in, name) != getattr(model_file, name)
        for name in _TOKENIZER_FILE_IDENTITY_FIELDS & model_file_in.model_fields_set
    ):
        raise InvalidException(message="Tokenizer file identity cannot be changed")
    existing_source = getattr(model_file, "source", None)
    existing_local_dir = getattr(model_file, "local_dir", None)
    existing_cleanup = getattr(model_file, "cleanup_on_delete", None)
    is_system = _is_system_principal(ctx)
    if not is_system:
        if (
            "source" in model_file_in.model_fields_set
            and existing_source is not None
            and model_file_in.source != existing_source
        ):
            raise InvalidException(message="Model file source cannot be changed")
        if (
            "local_dir" in model_file_in.model_fields_set
            and model_file_in.local_dir != existing_local_dir
        ):
            raise InvalidException(
                message="Model file local directory cannot be changed"
            )
    effective_source = (
        model_file_in.source
        if "source" in model_file_in.model_fields_set
        else existing_source
    )
    effective_local_dir = (
        model_file_in.local_dir
        if "local_dir" in model_file_in.model_fields_set
        else existing_local_dir
    )
    effective_cleanup = (
        model_file_in.cleanup_on_delete
        if "cleanup_on_delete" in model_file_in.model_fields_set
        else existing_cleanup
    )
    if (
        _has_external_disk_location(effective_source, effective_local_dir)
        and effective_cleanup
        and effective_cleanup != existing_cleanup
    ):
        raise InvalidException(message=_EXTERNAL_PATH_CLEANUP_UNSUPPORTED_MESSAGE)

    update_source = (
        model_file_in
        if is_system
        else {
            key: getattr(model_file_in, key, None)
            for key in model_file_in.model_fields_set - _WORKER_MANAGED_FIELDS
        }
    )

    try:
        await model_file.update(session, update_source)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update model file: {e}")

    worker_names = await fetch_worker_names(session, [model_file.worker_id])
    return _to_model_file_public(model_file, worker_names.get(model_file.worker_id))


@router.delete(
    "/{id}",
)
async def delete_model_file(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    cleanup: Optional[bool] = None,
):
    model_file = await ModelFile.one_by_id(
        session, id, options=[selectinload(ModelFile.instances)]
    )
    assert_resource_visible(
        ctx, model_file, not_found_message=f"Model file {id} not found"
    )
    assert_org_owned_writable(ctx, model_file, resource_label="model file")

    if model_file.instances:
        model_instance_names = ", ".join(
            [model_instance.name for model_instance in model_file.instances]
        )
        raise ConflictException(
            message=f"Cannot delete the model file. It's being used by model instances: {model_instance_names}.",
        )

    is_external = _has_external_disk_location(
        getattr(model_file, "source", None),
        getattr(model_file, "local_dir", None),
    )
    if is_external and cleanup is True:
        raise InvalidException(message=_EXTERNAL_PATH_CLEANUP_UNSUPPORTED_MESSAGE)

    try:
        effective_cleanup = False if is_external else cleanup
        if (
            effective_cleanup is not None
            and model_file.cleanup_on_delete != effective_cleanup
        ):
            model_file.cleanup_on_delete = effective_cleanup
            await model_file.update(session)

        await model_file.delete(session)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to delete model file: {e}")


@router.post(
    "/{id}/reset",
    response_model=ModelFilePublic,
)
async def reset_model_file(session: SessionDep, ctx: TenantContextDep, id: int):
    model_file = await ModelFile.one_by_id(session, id)
    assert_resource_visible(
        ctx, model_file, not_found_message=f"Model file {id} not found"
    )
    assert_org_owned_writable(ctx, model_file, resource_label="model file")

    try:
        model_file.state = ModelFileStateEnum.DOWNLOADING
        model_file.download_progress = 0
        model_file.state_message = ""

        await model_file.update(session)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update model file: {e}")

    worker_names = await fetch_worker_names(session, [model_file.worker_id])
    return _to_model_file_public(model_file, worker_names.get(model_file.worker_id))
