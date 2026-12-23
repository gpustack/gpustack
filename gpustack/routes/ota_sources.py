"""Per-kind source configuration for the three kinds of OTA content.

A top-level resource rather than a ``/source`` child of each consumer. Hanging it
off ``/inference-backends`` put a fixed segment inside the ``/{id}`` namespace,
where it resolved only because it was mounted first — a reader cannot tell
``source`` from a backend id, and moving the mount would silently turn the
endpoint into a 422. One family also matches how the content is administered:
all three kinds are configured on one screen, beside ``/source-probe``.

``kind`` carries the same names ``GET /source-probe`` reports its ``kinds`` map
under, so a client that read the status addresses the configuration without a
translation table.

More sources per kind grow *below* ``{kind}`` (``/{kind}/sources[/{id}]``): a
source id is per-table, so ``{kind}`` never gives up its segment to an id.
"""

from enum import Enum
from typing import Dict, List

from fastapi import APIRouter, Request, Response
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.routes import cache_providers, inference_backend, model_sets
from gpustack.schemas.role_images import reject_removing_live_role_versions
from gpustack.schemas.router_source import (
    CUSTOM_ROUTER_SOURCE_NAME,
    RouterImageSource,
    RouterOverrideEntry,
    normalize_router_json,
    role_images_from_router_entries,
    router_entries_from_sources,
)
from gpustack.schemas.source import SourceContent, SourceTypeEnum
from gpustack.server.deps import SessionDep
from gpustack.server.sources.probe import running_refresher
from gpustack.server.sources.routes import (
    SourceConfig,
    SourceConfigSpec,
    SourceConfigUpsert,
    SourceWriteResult,
    delete_source_config,
    get_source_config,
    read_builtin_document,
    reload_source_config,
    update_source_config,
)

router = APIRouter()


class SourceKind(str, Enum):
    """Which kind of content a request configures. An enum, so an unknown kind is
    a 422 naming them rather than a 404 from a dict lookup, and a generated
    client gets the union. The kinds an OTA server publishes carry
    ``OfficialKind.name`` verbatim.
    """

    CATALOG = "catalog"
    COMMUNITY_BACKEND = "community-backend"
    BUILT_IN_BACKEND = "built-in-backend"
    ROUTER = "router"
    CACHE_PROVIDER = "cache-provider"


async def _reject_taking_away_a_router_version_in_use(
    session: AsyncSession, proposed: List[SourceContent]
) -> None:
    """Refuse a router source write that would remove a standalone role image
    currently used by a live PD deployment."""
    overrides = await RouterOverrideEntry.all(session)
    proposed_entries = router_entries_from_sources(proposed)
    try:
        await reject_removing_live_role_versions(
            session,
            role_images_from_router_entries(overrides),
            role_images_from_router_entries(proposed_entries),
        )
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc


# The standalone PD router image source. URL-only and with no BUILTIN row — its
# baseline is the packaged ``gpustack_runner/router.py.json`` catalog.
ROUTER_SOURCE_SPEC = SourceConfigSpec(
    source_cls=RouterImageSource,
    normalize=normalize_router_json,
    custom_name=CUSTOM_ROUTER_SOURCE_NAME,
    allowed_types=(SourceTypeEnum.URL,),
    pre_write_check=_reject_taking_away_a_router_version_in_use,
)


# Each kind's binding for the shared engine, from the module that owns that
# content — the specs carry in-use checks that live there.
_SPECS: Dict[SourceKind, SourceConfigSpec] = {
    SourceKind.CATALOG: model_sets.CATALOG_SOURCE_SPEC,
    SourceKind.COMMUNITY_BACKEND: inference_backend.COMMUNITY_BACKEND_SPEC,
    SourceKind.BUILT_IN_BACKEND: inference_backend.BUILTIN_BACKEND_SPEC,
    SourceKind.ROUTER: ROUTER_SOURCE_SPEC,
    SourceKind.CACHE_PROVIDER: cache_providers.CACHE_PROVIDER_SOURCE_SPEC,
}


@router.get("/{kind}")
async def get_config(kind: SourceKind, session: SessionDep) -> SourceConfig:
    return await get_source_config(session, _SPECS[kind])


@router.put("/{kind}")
async def update_config(
    kind: SourceKind, session: SessionDep, source_in: SourceConfigUpsert
) -> SourceWriteResult:
    return await update_source_config(session, _SPECS[kind], source_in)


@router.delete("/{kind}")
async def delete_config(kind: SourceKind, session: SessionDep) -> SourceConfig:
    return await delete_source_config(session, _SPECS[kind])


@router.get("/{kind}/builtin")
async def get_builtin_document(kind: SourceKind, session: SessionDep) -> Response:
    """Download the packaged baseline, the document to edit a custom one from.

    A file response rather than a field on ``GET /{kind}``: a baseline runs to
    hundreds of KB, which every read of the configuration screen would otherwise
    carry for the sake of a button pressed once.
    """
    content = await read_builtin_document(session, _SPECS[kind])
    return Response(
        content=content,
        media_type="application/yaml",
        headers={
            "Content-Disposition": f'attachment; filename="{kind.value}-builtin.yaml"'
        },
    )


@router.post("/{kind}/reload")
async def reload_config(
    kind: SourceKind, request: Request, session: SessionDep
) -> SourceWriteResult:
    return await reload_source_config(
        session, _SPECS[kind], running_refresher(request.app.state)
    )
