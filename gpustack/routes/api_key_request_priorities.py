"""Granting an API key an inference request priority.

The one way to give a key a priority. The key's own create and update
endpoints have no such field, so this router is the whole of the permission:
it is mounted with the platform-admin routers (``routes.py``), and nothing
below re-states that check.

A grant is a fact about one key, so the key is the path: setting it again
replaces it, and revoking it returns the key to its owner's default priority.
"""

import logging

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.exc import IntegrityError

from gpustack.api.auth import get_admin_user
from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.api_key_request_priorities import (
    APIKeyRequestPriority,
    APIKeyRequestPriorityPublic,
    APIKeyRequestPriorityUpdate,
)
from gpustack.schemas.principals import Principal
from gpustack.server.deps import SessionDep
from gpustack.server.services import APIKeyRequestPriorityService

router = APIRouter(dependencies=[Depends(get_admin_user)])

logger = logging.getLogger(__name__)


def _to_public(grant: APIKeyRequestPriority) -> APIKeyRequestPriorityPublic:
    return APIKeyRequestPriorityPublic.model_validate(grant, from_attributes=True)


async def _live_key(session: SessionDep, key_id: int) -> ApiKey:
    key = await ApiKey.one_by_id(session, key_id)
    # The grant is of no use without the key, and a soft-deleted one must not
    # read as granted: the gateway's tables and ``/token-auth`` both refuse it.
    if key is None or key.deleted_at is not None:
        raise NotFoundException(message="Api key not found")
    return key


async def _live_grant(session: SessionDep, key_id: int):
    return await APIKeyRequestPriority.one_by_fields(
        session, {"api_key_id": key_id, "deleted_at": None}
    )


@router.get("/{key_id}/request-priority", response_model=APIKeyRequestPriorityPublic)
async def get_api_key_request_priority(session: SessionDep, key_id: int):
    await _live_key(session, key_id)
    grant = await _live_grant(session, key_id)
    if grant is None:
        raise NotFoundException(message="Api key has no request priority")
    return _to_public(grant)


@router.put("/{key_id}/request-priority", response_model=APIKeyRequestPriorityPublic)
async def set_api_key_request_priority(
    session: SessionDep,
    key_id: int,
    grant_in: APIKeyRequestPriorityUpdate,
    admin: Principal = Depends(get_admin_user),
):
    """Set the key's priority, replacing any earlier grant."""
    key = await _live_key(session, key_id)
    # Any earlier grant, a revoked one included: the key allows a single
    # row, so a soft-deleted one has to be taken back over rather than
    # collided with.
    grant = await APIKeyRequestPriority.one_by_fields(session, {"api_key_id": key_id})
    if grant is None:
        try:
            grant = await APIKeyRequestPriority.create(
                session,
                APIKeyRequestPriority(
                    api_key_id=key.id,
                    owner_principal_id=key.owner_principal_id,
                    priority=grant_in.priority,
                    granted_by=admin.id,
                ),
            )
        except IntegrityError as e:
            # Two grants racing on one key: the loser learns of the winner
            # here. Its row is the answer, not an error to retry past.
            await session.rollback()
            raise ConflictException(
                message="Api key request priority was set concurrently; read it again"
            ) from e
    else:
        await grant.update(
            session,
            {
                "priority": grant_in.priority,
                "granted_by": admin.id,
                "deleted_at": None,
            },
        )
    await APIKeyRequestPriorityService(session).invalidate(key.id)
    return _to_public(grant)


@router.delete("/{key_id}/request-priority", status_code=status.HTTP_204_NO_CONTENT)
async def delete_api_key_request_priority(session: SessionDep, key_id: int):
    """Revoke the priority. The key then inherits its owner's default."""
    await _live_key(session, key_id)
    grant = await _live_grant(session, key_id)
    # Already revoked is the outcome asked for, so it is not an error.
    if grant is not None:
        await grant.delete(session)
        await APIKeyRequestPriorityService(session).invalidate(key_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
