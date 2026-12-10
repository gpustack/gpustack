"""Setting and revoking an API key's inference request priority.

The one way to give a key a priority. It is a column on the key, declared
outside ``ApiKeyUpdate``, so the key's own create and update endpoints
cannot carry it. Reading it needs no endpoint: ``ApiKeyPublic`` carries the
value with the key, to whoever may already see the key. This router is the
whole of the permission to change one -- it is mounted with the
platform-admin routers (``routes.py``), and nothing below re-states that
check.

Setting it again replaces it, and revoking it returns the key to its
owner's default priority.
"""

from fastapi import APIRouter, Depends, Response, status
from sqlmodel import Field, SQLModel

from gpustack.api.auth import get_admin_user
from gpustack.api.exceptions import NotFoundException
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.principals import REQUEST_PRIORITY_MAX
from gpustack.server.deps import SessionDep
from gpustack.server.services import APIKeyService

router = APIRouter(dependencies=[Depends(get_admin_user)])


class APIKeyRequestPriorityUpdate(SQLModel):
    """What a grant carries: the priority and nothing else."""

    priority: int = Field(ge=0, le=REQUEST_PRIORITY_MAX)


async def _live_key(session: SessionDep, key_id: int) -> ApiKey:
    """The key a grant is about, for a platform admin."""
    key = await ApiKey.one_by_id(session, key_id)
    # The grant is of no use without the key, and a soft-deleted one must not
    # read as granted: the gateway's tables and ``/token-auth`` both refuse it.
    if key is None or key.deleted_at is not None:
        raise NotFoundException(message="Api key not found")
    return key


@router.put("/{key_id}/request-priority", status_code=status.HTTP_204_NO_CONTENT)
async def set_api_key_request_priority(
    session: SessionDep, key_id: int, grant_in: APIKeyRequestPriorityUpdate
):
    """Set the key's priority, replacing any earlier one."""
    key = await _live_key(session, key_id)
    # Through the key's own service, so the cached key -- and with it the
    # priority ``/token-auth`` answers with -- is dropped on every server.
    await APIKeyService(session).update(
        api_key=key, source={"request_priority": grant_in.priority}
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{key_id}/request-priority", status_code=status.HTTP_204_NO_CONTENT)
async def delete_api_key_request_priority(session: SessionDep, key_id: int):
    """Revoke the priority. The key then inherits its owner's default."""
    key = await _live_key(session, key_id)
    # Already revoked is the outcome asked for, so it is not an error.
    if key.request_priority is not None:
        await APIKeyService(session).update(
            api_key=key, source={"request_priority": None}
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
