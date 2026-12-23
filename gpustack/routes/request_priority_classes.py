"""The request priority classes: readable by every authenticated
caller, editable by platform admins.

Reading is open to every authenticated caller: a key's grant names one, and a
request's recorded value has to be turned back into a name. Writing is a
platform-admin decision -- a class is a place in every queue on the platform,
not an Org's to define -- so every mutating route carries
``require_platform_admin``. The built-in classes are rows like any other
except that they cannot be renamed or deleted; their value and description
are the operator's to write. A class a user or an API key still names
cannot be deleted either, and the refusal says who uses it.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import require_platform_admin
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.principals import Principal
from gpustack.schemas.request_priority_classes import (
    RequestPriorityClass,
    RequestPriorityClassListParams,
    RequestPriorityClassPublic,
    RequestPriorityClassUpdate,
    RequestPriorityClassesPublic,
    make_default_request_priority_class,
    lock_request_priority_class,
)
from gpustack.server.deps import SessionDep

router = APIRouter()


async def _load(session: SessionDep, class_id: int) -> RequestPriorityClass:
    row = await RequestPriorityClass.one_by_id(session, class_id)
    if row is None:
        raise NotFoundException(message="Request priority class not found")
    return row


# A name and a value each belong to one class: both are looked up, by grant
# and by recorded request, so a second row with either would make the lookup
# ambiguous. Checked ahead of the database's own constraint so the message can
# name the class that got there first.
async def _refuse_taken(session: SessionDep, row: RequestPriorityClass, exclude: int):
    by_name = await RequestPriorityClass.one_by_field(session, "name", row.name)
    if by_name is not None and by_name.id != exclude:
        raise AlreadyExistsException(
            message=f"Request priority class '{row.name}' already exists."
        )
    by_value = await RequestPriorityClass.one_by_field(session, "value", row.value)
    if by_value is not None and by_value.id != exclude:
        raise AlreadyExistsException(
            message=(
                f"Request priority class '{by_value.name}' already has the "
                f"value {row.value}."
            )
        )


def _check_name(name: str):
    if not RequestPriorityClass.is_valid_name(name):
        raise InvalidException(
            message=(
                f"Request priority class name '{name}' must start with a lowercase "
                "letter and use only a-z, 0-9, '-' or '_', up to 32 characters."
            )
        )


@router.get("", response_model=RequestPriorityClassesPublic)
async def get_request_priority_classes(
    session: SessionDep,
    params: RequestPriorityClassListParams = Depends(),  # noqa: B008
):
    """List the classes, most urgent first unless asked otherwise."""
    return await RequestPriorityClass.paginated_by_query(
        session=session,
        fields={},
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by or [("value", "desc")],
    )


@router.get("/{class_id}", response_model=RequestPriorityClassPublic)
async def get_request_priority_class(session: SessionDep, class_id: int):
    return await _load(session, class_id)


@router.post(
    "",
    response_model=RequestPriorityClassPublic,
    status_code=201,
    dependencies=[Depends(require_platform_admin)],
)
async def create_request_priority_class(
    session: SessionDep, body: RequestPriorityClassUpdate
):
    _check_name(body.name)
    wants_default = bool(body.is_default)
    # Inserted without the mark, and made the default under the lock once the
    # row is there: two classes created as the default at once then run one
    # after the other, and the later one wins rather than both standing.
    row = RequestPriorityClass(
        name=body.name,
        value=body.value,
        description=body.description,
        builtin=False,
        is_default=False,
    )
    await _refuse_taken(session, row, exclude=0)
    try:
        created = await RequestPriorityClass.create(session, row)
    except IntegrityError:
        # Two admins adding the same class at once: the database's constraint
        # is the last word, and the message is the same.
        raise AlreadyExistsException(
            message=f"Request priority class '{body.name}' already exists."
        )
    if wants_default:
        created = await make_default_request_priority_class(session, created)
        await session.commit()
    return created


@router.put(
    "/{class_id}",
    response_model=RequestPriorityClassPublic,
    dependencies=[Depends(require_platform_admin)],
)
async def update_request_priority_class(
    session: SessionDep, class_id: int, body: RequestPriorityClassUpdate
):
    row = await _load(session, class_id)
    if row.builtin and body.name != row.name:
        raise InvalidException(
            message=f"Request priority class '{row.name}' is built in and cannot be renamed."
        )
    _check_name(body.name)
    await _refuse_taken(
        session,
        RequestPriorityClass(
            name=body.name, value=body.value, description=body.description
        ),
        exclude=row.id,
    )
    source = body.model_dump(exclude_unset=True)
    is_default = source.pop("is_default", None)
    if is_default is True:
        row = await make_default_request_priority_class(session, row)
    elif is_default is False and row.is_default:
        # Exactly one default, always: a class stops being it by another
        # becoming it, never by being cleared.
        raise InvalidException(
            message=(
                f"Request priority class '{row.name}' is the default; make another "
                "class the default first."
            )
        )
    try:
        await row.update(session, source)
    except IntegrityError:
        raise AlreadyExistsException(
            message=f"Request priority class '{body.name}' already exists."
        )
    return row


@router.delete(
    "/{class_id}", status_code=204, dependencies=[Depends(require_platform_admin)]
)
async def delete_request_priority_class(session: SessionDep, class_id: int):
    # Locked: a grant naming the class is refused from here on, rather than
    # landing on a row this deletion is about to take.
    row = await lock_request_priority_class(session, class_id)
    if row is None:
        raise NotFoundException(message="Request priority class not found")
    if row.builtin:
        raise InvalidException(
            message=(
                f"Request priority class '{row.name}' is built in and cannot be "
                "deleted."
            )
        )
    # A class in use cannot go: a user or a key naming it would be left
    # pointing at nothing. Counted here rather than enforced by a constraint,
    # so the refusal can say who uses it.
    users = (
        await session.exec(
            select(Principal.id).where(Principal.request_priority_class_id == row.id)
        )
    ).all()
    keys = (
        await session.exec(
            select(ApiKey.id).where(ApiKey.request_priority_class_id == row.id)
        )
    ).all()
    if row.is_default:
        raise ConflictException(
            message=(
                f"Request priority class '{row.name}' is the default for new users; "
                "make another class the default first."
            )
        )
    if users or keys:
        raise ConflictException(
            message=(
                f"Request priority class '{row.name}' is in use by {len(users)} user(s) "
                f"and {len(keys)} API key(s); reassign them first."
            )
        )
    await row.delete(session)
