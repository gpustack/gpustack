from types import SimpleNamespace

import pytest

from gpustack.routes.mcp_servers import (
    _user_principal_ids,
    mcp_server_allowed_for_user,
)
from gpustack.schemas.model_routes import AccessPolicyEnum


class _FakeSession:
    """Answers each query from a table keyed by a fragment of its SQL.

    A table may hold a list of row sets, consumed in call order, so a helper
    that asks twice can be given two different answers.
    """

    def __init__(self, tables):
        self._tables = tables
        self._calls = {}

    async def exec(self, statement):
        text = str(statement)
        for marker, rows in self._tables.items():
            if marker in text:
                if isinstance(rows, list) and rows and isinstance(rows[0], list):
                    index = self._calls.get(marker, 0)
                    self._calls[marker] = index + 1
                    rows = rows[min(index, len(rows) - 1)]
                return SimpleNamespace(all=lambda bound=rows: bound)
        return SimpleNamespace(all=lambda: [])


def _server(policy):
    return SimpleNamespace(id=7, slug="docs", access_policy=policy)


@pytest.mark.asyncio
async def test_a_public_server_admits_anonymous_callers():
    assert await mcp_server_allowed_for_user(
        _FakeSession({}), _server(AccessPolicyEnum.PUBLIC), None
    )


@pytest.mark.asyncio
async def test_an_authed_server_needs_an_authenticated_caller():
    session = _FakeSession({})
    assert not await mcp_server_allowed_for_user(
        session, _server(AccessPolicyEnum.AUTHED), None
    )
    assert await mcp_server_allowed_for_user(
        session, _server(AccessPolicyEnum.AUTHED), SimpleNamespace(id=5, is_admin=False)
    )


@pytest.mark.asyncio
async def test_a_platform_admin_is_admitted_everywhere():
    session = _FakeSession({})
    assert await mcp_server_allowed_for_user(
        session,
        _server(AccessPolicyEnum.ALLOWED_PRINCIPALS),
        SimpleNamespace(id=1, is_admin=True),
    )


@pytest.mark.asyncio
async def test_allowed_principals_denies_a_caller_with_no_grant():
    session = _FakeSession({"mcp_server_principals": []})
    assert not await mcp_server_allowed_for_user(
        session,
        _server(AccessPolicyEnum.ALLOWED_PRINCIPALS),
        SimpleNamespace(id=5, is_admin=False),
    )


@pytest.mark.asyncio
async def test_a_direct_user_grant_admits_the_caller():
    session = _FakeSession(
        {
            "mcp_server_principals": [5],
            "principal_memberships": [],
        }
    )
    assert await mcp_server_allowed_for_user(
        session,
        _server(AccessPolicyEnum.ALLOWED_PRINCIPALS),
        SimpleNamespace(id=5, is_admin=False),
    )


@pytest.mark.asyncio
async def test_a_group_grant_admits_a_member_of_that_group():
    # The user belongs to group 20; the grant names group 20.
    session = _FakeSession(
        {
            "mcp_server_principals": [20],
            "principal_memberships": [20],
        }
    )
    assert await mcp_server_allowed_for_user(
        session,
        _server(AccessPolicyEnum.ALLOWED_PRINCIPALS),
        SimpleNamespace(id=5, is_admin=False),
    )


@pytest.mark.asyncio
async def test_a_grant_for_another_principal_is_denied():
    session = _FakeSession(
        {
            "mcp_server_principals": [999],
            "principal_memberships": [],
        }
    )
    assert not await mcp_server_allowed_for_user(
        session,
        _server(AccessPolicyEnum.ALLOWED_PRINCIPALS),
        SimpleNamespace(id=5, is_admin=False),
    )


@pytest.mark.asyncio
async def test_the_principal_closure_is_two_hops_deep():
    """A user in a group that is in an Org is a member of the Org; one more
    hop than that is not followed."""
    session = _FakeSession({"principal_memberships": [[20], [30]]})
    ids = await _user_principal_ids(session, 5)
    assert ids == {5, 20, 30}
