"""The organization deletion guard.

Deleting an Org cascades the rows that point at it. The guard exists so the
operator sees a conflict instead of silently losing tenant-owned resources, so
every tenant-scoped table has to be named in it.
"""

from types import SimpleNamespace

import pytest

from gpustack.routes.organizations import _has_resources


class _FakeSession:
    """Answers a row for statements naming one table fragment, and records
    every statement so a test can assert on the query itself."""

    def __init__(self, present):
        self._present = present
        self.statements = []

    async def exec(self, statement):
        self.statements.append(statement)
        text = str(statement)
        for marker in self._present:
            if marker in text:
                return SimpleNamespace(first=lambda: (1,))
        return SimpleNamespace(first=lambda: None)


@pytest.mark.asyncio
async def test_mcp_servers_block_organization_deletion():
    session = _FakeSession({"mcp_servers"})

    blockers = await _has_resources(session, owner_principal_id=7)

    assert "mcp_servers" in blockers
    # The check is scoped to the Org's live rows, not any MCP server at all.
    mcp_statement = next(
        statement for statement in session.statements if "mcp_servers" in str(statement)
    )
    where = str(mcp_statement.whereclause)
    assert "owner_principal_id" in where
    assert "deleted_at" in where


@pytest.mark.asyncio
async def test_an_organization_with_no_mcp_servers_adds_no_blocker():
    session = _FakeSession(set())

    assert "mcp_servers" not in await _has_resources(session, owner_principal_id=7)
