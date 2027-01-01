from typing import TYPE_CHECKING, Optional

from sqlalchemy.ext.asyncio import AsyncConnection
from sqlmodel.ext.asyncio.session import AsyncSession

if TYPE_CHECKING:
    from gpustack.server.db_readiness import DatabaseReadiness

engine = None
# Set on the server only, once the database is initialized.
readiness: Optional["DatabaseReadiness"] = None


async def get_session():
    """
    Create a session for database operations.

    Note: expire_on_commit=False is required for async SQLAlchemy to prevent
    lazy loading errors after commit. See: https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html
    """
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session


def async_session(bind: Optional[AsyncConnection] = None) -> AsyncSession:
    """
    Get an AsyncSession with default expire_on_commit=False.

    Args:
        bind: A connection to run the session on instead of one from the
            engine's pool. The caller keeps ownership of it: closing the
            session does not close the connection.

    Returns:
        AsyncSession: Configured session with expire_on_commit=False
    """
    if bind is None and engine is None:
        raise RuntimeError("Database not initialized. Call init_database() first.")

    return AsyncSession(bind if bind is not None else engine, expire_on_commit=False)
