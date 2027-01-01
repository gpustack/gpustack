"""Database-related utilities shared across GPUStack components."""

from contextlib import contextmanager
import hashlib
import logging
import math
import re
import time
from typing import Iterator, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

import asyncpg
from sqlalchemy import Engine, event, text
from sqlalchemy.dialects.postgresql import base as pg_base

logger = logging.getLogger(__name__)

_pg_version_patched = False

DEFAULT_MIGRATION_LOCK_TIMEOUT_SECONDS = 600
_MIGRATION_LOCK_LOG_INTERVAL_SECONDS = 30.0
_PG_MIGRATION_LOCK_POLL_INTERVAL_SECONDS = 2.0
_MYSQL_MIGRATION_LOCK_SLICE_SECONDS = 30
_MYSQL_MAX_LOCK_NAME_LENGTH = 64
_MYSQL_DB_HASH_LENGTH = 16

OPENGAUSS_SHA256_AUTH_HINT = (
    "If you are connecting to openGauss, standard PostgreSQL drivers do not "
    "support openGauss's default sha256-only password format "
    "(password_encryption_type = 2). Configure password_encryption_type = 1 "
    "(dual sha256 + md5 storage) or 0 (md5) via gs_guc reload "
    '(e.g., gs_guc reload -D <data_dir> -c "password_encryption_type = 1"; '
    "in-session SET is not supported) and reset the role password with "
    "ALTER USER <role> WITH PASSWORD '...'."
)


def opengauss_sha256_auth_hint(exc: BaseException) -> Optional[str]:
    """Return setup guidance when a PostgreSQL driver fails openGauss's sha256 auth.

    openGauss assigns auth code 10 to its proprietary sha256 handshake, which
    collides with PostgreSQL's AuthenticationSASL (also code 10). Standard
    libpq/psycopg2 and asyncpg parse that payload as an unsupported SASL
    mechanism list.
    """
    msg = str(exc).lower()
    if (
        "unsupported sasl authentication methods requested by the server" in msg
        or "none of the server's sasl authentication mechanisms are supported" in msg
    ):
        return OPENGAUSS_SHA256_AUTH_HINT
    return None


def connect_with_opengauss_auth_hint(connectable):
    """Open a sync SQLAlchemy connection and attach openGauss sha256 guidance on failure.

    Only wraps connection establishment so errors raised while running queries
    or migrations over an established connection pass through untouched.
    """
    try:
        return connectable.connect()
    except Exception as exc:
        hint = (
            opengauss_sha256_auth_hint(exc)
            if connectable.dialect.name == "postgresql"
            else None
        )
        if hint:
            raise RuntimeError(f"{exc}\n{hint}") from exc
        raise


def _set_autocommit_off(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("SET SESSION autocommit=0")
    finally:
        cursor.close()


def disable_mysql_autocommit(engine: Engine) -> None:
    """Turn session autocommit off on every connection a MySQL engine opens.

    asyncmy and PyMySQL only send ``SET AUTOCOMMIT`` when the requested mode
    differs from the server status they have cached. OceanBase does not report
    autocommit in its handshake, so the drivers take it for off and leave it
    on: each statement then commits by itself, rollback undoes nothing and
    ``FOR UPDATE`` locks end with their statement.

    A connect listener is used rather than the drivers' ``init_command`` so
    that one given in the database URL still runs. Engines of other dialects
    are left alone.
    """
    if engine.dialect.name == "mysql":
        event.listen(engine, "connect", _set_autocommit_off)


# Query parameters dropped before the probe connects. ``options`` uses libpq's
# ``-c...`` syntax, which asyncpg does not accept. ``target_session_attrs``
# would refuse a node that cannot accept writes, and this probe only reads
# ``version()``, which every node in a cluster reports identically; leaving it
# in place would fail startup whenever the DSN happens to name a standby.
PROBE_EXCLUDED_PARAMS = {'options', 'target_session_attrs'}


def _netloc_host_list(hosts: str, ports: str) -> Optional[str]:
    """Render libpq's comma-separated host and port lists as one netloc.

    Only a list naming a port for every host is rendered. SQLAlchemy's asyncpg
    dialect accepts no other count and raises ``ArgumentError`` on one, so a
    list that does not pair up cannot reach an engine either way; giving it a
    default here would only send the probe somewhere the engine will never go.

    Args:
        hosts: Comma-separated host list, as it appeared in the query string.
        ports: Comma-separated port list, as it appeared in the query string.

    Returns:
        The ``host:port,host:port`` form asyncpg's DSN parser reads, or None
        when the two lists do not pair up.
    """
    host_list = [h.strip() for h in hosts.split(',')]
    port_list = [p.strip() for p in ports.split(',')]
    if len(host_list) != len(port_list) or not all(host_list) or not all(port_list):
        return None
    return ','.join(
        # A bare IPv6 address carries colons of its own and has to be bracketed
        # before a port can be appended to it.
        f'[{host}]:{port}' if ':' in host else f'{host}:{port}'
        for host, port in zip(host_list, port_list)
    )


# One ``host=<host>:<port>`` token: a hostname or IPv4 address and a port. An
# IPv6 address does not fit, and SQLAlchemy's dialect cannot split one in this
# spelling either.
_HOST_PORT_TOKEN = re.compile(r'^[^:,\[\]]+:\d+$')


def _netloc_host_port_list(host_tokens: List[str]) -> Optional[str]:
    """Render repeated ``host=<host>:<port>`` tokens as one netloc.

    This is the multihost spelling SQLAlchemy documents for its asyncpg
    dialect. Only a list in which every token carries a port is rendered: the
    dialect raises ``ArgumentError`` when one does not, so such a list cannot
    reach an engine either way.

    Args:
        host_tokens: Every ``host`` value from the query string, in order.

    Returns:
        The tokens joined with commas, which is already the
        ``host:port,host:port`` form asyncpg's DSN parser reads, or None when
        a token does not spell one host with a port.
    """
    if not all(_HOST_PORT_TOKEN.match(token) for token in host_tokens):
        return None
    return ','.join(host_tokens)


def _probe_dsn(db_url: str) -> str:
    """Build the DSN the openGauss probe connects with.

    asyncpg reads the host list from the netloc only: ``host`` and ``port`` in
    the query string are ignored outright, so a URL naming several nodes would
    leave the probe talking to whichever one the netloc happens to name. That
    is the node most likely to be unreachable, since listing several is what an
    operator does when one of them may be, and the probe failing takes startup
    down with it before an engine is ever built. Moving the list into the
    netloc lets asyncpg try each node in turn.

    Both spellings SQLAlchemy's dialect accepts are read: libpq's
    ``host=a,b&port=1,2`` and the ``host=a:1&host=b:2`` form its own
    documentation uses. Mixing the two is an error in the dialect and is left
    for it to report.

    Args:
        db_url: The PostgreSQL URL as configured.

    Returns:
        A DSN with ``PROBE_EXCLUDED_PARAMS`` removed and a usable host list
        moved into the netloc. The netloc is left as it stands otherwise.
    """
    parsed = urlparse(db_url)
    params: List[Tuple[str, str]] = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k not in PROBE_EXCLUDED_PARAMS
    ]
    hosts = [v for k, v in params if k == 'host' and v]
    ports = [v for k, v in params if k == 'port' and v]
    if len(hosts) == 1 and ports:
        netloc_hosts = _netloc_host_list(hosts[0], ports[-1])
    elif hosts and not ports:
        netloc_hosts = _netloc_host_port_list(hosts)
    else:
        netloc_hosts = None
    if netloc_hosts is None:
        return urlunparse(parsed._replace(query=urlencode(params)))

    params = [(k, v) for k, v in params if k not in ('host', 'port')]
    userinfo, sep, _ = parsed.netloc.rpartition('@')
    return urlunparse(
        parsed._replace(netloc=userinfo + sep + netloc_hosts, query=urlencode(params))
    )


async def is_opengauss(db_url: str) -> bool:
    """Return True when the PostgreSQL-shaped URL points at openGauss.

    Opens a one-off asyncpg connection and inspects ``SELECT version()`` —
    openGauss reports itself with ``openGauss`` in the version string
    rather than ``PostgreSQL``.

    Args:
        db_url: The PostgreSQL URL as configured.

    Returns:
        True when the server identifies itself as openGauss.
    """
    try:
        conn = await asyncpg.connect(dsn=_probe_dsn(db_url))
    except Exception as exc:
        hint = opengauss_sha256_auth_hint(exc)
        if hint:
            raise RuntimeError(f"{exc}\n{hint}") from exc
        raise
    try:
        version_str = await conn.fetchval("SELECT version()")
    finally:
        await conn.close()
    return 'openGauss' in (version_str or '')


def patch_pg_version_info() -> None:
    """Teach SQLAlchemy's PGDialect to parse openGauss version strings.

    openGauss presents itself with the PostgreSQL dialect but reports
    ``(openGauss X.Y.Z build ...)`` — or a variant such as
    ``(openGauss-lite X.Y.Z-RC3 build ...)`` — instead of
    ``PostgreSQL X.Y.Z``, which SQLAlchemy's default regex rejects
    with ``AssertionError``.
    We delegate to the original parser first so future upstream fixes
    are preserved, and only fall back to an openGauss regex on failure.

    Idempotent: safe to call multiple times.
    """
    global _pg_version_patched
    if _pg_version_patched:
        return
    _pg_version_patched = True

    orig_get_server_version_info = pg_base.PGDialect._get_server_version_info

    def _patched(self, connection):
        try:
            return orig_get_server_version_info(self, connection)
        except AssertionError:
            v = connection.exec_driver_sql("select pg_catalog.version()").scalar()
            m = re.search(r"openGauss\S* (\d+)\.(\d+)(?:\.(\d+))?", v or "")
            if not m:
                raise
            return tuple(int(x) if x is not None else 0 for x in m.group(1, 2, 3))

    pg_base.PGDialect._get_server_version_info = _patched


def _advisory_lock_key(name: str) -> int:
    """Derive a deterministic signed 64-bit advisory lock key from a lock name.

    PostgreSQL and openGauss take a 64-bit integer for
    ``pg_try_advisory_xact_lock``. Deriving the key from SHA-256 avoids
    depending on server-side ``hashtext`` and keeps migration lock keys
    disjoint from 32-bit ``hashtext`` keys used elsewhere.
    """
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


def _mysql_database_name(connection) -> str:
    """Return the target MySQL/OceanBase database name for lock scoping."""
    engine = getattr(connection, "engine", None)
    url = getattr(engine, "url", None)
    db_name = getattr(url, "database", None)
    if isinstance(db_name, str) and db_name.strip():
        return db_name.strip()
    result = connection.execute(text("SELECT DATABASE()")).scalar()
    return result.strip() if isinstance(result, str) else ""


def _mysql_migration_lock_name(connection, lock_name: str) -> str:
    """Scope a MySQL/OceanBase ``GET_LOCK`` name to the target database (<=64 chars).

    ``GET_LOCK`` names are server-wide on MySQL and OceanBase, so appending a
    deterministic hash of the database name prevents separate GPUStack
    databases on the same server from blocking each other during migrations.
    """
    db_name = _mysql_database_name(connection)
    db_hash = hashlib.sha256(db_name.encode("utf-8")).hexdigest()[
        :_MYSQL_DB_HASH_LENGTH
    ]
    max_prefix = _MYSQL_MAX_LOCK_NAME_LENGTH - 1 - _MYSQL_DB_HASH_LENGTH
    return f"{lock_name[:max_prefix]}.{db_hash}"


def disable_pg_migration_lock_timeouts(connection) -> None:
    """Keep a PostgreSQL-compatible lock transaction alive through long DDL."""
    # set_config(..., true) is SET LOCAL. Only set parameters the server exposes:
    # openGauss uses session_timeout and older PostgreSQL has neither or only one.
    connection.exec_driver_sql(
        "SELECT set_config(name, '0', true) FROM pg_settings "
        "WHERE name IN ('idle_in_transaction_session_timeout', 'session_timeout')"
    )


def _acquire_pg_migration_lock(
    connection,
    lock_name: str,
    timeout_seconds: int,
    poll_interval_seconds: float,
    log_interval_seconds: float,
) -> None:
    if not connection.in_transaction():
        raise RuntimeError(
            "PostgreSQL migration lock must be acquired inside an active " "transaction"
        )
    # Some callers also use this transaction for migrations. Start at READ
    # COMMITTED so the polling snapshot cannot hide preceding upgrades.
    connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    disable_pg_migration_lock_timeouts(connection)
    pg_key = _advisory_lock_key(lock_name)
    start = time.monotonic()
    deadline = start + timeout_seconds
    last_log: Optional[float] = None

    while True:
        acquired = bool(
            connection.execute(
                text("SELECT pg_try_advisory_xact_lock(CAST(:key AS BIGINT))"),
                {"key": pg_key},
            ).scalar()
        )
        if acquired:
            return

        now = time.monotonic()
        elapsed = now - start
        if now >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_seconds}s waiting for database "
                f"migration lock '{lock_name}'"
            )
        if last_log is None or (now - last_log) >= log_interval_seconds:
            logger.info(
                "Waiting for database migration lock '%s' (another server is "
                "running database migrations; elapsed %.0fs / %ds)",
                lock_name,
                elapsed,
                timeout_seconds,
            )
            last_log = now
        remaining = deadline - now
        time.sleep(min(poll_interval_seconds, remaining))


def _acquire_mysql_migration_lock(
    connection,
    scoped_lock_name: str,
    timeout_seconds: int,
    slice_seconds: int,
    log_interval_seconds: float,
) -> None:
    start = time.monotonic()
    deadline = start + timeout_seconds
    last_log: Optional[float] = None
    first_probe = True

    while True:
        if first_probe:
            wait = 0
            first_probe = False
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {timeout_seconds}s waiting for database "
                    f"migration lock '{scoped_lock_name}'"
                )
            wait = min(slice_seconds, max(1, int(math.ceil(remaining))))

        lock_status = connection.execute(
            text("SELECT GET_LOCK(:name, :timeout)"),
            {"name": scoped_lock_name, "timeout": wait},
        ).scalar()
        connection.commit()

        if lock_status == 1:
            return
        if lock_status != 0:
            raise RuntimeError(
                f"Failed to acquire database migration lock "
                f"'{scoped_lock_name}' (GET_LOCK returned {lock_status!r})"
            )

        now = time.monotonic()
        elapsed = now - start
        if now >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_seconds}s waiting for database "
                f"migration lock '{scoped_lock_name}'"
            )
        if last_log is None or (now - last_log) >= log_interval_seconds:
            logger.info(
                "Waiting for database migration lock '%s' (another server is "
                "running database migrations; elapsed %.0fs / %ds)",
                scoped_lock_name,
                elapsed,
                timeout_seconds,
            )
            last_log = now


def _release_mysql_migration_lock(connection, scoped_lock_name: str) -> None:
    if getattr(connection, "closed", False) or getattr(
        connection, "invalidated", False
    ):
        return
    try:
        if connection.in_transaction():
            connection.rollback()
        connection.execute(
            text("SELECT RELEASE_LOCK(:name)"),
            {"name": scoped_lock_name},
        )
        connection.commit()
    except Exception:
        logger.warning(
            "Failed to release database migration lock '%s'",
            scoped_lock_name,
            exc_info=True,
        )


@contextmanager
def migration_lock(
    connection,
    lock_name: str,
    timeout_seconds: int = DEFAULT_MIGRATION_LOCK_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _PG_MIGRATION_LOCK_POLL_INTERVAL_SECONDS,
    slice_seconds: int = _MYSQL_MIGRATION_LOCK_SLICE_SECONDS,
    log_interval_seconds: float = _MIGRATION_LOCK_LOG_INTERVAL_SECONDS,
) -> Iterator[None]:
    """Serialize online Alembic migrations across concurrent server processes.

    - PostgreSQL / openGauss: acquires a transaction-scoped advisory lock via
      ``pg_try_advisory_xact_lock`` in the supplied connection's transaction.
      Keep it open through migration commits on a separate connection.
      The lock is released automatically on commit or rollback, avoiding
      session-lock leaks behind transaction-mode connection poolers such as
      PgBouncer.
    - MySQL / OceanBase: acquires a database-scoped ``GET_LOCK`` in slices and
      releases it via ``RELEASE_LOCK`` in ``finally`` after the migration
      transaction completes.
    - SQLite and other dialects: no-op.

    Args:
        connection: Active SQLAlchemy connection that owns the lock.
        lock_name: Logical name for this migration stream.
        timeout_seconds: Maximum total wait in seconds before raising
            ``TimeoutError`` (default 600s).
        poll_interval_seconds: Polling interval in seconds for PostgreSQL /
            openGauss ``pg_try_advisory_xact_lock``.
        slice_seconds: Wait slice in seconds for each MySQL / OceanBase
            ``GET_LOCK`` call.
        log_interval_seconds: Interval in seconds between repeated waiting log
            messages.

    Raises:
        RuntimeError: When PostgreSQL lock acquisition is called outside an
            active transaction, or when ``GET_LOCK`` returns an error status.
        TimeoutError: When the lock cannot be acquired within
            ``timeout_seconds``.
    """
    dialect = connection.dialect.name
    if dialect == "postgresql":
        _acquire_pg_migration_lock(
            connection,
            lock_name,
            timeout_seconds,
            poll_interval_seconds,
            log_interval_seconds,
        )
        yield
        return

    if dialect != "mysql":
        yield
        return

    scoped_name = _mysql_migration_lock_name(connection, lock_name)
    _acquire_mysql_migration_lock(
        connection,
        scoped_name,
        timeout_seconds,
        slice_seconds,
        log_interval_seconds,
    )
    try:
        yield
    finally:
        _release_mysql_migration_lock(connection, scoped_name)
