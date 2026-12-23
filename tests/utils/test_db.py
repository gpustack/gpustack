from unittest.mock import MagicMock
from urllib.parse import urlparse

import pytest
from sqlalchemy.dialects.postgresql import base as pg_base

from gpustack.utils import db as db_utils
from gpustack.utils.db import patch_pg_version_info


def _version_info(version_string: str):
    patch_pg_version_info()
    connection = MagicMock()
    connection.exec_driver_sql.return_value.scalar.return_value = version_string
    dialect = pg_base.PGDialect.__new__(pg_base.PGDialect)
    return dialect._get_server_version_info(connection)


@pytest.mark.parametrize(
    "version_string, expected",
    [
        (
            "(openGauss 5.0.0 build 8e338bd1) compiled at 2023-03-29, 64-bit",
            (5, 0, 0),
        ),
        (
            "(openGauss-lite 7.0.0-RC3 build ) compiled at 2026-04-21 "
            "15:29:26 commit 0 last mr  release on aarch64-unknown-linux-gnu, "
            "compiled by g++ (GCC) 10.3.1, 64-bit",
            (7, 0, 0),
        ),
        ("(openGauss 5.0 build) 64-bit", (5, 0, 0)),
        (
            "PostgreSQL 14.5 on x86_64-pc-linux-gnu, compiled by gcc, 64-bit",
            (14, 5),
        ),
    ],
)
def test_pg_version_info(version_string, expected):
    assert _version_info(version_string) == expected


def test_pg_version_info_unparseable_raises():
    with pytest.raises(AssertionError):
        _version_info("TotallyUnknownDB 1.2.3")


class _FakeConnection:
    def __init__(self, version):
        self._version = version

    async def fetchval(self, _query):
        return self._version

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_probe_dsn_drops_parameters_that_would_refuse_a_standby(monkeypatch):
    """The probe only reads version(), which every node in a cluster reports the
    same way. Honouring target_session_attrs here would fail startup whenever
    the DSN names a node that is not currently the primary, which is exactly
    when the parameter is worth setting.
    """
    captured = {}

    async def _fake_connect(dsn=None, **_kwargs):
        captured["dsn"] = dsn
        return _FakeConnection("PostgreSQL 16.1 on x86_64")

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fake_connect)

    result = await db_utils.is_opengauss(
        "postgresql://user:pw@db.example.com:5432/gpustack"
        "?target_session_attrs=read-write&sslmode=require"
        "&options=-csearch_path=tenant_a"
    )

    assert result is False
    assert "target_session_attrs" not in captured["dsn"]
    assert "options" not in captured["dsn"]
    # Parameters that do not constrain which node answers are left alone.
    assert "sslmode=require" in captured["dsn"]


@pytest.mark.asyncio
async def test_opengauss_version_string_is_detected(monkeypatch):
    async def _fake_connect(dsn=None, **_kwargs):
        return _FakeConnection("(openGauss 7.0.0-RC3 build abc) compiled at ...")

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fake_connect)
    assert await db_utils.is_opengauss("postgresql://user:pw@h:5432/gpustack") is True


@pytest.mark.asyncio
async def test_probe_dsn_moves_a_host_list_into_the_netloc(monkeypatch):
    """asyncpg reads the host list from the netloc and ignores host and port in
    the query string, so a DSN naming several nodes has to be respelled before
    the probe can try more than the one the netloc happens to name.
    """
    captured = {}

    async def _fake_connect(dsn=None, **_kwargs):
        captured["dsn"] = dsn
        return _FakeConnection("PostgreSQL 16.1 on x86_64")

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fake_connect)

    await db_utils.is_opengauss(
        "postgresql://user:pw@db-a.example.com:5432/gpustack"
        "?host=db-a.example.com,db-b.example.com&port=5432,5433"
        "&target_session_attrs=read-write"
    )

    parsed = urlparse(captured["dsn"])
    assert parsed.netloc == "user:pw@db-a.example.com:5432,db-b.example.com:5433"
    assert "host=" not in (parsed.query or "")
    assert "port=" not in (parsed.query or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url, expected_netloc",
    [
        # A bare IPv6 address carries colons of its own and needs bracketing.
        (
            "postgresql://user:pw@h:5432/db?host=fd00::1,fd00::2&port=5432,5433",
            "user:pw@[fd00::1]:5432,[fd00::2]:5433",
        ),
        # One port for every host is libpq's spelling, but SQLAlchemy's dialect
        # raises ArgumentError on it, so the engine could not use the list even
        # if the probe rendered one.
        ("postgresql://user:pw@h:5432/db?host=a,b&port=6432", "user:pw@h:5432"),
        # Hosts with no ports at all, which the dialect rejects the same way.
        ("postgresql://user:pw@h:5432/db?host=a,b", "user:pw@h:5432"),
        # A count that pairs up with nothing leaves the netloc alone rather than
        # inventing a port and probing a node the engine will never reach.
        ("postgresql://user:pw@h:5432/db?host=a,b,c&port=1,2", "user:pw@h:5432"),
        # The port already spelled out in the netloc is kept when the query
        # string carries no usable list of its own.
        ("postgresql://user:pw@node1:6000/db?host=a,b", "user:pw@node1:6000"),
        # host=<host>:<port> repeated is the spelling SQLAlchemy documents for
        # its asyncpg dialect; the tokens already are the netloc asyncpg reads.
        (
            "postgresql://user:pw@h:5432/db?host=db-a:5432&host=db-b:5433",
            "user:pw@db-a:5432,db-b:5433",
        ),
        # A single token in that spelling names the node the engine will use
        # in place of the one in the netloc.
        ("postgresql://user:pw@h:5432/db?host=db-a:5432", "user:pw@db-a:5432"),
        # The dialect requires a port on every token in this spelling and
        # raises ArgumentError otherwise, so the probe does not guess one.
        ("postgresql://user:pw@h:5432/db?host=a:5432&host=b", "user:pw@h:5432"),
        # Mixing the two spellings is an ArgumentError in the dialect.
        (
            "postgresql://user:pw@h:5432/db?host=a:5432&host=b:5433&port=5432",
            "user:pw@h:5432",
        ),
        # The dialect cannot split an IPv6 address out of a host:port token.
        (
            "postgresql://user:pw@h:5432/db?host=[fd00::1]:5432&host=[fd00::2]:5433",
            "user:pw@h:5432",
        ),
    ],
)
async def test_probe_dsn_rewrites_only_a_paired_host_list(
    monkeypatch, url, expected_netloc
):
    captured = {}

    async def _fake_connect(dsn=None, **_kwargs):
        captured["dsn"] = dsn
        return _FakeConnection("PostgreSQL 16.1 on x86_64")

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fake_connect)

    await db_utils.is_opengauss(url)

    assert urlparse(captured["dsn"]).netloc == expected_netloc


@pytest.mark.parametrize(
    "error_message, expected_hint",
    [
        (
            "unsupported SASL Authentication methods requested by the server: ''",
            True,
        ),
        (
            "connection to server at '127.0.0.1', port 5432 failed: "
            "none of the server's SASL authentication mechanisms are supported",
            True,
        ),
        ("password authentication failed for user 'gpustack'", False),
    ],
)
def test_opengauss_sha256_auth_hint(error_message, expected_hint):
    hint = db_utils.opengauss_sha256_auth_hint(RuntimeError(error_message))
    if expected_hint:
        assert hint == db_utils.OPENGAUSS_SHA256_AUTH_HINT
        assert "gs_guc reload" in hint
    else:
        assert hint is None


@pytest.mark.asyncio
async def test_is_opengauss_adds_hint_on_sasl_auth_failure(monkeypatch):
    async def _fail_sasl(dsn=None, **_kwargs):
        raise ValueError(
            "unsupported SASL Authentication methods requested by the server: ''"
        )

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fail_sasl)
    with pytest.raises(
        RuntimeError, match=r"password_encryption_type = 1.*gs_guc reload"
    ):
        await db_utils.is_opengauss("postgresql://user:pw@h:5432/gpustack")


@pytest.mark.asyncio
async def test_is_opengauss_reraises_unrelated_connection_errors(monkeypatch):
    async def _fail_other(dsn=None, **_kwargs):
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(db_utils.asyncpg, "connect", _fail_other)
    with pytest.raises(ConnectionRefusedError, match="connection refused"):
        await db_utils.is_opengauss("postgresql://user:pw@h:5432/gpustack")


def test_connect_with_opengauss_auth_hint_wraps_postgresql_sasl_error():
    connectable = MagicMock()
    connectable.dialect.name = "postgresql"
    connectable.connect.side_effect = ValueError(
        "none of the server's SASL authentication mechanisms are supported"
    )

    with pytest.raises(
        RuntimeError, match=r"password_encryption_type = 1.*gs_guc reload"
    ):
        db_utils.connect_with_opengauss_auth_hint(connectable)


def test_connect_with_opengauss_auth_hint_ignores_non_postgresql_dialects():
    connectable = MagicMock()
    connectable.dialect.name = "mysql"
    connectable.connect.side_effect = ValueError(
        "none of the server's SASL authentication mechanisms are supported"
    )

    with pytest.raises(ValueError, match="SASL authentication mechanisms"):
        db_utils.connect_with_opengauss_auth_hint(connectable)


def test_connect_with_opengauss_auth_hint_returns_connection_and_preserves_other_errors():
    conn = object()
    connectable = MagicMock()
    connectable.dialect.name = "postgresql"
    connectable.connect.return_value = conn

    assert db_utils.connect_with_opengauss_auth_hint(connectable) is conn

    connectable.connect.side_effect = ConnectionRefusedError("connection refused")
    with pytest.raises(ConnectionRefusedError, match="connection refused"):
        db_utils.connect_with_opengauss_auth_hint(connectable)
