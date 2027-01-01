from logging.config import fileConfig
import os
import warnings

from sqlalchemy import engine_from_config
from sqlalchemy import pool
from sqlalchemy.exc import SAWarning

from alembic import context

from gpustack import schemas
from gpustack.utils.db import (
    connect_with_opengauss_auth_hint,
    disable_mysql_autocommit,
    migration_lock,
    patch_pg_version_info,
)
from sqlmodel import SQLModel

_MIGRATION_LOCK_NAME = "gpustack.db_migration"

patch_pg_version_info()


# OceanBase DDL contains syntax (e.g. BLOCK_SIZE, non-standard FK format) that
# SQLAlchemy's MySQL dialect doesn't recognise during reflection. These warnings
# are harmless — suppress them so they don't clutter migration output.
warnings.filterwarnings("ignore", message=r"Unknown schema content", category=SAWarning)


# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here
# for 'autogenerate' support
# from myapp import mymodel
# target_metadata = mymodel.Base.metadata
target_metadata = SQLModel.metadata

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url", os.getenv('DATABASE_URL'))
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    url = config.get_main_option("sqlalchemy.url", os.getenv('DATABASE_URL'))
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        url=url,
    )
    disable_mysql_autocommit(connectable)

    with connect_with_opengauss_auth_hint(connectable) as connection:
        if connection.dialect.name == "postgresql":
            # Hold the advisory lock on its own connection and transaction so it
            # survives mid-upgrade commits (e.g. Alembic autocommit_block()).
            # Open the migration connection only after acquiring the lock so
            # REPEATABLE READ sees the version written by any preceding server.
            with (
                connection.begin(),
                migration_lock(connection, _MIGRATION_LOCK_NAME),
            ):
                with connect_with_opengauss_auth_hint(connectable) as migration:
                    _configure_online(migration)
                    with context.begin_transaction():
                        context.run_migrations()
        else:
            _configure_online(connection)
            with migration_lock(connection, _MIGRATION_LOCK_NAME):
                with context.begin_transaction():
                    context.run_migrations()


def _configure_online(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
        transactional_ddl=True,
    )


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
