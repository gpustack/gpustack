from typing import List

from alembic import op
import sqlalchemy as sa


def is_opengauss(conn) -> bool:
    """Check if the database is openGauss (presents as postgresql dialect).

    openGauss is a PostgreSQL-compatible database that lacks certain aggregate
    functions such as jsonb_agg and set-returning functions like
    jsonb_array_elements. Migrations that use those functions must detect this
    and fall back to Python-based processing instead.
    """
    if conn.dialect.name != 'postgresql':
        return False
    try:
        version = conn.execute(sa.text("SELECT version()")).scalar()
        return 'openGauss' in (version or '')
    except Exception:
        return False


def column_exists(table_name, column_name) -> bool:
    """Check if a column exists in a table.
    Args:
        table_name (str): The name of the table.
        column_name (str): The name of the column.
    Returns:
        bool: True if the column exists, False otherwise.
    """
    inspector = sa.inspect(op.get_bind())
    columns = [col["name"] for col in inspector.get_columns(table_name)]
    return column_name in columns


def index_exists(table_name, index_name) -> bool:
    """Check if an index exists on a table.
    Args:
        table_name (str): The name of the table.
        index_name (str): The name of the index.
    Returns:
        bool: True if the index exists, False otherwise.
    """
    conn = op.get_bind()
    if conn.dialect.name == 'mysql':
        # SQLAlchemy reads the indexes out of SHOW CREATE TABLE. OceanBase adds
        # options to them that it cannot parse, and it then leaves the index out
        # with no more than a warning. MySQL's expression indexes go the same way.
        table = conn.dialect.identifier_preparer.quote_identifier(table_name)
        rows = conn.execute(sa.text(f"SHOW INDEX FROM {table}")).mappings()
        return any(row["Key_name"] == index_name for row in rows)
    inspector = sa.inspect(conn)
    return any(ix["name"] == index_name for ix in inspector.get_indexes(table_name))


def table_exists(table_name) -> bool:
    """Check if a table exists in the database.
    Args:
        table_name (str): The name of the table."
    Returns:
        bool: True if the table exists, False otherwise.
    """
    inspector = sa.inspect(op.get_bind())
    return table_name in inspector.get_table_names()


def foreign_key_names(table_name) -> List[str]:
    """List the names of the foreign keys defined on a table.

    OceanBase prints ``REFERENCES`` clauses in a form SQLAlchemy's MySQL
    reflection does not match, so ``Inspector.get_foreign_keys`` silently
    returns nothing there. MySQL-compatible databases are read from the
    catalog instead.

    Args:
        table_name (str): The name of the table.
    Returns:
        List[str]: The constraint names, sorted.
    """
    conn = op.get_bind()
    if conn.dialect.name == 'mysql':
        # One row per constrained column, hence DISTINCT.
        names = conn.execute(
            sa.text(
                "SELECT DISTINCT CONSTRAINT_NAME "
                "FROM information_schema.KEY_COLUMN_USAGE "
                "WHERE TABLE_SCHEMA = DATABASE() "
                "AND TABLE_NAME = :table_name "
                "AND REFERENCED_TABLE_NAME IS NOT NULL"
            ),
            {"table_name": table_name},
        ).scalars()
    else:
        names = (fk["name"] for fk in sa.inspect(conn).get_foreign_keys(table_name))
    return sorted(name for name in names if name)
