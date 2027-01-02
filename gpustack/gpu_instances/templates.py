import asyncio
import hashlib
import inspect
import json
import logging
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

import aiofiles
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
import yaml
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.db import (
    _MYSQL_DB_HASH_LENGTH,
    _MYSQL_MAX_LOCK_NAME_LENGTH,
    _advisory_lock_key,
)
from gpustack.schemas.common import ItemList
from gpustack.schemas import GPUInstanceTemplate
from gpustack.schemas.gpu_instance_templates import GPUInstanceSpecTemplate

logger = logging.getLogger(__name__)

BUILTIN_TEMPLATE_SYNC_LOCK_NAME = "gpustack.builtin_gpu_instance_templates"
BUILTIN_TEMPLATE_SYNC_LOCK_TIMEOUT_SECONDS = 60

# Canonical SHA-256 fingerprints of the current built-in templates shipped in
# gpu-instance-templates.yaml. Used at startup and in offline drift tests to
# identify unmodified built-in rows without storing schema-dependent hashes in DB.
BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS: Dict[str, str] = {
    "ubuntu-24-04": "f230bb76ea03a898c4edf2179d23ec94c149fc6540468ada22f15e7b0d13cce0",
    "ubuntu-22-04": "5df1f5bb2a5734d21da28c46673cb9b3d6b184ec2b7f105bb45bfe422c7f04e6",
    "pytorch-2-12-cuda-13-2": "ba503b7effa5cb125fe2ab4a5ea009059dfddf3d641644c2b47734c1b0d144e6",
    "pytorch-2-11-cuda-13-2": "70517513be6a35fc53887d88ba402c411e68e9caee120ab71efa3ac467faad24",
    "pytorch-2-10-cuda-13-0": "c2e16fb766382e5703f6eff4aea1b8d2aa2bad6d0d2fd702d51ae070962a3b24",
    "pytorch-2-9-cuda-13-0": "4f0adb52b38d41a19ff93a643673f522f2aedf1928a32f688ace7b8f6b46a62c",
    "pytorch-2-8-cuda-12-9": "b927e400e5960c3bc82d87a6a2b1df2c475a501b844cb7a7a5021a4e91862616",
    "pytorch-2-7-cuda-12-8": "2eaa6f90cc50f78708484354f16811816450c578d3b1951e31e67de1495608f1",
    "pytorch-2-6-cuda-12-6": "1c7b468bd0de5206ac3282ab90e26a19a3f35ffd513347deb7b8bf8acd58a721",
    "jupyter-lab-4-5-cuda-12-8": "a305992e3c8101401588272b35d625f253443b4b42faba069ceb08122980d5eb",
    "jupyter-lab-4-4-cuda-12-4": "e5bd81d53a5650fe7368c5c5ca087bdc379f852c38a2517170646f65e245e6a9",
    "pytorch-2-10-rocm-7-2": "2c29a6f419a1c1bea93f20ec68304fafa56b780517ce977316f4f7ef73e237b0",
    "pytorch-2-9-rocm-7-1": "0360770113bb2b18b796f174f4b43efad99be4d7a21de20147471bdb961f3e4e",
    "pytorch-2-8-rocm-7-1": "6e1ce646d2ec169e1a1d5eb0607ca8f5ece41d803970f829c142512cdd158cc1",
    "pytorch-2-7-rocm-7-0": "b443bdc68068033c73893c907869ed1e699feb7e884753dc5c771a2bc50c8b8e",
    "pytorch-2-6-rocm-6-4": "f2845cea938933c5ceff86f7e669d0d46cfd3982ca1cce1ddf6be9ea3ad0d9e6",
    "ubuntu-22-04-cann-9-1-0-beta3-a3": "a03134d8d13fb61a1fb30fdf51f38b073acb957669b52993bd7837166502f985",
    "ubuntu-22-04-cann-9-1-0-beta3-910b": "3974980d88a27aa77823afeeed27617b57fda45cd829825062c6a11f783fdf6e",
    "ubuntu-22-04-cann-9-1-0-beta3-310p": "477f1dc5d19bdeca3d8a0d7b32fb1e1b4c8f9dd8327dac2ce022dc0fcac652ca",
    "ubuntu-22-04-cann-8-5-0-a3": "91a1a25a5c4fdfcf9d852da8a79d0d869e07444c1fd7cafd5dcb1bbc89c7c691",
    "ubuntu-22-04-cann-8-5-0-910b": "6bacfdedb1aeed4a5b519eb3517bfa4d5a169e82553b9c59c650175048f98a63",
    "ubuntu-22-04-cann-8-5-0-310p": "e9a1089cea7f2e5226b9537894f5d20c2309a5706c87bb40a5687d7007cf9e3c",
}

# Canonical SHA-256 fingerprints of historical unmodified built-in templates
# from earlier releases, including retired entries removed from YAML. Keeping
# superseded hashes in code keeps rolling upgrades safe without DB migrations.
BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS: Dict[str, FrozenSet[str]] = {
    "jupyter-lab-4-4-cuda-12-4": frozenset(
        {
            "87fc9f415446c01295e30afa50effe06b73888acd01f755fde51f0b839ff4170",
            "d0a81f0378c1ebd0f49bd998d02a85119be049fe950a5f288f520923ac75d24e",
        }
    ),
    "jupyter-lab-4-5-cuda-12-8": frozenset(
        {
            "2e774c6ac9f7ecb06a46c472df43db1807717b4acd9a44aabaff1146623e008f",
            "69b20a2b8edc70c3af0ae4b21fc272e8911c2ad556093ed8473ddb9cb45e8394",
        }
    ),
    "pytorch-2-10-cuda-13-0": frozenset(
        {
            "bffce363a6207cfb8de627a21c01142c68c9d6dedb781d7ab43664d8401b7c02",
        }
    ),
    "pytorch-2-10-rocm-7-2": frozenset(
        {
            "f63b6f1d4424f55c98bb2d02589ce08c577ccccdea038ceb2035088ba8f7b1fb",
        }
    ),
    "pytorch-2-11-cuda-13-2": frozenset(
        {
            "0a9dc75efd71a0475a38296eca2e8e9fb3c0638bdc5852e75f6cd3794ff82cc2",
        }
    ),
    "pytorch-2-12-cuda-13-2": frozenset(
        {
            "d56c4610ef4e8e4bc824d6cb9984a55cb626e57183abed0cf9d75fb148226357",
        }
    ),
    "pytorch-2-6-cuda-12-6": frozenset(
        {
            "30beedd39aba67c20585212e048d47c42efcbb663d8d988dd899c22359124e9e",
        }
    ),
    "pytorch-2-6-rocm-6-4": frozenset(
        {
            "d756a8da85d4aab1d0ec864bac6d1891358280a3c3bad92d52bec060c92448f5",
        }
    ),
    "pytorch-2-7-cuda-12-8": frozenset(
        {
            "4f653ca8bcd210fa1e37a758231fe24f3b9930dd0854a0784bb76bd79b56edc2",
        }
    ),
    "pytorch-2-7-rocm-7-0": frozenset(
        {
            "63ae09c10572729223e64dfd69bf31059be3ddd16e7e86fabfa1c847b3342c02",
        }
    ),
    "pytorch-2-8-cuda-12-9": frozenset(
        {
            "bce5c3c787caed04d0c799b8e3ccb503aefb68cdabe68afef236fc9358566444",
        }
    ),
    "pytorch-2-8-rocm-7-1": frozenset(
        {
            "44b407b35fbfb45c33118b021f4366e9770b5306f382000b9e404601668c7b8c",
        }
    ),
    "pytorch-2-9-cuda-13-0": frozenset(
        {
            "84c1e23f7b11a16685be5552a8b387024c842965baaf1e292a9f1cdd209b7065",
        }
    ),
    "pytorch-2-9-rocm-7-1": frozenset(
        {
            "7e9f1247b60190b0a300e14e04f94c0ae9af241c4182f891efd26c73a05dc678",
        }
    ),
    "ubuntu-22-04": frozenset(
        {
            "8bc236798dc37f2d60d323467cb961728f3d04aee85d2d2cd53a94ace84d6185",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-310p": frozenset(
        {
            "32c75e00b606ebcb9a6f2de852b3692b2748ea38c4787ce3b74fb57d9e464996",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-910b": frozenset(
        {
            "ae00f560a5d6b8c2d9482d22c94804ea8cf5edfcf29479d39eb216f27a027634",
        }
    ),
    "ubuntu-22-04-cann-8-5-0-a3": frozenset(
        {
            "f1e98d9993e644bd19455be4e876fd81da5ea603583cf02668882fd939d52ece",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-310p": frozenset(
        {
            "662eebabfb70a16244aa7f8fdcb688041d7d9d0e5dae65478d35e106247d2a05",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-910b": frozenset(
        {
            "0e87d9cc03ac4764b4e601838070c41b349797ba9e1ea0c596ed76d0766dfb39",
        }
    ),
    "ubuntu-22-04-cann-9-0-0-a3": frozenset(
        {
            "f1861d6913c0f72ef7b830671571b93106c858ea067b69eac1a3e104c757ea11",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-310p": frozenset(
        {
            "496306b01c1533a20dd12078bf372a3823bdd4912afd87fa8a027dcfa0bdeb2e",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-910b": frozenset(
        {
            "9c65a5a2b76027e5c092f9ccb62f0975f99113f709fa7efffc4361c5ac7ae3fd",
        }
    ),
    "ubuntu-22-04-cann-9-1-0-beta3-a3": frozenset(
        {
            "ea3bc222cc641dfae8b0d8d8b76158aed33cf6d6b39e16c28fba29b3fda33d5e",
        }
    ),
    "ubuntu-24-04": frozenset(
        {
            "feedb55d73d5a717735b7c972cf66e473811f43d646161fbec9121d4c39e9cd2",
        }
    ),
}


def normalize_template_spec(
    spec: Union[GPUInstanceSpecTemplate, Dict[str, Any]],
) -> GPUInstanceSpecTemplate:
    """Normalize a raw dict or schema instance into ``GPUInstanceSpecTemplate``.

    Args:
        spec: Spec payload as a validated ``GPUInstanceSpecTemplate`` or raw dict.

    Returns:
        A validated ``GPUInstanceSpecTemplate`` instance.
    """
    if isinstance(spec, GPUInstanceSpecTemplate):
        return spec
    return GPUInstanceSpecTemplate.model_validate(spec)


def compute_template_fingerprint(template: GPUInstanceTemplate) -> str:
    """Compute a canonical SHA-256 fingerprint over admin-editable template fields.

    Strips ``None`` and schema-default values while preserving list ordering so
    YAML-loaded dicts and DB-hydrated rows across schema versions hash identically.

    Args:
        template: The ``GPUInstanceTemplate`` instance to fingerprint.

    Returns:
        A 64-character lowercase hexadecimal SHA-256 digest.
    """
    validated_spec = normalize_template_spec(template.spec)
    manufacturer = (
        template.manufacturer.value
        if hasattr(template.manufacturer, "value")
        else template.manufacturer
    )
    payload = {
        "display_name": template.display_name,
        "description": template.description,
        "manufacturer": manufacturer,
        "spec": validated_spec.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude_defaults=True,
        ),
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def get_builtin_templates() -> List[GPUInstanceTemplate]:
    """
    Retrieves the list of built-in GPU instance templates from a YAML file.
    """

    assets_dir = pkg_resources.files("gpustack.assets")
    file_path = assets_dir.joinpath("gpu-instance-templates.yaml")

    async with aiofiles.open(str(file_path), "r") as f:
        content = await f.read()

    data = await asyncio.to_thread(yaml.safe_load, content)
    page = ItemList[GPUInstanceTemplate](**data)
    return page.items


async def _create_builtin_template_row(
    session: AsyncSession,
    template: GPUInstanceTemplate,
) -> None:
    row = GPUInstanceTemplate(
        name=template.name,
        display_name=template.display_name,
        description=template.description,
        manufacturer=template.manufacturer,
        owner_principal_id=None,
        spec=normalize_template_spec(template.spec),
    )
    await GPUInstanceTemplate.create(
        session=session,
        source=row,
        auto_commit=False,
    )


async def _update_builtin_template_row(
    session: AsyncSession,
    row: GPUInstanceTemplate,
    template: GPUInstanceTemplate,
) -> None:
    await row.update(
        session=session,
        source={
            "display_name": template.display_name,
            "description": template.description,
            "manufacturer": template.manufacturer,
            "spec": normalize_template_spec(template.spec),
        },
        auto_commit=False,
    )


async def _delete_template_rows(
    session: AsyncSession,
    rows: List[GPUInstanceTemplate],
) -> int:
    for row in rows:
        await row.delete(session=session, auto_commit=False)
    return len(rows)


async def _reconcile_duplicate_template_rows(
    session: AsyncSession,
    template: GPUInstanceTemplate,
    rows: List[GPUInstanceTemplate],
    current_fp: str,
    superseded_fps: FrozenSet[str],
) -> Tuple[int, int]:
    """Reconcile multiple active global rows sharing a built-in template name.

    Preserves every admin-edited row, keeps the lowest-id current row when one
    exists, or refreshes the lowest-id superseded row in place while deleting
    redundant unmodified built-in duplicates.

    Returns:
        A tuple of ``(refreshed_count, deduplicated_count)``.
    """
    current_rows: List[GPUInstanceTemplate] = []
    superseded_rows: List[GPUInstanceTemplate] = []
    edited_rows: List[GPUInstanceTemplate] = []

    for row in rows:
        row_fp = compute_template_fingerprint(row)
        if row_fp == current_fp:
            current_rows.append(row)
        elif row_fp in superseded_fps:
            superseded_rows.append(row)
        else:
            edited_rows.append(row)

    if edited_rows:
        redundant = current_rows + superseded_rows
        return 0, await _delete_template_rows(session, redundant)

    if current_rows:
        redundant = current_rows[1:] + superseded_rows
        return 0, await _delete_template_rows(session, redundant)

    await _update_builtin_template_row(session, superseded_rows[0], template)
    deleted = await _delete_template_rows(session, superseded_rows[1:])
    return 1, deleted


async def _reconcile_current_templates(
    session: AsyncSession,
    templates: List[GPUInstanceTemplate],
    existing_by_name: Dict[str, List[GPUInstanceTemplate]],
) -> Tuple[int, int, int]:
    """Create missing built-ins, refresh unmodified superseded rows, and deduplicate."""
    created = 0
    refreshed = 0
    deduplicated = 0

    for template in reversed(templates):
        name = template.name
        current_fp = compute_template_fingerprint(template)
        superseded_fps = BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS.get(name, frozenset())
        rows = existing_by_name.get(name, [])

        if not rows:
            await _create_builtin_template_row(session, template)
            created += 1
        elif len(rows) == 1:
            if compute_template_fingerprint(rows[0]) in superseded_fps:
                await _update_builtin_template_row(session, rows[0], template)
                refreshed += 1
        else:
            dup_refreshed, dup_deleted = await _reconcile_duplicate_template_rows(
                session=session,
                template=template,
                rows=rows,
                current_fp=current_fp,
                superseded_fps=superseded_fps,
            )
            refreshed += dup_refreshed
            deduplicated += dup_deleted

    return created, refreshed, deduplicated


async def _reconcile_retired_templates(
    session: AsyncSession,
    current_names: FrozenSet[str],
    existing_by_name: Dict[str, List[GPUInstanceTemplate]],
) -> int:
    """Delete unmodified active global rows for retired built-in templates."""
    retired = 0
    for name, superseded_fps in BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS.items():
        if name in current_names:
            continue
        for row in existing_by_name.get(name, []):
            if compute_template_fingerprint(row) in superseded_fps:
                await row.delete(session=session, auto_commit=False)
                retired += 1
    return retired


async def _sync_builtin_templates_unlocked(session: AsyncSession) -> bool:
    """Reconcile built-in GPU instance templates without committing.

    Args:
        session: Caller-owned async database session.

    Returns:
        ``True`` if any template rows were created, refreshed, retired, or
        deduplicated and require a commit; ``False`` if the database is already
        up to date.
    """
    templates = [t for t in await get_builtin_templates() if t.name]
    current_names = frozenset(t.name for t in templates)

    statement = (
        select(GPUInstanceTemplate)
        .where(
            col(GPUInstanceTemplate.owner_principal_id).is_(None),
            col(GPUInstanceTemplate.deleted_at).is_(None),
        )
        .order_by(col(GPUInstanceTemplate.id).asc())
    )
    existing_rows = (await session.exec(statement)).all()

    existing_by_name: Dict[str, List[GPUInstanceTemplate]] = {}
    for row in existing_rows:
        existing_by_name.setdefault(row.name, []).append(row)

    created, refreshed, deduplicated = await _reconcile_current_templates(
        session=session,
        templates=templates,
        existing_by_name=existing_by_name,
    )
    retired = await _reconcile_retired_templates(
        session=session,
        current_names=current_names,
        existing_by_name=existing_by_name,
    )

    dirty = (created + refreshed + deduplicated + retired) > 0
    if dirty:
        logger.info(
            "Synced built-in GPU instance templates: created=%d, refreshed=%d, "
            "retired=%d, deduplicated=%d",
            created,
            refreshed,
            retired,
            deduplicated,
        )
    return dirty


def _has_missing_function_code(exc: BaseException) -> bool:
    if getattr(exc, "sqlstate", None) == "42883":
        return True
    if getattr(exc, "pgcode", None) == "42883":
        return True
    if getattr(exc, "errno", None) == 1305:
        return True
    args = getattr(exc, "args", None)
    if not args:
        return False
    return args[0] == 1305 or getattr(args[0], "errno", None) == 1305


def _is_missing_function_error(exc: BaseException) -> bool:
    """Return True when the database reports a missing advisory-lock function.

    Matches SQLSTATE ``42883`` on PostgreSQL/openGauss, MySQL/OceanBase error
    code ``1305``, and generic ``function ... does not exist`` messages.
    """
    seen: List[BaseException] = []
    candidate: Optional[BaseException] = exc
    while candidate is not None and candidate not in seen:
        seen.append(candidate)
        if _has_missing_function_code(candidate):
            return True
        candidate = getattr(candidate, "orig", None) or getattr(
            candidate, "__cause__", None
        )
    message = str(exc).lower()
    return "does not exist" in message and "function" in message


def _resolve_session_bind(session: AsyncSession) -> Tuple[Any, Optional[str]]:
    """Return ``(bind, dialect_name)`` for an async or mocked session.

    Checks ``session.bind`` first so real SQLAlchemy ``AsyncSession`` instances
    expose their ``AsyncEngine`` or ``AsyncConnection`` rather than the
    underlying synchronous bind returned by ``session.get_bind()``.
    """
    bind = getattr(session, "bind", None)
    dialect_name = getattr(getattr(bind, "dialect", None), "name", None)
    if isinstance(dialect_name, str):
        return bind, dialect_name

    get_bind = getattr(session, "get_bind", None)
    if callable(get_bind):
        try:
            bind = get_bind()
        except Exception:
            logger.debug(
                "Could not resolve database bind via session.get_bind()",
                exc_info=True,
            )
            return None, None
        dialect_name = getattr(getattr(bind, "dialect", None), "name", None)
        if isinstance(dialect_name, str):
            return bind, dialect_name

    return None, None


async def _sync_builtin_templates_postgresql(session: AsyncSession) -> None:
    """Serialize built-in template sync via a PostgreSQL/openGauss xact lock."""
    pg_key = _advisory_lock_key(BUILTIN_TEMPLATE_SYNC_LOCK_NAME)
    lock_acquired = False
    try:
        # Start at READ COMMITTED so PostgreSQL/openGauss does not freeze an
        # MVCC snapshot before blocking on the advisory lock.
        await session.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
        await session.execute(
            text("SELECT pg_advisory_xact_lock(CAST(:key AS BIGINT))"),
            {"key": pg_key},
        )
        lock_acquired = True
    except Exception as exc:
        if not _is_missing_function_error(exc):
            raise
        await session.rollback()
        logger.warning(
            "Could not acquire PostgreSQL advisory lock for built-in GPU "
            "instance template sync (%s: %s); continuing without lock.",
            type(exc).__name__,
            exc,
        )

    try:
        dirty = await _sync_builtin_templates_unlocked(session)
        if dirty:
            await session.commit()
        elif lock_acquired or session.in_transaction():
            await session.rollback()
    except BaseException:
        if lock_acquired or session.in_transaction():
            await session.rollback()
        raise


async def _mysql_template_sync_lock_name(
    lock_conn: Any,
    bind: Any,
    lock_name: str = BUILTIN_TEMPLATE_SYNC_LOCK_NAME,
) -> str:
    """Scope a MySQL/OceanBase ``GET_LOCK`` name to the target database (<=64 chars)."""
    db_name: Optional[str] = None
    for candidate in (getattr(lock_conn, "engine", None), bind):
        url = getattr(candidate, "url", None)
        raw_db = getattr(url, "database", None)
        if isinstance(raw_db, str) and raw_db.strip():
            db_name = raw_db.strip()
            break

    if not db_name:
        result = await lock_conn.execute(text("SELECT DATABASE()"))
        scalar_db = result.scalar()
        db_name = scalar_db.strip() if isinstance(scalar_db, str) else ""

    db_hash = hashlib.sha256(db_name.encode("utf-8")).hexdigest()[
        :_MYSQL_DB_HASH_LENGTH
    ]
    max_prefix = _MYSQL_MAX_LOCK_NAME_LENGTH - 1 - _MYSQL_DB_HASH_LENGTH
    return f"{lock_name[:max_prefix]}.{db_hash}"


async def _invalidate_connection(lock_conn: Any) -> None:
    """Invalidate a MySQL/OceanBase connection so a locked socket is never pooled."""
    invalidate = getattr(lock_conn, "invalidate", None)
    if not callable(invalidate):
        return
    result = invalidate()
    if inspect.isawaitable(result):
        await result
    in_tx = getattr(lock_conn, "in_transaction", None)
    if callable(in_tx) and in_tx():
        try:
            await lock_conn.rollback()
        except Exception:
            logger.debug(
                "Ignoring rollback failure after connection invalidation",
                exc_info=True,
            )


async def _release_mysql_template_sync_lock(
    lock_conn: Any,
    scoped_name: str,
) -> None:
    """Release a MySQL/OceanBase named lock, invalidating the connection on error."""
    if getattr(lock_conn, "closed", False) or getattr(lock_conn, "invalidated", False):
        return
    try:
        if lock_conn.in_transaction():
            await lock_conn.rollback()
        result = await lock_conn.execute(
            text("SELECT RELEASE_LOCK(:name)"),
            {"name": scoped_name},
        )
        release_status = result.scalar()
        if release_status == 1:
            await lock_conn.commit()
            return
        logger.warning(
            "MySQL RELEASE_LOCK('%s') returned %r; invalidating lock connection.",
            scoped_name,
            release_status,
        )
        await _invalidate_connection(lock_conn)
    except BaseException as exc:
        logger.warning(
            "Failed to release MySQL advisory lock '%s' (%s: %s); "
            "invalidating lock connection.",
            scoped_name,
            type(exc).__name__,
            exc,
        )
        try:
            await _invalidate_connection(lock_conn)
        except Exception:
            logger.warning(
                "Failed to invalidate MySQL lock connection for '%s'",
                scoped_name,
                exc_info=True,
            )
        if not isinstance(exc, Exception):
            raise


async def _run_sync_on_connection(lock_conn: Any) -> None:
    """Execute the template sync inside a dedicated session on ``lock_conn``."""
    async with AsyncSession(lock_conn, expire_on_commit=False) as lock_session:
        dirty = await _sync_builtin_templates_unlocked(lock_session)
        if dirty:
            await lock_session.commit()
        elif lock_session.in_transaction():
            await lock_session.rollback()
    if lock_conn.in_transaction():
        await lock_conn.rollback()


async def _open_mysql_lock_connection(bind: Any) -> Tuple[Any, bool]:
    """Return ``(lock_conn, owns_conn)`` for an ``AsyncEngine`` or ``AsyncConnection``."""
    if isinstance(bind, AsyncConnection):
        return bind, False
    if isinstance(bind, AsyncEngine) or (
        callable(getattr(bind, "connect", None))
        and not callable(getattr(bind, "execute", None))
    ):
        return await bind.connect(), True
    return bind, False


async def _acquire_mysql_template_sync_lock(
    lock_conn: Any,
    scoped_name: str,
) -> bool:
    """Acquire a MySQL/OceanBase named lock, returning False on unlocked fallback."""
    try:
        result = await lock_conn.execute(
            text("SELECT GET_LOCK(:name, :timeout)"),
            {
                "name": scoped_name,
                "timeout": BUILTIN_TEMPLATE_SYNC_LOCK_TIMEOUT_SECONDS,
            },
        )
    except Exception as exc:
        if not _is_missing_function_error(exc):
            raise
        if lock_conn.in_transaction():
            await lock_conn.rollback()
        logger.warning(
            "Could not acquire MySQL advisory lock '%s' for built-in GPU "
            "instance template sync (%s: %s); continuing without lock.",
            scoped_name,
            type(exc).__name__,
            exc,
        )
        return False

    lock_status = result.scalar()
    if lock_status == 1:
        return True
    if lock_status == 0:
        if lock_conn.in_transaction():
            await lock_conn.rollback()
        logger.warning(
            "Timed out after %ds waiting for MySQL advisory lock '%s' for "
            "built-in GPU instance template sync; continuing without lock.",
            BUILTIN_TEMPLATE_SYNC_LOCK_TIMEOUT_SECONDS,
            scoped_name,
        )
        return False
    raise RuntimeError(
        f"Failed to acquire MySQL advisory lock '{scoped_name}' "
        f"(GET_LOCK returned {lock_status!r})"
    )


async def _sync_builtin_templates_mysql(bind: Any) -> None:
    """Serialize built-in template sync on a pinned MySQL/OceanBase connection."""
    lock_conn, owns_conn = await _open_mysql_lock_connection(bind)
    acquired = False
    scoped_name = ""
    try:
        scoped_name = await _mysql_template_sync_lock_name(lock_conn, bind)
        acquired = await _acquire_mysql_template_sync_lock(lock_conn, scoped_name)
        if acquired:
            # End the GET_LOCK transaction immediately so the subsequent sync
            # starts a fresh REPEATABLE READ snapshot and observes prior writes.
            await lock_conn.commit()
        await _run_sync_on_connection(lock_conn)
    except BaseException as exc:
        if not isinstance(exc, Exception):
            acquired = False
            await _invalidate_connection(lock_conn)
        raise
    finally:
        try:
            if acquired:
                await _release_mysql_template_sync_lock(lock_conn, scoped_name)
        finally:
            if owns_conn:
                await lock_conn.close()


async def sync_builtin_templates_to_db(session: AsyncSession) -> None:
    """Sync built-in GPU instance templates to the database.

    Creates missing built-in templates, refreshes unmodified superseded global
    rows in place, removes unmodified retired built-ins, and deduplicates
    redundant unmodified global rows while preserving admin edits and
    tenant-owned rows. Serializes concurrent HA startups with a dialect-aware
    advisory lock on PostgreSQL, openGauss, MySQL, and OceanBase, and commits
    once only when database writes occurred.
    """
    # Flush any open read transaction left by earlier startup steps so MySQL /
    # OceanBase do not retain a stale REPEATABLE READ snapshot or pin a pool
    # connection while acquiring the lock connection.
    if session.in_transaction():
        await session.commit()

    bind, dialect = _resolve_session_bind(session)
    if dialect == "postgresql":
        await _sync_builtin_templates_postgresql(session)
        return
    if dialect == "mysql" and bind is not None:
        await _sync_builtin_templates_mysql(bind)
        return

    dirty = await _sync_builtin_templates_unlocked(session)
    if dirty:
        await session.commit()
    elif session.in_transaction():
        await session.rollback()
