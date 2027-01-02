from contextlib import asynccontextmanager
import copy
from datetime import datetime, timezone
from enum import Enum
import json
import re
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances import get_builtin_templates, sync_builtin_templates_to_db
from gpustack.gpu_instances.templates import (
    BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS,
    BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS,
    compute_template_fingerprint,
    normalize_template_spec,
)
from gpustack.schemas.gpu_instance_templates import (
    GPUInstanceSpecTemplate,
    GPUInstanceTemplate,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@pytest.mark.asyncio
async def test_get_builtin_templates():

    templates = await get_builtin_templates()
    assert len(templates) > 0
    for template in templates:
        assert template.name is not None
        assert template.manufacturer is not None


@pytest.mark.asyncio
async def test_no_builtin_template_disables_auth():
    # Regression guard for gpustack/gpustack#5757: a built-in template must
    # never launch its service with authentication explicitly disabled.
    templates = await get_builtin_templates()
    for template in templates:
        # Table-model init skips validation, so the YAML-loaded spec is a raw
        # dict; validate it into the schema the DB column deserializes to.
        spec = GPUInstanceSpecTemplate.model_validate(template.spec)
        for item in spec.command or []:
            assert "--ServerApp.token=''" not in item
            assert "--ServerApp.password=''" not in item


@pytest.mark.asyncio
async def test_jupyter_templates_carry_generated_token():
    templates = await get_builtin_templates()
    jupyter = [t for t in templates if t.name.startswith("jupyter-lab-")]
    assert len(jupyter) == 2
    for template in jupyter:
        spec = GPUInstanceSpecTemplate.model_validate(template.spec)
        assert "--ServerApp.token={{generated_token}}" in spec.command
        port = next(p for p in spec.ports if p.name == "JUPYTER")
        assert port.access_params == {"token": "{{generated_token}}"}


@pytest.mark.asyncio
async def test_builtin_templates_use_mirrored_images():
    # Every built-in image resolves from the project-controlled mirror, so an
    # instance never depends on reaching several upstream registries.
    templates = await get_builtin_templates()
    for template in templates:
        spec = GPUInstanceSpecTemplate.model_validate(template.spec)
        repository, _, tag = spec.image.partition(":")
        assert repository == "quay.io/gpustack/instance", template.name
        assert tag, template.name


@pytest.mark.asyncio
async def test_builtin_template_fingerprints_match_yaml():
    templates = await get_builtin_templates()
    computed = {}
    for template in templates:
        assert (
            template.name not in computed
        ), f"Duplicate template name: {template.name}"
        computed[template.name] = compute_template_fingerprint(template)

    yaml_names = set(computed.keys())
    registry_names = set(BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS.keys())
    added = sorted(yaml_names - registry_names)
    removed = sorted(registry_names - yaml_names)
    assert yaml_names == registry_names, (
        "Built-in template names drifted from BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS; "
        f"added={added} (add to BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS), "
        f"removed={removed} (move retired hashes to BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS "
        "and remove from BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS)."
    )

    for name, actual_fp in computed.items():
        expected_fp = BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS[name]
        assert actual_fp == expected_fp, (
            f"Built-in template '{name}' fingerprint drifted: "
            f"old={expected_fp}, new={actual_fp}. "
            f"Move '{expected_fp}' into BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS['{name}'] "
            f"and update BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS['{name}'] to '{actual_fp}'."
        )


def test_builtin_template_fingerprint_registries_are_valid():
    assert len(BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS) > 0
    for name, digest in BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS.items():
        assert _SHA256_RE.match(digest), f"Invalid current SHA-256 for {name}: {digest}"
        superseded = BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS.get(name, frozenset())
        assert digest not in superseded, (
            f"Current fingerprint for '{name}' must not appear in "
            f"BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS['{name}']"
        )

    for name, digests in BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS.items():
        assert isinstance(
            digests, frozenset
        ), f"Superseded entry for '{name}' must be a frozenset"
        assert len(digests) > 0, f"Superseded entry for '{name}' must not be empty"
        for digest in digests:
            assert _SHA256_RE.match(
                digest
            ), f"Invalid superseded SHA-256 for {name}: {digest}"


@pytest.mark.asyncio
async def test_fingerprint_yaml_dict_matches_orm_hydrated():
    templates = await get_builtin_templates()
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(GPUInstanceTemplate.__table__.create)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            for template in templates:
                assert isinstance(template.spec, dict)
                row = GPUInstanceTemplate(
                    name=template.name,
                    display_name=template.display_name,
                    description=template.description,
                    manufacturer=template.manufacturer,
                    owner_principal_id=None,
                    spec=normalize_template_spec(template.spec),
                )
                session.add(row)
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (await session.exec(select(GPUInstanceTemplate))).all()
            by_name = {row.name: row for row in rows}
            assert set(by_name.keys()) == {t.name for t in templates}
            for template in templates:
                hydrated = by_name[template.name]
                assert isinstance(hydrated.spec, GPUInstanceSpecTemplate)
                yaml_fp = compute_template_fingerprint(template)
                db_fp = compute_template_fingerprint(hydrated)
                assert (
                    db_fp
                    == yaml_fp
                    == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS[template.name]
                )
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "name, display_name, manufacturer, raw_spec, expected_fp",
    [
        (
            "ubuntu-24-04",
            "Ubuntu 24.04 LTS",
            "cpu",
            {
                "image": "ubuntu:24.04",
                "command": ["tail", "-f", "/dev/null"],
                "ports": [{"name": "SSH", "port": 22}],
                "resources": {"localStorage": "15Gi"},
            },
            "feedb55d73d5a717735b7c972cf66e473811f43d646161fbec9121d4c39e9cd2",
        ),
        (
            "jupyter-lab-4-5-cuda-12-8",
            "Jupyter Lab 4.5 + CUDA 12.8",
            "nvidia",
            {
                "image": "quay.io/jupyter/pytorch-notebook:cuda12-lab-4.5.7",
                "imagePullPolicy": "IfNotPresent",
                "command": [
                    "jupyter",
                    "lab",
                    "--ServerApp.token=''",
                    "--ServerApp.password=''",
                    "--notebook-dir=/workspace",
                    "--allow-root",
                ],
                "ports": [{"name": "JUPYTER", "port": 8888, "protocol": "TCP"}],
                "resources": {"localStorage": "15Gi"},
                "volumeMount": "/workspace",
            },
            "2e774c6ac9f7ecb06a46c472df43db1807717b4acd9a44aabaff1146623e008f",
        ),
        (
            "ubuntu-22-04-cann-9-0-0-910b",
            "Ubuntu 22.04 LTS + CANN 9.0.0 (910B)",
            "ascend",
            {
                "image": "ascendai/cann:9.0.0-910b-ubuntu22.04-py3.11-devel",
                "imagePullPolicy": "IfNotPresent",
                "command": ["tail", "-f", "/dev/null"],
                "ports": [{"name": "SSH", "port": 22, "protocol": "TCP"}],
                "resources": {"localStorage": "15Gi"},
                "volumeMount": "/workspace",
            },
            "0e87d9cc03ac4764b4e601838070c41b349797ba9e1ea0c596ed76d0766dfb39",
        ),
        (
            "jupyter-lab-4-5-cuda-12-8",
            "Jupyter Lab 4.5 + CUDA 12.8",
            "nvidia",
            {
                "image": "quay.io/jupyter/pytorch-notebook:cuda12-lab-4.5.7",
                "imagePullPolicy": "IfNotPresent",
                "command": [
                    "jupyter",
                    "lab",
                    "--ServerApp.token={{generated_token}}",
                    "--notebook-dir=/workspace",
                    "--allow-root",
                ],
                "ports": [
                    {
                        "name": "JUPYTER",
                        "port": 8888,
                        "protocol": "TCP",
                        "accessParams": {"token": "{{generated_token}}"},
                    }
                ],
                "resources": {"localStorage": "15Gi"},
                "volumeMount": "/workspace",
            },
            "69b20a2b8edc70c3af0ae4b21fc272e8911c2ad556093ed8473ddb9cb45e8394",
        ),
    ],
)
@pytest.mark.asyncio
async def test_historical_raw_json_spec_matches_superseded_after_hydration(
    name, display_name, manufacturer, raw_spec, expected_fp
):
    raw_template = GPUInstanceTemplate(
        name=name,
        display_name=display_name,
        manufacturer=manufacturer,
        spec=raw_spec,
    )
    raw_fp = compute_template_fingerprint(raw_template)
    assert raw_fp == expected_fp
    assert raw_fp in BUILTIN_TEMPLATE_SUPERSEDED_FINGERPRINTS[name]

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(GPUInstanceTemplate.__table__.create)

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        # Insert legacy raw JSON directly to verify rows stored without newer
        # optional fields hash identically after current ORM hydration.
        async with engine.begin() as conn:
            await conn.execute(
                sa.text(
                    "INSERT INTO gpu_instance_templates "
                    "(name, display_name, description, manufacturer, spec, "
                    "owner_principal_id, created_at, updated_at) "
                    "VALUES (:name, :display_name, :description, :manufacturer, "
                    ":spec, NULL, :created_at, :updated_at)"
                ),
                {
                    "name": name,
                    "display_name": display_name,
                    "description": None,
                    "manufacturer": manufacturer,
                    "spec": json.dumps(raw_spec),
                    "created_at": now,
                    "updated_at": now,
                },
            )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            hydrated = (await session.exec(select(GPUInstanceTemplate))).one()
            assert isinstance(hydrated.spec, GPUInstanceSpecTemplate)
            assert compute_template_fingerprint(hydrated) == expected_fp
    finally:
        await engine.dispose()


def _base_template() -> GPUInstanceTemplate:
    return GPUInstanceTemplate(
        name="sample-template",
        display_name="Sample Template",
        description="Initial description",
        manufacturer="nvidia",
        spec={
            "image": "quay.io/gpustack/instance:cuda13.0-pytorch2.10",
            "imagePullPolicy": "IfNotPresent",
            "command": ["sh", "-c", "echo hi"],
            "ports": [
                {"name": "SSH", "port": 22, "protocol": "TCP"},
                {"name": "HTTP", "port": 8080, "protocol": "TCP"},
            ],
            "env": [{"name": "A", "value": "1"}],
            "resources": {"localStorage": "15Gi"},
            "volumeMount": "/workspace",
        },
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda t: setattr(t, "display_name", "Edited Display"),
        lambda t: setattr(t, "description", "Edited description"),
        lambda t: setattr(t, "manufacturer", "amd"),
        lambda t: t.spec.__setitem__("image", "custom/image:latest"),
        lambda t: t.spec.__setitem__("imagePullPolicy", "Always"),
        lambda t: t.spec.__setitem__("volumeMount", "/data"),
        lambda t: t.spec.__setitem__("command", ["echo hi", "-c", "sh"]),
        lambda t: t.spec.__setitem__("ports", list(reversed(t.spec["ports"]))),
        lambda t: t.spec["env"].append({"name": "B", "value": "2"}),
        lambda t: t.spec["resources"].__setitem__("localStorage", "30Gi"),
        lambda t: t.spec["resources"].__setitem__(
            "acceleratorSlicedMemoryPercentage", 50
        ),
    ],
)
def test_fingerprint_changes_on_admin_editable_field_mutation(mutator):
    baseline = _base_template()
    baseline_fp = compute_template_fingerprint(baseline)

    mutated = _base_template()
    mutated.spec = copy.deepcopy(mutated.spec)
    mutator(mutated)
    assert compute_template_fingerprint(mutated) != baseline_fp


def test_fingerprint_ignores_metadata_and_normalizes_manufacturer_enum():
    class _ManufacturerEnum(str, Enum):
        NVIDIA = "nvidia"

    baseline = _base_template()
    with_metadata = _base_template()
    with_metadata.id = 42
    with_metadata.name = "renamed-template"
    with_metadata.owner_principal_id = 7
    with_metadata.creator_id = 9
    with_metadata.manufacturer = _ManufacturerEnum.NVIDIA

    assert compute_template_fingerprint(with_metadata) == compute_template_fingerprint(
        baseline
    )

    with_none_manufacturer = _base_template()
    with_none_manufacturer.manufacturer = None
    assert compute_template_fingerprint(
        with_none_manufacturer
    ) != compute_template_fingerprint(baseline)


@asynccontextmanager
async def _sqlite_template_engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(GPUInstanceTemplate.__table__.create)
        yield engine
    finally:
        await engine.dispose()


async def _insert_raw_template_row(
    engine,
    *,
    name: str,
    display_name: str,
    manufacturer: str,
    raw_spec: dict,
    description=None,
    owner_principal_id=None,
    deleted_at=None,
) -> int:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    async with engine.begin() as conn:
        result = await conn.execute(
            sa.text(
                "INSERT INTO gpu_instance_templates "
                "(name, display_name, description, manufacturer, spec, "
                "owner_principal_id, deleted_at, created_at, updated_at) "
                "VALUES (:name, :display_name, :description, :manufacturer, "
                ":spec, :owner_principal_id, :deleted_at, :created_at, :updated_at)"
            ),
            {
                "name": name,
                "display_name": display_name,
                "description": description,
                "manufacturer": manufacturer,
                "spec": json.dumps(raw_spec),
                "owner_principal_id": owner_principal_id,
                "deleted_at": deleted_at,
                "created_at": now,
                "updated_at": now,
            },
        )
        return result.lastrowid


_V2_2_0_UBUNTU_24_04 = {
    "name": "ubuntu-24-04",
    "display_name": "Ubuntu 24.04 LTS",
    "manufacturer": "cpu",
    "raw_spec": {
        "image": "ubuntu:24.04",
        "command": ["tail", "-f", "/dev/null"],
        "ports": [{"name": "SSH", "port": 22}],
        "resources": {"localStorage": "15Gi"},
    },
}

_V2_2_0_JUPYTER_4_5 = {
    "name": "jupyter-lab-4-5-cuda-12-8",
    "display_name": "Jupyter Lab 4.5 + CUDA 12.8",
    "manufacturer": "nvidia",
    "raw_spec": {
        "image": "quay.io/jupyter/pytorch-notebook:cuda12-lab-4.5.7",
        "imagePullPolicy": "IfNotPresent",
        "command": [
            "jupyter",
            "lab",
            "--ServerApp.token=''",
            "--ServerApp.password=''",
            "--notebook-dir=/workspace",
            "--allow-root",
        ],
        "ports": [{"name": "JUPYTER", "port": 8888, "protocol": "TCP"}],
        "resources": {"localStorage": "15Gi"},
        "volumeMount": "/workspace",
    },
}

_V2_3_0_JUPYTER_4_4 = {
    "name": "jupyter-lab-4-4-cuda-12-4",
    "display_name": "Jupyter Lab 4.4 + CUDA 12.4",
    "manufacturer": "nvidia",
    "raw_spec": {
        "image": "quay.io/jupyter/pytorch-notebook:cuda12-lab-4.4.0",
        "imagePullPolicy": "IfNotPresent",
        "command": [
            "jupyter",
            "lab",
            "--ServerApp.token={{generated_token}}",
            "--notebook-dir=/workspace",
            "--allow-root",
        ],
        "ports": [
            {
                "name": "JUPYTER",
                "port": 8888,
                "protocol": "TCP",
                "accessParams": {"token": "{{generated_token}}"},
            }
        ],
        "resources": {"localStorage": "15Gi"},
        "volumeMount": "/workspace",
    },
}

_RETIRED_CANN_9_0_0_ROWS = [
    {
        "name": "ubuntu-22-04-cann-9-0-0-a3",
        "display_name": "Ubuntu 22.04 LTS + CANN 9.0.0 (A3)",
        "manufacturer": "ascend",
        "raw_spec": {
            "image": "ascendai/cann:9.0.0-a3-ubuntu22.04-py3.11-devel",
            "imagePullPolicy": "IfNotPresent",
            "command": ["tail", "-f", "/dev/null"],
            "ports": [{"name": "SSH", "port": 22, "protocol": "TCP"}],
            "resources": {"localStorage": "15Gi"},
            "volumeMount": "/workspace",
        },
    },
    {
        "name": "ubuntu-22-04-cann-9-0-0-910b",
        "display_name": "Ubuntu 22.04 LTS + CANN 9.0.0 (910B)",
        "manufacturer": "ascend",
        "raw_spec": {
            "image": "ascendai/cann:9.0.0-910b-ubuntu22.04-py3.11-devel",
            "imagePullPolicy": "IfNotPresent",
            "command": ["tail", "-f", "/dev/null"],
            "ports": [{"name": "SSH", "port": 22, "protocol": "TCP"}],
            "resources": {"localStorage": "15Gi"},
            "volumeMount": "/workspace",
        },
    },
    {
        "name": "ubuntu-22-04-cann-9-0-0-310p",
        "display_name": "Ubuntu 22.04 LTS + CANN 9.0.0 (310P)",
        "manufacturer": "ascend",
        "raw_spec": {
            "image": "ascendai/cann:9.0.0-310p-ubuntu22.04-py3.11-devel",
            "imagePullPolicy": "IfNotPresent",
            "command": ["tail", "-f", "/dev/null"],
            "ports": [{"name": "SSH", "port": 22, "protocol": "TCP"}],
            "resources": {"localStorage": "15Gi"},
            "volumeMount": "/workspace",
        },
    },
]


@pytest.mark.asyncio
async def test_sync_fresh_db_seeds_all_builtins_in_reverse_id_order():
    yaml_templates = await get_builtin_templates()
    expected_names = [t.name for t in yaml_templates if t.name]
    assert len(expected_names) == 22

    async with _sqlite_template_engine() as engine:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate).order_by(
                        col(GPUInstanceTemplate.id).desc()
                    )
                )
            ).all()

            assert [r.name for r in rows] == expected_names
            assert all(r.owner_principal_id is None for r in rows)
            assert all(r.deleted_at is None for r in rows)
            for row in rows:
                assert (
                    compute_template_fingerprint(row)
                    == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS[row.name]
                )


@pytest.mark.asyncio
async def test_sync_refreshes_superseded_rows_in_place_and_deletes_retired():
    async with _sqlite_template_engine() as engine:
        ubuntu_id = await _insert_raw_template_row(engine, **_V2_2_0_UBUNTU_24_04)
        jupyter45_id = await _insert_raw_template_row(engine, **_V2_2_0_JUPYTER_4_5)
        jupyter44_id = await _insert_raw_template_row(engine, **_V2_3_0_JUPYTER_4_4)
        for retired in _RETIRED_CANN_9_0_0_ROWS:
            await _insert_raw_template_row(engine, **retired)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (await session.exec(select(GPUInstanceTemplate))).all()
            by_name = {r.name: r for r in rows}

            assert len(rows) == 22
            assert set(by_name.keys()) == set(
                BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS.keys()
            )
            for retired in _RETIRED_CANN_9_0_0_ROWS:
                assert retired["name"] not in by_name

            assert by_name["ubuntu-24-04"].id == ubuntu_id
            assert by_name["jupyter-lab-4-5-cuda-12-8"].id == jupyter45_id
            assert by_name["jupyter-lab-4-4-cuda-12-4"].id == jupyter44_id

            for row in rows:
                assert row.spec.image.startswith("quay.io/gpustack/instance:")
                assert (
                    compute_template_fingerprint(row)
                    == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS[row.name]
                )

            for jname in ("jupyter-lab-4-5-cuda-12-8", "jupyter-lab-4-4-cuda-12-4"):
                spec = by_name[jname].spec
                assert "--ServerApp.token={{generated_token}}" in spec.command
                assert "--ServerApp.token=''" not in spec.command
                port = next(p for p in spec.ports if p.name == "JUPYTER")
                assert port.access_params == {"token": "{{generated_token}}"}


@pytest.mark.parametrize(
    "field_name, field_value",
    [
        ("display_name", "Custom Ubuntu Display"),
        ("description", "Admin maintained description"),
        ("manufacturer", "nvidia"),
        (
            "raw_spec",
            {
                "image": "ubuntu:24.04",
                "command": ["tail", "-f", "/dev/null"],
                "ports": [{"name": "SSH", "port": 22}],
                "resources": {"localStorage": "50Gi"},
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_sync_preserves_admin_edited_superseded_current_template(
    field_name, field_value
):
    async with _sqlite_template_engine() as engine:
        row_data = copy.deepcopy(_V2_2_0_UBUNTU_24_04)
        row_data[field_name] = field_value
        row_id = await _insert_raw_template_row(engine, **row_data)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-24-04"
                    )
                )
            ).all()
            assert len(rows) == 1
            row = rows[0]
            assert row.id == row_id
            assert row.spec.image == "ubuntu:24.04"
            if field_name == "raw_spec":
                assert row.spec.resources.local_storage == "50Gi"
            else:
                assert getattr(row, field_name) == field_value


@pytest.mark.parametrize(
    "field_name, field_value",
    [
        ("display_name", "Custom CANN 9.0.0"),
        ("description", "Keep this retired template"),
        ("manufacturer", "cpu"),
        (
            "raw_spec",
            {
                "image": "ascendai/cann:9.0.0-910b-ubuntu22.04-py3.11-devel",
                "imagePullPolicy": "IfNotPresent",
                "command": ["tail", "-f", "/dev/null"],
                "ports": [{"name": "SSH", "port": 22, "protocol": "TCP"}],
                "resources": {"localStorage": "30Gi"},
                "volumeMount": "/workspace",
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_sync_preserves_admin_edited_retired_template(field_name, field_value):
    async with _sqlite_template_engine() as engine:
        retired = copy.deepcopy(_RETIRED_CANN_9_0_0_ROWS[1])
        retired[field_name] = field_value
        row_id = await _insert_raw_template_row(engine, **retired)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            row = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-22-04-cann-9-0-0-910b"
                    )
                )
            ).one()
            assert row.id == row_id
            if field_name == "raw_spec":
                assert row.spec.resources.local_storage == "30Gi"
            else:
                assert getattr(row, field_name) == field_value


@pytest.mark.asyncio
async def test_sync_creates_missing_and_ignores_soft_deleted_global_row():
    async with _sqlite_template_engine() as engine:
        deleted_ts = datetime(2025, 1, 1, 0, 0, 0)
        soft_deleted_id = await _insert_raw_template_row(
            engine,
            **_V2_2_0_UBUNTU_24_04,
            deleted_at=deleted_ts,
        )
        soft_deleted_retired_id = await _insert_raw_template_row(
            engine,
            **_RETIRED_CANN_9_0_0_ROWS[1],
            deleted_at=deleted_ts,
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            ubuntu_rows = (
                await session.exec(
                    select(GPUInstanceTemplate)
                    .where(GPUInstanceTemplate.name == "ubuntu-24-04")
                    .order_by(col(GPUInstanceTemplate.id).asc())
                )
            ).all()
            assert len(ubuntu_rows) == 2

            soft_deleted_row = ubuntu_rows[0]
            assert soft_deleted_row.id == soft_deleted_id
            assert soft_deleted_row.deleted_at == deleted_ts.replace(
                tzinfo=timezone.utc
            )
            assert soft_deleted_row.spec.image == "ubuntu:24.04"

            active_row = ubuntu_rows[1]
            assert active_row.deleted_at is None
            assert active_row.owner_principal_id is None
            assert (
                compute_template_fingerprint(active_row)
                == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS["ubuntu-24-04"]
            )

            soft_deleted_retired = await session.get(
                GPUInstanceTemplate, soft_deleted_retired_id
            )
            assert soft_deleted_retired is not None
            assert soft_deleted_retired.deleted_at == deleted_ts.replace(
                tzinfo=timezone.utc
            )

            all_active = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        col(GPUInstanceTemplate.deleted_at).is_(None)
                    )
                )
            ).all()
            assert len(all_active) == 22


@pytest.mark.asyncio
async def test_sync_never_touches_tenant_owned_rows_with_builtin_names():
    async with _sqlite_template_engine() as engine:
        tenant_current_id = await _insert_raw_template_row(
            engine,
            **_V2_2_0_UBUNTU_24_04,
            owner_principal_id=101,
        )
        tenant_retired_id = await _insert_raw_template_row(
            engine,
            **_RETIRED_CANN_9_0_0_ROWS[1],
            owner_principal_id=101,
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            tenant_current = await session.get(GPUInstanceTemplate, tenant_current_id)
            assert tenant_current is not None
            assert tenant_current.owner_principal_id == 101
            assert tenant_current.spec.image == "ubuntu:24.04"

            tenant_retired = await session.get(GPUInstanceTemplate, tenant_retired_id)
            assert tenant_retired is not None
            assert tenant_retired.owner_principal_id == 101
            assert (
                tenant_retired.spec.image
                == "ascendai/cann:9.0.0-910b-ubuntu22.04-py3.11-devel"
            )

            global_ubuntu = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-24-04",
                        col(GPUInstanceTemplate.owner_principal_id).is_(None),
                    )
                )
            ).one()
            assert (
                compute_template_fingerprint(global_ubuntu)
                == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS["ubuntu-24-04"]
            )


@pytest.mark.asyncio
async def test_sync_deduplicates_two_superseded_ha_duplicates():
    async with _sqlite_template_engine() as engine:
        first_id = await _insert_raw_template_row(engine, **_V2_2_0_UBUNTU_24_04)
        second_id = await _insert_raw_template_row(engine, **_V2_2_0_UBUNTU_24_04)
        assert first_id < second_id

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-24-04"
                    )
                )
            ).all()
            assert len(rows) == 1
            assert rows[0].id == first_id
            assert (
                compute_template_fingerprint(rows[0])
                == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS["ubuntu-24-04"]
            )


@pytest.mark.parametrize("second_kind", ["superseded", "current"])
@pytest.mark.asyncio
async def test_sync_deduplicates_current_and_redundant_ha_duplicates(second_kind):
    yaml_templates = await get_builtin_templates()
    current_ubuntu = next(t for t in yaml_templates if t.name == "ubuntu-24-04")
    current_row_data = {
        "name": current_ubuntu.name,
        "display_name": current_ubuntu.display_name,
        "manufacturer": current_ubuntu.manufacturer,
        "raw_spec": current_ubuntu.spec,
    }

    async with _sqlite_template_engine() as engine:
        if second_kind == "superseded":
            superseded_id = await _insert_raw_template_row(
                engine, **_V2_2_0_UBUNTU_24_04
            )
            current_id = await _insert_raw_template_row(engine, **current_row_data)
            assert superseded_id < current_id
            expected_kept_id = current_id
        else:
            first_current_id = await _insert_raw_template_row(
                engine, **current_row_data
            )
            second_current_id = await _insert_raw_template_row(
                engine, **current_row_data
            )
            assert first_current_id < second_current_id
            expected_kept_id = first_current_id

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-24-04"
                    )
                )
            ).all()
            assert len(rows) == 1
            assert rows[0].id == expected_kept_id
            assert (
                compute_template_fingerprint(rows[0])
                == BUILTIN_TEMPLATE_CURRENT_FINGERPRINTS["ubuntu-24-04"]
            )


@pytest.mark.parametrize("redundant_kind", ["superseded", "current"])
@pytest.mark.asyncio
async def test_sync_deduplicates_edited_plus_unmodified_ha_duplicates(redundant_kind):
    yaml_templates = await get_builtin_templates()
    current_ubuntu = next(t for t in yaml_templates if t.name == "ubuntu-24-04")
    edited_data = copy.deepcopy(_V2_2_0_UBUNTU_24_04)
    edited_data["display_name"] = "Admin Edited Ubuntu"
    redundant_data = (
        _V2_2_0_UBUNTU_24_04
        if redundant_kind == "superseded"
        else {
            "name": current_ubuntu.name,
            "display_name": current_ubuntu.display_name,
            "manufacturer": current_ubuntu.manufacturer,
            "raw_spec": current_ubuntu.spec,
        }
    )

    async with _sqlite_template_engine() as engine:
        await _insert_raw_template_row(engine, **redundant_data)
        edited_id = await _insert_raw_template_row(engine, **edited_data)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate).where(
                        GPUInstanceTemplate.name == "ubuntu-24-04"
                    )
                )
            ).all()
            assert len(rows) == 1
            assert rows[0].id == edited_id
            assert rows[0].display_name == "Admin Edited Ubuntu"
            assert rows[0].spec.image == "ubuntu:24.04"


@pytest.mark.asyncio
async def test_sync_keeps_two_admin_edited_duplicates_untouched_without_writes():
    async with _sqlite_template_engine() as engine:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        # Replace the seeded ubuntu-24-04 row with two distinct admin-edited duplicates.
        async with engine.begin() as conn:
            await conn.execute(
                sa.text(
                    "DELETE FROM gpu_instance_templates WHERE name = 'ubuntu-24-04'"
                )
            )
        edited_a = copy.deepcopy(_V2_2_0_UBUNTU_24_04)
        edited_a["display_name"] = "Admin Ubuntu A"
        edited_b = copy.deepcopy(_V2_2_0_UBUNTU_24_04)
        edited_b["display_name"] = "Admin Ubuntu B"
        id_a = await _insert_raw_template_row(engine, **edited_a)
        id_b = await _insert_raw_template_row(engine, **edited_b)

        write_statements = []

        @sa.event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _record_writes(conn, cursor, statement, parameters, context, executemany):
            verb = statement.lstrip().split(None, 1)[0].upper()
            if verb in {"INSERT", "UPDATE", "DELETE"}:
                write_statements.append(statement)

        try:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                with patch.object(
                    session, "commit", wraps=session.commit
                ) as spy_commit:
                    await sync_builtin_templates_to_db(session)
                    assert spy_commit.await_count == 0
        finally:
            sa.event.remove(engine.sync_engine, "before_cursor_execute", _record_writes)

        assert write_statements == []

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = (
                await session.exec(
                    select(GPUInstanceTemplate)
                    .where(GPUInstanceTemplate.name == "ubuntu-24-04")
                    .order_by(col(GPUInstanceTemplate.id).asc())
                )
            ).all()
            assert [r.id for r in rows] == [id_a, id_b]
            assert [r.display_name for r in rows] == [
                "Admin Ubuntu A",
                "Admin Ubuntu B",
            ]


@pytest.mark.asyncio
async def test_sync_second_run_is_zero_write_and_zero_commit():
    async with _sqlite_template_engine() as engine:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            with patch.object(session, "commit", wraps=session.commit) as first_commit:
                await sync_builtin_templates_to_db(session)
                assert first_commit.await_count == 1

        write_statements = []

        @sa.event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _record_writes(conn, cursor, statement, parameters, context, executemany):
            verb = statement.lstrip().split(None, 1)[0].upper()
            if verb in {"INSERT", "UPDATE", "DELETE"}:
                write_statements.append(statement)

        try:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                with patch.object(
                    session, "commit", wraps=session.commit
                ) as second_commit:
                    await sync_builtin_templates_to_db(session)
                    assert second_commit.await_count == 0
        finally:
            sa.event.remove(engine.sync_engine, "before_cursor_execute", _record_writes)

        assert write_statements == []


@pytest.mark.asyncio
async def test_sync_retired_duplicates_delete_unmodified_and_keep_edited():
    async with _sqlite_template_engine() as engine:
        unmodified_id = await _insert_raw_template_row(
            engine, **_RETIRED_CANN_9_0_0_ROWS[1]
        )
        edited_retired = copy.deepcopy(_RETIRED_CANN_9_0_0_ROWS[1])
        edited_retired["display_name"] = "Edited Retired CANN"
        edited_id = await _insert_raw_template_row(engine, **edited_retired)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            await sync_builtin_templates_to_db(session)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            assert await session.get(GPUInstanceTemplate, unmodified_id) is None
            kept = await session.get(GPUInstanceTemplate, edited_id)
            assert kept is not None
            assert kept.display_name == "Edited Retired CANN"
