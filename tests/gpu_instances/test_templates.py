import copy
from datetime import datetime, timezone
from enum import Enum
import json
import re

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances import get_builtin_templates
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
