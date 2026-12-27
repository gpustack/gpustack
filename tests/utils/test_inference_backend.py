"""Read-time backend merges preserve ORM state and shared catalog semantics."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendSourceEnum
from gpustack.utils.inference_backend import (
    merge_backend_definitions,
    versioned_run_command,
)


@pytest.fixture(
    params=[None, VersionConfigDict.model_construct(root=None)],
    ids=["null", "null-root"],
)
def missing_configs(request):
    return request.param


def test_missing_version_configs_preserve_command_fallbacks(missing_configs):
    backend = InferenceBackend(backend_name="vendor", default_run_command="serve")
    backend.version_configs = missing_configs

    assert versioned_run_command(backend, "nightly", family_backend=True) == (
        "serve",
        "nightly",
    )
    assert versioned_run_command(backend, "nightly", family_backend=False) == (
        None,
        "nightly",
    )
    assert backend.get_image_name("nightly") == ("", "")
    assert backend.get_container_entrypoint("nightly") is None


@pytest.mark.parametrize("missing_owner", [True, False])
def test_merge_keeps_versions_from_the_configured_scope(missing_owner, missing_configs):
    platform = InferenceBackend(backend_name="vendor")
    owner = InferenceBackend(backend_name="vendor", owner_principal_id=42)
    empty, configured = (owner, platform) if missing_owner else (platform, owner)
    empty.version_configs = missing_configs
    configured.version_configs = VersionConfigDict(
        root={"nightly": {"run_command": "serve"}}
    )

    merged = merge_backend_definitions(platform, owner)

    assert merged.get_run_command("nightly") == "serve"
    assert empty.version_configs is missing_configs


def test_merging_session_rows_does_not_share_the_owner_orm_state():
    platform = InferenceBackend(
        backend_name='router-custom', default_run_command='router', enabled=True
    )
    owner = InferenceBackend(
        id=7,
        backend_name='router-custom',
        owner_principal_id=42,
        default_run_command=None,
    )
    with Session() as session:
        session.add(owner)
        state = inspect(owner)
        history = state.attrs.default_run_command.history
        merged = merge_backend_definitions(platform, owner)
        assert inspect(merged) is not state
        assert inspect(merged).session is None
        assert inspect(merged).transient
        assert merged.default_run_command == 'router'
        assert owner.default_run_command is None
        assert state.attrs.default_run_command.history == history


@pytest.mark.parametrize(
    'platform_enabled,owner_enabled,expected',
    [
        (True, False, True),
        (False, True, True),
        (False, False, False),
        (True, None, True),
    ],
)
def test_catalog_enabled_is_the_union_of_platform_and_org(
    platform_enabled, owner_enabled, expected
):
    platform = InferenceBackend(backend_name='router-custom', enabled=platform_enabled)
    owner = InferenceBackend(
        backend_name='router-custom',
        owner_principal_id=42,
        enabled=owner_enabled,
        version_configs=VersionConfigDict(root={}),
    )
    assert merge_backend_definitions(platform, owner).enabled is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "fresh"])
async def test_model_backend_resolution_distinguishes_model_and_platform_scope(
    monkeypatch, cached
):
    from gpustack.schemas.models import BackendEnum, Model, RoleSpec, get_backend_family
    from gpustack.utils.inference_backend import (
        load_model_backend_families,
        resolve_backend_family_name,
    )

    definitions = {
        None: InferenceBackend(backend_name="vendor", backend_family=BackendEnum.VLLM),
        42: InferenceBackend(
            backend_name="vendor",
            backend_family=BackendEnum.SGLANG,
            owner_principal_id=42,
        ),
    }
    catalog = AsyncMock(return_value=list(definitions.values()))
    lookup = AsyncMock(
        side_effect=lambda _session, fields: definitions[fields["owner_principal_id"]]
    )
    monkeypatch.setattr(InferenceBackend, "cached_all", catalog)
    monkeypatch.setattr(InferenceBackend, "one_by_fields", lookup)
    model = Model(
        name="m1",
        source="local_path",
        local_path="/model",
        backend="vendor",
        owner_principal_id=42,
        roles=[
            RoleSpec(name="prefill", backend="vendor"),
            RoleSpec(name="router", backend="vendor-router"),
        ],
    )
    session = AsyncMock()

    families = await load_model_backend_families(session, model, cached=cached)
    assert get_backend_family(model, families) == BackendEnum.SGLANG
    assert (
        await resolve_backend_family_name(session, "vendor", None, cached=cached)
        == BackendEnum.VLLM
    )
    assert get_backend_family(model, {}) == "vendor"
    assert model.backend == "vendor"
    assert model.owner_principal_id == 42

    if cached:
        assert catalog.await_count == 2
        lookup.assert_not_awaited()
    else:
        catalog.assert_not_awaited()
        assert lookup.await_args_list == [
            call(session, {"backend_name": "vendor", "owner_principal_id": owner})
            for owner in (None, 42, None)
        ]


def test_independent_worker_model_reads_resolve_a_family_per_definition():
    from gpustack.client.generated_model_client import ModelClient
    from gpustack.schemas.models import BackendEnum, get_backend, get_backend_family
    from gpustack.utils.inference_backend import backend_family_from_definition

    http_client = Mock()
    response = http_client.get_httpx_client.return_value.get.return_value
    response.status_code = 200
    response.json.return_value = {
        'id': 5,
        'name': 'model',
        'source': 'local_path',
        'local_path': '/model',
        'backend': 'nightly',
        'backend_version': 'nightly-20261126',
        'owner_principal_id': 42,
        'created_at': '2026-11-26T12:00:00Z',
        'updated_at': '2026-11-26T12:00:00Z',
    }
    models = ModelClient(http_client)
    backend_lookup = Mock(
        side_effect=[
            SimpleNamespace(backend_name='nightly', backend_family=BackendEnum.VLLM),
            SimpleNamespace(backend_name='nightly', backend_family=BackendEnum.SGLANG),
            InferenceBackend(backend_name='nightly'),
        ]
    )

    for expected in (BackendEnum.VLLM, BackendEnum.SGLANG, 'nightly'):
        model = models.get(5, use_cache=False)
        assert get_backend_family(model, {}) == 'nightly'
        backend = backend_lookup(get_backend(model), model.owner_principal_id)

        assert backend_lookup.call_args.args == ('nightly', 42)
        assert backend_family_from_definition(get_backend(model), backend) == expected
        assert model.backend == 'nightly'
        assert model.backend_version == 'nightly-20261126'

        assert get_backend_family(model, {}) == 'nightly'


@pytest.mark.asyncio
async def test_model_backend_seeds_follow_the_engines_the_worker_starts(
    monkeypatch,
):
    """What each engine is seeded with, by backend and version: the run
    command and the backend's default parameters; the deployment's engines
    and no router; a definition not found left out."""
    from gpustack.schemas.models import Model, RoleSpec
    from gpustack.utils import inference_backend as module
    from gpustack.utils.command import BackendSeed

    vllm = InferenceBackend(
        backend_name="vLLM",
        version_configs=VersionConfigDict(
            root={"0.11.0": {"run_command": "vllm serve --scheduling-policy fcfs"}}
        ),
        default_backend_param=["--dtype", "bfloat16"],
    )

    async def definition(session, name, owner, *, cached):
        return vllm if name == "vLLM" else None

    monkeypatch.setattr(module, "load_backend_definition", definition)
    model = Model(
        name="m1",
        source="local_path",
        local_path="/model",
        backend="vLLM",
        backend_version="0.11.0",
        roles=[RoleSpec(name="router", backend="vLLM")],
    )

    seeds = await module.load_model_backend_seeds(AsyncMock(), model)

    assert seeds == {
        ("vLLM", "0.11.0"): BackendSeed(
            run_command="vllm serve --scheduling-policy fcfs",
            parameters=["--dtype", "bfloat16"],
        )
    }

    # A backend whose definition is not found seeds nothing.
    vendor = model.model_copy(update={"backend": "vendor-vllm"})
    assert await module.load_model_backend_seeds(AsyncMock(), vendor) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("configs", [VersionConfigDict(), None])
async def test_a_version_with_no_command_still_seeds_its_defaults(monkeypatch, configs):
    """A runner-selected version the definition carries no configuration for
    raises on the command lookup -- and the plan still resolves the backend's
    default parameters into the role's engine. Losing the whole seed there
    would hide a `fcfs` default from the gateway while the roles run on it.
    Where the definition names a default command -- the engine's fallback
    launch, as in ``build_versioned_command_args`` -- the seed carries it."""
    from gpustack.schemas.models import Model
    from gpustack.utils import inference_backend as module
    from gpustack.utils.command import BackendSeed

    vllm = InferenceBackend(
        backend_name="vLLM",
        version_configs=configs,
        default_backend_param=["--scheduling-policy", "fcfs"],
    )
    community = InferenceBackend(
        backend_name="community-vllm",
        backend_source=BackendSourceEnum.COMMUNITY,
        version_configs=configs,
        default_run_command="vllm serve {{model_path}}",
        default_backend_param=["--scheduling-policy", "fcfs"],
    )

    async def definition(session, name, owner, *, cached):
        return vllm if name == "vLLM" else community

    monkeypatch.setattr(module, "load_backend_definition", definition)
    model = Model(
        name="m1",
        source="local_path",
        local_path="/model",
        backend="vLLM",
        backend_version="0.33.0",
    )

    seeds = await module.load_model_backend_seeds(AsyncMock(), model)

    assert seeds == {
        ("vLLM", "0.33.0"): BackendSeed(
            run_command=None, parameters=["--scheduling-policy", "fcfs"]
        )
    }

    # A definition with a default command seeds the fallback the worker
    # launches on, policy words and all.
    kept = model.model_copy(update={"backend": "community-vllm"})
    seeds = await module.load_model_backend_seeds(AsyncMock(), kept)
    assert seeds[("community-vllm", "0.33.0")] == BackendSeed(
        run_command="vllm serve {{model_path}}",
        parameters=["--scheduling-policy", "fcfs"],
    )


@pytest.mark.asyncio
async def test_a_removed_version_falls_back_to_the_default_not_the_latest(
    monkeypatch,
):
    """An independent backend's pinned version was removed from the catalog.
    ``get_run_command`` resolves the *latest* version's command, but the worker
    builds a plain engine from ``root.get(version)`` -- absent -- and launches
    on the backend's default command. The seed matches the worker: a latest
    ``priority`` must not be read as the policy the running engine got."""
    from gpustack.schemas.models import Model
    from gpustack.utils import inference_backend as module

    vllm = InferenceBackend(
        backend_name="vLLM",
        version_configs=VersionConfigDict(
            root={"0.11.0": {"run_command": "vllm serve --scheduling-policy priority"}}
        ),
        default_run_command="vllm serve --scheduling-policy fcfs",
    )

    async def definition(session, name, owner, *, cached):
        return vllm

    monkeypatch.setattr(module, "load_backend_definition", definition)
    present = Model(
        name="m1",
        source="local_path",
        local_path="/model",
        backend="vLLM",
        backend_version="0.11.0",
    )
    removed = present.model_copy(update={"backend_version": "0.999"})

    seeds = await module.load_model_backend_seeds(AsyncMock(), removed)
    assert seeds[("vLLM", "0.999")].run_command == (
        "vllm serve --scheduling-policy fcfs"
    )

    # A version the definition carries is read from its own configuration.
    present_seeds = await module.load_model_backend_seeds(AsyncMock(), present)
    assert present_seeds[("vLLM", "0.11.0")].run_command == (
        "vllm serve --scheduling-policy priority"
    )
