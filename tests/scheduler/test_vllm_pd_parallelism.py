"""Exercise one vLLM role launch configuration across the PD placement paths."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, group_schedule, port_budget, scheduler
from gpustack.scheduler.group_capacity import GroupCapacity
from gpustack.scheduler.metadata_errors import VLLMBackendUnavailable
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    GPUSelector,
    ModelCreate,
    ModelPublic,
    RoleSpec,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.server.pd.mode_catalog import load_pd_mode_catalog
from gpustack.worker.pd_execution import project_pd_execution_model
from tests.scheduler.test_pd_group_placement import (
    _fleet,
    _members,
    _pd_model,
    _read_only_session,
)


@pytest.fixture
def deployment(monkeypatch):
    model = _pd_model(router=0)
    model.backend_version = "0.32.0"
    model.owner_principal_id = 17
    model.categories = ["llm"]
    model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    model.env = {"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30), "WIDTH": "2"}
    definition = InferenceBackend(
        backend_name=model.backend,
        is_built_in=True,
        default_version=model.backend_version,
        version_configs=VersionConfigDict(
            root={model.backend_version: {"image_name": "example/runner"}}
        ),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    workers = _fleet("H100x8", 1)

    async def snapshots(fleet, *args, **kwargs):
        return {
            worker.id: WorkerPortAvailability(
                worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
            )
            for worker in fleet
        }

    monkeypatch.setattr(group_schedule, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(port_budget, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(
        group_schedule, "ready_worker_ids", AsyncMock(return_value=set())
    )
    monkeypatch.setattr(
        group_schedule, "cache_instances_in", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        group_schedule.Cluster, "one_by_id", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        port_budget.CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(side_effect=lambda fleet: (fleet, [])),
    )
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=SimpleNamespace(num_attention_heads=8)),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    return model, workers, definition, lookup


async def _schedule(config, model, workers, families):
    return await group_schedule.schedule_group(
        _read_only_session(),
        config,
        model,
        workers,
        [],
        _members(model),
        backend_families=families,
    )


async def _preview(config, model, workers, families):
    # An uncommitted preview receives the form's ModelSpec.
    spec = model if isinstance(model, ModelPublic) else ModelSpec.model_validate(model)
    return await evaluator.evaluate_group(
        config,
        _read_only_session(),
        spec,
        workers,
        [],
        model.cluster_id,
        cache_instances=[],
        backend_families=families,
        check_ports=True,
    )


async def _single(config, model, workers, families, role):
    return await scheduler.find_candidate(
        _read_only_session(),
        config,
        model,
        workers,
        [],
        role=role,
        resource_view=ResourceView([]),
        backend_families=families,
        families_by_owner={},
    )


async def _assert_placements(config, model, workers, widths, families=None):
    families = families or {}
    placed, messages = await _schedule(config, model, workers, families)
    assert placed, messages
    preview = await _preview(config, model, workers, families)
    assert preview.total, preview.messages
    rows = _members(model)
    for role, width in widths.items():
        candidates = [placed[row.id] for row in rows if row.role == role]
        evaluated = preview.candidates_by_role[role]
        assert [candidate.gpu_indexes for candidate in candidates] == [
            candidate.gpu_indexes for candidate in evaluated
        ]
        assert all(len(candidate.gpu_indexes) == width for candidate in candidates)
        single, notes = await _single(config, model, workers, families, role)
        assert single, notes
        assert len(single.gpu_indexes) == width


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        "version_entrypoint",
        "version_command",
        "version_pcp",
        "model_command",
        "role_command",
        "model_and_role_parameters",
        "family_default_command",
        "family_default_entrypoint",
    ],
)
async def test_pd_launch_sources_agree_for_group_preview_and_scale_out(
    config, deployment, source
):
    model, workers, definition, lookup = deployment
    version = definition.version_configs.root[model.backend_version]
    prefill, decode = model.roles
    families = {}
    if source == "version_entrypoint":
        version.entrypoint = "vllm serve --tensor-parallel-size=2"
    elif source == "version_command":
        version.run_command = "serve {{model_path}} --tp={{WIDTH}}"
    elif source == "version_pcp":
        version.run_command = "--prefill_context_parallel_size=2"
    elif source == "model_command":
        version.run_command = "--tp=8"
        model.run_command = "serve {{model_path}} --tensor_parallel_size={{WIDTH}}"
    elif source == "role_command":
        version.run_command = "--tp=8"
        model.run_command = "--tp=8"
        prefill.run_command = "serve {{model_path}} --tp={{WIDTH}}"
    elif source == "model_and_role_parameters":
        version.entrypoint = "vllm serve --tp=8"
        version.run_command = "--tp=8"
        model.backend_parameters = ["--tp 2"]
        decode.backend_parameters = ["--tensor_parallel_size=4"]
    else:
        prefill.backend = "vendor-vllm"
        independent = InferenceBackend(
            backend_name=prefill.backend,
            backend_family=BackendEnum.VLLM,
            default_version=definition.default_version,
            version_configs=definition.version_configs,
            default_entrypoint=(
                "vllm serve --tp=2" if source == "family_default_entrypoint" else None
            ),
            default_run_command=(
                "--tp={{FAMILY_WIDTH}}" if source == "family_default_command" else None
            ),
            default_env={"FAMILY_WIDTH": "2"},
        )
        lookup.side_effect = lambda session, backend, owner, **kw: (
            independent if backend == prefill.backend else definition
        )
        families = {prefill.backend: BackendEnum.VLLM}
    decode.run_command = "--tensor-parallel-size=4"
    original = model.model_dump()

    await _assert_placements(
        config, model, workers, {"prefill": 2, "decode": 4}, families
    )

    assert model.model_dump() == original
    assert all(call.args[2] == 17 for call in lookup.await_args_list)


@pytest.mark.asyncio
async def test_two_gpus_fit_each_role_but_cannot_fit_both(config, deployment):
    model, _, definition, _ = deployment
    definition.version_configs.root[model.backend_version].run_command = "--tp=2"
    workers = _fleet("A100x2", 1)
    placed, messages = await _schedule(config, model, workers, {})
    preview = await _preview(config, model, workers, {})

    assert placed is None and messages
    assert preview.total is None and preview.messages
    for role in ("prefill", "decode"):
        single, notes = await _single(config, model, workers, {}, role)
        assert single and len(single.gpu_indexes) == 2, notes


@pytest.mark.asyncio
@pytest.mark.parametrize("width,pool,accepted", [(2, 4, True), (4, 2, False)])
async def test_role_manual_gpu_pool_uses_version_entrypoint_width(
    config, deployment, width, pool, accepted
):
    model, workers, definition, _ = deployment
    definition.version_configs.root[model.backend_version].entrypoint = (
        f"vllm serve --tp={width}"
    )
    prefill, decode = model.roles
    prefill.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in range(pool)]
    )
    decode.run_command = "--tp=2"
    decode.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in (6, 7)]
    )
    if accepted:
        await _assert_placements(config, model, workers, {"prefill": 2, "decode": 2})
    else:
        placed, _ = await _schedule(config, model, workers, {})
        preview = await _preview(config, model, workers, {})
        single, _ = await _single(config, model, workers, {}, "prefill")
        assert placed is None and preview.total is None and single is None
    assert prefill.gpu_selector.gpus_per_replica is None


def _bind(model, entrypoints, commands):
    topology = "epd" if any(role.name == "encoder" for role in model.roles) else "pd"
    recipes = load_pd_mode_catalog().recipes[model.disaggregation.mode.value]
    recipe = next(r for r in recipes if r.default and r.topology == topology)
    mode = recipe.mode_spec
    execution = PDExecutionConfig(
        revision=1,
        spec=ModelCreate.model_validate(model).model_dump(),
        plan={
            "mode": mode.name,
            "mode_spec": mode,
            "topology": topology,
            "router": recipe.router,
            "catalog_digest": "test",
            "roles": {
                role.name: {
                    "backend": "vLLM",
                    "backend_version": model.backend_version,
                    "image_name": "example/runner",
                    "image_source": "runner",
                    "command_source": "backend_version",
                    "entrypoint": entrypoints.get(role.name),
                    "run_command": commands.get(role.name),
                    "env": model.env,
                    "backend_parameters": [],
                    "ports": mode.role(role.name).ports,
                }
                for role in model.roles
            },
        },
    )
    live = ModelPublic.model_validate(
        model, update={"created_at": "2026-01-01", "updated_at": "2026-01-01"}
    )
    return project_pd_execution_model(live, execution)


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("topology", ["pd", "epd"])
async def test_pd_revision_placement_uses_its_own_launch_inputs(
    config, deployment, bound, topology
):
    model, workers, definition, lookup = deployment
    version = definition.version_configs.root[model.backend_version]
    entrypoints = {"prefill": ["vllm", "serve", "--pp=2"]}
    commands = {"prefill": "--tp={{WIDTH}}", "decode": "--dp=2"}
    widths = {"prefill": 4, "decode": 2}
    if topology == "epd":
        model.roles.insert(
            0, RoleSpec(name="encoder", replicas=1, run_command="--tp=1")
        )
        commands["encoder"] = "--tp=1"
        widths["encoder"] = 1
    if bound:
        model = _bind(model, entrypoints, commands)
        version.entrypoint = "vllm serve --tp=8"
        version.run_command = "--dp=8"
        lookup.side_effect = AssertionError("bound roles must not query the catalog")
    else:
        version.entrypoint = "vllm serve"
        version.run_command = "--tp={{WIDTH}} --pp=2"
        for role in model.roles:
            if role.name != "prefill":
                role.run_command = commands[role.name]

    await _assert_placements(config, model, workers, widths)
    if bound:
        lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_catalog_outage_keeps_group_pending_and_preview_retryable(
    config, deployment
):
    model, workers, definition, lookup = deployment
    definition.version_configs.root[model.backend_version].run_command = "--tp=2"
    lookup.side_effect = TimeoutError("private catalog diagnostic")

    placed, messages = await _schedule(config, model, workers, {})
    assert placed is None and len(messages) == 1
    assert "Please retry." in messages[0] and "private" not in messages[0]
    for call in (
        _preview(config, model, workers, {}),
        _single(config, model, workers, {}, "prefill"),
    ):
        with pytest.raises(VLLMBackendUnavailable, match="Please retry."):
            await call

    lookup.side_effect = None
    await _assert_placements(config, model, workers, {"prefill": 2, "decode": 2})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters,command,diagnostic",
    [
        (["--data-parallel-external-lb"], "--tp=2", "Set it in backend_parameters"),
        (None, "--dpe --tp=2", "Set the vLLM data parallel load balancing mode"),
    ],
)
async def test_pd_rejects_managed_flags_visible_only_in_command(
    config, deployment, parameters, command, diagnostic
):
    model, workers, definition, _ = deployment
    model.backend_parameters = parameters
    definition.version_configs.root[model.backend_version].run_command = command

    placed, messages = await _schedule(config, model, workers, {})
    preview = await _preview(config, model, workers, {})
    single, notes = await _single(config, model, workers, {}, "prefill")

    assert placed is None and preview.total is None and single is None
    for diagnostics in (messages, preview.messages, notes):
        assert any(diagnostic in msg for msg in diagnostics)


@pytest.mark.asyncio
async def test_frozen_pd_offer_caches_distinguish_role_entrypoints(
    config, deployment, monkeypatch
):
    model, workers, _, _ = deployment
    bound = _bind(
        model,
        {"prefill": ["vllm", "serve", "--tp=2"], "decode": ["vllm", "serve", "--tp=4"]},
        {},
    )
    worker = workers[0]
    monkeypatch.setattr(
        "gpustack.scheduler.group_capacity._IDLE_PROFILE_CACHE_MIN_WORKERS", 0
    )
    capacity = GroupCapacity(
        config,
        bound,
        workers,
        [],
        session=_read_only_session(),
        resource_view=ResourceView([]),
    )

    for role, width in (("prefill", 2), ("decode", 4)):
        assert await capacity.sizing(role, [worker.id]) == {worker.id: 1}
        (offer,) = await capacity.commit(role, [worker.id], [])
        assert len(offer.gpu_indexes) == width
    assert len(capacity._worker_offer_cache) == 2
    assert len(capacity._idle_profile_offer_cache) == 2


@pytest.mark.asyncio
async def test_shared_gpu_pool_keeps_independent_role_launch_widths(
    config, deployment, monkeypatch
):
    model, workers, definition, _ = deployment
    version = definition.version_configs.root[model.backend_version]
    version.entrypoint = "vllm serve --tp=2"
    model.roles[1].run_command = "--tp=4"
    model.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in range(8)]
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )

    draft = ModelSpec.model_validate(model)
    await evaluator.set_default_spec(
        _read_only_session(), draft, workers, backend_families={}
    )
    assert draft.gpu_selector.gpus_per_replica is None

    model.gpu_selector = draft.gpu_selector
    await _assert_placements(config, model, workers, {"prefill": 2, "decode": 4})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "executor,auto_version", [("ray", False), ("mp", False), ("mp", True)]
)
async def test_distributed_pd_executor_is_pinned_for_scheduling_and_ray_occupancy(
    config, deployment, executor, auto_version
):
    from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
        ray_occupied_worker_ids,
    )
    from gpustack.scheduler.offer_slot import _stand_in_for
    from gpustack.schemas.models import DistributedServers, role_effective_model
    from gpustack.utils.inference_backend import vllm_launch_model
    from gpustack.utils.vllm_topology import model_executor_backend

    model, _, definition, _ = deployment
    workers = _fleet("A100x2", 3)
    # Explicit image defaults to MP. The launch option can still choose Ray.
    model.image_name = "example/vllm"
    model.distributed_inference_across_workers = True
    model.roles[0].run_command = (
        f"--tp=2 --dp=2 --distributed-executor-backend={executor}"
    )
    if auto_version:
        model.backend_version = ""
        model.image_name = None
        model.roles[0].run_command = "--tp=2 --dp=2"
        definition.default_version = "0.32.0-custom"
        definition.version_configs = VersionConfigDict(
            root={"0.32.0-custom": {"image_name": "example/vllm"}}
        )
    worker_view = vllm_launch_model(
        role_effective_model(model, "prefill"), "prefill", definition
    )
    assert model_executor_backend(worker_view, role="prefill") == executor

    placed, messages = await _schedule(config, model, workers, {})
    preview = await _preview(config, model, workers, {})
    single, notes = await _single(config, model, workers, {}, "prefill")
    assert placed and preview.total and single, (messages, preview.messages, notes)

    row = _members(model)[0]
    (evaluated,) = preview.candidates_by_role["prefill"]
    for candidate in (placed[row.id], evaluated, single):
        assert len(candidate.subordinate_workers) == 1
        assert candidate.vllm_executor_backend == executor
        stand_in = _stand_in_for(
            candidate,
            role_effective_model(model, "prefill"),
            backend_family=BackendEnum.VLLM,
        )
        assert stand_in.distributed_servers.vllm_executor_backend == executor
        assert ray_occupied_worker_ids(workers, [stand_in], {}) == (
            {candidate.worker.id, candidate.subordinate_workers[0].worker_id}
            if executor == "ray"
            else set()
        )

    await scheduler.apply_candidate_to_instance(
        _read_only_session(),
        model,
        row,
        placed[row.id],
        commit=False,
        admission={row.id: row},
        backend_families={},
    )
    persisted = DistributedServers.model_validate_json(
        row.distributed_servers.model_dump_json()
    )
    assert persisted.vllm_executor_backend == executor


@pytest.mark.asyncio
@pytest.mark.parametrize("free_ports,fits", [(5, False), (6, True)])
async def test_pd_group_and_preview_budget_command_dp_side_channels(
    config, deployment, monkeypatch, free_ports, fits
):
    model, workers, definition, _ = deployment
    definition.version_configs.root[model.backend_version].entrypoint = (
        "vllm serve --data_parallel_size=2"
    )
    worker = workers[0]
    snapshots = AsyncMock(
        return_value={
            worker.id: WorkerPortAvailability(
                worker_id=worker.id,
                generation=uuid4(),
                port_range=f"40000-{40000 + free_ports - 1}",
            )
        }
    )
    monkeypatch.setattr(group_schedule, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(port_budget, "worker_port_snapshots", snapshots)

    placed, messages = await _schedule(config, model, workers, {})
    preview = await _preview(config, model, workers, {})
    assert bool(placed) == bool(preview.total) == fits
    if not fits:
        assert any("port" in message for message in messages)
        assert any("port" in message for message in preview.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill_replicas,cards", [(1, 2), (2, 4)])
async def test_implicit_pd_width_divides_a_shared_gpu_pool_among_roles(
    config, deployment, prefill_replicas, cards
):
    model, _, _, _ = deployment
    workers = _fleet("H100x8", 1, cards=cards)
    model.roles[0].replicas = prefill_replicas
    model.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in range(cards)]
    )

    await _assert_placements(config, model, workers, {"prefill": 1, "decode": 1})
    assert model.gpu_selector.gpus_per_replica is None


@pytest.mark.asyncio
async def test_own_gpu_pool_uses_only_its_role_replicas(config, deployment):
    model, workers, _, _ = deployment
    worker = workers[0]
    model.roles[0].replicas = 2
    model.roles[0].gpu_selector = GPUSelector(
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)]
    )
    model.gpu_selector = GPUSelector(
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4, 8)]
    )

    await _assert_placements(config, model, workers, {"prefill": 2, "decode": 4})


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [BackendEnum.VLLM, "vendor-vllm"])
async def test_vllm_role_on_custom_deployment_keeps_shared_width_unpinned(
    config, deployment, monkeypatch, backend
):
    model, workers, _, _ = deployment
    model.backend = BackendEnum.CUSTOM.value
    model.disaggregation = DisaggregationSpec(mode="custom")
    prefill, _ = model.roles
    prefill.backend = backend
    prefill.run_command = "--tp=2"
    model.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in range(8)]
    )
    backend_families = (
        {backend: BackendEnum.VLLM} if backend != BackendEnum.VLLM else {}
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )

    draft = ModelSpec.model_validate(model)
    await evaluator.set_default_spec(
        _read_only_session(), draft, workers, backend_families=backend_families
    )
    assert draft.gpu_selector.gpus_per_replica is None

    model.gpu_selector = draft.gpu_selector
    await _assert_placements(
        config, model, workers, {"prefill": 2, "decode": 4}, backend_families
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_owner,width", [(None, 1), (17, 2)])
async def test_pd_preview_preserves_original_backend_catalog_owner(
    config, deployment, monkeypatch, catalog_owner, width
):
    model, _, definition, lookup = deployment
    workers = _fleet("A100x2", 1, cards=2)
    from gpustack.schemas.principals import _platform_principal_id

    platform_definition = definition.model_copy(deep=True)
    platform_definition.owner_principal_id = None
    platform_definition.version_configs.root[model.backend_version].run_command = (
        "--tp=1"
    )
    definition.owner_principal_id = 17
    definition.version_configs.root[model.backend_version].run_command = "--tp=2"
    default_org_definition = definition.model_copy(
        update={"owner_principal_id": _platform_principal_id()}
    )
    lookup.side_effect = lambda session, backend, owner, **kw: (
        platform_definition if owner is None else definition
    )
    framework_commands = []

    async def filter_workers(framework, workers):
        configs = framework._visible_version_configs(
            [platform_definition, default_org_definition, definition]
        )
        framework_commands.append(configs[model.backend_version].run_command)
        return workers, []

    monkeypatch.setattr(scheduler.BackendFrameworkFilter, "filter", filter_workers)
    draft = ModelSpec.model_validate(model).model_copy(
        update={"owner_principal_id": catalog_owner}
    )

    preview = await _preview(config, draft, workers, {})
    if width == 1:
        assert preview.total, preview.messages
        assert all(
            len(candidate.gpu_indexes) == width
            for candidates in preview.candidates_by_role.values()
            for candidate in candidates
        )
    else:
        assert preview.total is None
    assert [call.args[2] for call in lookup.await_args_list] == [catalog_owner] * 2
    assert framework_commands == [f"--tp={width}"] * 2


@pytest.mark.asyncio
async def test_offer_cache_distinguishes_inherited_and_role_owned_gpu_pools(
    config, deployment
):
    model, workers, _, _ = deployment
    worker = workers[0]
    model.roles.append(RoleSpec(name="encoder", replicas=1))
    model.gpu_selector = GPUSelector(
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)]
    )
    model.roles[1].gpu_selector = model.gpu_selector.model_copy()
    capacity = GroupCapacity(
        config,
        model,
        workers,
        [],
        session=_read_only_session(),
        resource_view=ResourceView([]),
    )

    for role, width in (("prefill", 2), ("decode", 4)):
        assert await capacity.sizing(role, [worker.id]) == {worker.id: 1}
        (offer,) = await capacity.commit(role, [worker.id], [])
        assert len(offer.gpu_indexes) == width
    assert len(capacity._worker_offer_cache) == 2
