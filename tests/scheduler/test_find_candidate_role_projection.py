"""`find_candidate` projects the role before building anything.

The design's claim is that the scheduler's filters, selectors and scorers —
dozens of files reading Model-level fields directly — need no changes for
multi-role deployments, because the Model they are handed has already had the
role's overrides applied. These tests hold that claim to account: they check
what the filters and the selector actually receive, and that the selector
*branch* is chosen from the role's backend rather than the model's.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies.resource_view import ResourceView

from gpustack.utils.command import find_last_parameter
from gpustack.scheduler import scheduler
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    Model,
    ModelInstanceSubordinateWorker,
    ModelPublic,
    PDModeEnum,
    RoleSpec,
)
from gpustack.schemas.pd_modes import PDPeerStyleEnum
from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR
from gpustack.worker.pd_execution import project_pd_execution_model
from tests.utils.model import new_model_instance


@pytest.mark.asyncio
@pytest.mark.parametrize('managed', [False, True])
async def test_apply_candidate_preserves_family_backend_identity_and_coordination(
    managed,
):
    model = _model(backend='vendor-vllm')
    backend_families = {'vendor-vllm': BackendEnum.VLLM}
    instance = new_model_instance(1, 'mi', model.id)
    instance.backend = model.backend
    if managed:
        instance.distributed_servers = DistributedServers(workloads=[])
    follower = ModelInstanceSubordinateWorker(worker_id=8, gpu_indexes=[0])
    candidate = SimpleNamespace(
        worker=SimpleNamespace(
            id=7, name='node-a', ip='10.0.0.7', ifname='eth0', advertise_address=None
        ),
        computed_resource_claim=ComputedResourceClaim(vram={0: 1}),
        gpu_indexes=[0],
        gpu_type='cuda',
        gpu_addresses=None,
        subordinate_workers=[follower],
    )

    assert await scheduler.apply_candidate_to_instance(
        AsyncMock(),
        model,
        instance,
        candidate,
        commit=False,
        admission={1: instance},
        backend_families=backend_families,
    )
    assert instance.backend == 'vendor-vllm'
    assert instance.worker_id == 7
    assert instance.distributed_servers.subordinate_workers == [follower]
    assert instance.distributed_servers.workloads == ([] if managed else None)
    assert (
        instance.distributed_servers.mode
        == DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    )


def _model(**kwargs):
    base = dict(
        id=1,
        name="pd",
        source="local_path",
        local_path="/models/m",
        backend=BackendEnum.VLLM.value,
        backend_parameters=["--model-level"],
        replicas=1,
    )
    base.update(kwargs)
    return Model(**base)


def _worker():
    return SimpleNamespace(id=7, name="node-a")


def _pd_model():
    return _model(
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )


class _RecordingSelector:
    """Stands in for a ScheduleCandidatesSelector and records its model."""

    seen = []

    def __init__(self, *args, **kwargs):
        # Selectors receive the model and its complete resource view.
        self.model = next(a for a in args if hasattr(a, "backend_parameters"))
        # Only the custom selector takes it; recorded so a test can tell "the
        # custom selector was chosen" from "it was chosen for a router".
        self.cpu_only = kwargs.get("cpu_only", False)
        self.resource_view = kwargs["resource_view"]
        self.instances = next(a for a in args if isinstance(a, (list, tuple)))
        type(self).seen.append(self)

    async def select_candidates(self, workers):
        self.workers = workers
        return []

    def get_messages(self):
        return []


@pytest.fixture
def harness():
    """Let workers through, record what each selector was built with, and
    keep scoring out of the way."""
    selectors = {}
    for name in (
        "VGPUResourceFitSelector",
        "GGUFResourceFitSelector",
        "AscendMindIEResourceFitSelector",
        "VLLMResourceFitSelector",
        "SGLangResourceFitSelector",
        "CustomBackendResourceFitSelector",
    ):
        selectors[name] = type(name, (_RecordingSelector,), {"seen": []})

    filters_seen = []

    class _FilterChain:
        def __init__(self, filters):
            filters_seen.append(filters)

        async def filter(self, workers):
            return workers, []

    class _ScoreChain:
        def __init__(self, scorers):
            pass

        async def score(self, candidates):
            return candidates

    with patch.multiple(
        scheduler,
        load_resource_view=AsyncMock(
            side_effect=lambda session, instances, **kwargs: ResourceView(instances)
        ),
        WorkerFilterChain=_FilterChain,
        CandidateScoreChain=_ScoreChain,
        pick_highest_score_candidate=lambda candidates: None,
        **selectors,
    ):
        yield SimpleNamespace(selectors=selectors, filters_seen=filters_seen)


async def _run(model, role=None):
    # `session` is unused on this path — the filters and selectors are stubbed —
    # so None is what the sibling selector tests pass too.
    return await scheduler.find_candidate(
        None, SimpleNamespace(cache_dir=None), model, [_worker()], [], role=role
    )


@pytest.mark.asyncio
async def test_frozen_engine_selects_its_original_family_on_capable_workers(harness):
    from gpustack.server.pd.mode_resolver import resolve_pd_deployment
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
    from tests.pd_role_catalog import role_catalog

    model = ModelPublic.model_validate(
        _pd_model(),
        update={
            "created_at": "2026-11-30T00:00:00Z",
            "updated_at": "2026-11-30T00:00:00Z",
        },
    )
    model.backend = "vendor"
    backend = InferenceBackend(
        backend_name="vendor",
        backend_family="vLLM",
        version_configs=VersionConfigDict(
            root={
                "nightly": {
                    "image_name": "example/vendor:nightly",
                    "custom_framework": "cuda",
                }
            }
        ),
    )
    result = resolve_pd_deployment(
        model, {"nvidia"}, {"vendor": backend}, {}, role_catalog=role_catalog()
    )
    assert result.plan is not None, result.reasons
    config = PDExecutionConfig(revision=1, spec=model.model_dump(), plan=result.plan)
    bound = project_pd_execution_model(
        model, PDExecutionConfig.model_validate_json(config.model_dump_json())
    )
    updated = _worker()
    updated.status = SimpleNamespace(
        pd_execution_features=["frozen_backend_family"],
        gpu_devices=[SimpleNamespace(type="cuda")],
    )
    old = SimpleNamespace(
        id=8, name="old", status=SimpleNamespace(gpu_devices=updated.status.gpu_devices)
    )
    other = SimpleNamespace(
        id=9,
        name="other",
        status=SimpleNamespace(
            pd_execution_features=["frozen_backend_family"],
            gpu_devices=[SimpleNamespace(type="rocm")],
        ),
    )
    updated.status.gpu_devices.extend(other.status.gpu_devices)
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        bound,
        [updated, old, other],
        [],
        role="prefill",
        families_by_owner={},
        backend_families={"vendor": "SGLang"},
    )
    name, selector = _selected(harness)
    assert name == "VLLMResourceFitSelector"
    assert selector.model.backend == "vendor"
    assert [worker.id for worker in selector.workers] == [updated.id]
    assert [gpu.type for gpu in selector.workers[0].status.gpu_devices] == ["cuda"]
    assert len(updated.status.gpu_devices) == 2

    candidate = SimpleNamespace(worker=updated, subordinate_workers=[])
    assert (
        scheduler._describe_candidate_platform_failure(
            {updated.id: updated}, bound, {3: "prefill"}, set(), {3: candidate}
        )
        is None
    )
    updated.status.gpu_devices = other.status.gpu_devices
    assert scheduler._describe_candidate_platform_failure(
        {updated.id: updated}, bound, {3: "prefill"}, set(), {3: candidate}
    )


@pytest.mark.asyncio
async def test_bound_cpu_router_selects_only_its_manifest_platform(harness):
    model = ModelPublic.model_validate(
        {
            **_pd_model().model_dump(),
            'created_at': '2026-11-30T00:00:00Z',
            'updated_at': '2026-11-30T00:00:00Z',
        }
    )
    config = PDExecutionConfig.model_validate(
        {
            'revision': 1,
            'spec': model.model_dump(),
            'plan': {
                'mode': 'vllm-nixl',
                'topology': 'pd',
                'router': 'vLLM Router',
                'recipe_revision': 1,
                'catalog_digest': 'sha256:fixture',
                'mode_spec': {'name': 'vllm-nixl'},
                'roles': {
                    role.name: {
                        'backend': role.backend if role.name != 'router' else 'Custom',
                        'command_source': 'recipe',
                        'artifact': {
                            'image_name': 'example/image',
                            'manifest_digest': 'sha256:' + 'a' * 64,
                            'platform': (
                                'linux/arm64/v8'
                                if role.name == 'router'
                                else 'linux/amd64'
                            ),
                        },
                    }
                    for role in model.roles
                },
            },
        }
    )
    model = project_pd_execution_model(model, config)
    assert '_frozen_pd_role_platforms' not in model.model_dump()
    x86 = _worker()
    x86.status = SimpleNamespace(
        kernel=SimpleNamespace(name='Linux', architecture='x86_64')
    )
    arm = SimpleNamespace(
        id=8,
        name='node-b',
        status=SimpleNamespace(
            kernel=SimpleNamespace(name='Linux', architecture='aarch64')
        ),
    )
    await scheduler.find_candidate(
        None, SimpleNamespace(cache_dir=None), model, [x86, arm], [], role='router'
    )
    _, selected = _selected(harness)
    assert selected.workers == [arm]


@pytest.mark.parametrize(
    ("worker_arch", "platform", "expected"),
    [
        ("aarch64", "linux/arm64/v8", True),
        ("arm64", "linux/aarch64/v8", True),
        ("x86_64", "linux/amd64/v1", True),
        ("amd64", "linux/x86_64/v1", True),
        ("x86_64", "Linux/X86_64", True),
        ("aarch64", "LINUX/AARCH64", True),
        ("x86_64", "linux/amd64/v2", False),
        ("x86_64", "linux/amd64/v3", False),
        ("aarch64", "linux/arm64/v9", False),
        ("armv7l", "linux/arm/v7", False),
        ("armv7l", "linux/armv7l", True),
        ("x86_64", "linux", False),
        ("x86_64", "linux/amd64/v1/extra", False),
        ("x86_64", None, True),
    ],
)
def test_worker_matches_artifact_platform_normalization(
    worker_arch, platform, expected
):
    from gpustack.scheduler.pd_artifact_platform import (
        worker_matches_artifact_platform,
    )

    worker = SimpleNamespace(
        status=SimpleNamespace(
            kernel=SimpleNamespace(name="Linux", architecture=worker_arch)
        )
    )
    assert worker_matches_artifact_platform(worker, platform) is expected


@pytest.mark.asyncio
async def test_conductor_can_use_a_standalone_cpu_worker(harness):
    model = _pd_model()
    model.worker_selector = {"pool": "engines"}
    model.roles.append(RoleSpec(name="kv-conductor", backend="KV Conductor"))
    ready_worker = SimpleNamespace(
        id=7,
        name="cpu-worker",
        ip="192.0.2.10",
        status=SimpleNamespace(
            kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
            pd_execution_features=[PD_CONFIGURED_KV_CONDUCTOR],
            gpu_devices=[],
        ),
    )
    old_worker = SimpleNamespace(
        id=8,
        name="old-cpu-worker",
        ip="192.0.2.11",
        status=SimpleNamespace(
            kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
            pd_execution_features=[],
            gpu_devices=[],
        ),
    )
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [ready_worker, old_worker],
        [],
        role="kv-conductor",
    )
    name, selector = _selected(harness)
    assert name == "CustomBackendResourceFitSelector"
    assert selector.cpu_only
    assert selector.model.worker_selector is None
    assert selector.workers == [ready_worker]
    filters = harness.filters_seen[0]
    assert not any(
        isinstance(rule, (scheduler.PDModeRuntimeFilter, scheduler.LocalPathFilter))
        for rule in filters
    )


@pytest.mark.asyncio
async def test_tokenizer_router_checks_local_path_without_gpu_ids(monkeypatch):
    from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
    from gpustack.utils.model_tokenizer import TOKENIZER_TEMPLATE

    model = _pd_model()
    model._frozen_pd_router = SimpleNamespace(
        backend="sgl-router",
        image_source="role_catalog",
        required_args=["--tokenizer-path", TOKENIZER_TEMPLATE],
    )
    model._frozen_pd_mode = SimpleNamespace(
        router=SimpleNamespace(
            peers=SimpleNamespace(style=PDPeerStyleEnum.SGLANG_WORKER_URLS),
            sglang_kv_events=True,
        )
    )
    workers = [_worker(), SimpleNamespace(id=8, name="missing")]
    probe = AsyncMock(
        side_effect=[
            SimpleNamespace(exists=True),
            SimpleNamespace(exists=False),
        ]
    )
    monkeypatch.setattr(WorkerFilesystemClient, "path_exists", probe)
    [rule] = [
        rule
        for rule in scheduler.placement_worker_filters(model, "router")
        if isinstance(rule, scheduler.LocalPathFilter)
    ]

    candidates, messages = await rule.filter(workers)

    assert model.gpu_selector is None
    assert candidates == workers[:1]
    assert "missing" in messages[0]
    assert probe.await_count == 2


def _selected(harness):
    """The one selector that got built, and the model it was built with."""
    built = [(name, cls.seen[0]) for name, cls in harness.selectors.items() if cls.seen]
    assert len(built) == 1, f"expected one selector, got {[n for n, _ in built]}"
    return built[0]


@pytest.mark.asyncio
async def test_a_role_less_model_reaches_the_selector_unprojected(harness):
    model = _model()
    await _run(model)

    name, selector = _selected(harness)
    assert name == "VLLMResourceFitSelector"
    assert selector.model is model


@pytest.mark.asyncio
@pytest.mark.parametrize('reserve_gib', [2, 3])
async def test_managed_smg_ram_refusal_uses_the_reservation_constant(
    harness, monkeypatch, reserve_gib
):
    from gpustack.policies.candidate_selectors import sglang_resource_fit_selector

    selector = SimpleNamespace(
        select_candidates=AsyncMock(return_value=[object()]), get_messages=lambda: []
    )
    monkeypatch.setattr(
        scheduler, 'build_candidate_selector', lambda *a, **kw: selector
    )
    monkeypatch.setattr(scheduler, '_incompatible_cohort_message', lambda *a: None)
    monkeypatch.setattr(
        scheduler, 'sglang_smg_mode', lambda model, *, backend_family: True
    )
    monkeypatch.setattr(
        scheduler, 'ROUTER_DEFAULT_MEMORY', reserve_gib * 1024**3, raising=False
    )
    monkeypatch.setattr(
        sglang_resource_fit_selector, 'reserve_sglang_smg_ram', lambda *a: []
    )

    candidate, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        _model(),
        [_worker()],
        [],
        managed_sglang=True,
    )

    assert candidate is None
    assert messages == [
        f'The primary Worker requires an additional {reserve_gib} GiB of RAM for SMG.',
        'No workers meet the resource requirements.',
    ]


@pytest.mark.asyncio
async def test_the_role_s_parameters_reach_the_selector(harness):
    model = _model(
        roles=[
            RoleSpec(name="prefill", replicas=3, backend_parameters=["--role-level"]),
            RoleSpec(name="decode"),
        ]
    )
    await _run(model, role="prefill")

    _, selector = _selected(harness)
    assert selector.model.backend_parameters == ["--role-level"]
    # And the role's count, not the 0/1 deployment switch: this is what the
    # multi-replica overcommit rule and gpus-per-replica read.
    assert selector.model.replicas == 3
    assert model.replicas == 1


@pytest.mark.asyncio
async def test_a_sibling_role_gets_its_own_values(harness):
    model = _model(
        roles=[
            RoleSpec(name="prefill", backend_parameters=["--p"]),
            RoleSpec(name="decode", backend_parameters=["--d"]),
        ]
    )
    await _run(model, role="decode")

    _, selector = _selected(harness)
    assert selector.model.backend_parameters == ["--d"]


@pytest.mark.asyncio
async def test_the_selector_branch_follows_the_role_s_backend(harness):
    # The branch is `model.backend == BackendEnum.SGLANG`, untouched code.
    # It picks SGLang only because the projection happened first.
    model = _model(
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode", backend=BackendEnum.SGLANG.value),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.CUSTOM),
    )
    await _run(model, role="decode")

    name, _ = _selected(harness)
    assert name == "SGLangResourceFitSelector"


@pytest.mark.asyncio
async def test_the_worker_filters_see_the_projection_too(harness):
    model = _model(
        roles=[RoleSpec(name="prefill", worker_selector={"zone": "a"})],
    )
    await _run(model, role="prefill")

    (filters,) = harness.filters_seen
    # Every filter is constructed from the model; check the ones that hold on
    # to it got the projection rather than the Model itself.
    seen = [
        m
        for m in (
            getattr(f, "_model", None) or getattr(f, "model", None) for f in filters
        )
        if m is not None
    ]
    assert seen, "no filter kept a reference to the model"
    assert all(m is not model for m in seen)
    assert all(m.worker_selector == {"zone": "a"} for m in seen)


@pytest.mark.asyncio
async def test_find_candidate_does_not_mutate_the_model(harness):
    model = _model(
        roles=[RoleSpec(name="prefill", replicas=3, backend_parameters=["--role"])]
    )
    await _run(model, role="prefill")

    assert model.backend_parameters == ["--model-level"]
    assert model.replicas == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('mode', ['external', 'hybrid', 'multi-port-external'])
@pytest.mark.parametrize('port_range', ['40000-40003', '40000-40063'])
@pytest.mark.parametrize('backend', [BackendEnum.VLLM, 'vendor-vllm'])
async def test_pending_instance_keeps_its_port_mode_after_manual_dp_edit(
    harness, monkeypatch, managed, mode, port_range, backend
):
    from uuid import uuid4
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.scheduler import port_budget
    from gpustack.schemas.port_reservations import WorkerPortAvailability
    from tests.utils.model import new_model_instance

    env = {'GPUSTACK_MANUAL_DP': '1' if managed else '0', 'OTHER': 'preserved'}
    model = _model(
        backend=backend,
        backend_parameters=[f'--data-parallel-{mode}-lb', '--tp=2', '--dp=2'],
        env=env.copy(),
    )
    backend_families = (
        {backend: BackendEnum.VLLM} if backend != BackendEnum.VLLM else {}
    )
    pending = new_model_instance(10, 'pending', model.id)
    pending.backend = backend
    if managed:
        pending.distributed_servers = DistributedServers(workloads=[])
    worker = _admission_worker()
    candidate = ModelInstanceScheduleCandidate(
        worker, [0, 1, 2, 3], ComputedResourceClaim()
    )
    monkeypatch.setattr(
        harness.selectors['VLLMResourceFitSelector'],
        'select_candidates',
        AsyncMock(return_value=[candidate]),
    )
    monkeypatch.setattr(
        scheduler, 'pick_highest_score_candidate', lambda found: next(iter(found), None)
    )
    snapshots = AsyncMock(
        return_value={
            worker.id: WorkerPortAvailability(
                worker_id=worker.id, generation=uuid4(), port_range=port_range
            )
        }
    )
    monkeypatch.setattr(port_budget, 'worker_port_snapshots', snapshots)

    selected, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [worker],
        [pending],
        exclude_instance_id=pending.id,
        backend_families=backend_families,
    )

    if managed and mode != 'hybrid' and port_range == '40000-40003':
        assert selected is None
        assert any('service ports' in message for message in messages)
    else:
        assert selected is candidate
        assert messages == []
    if managed:
        snapshots.assert_awaited_once_with([worker], pending.id)
    else:
        snapshots.assert_not_awaited()
    assert model.env == env
    assert _selected(harness)[1].model.env['OTHER'] == 'preserved'
    assert pending.state == 'pending'
    assert (pending.distributed_servers is not None) == managed


@pytest.mark.asyncio
@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('skip_count_check', [False, True])
async def test_pending_instance_keeps_gpu_count_validation_after_manual_dp_edit(
    harness, monkeypatch, managed, skip_count_check
):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.candidate_selectors import vllm_resource_fit_selector
    from gpustack.schemas.models import (
        ComputedResourceClaim,
        DistributedServers,
        GPUSelector,
    )
    from tests.utils.model import new_model_instance

    selector_class = vllm_resource_fit_selector.VLLMResourceFitSelector
    model = _model(
        backend_parameters=['--data-parallel-external-lb', '--tp=2', '--dp=2'],
        gpu_selector=GPUSelector(gpu_ids=['worker-7:cuda:0', 'worker-7:cuda:1']),
        env={
            'GPUSTACK_MANUAL_DP': '1' if managed else '0',
            'GPUSTACK_SKIP_GPU_COUNT_CHECK': '1' if skip_count_check else '0',
        },
    )
    pending = new_model_instance(10, 'pending', model.id)
    if managed:
        pending.distributed_servers = DistributedServers(workloads=[])
    worker = _admission_worker()
    candidate = ModelInstanceScheduleCandidate(
        worker, [0, 1], ComputedResourceClaim(vram={0: 1, 1: 1}, ram=0)
    )
    monkeypatch.setattr(scheduler, 'VLLMResourceFitSelector', selector_class)

    async def init_parameters(selector, workers):
        selector._gpu_memory_utilization = 0

    monkeypatch.setattr(selector_class, '_init_model_parameters', init_parameters)
    monkeypatch.setattr(
        selector_class, 'find_manual_gpu_selection_candidates', lambda *_: [candidate]
    )
    monkeypatch.setattr(
        vllm_resource_fit_selector, 'estimate_model_vram', AsyncMock(return_value=0)
    )
    from gpustack.policies.lookup_table import LookupTableEstimate

    monkeypatch.setattr(
        vllm_resource_fit_selector,
        'estimate_offloaded_lookup_tables',
        AsyncMock(return_value=LookupTableEstimate()),
    )
    monkeypatch.setattr(
        scheduler, 'pick_highest_score_candidate', lambda found: next(iter(found), None)
    )

    selected, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None, huggingface_token=None),
        model,
        [worker],
        [pending],
        exclude_instance_id=pending.id,
    )

    if managed:
        assert selected is None
        assert messages
        if not skip_count_check:
            assert any(
                'does not match the world size' in message for message in messages
            )
    else:
        assert selected is candidate
        assert messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', ['0', '1'])
async def test_preview_uses_desired_manual_dp_without_an_instance(harness, manual):
    model = _model(
        backend_parameters=['--data-parallel-external-lb', '--dp=2'],
        env={'GPUSTACK_MANUAL_DP': manual},
    )

    await _run(model)

    assert _selected(harness)[1].model is model


# --- the router takes no accelerator --------------------------------------- #


def test_the_answer_is_read_off_the_role_not_off_the_projection():
    """`role_takes_no_accelerator` asks the ROLE, and the projection flattens
    the role's overrides onto the model — after which there is no role left to
    ask. So `find_candidate` has to read it first, which is what this pins.

    There is deliberately no `cpu_only` field to check alongside it. A boolean
    cannot stand in for a quantity: the scheduler needs a VRAM claim, and such
    a flag could only decide whether to go ask `estimate_model_vram`, which
    sizes the model's WEIGHTS — so its `False` branch would book a proxy at the
    whole model, 164 GiB for a 72B, with no per-role way to override it."""
    from gpustack.schemas.models import _ROLE_OVERRIDE_FIELDS, _ROLE_OWN_FIELDS

    assert "cpu_only" not in _ROLE_OWN_FIELDS
    assert "cpu_only" not in _ROLE_OVERRIDE_FIELDS
    assert "resources" in _ROLE_OWN_FIELDS


@pytest.mark.asyncio
async def test_the_router_uses_the_cpu_only_selector(harness):
    """Observed live: the router inherited the group's vLLM backend, so a vLLM
    selector sized the model's weights for a process that never loads them —
    and it sat unschedulable on a host whose cards its own peers had filled."""
    await _run(_pd_model(), role="router")

    custom = harness.selectors["CustomBackendResourceFitSelector"]
    assert len(custom.seen) == 1
    assert custom.seen[0].cpu_only is True
    assert not harness.selectors["VLLMResourceFitSelector"].seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "router_backend"),
    [
        ("vllm-nixl", "vLLM Router"),
        ("sglang-mooncake", "sgl-router"),
        ("sglang-mooncake", "SGLang Model Gateway"),
    ],
)
@pytest.mark.parametrize("pin_engine_gpus", [False, True])
async def test_router_capacity_does_not_require_an_engine_worker(
    harness, monkeypatch, mode, router_backend, pin_engine_gpus
):
    from gpustack.policies.base import WorkerFilterChain
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import GPUSelector
    from gpustack.schemas.pd_mode_resolution import PDResolvedRole
    from gpustack.schemas.runner_source import RunnerOverrideEntry
    from tests.fixtures.workers.fixtures import linux_cpu_1

    model = _pd_model()
    worker = linux_cpu_1()
    model.cluster_id = worker.cluster_id
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum(mode))
    model.roles[-1].backend = router_backend
    model._frozen_pd_router = PDResolvedRole(
        backend=router_backend, command_source="recipe", image_source="role_catalog"
    )
    if pin_engine_gpus:
        model.gpu_selector = GPUSelector(gpu_ids=["engine-node:cuda:0"])
    monkeypatch.setattr(scheduler, "WorkerFilterChain", WorkerFilterChain)
    monkeypatch.setattr(InferenceBackend, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    with patch(
        "gpustack.policies.worker_filters.backend_framework_filter.async_session"
    ):
        await scheduler.find_candidate(
            None,
            SimpleNamespace(cache_dir=None),
            model,
            [worker],
            [],
            role="router",
        )

    _, selector = _selected(harness)
    assert selector.workers == [worker]
    assert selector.model.gpu_selector is None


@pytest.mark.asyncio
async def test_a_gpu_role_keeps_its_engines_selector(harness):
    await _run(_pd_model(), role="prefill")

    assert len(harness.selectors["VLLMResourceFitSelector"].seen) == 1
    assert not harness.selectors["CustomBackendResourceFitSelector"].seen


@pytest.mark.asyncio
async def test_a_role_less_model_never_takes_the_accelerator_free_path(harness):
    await _run(_model())

    assert len(harness.selectors["VLLMResourceFitSelector"].seen) == 1
    assert not harness.selectors["CustomBackendResourceFitSelector"].seen


def _admission_worker(identity=7, supported=True):
    return SimpleNamespace(
        id=identity,
        name=f'worker-{identity}',
        cluster_id=None,
        deleted_at=None,
        state='ready',
        system_principal_id=identity + 100 if supported else None,
        worker_version='2.3.0',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('persisted_type', [False, True])
@pytest.mark.parametrize('managed_sglang', [False, True])
async def test_unsaved_models_keep_resource_accounting_without_an_assigned_cohort(
    harness, persisted_type, managed_sglang
):
    from gpustack.policies.worker_filters.status_filter import StatusFilter
    from gpustack.schemas.models import DistributedServers
    from tests.utils.model import new_model_instance

    model_type = Model if persisted_type else ModelSpec
    model = model_type(
        name='evaluation',
        source='huggingface',
        huggingface_repo_id='test/model',
        backend=BackendEnum.SGLANG if managed_sglang else BackendEnum.VLLM,
        backend_parameters=['--dp-size=2'] if managed_sglang else [],
    )
    unrelated = new_model_instance(42, 'unrelated', 2, worker_id=9)
    unrelated.distributed_servers = DistributedServers(workloads=[])

    candidate, _ = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [_admission_worker()],
        [unrelated],
        managed_sglang=managed_sglang,
    )

    assert candidate is None
    _, selector = _selected(harness)
    assert selector.model is model
    assert selector.instances == [unrelated]
    status = next(f for f in harness.filters_seen[0] if isinstance(f, StatusFilter))
    unbound = _admission_worker(supported=False)
    kept, messages = await status.filter([unbound])
    assert kept == ([] if managed_sglang else [unbound])
    assert bool(messages) == managed_sglang


@pytest.mark.parametrize('model_type', [ModelSpec, Model])
def test_unsaved_models_have_no_existing_cohort_to_validate(model_type):
    from tests.utils.model import new_model_instance

    model = model_type(
        name='evaluation', source='huggingface', huggingface_repo_id='test/model'
    )
    unrelated = new_model_instance(42, 'unrelated', 2, worker_id=9)

    assert scheduler._incompatible_cohort_message(model, [], [unrelated], True) is None


@pytest.mark.asyncio
async def test_identity_filter_keeps_target_marker_before_exclusion_and_role_projection(
    harness,
):
    from gpustack.schemas.models import DistributedServers
    from gpustack.policies.worker_filters.status_filter import StatusFilter
    from tests.utils.model import new_model_instance

    model = _pd_model()
    pending = new_model_instance(10, 'new', model.id)
    pending.distributed_servers = DistributedServers(workloads=[])
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [_admission_worker()],
        [pending],
        role='router',
        exclude_instance_id=10,
    )
    status = next(f for f in harness.filters_seen[0] if isinstance(f, StatusFilter))
    kept, messages = await status.filter([_admission_worker(supported=False)])
    assert kept == []
    assert any('identity' in message for message in messages)
    assert status._model is not model


@pytest.mark.asyncio
@pytest.mark.parametrize('bound', [False, True])
async def test_initial_identity_filter_admits_bound_workers_regardless_of_version(
    harness, monkeypatch, bound
):
    from gpustack.schemas.models import DistributedServers
    from gpustack.policies.worker_filters.status_filter import StatusFilter
    from tests.utils.model import new_model_instance

    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1-ent1', 'test')
    )
    model = _model()
    pending = new_model_instance(10, 'new', model.id)
    pending.distributed_servers = DistributedServers(workloads=[])

    class IdentityChain:
        def __init__(self, filters):
            self.filters = filters

        async def filter(self, workers):
            return await next(
                f for f in self.filters if isinstance(f, StatusFilter)
            ).filter(workers)

    monkeypatch.setattr(scheduler, 'WorkerFilterChain', IdentityChain)
    candidate, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [_admission_worker(supported=bound)],
        [pending],
        exclude_instance_id=10,
    )
    assert candidate is None
    if bound:
        assert harness.selectors['VLLMResourceFitSelector'].seen
    else:
        assert any('identity' in message for message in messages)
        assert all(not cls.seen for cls in harness.selectors.values())


@pytest.mark.asyncio
async def test_pending_managed_model_cannot_join_unbound_assigned_legacy_router(
    harness,
):
    from gpustack.schemas.models import DistributedServers
    from tests.utils.model import new_model_instance

    model = _pd_model()
    pending = new_model_instance(10, 'new', model.id)
    pending.distributed_servers = DistributedServers(workloads=[])
    router = new_model_instance(11, 'router', model.id, worker_id=9)
    router.role = 'router'
    candidate, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        model,
        [_admission_worker(), _admission_worker(9, False)],
        [pending, router],
        exclude_instance_id=10,
    )
    assert candidate is None
    assert any('re-register' in message for message in messages)
    assert all(not cls.seen for cls in harness.selectors.values())


@pytest.mark.asyncio
async def test_cohort_identity_precheck_does_not_require_existing_sibling_ready():
    from gpustack.schemas.models import DistributedServers
    from tests.utils.model import new_model_instance

    model = _model()
    pending = new_model_instance(10, 'new', model.id)
    pending.distributed_servers = DistributedServers(workloads=[])
    sibling = new_model_instance(11, 'existing', model.id, worker_id=9)
    worker = _admission_worker(9)
    worker.state = 'maintenance'
    assert (
        scheduler._incompatible_cohort_message(
            model, [worker], [pending, sibling], True
        )
        is None
    )
    worker.system_principal_id = None
    assert 'bound' in scheduler._incompatible_cohort_message(
        model, [worker], [pending, sibling], True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('role', [None, 'prefill'])
async def test_port_admission_filters_candidates_before_the_score_chain(
    harness, monkeypatch, role
):
    from gpustack.scheduler import port_budget

    candidates = [object(), object()]
    model = _pd_model() if role else _model()
    for selector in harness.selectors.values():
        monkeypatch.setattr(
            selector, 'select_candidates', AsyncMock(return_value=candidates)
        )
    order = []

    async def admit(
        session,
        effective,
        requested_role,
        found,
        workers,
        instances,
        excluded,
        *,
        backend_family,
    ):
        assert found == candidates and requested_role == role
        order.append('ports')
        return [candidates[1]], ['port shortage']

    class ScoreChain:
        def __init__(self, scorers):
            pass

        async def score(self, found):
            assert found == [candidates[1]]
            order.append('score')
            return found

    monkeypatch.setattr(port_budget, 'filter_candidates', admit)
    monkeypatch.setattr(scheduler, 'CandidateScoreChain', ScoreChain)
    _, messages = await _run(model, role)
    assert order == ['ports', 'score']
    assert 'port shortage' in messages


@pytest.mark.asyncio
async def test_pd_role_single_instance_scale_out_enforces_gpu_memory_homogeneity(
    harness,
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _sized_worker(worker_id, vram_gib):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="GPU",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=vram_gib * 1024**3),
                )
            ]
        )
        return w

    w_b300_placed = _sized_worker(1, 288)
    w_b300_free = _sized_worker(2, 288)
    w_h200 = _sized_worker(3, 141)
    w_b200 = _sized_worker(4, 180)
    fleet = [w_b300_placed, w_b300_free, w_h200, w_b200]

    pd_model = _pd_model()
    placed_prefill = new_model_instance(
        10, "pd-prefill-0", pd_model.id, worker_id=w_b300_placed.id
    )
    placed_prefill.role = "prefill"
    placed_prefill.group_id = "g1"
    scaling_prefill = new_model_instance(11, "pd-prefill-1", pd_model.id)
    scaling_prefill.role = "prefill"
    scaling_prefill.group_id = "g1"
    instances = [placed_prefill, scaling_prefill]

    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    _, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        fleet,
        instances,
        role="prefill",
        exclude_instance_id=scaling_prefill.id,
        group_id="g1",
    )
    assert [
        w.id for w in harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    ] == [
        1,
        2,
    ]
    assert any("GPU memory size" in msg for msg in messages)

    # Opposite role without placed siblings still sees the whole fleet.
    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        fleet,
        instances,
        role="decode",
        group_id="g1",
    )
    assert [
        w.id for w in harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    ] == [
        1,
        2,
        3,
        4,
    ]

    # Synthetic placed workers with no GPU memory totals do not block any candidate.
    synthetic = _worker()
    synthetic.id = 9
    synthetic.status = None
    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    placed_prefill.worker_id = 9
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        [synthetic, w_b300_free, w_h200],
        [placed_prefill, scaling_prefill],
        role="prefill",
        exclude_instance_id=scaling_prefill.id,
        group_id="g1",
    )
    assert [
        w.id for w in harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    ] == [
        9,
        2,
        3,
    ]


@pytest.mark.asyncio
async def test_pd_role_single_instance_scale_out_checks_each_candidate_against_placed_band(
    harness,
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _sized_worker(worker_id, vram_gib):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="GPU",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=vram_gib * 1024**3),
                )
            ]
        )
        return w

    w_90 = _sized_worker(1, 90)
    w_100 = _sized_worker(2, 100)
    w_85 = _sized_worker(3, 85)
    w_90_free = _sized_worker(4, 90)
    w_95_free = _sized_worker(5, 95)
    w_100_free = _sized_worker(6, 100)
    w_101_free = _sized_worker(7, 101)
    w_no_mem = _worker()
    w_no_mem.id = 8
    w_no_mem.name = "worker-8"
    w_no_mem.status = None

    fleet = [w_90, w_100, w_85, w_90_free, w_95_free, w_100_free, w_101_free, w_no_mem]
    pd_model = _pd_model()
    p1 = new_model_instance(10, "pd-prefill-0", pd_model.id, worker_id=w_90.id)
    p1.role = "prefill"
    p1.group_id = "g1"
    p2 = new_model_instance(11, "pd-prefill-1", pd_model.id, worker_id=w_100.id)
    p2.role = "prefill"
    p2.group_id = "g1"
    scaling = new_model_instance(12, "pd-prefill-2", pd_model.id)
    scaling.role = "prefill"
    scaling.group_id = "g1"

    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        fleet,
        [p1, p2, scaling],
        role="prefill",
        exclude_instance_id=scaling.id,
        group_id="g1",
    )
    assert [
        w.id for w in harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    ] == [1, 2, 4, 5, 6]


@pytest.mark.asyncio
async def test_pd_role_scale_out_derives_band_from_assigned_gpus_and_narrows_mixed_workers(
    harness,
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _mixed_worker(worker_id, *sizes_gib):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=idx,
                    name="GPU",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=size_gib * 1024**3),
                )
                for idx, size_gib in enumerate(sizes_gib)
            ]
        )
        return w

    w_placed_primary = _mixed_worker(1, 48, 80)
    w_placed_sub_host = _mixed_worker(2, 80, 48)
    w_placed_sub = _mixed_worker(3, 48, 80)
    w_pure_48 = _mixed_worker(4, 48)
    w_pure_80 = _mixed_worker(5, 80)
    w_mixed_candidate = _mixed_worker(6, 80, 48)
    fleet = [
        w_placed_primary,
        w_placed_sub_host,
        w_placed_sub,
        w_pure_48,
        w_pure_80,
        w_mixed_candidate,
    ]

    pd_model = _pd_model()
    p1 = new_model_instance(
        10, "pd-prefill-0", pd_model.id, worker_id=w_placed_primary.id, gpu_indexes=[0]
    )
    p1.role = "prefill"
    p1.group_id = "g1"
    p2 = new_model_instance(
        11,
        "pd-prefill-1",
        pd_model.id,
        worker_id=w_placed_sub_host.id,
        gpu_indexes=[1],
    )
    p2.role = "prefill"
    p2.group_id = "g1"
    p2.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=w_placed_sub.id, gpu_indexes=[0])
        ]
    )
    scaling = new_model_instance(12, "pd-prefill-2", pd_model.id)
    scaling.role = "prefill"
    scaling.group_id = "g1"

    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    _, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        fleet,
        [p1, p2, scaling],
        role="prefill",
        exclude_instance_id=scaling.id,
        group_id="g1",
    )

    seen_workers = harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    assert [w.id for w in seen_workers] == [1, 2, 3, 4, 6]
    narrowed_candidate = next(w for w in seen_workers if w.id == 6)
    assert [g.index for g in narrowed_candidate.status.gpu_devices] == [1]
    assert [g.index for g in w_mixed_candidate.status.gpu_devices] == [0, 1]
    assert any("GPU memory size" in msg for msg in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,expected_worker_id",
    [
        ("in_band_narrowed_restores_full_worker", 2),
        ("out_of_band_primary_rejected", None),
        ("out_of_band_subordinate_rejected", None),
    ],
)
async def test_pd_role_scale_out_enforces_band_on_selected_candidate_gpus(
    case, expected_worker_id
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _mixed_worker(worker_id, *sizes_gib):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=idx,
                    name="GPU",
                    type="cuda",
                    vendor="NVIDIA",
                    memory=MemoryInfo(total=size_gib * 1024**3),
                )
                for idx, size_gib in enumerate(sizes_gib)
            ]
        )
        return w

    w_placed = _mixed_worker(
        1, 48 if case == "in_band_narrowed_restores_full_worker" else 80
    )
    w_mixed = _mixed_worker(2, 80, 48)
    w_sub = _mixed_worker(3, 80, 48)
    fleet = [w_placed, w_mixed, w_sub]

    pd_model = _pd_model()
    placed = new_model_instance(
        10, "pd-prefill-0", pd_model.id, worker_id=w_placed.id, gpu_indexes=[0]
    )
    placed.role = "prefill"
    placed.group_id = "g1"
    scaling = new_model_instance(11, "pd-prefill-1", pd_model.id)
    scaling.role = "prefill"
    scaling.group_id = "g1"

    def _make_candidate(selected_workers):
        narrowed = next(w for w in selected_workers if w.id == 2)
        if case == "in_band_narrowed_restores_full_worker":
            assert [g.index for g in narrowed.status.gpu_devices] == [1]
            return SimpleNamespace(
                worker=narrowed,
                gpu_type="cuda",
                gpu_indexes=[1],
                computed_resource_claim=ComputedResourceClaim(vram={1: 40 * 1024**3}),
                subordinate_workers=None,
                overcommit=False,
            )
        if case == "out_of_band_primary_rejected":
            return SimpleNamespace(
                worker=narrowed,
                gpu_type="cuda",
                gpu_indexes=[1],
                computed_resource_claim=ComputedResourceClaim(vram={1: 40 * 1024**3}),
                subordinate_workers=None,
                overcommit=False,
            )
        return SimpleNamespace(
            worker=narrowed,
            gpu_type="cuda",
            gpu_indexes=[0],
            computed_resource_claim=ComputedResourceClaim(vram={0: 60 * 1024**3}),
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=3,
                    gpu_type="cuda",
                    gpu_indexes=[1],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={1: 40 * 1024**3}
                    ),
                )
            ],
            overcommit=False,
        )

    class _FilterChain:
        def __init__(self, filters):
            pass

        async def filter(self, workers):
            return workers, []

    class _Selector:
        def __init__(self, *args, **kwargs):
            pass

        async def select_candidates(self, workers):
            return [_make_candidate(workers)]

        def get_messages(self):
            return []

    class _ScoreChain:
        def __init__(self, scorers):
            pass

        async def score(self, candidates):
            return candidates

    with (
        patch.multiple(
            scheduler,
            load_resource_view=AsyncMock(
                side_effect=lambda session, instances, **kwargs: ResourceView(instances)
            ),
            WorkerFilterChain=_FilterChain,
            VLLMResourceFitSelector=_Selector,
            CandidateScoreChain=_ScoreChain,
            pick_highest_score_candidate=lambda cs: cs[0] if cs else None,
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            AsyncMock(side_effect=lambda _s, _m, _r, cs, *_a, **_kw: (cs, [])),
        ),
    ):
        candidate, messages = await scheduler.find_candidate(
            None,
            SimpleNamespace(cache_dir=None),
            pd_model,
            fleet,
            [placed, scaling],
            role="prefill",
            exclude_instance_id=scaling.id,
            group_id="g1",
        )

    if expected_worker_id is None:
        assert candidate is None
        assert any("GPU memory size band" in msg for msg in messages)
    else:
        assert candidate is not None
        assert candidate.worker is w_mixed
        assert [g.index for g in candidate.worker.status.gpu_devices] == [0, 1]


@pytest.mark.asyncio
async def test_pd_role_scale_out_disambiguates_overlapping_gpu_indexes_by_gpu_type(
    harness,
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _vendor_gpu(index, gpu_type, size_gib):
        return GPUDeviceStatus(
            index=index,
            name="GPU",
            type=gpu_type,
            vendor="NVIDIA" if gpu_type == "cuda" else "AMD",
            memory=MemoryInfo(total=size_gib * 1024**3),
        )

    def _vendor_worker(worker_id, *gpus):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(gpu_devices=list(gpus))
        return w

    w_mixed_vendor = _vendor_worker(
        1, _vendor_gpu(0, "cuda", 48), _vendor_gpu(0, "rocm", 80)
    )
    w_cuda_48 = _vendor_worker(2, _vendor_gpu(0, "cuda", 48))
    w_rocm_80 = _vendor_worker(3, _vendor_gpu(0, "rocm", 80))
    fleet = [w_mixed_vendor, w_cuda_48, w_rocm_80]

    pd_model = _pd_model()
    placed = new_model_instance(
        10, "pd-prefill-0", pd_model.id, worker_id=w_mixed_vendor.id, gpu_indexes=[0]
    )
    placed.gpu_type = "cuda"
    placed.role = "prefill"
    placed.group_id = "g1"
    scaling = new_model_instance(11, "pd-prefill-1", pd_model.id)
    scaling.role = "prefill"
    scaling.group_id = "g1"

    harness.selectors["VLLMResourceFitSelector"].seen.clear()
    _, messages = await scheduler.find_candidate(
        None,
        SimpleNamespace(cache_dir=None),
        pd_model,
        fleet,
        [placed, scaling],
        role="prefill",
        exclude_instance_id=scaling.id,
        group_id="g1",
    )

    seen_workers = harness.selectors["VLLMResourceFitSelector"].seen[-1].workers
    assert [w.id for w in seen_workers] == [1, 2]
    narrowed_w1 = seen_workers[0]
    assert [(g.type, g.index) for g in narrowed_w1.status.gpu_devices] == [("cuda", 0)]
    assert any("GPU memory size" in msg for msg in messages)

    placed_bands = scheduler._pd_role_placed_gpu_memory_bands(
        pd_model, "prefill", "g1", False, fleet, [placed, scaling]
    )
    assert placed_bands == [(48 * 1024**3, 48 * 1024**3)]

    rocm_candidate = SimpleNamespace(
        worker=w_mixed_vendor,
        gpu_type="rocm",
        gpu_indexes=[0],
        subordinate_workers=None,
    )
    cuda_candidate = SimpleNamespace(
        worker=w_mixed_vendor,
        gpu_type="cuda",
        gpu_indexes=[0],
        subordinate_workers=None,
    )
    kept, post_msgs = scheduler._filter_candidates_by_gpu_memory_bands(
        [rocm_candidate, cuda_candidate], placed_bands, fleet, "prefill"
    )
    assert kept == [cuda_candidate]
    assert post_msgs == []


@pytest.mark.asyncio
async def test_pd_role_scale_out_defers_band_for_unresolved_mixed_card_vgpu_sibling(
    harness,
):
    from gpustack.schemas.models import GPUTypeSelector
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStatus

    def _cuda_gpu(index, size_gib):
        return GPUDeviceStatus(
            index=index,
            name="GPU",
            type="cuda",
            vendor="NVIDIA",
            memory=MemoryInfo(total=size_gib * 1024**3),
        )

    def _sized_worker(worker_id, *gpus):
        w = _worker()
        w.id = worker_id
        w.name = f"worker-{worker_id}"
        w.status = WorkerStatus(gpu_devices=list(gpus))
        return w

    w_mixed = _sized_worker(1, _cuda_gpu(0, 48), _cuda_gpu(1, 80))
    w_48g = _sized_worker(2, _cuda_gpu(0, 48))
    w_80g = _sized_worker(3, _cuda_gpu(0, 80))
    fleet = [w_mixed, w_48g, w_80g]

    pd_model = _model(
        roles=[
            RoleSpec(
                name="prefill",
                replicas=2,
                gpu_type_selector=GPUTypeSelector(type="l40s-48g"),
            ),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )

    placed_unresolved = new_model_instance(
        10, "pd-prefill-0", pd_model.id, worker_id=w_mixed.id, gpu_indexes=None
    )
    placed_unresolved.gpu_type = "cuda"
    placed_unresolved.role = "prefill"
    placed_unresolved.group_id = "g1"
    scaling = new_model_instance(11, "pd-prefill-1", pd_model.id)
    scaling.role = "prefill"
    scaling.group_id = "g1"

    assert (
        scheduler._pd_role_placed_gpu_memory_bands(
            pd_model, "prefill", "g1", False, fleet, [placed_unresolved, scaling]
        )
        == []
    )
    kept_workers, bands, msgs = scheduler._filter_pd_role_gpu_memory_homogeneity(
        pd_model, "prefill", "g1", False, fleet, fleet, [placed_unresolved, scaling]
    )
    assert kept_workers == fleet
    assert bands == []
    assert msgs == []

    harness.selectors["VGPUResourceFitSelector"].seen.clear()
    with patch.object(
        scheduler,
        "InstanceTypeWholeCardSelector",
        harness.selectors["VGPUResourceFitSelector"],
    ):
        _, messages = await scheduler.find_candidate(
            None,
            SimpleNamespace(cache_dir=None),
            pd_model,
            fleet,
            [placed_unresolved, scaling],
            role="prefill",
            exclude_instance_id=scaling.id,
            group_id="g1",
        )
    assert [
        w.id for w in harness.selectors["VGPUResourceFitSelector"].seen[-1].workers
    ] == [1, 2, 3]
    assert not any("GPU memory size" in msg for msg in messages)

    placed_resolved = placed_unresolved.model_copy(
        deep=True, update={"gpu_indexes": [0]}
    )
    placed_homogeneous = new_model_instance(
        12, "pd-prefill-2", pd_model.id, worker_id=w_48g.id, gpu_indexes=None
    )
    placed_homogeneous.gpu_type = "cuda"
    placed_homogeneous.role = "prefill"
    placed_homogeneous.group_id = "g1"

    expected_band = [(48 * 1024**3, 48 * 1024**3)]
    for sibling in (placed_resolved, placed_homogeneous):
        assert (
            scheduler._pd_role_placed_gpu_memory_bands(
                pd_model, "prefill", "g1", False, fleet, [sibling, scaling]
            )
            == expected_band
        )
        filtered, filtered_bands, filtered_msgs = (
            scheduler._filter_pd_role_gpu_memory_homogeneity(
                pd_model, "prefill", "g1", False, fleet, fleet, [sibling, scaling]
            )
        )
        assert [w.id for w in filtered] == [1, 2]
        assert filtered_bands == expected_band
        assert any("Matched 2 of 3 workers" in m for m in filtered_msgs)

    cand_48 = SimpleNamespace(
        worker=w_mixed,
        gpu_type="cuda",
        gpu_indexes=None,
        eligible_gpu_indexes_by_worker={1: [0]},
        subordinate_workers=None,
    )
    cand_80 = SimpleNamespace(
        worker=w_mixed,
        gpu_type="cuda",
        gpu_indexes=None,
        eligible_gpu_indexes_by_worker={1: [1]},
        subordinate_workers=None,
    )
    kept_cands, post_msgs = scheduler._filter_candidates_by_gpu_memory_bands(
        [cand_48, cand_80], expected_band, fleet, "prefill"
    )
    assert kept_cands == [cand_48]
    assert post_msgs == []


async def _place_with_backend(session, model, role=None):
    return await scheduler.find_candidate(
        session,
        SimpleNamespace(cache_dir=None),
        model,
        [_worker()],
        [],
        role=role,
        backend_families={},
        families_by_owner={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,command,parameters,fraction,context",
    [
        (None, None, [], "0.62", "4096"),
        ("v1", None, ["--mem_fraction_static 0.71"], "0.71", "4096"),
        ("v1", "serve {{model_path}}", [], "0.55", None),
    ],
)
async def test_sglang_inherited_memory_flags_are_selector_only(
    harness, version, command, parameters, fraction, context
):
    from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict

    model = _model(
        backend=BackendEnum.SGLANG,
        backend_version=version,
        run_command=command,
        backend_parameters=parameters,
        env={"OPTIONS": "--mem_fraction_static 0.62"},
    )
    definition = InferenceBackend(
        backend_name="SGLang",
        default_version="v1",
        version_configs=VersionConfigDict(
            root={
                "v1": {
                    "entrypoint": "sglang --mem-fraction-static=0.55",
                    "run_command": "serve {{model_path}} {{OPTIONS}} --context-length=4096",
                }
            }
        ),
    )
    with patch(
        "gpustack.scheduler.evaluator.load_backend_definition", return_value=definition
    ):
        await _place_with_backend(SimpleNamespace(exec=AsyncMock()), model)
    _, selector = _selected(harness)
    flags = selector.model.backend_parameters
    assert (
        find_last_parameter(flags, ["mem-fraction-static", "mem_fraction_static"])
        == fraction
    )
    assert find_last_parameter(flags, ["context-length"]) == context
    assert model.backend_parameters == parameters


@pytest.mark.asyncio
@pytest.mark.parametrize("frozen", [True, False])
async def test_sglang_group_and_placement_use_the_same_entrypoint(harness, frozen):
    from gpustack.scheduler.group_capacity import GroupCapacity

    model = _model(
        backend=BackendEnum.SGLANG,
        roles=[RoleSpec(name="decode", backend_parameters=["--kv-cache-dtype=fp8"])],
    )
    session = SimpleNamespace(exec=AsyncMock())
    if frozen:
        model._frozen_pd_mode = PDModeEnum.CUSTOM
        model._frozen_pd_entrypoints = {
            "decode": ["serve", "--mem_fraction_static", "0.6"]
        }
    capacity = GroupCapacity(
        SimpleNamespace(),
        model,
        [],
        [],
        session=session,
        resource_view=ResourceView([]),
    )
    definition = SimpleNamespace(default_entrypoint="serve --mem-fraction-static=0.7")
    with patch(
        "gpustack.scheduler.evaluator.load_backend_definition", return_value=definition
    ) as load:
        await capacity._eligible_for("decode")
        await _place_with_backend(session, model, role="decode")
        if frozen:
            load.assert_not_awaited()
    _, selector = _selected(harness)
    flags = selector.model.backend_parameters
    assert capacity._projected["decode"].model.backend_parameters == flags
    assert find_last_parameter(flags, ["disaggregation-mode"]) == "decode"
    assert find_last_parameter(flags, ["kv-cache-dtype"]) == "fp8"
    assert find_last_parameter(
        flags, ["mem-fraction-static", "mem_fraction_static"]
    ) == ("0.6" if frozen else "0.7")


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [None, "NaN", "1e999", "1e308", "-0.5"])
async def test_sglang_invalid_fraction_refuses_automatic_reservation(harness, fraction):
    from gpustack.policies.candidate_selectors import SGLangResourceFitSelector

    model = _model(
        backend=BackendEnum.SGLANG,
        env={"FRACTION": fraction} if fraction is not None else {},
    )
    definition = SimpleNamespace(
        default_entrypoint="serve --mem-fraction-static={{FRACTION}}"
    )
    with (
        patch(
            "gpustack.scheduler.evaluator.load_backend_definition",
            return_value=definition,
        ),
        patch.object(scheduler, "SGLangResourceFitSelector", SGLangResourceFitSelector),
    ):
        candidate, messages = await _place_with_backend(
            SimpleNamespace(exec=AsyncMock()), model
        )
    assert candidate is None
    assert "--mem-fraction-static must resolve to a number" in messages[0]
