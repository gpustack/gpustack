from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector import (
    AscendMindIEResourceFitSelector,
)
from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas.models import (
    BackendEnum,
    GPUSelector,
    Model,
    ROUTER_DEFAULT_MEMORY,
)
from tests.fixtures.workers.fixtures import (
    linux_ascend_1_910b_64gx8,
    linux_nvidia_1_4090_24gx1,
)

GIB = 1024**3


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['huggingface', 'model_scope'])
async def test_unsaved_spec_counts_remote_lora_weights(source):
    from gpustack.policies.utils import estimate_lora_weights_bytes
    from gpustack.schemas.model_sets import ModelSpec
    from gpustack.schemas.models import LoraListEntry

    model = ModelSpec(
        source='huggingface',
        huggingface_repo_id='test/base',
        lora_list=[
            LoraListEntry(
                lora_name='adapter', lora_repo_name='test/adapter', source=source
            )
        ],
    )
    with patch(
        'gpustack.policies.utils.get_model_weight_size', return_value=GIB
    ) as get_weights:
        assert await estimate_lora_weights_bytes(model, None, [], None) == GIB

    get_weights.assert_called_once()
    adapter = get_weights.call_args.args[0]
    assert adapter.source == source
    assert (
        adapter.huggingface_repo_id
        if source == 'huggingface'
        else adapter.model_scope_model_id
    ) == 'test/adapter'


def deployment(backend, env=None, **kwargs):
    return Model(
        name="resource-overrides",
        source="huggingface",
        huggingface_repo_id="test/resource-overrides",
        backend=backend,
        categories=["llm"],
        env=env or {},
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection", ["auto", "manual", "manual_replicas", "cpu_fallback"]
)
@pytest.mark.parametrize(
    "ram", [None, "0", str(8 * GIB), str(128 * GIB), "invalid", "-1"]
)
@pytest.mark.parametrize("vram", [None, 20 * GIB])
async def test_custom_ram_override_controls_admission(config, selection, ram, vram):
    worker = linux_nvidia_1_4090_24gx1()
    worker.status.memory.total = 64 * GIB
    worker.system_reserved.ram = 0
    if selection == "cpu_fallback":
        worker.status.gpu_devices = []
    env = {} if vram is None else {"GPUSTACK_MODEL_VRAM_CLAIM": str(vram)}
    if ram is not None:
        env["GPUSTACK_MODEL_RAM_CLAIM"] = ram
    manual = selection.startswith("manual")
    m = deployment(
        BackendEnum.CUSTOM,
        env,
        replicas=2 if selection == "manual_replicas" else 1,
        cpu_offloading=selection == "cpu_fallback",
        gpu_selector=(
            GPUSelector(gpu_ids=[f"{worker.name}:cuda:0"], gpus_per_replica=1)
            if manual
            else None
        ),
    )
    selector = CustomBackendResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    with patch(
        "gpustack.policies.utils.get_model_weight_size", return_value=10 * GIB
    ) as get_weights:
        candidates = await selector.select_candidates([worker])
    assert get_weights.call_count == (1 if vram is None else 0)
    expected_ram = int(ram) if ram in ("0", str(8 * GIB), str(128 * GIB)) else 2 * GIB
    assert selector.get_resource_claim().ram == expected_ram
    assert selector.get_resource_claim().vram == (14 * GIB if vram is None else vram)
    shortage = expected_ram > 64 * GIB
    assert bool(candidates) == (not shortage or selection == "manual")
    if candidates:
        assert all(c.computed_resource_claim.ram == expected_ram for c in candidates)
        assert all(bool(c.overcommit) == shortage for c in candidates)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role_ram,env_ram,expected",
    [
        (None, None, ROUTER_DEFAULT_MEMORY),
        (None, "invalid", ROUTER_DEFAULT_MEMORY),
        (None, "-1", ROUTER_DEFAULT_MEMORY),
        (None, "0", 0),
        (None, str(8 * GIB), 8 * GIB),
        (None, str(128 * GIB), 128 * GIB),
        (4 * GIB, str(128 * GIB), 4 * GIB),
        (128 * GIB, "0", 128 * GIB),
        (0, str(128 * GIB), 0),
    ],
)
async def test_custom_cpu_only_role_resources_take_priority(
    config, role_ram, env_ram, expected
):
    worker = linux_nvidia_1_4090_24gx1()
    worker.status.memory.total = 64 * GIB
    worker.system_reserved.ram = 0
    env = {} if env_ram is None else {"GPUSTACK_MODEL_RAM_CLAIM": env_ram}
    selector = CustomBackendResourceFitSelector(
        config,
        deployment(BackendEnum.CUSTOM, env),
        [],
        cpu_only=True,
        ram_claim=role_ram,
        resource_view=ResourceView([]),
    )
    with patch("gpustack.policies.utils.get_model_weight_size") as get_weights:
        candidates = await selector.select_candidates([worker])
    get_weights.assert_not_called()
    assert selector.get_resource_claim().ram == expected
    assert selector.get_resource_claim().vram == 0
    assert bool(candidates) == (expected <= 64 * GIB)
    if candidates:
        assert candidates[0].computed_resource_claim.ram == expected
        assert not candidates[0].gpu_indexes


@pytest.fixture
def engine_metadata():
    metadata = SimpleNamespace(
        architectures=["Qwen2ForCausalLM"],
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        hidden_size=1024,
        vocab_size=32768,
        max_position_embeddings=2048,
        torch_dtype="bfloat16",
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=metadata),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            return_value=10 * GIB,
        ),
    ):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize("ram", [None, "0", str(8 * GIB), "invalid", "-1"])
@pytest.mark.parametrize("vram", [None, str(6 * GIB), "0", "invalid", "-1"])
async def test_mindie_resource_overrides_are_independent(
    config, engine_metadata, ram, vram
):
    m = deployment(
        BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--cpu-mem-size=1", "--max-preempt-count=1"],
    )
    selector = AscendMindIEResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    await selector._init_model_parameters([])
    baseline = await selector._estimate_usage([])
    assert baseline.ram == GIB + GIB // 2
    m.env = {
        key: value
        for key, value in (
            ("GPUSTACK_MODEL_RAM_CLAIM", ram),
            ("GPUSTACK_MODEL_VRAM_CLAIM", vram),
        )
        if value is not None
    }
    claim = await selector._estimate_usage([])
    assert claim.ram == (int(ram) if ram in ("0", str(8 * GIB)) else baseline.ram)
    assert claim.vram == (6 * GIB if vram == str(6 * GIB) else baseline.vram)


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["auto", "manual", "manual_replicas"])
@pytest.mark.parametrize("ram", [8, 128])
async def test_mindie_ram_only_override_controls_admission(
    config, engine_metadata, selection, ram
):
    worker = linux_ascend_1_910b_64gx8(return_device=1)
    worker.status.memory.total = 64 * GIB
    worker.system_reserved.ram = 0
    m = deployment(
        BackendEnum.ASCEND_MINDIE,
        {"GPUSTACK_MODEL_RAM_CLAIM": str(ram * GIB)},
        replicas=2 if selection == "manual_replicas" else 1,
        gpu_selector=(
            GPUSelector(gpu_ids=[f"{worker.name}:cann:0"], gpus_per_replica=1)
            if selection.startswith("manual")
            else None
        ),
    )
    selector = AscendMindIEResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([worker])
    assert bool(candidates) == (ram <= 64 or selection == "manual")
    if candidates:
        assert candidates[0].computed_resource_claim.ram == ram * GIB
        assert bool(candidates[0].overcommit) == (ram > 64)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend", [BackendEnum.VLLM, BackendEnum.SGLANG, BackendEnum.ASCEND_MINDIE]
)
@pytest.mark.parametrize("width", [1, 4, 8])
async def test_automatic_selection_honors_replica_width(
    config, monkeypatch, engine_metadata, backend, width
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import linux_nvidia_4_4080_16gx4
    from tests.utils.model import new_model

    worker = (
        linux_ascend_1_910b_64gx8(return_device=4)
        if backend == BackendEnum.ASCEND_MINDIE
        else linux_nvidia_4_4080_16gx4()
    )
    model = new_model(
        1,
        "model",
        huggingface_repo_id="test/model",
        backend=backend,
        gpu_selector=GPUSelector(
            label_selector={"pool": "test"}, gpus_per_replica=width
        ),
    )
    monkeypatch.setattr("gpustack.policies.utils.get_model_weight_size", lambda *a: GIB)
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([worker])
    assert bool(candidates) == (width <= 4)
    assert all(len(c.gpu_indexes) == width for c in candidates)
    assert all(c.parallelism == {'tp': width, 'pp': 1, 'dp': 1} for c in candidates)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,params,weight,expected",
    [
        ("vLLM", [], 36, [2, 2]),
        ("vLLM", ["--distributed-executor-backend=mp"], 36, []),
        ("vLLM", ["--tp=2", "--pp=2", "--distributed-executor-backend=mp"], 36, [2, 2]),
        ("vLLM", ["--tp=2", "--dp=2"], 36, []),
        ("SGLang", ["--tp=4"], 1, [2, 2]),
        ("SGLang", ["--tp=2", "--pp-size=2"], 1, [2, 2]),
        ("SGLang", ["--tp=8"], 1, []),
    ],
)
async def test_multinode_placement_obeys_launch_topology(
    config, monkeypatch, engine_metadata, backend, params, weight, expected
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import linux_nvidia_2_4080_16gx2
    from tests.utils.model import new_model

    workers = [linux_nvidia_2_4080_16gx2(), linux_nvidia_2_4080_16gx2()]
    workers[1].id += 1
    workers[1].name += "-other"
    model = new_model(
        1,
        "model",
        huggingface_repo_id="test/model",
        backend=backend,
        backend_parameters=params,
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size", lambda *a: weight * GIB
    )
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates(workers)
    counts = [
        len(node.gpu_indexes)
        for c in candidates
        for node in [c, *(c.subordinate_workers or [])]
    ]
    assert counts == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["--pp=2", "--pcp=2"])
@pytest.mark.parametrize("parameters", [[], ["--tp=2"]])
async def test_implicit_vllm_mp_checks_command_dimensions_left_by_worker(
    config, monkeypatch, engine_metadata, command, parameters
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import linux_nvidia_2_4080_16gx2
    from tests.utils.model import make_model

    workers = [linux_nvidia_2_4080_16gx2(), linux_nvidia_2_4080_16gx2()]
    workers[1].id += 1
    workers[1].name += "-other"
    model = make_model(
        backend_version="0.18.0",
        run_command="{{model_path}} " + command,
        backend_parameters=[*parameters, "--distributed-executor-backend=mp"],
        gpu_ids=[f"{w.name}:cuda:{i}" for w in workers for i in range(2)],
        gpus_per_replica=None,
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size", lambda *a: 6 * GIB
    )
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    # MP adds DP=2 without replacing the command's PP or PCP.
    assert not await selector.select_candidates(workers)
    assert "Parallelism requires 8 GPUs" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("weight", [20, 45])
async def test_implicit_vllm_mp_checks_each_worker_derived_copy(
    config, monkeypatch, engine_metadata, manual, weight
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.utils.model import make_model

    workers = [linux_nvidia_1_4090_24gx1() for _ in range(4)]
    for index, worker in enumerate(workers, 1):
        worker.id = index
        worker.name = f"worker-{index}"
    model = make_model(
        backend_version="0.18.0",
        run_command="{{model_path}} --tp 2",
        backend_parameters=["--pp=2", "--distributed-executor-backend=mp"],
        gpu_ids=[f"{w.name}:cuda:0" for w in workers] if manual else None,
        gpus_per_replica=4,
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size", lambda *a: weight * GIB
    )
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates(workers)
    if weight == 45:
        assert not candidates
        assert "Each model copy needs" in " ".join(selector.get_messages())
    else:
        [candidate] = candidates
        assert candidate.parallelism == {"tp": 1, "pp": 2, "dp": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [BackendEnum.SGLANG, BackendEnum.VLLM])
@pytest.mark.parametrize("width", [-1, 0, 3])
async def test_manual_width_checks_implicit_tensor_parallelism(
    config, monkeypatch, engine_metadata, backend, width
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import linux_nvidia_4_4080_16gx4
    from tests.utils.model import new_model

    worker = linux_nvidia_4_4080_16gx4()
    model = new_model(
        1,
        "manual",
        huggingface_repo_id="test/model",
        backend=backend,
        gpu_selector=GPUSelector(
            gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(3)],
            gpus_per_replica=width,
        ),
    )
    monkeypatch.setattr("gpustack.policies.utils.get_model_weight_size", lambda *a: GIB)
    if width < 0:
        with pytest.raises(ValueError, match="gpus_per_replica must be positive"):
            build_candidate_selector(config, model, [], resource_view=ResourceView([]))
        return
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    assert not await selector.select_candidates([worker])
    assert "divisible" in " ".join(selector.get_messages())


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [BackendEnum.VLLM, BackendEnum.SGLANG])
@pytest.mark.parametrize("per_node", [2, 4, 8])
async def test_automatic_multi_worker_width_needs_distribution(
    config, monkeypatch, engine_metadata, backend, per_node
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import (
        linux_nvidia_22_H100_80gx8,
        linux_nvidia_23_H100_80gx8,
    )
    from tests.utils.model import new_model

    workers = [linux_nvidia_22_H100_80gx8(), linux_nvidia_23_H100_80gx8()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:per_node]
    monkeypatch.setattr("gpustack.policies.utils.get_model_weight_size", lambda *a: GIB)
    model = new_model(
        1,
        "distributed",
        huggingface_repo_id="test/model",
        backend=backend,
        gpu_selector=GPUSelector(
            label_selector={"pool": "test"}, gpus_per_replica=2 * per_node
        ),
    )
    for distributed in (False, True):
        model.distributed_inference_across_workers = distributed
        selector = build_candidate_selector(
            config, model, [], resource_view=ResourceView([])
        )
        candidates = await selector.select_candidates(workers)
        if not distributed:
            assert candidates == []
            continue
        (candidate,) = candidates
        (subordinate,) = candidate.subordinate_workers
        assert len(candidate.gpu_indexes) == len(subordinate.gpu_indexes) == per_node
        assert candidate.parallelism == {"tp": per_node, "pp": 2, "dp": 1}
