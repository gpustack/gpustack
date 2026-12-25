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
from gpustack.policies.utils import estimate_model_vram, reuse_model_weight_sizes
from gpustack.schemas.model_sets import DraftModel, ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    GPUSelector,
    Model,
    ROUTER_DEFAULT_MEMORY,
    SpeculativeConfig,
)
from tests.fixtures.workers.fixtures import (
    linux_ascend_1_910b_64gx8,
    linux_nvidia_1_4090_24gx1,
)
from tests.utils.mock import mock_async_session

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
@pytest.mark.parametrize(
    "backend,family,algorithm,parameter",
    [
        ("vLLM", None, None, "--gpu-memory-utilization=0.9"),
        ("my-engine", BackendEnum.VLLM, "eagle3", "--gpu-memory-utilization=0.9"),
        ("SGLang", None, "eagle3", "--mem-fraction-static=0.9"),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
async def test_draft_weights_affect_single_gpu_admission(
    config, engine_metadata, backend, family, algorithm, parameter, enabled
):
    from gpustack.scheduler.scheduler import build_candidate_selector

    worker = linux_nvidia_1_4090_24gx1()
    model = deployment(
        backend,
        backend_parameters=[parameter],
        speculative_config=SpeculativeConfig(
            enabled=enabled, algorithm=algorithm, draft_model="draft"
        ),
    )
    draft = DraftModel(
        name="draft",
        algorithm="eagle3",
        source="model_scope",
        model_scope_model_id="test/draft",
    )
    sizes = {model.model_source_key: 14 * GIB, draft.model_source_key: 6 * GIB}
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([]), backend_family=family
    )
    with (
        patch(
            "gpustack.policies.utils.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.utils.model_source.get_catalog_draft_models", return_value=[draft]
        ) as catalog,
        patch(
            "gpustack.policies.utils.get_model_weight_size",
            side_effect=lambda source, token: sizes[source.model_source_key],
        ),
    ):
        candidates = await selector.select_candidates([worker])

    # The base model needs 18.8 GiB. The draft brings the minimum to 26 GiB.
    if enabled:
        assert not candidates
        assert "26.0 GiB" in selector.get_messages()[0]
    else:
        assert candidates[0].estimated_vram_claim == int(18.8 * GIB)
    assert catalog.await_count == int(enabled)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,params,config",
    [
        ("vLLM", ['--speculative-config={"model":"org/draft"}'], None),
        ("vLLM", ['--speculative-config={"model":"org/draft","method":null}'], None),
        (
            "vLLM",
            ["--speculative_config.model", "org/draft"],
            SpeculativeConfig(enabled=False, draft_model="org/disabled"),
        ),
        (
            "vLLM",
            [
                "--speculative-config.model=org/draft",
                '--speculative-config={"model":"org/ignored"}',
            ],
            None,
        ),
        (
            "SGLang",
            [
                "--speculative-algorithm=EAGLE3",
                "--speculative-draft-model=org/ignored",
                "--speculative-draft-model-path=org/draft",
            ],
            None,
        ),
        (
            "SGLang",
            ["--speculative-draft-model", "org/draft"],
            SpeculativeConfig(enabled=True, algorithm="eagle3"),
        ),
    ],
)
async def test_backend_parameters_can_supply_the_draft(backend, params, config):
    model = deployment(backend, backend_parameters=params, speculative_config=config)
    sizes = {model.model_source_key: 14 * GIB, "org/draft": 6 * GIB}
    async with mock_async_session() as session:
        with (
            patch("gpustack.utils.model_source.get_catalog_draft_models") as catalog,
            patch(
                "gpustack.policies.utils.get_model_weight_size",
                side_effect=lambda source, token: sizes[source.model_source_key],
            ),
        ):
            assert await estimate_model_vram(model, session=session) == 26 * GIB
    catalog.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "algorithm,params,uses_draft",
    [
        ("eagle3", ['--speculative-config={"method":"mtp","model":null}'], False),
        ("eagle3", ["--speculative-config.model=null"], False),
        ("eagle3", ['--speculative-config={"num_speculative_tokens":4}'], True),
        ("ngram", [], False),
        ("eagle3", ["--speculative-config.method=ngram"], False),
        ("ngram", ['--speculative-config={"method":"eagle3"}'], True),
        ("ngram", ["--speculative-config.method=null"], True),
    ],
)
async def test_vllm_effective_draft_and_method(algorithm, params, uses_draft):
    model = deployment(
        "vLLM",
        env={"VLLM_USE_MODELSCOPE": "1"},
        backend_parameters=params,
        speculative_config=SpeculativeConfig(
            enabled=True, algorithm=algorithm, draft_model="org/draft"
        ),
    )
    async with mock_async_session() as session:
        with (
            patch(
                "gpustack.utils.model_source.get_catalog_draft_models", return_value=[]
            ) as catalog,
            patch(
                "gpustack.policies.utils.get_model_weight_size", return_value=10 * GIB
            ) as weights,
        ):
            claim = await estimate_model_vram(model, session=session)
    assert claim == (26 if uses_draft else 14) * GIB
    assert weights.call_count == (2 if uses_draft else 1)
    if uses_draft:
        assert weights.call_args.args[0].source == model.source
    assert catalog.await_count == int(uses_draft)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family,env,base,expected",
    [
        ("vLLM", {"VLLM_USE_MODELSCOPE": " True "}, "huggingface", "model_scope"),
        ("vLLM", {"VLLM_USE_MODELSCOPE": "yes"}, "model_scope", "huggingface"),
        ("vLLM", {}, "model_scope", "huggingface"),
        ("SGLang", {"SGLANG_USE_MODELSCOPE": "yes"}, "huggingface", "model_scope"),
        ("SGLang", {"VLLM_USE_MODELSCOPE": "1"}, "model_scope", "huggingface"),
    ],
)
async def test_parameter_draft_uses_engine_hub(family, env, base, expected):
    model = Model(
        name="base",
        source=base,
        model_scope_model_id="org/base" if base == "model_scope" else None,
        huggingface_repo_id="org/base" if base == "huggingface" else None,
        backend=family,
        env=env,
        backend_parameters=(
            ["--speculative-config.model=org/draft"]
            if family == "vLLM"
            else [
                "--speculative-algorithm=EAGLE3",
                "--speculative-draft-model=org/draft",
            ]
        ),
    )
    async with mock_async_session() as session:
        with patch(
            "gpustack.policies.utils.get_model_weight_size", return_value=10 * GIB
        ) as weights:
            assert await estimate_model_vram(model, session=session) == 26 * GIB
    draft = weights.call_args.args[0]
    assert draft.model_source_key == "org/draft"
    assert draft.source == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env,frozen,expected",
    [
        ({}, False, "model_scope"),
        ({"VLLM_USE_MODELSCOPE": "false"}, False, "huggingface"),
        ({}, True, "huggingface"),
    ],
)
async def test_parameter_draft_respects_backend_version_defaults(env, frozen, expected):
    model = deployment(
        "my-engine",
        env,
        backend_version="release",
        backend_parameters=["--speculative-config.model=org/draft"],
    )
    if frozen:
        model._frozen_pd_mode = "pd"
    definition = SimpleNamespace(
        resolve_target_version=lambda version: {"release": "v1"}[version],
        get_backend_env=lambda version: {"v1": {"VLLM_USE_MODELSCOPE": "1"}}[version],
    )
    async with mock_async_session() as session:
        with (
            patch(
                "gpustack.utils.model_source.load_backend_definition",
                new=AsyncMock(return_value=definition),
            ) as load,
            patch(
                "gpustack.policies.utils.get_model_weight_size", return_value=10 * GIB
            ) as weights,
        ):
            claim = await estimate_model_vram(
                model, session=session, backend_family=BackendEnum.VLLM
            )
    assert claim == 26 * GIB
    assert weights.call_args.args[0].source == expected
    assert load.await_count == int(not env and not frozen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,algorithm,draft,params",
    [
        ("vLLM", "mtp", None, None),
        ("vLLM", "ngram", None, []),
        (
            "vLLM",
            None,
            None,
            ['--speculative-config={"method":"ngram","model":"org/ignored"}'],
        ),
        ("vLLM", None, None, ["--speculative-config.model=[ngram]"]),
        ("vLLM", "eagle3", "org/ignored", ["--speculative-config.method=ngram_gpu"]),
        ("SGLang", None, "org/draft", None),
        ("Custom", "eagle3", "org/draft", None),
        (
            "vLLM",
            None,
            None,
            [
                '--speculative-config={"model":"org/ignored"}',
                '--speculative-config={"method":"mtp"}',
            ],
        ),
        (
            "vLLM",
            None,
            None,
            [
                '--speculative-config={"model":"org/ignored"}',
                "--speculative-config.method=ngram",
            ],
        ),
        ("SGLang", None, None, ["--speculative-draft-model=org/ignored"]),
        ("SGLang", "ngram", None, ["--speculative-draft-model=org/ignored"]),
        ("SGLang", None, "org/ignored", ["--speculative-algorithm=EAGLE3"]),
        ("Custom", None, None, ["--speculative-config.model=org/ignored"]),
    ],
)
async def test_no_draft_lookup_when_engine_does_not_load_one(
    backend, algorithm, draft, params
):
    model = deployment(
        backend,
        backend_parameters=params,
        speculative_config=(
            SpeculativeConfig(enabled=True, algorithm=algorithm, draft_model=draft)
            if algorithm or draft
            else None
        ),
    )
    with (
        patch("gpustack.policies.utils.async_session") as session,
        patch("gpustack.policies.utils.get_model_weight_size", return_value=10 * GIB),
    ):
        assert await estimate_model_vram(model) == 14 * GIB
    session.assert_not_called()


@pytest.mark.asyncio
async def test_unsaved_spec_reuses_weights_by_source_and_honors_vram_override():
    spec = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/base",
        speculative_config=SpeculativeConfig(enabled=True, draft_model="org/small"),
    )
    sizes = {"org/base": 10 * GIB, "org/small": GIB, "org/large": 6 * GIB}
    async with mock_async_session() as session:
        with (
            patch(
                "gpustack.utils.model_source.get_catalog_draft_models", return_value=[]
            ),
            patch(
                "gpustack.policies.utils.get_model_weight_size",
                side_effect=lambda source, token: sizes[source.model_source_key],
            ) as weights,
            reuse_model_weight_sizes({}),
        ):
            for draft in ("org/small", "org/large", "org/small"):
                spec.speculative_config.draft_model = draft
                claim = await estimate_model_vram(
                    spec, session=session, offloaded_weights=GIB
                )
                assert claim == int((9 * GIB + sizes[draft]) * 1.2) + 2 * GIB
            assert weights.call_count == 3

            spec.env = {"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * GIB)}
            spec.speculative_config.draft_model = "org/other"
            assert await estimate_model_vram(spec, session=session) == 4 * GIB
            assert weights.call_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,params",
    [
        ("vLLM", []),
        ("vLLM", ['--speculative-config={"model":"/models/draft"}']),
        ("vLLM", ["--speculative-config.model", "/models/draft"]),
        (
            "SGLang",
            [
                "--speculative-draft-model=org/other",
                "--speculative-draft-model-path=/models/draft",
            ],
        ),
    ],
)
async def test_local_draft_uses_effective_path_on_candidate_worker(backend, params):
    model = deployment(
        backend,
        backend_parameters=params,
        speculative_config=SpeculativeConfig(
            enabled=True,
            algorithm="eagle3",
            draft_model="org/large" if params else "/models/draft",
        ),
    )
    workers = [linux_nvidia_1_4090_24gx1()]
    async with mock_async_session() as session:
        with (
            reuse_model_weight_sizes({}),
            patch(
                "gpustack.utils.model_source.get_catalog_draft_models", return_value=[]
            ) as catalog,
            patch(
                "gpustack.policies.utils.ModelFileService.get_by_source_index",
                return_value=[SimpleNamespace(id=1, state="ready", size=5 * GIB)],
            ),
            patch(
                "gpustack.policies.utils.get_model_weight_size", return_value=9 * GIB
            ),
            patch(
                "gpustack.policies.utils.WorkerFilesystemClient.get_model_weight_size",
                return_value=GIB,
            ) as local,
        ):
            for _ in range(2):
                claim = await estimate_model_vram(
                    model, workers=workers, session=session
                )
                assert claim == 14 * GIB
    assert catalog.called == (not params)
    local.assert_awaited_once_with(workers[0], "/models/draft")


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
    "mandate,preference,allowed",
    [
        (None, "warn", False),
        ("warn", "strict", False),
        ("strict", "warn", True),
        (None, None, True),
    ],
)
async def test_manual_overcommit_without_selector_warnings(
    config, monkeypatch, engine_metadata, mandate, preference, allowed
):
    from gpustack.scheduler.scheduler import find_candidate
    from gpustack.policies.worker_filters.backend_framework_filter import (
        BackendFrameworkFilter,
    )

    monkeypatch.setattr(config, "scheduler_validation", mandate)
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    worker = linux_nvidia_1_4090_24gx1()
    monkeypatch.setattr(
        BackendFrameworkFilter, "filter", AsyncMock(return_value=([worker], []))
    )
    model = deployment(
        BackendEnum.VLLM,
        {"GPUSTACK_MODEL_VRAM_CLAIM": str(40 * GIB)},
        scheduler_validation=preference,
        gpu_selector=GPUSelector(gpu_ids=[f"{worker.name}:cuda:0"], gpus_per_replica=1),
    )
    candidate, messages = await find_candidate(
        None,
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    if allowed:
        assert candidate and candidate.overcommit and not candidate.validation_warnings
    else:
        assert candidate is None
        assert "overcommit" in " ".join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [BackendEnum.VLLM, BackendEnum.SGLANG])
@pytest.mark.parametrize(
    "mode,width,params,expect_tp_error",
    [
        ("warn", 3, [], False),
        ("warn", None, ["--tp=3"], False),
        ("strict", 3, [], True),
        ("warn", None, [], True),
    ],
)
async def test_multi_gpu_shortage_reports_only_blocking_tp_errors(
    config, engine_metadata, backend, mode, width, params, expect_tp_error
):
    from gpustack.scheduler.scheduler import build_candidate_selector
    from tests.fixtures.workers.fixtures import linux_nvidia_4_4080_16gx4

    worker = linux_nvidia_4_4080_16gx4()
    worker.status.gpu_devices = worker.status.gpu_devices[:3]
    model = deployment(
        backend,
        {"GPUSTACK_MODEL_VRAM_CLAIM": str(80 * GIB)},
        scheduler_validation=mode,
        backend_parameters=params,
        gpu_selector=(
            GPUSelector(label_selector={"pool": "test"}, gpus_per_replica=width)
            if width
            else None
        ),
    )
    selector = build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    assert not await selector.select_candidates([worker])
    messages = " ".join(selector.get_messages())
    assert ("divisible" in messages) is expect_tp_error
    if not expect_tp_error:
        assert "The largest available worker has" in messages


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
