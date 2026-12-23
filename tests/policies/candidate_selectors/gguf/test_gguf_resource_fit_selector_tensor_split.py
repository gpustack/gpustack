import pytest
from unittest.mock import patch

from gpustack.policies.base import Allocatable
from gpustack.policies.candidate_selectors import GGUFResourceFitSelector
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler.calculator import (
    GPUOffloadEnum,
    Estimate,
    LayerMemoryEstimate,
    MemoryEstimate,
    ModelResourceClaim,
)
from gpustack.schemas.models import ComputedResourceClaim

from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_21_4090_24gx4_3060_12gx4,
)
from tests.utils.model import new_model, new_model_instance
from tests.utils.scheduler import compare_candidates

GiB = 1024 * 1024 * 1024

TOTAL_LAYERS = 81
RAM_CLAIM = 300 * 1024 * 1024
SINGLE_LAYER_VRAM = 2 * GiB
ZERO_LAYER_VRAM = 500 * 1024 * 1024

# The 4090 GPUs (indexes 0, 1, 2, 3, 7) of linux_nvidia_21_4090_24gx4_3060_12gx4
# hold 24 GiB each and the 3060 GPUs (indexes 4, 5, 6) hold 12 GiB. Another
# instance claims 12 GiB on GPU 2, so the first four GPUs by index are
# 0, 1, 2, 3 with GPU 2 down to 12 GiB: a positional split pairs weight 2
# with the weakened GPU, which a free-VRAM pairing would have avoided.


def _layer_memory(nonuma: int, handle_layers=None) -> LayerMemoryEstimate:
    return LayerMemoryEstimate(
        uma=nonuma,
        nonuma=nonuma,
        handleLayers=handle_layers,
    )


def _layer(i: int, full_offloaded: bool, vrams) -> MemoryEstimate:
    return MemoryEstimate(
        offloadLayers=i,
        fullOffloaded=full_offloaded,
        ram=_layer_memory(RAM_CLAIM),
        vrams=vrams,
    )


def _single_gpu_estimate(
    full_vram: int,
    layers: int = 0,
    layer_vram: int = 0,
) -> Estimate:
    """
    The estimate for a single GPU: full offload at the top, a one-layer
    entry for the single layer VRAM, and an optional partial level.
    """
    items = [
        _layer(0, False, [_layer_memory(ZERO_LAYER_VRAM, handle_layers=0)]),
        _layer(1, False, [_layer_memory(SINGLE_LAYER_VRAM, handle_layers=1)]),
    ]
    if layers:
        items.append(
            _layer(layers, False, [_layer_memory(layer_vram, handle_layers=layers)])
        )
    items.append(
        _layer(
            TOTAL_LAYERS,
            True,
            [_layer_memory(full_vram, handle_layers=TOTAL_LAYERS)],
        )
    )
    return Estimate(items=items, architecture="llama")


def _split_full_estimate(weights, total_vram: int) -> Estimate:
    """
    The estimate for a full offload across a split: per-GPU claims
    proportional to the split weights, like the estimator distributes them.
    """
    total = sum(weights)
    vrams = [_layer_memory(int(total_vram * (w / total))) for w in weights]
    return Estimate(
        items=[_layer(TOTAL_LAYERS, True, vrams)],
        architecture="llama",
    )


def _split_layered_estimate(weights, total_vram: int, layers: int) -> Estimate:
    """
    The estimate for a partial offload across a split: items indexed by the
    offload layer count, with per-GPU claims proportional to the split
    weights, as the estimator reports them step by step.
    """
    total = sum(weights)
    claims = [int(total_vram * (w / total)) for w in weights]
    items = []
    for i in range(layers + 1):
        vrams = [_layer_memory(int(claim * i / layers)) for claim in claims]
        items.append(_layer(i, False, vrams))
    return Estimate(items=items, architecture="llama")


def _rpc_estimate() -> Estimate:
    """
    The estimate the selector requests for one RPC server and one main GPU.
    Only its one-layer entry is consumed.
    """
    one = _layer(1, False, [_layer_memory(GiB, 1), _layer_memory(GiB, 1)])
    full = _layer(TOTAL_LAYERS, True, [_layer_memory(4 * GiB), _layer_memory(4 * GiB)])
    return Estimate(items=[one, full], architecture="llama")


def _claim_side_effect(single_gpu: Estimate, split):
    """
    Build the patch side effect for calculate_gguf_model_resource_claim.

    split maps the estimator's tensor split weights to an Estimate.
    """

    def calculate(model, offload=GPUOffloadEnum.Full, **kwargs) -> ModelResourceClaim:
        tensor_split = kwargs.get("tensor_split")
        if kwargs.get("rpc"):
            estimate = _rpc_estimate()
        elif tensor_split:
            estimate = split(tensor_split)
        else:
            estimate = single_gpu
        return ModelResourceClaim(model=model, resource_claim_estimate=estimate)

    return calculate


def _occupied_gpu_2_worker():
    """
    Worker 21 with another instance claiming 12 GiB on GPU 2, so the first
    four GPUs by index are 0, 1, 2, 3 with GPU 2 limited to 12 GiB.
    """
    worker = linux_nvidia_21_4090_24gx4_3060_12gx4()
    mis = [
        new_model_instance(
            id=261,
            name="occupied",
            model_id=99,
            worker_id=worker.id,
            gpu_indexes=[2],
            computed_resource_claim=ComputedResourceClaim(vram={2: 12 * GiB}),
        )
    ]
    return worker, mis


async def _select_candidates(workers, mis, claim, **model_kwargs):
    m = new_model(1, "test", 1, huggingface_repo_id="test/test", **model_kwargs)
    selector = GGUFResourceFitSelector(m, mis, resource_view=ResourceView(mis))
    with patch(
        'gpustack.policies.candidate_selectors.gguf_resource_fit_selector.calculate_gguf_model_resource_claim',
        side_effect=claim,
    ):
        candidates = await selector.select_candidates(workers)
    return selector, candidates


def _model_backend_parameters(tensor_split: str) -> dict:
    return {
        "backend_parameters": [f"--tensor-split={tensor_split}"],
        "cpu_offloading": False,
    }


def test_tensor_split_weights_parse_in_user_order():
    m = new_model(
        1,
        "test",
        1,
        huggingface_repo_id="test/test",
        backend_parameters=["--tensor-split=0.25,0.25,1,1"],
    )
    selector = GGUFResourceFitSelector(m, [], resource_view=ResourceView([]))
    assert selector._param_tensor_split_weights == [0.25, 0.25, 1.0, 1.0]


@pytest.mark.parametrize(
    'tensor_split',
    [
        # A value that does not parse as a float.
        '1,oops,2',
        # Non-finite values would reach the estimator as NaN and fail it.
        'nan,1',
        'inf,1',
        # A split without a positive weight has no proportions.
        '0,0',
        # A negative value describes no share of the model.
        '-1,2',
    ],
)
def test_tensor_split_unusable_weights_are_ignored(tensor_split):
    """
    A value that does not parse, or weights that cannot describe a split,
    disables the parameter entirely, so the model schedules normally
    instead of failing every scheduling pass.
    """
    m = new_model(
        1,
        "test",
        1,
        huggingface_repo_id="test/test",
        backend_parameters=[f"--tensor-split={tensor_split}"],
    )
    selector = GGUFResourceFitSelector(m, [], resource_view=ResourceView([]))
    assert selector._param_tensor_split is None
    assert selector._param_tensor_split_weights is None


def test_tensor_split_zero_weight_is_valid():
    """A zero weight leaves a device without a share, as llama.cpp does."""
    m = new_model(
        1,
        "test",
        1,
        huggingface_repo_id="test/test",
        backend_parameters=["--tensor-split=1,0"],
    )
    selector = GGUFResourceFitSelector(m, [], resource_view=ResourceView([]))
    assert selector._param_tensor_split_weights == [1.0, 0.0]


def test_generate_combinations_given_tensor_split_selects_gpus_by_index():
    m = new_model(
        1,
        "test",
        1,
        huggingface_repo_id="test/test",
        backend_parameters=["--tensor-split=3,2,1"],
    )
    selector = GGUFResourceFitSelector(m, [], resource_view=ResourceView([]))
    allocatable = Allocatable(
        ram=64 * GiB,
        vram={0: 16 * GiB, 1: 24 * GiB, 2: 8 * GiB, 3: 24 * GiB},
    )

    combinations = selector._generate_combinations_given_tensor_split(allocatable)

    assert combinations == [((0, 16 * GiB), (1, 24 * GiB), (2, 8 * GiB))]


@pytest.mark.asyncio
async def test_tensor_split_ratio_scale_equivalence(config):
    """
    Scaling every --tensor-split weight by the same positive factor keeps the
    scheduling decision: the ratios 10,11,11,12 and their byte-scaled
    equivalent select the same GPUs with the same claims. The GPUs are the
    first four by index, where llama.cpp applies the weights positionally.
    """
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 40 * GiB
    claim = _claim_side_effect(
        _single_gpu_estimate(full_vram),
        lambda weights: _split_full_estimate(weights, full_vram),
    )

    expected_candidates = [
        {
            "offload_layers": TOTAL_LAYERS,
            "worker_id": worker.id,
            "gpu_indexes": [0, 1, 2, 3],
            "vram": {
                0: 9761289309,
                1: 10737418240,
                2: 10737418240,
                3: 11713547170,
            },
            "ram": RAM_CLAIM,
            "tensor_split": None,
        }
    ]

    _, short = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("10,11,11,12"),
    )
    _, scaled = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("42949672960,47244640256,47244640256,51539607552"),
    )

    compare_candidates(short, expected_candidates)
    compare_candidates(scaled, expected_candidates)


@pytest.mark.asyncio
async def test_tensor_split_fractional_weights_schedule(config):
    """Fractional weights produce a scheduling decision instead of a crash."""
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 25 * GiB
    claim = _claim_side_effect(
        _single_gpu_estimate(full_vram),
        lambda weights: _split_full_estimate(weights, full_vram),
    )

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("0.25,0.25,1,1"),
    )

    expected_candidates = [
        {
            "offload_layers": TOTAL_LAYERS,
            "worker_id": worker.id,
            "gpu_indexes": [0, 1, 2, 3],
            "vram": {
                0: 2684354560,
                1: 2684354560,
                2: 10737418240,
                3: 10737418240,
            },
            "ram": RAM_CLAIM,
            "tensor_split": None,
        }
    ]
    compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_tensor_split_positional_mismatch_is_rejected(config):
    """
    A large weight whose positional GPU holds little free VRAM is rejected:
    llama.cpp would put the large share there and run out of memory, so the
    rejection matches the runtime. The GPUs' VRAM sum covers the model, so
    only the positional per-GPU check fails.
    """
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 40 * GiB
    claim = _claim_side_effect(
        _single_gpu_estimate(full_vram),
        lambda weights: _split_full_estimate(weights, full_vram),
    )

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("1,1,3,1"),
    )

    assert candidates == []


@pytest.mark.asyncio
async def test_tensor_split_impossible_config_is_rejected(config):
    """A split whose model cannot fit the GPUs is rejected with a verdict."""
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 120 * GiB
    claim = _claim_side_effect(
        _single_gpu_estimate(full_vram),
        lambda weights: _split_full_estimate(weights, full_vram),
    )

    selector, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("0.25,0.25,1,1"),
    )

    assert candidates == []
    assert any("VRAM" in message for message in selector.get_messages())


@pytest.mark.asyncio
async def test_tensor_split_estimated_once_for_full_offloading(config):
    """
    The tensor split yields the same combination for every gpu count, so
    the full offloading path consults the estimator once even when the
    split fails the capacity checks.
    """
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 40 * GiB
    received_splits = []

    def split(weights):
        received_splits.append(list(weights))
        return _split_full_estimate(weights, full_vram)

    claim = _claim_side_effect(_single_gpu_estimate(full_vram), split)

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("1,1,3,1"),
    )

    assert candidates == []
    # One call for the user weights; the refusal advice calls the estimator
    # with the worker's VRAM list instead, which carries no user weights.
    assert [w for w in received_splits if len(w) == 4] == [[1 / 3, 1 / 3, 1.0, 1 / 3]]


@pytest.mark.asyncio
async def test_tensor_split_estimated_once_for_partial_offloading(config):
    """
    The partial offloading path also consults the estimator once: the
    combination is the same for every gpu count, and repeating the count
    would only re-run the estimator and append the same candidate again.
    """
    worker, mis = _occupied_gpu_2_worker()
    # The single GPU full offload claim exceeds the split GPUs' total, so
    # the full offloading path stops at its precheck without consulting the
    # split estimator.
    received_splits = []

    def split(weights):
        received_splits.append(list(weights))
        return _split_layered_estimate(weights, 25 * GiB, 40)

    claim = _claim_side_effect(_single_gpu_estimate(120 * GiB), split)

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        backend_parameters=["--tensor-split=0.25,0.25,1,1"],
        cpu_offloading=True,
    )

    assert [w for w in received_splits if len(w) == 4] == [[0.25, 0.25, 1.0, 1.0]]
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1, 2, 3]
    assert candidates[0].computed_resource_claim.offload_layers == 40


@pytest.mark.parametrize(
    "backend_parameters",
    [
        ["--tensor-split=1,3,2"],
        ["--tensor-split 1/3/2"],
        ["-ts", "1/3,2"],
        ["--tensor-split", "1//3,2/"],
        ["--tensor-split 3,2,1 -ts 1,3,2"],
        ["-ts=3,2,1", "--tensor-split=1/3/2"],
        ["--tensor-split=3/2/1", "--tensor_split=1,3,2"],
    ],
)
@pytest.mark.asyncio
async def test_tensor_split_estimator_receives_user_order_weights(
    config, backend_parameters
):
    """
    The estimator receives the user's weights in the user's order, scaled by
    their largest value, so its per-GPU claims line up with the positional
    device mapping and no weight reaches a byte-sized magnitude.
    """
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 30 * GiB
    received_splits = []

    def split(weights):
        received_splits.append(list(weights))
        return _split_full_estimate(weights, full_vram)

    claim = _claim_side_effect(_single_gpu_estimate(full_vram), split)

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        backend_parameters=backend_parameters,
        cpu_offloading=False,
    )

    assert received_splits == [[1 / 3, 1.0, 2 / 3]]
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1, 2]


@pytest.mark.asyncio
async def test_tensor_split_mixed_magnitude_weights_scale_down(config):
    """
    Weights of a byte-sized magnitude reach the estimator scaled by their
    largest value, so the estimator command builder cannot mistake them for
    system-computed VRAM and rewrite their proportions.
    """
    worker, mis = _occupied_gpu_2_worker()
    full_vram = 20 * GiB
    received_splits = []

    def split(weights):
        received_splits.append(list(weights))
        return _split_full_estimate(weights, full_vram)

    claim = _claim_side_effect(_single_gpu_estimate(full_vram), split)

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        **_model_backend_parameters("1e9,1,1"),
    )

    assert received_splits == [[1.0, 1e-09, 1e-09]]
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1, 2]


@pytest.mark.asyncio
async def test_tensor_split_partial_offloading_with_gpu_layers(config):
    """
    Fractional weights with a pinned layer count schedule a partial offload
    across the first GPUs by index, with the positional per-GPU claims.
    """
    worker, mis = _occupied_gpu_2_worker()
    single = _single_gpu_estimate(
        120 * GiB,
        layers=40,
        layer_vram=60 * GiB,
    )
    claim = _claim_side_effect(
        single,
        lambda weights: _split_layered_estimate(weights, 25 * GiB, 40),
    )

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        backend_parameters=["--tensor-split=0.25,0.25,1,1", "--gpu-layers=40"],
        cpu_offloading=True,
    )

    expected_candidates = [
        {
            "offload_layers": 40,
            "worker_id": worker.id,
            "gpu_indexes": [0, 1, 2, 3],
            "vram": {
                0: 2684354560,
                1: 2684354560,
                2: 10737418240,
                3: 10737418240,
            },
            "ram": RAM_CLAIM,
            "tensor_split": None,
        }
    ]
    compare_candidates(candidates, expected_candidates)


def test_multi_worker_candidates_skipped_when_tensor_split_is_set():
    """
    A user tensor split describes a local device split, so the distributed
    path is skipped with an event instead of estimating a split the runtime
    would not use.
    """
    m = new_model(
        1,
        "test",
        1,
        huggingface_repo_id="test/test",
        backend_parameters=["--tensor-split=1,2"],
    )
    selector = GGUFResourceFitSelector(m, [], resource_view=ResourceView([]))

    assert selector._should_skip_candidate_func(
        selector.find_multi_worker_multi_gpu_candidates
    )

    messages = [event.message for event in selector._event_collector.events]
    assert any("--tensor-split" in message for message in messages)


@pytest.mark.parametrize(
    "backend_parameters",
    [
        ["--tensor-split=1,oops,2"],
        ["--tensor-split=1,3", "-ts 1/oops/2"],
    ],
)
@pytest.mark.asyncio
async def test_tensor_split_malformed_weights_schedule_normally(
    config, backend_parameters
):
    """
    A malformed --tensor-split value is ignored and the model schedules
    normally, including the single GPU path the parameter would skip.
    """
    worker, mis = _occupied_gpu_2_worker()
    claim = _claim_side_effect(
        _single_gpu_estimate(20 * GiB),
        lambda weights: _split_full_estimate(weights, 20 * GiB),
    )

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        backend_parameters=backend_parameters,
        cpu_offloading=False,
    )

    expected_candidates = [
        {
            "offload_layers": TOTAL_LAYERS,
            "worker_id": worker.id,
            "gpu_indexes": [gpu_index],
            "vram": {gpu_index: 20 * GiB},
            "ram": RAM_CLAIM,
        }
        for gpu_index in [0, 1, 3, 7]
    ]
    compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_model_env_vram_claim_overrides_the_estimate(config):
    """
    GPUSTACK_MODEL_VRAM_CLAIM replaces the estimator's VRAM claim: a model
    the estimate rejects fits when the declared claim is lower.
    """
    worker = linux_nvidia_1_4090_24gx1()
    claim = _claim_side_effect(
        _single_gpu_estimate(40 * GiB),
        lambda weights: _split_full_estimate(weights, 40 * GiB),
    )

    _, candidates = await _select_candidates(
        [worker],
        [],
        claim,
        cpu_offloading=False,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(20 * GiB)},
    )

    expected_candidates = [
        {
            "offload_layers": TOTAL_LAYERS,
            "worker_id": worker.id,
            "gpu_indexes": [0],
            "vram": {0: 20 * GiB},
            "ram": RAM_CLAIM,
        }
    ]
    compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_model_env_vram_claim_scales_the_split_proportions(config):
    """
    GPUSTACK_MODEL_VRAM_CLAIM scales a split estimate's per-GPU claims to
    the declared total while keeping the split proportions: the estimator
    totals the split at 40 GiB, whose GPU 2 share does not fit, and the
    declared 25 GiB brings every share down proportionally.
    """
    worker, mis = _occupied_gpu_2_worker()
    claim = _claim_side_effect(
        _single_gpu_estimate(40 * GiB),
        lambda weights: _split_full_estimate(weights, 40 * GiB),
    )

    _, candidates = await _select_candidates(
        [worker],
        mis,
        claim,
        backend_parameters=["--tensor-split=0.25,0.25,1,1"],
        cpu_offloading=False,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(25 * GiB)},
    )

    expected_candidates = [
        {
            "offload_layers": TOTAL_LAYERS,
            "worker_id": worker.id,
            "gpu_indexes": [0, 1, 2, 3],
            "vram": {
                0: 2684354560,
                1: 2684354560,
                2: 10737418240,
                3: 10737418240,
            },
            "ram": RAM_CLAIM,
            "tensor_split": None,
        }
    ]
    compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_model_env_vram_claim_absent_keeps_the_estimate(config):
    """Without GPUSTACK_MODEL_VRAM_CLAIM the estimator's claim decides."""
    worker = linux_nvidia_1_4090_24gx1()
    claim = _claim_side_effect(
        _single_gpu_estimate(40 * GiB),
        lambda weights: _split_full_estimate(weights, 40 * GiB),
    )

    _, candidates = await _select_candidates(
        [worker],
        [],
        claim,
        cpu_offloading=False,
    )

    assert candidates == []
