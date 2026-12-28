import pytest

from gpustack.schemas.recipes import RecipeVariant
from gpustack.server.recipe_titles import capability_title, title_variants

H200 = {"id": "h200", "label": "H200", "vendor": "nvidia", "gpu_names": ["H200*"]}


def variant(name, repo="deepseek-ai/DeepSeek-R1", backend="vLLM", **fields):
    return RecipeVariant(
        name=name,
        backend=backend,
        repo_id=repo,
        origin={"source": fields.pop("source", "vllm-recipes")},
        **fields,
    )


def titled(*variants):
    title_variants(list(variants))
    return [v.title for v in variants]


@pytest.mark.parametrize(
    "fields, expected",
    [
        (
            {
                "hardware": {**H200, "gpu_count": 8},
                "mode": "throughput",
                "strategy": "single_node_dep",
            },
            "DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP",
        ),
        (
            {
                "hardware": {**H200, "gpu_count": 8, "worker_count": 2},
                "mode": "throughput",
                "strategy": "multi_node_tp_pp",
            },
            "DeepSeek-R1 · H200×8×2 nodes · vLLM · Throughput-oriented · TP+PP",
        ),
        (
            {
                "hardware": {**H200, "gpu_count": 8, "worker_count": 2},
                "mode": "production",
                "strategy": "pd_cluster",
            },
            "DeepSeek-R1 · H200×8×2 nodes · vLLM · Production-oriented · PD",
        ),
        # SGLang's presets differ in tuning, not layout: the mode names them.
        (
            {
                "backend": "SGLang",
                "hardware": {**H200, "gpu_count": 8},
                "mode": "throughput",
                "strategy": "high-throughput",
            },
            "DeepSeek-R1 · H200×8 · SGLang · Throughput-oriented",
        ),
        (
            {
                "repo": "Qwen/Qwen3-8B",
                "gpu_filters": {"vendor": "nvidia", "compute_capability": ">=9.0"},
                "mode": "standard",
                "source": "gpustack-catalog",
            },
            "Qwen3-8B · NVIDIA Hopper+ · vLLM · Standard",
        ),
        (
            {"repo": "Qwen/Qwen3-8B", "mode": "standard", "source": "gpustack-catalog"},
            "Qwen3-8B · Any hardware · vLLM · Standard",
        ),
        # A local copy is named by its directory.
        (
            {"repo": "/data/models/Qwen3-8B/", "source": "gpustack-catalog"},
            "Qwen3-8B · Any hardware · vLLM",
        ),
        # One of your own ends in the name it was given, not its tuning.
        (
            {
                "hardware": {**H200, "gpu_count": 8},
                "mode": "latency",
                "label": "Long context",
                "source": "custom",
            },
            "DeepSeek-R1 · H200×8 · vLLM · the-key",
        ),
        ({"repo": "", "source": "custom"}, "Any model · Any hardware · vLLM · the-key"),
        # An admin's own backend keeps its suffix, which tells it from a
        # built-in one it may be named after.
        (
            {"repo": "", "backend": "vLLM-custom", "source": "custom"},
            "Any model · Any hardware · vLLM-custom · the-key",
        ),
    ],
)
def test_a_configuration_is_titled_by_what_tells_it_apart(fields, expected):
    assert titled(variant("the-key", **fields)) == [expected]


def test_configurations_titled_alike_are_told_apart_by_publisher():
    common = {"hardware": {**H200, "gpu_count": 8}, "mode": "balanced"}
    nvidia = variant(
        "a", repo="nvidia/Kimi-K2.6-NVFP4", strategy="single_node_tep", **common
    )
    redhat = variant(
        "b", repo="RedHatAI/Kimi-K2.6-NVFP4", strategy="single_node_tep", **common
    )
    sglang = variant("c", repo="nvidia/Kimi-K2.6-NVFP4", backend="SGLang", **common)

    assert titled(nvidia, redhat, sglang) == [
        "Kimi-K2.6-NVFP4 (nvidia) · H200×8 · vLLM · Balanced · TEP",
        "Kimi-K2.6-NVFP4 (RedHatAI) · H200×8 · vLLM · Balanced · TEP",
        # Another backend's is told apart by the backend its name carries.
        "Kimi-K2.6-NVFP4 · H200×8 · SGLang · Balanced",
    ]
    assert redhat.title_publisher == "RedHatAI"
    assert redhat.title_qualifier is None
    assert sglang.title_publisher is None


def test_local_copies_named_alike_are_not_told_apart_by_their_parent_directory():
    def local(name, path):
        return RecipeVariant(
            name=name,
            backend="vLLM",
            repo_id=path,
            source="local_path",
            hardware={**H200, "gpu_count": 8},
            origin={"source": "gpustack-catalog"},
        )

    data, backup = local("a", "/data/Qwen3-8B"), local("b", "/backup/Qwen3-8B")

    assert titled(data, backup) == [
        "Qwen3-8B · H200×8 · vLLM · a",
        "Qwen3-8B · H200×8 · vLLM · b",
    ]
    assert data.title_publisher is None


def test_configurations_of_one_checkpoint_are_told_apart_by_upstream_name():
    common = {
        "repo": "Eco-Tech/MiniMax-M3-w8a8",
        "hardware": {**H200, "gpu_count": 16},
        "mode": "latency",
        "strategy": "single_node_tp",
    }
    titles = titled(
        variant("a", label="W8A8 (Ascend A3)", **common),
        variant("b", label="W8A8 1M (Ascend A3)", **common),
    )

    assert titles == [
        "MiniMax-M3-w8a8 · H200×16 · vLLM · Latency-oriented · TP · W8A8 (Ascend A3)",
        "MiniMax-M3-w8a8 · H200×16 · vLLM · Latency-oriented · TP · W8A8 1M (Ascend A3)",
    ]


@pytest.mark.parametrize(
    "specifier, expected",
    [
        (">=9.0,<11.0", "Hopper ~ Blackwell"),
        (">=8.9", "Ada+"),
        ("==8.0", "Ampere"),
        ("<9.0", "≤ Ada"),
        ("~=x", "CC ~=x"),
    ],
)
def test_capability_title(specifier, expected):
    assert capability_title(specifier) == expected
