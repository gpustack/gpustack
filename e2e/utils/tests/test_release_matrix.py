"""Unit tests for declarative release-case selection."""

from pathlib import Path

import pytest

from e2e.utils.backends import backend_supported
from e2e.utils.release_matrix import (
    UNSUPPORTED,
    base_nodeid,
    build_selection_plan,
    load_release_matrix,
)
from e2e.utils.targets import EngineTarget

FP8_NODEID = (
    "tests/model/test_model_deploy.py::TestVLLMDeploy::"
    "test_vllm_deploy_fp8_quantized_model"
)
DENSE_NODEID = (
    "tests/model/test_model_deploy.py::TestVLLMDeploy::"
    "test_vllm_model_deploy_and_inference"
)
DENSE_TRACER_NODEIDS = {
    "vllm": [
        "tests/model/test_dense_smoke.py::TestVLLMDenseSmoke::test_dense_p0_tracer",
        "tests/model/test_dense_openai_api.py::TestVLLMDenseOpenAIAPI::"
        "test_chat_nonstream_contract",
        "tests/model/test_dense_openai_api.py::TestVLLMDenseOpenAIAPI::"
        "test_chat_stream_contract",
        "tests/model/test_dense_openai_api.py::TestVLLMDenseOpenAIAPI::"
        "test_completions_nonstream_contract",
        "tests/model/test_dense_openai_api.py::TestVLLMDenseOpenAIAPI::"
        "test_completions_stream_contract",
        "tests/model/test_dense_openai_api.py::TestVLLMDenseOpenAIAPI::"
        "test_models_listing_contract",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_p0_correctness",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_memory_and_system",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_special_characters",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_long_io",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_code_completion",
        "tests/model/test_dense_correctness.py::TestVLLMDenseCorrectness::"
        "test_dense_session_isolation",
        "tests/model/test_dense_load.py::TestVLLMDenseLoad::"
        "test_dense_sequential_stability",
        "tests/model/test_dense_load.py::TestVLLMDenseLoad::"
        "test_dense_concurrent_load",
    ],
    "sglang": [
        "tests/model/test_dense_smoke.py::TestSGLangDenseSmoke::test_dense_p0_tracer",
        "tests/model/test_dense_openai_api.py::TestSGLangDenseOpenAIAPI::"
        "test_chat_nonstream_contract",
        "tests/model/test_dense_openai_api.py::TestSGLangDenseOpenAIAPI::"
        "test_chat_stream_contract",
        "tests/model/test_dense_openai_api.py::TestSGLangDenseOpenAIAPI::"
        "test_completions_nonstream_contract",
        "tests/model/test_dense_openai_api.py::TestSGLangDenseOpenAIAPI::"
        "test_completions_stream_contract",
        "tests/model/test_dense_openai_api.py::TestSGLangDenseOpenAIAPI::"
        "test_models_listing_contract",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_p0_correctness",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_memory_and_system",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_special_characters",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_long_io",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_code_completion",
        "tests/model/test_dense_correctness.py::TestSGLangDenseCorrectness::"
        "test_dense_session_isolation",
        "tests/model/test_dense_load.py::TestSGLangDenseLoad::"
        "test_dense_sequential_stability",
        "tests/model/test_dense_load.py::TestSGLangDenseLoad::"
        "test_dense_concurrent_load",
    ],
}


def _target(accelerator="cuda", compute_capability="") -> EngineTarget:
    return EngineTarget(
        engine="vLLM",
        engine_version="0.32.0",
        accelerator=accelerator,
        accelerator_version="12.9" if accelerator == "cuda" else "9.1",
        platform="linux/amd64",
        compute_capability=compute_capability,
    )


def _sglang_target(accelerator="cuda", compute_capability="") -> EngineTarget:
    return EngineTarget(
        engine="SGLang",
        engine_version="0.5.24",
        accelerator=accelerator,
        accelerator_version="12.9" if accelerator == "cuda" else "9.1",
        platform="linux/amd64",
        compute_capability=compute_capability,
    )


def test_builtin_matrix_has_unique_release_cases():
    matrix = load_release_matrix()

    assert len(matrix.cases) == 63
    assert len(matrix.by_nodeid()) == 63


@pytest.mark.parametrize(
    "engine, target_factory",
    [("vllm", _target), ("sglang", _sglang_target)],
)
def test_dense_cases_select_on_cuda_and_exclude_on_rocm(engine, target_factory):
    matrix = load_release_matrix()
    nodeids = [nodeid + "[nvidia]" for nodeid in DENSE_TRACER_NODEIDS[engine]]

    cuda_plan = build_selection_plan(matrix, target_factory("cuda"), nodeids)
    assert len(cuda_plan.targets) == len(nodeids)
    assert not cuda_plan.excluded
    assert not cuda_plan.problems

    rocm_plan = build_selection_plan(matrix, target_factory("rocm"), nodeids)
    assert not rocm_plan.targets
    assert not rocm_plan.problems
    assert len(rocm_plan.excluded) == len(nodeids)


def test_supported_rules_match_backend_platform_capabilities():
    engine_names = {"vllm": "vLLM", "sglang": "SGLang", "mindie": "MindIE"}

    for case in load_release_matrix().cases:
        for rule in case.rules:
            if rule.status != "supported":
                continue
            for accelerator in rule.match.get("accelerator", []):
                assert backend_supported(engine_names[case.engine], accelerator), (
                    case.case_id,
                    accelerator,
                )


@pytest.mark.parametrize(
    "accelerator, expected_min_gpus, expected_per_worker",
    [("cuda", 1, 1), ("rocm", 2, 2)],
)
def test_fp8_generates_supported_targets_with_hardware_requirements(
    accelerator, expected_min_gpus, expected_per_worker
):
    target = (
        _target(compute_capability="9.0")
        if accelerator == "cuda"
        else _target(accelerator)
    )
    plan = build_selection_plan(
        load_release_matrix(), target, [FP8_NODEID + "[nvidia]"]
    )

    assert len(plan.targets) == 1
    assert plan.targets[0].case_id == "vllm-fp8-quantized"
    assert plan.targets[0].hardware.min_gpus == expected_min_gpus
    assert plan.targets[0].hardware.min_gpus_per_worker == expected_per_worker
    assert not plan.excluded
    assert not plan.problems


def test_ascend_fp8_is_excluded_before_target_generation():
    plan = build_selection_plan(load_release_matrix(), _target("cann"), [FP8_NODEID])

    assert not plan.targets
    assert not plan.problems
    assert len(plan.excluded) == 1
    assert plan.excluded[0].status == UNSUPPORTED
    assert "not supported on Ascend" in plan.excluded[0].reason


@pytest.mark.parametrize(
    "capability, excluded",
    [("7.5", True), ("", True), ("8.0", False), ("9.0", False)],
)
def test_vllm_fp8_support_follows_compute_capability(capability, excluded):
    plan = build_selection_plan(
        load_release_matrix(), _target(compute_capability=capability), [FP8_NODEID]
    )

    if excluded:
        assert not plan.targets and not plan.problems
        assert plan.excluded[0].status == UNSUPPORTED
        assert "compute capability >= 8.0" in plan.excluded[0].reason
    else:
        assert len(plan.targets) == 1
        assert not plan.excluded and not plan.problems


@pytest.mark.parametrize(
    "capability, excluded",
    [("7.5", True), ("8.0", True), ("", True), ("8.9", False)],
)
def test_sglang_fp8_bar_is_higher_than_vllm(capability, excluded):
    nodeid = FP8_NODEID.replace("VLLM", "SGLang").replace("vllm", "sglang")
    plan = build_selection_plan(
        load_release_matrix(),
        _sglang_target(compute_capability=capability),
        [nodeid],
    )

    if excluded:
        assert plan.excluded[0].status == UNSUPPORTED
        assert "compute capability >= 8.9" in plan.excluded[0].reason
    else:
        assert len(plan.targets) == 1
        assert not plan.excluded and not plan.problems


def test_pd_role_scaling_fits_two_gpus():
    nodeids = [
        "tests/distributed/test_pd.py::TestPDDisaggregationVLLM::"
        "test_pd_role_scaling",
        "tests/distributed/test_pd.py::TestPDDisaggregationSGLang::"
        "test_pd_role_scaling",
    ]

    for engine_target, nodeid in (
        (_target(), nodeids[0]),
        (_sglang_target(), nodeids[1]),
    ):
        plan = build_selection_plan(load_release_matrix(), engine_target, [nodeid])

        assert plan.targets[0].hardware.min_gpus == 2, nodeid
        assert not plan.excluded and not plan.problems


def test_mixed_selection_keeps_supported_cases_and_records_exclusions():
    plan = build_selection_plan(
        load_release_matrix(), _target("cann"), [DENSE_NODEID, FP8_NODEID]
    )

    assert [target.nodeid for target in plan.targets] == [DENSE_NODEID]
    assert [item.nodeid for item in plan.excluded] == [FP8_NODEID]


def test_other_engines_are_out_of_scope_not_unsupported():
    plan = build_selection_plan(load_release_matrix(), _target(), [FP8_NODEID])
    sglang_fp8 = FP8_NODEID.replace("VLLM", "SGLang").replace("vllm", "sglang")

    plan = build_selection_plan(load_release_matrix(), _target(), [sglang_fp8])

    assert not plan.targets
    assert not plan.excluded
    assert not plan.problems
    assert plan.out_of_scope == [sglang_fp8]


def test_undeclared_cases_and_coordinates_are_inconclusive_problems():
    matrix = load_release_matrix()

    missing_case = build_selection_plan(
        matrix, _target(), ["tests/model/test_new.py::test_new"]
    )
    missing_rule = build_selection_plan(matrix, _target("unknown"), [DENSE_NODEID])

    assert "No release matrix case" in missing_case.problems[0].reason
    assert "No support rule matches" in missing_rule.problems[0].reason
    assert not missing_case.targets and not missing_case.excluded
    assert not missing_rule.targets and not missing_rule.excluded


def test_empty_request_has_no_targets_or_unsupported_exclusions():
    plan = build_selection_plan(load_release_matrix(), _target(), [])

    assert not plan.targets
    assert not plan.excluded
    assert not plan.problems


def test_duplicate_case_ids_are_rejected(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text(
        "schema_version: 1\n"
        "cases:\n"
        "  - id: same\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_a\n"
        "    rules: [{match: {accelerator: cuda}, status: supported}]\n"
        "  - id: same\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_b\n"
        "    rules: [{match: {accelerator: cuda}, status: supported}]\n"
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_release_matrix(path)


def test_unsupported_rules_require_a_reason(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text(
        "schema_version: 1\n"
        "cases:\n"
        "  - id: fp8\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_a\n"
        "    rules:\n"
        "      - {match: {accelerator: cann}, status: unsupported}\n"
    )

    with pytest.raises(ValueError, match="require a reason"):
        load_release_matrix(path)


def test_invalid_matrix_yaml_is_a_selection_error(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text("cases: [\n")

    with pytest.raises(ValueError, match="cannot be loaded"):
        load_release_matrix(path)


def test_base_nodeid_removes_parameters_and_repository_prefix():
    assert base_nodeid("e2e/tests/a.py::test_a[param]") == "tests/a.py::test_a"
