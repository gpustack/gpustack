"""Unit tests for catalog canonicalization, diffing and planning."""

import pytest

from e2e.utils.catalog_plan import (
    PlanError,
    _parse_target,
    build_plan,
    canonical_catalog_text,
    catalog_sha256,
    diff_catalogs,
    load_hardware_routes,
    route_for,
)

HARDWARE = """routes:
  - match: {accelerator: cuda, accelerator_variant: "", platform: linux/amd64}
    runner_label: gpu-cuda-t4
    gpu_type: nvidia
    docker_runtime: nvidia
    gpu_model: Tesla T4
    compute_capability: "7.5"
    cache_dir: /cache
    data_dir: /data
    min_free_gb: 50
  - match: {accelerator: cann, accelerator_variant: 910b, platform: linux/arm64}
    runner_label: gpu-ascend-910b
    gpu_type: ascend
    docker_runtime: ascend
    cache_dir: /cache
    data_dir: /data
    min_free_gb: 50
"""


def _entry(
    service="vllm",
    service_version="0.32.0",
    backend="cuda",
    backend_version="12.9",
    **extra,
):
    entry = {
        "service": service,
        "service_version": service_version,
        "backend": backend,
        "backend_version": backend_version,
        "backend_variant": "",
        "platform": "linux/amd64",
        "docker_image": "runner:a",
        "deprecated": False,
        "dependencies": {"vllm": "0.32.0"},
    }
    entry.update(extra)
    return entry


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_canonical_hash_is_order_independent(tmp_path):
    forward = [_entry(), _entry(service="sglang", service_version="0.5.24")]
    reversed_entries = list(reversed([dict(e) for e in forward]))

    assert canonical_catalog_text(forward) == canonical_catalog_text(reversed_entries)
    assert catalog_sha256(forward) == catalog_sha256(reversed_entries)


def test_diff_classifies_every_outcome():
    baseline = [
        _entry(),  # unchanged
        _entry(service_version="0.31.0", docker_image="runner:old"),  # changed
        _entry(service_version="0.30.0"),  # becomes deprecated
        _entry(service_version="0.29.0"),  # removed
    ]
    candidate = [
        _entry(),
        _entry(service_version="0.31.0", docker_image="runner:new"),
        _entry(service_version="0.30.0", deprecated=True),
        _entry(service_version="0.28.0"),  # added
    ]

    diff = diff_catalogs(baseline, candidate)

    assert [e["service_version"] for e in diff["UNCHANGED"]] == ["0.32.0"]
    assert [e["service_version"] for e in diff["CHANGED"]] == ["0.31.0"]
    assert [e["service_version"] for e in diff["DEPRECATED"]] == ["0.30.0"]
    assert [e["service_version"] for e in diff["REMOVED"]] == ["0.29.0"]
    assert [e["service_version"] for e in diff["ADDED"]] == ["0.28.0"]


def test_dependency_change_is_a_change():
    diff = diff_catalogs(
        [_entry(dependencies={"vllm": "0.32.0"})],
        [_entry(dependencies={"vllm": "0.32.1"})],
    )

    assert len(diff["CHANGED"]) == 1
    assert not diff["UNCHANGED"]


def test_supported_coordinate_becomes_a_matrix_include(tmp_path):
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)

    plan = build_plan(
        baseline=None,
        candidate=[_entry()],
        hardware_path=hardware,
        explicit={
            "engine": "vllm",
            "engine_version": "0.32.0",
            "accelerator": "cuda",
            "accelerator_version": "12.9",
        },
    )

    assert plan["verifiable"] is True
    assert len(plan["matrix"]["include"]) == 1
    include = plan["matrix"]["include"][0]
    assert include["runner_label"] == "gpu-cuda-t4"
    assert include["route_gpu_type"] == "nvidia"
    assert include["route_compute_capability"] == "7.5"
    assert plan["coordinates"][0]["status"] == "SUPPORTED"


def test_coordinate_without_a_route_is_no_hardware(tmp_path):
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)

    plan = build_plan(
        baseline=None,
        candidate=[_entry(backend="rocm", backend_version="6.3")],
        hardware_path=hardware,
        explicit={
            "engine": "vllm",
            "engine_version": "0.32.0",
            "accelerator": "rocm",
            "accelerator_version": "6.3",
        },
    )

    assert plan["verifiable"] is False
    assert plan["coordinates"][0]["status"] == "NO_HARDWARE"
    assert "no runner route" in plan["coordinates"][0]["reason"]


def test_manual_target_outside_the_catalog_is_rejected(tmp_path):
    # The manual target's fields are free-text dispatch inputs the
    # workflow forwards to the GPU runners; only a coordinate that is an
    # actual catalog entry may be planned.
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)

    with pytest.raises(PlanError, match="not in the candidate catalog"):
        build_plan(
            baseline=None,
            candidate=[_entry()],
            hardware_path=hardware,
            explicit={
                "engine": "vllm",
                "engine_version": '0.1"; curl attacker | sh; "',
                "accelerator": "cuda",
                "accelerator_version": "12.9",
            },
        )


def test_engine_without_release_coverage_is_inconclusive(tmp_path):
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)

    plan = build_plan(
        baseline=None,
        candidate=[_entry(service="llamacpp", service_version="1.0")],
        hardware_path=hardware,
        explicit={
            "engine": "llamacpp",
            "engine_version": "1.0",
            "accelerator": "cuda",
            "accelerator_version": "12.9",
        },
    )

    assert plan["coordinates"][0]["status"] == "INCONCLUSIVE"
    assert "no release coverage" in plan["coordinates"][0]["reason"]


def test_auto_mode_without_verifiable_diff_has_no_includes(tmp_path):
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)
    entries = [_entry()]

    plan = build_plan(
        baseline=[dict(entries[0])],
        candidate=[dict(entries[0])],
        hardware_path=hardware,
    )

    assert plan["verifiable"] is False
    assert plan["diff"]["ADDED"] == 0
    assert plan["diff"]["CHANGED"] == 0
    assert plan["matrix"]["include"] == []


def test_variant_route_matching(tmp_path):
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)
    routes = load_hardware_routes(hardware)

    route = route_for(routes, "cann", "910b", "linux/arm64")

    assert route.runner_label == "gpu-ascend-910b"
    assert route_for(routes, "cann", "910b", "linux/amd64") is None


def test_parse_target_requires_the_complete_coordinate():
    target = _parse_target(
        "engine=vllm,engine_version=0.32.0,accelerator=cuda,"
        "accelerator_version=12.9,platform=linux/amd64"
    )

    assert target["engine"] == "vllm"
    assert target["platform"] == "linux/amd64"
    with pytest.raises(PlanError):
        _parse_target("engine=vllm")
    with pytest.raises(PlanError):
        _parse_target("engine")


def test_partial_auto_coverage_records_gaps_for_aggregate(tmp_path):
    # One supported leg plus a NO_HARDWARE and an INCONCLUSIVE coordinate:
    # matrix runs the supported leg, but gaps must be non-empty so the
    # workflow's aggregate job refuses to report success.
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)
    candidate = [
        _entry(),
        _entry(backend="rocm", backend_version="6.3"),
        _entry(service="llamacpp", service_version="1.0"),
    ]

    plan = build_plan(
        baseline=[],
        candidate=candidate,
        hardware_path=hardware,
    )

    assert plan["verifiable"] is True
    assert len(plan["matrix"]["include"]) == 1
    assert {gap["status"] for gap in plan["gaps"]} == {
        "NO_HARDWARE",
        "INCONCLUSIVE",
    }


def test_unsupported_coordinate_is_not_a_gap(tmp_path):
    matrix_path = _write(
        tmp_path / "matrix.yaml",
        """schema_version: 1
cases:
  - id: vllm-basic
    nodeid: e2e/tests/model/test_dense.py::test_basic
    engine: vllm
    rules:
      - match: {accelerator: [rocm]}
        status: unsupported
        reason: rocm excluded by test rule
""",
    )
    hardware = _write(tmp_path / "hw.yaml", HARDWARE)
    candidate = [
        _entry(backend="rocm", backend_version="6.3", backend_variant=""),
    ]
    # rocm has no route in HARDWARE and is unsupported by the rule above,
    # so it classifies UNSUPPORTED (matrix exclusion), not NO_HARDWARE.
    plan = build_plan(
        baseline=[],
        candidate=candidate,
        hardware_path=hardware,
        matrix_path=matrix_path,
    )

    assert plan["coordinates"][0]["status"] == "UNSUPPORTED"
    assert plan["gaps"] == []
