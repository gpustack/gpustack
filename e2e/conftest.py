"""E2E test pytest configuration and fixtures."""

import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Generator, Optional

import allure
import pytest
from allure_commons.types import LabelType
from allure_pytest.helper import ALLURE_LABEL_MARK

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from e2e.utils.config import E2EConfig, load_config  # noqa: E402
from e2e.utils.backends import (  # noqa: E402
    MARKER_TO_BACKEND,
    backend_supported_on_any,
    is_cpu_only,
    parse_gpu_types,
    platforms_for_gpu_types,
    resolve_backend_version,
)
from e2e.utils.client import GPUStackClient  # noqa: E402
from e2e.utils.docker import (  # noqa: E402
    SHARED_SERVER_ROLE,
    DockerError,
    DockerManager,
)
from e2e.utils.models import ModelHelper, model_name  # noqa: E402
from e2e.utils.soak_recipes import (  # noqa: E402
    GLOBAL_SOAK_OPTIONS,
    SoakTargetSpec,
    apply_global_cli_overrides,
    filter_soak_targets,
    find_stale_env_overrides,
    resolve_soak_targets,
)
from e2e.utils.k8s import K8sManager  # noqa: E402
from e2e.utils.helm import HelmCluster  # noqa: E402
from e2e.utils.ssh import SSHExecutor  # noqa: E402
from e2e.utils.targets import (  # noqa: E402
    NoRunnerError,
    TargetResolutionError,
    expected_runtime_packages,
    prepare_release_run,
    resolve_runner,
)
from e2e.utils.release_matrix import (  # noqa: E402
    SelectionPlan,
    SelectionProblem,
    base_nodeid,
    build_selection_plan,
    load_release_matrix,
)
from e2e.utils.release_report import (  # noqa: E402
    ReleaseReporter,
    ReleaseStatus,
)
from e2e.utils.allure_release import write_release_summary  # noqa: E402
from e2e.utils.evidence import ReleaseValidator, wait_for_hardware  # noqa: E402
from e2e.utils.junit_reconcile import junit_path_of, reconcile_junit  # noqa: E402
from e2e.utils.wait import (  # noqa: E402
    wait_for_any_worker_ready,
    wait_for_model_servable,
    wait_for_server_healthy,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def pytest_addoption(parser):
    """Add command line options."""
    parser.addoption(
        "--e2e-config",
        action="store",
        default=None,
        help="Path to E2E config file",
    )
    parser.addoption(
        "--test-mode",
        action="store",
        default=None,
        choices=["connect", "deploy", "auto"],
        help="Test mode: connect to an existing server, deploy a session-shared "
        "one via Docker, or auto-detect (default)",
    )
    parser.addoption(
        "--gpustack-url",
        action="store",
        default=None,
        help="GPUStack server URL",
    )
    parser.addoption(
        "--gpustack-port",
        action="store",
        default=None,
        type=int,
        help="GPUStack gateway port for deploy mode (default: 80)",
    )
    parser.addoption(
        "--admin-password",
        action="store",
        default=None,
        help="GPUStack admin password",
    )
    parser.addoption(
        "--api-key",
        action="store",
        default=None,
        help="GPUStack API key",
    )
    parser.addoption(
        "--edition",
        action="store",
        default=None,
        choices=["community", "enterprise"],
        help="Product edition under test. enterprise runs every test and "
        "defaults to the gpustack-ee deployment image; community skips the "
        "enterprise-only suite (tests/enterprise, including its license "
        "subsuite) and uses "
        "the gpustack/gpustack image. --gpustack-image or docker.image "
        "overrides the image",
    )
    parser.addoption(
        "--gpustack-image",
        action="store",
        default=None,
        help="GPUStack Docker image for deploy/auto mode",
    )
    parser.addoption(
        "--gpustack-version",
        action="store",
        default=None,
        help="GPUStack image tag for deploy/auto mode, combined with the "
        "edition's repository (e.g. --edition enterprise --gpustack-version "
        "v2.3.1rc1-ent1); ignored when --gpustack-image is given",
    )
    parser.addoption(
        "--gpu-type",
        action="store",
        default=None,
        metavar="TYPE[,TYPE...]",
        help="GPU type for testing: nvidia, amd, ascend or cpu. Accepts a "
        "comma-separated mix (e.g. nvidia,ascend) for clusters with "
        "heterogeneous GPUs",
    )
    parser.addoption(
        "--backend-version",
        action="append",
        default=None,
        metavar="BACKEND=VERSION",
        help="Inference backend version override, e.g. "
        "--backend-version vLLM=v0.11.0 (repeatable). An optional platform "
        "prefix as in cuda_vLLM=v0.11.0 scopes the override to that "
        "platform; an unprefixed backend applies to the platform under test.",
    )
    parser.addoption(
        "--release-validation",
        action="store_true",
        default=False,
        help="Require an isolated, fully verified runner release target",
    )
    parser.addoption("--run-id", default=None, help="Unique release run identifier")
    parser.addoption(
        "--run-url",
        default=None,
        help="Workflow run URL recorded in the release manifest "
        "(default: E2E_RUN_URL, then the GitHub run variables)",
    )
    parser.addoption(
        "--triggered-by",
        default=None,
        help="Trigger recorded in the release manifest, e.g. workflow_dispatch "
        "(default: E2E_TRIGGERED_BY, then GITHUB_EVENT_NAME)",
    )
    parser.addoption(
        "--runner-catalog-file",
        default=None,
        help="Candidate runner catalog JSON to inject as the server's custom "
        "built-in-backend source (release mode only)",
    )
    parser.addoption(
        "--runner-catalog-sha256",
        default=None,
        help="Canonical SHA256 the injected runner catalog must reach "
        "(default: hash of --runner-catalog-file)",
    )
    for name, help_text in (
        ("engine", "Engine name: vllm, sglang or mindie"),
        ("engine-version", "Engine service version"),
        ("accelerator", "Device stack: cuda, rocm or cann"),
        ("accelerator-version", "Device stack version, e.g. 12.9"),
        ("accelerator-variant", "Device variant, e.g. 910b"),
        ("platform", "Execution platform, e.g. linux/amd64"),
        ("gpu-model", "Required exact GPU model name"),
        ("compute-capability", "Required GPU compute capability"),
        ("selection-mode", "Runner selection mode: auto or pinned-image"),
        ("runner-image", "Expected or explicitly pinned runner image"),
        ("host-driver-version", "Required exact host driver version"),
        ("host-runtime-version", "Required exact host runtime version"),
    ):
        parser.addoption(f"--target-{name}", default=None, help=help_text)
    parser.addoption(
        "--expected-runtime-package",
        action="append",
        default=None,
        metavar="PACKAGE=VERSION",
        help="Expected package version inside every engine container; repeatable",
    )
    parser.addoption(
        "--model-source",
        action="store",
        default=None,
        choices=["huggingface", "model_scope"],
        help="Model source for repository-based deployments: huggingface "
        "or model_scope (default: models.source from config/env)",
    )
    parser.addoption(
        "--skip-cleanup",
        action="store_true",
        default=False,
        help="Skip cleanup after tests",
    )
    parser.addoption(
        "--soak-duration",
        action="store",
        default=None,
        metavar="DURATION",
        help="Engine soak load time, e.g. 90s, 20m or 10h (default: "
        "soak.duration from config/env)",
    )
    parser.addoption(
        "--soak-replicas",
        action="store",
        default=None,
        type=int,
        metavar="N",
        help="Engine soak replica count (default: soak.replicas from " "config/env)",
    )
    parser.addoption(
        "--soak-concurrency",
        action="store",
        default=None,
        type=int,
        metavar="N",
        help="Engine soak requests kept in flight (default: "
        "soak.concurrency from config/env)",
    )
    parser.addoption(
        "--soak-gpu-util",
        action="store",
        default=None,
        type=float,
        metavar="FRACTION",
        help="Engine soak per-replica vLLM --gpu-memory-utilization "
        "(default: soak.gpu_memory_utilization from config/env)",
    )
    parser.addoption(
        "--soak-coverage-kv-peak",
        action="store",
        default=None,
        type=float,
        metavar="PERCENT",
        help="Engine soak: peak KV cache usage every replica must reach "
        "for a clean run to pass (default: soak.coverage.kv_usage_peak; "
        "0 turns the target off)",
    )
    parser.addoption(
        "--soak-coverage-preemptions",
        action="store",
        default=None,
        type=int,
        metavar="N",
        help="Engine soak: requests every replica must have had preempted "
        "for a clean run to pass (default: soak.coverage.preemptions; "
        "0 turns the target off)",
    )
    parser.addoption(
        "--soak-coverage-inflight-ratio",
        action="store",
        default=None,
        type=float,
        metavar="FRACTION",
        help="Engine soak: peak requests in flight the load must reach, as a "
        "fraction of the concurrency (default: "
        "soak.coverage.inflight_ratio; 0 turns the target off)",
    )
    parser.addoption(
        "--soak-target",
        action="append",
        default=None,
        metavar="NAME",
        help="Engine soak: run only the named soak.targets entry (repeatable). "
        "The global --soak-* overrides above are only accepted when a "
        "single target remains; otherwise put per-target values in the "
        "target's overrides",
    )
    parser.addoption(
        "--dense-concurrency",
        action="store",
        default=16,
        type=int,
        metavar="N",
        help="Dense concurrent load gate: requests kept in flight "
        "(default: 16; the full regression pass uses 32)",
    )


def _ensure_release_junit(config) -> None:
    """Default the JUnit report into the release artifacts directory.

    The JUnit plugin reads --junitxml during pytest_configure and creates
    its logger right there, so the default has to exist before that hook
    runs; setting the option at collection time would produce no report.
    An explicit --junitxml always keeps its own path. The attribute is
    absent when the JUnit plugin is disabled outright, in which case
    there is nothing to default.
    """
    if not hasattr(config.option, "xmlpath"):
        return
    if config.option.xmlpath:
        return
    e2e_config = _effective_e2e_config(config)
    if not e2e_config.release_validation:
        return
    config.option.xmlpath = str(Path(e2e_config.test.artifacts_dir) / "junit.xml")


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """pytest configuration hook."""
    _ensure_release_junit(config)
    # Register custom markers
    config.addinivalue_line("markers", "nvidia: NVIDIA GPU tests")
    config.addinivalue_line("markers", "amd: AMD GPU tests")
    config.addinivalue_line("markers", "ascend: Huawei Ascend NPU tests")
    config.addinivalue_line("markers", "wsl: Windows WSL tests")
    config.addinivalue_line("markers", "cpu_only: CPU only tests")
    config.addinivalue_line(
        "markers",
        "skip_gpu_types(type,...): skip test when any of the given GPU types "
        "is configured (--gpu-type / E2E_GPU_TYPE / config.yaml)",
    )
    config.addinivalue_line("markers", "allinone: All-in-one deployment tests")
    config.addinivalue_line("markers", "server_only: Server-only deployment tests")
    config.addinivalue_line("markers", "distributed: Distributed deployment tests")
    config.addinivalue_line("markers", "installation: Installation tests")
    config.addinivalue_line("markers", "tls: TLS installation tests")
    config.addinivalue_line("markers", "model: Model deployment tests")
    config.addinivalue_line("markers", "worker: Worker management tests")
    config.addinivalue_line("markers", "upgrade: Upgrade tests")
    config.addinivalue_line("markers", "provider: Provider tests")
    config.addinivalue_line("markers", "route: Route tests")
    config.addinivalue_line("markers", "stability: Stability tests")
    config.addinivalue_line("markers", "multimodal: Multimodal model tests")
    config.addinivalue_line("markers", "benchmark: Benchmark tests")
    config.addinivalue_line("markers", "monitoring: Monitoring tests")
    config.addinivalue_line("markers", "vllm: vLLM backend tests")
    config.addinivalue_line("markers", "sglang: SGLang backend tests")
    config.addinivalue_line("markers", "mindie: MindIE backend tests")
    config.addinivalue_line("markers", "gguf: GGUF/llama.cpp backend tests")
    config.addinivalue_line("markers", "custom_backend: Custom backend tests")
    config.addinivalue_line("markers", "do_worker: DigitalOcean worker tests")
    config.addinivalue_line("markers", "k8s_worker: Kubernetes worker tests")
    config.addinivalue_line(
        "markers", "helm_install: Helm chart installation tests (k3s cluster)"
    )
    config.addinivalue_line(
        "markers", "helm_upgrade: Helm chart version upgrade tests (k3s cluster)"
    )
    config.addinivalue_line("markers", "gpu_service: GPU Service (gpu_instances) tests")
    config.addinivalue_line("markers", "smoke: Smoke tests")
    config.addinivalue_line(
        "markers", "runner_release: Tests eligible for runner release validation"
    )
    config.addinivalue_line(
        "markers",
        "dense: Dense core matrix shared by the vLLM and SGLang backends",
    )
    config.addinivalue_line(
        "markers", "openai_api: Strict OpenAI-compatible API contract tests"
    )
    config.addinivalue_line(
        "markers", "inference_correctness: Inference correctness verdict tests"
    )
    config.addinivalue_line(
        "markers", "concurrency: Concurrent and sustained load tests"
    )
    config.addinivalue_line("markers", "regression: Regression tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line(
        "markers",
        "soak: Multi-hour sustained-load scenarios; deselected unless the "
        "-m expression names the marker",
    )


# Allure report hierarchy: tests live under tests/<category>/, so the
# directory name maps to the report feature. Tests only need to declare
# story/title themselves.
ALLURE_EPIC = "GPUStack Release Regression"

DIR_TO_ALLURE_FEATURE = {
    "installation": "Installation & Deployment",
    "model": "Model Deployment",
    "worker": "Worker Management",
    "upgrade": "Upgrade",
    "provider": "Model Providers",
    "route": "Routes",
    "stability": "Stability",
    "distributed": "Distributed Inference",
    "benchmark": "Benchmark",
    "enterprise": "Enterprise Features",
}


# GPU type marker mapping
GPU_TYPE_MARKERS = {
    "nvidia": ["nvidia", "wsl"],  # NVIDIA also supports WSL tests
    "amd": ["amd"],
    "ascend": ["ascend"],
    "cpu": ["cpu_only"],
}

GPU_SPECIFIC_MARKERS = ["nvidia", "amd", "ascend", "wsl", "cpu_only"]

# Suites covering enterprise-edition-only features: their tests carry these
# markers and live under these tests/ directories.
ENTERPRISE_MARKERS = {"enterprise", "license"}
ENTERPRISE_SUITE_DIRS = {"enterprise"}


def _resolve_gpu_types(config) -> list:
    """Effective GPU types from the same cached config used by fixtures."""
    cached = getattr(config, "_e2e_gpu_types", None)
    if cached is not None:
        return cached
    gpu_types = parse_gpu_types(_effective_e2e_config(config).gpu.type)
    unknown = [t for t in gpu_types if t not in GPU_TYPE_MARKERS]
    if unknown:
        raise pytest.UsageError(
            f"Unknown gpu type(s): {', '.join(unknown)} "
            f"(expected any of: {', '.join(GPU_TYPE_MARKERS)})"
        )
    config._e2e_gpu_types = gpu_types
    return gpu_types


def _resolve_edition(config) -> str:
    """Effective edition from the same cached config used by fixtures."""
    return _effective_e2e_config(config).edition


def _soak_requested(config) -> bool:
    """Whether the -m marker expression selects soak scenarios.

    Soak scenarios hold the GPUs for hours, so they are deselected unless
    the expression names the marker itself (``-m soak``, ``-m "soak and
    nvidia"``). An expression that merely excludes it (``-m "not soak"``)
    still names the marker, and pytest then applies the exclusion itself.
    """
    expression = config.getoption("-m") or ""
    return "soak" in re.findall(r"\w+", expression)


def _deselect_soak(config, items) -> None:
    """Drop soak scenarios from the session unless -m selected them."""
    if _soak_requested(config):
        return
    selected, deselected = [], []
    for item in items:
        (deselected if item.get_closest_marker("soak") else selected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def _repo_git_sha() -> str:
    """Git commit of the checkout the run executes, empty when unavailable.

    The working directory is pinned from this file's location so a pytest
    started elsewhere still resolves the repository's HEAD.
    """
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _configure_release_selection(config, items) -> None:
    e2e_config = _effective_e2e_config(config)
    if not e2e_config.release_validation:
        return
    target = prepare_release_run(e2e_config)
    release_items = [
        item for item in items if item.get_closest_marker("runner_release")
    ]
    try:
        matrix = load_release_matrix()
        plan = build_selection_plan(
            matrix, target, [item.nodeid for item in release_items]
        )
    except ValueError as exc:
        plan = SelectionPlan(
            problems=[SelectionProblem(nodeid="<release-matrix>", reason=str(exc))]
        )
    selected = {target.nodeid for target in plan.targets}
    kept, deselected = [], []
    for item in items:
        if (
            item.get_closest_marker("runner_release")
            and base_nodeid(item.nodeid) in selected
        ):
            kept.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
    config._release_reporter = ReleaseReporter(
        target=target,
        selection=plan,
        artifacts_dir=e2e_config.test.artifacts_dir,
        provenance={
            "run_id": e2e_config.run_id,
            "run_url": e2e_config.run_url,
            "triggered_by": e2e_config.triggered_by,
            "gpustack_git_sha": _repo_git_sha(),
            "selection_expression": config.getoption("-m") or "",
        },
    )
    config._release_reporter.set_selection_evidence([item.nodeid for item in kept])


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Apply release selection after pytest's requested-scope filters."""
    _deselect_soak(config, items)

    for item in items:
        item.add_marker(allure.epic(ALLURE_EPIC))
        # The directory mapping is a fallback: a test that already declares
        # an explicit feature keeps it alone, so one story never appears
        # under two features in the Behaviors report.
        has_feature = any(
            m.kwargs.get("label_type") == LabelType.FEATURE
            for m in item.iter_markers(ALLURE_LABEL_MARK)
        )
        if not has_feature:
            for part in item.path.parts:
                feature = DIR_TO_ALLURE_FEATURE.get(part)
                if feature:
                    item.add_marker(allure.feature(feature))
                    break

    _configure_release_selection(config, items)

    gpu_types = _resolve_gpu_types(config)
    platforms = platforms_for_gpu_types(",".join(gpu_types))
    edition = _resolve_edition(config)

    allowed_markers = {m for t in gpu_types for m in GPU_TYPE_MARKERS.get(t, [])}

    skip_gpu = pytest.mark.skip(
        reason=f"Not applicable for GPU type: {','.join(gpu_types)}"
    )
    skip_enterprise = pytest.mark.skip(
        reason=f"Enterprise-edition feature test (edition: {edition})"
    )

    for item in items:
        # Check if test has GPU type markers
        item_markers = [m.name for m in item.iter_markers()]

        # Skip enterprise-only suites on the community edition; the
        # enterprise edition runs every test
        if edition != "enterprise" and (
            ENTERPRISE_MARKERS & set(item_markers)
            or ENTERPRISE_SUITE_DIRS & set(item.path.parts)
        ):
            item.add_marker(skip_enterprise)

        has_gpu_marker = any(m in item_markers for m in GPU_SPECIFIC_MARKERS)

        if has_gpu_marker:
            # Check if any allowed marker is present
            if not any(m in allowed_markers for m in item_markers):
                item.add_marker(skip_gpu)

        # Skip backends none of the configured platforms support
        for marker, backend in MARKER_TO_BACKEND.items():
            if marker in item_markers and not backend_supported_on_any(
                backend, platforms
            ):
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"{backend} is not supported on platform(s) "
                        f"{','.join(platforms) or ','.join(gpu_types)}"
                    )
                )
                break

        # Skip tests that exclude any of the configured GPU types
        skip_marker = item.get_closest_marker("skip_gpu_types")
        if skip_marker:
            excluded = {str(t).strip().lower() for t in skip_marker.args}
            unknown = excluded - set(GPU_TYPE_MARKERS)
            if not excluded or unknown:
                raise pytest.UsageError(
                    f"Invalid skip_gpu_types on {item.nodeid}: "
                    f"{sorted(unknown) or 'no arguments'} "
                    f"(expected any of: {', '.join(GPU_TYPE_MARKERS)})"
                )
            matched = [t for t in gpu_types if t in excluded]
            if matched:
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"Not applicable for GPU type: {','.join(matched)}"
                    )
                )


def _gpu_type_param_id(config) -> str:
    """Single parametrize id for the configured gpu type(s).

    A heterogeneous cluster runs each test once against the whole cluster,
    so mixed types collapse into one joined id instead of one param per
    type.
    """
    return "-".join(_resolve_gpu_types(config))


def pytest_generate_tests(metafunc):
    """Parametrize every test with the effective gpu type.

    allure-pytest derives historyId from the test's full name plus its
    parametrize parameters, so without this the same case run under
    different --gpu-type values collides in the shared alluredir and the
    report keeps only the latest run. With the parameter, runs on
    different GPU types land as distinct records (e.g. test_x[nvidia] and
    test_x[ascend]) that Allure can also filter by.
    """
    if "gpu_type" in metafunc.fixturenames:
        gpu_type_id = _gpu_type_param_id(metafunc.config)
        metafunc.parametrize(
            "gpu_type",
            [gpu_type_id],
            indirect=True,
            scope="session",
            ids=[gpu_type_id],
        )
    # Only a soak.targets config parametrizes; a legacy config keeps the
    # unparametrized test id, so its Allure history continues.
    if "soak_target" in metafunc.fixturenames:
        names = _soak_target_ids(metafunc.config)
        if names is not None:
            metafunc.parametrize(
                "soak_target", names, indirect=True, scope="session", ids=names
            )


def _soak_target_ids(pytest_config) -> Optional[list]:
    """Target names to parametrize with, or None outside targets mode."""
    config = _effective_e2e_config(pytest_config)
    targets = getattr(config, "_soak_targets", None)
    if targets is None:
        return None
    return [target.name for target in targets]


@pytest.fixture(scope="session")
def gpu_type(request) -> str:
    """Effective GPU type under test, e.g. "nvidia" or "nvidia-ascend".

    Parametrized indirectly via pytest_generate_tests; tests may request
    it to branch on the GPU type at runtime.
    """
    return request.param


@pytest.fixture(scope="session", autouse=True)
def _stamp_gpu_type(gpu_type: str) -> str:
    """Pull the gpu_type fixture into every test's parametrization.

    autouse puts gpu_type in metafunc.fixturenames for all tests, which is
    what lets pytest_generate_tests stamp the type into every test id
    without each test having to declare the argument.
    """
    return gpu_type


def _apply_target_overrides(config: E2EConfig, getoption) -> None:
    """Apply release target and runtime package CLI overrides."""
    if getoption("--release-validation"):
        config.release_validation = True
    if getoption("--run-id"):
        config.run_id = getoption("--run-id")
    if getoption("--run-url"):
        config.run_url = getoption("--run-url")
    if getoption("--triggered-by"):
        config.triggered_by = getoption("--triggered-by")
    if getoption("--runner-catalog-file"):
        config.runner_catalog_file = getoption("--runner-catalog-file")
    if getoption("--runner-catalog-sha256"):
        config.runner_catalog_sha256 = getoption("--runner-catalog-sha256")
    for attribute in (
        "engine",
        "engine_version",
        "accelerator",
        "accelerator_version",
        "accelerator_variant",
        "platform",
        "gpu_model",
        "compute_capability",
        "selection_mode",
        "runner_image",
        "host_driver_version",
        "host_runtime_version",
    ):
        option = "--target-" + attribute.replace("_", "-")
        value = getoption(option)
        if value is not None:
            setattr(config.target, attribute, value)
    for override in getoption("--expected-runtime-package") or []:
        key, sep, value = override.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(
                f"Invalid --expected-runtime-package {override!r} "
                "(expected PACKAGE=VERSION)"
            )
        config.target.expected_runtime_versions[key.strip()] = value.strip()


def _apply_e2e_cli_overrides(config: E2EConfig, getoption) -> None:
    if getoption("--test-mode"):
        config.test_mode = getoption("--test-mode")
    if getoption("--edition"):
        config.edition = getoption("--edition")
    if getoption("--gpustack-version"):
        config.docker.version = getoption("--gpustack-version")
    if getoption("--gpustack-image"):
        config.docker.image = getoption("--gpustack-image")
    if getoption("--gpustack-url"):
        config.server.url = getoption("--gpustack-url")
    if getoption("--gpustack-port"):
        config.docker.port = getoption("--gpustack-port")
    if getoption("--admin-password"):
        config.server.admin_password = getoption("--admin-password")
    if getoption("--api-key"):
        config.server.api_key = getoption("--api-key")
    if getoption("--gpu-type"):
        config.gpu.type = getoption("--gpu-type")
    _apply_target_overrides(config, getoption)
    for override in getoption("--backend-version") or []:
        key, sep, value = override.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(
                f"Invalid --backend-version {override!r} "
                "(expected BACKEND=VERSION, e.g. vLLM=v0.11.0)"
            )
        config.models.backend_versions[key.strip()] = value.strip()
    if getoption("--model-source"):
        config.models.source = getoption("--model-source")
    if getoption("--skip-cleanup"):
        config.test.cleanup = False
    _apply_soak_overrides(config, getoption)


def _effective_e2e_config(pytest_config) -> E2EConfig:
    cached = getattr(pytest_config, "_e2e_config", None)
    if cached is not None:
        return cached
    config = load_config(pytest_config.getoption("--e2e-config"))
    _prepare_soak_targets(config, pytest_config.getoption)
    _apply_e2e_cli_overrides(config, pytest_config.getoption)
    if config.release_validation:
        prepare_release_run(config)
    pytest_config._e2e_config = config
    return config


def _prepare_soak_targets(config: E2EConfig, getoption) -> None:
    """Resolve soak.targets into per-target configurations, or leave the
    legacy single-target path alone for configs without the section."""
    raw_soak = getattr(config, "_raw_soak", None) or {}
    # The key, not its truthiness: an explicit empty targets list is a
    # mistake to report, not a silent fall-back to the single-model path.
    if "targets" not in raw_soak:
        return
    try:
        targets = resolve_soak_targets(raw_soak)
        targets = filter_soak_targets(targets, getoption("--soak-target"))
    except ValueError as e:
        raise pytest.UsageError(f"Invalid soak targets configuration: {e}")
    stale_env = find_stale_env_overrides()
    if stale_env:
        raise pytest.UsageError(
            f"{', '.join(stale_env)} cannot be used with soak.targets: they "
            "would apply to every target. Put per-target values in the "
            "target's overrides"
        )
    if not targets:
        raise pytest.UsageError("--soak-target filtered out every soak target")
    config._soak_targets = targets
    recipes = ", ".join(f"{t.name}={t.recipe or 'defaults'}" for t in targets)
    logger.info(f"Soak targets: {', '.join(t.name for t in targets)} ({recipes})")


@pytest.fixture(scope="session")
def e2e_config(request) -> E2EConfig:
    """E2E test configuration shared by collection and fixtures."""
    return _effective_e2e_config(request.config)


@pytest.fixture(scope="session")
def soak_target(request, e2e_config: E2EConfig) -> SoakTargetSpec:
    """The model a soak run attaches to.

    One entry of soak.targets (parametrized, so every target gets its own
    test item and report), or the implicit single target of a targets-less
    config, whose deployment the scenario manages itself.
    """
    targets = getattr(request.config._e2e_config, "_soak_targets", None)
    if targets is None:
        return SoakTargetSpec.legacy_from(e2e_config)
    by_name = {target.name: target for target in targets}
    return by_name[request.param]


def _live_instance_prefixes(
    docker_manager: DockerManager, e2e_config: E2EConfig
) -> tuple:
    """Container-name prefixes of the model instances a running server
    reports; none when the server cannot be asked, so that its instance
    containers are then treated as leftovers like any other."""
    client = GPUStackClient(
        base_url=docker_manager.get_server_url(port=e2e_config.docker.port),
        admin_password=e2e_config.docker.bootstrap_password,
        verify_ssl=e2e_config.server.verify_ssl,
    )
    try:
        listed = client.list_model_instances().get("items", [])
    except Exception as e:
        logger.warning(
            f"Model instances of the running server not readable, its "
            f"instance containers are treated as leftovers: {e}"
        )
        return ()
    finally:
        client.close()
    return tuple(f"{instance['name']}-" for instance in listed if instance.get("name"))


def _apply_soak_overrides(config: E2EConfig, getoption) -> None:
    """Apply the --soak-* command line overrides (None means not given)."""
    targets = getattr(config, "_soak_targets", None)
    if targets is not None:
        # Targets mode: the shared soak section is dead config; the options
        # land on the resolved targets (or are rejected there).
        try:
            apply_global_cli_overrides(
                targets, {name: getoption(name) for name in GLOBAL_SOAK_OPTIONS}
            )
        except ValueError as e:
            raise pytest.UsageError(str(e))
        return
    if getoption("--soak-duration"):
        config.soak.duration = getoption("--soak-duration")
    # The numeric options are tested against None rather than for
    # truthiness, so that an explicit 0 is still applied.
    if getoption("--soak-replicas") is not None:
        config.soak.replicas = getoption("--soak-replicas")
    if getoption("--soak-concurrency") is not None:
        config.soak.concurrency = getoption("--soak-concurrency")
    if getoption("--soak-gpu-util") is not None:
        config.soak.gpu_memory_utilization = getoption("--soak-gpu-util")
    coverage = config.soak.coverage
    if getoption("--soak-coverage-kv-peak") is not None:
        coverage.kv_usage_peak = getoption("--soak-coverage-kv-peak")
    if getoption("--soak-coverage-preemptions") is not None:
        coverage.preemptions = getoption("--soak-coverage-preemptions")
    if getoption("--soak-coverage-inflight-ratio") is not None:
        coverage.inflight_ratio = getoption("--soak-coverage-inflight-ratio")


def _server_reachable(config: E2EConfig) -> bool:
    """Probe whether the configured GPUStack server answers health checks."""
    probe = GPUStackClient(
        base_url=config.server.url,
        timeout=5,
        verify_ssl=config.server.verify_ssl,
    )
    try:
        return probe.health_check()
    finally:
        probe.close()


def _ensure_shared_server(docker_manager: DockerManager, e2e_config: E2EConfig) -> str:
    """Bring the session-shared server container up and wait for readiness.

    Idempotent across the container's states: a running shared server is
    reused, a stopped one restarted, a missing one deployed against the
    persisted data directory, so the session fixture and any teardown
    that had to remove the stack converge on the same healthy server.
    Returns the container name. Failing startup is reported with the
    container logs; removing failed containers stays with the caller.
    """
    container_name = docker_manager._get_container_name(SHARED_SERVER_ROLE)
    status = docker_manager.get_container_status(container_name)
    if status == "running":
        logger.info(f"Reusing shared GPUStack server container: {container_name}")
    elif status is not None:
        logger.info(f"Restarting shared GPUStack server container: {container_name}")
        docker_manager.restart_container(container_name)
    else:
        runtime = e2e_config.docker.runtime
        if is_cpu_only(e2e_config.gpu.type):
            runtime = ""
        logger.info(
            f"Deploying shared GPUStack server container: {container_name} "
            f"(data dir: {e2e_config.docker.data_dir})"
        )
        if e2e_config.release_validation:
            # A persistent runner keeps a local gpustack/gpustack:dev tag;
            # release validation must not silently run that cached tag.
            docker_manager.pull_image()
        docker_manager.run_allinone(
            container_name=container_name,
            bootstrap_password=e2e_config.docker.bootstrap_password,
            data_dir=e2e_config.docker.data_dir,
            runtime=runtime,
            server_port=e2e_config.docker.port,
            env=dict(e2e_config.docker.env),
            extra_volumes=list(e2e_config.docker.extra_volumes),
        )

    # Point client-based tests at the deployed server. With a persisted data
    # directory the bootstrap password only applies on first deployment; a
    # reused server keeps the password stored in its data.
    e2e_config.server.url = docker_manager.get_server_url(port=e2e_config.docker.port)
    e2e_config.server.admin_password = e2e_config.docker.bootstrap_password
    e2e_config.server.api_key = ""

    wait_client = GPUStackClient(
        base_url=e2e_config.server.url,
        admin_password=e2e_config.server.admin_password,
        verify_ssl=e2e_config.server.verify_ssl,
    )
    try:
        wait_for_server_healthy(wait_client, timeout=e2e_config.docker.health_timeout)
        if not e2e_config.release_validation:
            worker = wait_for_any_worker_ready(
                wait_client, timeout=e2e_config.docker.health_timeout
            )
            logger.info(f"Worker {worker.get('name')} is ready for model deployment")
    except Exception:
        logs = docker_manager.get_container_logs(container_name, tail=100)
        logger.error(f"Shared server failed to become healthy, logs:\n{logs}")
        raise
    finally:
        wait_client.close()
    return container_name


@pytest.fixture(scope="session")
def gpustack_server(
    request: pytest.FixtureRequest,
    e2e_config: E2EConfig,
) -> Generator[None, None, None]:
    """Ensure a GPUStack server is available for client-based tests.

    Behavior depends on e2e_config.test_mode:
    - connect: use the configured server as-is.
    - deploy: deploy a session-shared all-in-one container via Docker.
    - auto: connect when the configured server is reachable, otherwise deploy.

    The deployed container mounts a persistent data directory and is reused
    (or restarted) on subsequent runs instead of being recreated, so server
    data persists across test sessions. Before reusing or deploying it, all
    other e2e containers are removed so leftover host-network deployments
    cannot hold its ports. It is left running after the session;
    remove it manually with `docker rm -f <prefix>-shared-server` when a fresh
    environment is needed.
    """
    if e2e_config.test_mode == "connect":
        yield
        return

    if e2e_config.test_mode == "auto" and _server_reachable(e2e_config):
        logger.info(f"Connecting to existing GPUStack at {e2e_config.server.url}")
        yield
        return

    # Docker is only required on the deploy path, so resolve the manager
    # lazily to keep connect mode usable on machines without Docker.
    docker_manager: DockerManager = request.getfixturevalue("docker_manager")

    # Leftover containers from previous sessions (e.g. an interrupted
    # upgrade or installation run) hold the host-network ports the shared
    # server needs, so clear them first. cleanup_all spares the shared
    # server itself, leaving the reuse/restart decision below intact, and
    # the instances a reused server still runs: their containers are the
    # server's to manage, and removing them makes it restart every one at
    # once, which on a shared GPU fails their cold starts.
    container_name = docker_manager._get_container_name(SHARED_SERVER_ROLE)
    status = docker_manager.get_container_status(container_name)
    if e2e_config.release_validation and status is not None:
        raise RuntimeError(
            f"Release container {container_name} already exists; "
            "use a new run_id or remove the leftover run"
        )
    if not e2e_config.release_validation:
        live = (
            _live_instance_prefixes(docker_manager, e2e_config)
            if status == "running"
            else ()
        )
        docker_manager.cleanup_all(spare_prefixes=live)

    try:
        _ensure_shared_server(docker_manager, e2e_config)
    except Exception:
        if e2e_config.release_validation:
            docker_manager.cleanup_all(
                include_shared=True,
                name_prefixes=(
                    f"{e2e_config.docker.container_prefix}-",
                    f"e2e-release-{e2e_config.run_id}-",
                ),
            )
        raise

    try:
        yield
    finally:
        if e2e_config.release_validation:
            docker_manager.cleanup_all(
                include_shared=True,
                name_prefixes=(
                    f"{e2e_config.docker.container_prefix}-",
                    f"e2e-release-{e2e_config.run_id}-",
                ),
            )
        else:
            logger.info(
                f"Shared GPUStack server container {container_name} left running "
                f"(data dir: {e2e_config.docker.data_dir})"
            )


@pytest.fixture(scope="session")
def gpustack_client(
    gpustack_server: None, e2e_config: E2EConfig
) -> Generator[GPUStackClient, None, None]:
    """GPUStack API client."""
    client = GPUStackClient(
        base_url=e2e_config.server.url,
        api_key=e2e_config.server.api_key,
        admin_password=e2e_config.server.admin_password,
        timeout=e2e_config.server.timeout,
        verify_ssl=e2e_config.server.verify_ssl,
    )

    yield client

    client.close()


@pytest.fixture(scope="session")
def ssh_executor(e2e_config: E2EConfig) -> SSHExecutor:
    """Executor running shell commands locally or on a remote host over SSH."""
    return SSHExecutor(
        ssh_host=e2e_config.ssh.host,
        ssh_port=e2e_config.ssh.port,
    )


@pytest.fixture(scope="session")
def docker_manager(e2e_config: E2EConfig, ssh_executor: SSHExecutor) -> DockerManager:
    """Docker manager."""
    return DockerManager(
        image=e2e_config.docker_image(),
        container_prefix=e2e_config.docker.container_prefix,
        cache_dir=e2e_config.docker.cache_dir,
        runtime=e2e_config.docker.runtime,
        use_sudo=e2e_config.docker.use_sudo,
        executor=ssh_executor,
    )


@pytest.fixture
def soak_docker(request) -> Optional[DockerManager]:
    """Docker manager of the host under test for the stability scenarios,
    or None where Docker is not available (host-side observation, container
    evidence and fault injection are then skipped)."""
    try:
        return request.getfixturevalue("docker_manager")
    except DockerError as e:
        logger.warning(f"Docker unavailable, host-side observation off: {e}")
        return None


def _resolve_release_runner(target) -> dict:
    from gpustack_runner import list_runners

    try:
        return resolve_runner(list_runners(), target)
    except TargetResolutionError:
        if target.selection_mode == "auto":
            raise
        return {
            "backend": target.accelerator,
            "backend_version": target.accelerator_version,
            "backend_variant": target.accelerator_variant,
            "service": target.service,
            "service_version": target.engine_version,
            "platform": target.platform,
            "docker_image": target.runner_image,
            "dependencies": target.expected_runtime_versions,
        }


def pytest_runtestloop(session):
    """Resolve release runner evidence before starting any test fixture."""
    reporter = getattr(session.config, "_release_reporter", None)
    if reporter is None or session.config.getoption("--collect-only"):
        return None
    if reporter.selection.problems:
        for problem in reporter.selection.problems:
            reporter.stop(ReleaseStatus.INCONCLUSIVE, problem.reason)
        return True
    if not reporter.selection.targets:
        if reporter.selection.excluded:
            reporter.stop(ReleaseStatus.UNSUPPORTED, "No supported release cases")
        else:
            reporter.stop(ReleaseStatus.INCONCLUSIVE, "No release cases were requested")
        return True
    target = prepare_release_run(_effective_e2e_config(session.config))
    try:
        runner = _resolve_release_runner(target)
        expected_runtime_packages(target, runner)
    except NoRunnerError as exc:
        reporter.stop(ReleaseStatus.NO_RUNNER, str(exc))
        return True
    except TargetResolutionError as exc:
        reporter.stop(ReleaseStatus.INCONCLUSIVE, str(exc))
        return True
    reporter.set_runner(runner)
    session.config._release_runner = runner
    return None


@pytest.fixture(scope="session", autouse=True)
def release_hardware_preflight(request, e2e_config: E2EConfig) -> None:
    if not e2e_config.release_validation:
        return
    reporter = request.config._release_reporter
    client = request.getfixturevalue("gpustack_client")
    result = wait_for_hardware(
        client,
        reporter.selection.targets,
        timeout=e2e_config.docker.health_timeout,
    )
    reporter.record_hardware(result)
    if result["status"] == "PASS":
        return
    status = ReleaseStatus(result["status"])
    reporter.stop(status, result["reason"])
    pytest.exit(result["reason"], returncode=1)


@pytest.fixture(scope="session", autouse=True)
def release_catalog_preflight(request, e2e_config: E2EConfig):
    """Inject the candidate runner catalog before any model deployment.

    The server must resolve runners from the candidate catalog, not the
    packaged one, or a PASS proves nothing about the candidate. The
    stored document is polled until its canonical hash equals the
    expected value; anything else stops the run as INCONCLUSIVE before
    a single model deploys. The candidate stays the effective source for
    the whole session — models deploy against it — and the server's own
    source configuration is restored at session teardown, after the last
    model is gone.
    """
    if not e2e_config.release_validation or not e2e_config.runner_catalog_file:
        yield
        return
    from e2e.utils.catalog_plan import catalog_sha256
    from e2e.utils.runner_catalog import (
        CatalogInjectionError,
        inject_runner_catalog,
        restore_runner_source,
        snapshot_runner_source,
    )

    reporter = request.config._release_reporter
    reporter.require_catalog()
    client = request.getfixturevalue("gpustack_client")
    content = Path(e2e_config.runner_catalog_file).read_text(encoding="utf-8")
    expected = e2e_config.runner_catalog_sha256 or catalog_sha256(json.loads(content))
    previous = snapshot_runner_source(client)
    stop_serving = None
    try:
        evidence, stop_serving = inject_runner_catalog(client, content, expected)
    except (CatalogInjectionError, OSError, ValueError) as exc:
        # The server may hold a half-written source; put its own back
        # before stopping the run. The loopback server stopped itself on
        # the failure path.
        restore_runner_source(client, previous)
        reporter.stop(ReleaseStatus.INCONCLUSIVE, f"Runner catalog injection: {exc}")
        pytest.exit(f"Runner catalog injection: {exc}", returncode=1)
    from e2e.utils.catalog_plan import installed_runner_package_version

    reporter.set_catalog_evidence(
        {
            **evidence,
            "package_version": installed_runner_package_version(),
        }
    )
    yield
    # The server may re-fetch the candidate URL at any moment; the
    # previous source goes back before the loopback server retires.
    restore_runner_source(client, previous)
    stop_serving()


@pytest.fixture(scope="session")
def release_validator(
    request,
    gpustack_client: GPUStackClient,
    e2e_config: E2EConfig,
) -> Optional[ReleaseValidator]:
    """Create the strict evidence collector for an isolated release run."""
    if not e2e_config.release_validation:
        return None
    docker_manager = request.getfixturevalue("docker_manager")
    target = prepare_release_run(e2e_config)
    validator = ReleaseValidator(
        client=gpustack_client,
        docker_manager=docker_manager,
        target=target,
        runner=request.config._release_runner,
        artifacts_dir=e2e_config.test.artifacts_dir,
        reporter=request.config._release_reporter,
        server_container=docker_manager._get_container_name(SHARED_SERVER_ROLE),
        server_image=e2e_config.docker_image(),
    )
    request.config._release_validator = validator
    return validator


@pytest.fixture(scope="session")
def model_helper(
    gpustack_client: GPUStackClient,
    release_validator: Optional[ReleaseValidator],
):
    """Model operation helper.

    Models the suite scaled to zero on a server it did not deploy itself
    get their original replica counts back at session teardown.
    """
    helper = ModelHelper(gpustack_client, release_validator=release_validator)
    yield helper
    helper.restore_stopped_models()


@pytest.fixture(scope="session")
def k8s_manager(e2e_config: E2EConfig) -> K8sManager:
    """Kubernetes manager."""
    return K8sManager(
        kubeconfig=e2e_config.worker.kubernetes.kubeconfig,
        namespace=e2e_config.worker.kubernetes.namespace,
    )


@pytest.fixture(scope="session")
def helm_cluster(e2e_config: E2EConfig) -> Generator[HelmCluster, None, None]:
    """k3s cluster the Helm suites install the chart on.

    Gated on the helm config section: provisioned once per session (script
    k3s install or an existing one on the host), then handed to the install,
    upgrade and GPU Service suites, each managing their own releases.
    """
    helm = e2e_config.helm
    if not helm.enabled:
        pytest.skip("helm suite not enabled (set helm.enabled in the e2e config)")
    cluster = HelmCluster(helm)
    try:
        cluster.ensure_ready()
    except Exception as exc:
        pytest.skip(f"helm cluster not usable: {exc}")
    yield cluster
    cluster.dispose(cleanup=e2e_config.test.cleanup)


def _ensure_shared_vllm_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
) -> tuple:
    """Single source of the shared vLLM model's deploy parameters and revival.

    The session fixture and the class-scoped ``live_shared_vllm_model``
    both resolve the model through this helper so the compatibility
    checks in ``get_or_deploy_model`` always see one identical parameter
    set. A model stopped to free a single GPU (replicas == 0) is scaled
    back and waited on; a model deleted alongside its server is
    redeployed. Returns the freshly fetched model info: a redeploy
    changes the model id, so callers must never cache an older dict.
    """
    model, created = model_helper.get_or_deploy_model(
        repo_id=e2e_config.models.default_model,
        source=e2e_config.models.source,
        name=model_name(e2e_config, "e2e-shared-vllm"),
        backend="vLLM",
        backend_version=resolve_backend_version(e2e_config, "vLLM"),
        replicas=1,
        wait=True,
        timeout=e2e_config.models.deploy_timeout,
    )
    wait_for_model_servable(gpustack_client, model["name"])
    return model, created


@pytest.fixture(scope="session")
def shared_vllm_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
) -> Generator[dict, None, None]:
    """Session-scoped shared vLLM model.

    Deploys the default model with vLLM backend once and shares it across
    all tests that only need a running model for read-only operations
    (inference, routing, benchmarking, etc). A model left over from a
    previous run is reused instead of redeployed, and only a model this
    fixture created is deleted on cleanup.

    This only guarantees the model was serving at session start: a route
    test that frees the single GPU with ``free_gpu_for`` stops it, and a
    server-restart scenario deletes it. Consumers that need it serving at
    their own time must use the class-scoped ``live_shared_vllm_model``.
    The dense-engine fixtures below carry the same exposure; the day they
    must survive route classes they should adopt the same live-fixture
    pattern rather than widening this one.
    """
    logger.info("Deploying shared vLLM model for session...")
    model, created = _ensure_shared_vllm_model(
        gpustack_client, model_helper, e2e_config
    )
    logger.info(f"Shared vLLM model ready: {model['name']} (id={model['id']})")

    yield model

    if created and e2e_config.test.cleanup:
        try:
            gpustack_client.delete_model(model["id"])
            logger.info("Cleaned up shared vLLM model")
        except Exception as e:
            logger.warning(f"Failed to cleanup shared vLLM model: {e}")


@pytest.fixture(scope="class")
def live_shared_vllm_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    shared_vllm_model,
) -> dict:
    """Class-scoped serving guarantee for the shared vLLM model.

    Re-resolves the shared model right before the consuming class needs
    it: a deployment stopped by ``free_gpu_for`` is scaled back up, a
    deployment deleted alongside its server is redeployed (and left for
    the next resolve to reuse; ownership stays with the session
    fixture's created flag). The session fixture only guarantees serving
    at session start, which single-GPU route tests invalidate.

    Must yield the freshly fetched dict returned by the helper: passing
    through the session fixture's cached dict would keep route targets
    pointing at a model id that a redeploy has already replaced.
    """
    model, _ = _ensure_shared_vllm_model(gpustack_client, model_helper, e2e_config)
    logger.info(
        f"Shared vLLM model serving for this class: {model['name']} "
        f"(id={model['id']})"
    )
    return model


def _dense_engine_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    backend: str,
    suffix: str,
) -> Generator[dict, None, None]:
    """Deploy the default dense model with one engine for the Dense matrix.

    The vLLM and SGLang arms are separate session fixtures built on this
    helper so a run selected with one engine's marker (e.g. -m "dense and
    vllm") instantiates exactly one deployment and never pulls in the
    other engine's model.
    """
    logger.info(f"Deploying dense {backend} model for session...")
    model, created = model_helper.get_or_deploy_model(
        repo_id=e2e_config.models.default_model,
        source=e2e_config.models.source,
        name=model_name(e2e_config, f"e2e-dense-{suffix}"),
        backend=backend,
        backend_version=resolve_backend_version(e2e_config, backend),
        replicas=1,
        wait=True,
        timeout=e2e_config.models.deploy_timeout,
    )
    wait_for_model_servable(gpustack_client, model["name"])
    logger.info(f"Dense {backend} model ready: {model['name']} (id={model['id']})")

    yield model

    if created and e2e_config.test.cleanup:
        try:
            gpustack_client.delete_model(model["id"])
            logger.info(f"Cleaned up dense {backend} model")
        except Exception as e:
            logger.warning(f"Failed to cleanup dense {backend} model: {e}")


@pytest.fixture(scope="session")
def dense_vllm_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
) -> Generator[dict, None, None]:
    """Session-scoped dense vLLM deployment of the Dense core matrix."""
    yield from _dense_engine_model(
        gpustack_client, model_helper, e2e_config, "vLLM", "vllm"
    )


@pytest.fixture(scope="session")
def dense_sglang_model(
    gpustack_client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
) -> Generator[dict, None, None]:
    """Session-scoped dense SGLang deployment of the Dense core matrix."""
    yield from _dense_engine_model(
        gpustack_client, model_helper, e2e_config, "SGLang", "sglang"
    )


@pytest.fixture(scope="function")
def cleanup_models(gpustack_client: GPUStackClient, e2e_config: E2EConfig):
    """
    Clean up models after test.

    Usage:
        def test_xxx(cleanup_models):
            cleanup_models.append(model_id)
    """
    model_ids = []

    yield model_ids

    if e2e_config.test.cleanup:
        for model_id in model_ids:
            try:
                gpustack_client.delete_model(model_id)
                logger.info(f"Cleaned up model: {model_id}")
            except Exception as e:
                logger.warning(f"Failed to cleanup model {model_id}: {e}")


@pytest.fixture(scope="function")
def cleanup_api_keys(gpustack_client: GPUStackClient, e2e_config: E2EConfig):
    """Clean up API keys after test."""
    key_ids = []

    yield key_ids

    if e2e_config.test.cleanup:
        for key_id in key_ids:
            try:
                gpustack_client.delete_api_key(key_id)
                logger.info(f"Cleaned up API key: {key_id}")
            except Exception as e:
                logger.warning(f"Failed to cleanup API key {key_id}: {e}")


@pytest.fixture(scope="function")
def cleanup_providers(gpustack_client: GPUStackClient, e2e_config: E2EConfig):
    """Clean up providers after test."""
    provider_ids = []

    yield provider_ids

    if e2e_config.test.cleanup:
        for provider_id in provider_ids:
            try:
                gpustack_client.delete_model_provider(provider_id)
                logger.info(f"Cleaned up provider: {provider_id}")
            except Exception as e:
                logger.warning(f"Failed to cleanup provider {provider_id}: {e}")


@pytest.fixture(scope="function")
def cleanup_routes(gpustack_client: GPUStackClient, e2e_config: E2EConfig):
    """Clean up routes after test."""
    route_ids = []

    yield route_ids

    if e2e_config.test.cleanup:
        for route_id in route_ids:
            try:
                gpustack_client.delete_model_route(route_id)
                logger.info(f"Cleaned up route: {route_id}")
            except Exception as e:
                logger.warning(f"Failed to cleanup route {route_id}: {e}")


def _attach_model_instance_logs(gpustack_client: GPUStackClient) -> None:
    """Attach every current model instance's logs to the active test."""
    instances = gpustack_client.list_model_instances()
    content = []
    for instance in instances.get("items", []):
        instance_name = instance.get("name", "unknown")
        content.append(f"\n=== Instance {instance['id']} ({instance_name}) ===\n")
        try:
            logs = gpustack_client.get_model_instance_logs(instance["id"])
            content.append(logs)
        except Exception as e:
            content.append(f"Failed to get logs: {e}\n")

    allure.attach(
        "".join(content) or "No model instances were present on the server.",
        name="Model instance logs",
        attachment_type=allure.attachment_type.TEXT,
    )


def _maybe_attach_failure_logs(item, rep, e2e_config: E2EConfig) -> None:
    """Capture instance logs on failure before fixture teardown deletes them.

    Runs from pytest_runtest_makereport: by fixture teardown time the
    model cleanup fixtures have already removed the instances, and the
    attachment lands on a fixture container instead of the test result.
    Only tests using gpustack_client own instances on that server.
    """
    try:
        if (
            not e2e_config.test.save_logs_on_failure
            or not rep.failed
            or rep.when not in ("setup", "call")
            or getattr(item, "_failure_logs_attached", False)
            or "gpustack_client" not in (getattr(item, "fixturenames", None) or [])
        ):
            return
        client = (getattr(item, "funcargs", None) or {}).get("gpustack_client")
        if client is None:
            return
        item._failure_logs_attached = True
        _attach_model_instance_logs(client)
    except Exception as e:
        logger.warning(f"Failed to attach failure logs: {e}")


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Record test results for failure logs and release classification."""
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)
    _maybe_attach_failure_logs(item, rep, _effective_e2e_config(item.config))
    reporter = getattr(item.config, "_release_reporter", None)
    if reporter is None:
        return
    reason = ""
    if rep.skipped:
        test_outcome = "skipped"
        if isinstance(rep.longrepr, tuple) and len(rep.longrepr) >= 3:
            reason = str(rep.longrepr[2])
        else:
            reason = str(rep.longrepr)
    elif rep.failed:
        test_outcome = "failed"
    elif hasattr(rep, "wasxfail"):
        test_outcome = "skipped"
        reason = "Unexpected pass of an expected-failure test"
    else:
        test_outcome = "passed"
    reporter.record_test(item.nodeid, rep.when, test_outcome, reason)


def _reconcile_release_junit(config, reporter: ReleaseReporter) -> None:
    """Fold the JUnit report into the trust decision and the artifacts."""
    xmlpath = junit_path_of(config)
    if xmlpath is None:
        return
    selected = list(reporter.provenance.get("selected_nodeids") or [])
    problem = reconcile_junit(xmlpath, selected, reporter.tests)
    if problem:
        reporter.record_reconciliation(problem)
    reporter.set_junit_evidence(str(xmlpath), problem)
    source = Path(xmlpath)
    if source.exists():
        artifacts = Path(reporter.artifacts_dir).resolve()
        if source.resolve().parent != artifacts:
            shutil.copy2(source, artifacts / "junit.xml")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Write the final release manifest and its Allure summary.

    trylast keeps this after the JUnit plugin has flushed its report, so
    the reconciliation reads the finished file; a release run then always
    carries a junit.xml inside its artifacts directory.
    """
    reporter = getattr(session.config, "_release_reporter", None)
    if reporter is None:
        return
    _reconcile_release_junit(session.config, reporter)
    summary = reporter.finish(exit_code=int(exitstatus))
    session.exitstatus = summary["exit_code"]
    logger.info(
        "Release manifest: %s/run-manifest.json (status=%s, trusted=%s)",
        reporter.artifacts_dir,
        summary["status"],
        summary["trusted"],
    )
    alluredir = session.config.getoption("--alluredir")
    if not alluredir:
        logger.warning("Allure release summary skipped: --alluredir is not configured")
        return
    try:
        write_release_summary(
            alluredir=alluredir,
            target_id=reporter.target.target_id,
            manifest=reporter.build_manifest(summary),
        )
        logger.info(
            "Release Allure summary: %s (status=%s)", alluredir, summary["status"]
        )
    except Exception:
        logger.exception("Failed to write the Allure release summary")
