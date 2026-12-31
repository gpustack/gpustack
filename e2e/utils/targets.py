"""Release-target resolution against the GPUStack runner catalog."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import E2EConfig

_ENGINE_NAMES = {
    "vllm": "vLLM",
    "sglang": "SGLang",
    "mindie": "MindIE",
}
_ACCELERATORS_BY_GPU = {
    "nvidia": "cuda",
    "amd": "rocm",
    "ascend": "cann",
}
_PLATFORM_ALIASES = {
    "linux-amd64": "linux/amd64",
    "linux-x86_64": "linux/amd64",
    "linux-aarch64": "linux/arm64",
    "linux-arm64": "linux/arm64",
}


class TargetResolutionError(ValueError):
    """A release target cannot be resolved to one trustworthy runner."""


class NoRunnerError(TargetResolutionError):
    """No catalog runner matches the complete release coordinate."""


class AmbiguousRunnerError(TargetResolutionError):
    """More than one catalog runner matches the release coordinate."""


class RunnerEvidenceError(TargetResolutionError):
    """The selected runner lacks trustworthy image or package evidence."""


@dataclass
class EngineTarget:
    """A fully qualified engine, device stack and execution platform."""

    engine: str
    engine_version: Optional[str]
    accelerator: str
    accelerator_version: str = ""
    accelerator_variant: str = ""
    platform: str = ""
    gpu_model: str = ""
    compute_capability: str = ""
    selection_mode: str = "auto"
    runner_image: str = ""
    expected_runtime_versions: Dict[str, str] = field(default_factory=dict)
    host_driver_version: str = ""
    host_runtime_version: str = ""
    run_id: str = ""

    @property
    def service(self) -> str:
        return self.engine.lower()

    @property
    def target_id(self) -> str:
        parts = [
            self.engine.lower(),
            self.engine_version or "auto",
            self.accelerator + (self.accelerator_version or "auto"),
            self.accelerator_variant,
            self.gpu_model,
            self.platform.replace("/", "-"),
        ]
        return "-".join(_slug(part) for part in parts if part)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")


def _normalize_engine(value: str) -> str:
    return _ENGINE_NAMES.get(value.strip().lower(), value.strip())


def _normalize_platform(value: str) -> str:
    value = value.strip().lower()
    return _PLATFORM_ALIASES.get(value.replace("/", "-"), value)


def _configured_engine_version(config: E2EConfig, engine: str) -> Optional[str]:
    versions = config.models.backend_versions
    gpu_types = [v.strip().lower() for v in config.gpu.type.split(",") if v.strip()]
    for gpu_type in gpu_types:
        accelerator = _ACCELERATORS_BY_GPU.get(gpu_type)
        version = versions.get(f"{accelerator}_{engine}")
        if version:
            return version
    return versions.get(engine) or None


def engine_target(config: E2EConfig, backend: Optional[str] = None) -> EngineTarget:
    """Build a target from the explicit release coordinate or legacy config."""
    configured = config.target
    engine = _normalize_engine(configured.engine or backend or "")
    if backend and configured.engine and engine != _normalize_engine(backend):
        raise ValueError(
            f"Deployment backend {backend} does not match release target {engine}"
        )
    accelerator = configured.accelerator.strip().lower()
    if not accelerator:
        gpu_types = [v.strip().lower() for v in config.gpu.type.split(",") if v.strip()]
        accelerator = _ACCELERATORS_BY_GPU.get(gpu_types[0], "") if gpu_types else ""
    version = configured.engine_version or _configured_engine_version(config, engine)
    return EngineTarget(
        engine=engine,
        engine_version=version,
        accelerator=accelerator,
        accelerator_version=configured.accelerator_version.strip(),
        accelerator_variant=configured.accelerator_variant.strip().lower(),
        platform=_normalize_platform(configured.platform),
        gpu_model=configured.gpu_model.strip(),
        compute_capability=configured.compute_capability.strip(),
        selection_mode=configured.selection_mode.strip().lower() or "auto",
        runner_image=configured.runner_image.strip(),
        expected_runtime_versions=dict(configured.expected_runtime_versions),
        host_driver_version=configured.host_driver_version.strip(),
        host_runtime_version=configured.host_runtime_version.strip(),
        run_id=config.run_id.strip(),
    )


def validate_release_config(config: E2EConfig) -> EngineTarget:
    """Validate the settings required for a trusted release result."""
    target = engine_target(config)
    required = {
        "run_id": config.run_id.strip(),
        "target.engine": target.engine,
        "target.engine_version": target.engine_version or "",
        "target.accelerator": target.accelerator,
        "target.accelerator_version": target.accelerator_version,
        "target.platform": target.platform,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError("Release validation requires " + ", ".join(missing))
    if config.test_mode != "deploy":
        raise ValueError("Release validation requires test_mode=deploy")
    if target.selection_mode not in ("auto", "pinned-image"):
        raise ValueError("target.selection_mode must be auto or pinned-image")
    if target.selection_mode == "pinned-image" and not target.runner_image:
        raise ValueError("target.runner_image is required in pinned-image mode")
    return target


def prepare_release_run(config: E2EConfig) -> EngineTarget:
    """Validate once and give every release run isolated names and state."""
    target = validate_release_config(config)
    if getattr(config, "_release_prepared", False):
        return target
    suffix = _slug(config.run_id)
    if not suffix:
        raise ValueError("run_id must contain letters, digits, dots, _ or -")
    config.run_id = suffix
    target.run_id = suffix
    config.docker.container_prefix = f"{config.docker.container_prefix}-{suffix}"
    config.docker.data_dir = str(Path(config.docker.data_dir) / suffix)
    config.test.artifacts_dir = str(
        Path(config.test.artifacts_dir) / target.target_id / suffix
    )
    config._release_prepared = True
    return target


def _runner_dict(runner) -> dict:
    if isinstance(runner, dict):
        return dict(runner)
    names = (
        "backend",
        "backend_version",
        "backend_variant",
        "service",
        "service_version",
        "platform",
        "docker_image",
        "dependencies",
        "deprecated",
    )
    return {name: getattr(runner, name, None) for name in names}


def resolve_runner(runners: List, target: EngineTarget) -> dict:
    """Resolve exactly one runner by its complete natural key."""
    expected = {
        "backend": target.accelerator,
        "backend_version": target.accelerator_version,
        "backend_variant": target.accelerator_variant,
        "service": target.service,
        "service_version": target.engine_version,
        "platform": target.platform,
    }
    matches = []
    for item in runners:
        runner = _runner_dict(item)
        # A catalog may keep a deprecated entry beside its replacement; a
        # release never validates against an image the team has retired.
        if runner.get("deprecated"):
            continue
        runner["backend_variant"] = runner.get("backend_variant") or ""
        if all(runner.get(key) == value for key, value in expected.items()):
            matches.append(runner)
    if not matches:
        raise NoRunnerError(f"No runner matches {target.target_id}: {expected}")
    if len(matches) > 1:
        raise AmbiguousRunnerError(
            f"Multiple runners match {target.target_id}: {expected}"
        )
    resolved = matches[0]
    if target.runner_image and resolved.get("docker_image") != target.runner_image:
        raise RunnerEvidenceError(
            f"Runner image mismatch for {target.target_id}: "
            f"expected {target.runner_image}, catalog has {resolved.get('docker_image')}"
        )
    return resolved


def expected_runtime_packages(target: EngineTarget, runner: dict) -> Dict[str, str]:
    """Return exact package versions that the selected image must contain."""
    if target.expected_runtime_versions:
        return dict(target.expected_runtime_versions)
    dependencies = runner.get("dependencies")
    if not dependencies:
        raise RunnerEvidenceError(
            f"Runner {runner.get('docker_image', '')} has no dependencies; "
            "configure target.expected_runtime_versions explicitly"
        )
    required = []
    if target.engine == "vLLM":
        required.append("vllm")
        if target.accelerator == "cann":
            required.append("vllm-ascend")
    elif target.engine == "SGLang":
        required.append("sglang")
    missing = [name for name in required if name not in dependencies]
    if missing:
        raise RunnerEvidenceError(
            f"Runner dependencies miss required packages: {', '.join(missing)}"
        )
    return dict(dependencies)
