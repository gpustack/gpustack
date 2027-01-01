"""Trusted release evidence for models, runners and worker hosts."""

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import allure

from .observe import run_containers
from .release_matrix import ExecutionTarget
from .release_report import ReleaseReporter
from .targets import EngineTarget, expected_runtime_packages

logger = logging.getLogger(__name__)

_RUNTIME_PROBE = """
import importlib.metadata
import json
import sys
packages = json.loads(sys.argv[1])
versions = {}
for name, candidates in packages.items():
    for candidate in candidates:
        try:
            versions[name] = importlib.metadata.version(candidate)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
print(json.dumps(versions))
"""


def _package_candidates(name: str, accelerator_version: str) -> List[str]:
    """Return distribution names accepted for one catalog dependency."""
    if name == "mooncake-transfer-engine":
        major = accelerator_version.split(".", 1)[0]
        # Runner images install a platform-suffixed variant wheel: the CUDA
        # one carries the CUDA major (mooncake-transfer-engine-cuda13), the
        # ROCm one is version-less (mooncake-transfer-engine-rocm) and the
        # Ascend one is npu-suffixed (mooncake-transfer-engine-npu). The
        # catalog declares the canonical name for every platform. Suffixed
        # variants come first: images may also carry a bare base wheel as a
        # transitive dependency at a different version than the variant the
        # catalog pin refers to.
        return [f"{name}-npu", f"{name}-rocm", f"{name}-cuda{major}", name]
    return [name]


def _same_version(actual: Optional[str], expected: str) -> bool:
    return actual is not None and actual.strip().removeprefix(
        "v"
    ) == expected.strip().removeprefix("v")


def _architecture(value: str) -> str:
    return {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get((value or "").lower(), (value or "").lower())


def _cann_variant(device: dict) -> str:
    arch_family = device.get("arch_family") or ""
    if not arch_family:
        return ""
    from gpustack_runtime.detector.ascend import get_ascend_cann_variant

    return (get_ascend_cann_variant(arch_family) or "").lower()


def _device_evidence(device: dict) -> dict:
    return {
        "uuid": device.get("uuid"),
        "name": device.get("name"),
        "type": device.get("type"),
        "arch_family": device.get("arch_family"),
        "driver_version": device.get("driver_version"),
        "runtime_version": device.get("runtime_version"),
        "compute_capability": device.get("compute_capability"),
    }


def match_worker_hardware(worker: dict, target: EngineTarget) -> dict:
    status = worker.get("status") or {}
    expected_os, expected_arch = target.platform.split("/", 1)
    kernel = status.get("kernel") or {}
    actual_os = kernel.get("name") or (status.get("os") or {}).get("name") or ""
    actual_arch = _architecture(kernel.get("architecture"))
    devices = []
    for device in status.get("gpu_devices") or []:
        variant = _cann_variant(device) if target.accelerator == "cann" else ""
        if device.get("type") != target.accelerator:
            continue
        if variant != target.accelerator_variant:
            continue
        if target.gpu_model and device.get("name") != target.gpu_model:
            continue
        if (
            target.compute_capability
            and device.get("compute_capability") != target.compute_capability
        ):
            continue
        if (
            target.host_driver_version
            and device.get("driver_version") != target.host_driver_version
        ):
            continue
        if (
            target.host_runtime_version
            and device.get("runtime_version") != target.host_runtime_version
        ):
            continue
        devices.append(_device_evidence(device))
    return {
        "worker_id": worker.get("id"),
        "worker_name": worker.get("name"),
        "hostname": status.get("hostname"),
        "platform": f"{actual_os.lower()}/{actual_arch}",
        "platform_matches": actual_os.lower() == expected_os
        and actual_arch == expected_arch,
        "devices": (
            devices
            if actual_os.lower() == expected_os and actual_arch == expected_arch
            else []
        ),
    }


def _inventory_issues(worker: dict, target: EngineTarget) -> List[str]:
    name = worker.get("name") or worker.get("id") or "<unknown>"
    status = worker.get("status")
    if not isinstance(status, dict):
        return [f"Worker {name} has no status inventory"]
    kernel = status.get("kernel") or {}
    issues = []
    if not kernel.get("name") or not kernel.get("architecture"):
        issues.append(f"Worker {name} has incomplete platform inventory")
    devices = status.get("gpu_devices")
    if not isinstance(devices, list):
        issues.append(f"Worker {name} has incomplete GPU inventory")
        return issues
    required_fields = {"type"}
    if target.accelerator == "cann" and target.accelerator_variant:
        required_fields.add("arch_family")
    if target.gpu_model:
        required_fields.add("name")
    if target.compute_capability:
        required_fields.add("compute_capability")
    if target.host_driver_version:
        required_fields.add("driver_version")
    if target.host_runtime_version:
        required_fields.add("runtime_version")
    for index, device in enumerate(devices):
        if not isinstance(device, dict):
            issues.append(f"Worker {name} GPU {index} is not an object")
            continue
        if device.get("type") != target.accelerator and device.get("type"):
            continue
        missing = [field for field in required_fields if not device.get(field)]
        if missing:
            issues.append(
                f"Worker {name} GPU {index} lacks fields: {', '.join(sorted(missing))}"
            )
    return issues


def inspect_hardware(client, targets: List[ExecutionTarget]) -> dict:
    if not targets:
        raise ValueError("Hardware inspection requires at least one execution target")
    target = targets[0].engine_target
    try:
        listed = client.list_workers()
        workers = listed.get("items")
        if not isinstance(workers, list):
            raise ValueError("worker response has no items list")
    except Exception as exc:
        return {
            "status": "INCONCLUSIVE",
            "reason": f"Worker inventory is unavailable: {exc}",
            "workers": [],
            "ready_workers": 0,
            "missing": [],
        }
    issues = []
    evidence = []
    ready = []
    for index, worker in enumerate(workers):
        if not isinstance(worker, dict):
            issues.append(f"Worker {index} is not an object")
        elif worker.get("state") == "ready":
            ready.append(worker)
    try:
        for worker in ready:
            issues.extend(_inventory_issues(worker, target))
            evidence.append(match_worker_hardware(worker, target))
    except Exception as exc:
        issues.append(f"Worker inventory cannot be interpreted: {exc}")
    if issues:
        return {
            "status": "INCONCLUSIVE",
            "reason": "; ".join(issues),
            "workers": evidence,
            "ready_workers": len(ready),
            "missing": [],
        }
    missing = []
    for execution_target in targets:
        required = execution_target.hardware
        total = sum(len(worker["devices"]) for worker in evidence)
        per_worker = max((len(worker["devices"]) for worker in evidence), default=0)
        if total < required.min_gpus or per_worker < required.min_gpus_per_worker:
            missing.append(
                {
                    "case_id": execution_target.case_id,
                    "required": asdict(required),
                    "actual": {"min_gpus": total, "min_gpus_per_worker": per_worker},
                }
            )
    status = "NO_HARDWARE" if missing else "PASS"
    reason = "; ".join(
        f"{item['case_id']} requires {item['required']}, got {item['actual']}"
        for item in missing
    )
    return {
        "status": status,
        "reason": reason,
        "workers": evidence,
        "ready_workers": len(ready),
        "missing": missing,
    }


def wait_for_hardware(
    client, targets: List[ExecutionTarget], timeout: int = 300, interval: int = 10
) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        result = inspect_hardware(client, targets)
        if result["status"] == "PASS":
            return result
        if result["status"] == "NO_HARDWARE" and result["ready_workers"]:
            return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return result
        time.sleep(min(interval, remaining))


class ReleaseValidator:
    """Validate every deployed instance and write a secret-free run manifest."""

    def __init__(
        self,
        client,
        docker_manager,
        target: EngineTarget,
        artifacts_dir: str,
        runner: Optional[dict] = None,
        reporter: Optional[ReleaseReporter] = None,
        server_container: str = "",
        server_image: str = "",
    ):
        self.client = client
        self.docker_manager = docker_manager
        self.target = target
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.reporter = reporter
        self.server_container = server_container
        self.expected_server_image = server_image
        self.expected_runtime_versions = expected_runtime_packages(target, runner or {})
        self.models: List[dict] = []
        self._workers = None
        self._record_server_evidence()
        self._write_manifest()

    def _record_server_evidence(self) -> None:
        """Attach the shared server's image evidence to the manifest.

        An inspection failure becomes a provenance problem decided later
        (INCONCLUSIVE); raising here would turn a fixture setup error into
        a test FAIL and hide the real verdict.
        """
        if self.reporter is None or not self.server_container:
            return
        evidence = {
            "server_container": self.server_container,
            "server_image_expected": self.expected_server_image,
        }
        try:
            inspected = self.docker_manager.inspect_container(self.server_container)
        except Exception as exc:
            evidence["server_image_error"] = str(exc)
            self.reporter.set_server_evidence(evidence)
            return
        actual = inspected.get("image") or ""
        evidence.update(
            {
                "server_image_id": inspected.get("image_id", ""),
                "server_image_digest": inspected.get("image_digest", ""),
            }
        )
        if self.expected_server_image and actual != self.expected_server_image:
            # Leave server_image empty so the final decision becomes
            # INCONCLUSIVE instead of trusting an unexpected build.
            evidence["server_image_error"] = (
                f"expected {self.expected_server_image}, actual {actual}"
            )
        else:
            evidence["server_image"] = actual
        self.reporter.set_server_evidence(evidence)

    def _worker_map(self) -> Dict[int, dict]:
        if self._workers is None:
            self._workers = {
                worker["id"]: worker
                for worker in self.client.list_workers().get("items", [])
            }
        return self._workers

    def _host_evidence(self, instance: dict) -> dict:
        worker = self._worker_map().get(instance.get("worker_id"))
        if worker is None:
            raise AssertionError(f"Instance {instance['name']} has no worker evidence")
        matched = match_worker_hardware(worker, self.target)
        if not matched["platform_matches"]:
            raise AssertionError(
                f"Host platform mismatch: expected {self.target.platform}, "
                f"actual {matched['platform']}"
            )
        if not matched["devices"]:
            raise AssertionError(
                f"No host device matches {self.target.target_id} on worker "
                f"{worker.get('name')}"
            )
        matched.pop("platform_matches")
        return matched

    def _container_evidence(self, instance: dict) -> dict:
        listed = "\n".join(self.docker_manager.list_container_names())
        containers = run_containers(listed, instance["name"])
        if len(containers) != 1:
            raise AssertionError(
                f"Expected one local engine container for {instance['name']}, "
                f"found {containers}"
            )
        container = containers[0]
        inspected = self.docker_manager.inspect_container(container)
        expected_image = self.target.runner_image or (self.runner or {}).get(
            "docker_image"
        )
        actual_image = inspected.get("image")
        image_matches = actual_image == expected_image
        if not image_matches and actual_image.startswith("sha256:"):
            image_matches = (
                self.docker_manager.get_image_id(expected_image) == actual_image
            )
        if not image_matches:
            raise AssertionError(
                f"Instance {instance['name']} image mismatch: "
                f"expected {expected_image}, actual {actual_image}"
            )

        result = self.docker_manager.exec_command(
            container,
            [
                "python",
                "-c",
                _RUNTIME_PROBE,
                json.dumps(
                    {
                        name: _package_candidates(name, self.target.accelerator_version)
                        for name in self.expected_runtime_versions
                    }
                ),
            ],
        )
        if result.returncode != 0:
            raise AssertionError(
                f"Runtime probe failed for {instance['name']}: {result.stderr}"
            )
        try:
            actual_versions = json.loads(result.stdout.strip())
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"Runtime probe returned invalid JSON for {instance['name']}"
            ) from exc
        mismatches = {
            name: {"expected": expected, "actual": actual_versions.get(name)}
            for name, expected in self.expected_runtime_versions.items()
            if actual_versions.get(name) != expected
        }
        if mismatches:
            raise AssertionError(
                f"Instance {instance['name']} runtime version mismatch: {mismatches}"
            )
        return {
            "container": container,
            "image": inspected.get("image"),
            "image_id": inspected.get("image_id", ""),
            "image_digest": inspected.get("image_digest", ""),
            "runtime_versions": actual_versions,
            "engine_check": "passed",
        }

    def validate_model(self, model: dict) -> dict:
        """Validate a ready model and all of its engine instances."""
        record = {
            "model_id": model.get("id"),
            "model_name": model.get("name"),
            "backend": model.get("backend"),
            "backend_version": model.get("backend_version"),
            "source": model.get("source"),
            "huggingface_repo_id": model.get("huggingface_repo_id"),
            "model_scope_model_id": model.get("model_scope_model_id"),
            "trusted": False,
            "instances": [],
        }
        try:
            if model.get("backend") != self.target.engine:
                raise AssertionError(
                    f"Model backend mismatch: expected {self.target.engine}, "
                    f"actual {model.get('backend')}"
                )
            if not _same_version(
                model.get("backend_version"), self.target.engine_version
            ):
                raise AssertionError(
                    f"Model backend_version mismatch: expected "
                    f"{self.target.engine_version}, actual {model.get('backend_version')}"
                )
            instances = self.client.list_model_instances(model_id=model["id"]).get(
                "items", []
            )
            if not instances:
                raise AssertionError(f"Model {model['name']} has no instances")
            for instance in instances:
                item = {
                    "instance_id": instance.get("id"),
                    "instance_name": instance.get("name"),
                    "role": instance.get("role"),
                    "backend": instance.get("backend"),
                    "backend_version": instance.get("backend_version"),
                    "engine_check": (
                        "not_applicable"
                        if instance.get("role") == "router"
                        else "pending"
                    ),
                }
                record["instances"].append(item)
                if instance.get("role") == "router":
                    continue
                if instance.get("state") != "running":
                    raise AssertionError(f"Instance {instance['name']} is not running")
                if instance.get("backend") != self.target.engine or not _same_version(
                    instance.get("backend_version"), self.target.engine_version
                ):
                    raise AssertionError(
                        f"Instance {instance['name']} backend_version mismatch: "
                        f"expected {self.target.engine}/{self.target.engine_version}, "
                        f"actual {instance.get('backend')}/"
                        f"{instance.get('backend_version')}"
                    )
                item["host"] = self._host_evidence(instance)
                item.update(self._container_evidence(instance))
            record["trusted"] = True
        except Exception as exc:
            record["error"] = str(exc)
            self._record_model(record)
            self._attach_model_evidence(model.get("name"), record)
            raise
        self._record_model(record)
        self._attach_model_evidence(model.get("name"), record)
        return record

    def _attach_model_evidence(self, model_name: str, record: dict) -> None:
        try:
            allure.attach(
                json.dumps(record, indent=2, ensure_ascii=False),
                name=f"Trusted release evidence: {model_name}",
                attachment_type=allure.attachment_type.JSON,
            )
        except Exception as exc:
            logger.warning(
                "Failed to attach release evidence for %s: %s", model_name, exc
            )

    def _record_model(self, record: dict) -> None:
        self.models.append(record)
        if self.reporter is not None:
            self.reporter.record_model(record)
        else:
            self._write_manifest()

    def finish(self, exit_code: int, tests_run: int, tests_skipped: int) -> dict:
        """Write the final trust decision after pytest has finished."""
        if self.reporter is not None:
            return self.reporter.finish(exit_code)
        trust_errors = []
        if exit_code != 0:
            trust_errors.append(f"pytest exit code is {exit_code}")
        if tests_run <= 0:
            trust_errors.append("No executed tests")
        if tests_skipped:
            trust_errors.append(f"Skipped tests: {tests_skipped}")
        if not self.models:
            trust_errors.append("No validated models")
        if any(not model.get("trusted") for model in self.models):
            trust_errors.append("One or more models failed evidence validation")
        summary = {
            "exit_code": exit_code,
            "tests_run": tests_run,
            "tests_skipped": tests_skipped,
            "validated_models": len(self.models),
            "trusted": not trust_errors,
            "trust_errors": trust_errors,
        }
        self._write_manifest(summary)
        return summary

    def _write_manifest(self, summary: Optional[dict] = None) -> None:
        if self.reporter is not None:
            return
        manifest = {
            "schema_version": 1,
            "target": asdict(self.target),
            "runner": self.runner,
            "models": self.models,
            "summary": summary
            or {
                "trusted": False,
                "trust_errors": ["Run has not finished"],
            },
        }
        path = self.artifacts_dir / "run-manifest.json"
        path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
