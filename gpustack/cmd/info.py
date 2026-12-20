"""Local diagnostics for a GPUStack installation."""

import argparse
import json
import os
import platform

from gpustack.extension import resolve_version_info


def setup_info_cmd(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "info", help="Print local system and accelerator information as JSON."
    )
    parser.set_defaults(func=run)


def _detect_accelerators():
    from gpustack_runtime.detector import supported_list

    # The runtime's aggregate probe suppresses individual failures in Auto mode.
    devices = []
    errors = set()
    for probe in supported_list():
        try:
            devices.extend(probe.detect(usage=False) or [])
        except Exception as exc:
            errors.add(type(exc).__name__)
    return devices, errors


def run(args: argparse.Namespace) -> None:
    import psutil

    version, commit = resolve_version_info()
    report = {
        "gpustack": version,
        "git_commit": commit,
        "python": platform.python_version(),
        "os": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
    }
    try:
        devices, errors = _detect_accelerators()

        # Keep UUIDs and vendor-specific details such as network addresses
        # out of reports that operators may attach to a public issue.
        report["accelerators"] = [
            {
                "vendor": device.manufacturer,
                "name": device.name,
                "memory_mib": device.memory,
                "driver_version": device.driver_version,
                "runtime_version": device.runtime_version,
            }
            for device in devices
        ]
        if errors:
            report["accelerator_detection_error"] = ", ".join(sorted(errors))
    except Exception as exc:
        # A missing driver must not prevent collecting the other diagnostics.
        report["accelerator_detection_error"] = type(exc).__name__
    print(json.dumps(report, indent=2, ensure_ascii=False))
