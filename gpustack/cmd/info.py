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
        from gpustack_runtime.detector import detect_devices

        # Keep UUIDs and vendor-specific details such as network addresses
        # out of reports that operators may attach to a public issue.
        report["accelerators"] = [
            {
                "vendor": device.manufacturer.value,
                "name": device.name,
                "memory_mib": device.memory,
                "driver_version": device.driver_version,
                "runtime_version": device.runtime_version,
            }
            for device in detect_devices(fast=False, usage=False)
        ]
    except Exception as exc:
        # A missing driver must not prevent collecting the other diagnostics.
        report["accelerator_detection_error"] = type(exc).__name__
    print(json.dumps(report, indent=2, ensure_ascii=False))
