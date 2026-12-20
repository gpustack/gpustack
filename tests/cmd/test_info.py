import json
import sys
from unittest.mock import Mock

import pytest
from gpustack_runtime import detector, envs

from gpustack.cmd import info
from gpustack.main import main


def test_info_reports_local_devices_without_identifiers(monkeypatch, capsys):
    device = detector.Device(
        manufacturer=detector.ManufacturerEnum.NVIDIA,
        name="Example",
        uuid="private-id",
        memory=8192,
        driver_version="123",
        runtime_version="12.8",
        appendix={"roce_ip": "192.0.2.1"},
    )
    probe = Mock()
    probe.detect.return_value = [device]
    monkeypatch.setattr(detector, "supported_list", lambda: [probe])
    monkeypatch.setattr(info, "resolve_version_info", lambda: ("build", "commit"))
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["gpustack"] == "build"
    assert report["git_commit"] == "commit"
    assert report["accelerators"] == [
        {
            "name": "Example",
            "vendor": "nvidia",
            "memory_mib": 8192,
            "driver_version": "123",
            "runtime_version": "12.8",
        }
    ]
    probe.detect.assert_called_once_with(usage=False)


@pytest.mark.parametrize(
    "devices, vendors",
    [
        (None, []),
        (
            [
                detector.Device(manufacturer=detector.ManufacturerEnum.NVIDIA),
                detector.Device(manufacturer="amd"),
                detector.Device(manufacturer=None),
            ],
            ["nvidia", "amd", None],
        ),
    ],
)
def test_info_preserves_partial_device_results(monkeypatch, capsys, devices, vendors):
    probe = Mock()
    probe.detect.return_value = devices
    monkeypatch.setattr(detector, "supported_list", lambda: [probe])
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert [item["vendor"] for item in report["accelerators"]] == vendors
    assert "accelerator_detection_error" not in report


@pytest.mark.parametrize("mode, vendors", [("Auto", ["amd"]), ("nvidia", [])])
def test_info_reports_failed_probe_without_losing_devices(
    monkeypatch, capsys, mode, vendors
):
    monkeypatch.setattr(envs, "GPUSTACK_RUNTIME_DETECT", mode)
    monkeypatch.setattr(envs, "GPUSTACK_RUNTIME_DETECT_INFO_CACHE_TTL", 0)
    nvidia = detector.NVIDIADetector()
    nvidia.is_supported = Mock(return_value=True)
    nvidia.detect_info = Mock(side_effect=OSError("private detail"))
    amd = detector.AMDDetector()
    amd.is_supported = Mock(return_value=mode == "Auto")
    amd.detect_info = Mock(return_value=[detector.Device(manufacturer="amd")])
    monkeypatch.setattr(detector, "_DETECTORS", [nvidia, amd])
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["accelerator_detection_error"] == "OSError"
    assert "private detail" not in output
    assert [item["vendor"] for item in report.get("accelerators", [])] == vendors


def test_info_reports_all_probe_errors_without_messages(monkeypatch, capsys):
    probes = [Mock(), Mock()]
    probes[0].detect.side_effect = RuntimeError("sensitive detail")
    probes[1].detect.side_effect = OSError("private detail")
    monkeypatch.setattr(detector, "supported_list", lambda: probes)
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["accelerators"] == []
    assert report["accelerator_detection_error"] == "OSError, RuntimeError"
    assert "detail" not in output


def test_info_preserves_system_details_on_detection_error(monkeypatch, capsys):
    monkeypatch.setattr(
        detector, "supported_list", Mock(side_effect=OSError("private detail"))
    )
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["accelerator_detection_error"] == "OSError"
    assert report["python"]
    assert "private detail" not in output
