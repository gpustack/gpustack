import json
import sys
from unittest.mock import Mock

import pytest
from gpustack_runtime import detector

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
    detect = Mock(return_value=[device])
    monkeypatch.setattr(detector, "detect_devices", detect)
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
    detect.assert_called_once_with(fast=False, usage=False)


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
    monkeypatch.setattr(detector, "detect_devices", Mock(return_value=devices))
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert [item["vendor"] for item in report["accelerators"]] == vendors


def test_info_preserves_system_details_on_detection_error(monkeypatch, capsys):
    monkeypatch.setattr(
        detector, "detect_devices", Mock(side_effect=OSError("private detail"))
    )
    monkeypatch.setattr(sys, "argv", ["gpustack", "info"])
    main()
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["accelerator_detection_error"] == "OSError"
    assert report["python"]
    assert "private detail" not in output
