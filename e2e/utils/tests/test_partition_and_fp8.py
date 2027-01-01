"""Unit tests for tagged iptables cleanup and ROCm FP8 gating."""

import subprocess
from types import SimpleNamespace

import pytest

from e2e.tests.model.test_model_deploy import _require_fp8_capable_gpu
from e2e.tests.stability import test_partition_recovery as partition_mod

PARTITION_COMMENT = partition_mod.PARTITION_COMMENT


class _IptablesExecutor:
    def __init__(self, rules_text):
        self.rules_text = rules_text
        self.deleted = []

    def run(self, command, sudo=None, timeout=None, check=None):
        if command[1] == "-S":
            return subprocess.CompletedProcess(
                command, 0, stdout=self.rules_text, stderr=""
            )
        if command[1] == "-D":
            self.deleted.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def test_iptables_rule_is_tagged_with_comment():
    commands = []

    class _Rec(_IptablesExecutor):
        def run(self, command, sudo=None, timeout=None, check=None):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    dm = SimpleNamespace(executor=_Rec(""))
    partition_mod.TestNetworkPartitionRecovery()._iptables(dm, "-I", "10.0.0.1", 8080)
    assert commands[0][:2] == ["iptables", "-I"]
    assert "--comment" in commands[0]
    assert PARTITION_COMMENT in commands[0]


def test_clear_partition_rules_removes_only_tagged_rules():
    tagged_rule = (
        "-A OUTPUT -d 10.0.0.1 -p tcp --dport 8080 "
        f"-m comment --comment {PARTITION_COMMENT} -j DROP"
    )
    rules = "\n".join(
        [
            "-P OUTPUT ACCEPT",
            tagged_rule,
            "-A OUTPUT -d 10.0.0.2 -p tcp --dport 8080 -j DROP",
        ]
    )
    executor = _IptablesExecutor(rules)

    partition_mod._clear_partition_rules(SimpleNamespace(executor=executor))

    assert len(executor.deleted) == 1
    assert "10.0.0.1" in executor.deleted[0]
    assert "10.0.0.2" not in executor.deleted[0]


def _client_with_devices(devices):
    return SimpleNamespace(
        list_workers=lambda: {
            "items": [{"status": {"gpu_devices": devices}}],
        }
    )


@pytest.mark.parametrize(
    "devices",
    [
        [
            {
                "vendor": "amd",
                "type": "rocm",
                "compute_capability": "gfx950",
            }
        ],
        [{"compute_capability": "gfx1100"}],
    ],
)
def test_rocm_gfx_compute_capability_does_not_skip_fp8(devices):
    _require_fp8_capable_gpu(_client_with_devices(devices), min_capability=8.9)


def test_low_cuda_compute_capability_still_skips_fp8():
    devices = [{"type": "cuda", "compute_capability": "7.5"}]
    with pytest.raises(pytest.skip.Exception):
        _require_fp8_capable_gpu(_client_with_devices(devices), min_capability=8.9)


def test_high_cuda_compute_capability_does_not_skip_fp8():
    devices = [{"type": "cuda", "compute_capability": "9.0"}]
    _require_fp8_capable_gpu(_client_with_devices(devices), min_capability=8.9)
