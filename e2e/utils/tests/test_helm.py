"""Unit tests for helm cleanup targeting and ownership refusal.

The cleanup walks cluster objects annotated with the release name; these
tests pin that it only ever deletes the configured namespace, refuses a
release the suite did not install, and defers force-finalization until a
namespace is demonstrably stuck.
"""

import json
import subprocess

import pytest

from e2e.utils.config import HelmConfig
from e2e.utils.helm import HelmCluster, HelmClusterError


class _StubExecutor:
    """Records commands and answers from a scripted cluster state.

    Finalization clears the scripted namespace, the way the real finalize
    subresource removes a stuck namespace object.
    """

    def __init__(self, listings=None, namespace_exists=False):
        self.commands = []
        self.listings = listings or {}
        self.namespace_exists = namespace_exists

    def run(self, command, timeout=None, check=None, sudo=None, input=None):
        self.commands.append(command)
        if any("finalize" in part for part in command):
            self.namespace_exists = False
        if "helm" in command:
            argv = command[command.index("helm") + 1 :]
            key = "helm:list selector" if "--selector" in argv else "helm:list"
            body = self.listings.get(key, "[]")
            return subprocess.CompletedProcess(command, 0, stdout=body, stderr="")
        if "kubectl" in command:
            argv = command[command.index("kubectl") + 1 :]
            if argv[0] == "get":
                kind = argv[1]
                if kind == "namespace":
                    if self.namespace_exists:
                        return subprocess.CompletedProcess(
                            command, 0, stdout='{"kind":"Namespace"}', stderr=""
                        )
                    return subprocess.CompletedProcess(
                        command, 1, stdout="", stderr="NotFound"
                    )
                body = self.listings.get(
                    "get:" + kind, json.dumps({"items": self.listings.get(kind, [])})
                )
                return subprocess.CompletedProcess(command, 0, stdout=body, stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def _cluster(executor, **config_overrides):
    config = HelmConfig()
    for key, value in config_overrides.items():
        setattr(config, key, value)
    cluster = object.__new__(HelmCluster)
    cluster.config = config
    cluster.executor = executor
    cluster.ops_sudo = False
    return cluster


def _annotated(name, namespace):
    return {
        "metadata": {
            "name": name,
            "namespace": namespace,
            "annotations": {"meta.helm.sh/release-name": "gpustack-server"},
        }
    }


def _namespace_deletes(executor):
    return [
        cmd
        for cmd in executor.commands
        if "kubectl" in cmd and "delete" in cmd and "namespace" in cmd
    ]


def test_cleanup_targets_only_the_configured_namespace():
    # Release-annotated leftovers live in other namespaces (kueue's
    # kube-system RoleBinding, and here one planted in ai-prod); the
    # namespace deletion must still address gpustack-system alone.
    executor = _StubExecutor(
        listings={
            "role": [_annotated("r-other", "ai-prod")],
            "rolebinding": [
                _annotated("rb-kueue", "kube-system"),
                _annotated("rb-ours", "gpustack-system"),
            ],
        }
    )

    _cluster(executor).cleanup_release()

    deletes = _namespace_deletes(executor)
    assert deletes, "expected a namespace deletion"
    for cmd in deletes:
        assert cmd[cmd.index("namespace") + 1] == "gpustack-system"
    assert any("rb-kueue" in cmd and "kube-system" in cmd for cmd in executor.commands)
    assert any("r-other" in cmd and "ai-prod" in cmd for cmd in executor.commands)


def test_cleanup_refuses_a_release_the_suite_did_not_install():
    executor = _StubExecutor(listings={"helm:list": '[{"name":"gpustack-server"}]'})

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor) == []


def test_cleanup_proceeds_when_the_release_carries_the_ownership_label():
    executor = _StubExecutor(
        listings={
            "helm:list": '[{"name":"gpustack-server"}]',
            "helm:list selector": '[{"name":"gpustack-server"}]',
        }
    )

    _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor), "owned release must be cleaned"


def test_promptly_gone_namespace_is_never_force_finalized():
    executor = _StubExecutor(namespace_exists=False)

    _cluster(executor).cleanup_release()

    assert not any("finalize" in part for cmd in executor.commands for part in cmd)


def test_stuck_namespace_is_finalized_only_after_the_bounded_wait(monkeypatch):
    executor = _StubExecutor(namespace_exists=True)
    clock = {"now": 0.0}

    def fake_monotonic():
        clock["now"] += 30.0  # the 45s window exhausts on the second poll
        return clock["now"]

    monkeypatch.setattr("e2e.utils.helm.time.monotonic", fake_monotonic)
    monkeypatch.setattr("e2e.utils.helm.time.sleep", lambda seconds: None)

    _cluster(executor).cleanup_release()

    assert any("finalize" in part for cmd in executor.commands for part in cmd)
