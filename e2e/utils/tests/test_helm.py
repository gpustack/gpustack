"""Unit tests for helm cleanup targeting and ownership refusal.

The cleanup walks cluster objects annotated with the release name and
release namespace; these tests pin that it only ever deletes the
configured namespace, refuses releases or namespaces the suite cannot
attribute to itself, and defers force-finalization until a namespace is
demonstrably stuck.
"""

import json
import subprocess

import pytest

from e2e.utils.config import HelmConfig
from e2e.utils.helm import BOOTSTRAP_RELEASE, HelmCluster, HelmClusterError


class _StubExecutor:
    """Records commands and answers from a scripted cluster state.

    Listing entries in ``listings`` may be a JSON string (exit 0) or an
    ``(returncode, stdout)`` tuple. Finalization clears the scripted
    namespace, the way the real finalize subresource removes it.
    """

    def __init__(
        self,
        listings=None,
        namespace_exists=False,
        namespace_labels=None,
        namespace_error=None,
    ):
        self.commands = []
        self.listings = listings or {}
        self.namespace_exists = namespace_exists
        self.namespace_labels = namespace_labels or {}
        self.namespace_error = namespace_error

    @staticmethod
    def _result(command, value, default):
        if value is None:
            value = default
        if isinstance(value, tuple):
            rc, body = value
        else:
            rc, body = 0, value
        return subprocess.CompletedProcess(command, rc, stdout=body, stderr="")

    def run(self, command, timeout=None, check=None, sudo=None, input=None):
        self.commands.append(command)
        if any("finalize" in part for part in command):
            self.namespace_exists = False
        if "helm" in command:
            argv = command[command.index("helm") + 1 :]
            key = "helm:list selector" if "--selector" in argv else "helm:list"
            return self._result(command, self.listings.get(key), "[]")
        if "kubectl" in command:
            argv = command[command.index("kubectl") + 1 :]
            if argv[0] == "delete" and "namespace" in argv:
                if "namespace" in argv and not self.listings.get("_namespace_stuck"):
                    self.namespace_exists = False
            if argv[0] == "get":
                kind = argv[1]
                if kind == "namespace":
                    if self.namespace_error is not None:
                        rc, err = self.namespace_error
                        return subprocess.CompletedProcess(
                            command, rc, stdout="", stderr=err
                        )
                    if self.namespace_exists:
                        body = json.dumps(
                            {
                                "kind": "Namespace",
                                "metadata": {"labels": self.namespace_labels},
                            }
                        )
                        return subprocess.CompletedProcess(
                            command, 0, stdout=body, stderr=""
                        )
                    return subprocess.CompletedProcess(
                        command, 1, stdout="", stderr="NotFound"
                    )
                body = self.listings.get(
                    "get:" + kind, json.dumps({"items": self.listings.get(kind, [])})
                )
                return self._result(command, body, '{"items": []}')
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


def _annotated(
    name, namespace, release="gpustack-server", release_ns="gpustack-system"
):
    return {
        "metadata": {
            "name": name,
            "namespace": namespace,
            "annotations": {
                "meta.helm.sh/release-name": release,
                "meta.helm.sh/release-namespace": release_ns,
            },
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
    # kube-system RoleBinding, released from our release namespace); the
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


def test_annotated_objects_of_foreign_namespace_release_are_not_deleted():
    # A foreign `gpustack` release in ai-prod annotates roles, rolebindings
    # and clusterroles with release-name=gpustack and release-namespace=ai-prod.
    foreign = [
        _annotated(
            "foreign-r",
            "ai-prod",
            release=BOOTSTRAP_RELEASE,
            release_ns="ai-prod",
        )
    ]
    foreign_cr = [
        _annotated(
            "foreign-cr",
            "",
            release=BOOTSTRAP_RELEASE,
            release_ns="ai-prod",
        )
    ]
    executor = _StubExecutor(
        listings={
            "role": foreign,
            "rolebinding": foreign,
            "clusterrole": foreign_cr,
            "clusterrolebinding": foreign_cr,
        }
    )

    _cluster(executor).cleanup_release()

    deleted_names = [
        cmd[cmd.index("delete") + 2]
        for cmd in executor.commands
        if "kubectl" in cmd and "delete" in cmd
    ]
    assert "foreign-r" not in deleted_names
    assert "foreign-cr" not in deleted_names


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


def test_bootstrap_release_alone_without_suite_namespace_is_refused():
    # A Register Cluster worker-only `gpustack` release lives in gpustack-system
    # when `gpustack-server` was never installed by the suite.
    executor = _StubExecutor(
        listings={"helm:list": json.dumps([{"name": BOOTSTRAP_RELEASE}])},
        namespace_exists=True,
    )

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor) == []
    assert not any("uninstall" in cmd for cmd in executor.commands if "helm" in cmd)


def test_bootstrap_release_alongside_owned_release_is_attributable():
    executor = _StubExecutor(
        listings={
            "helm:list": json.dumps(
                [
                    {"name": "gpustack-server"},
                    {"name": BOOTSTRAP_RELEASE},
                ]
            ),
            "helm:list selector": '[{"name":"gpustack-server"}]',
        },
        namespace_exists=True,
    )

    _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor)


def test_labeled_namespace_without_release_is_attributable():
    executor = _StubExecutor(
        namespace_exists=True,
        namespace_labels={"gpustack.io/e2e-owned": "true"},
    )

    _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor)


def test_unlabeled_existing_namespace_without_owned_release_is_refused():
    executor = _StubExecutor(namespace_exists=True)

    with pytest.raises(HelmClusterError):
        _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor) == []


@pytest.mark.parametrize(
    "listings",
    [
        {"helm:list": (1, "")},
        {"helm:list": "not-json"},
        {"helm:list": '{"items": []}'},
        {"helm:list": '[{"name":"gpustack-server"}]', "helm:list selector": (1, "")},
        {"helm:list": '[{"name":"gpustack-server"}]', "helm:list selector": "bad"},
    ],
)
def test_failed_or_unreadable_listing_refuses_cleanup(listings):
    executor = _StubExecutor(listings=listings)

    with pytest.raises(HelmClusterError):
        _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor) == []
    assert not any("uninstall" in cmd for cmd in executor.commands if "helm" in cmd)


def test_both_listings_pass_all_to_include_pending_releases():
    executor = _StubExecutor(
        listings={
            "helm:list": json.dumps(
                [{"name": "gpustack-server", "status": "pending-upgrade"}]
            ),
            "helm:list selector": json.dumps(
                [{"name": "gpustack-server", "status": "pending-upgrade"}]
            ),
        }
    )

    _cluster(executor).cleanup_release()

    lists = [cmd for cmd in executor.commands if "helm" in cmd and "list" in cmd]
    assert len(lists) == 2
    for cmd in lists:
        assert "--all" in cmd


def test_promptly_gone_namespace_is_never_force_finalized():
    executor = _StubExecutor(namespace_exists=False)

    _cluster(executor).cleanup_release()

    assert not any("finalize" in part for cmd in executor.commands for part in cmd)


def test_stuck_namespace_is_finalized_only_after_the_bounded_wait(monkeypatch):
    executor = _StubExecutor(
        listings={"_namespace_stuck": True},
        namespace_exists=True,
        namespace_labels={"gpustack.io/e2e-owned": "true"},
    )
    clock = {"now": 0.0}

    def fake_monotonic():
        clock["now"] += 30.0  # the 45s window exhausts on the second poll
        return clock["now"]

    monkeypatch.setattr("e2e.utils.helm.time.monotonic", fake_monotonic)
    monkeypatch.setattr("e2e.utils.helm.time.sleep", lambda seconds: None)

    _cluster(executor).cleanup_release()

    assert any("finalize" in part for cmd in executor.commands for part in cmd)


@pytest.mark.parametrize("foreign_name", ["gpustack-server", BOOTSTRAP_RELEASE])
def test_gpu_release_in_another_namespace_refuses_cleanup(foreign_name):
    # GPUStack is installed in ai-prod while our configured namespace is absent.
    executor = _StubExecutor(
        listings={
            "helm:list": json.dumps([{"name": foreign_name, "namespace": "ai-prod"}]),
            "get:crd": (
                "customresourcedefinitions.apiextensions.k8s.io/"
                "models.worker.gpustack.ai\n"
            ),
            "get:apiservice": "apiservices.apiregistration.k8s.io/v1.gpustack.ai\n",
        }
    )

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert not any("delete" in cmd for cmd in executor.commands if "kubectl" in cmd)
    assert not any("patch" in cmd for cmd in executor.commands if "kubectl" in cmd)
    assert not any("uninstall" in cmd for cmd in executor.commands if "helm" in cmd)


@pytest.mark.parametrize("target_kind", ["crds", "apiservices"])
def test_operator_cluster_objects_without_suite_attribution_are_not_deleted(
    target_kind,
):
    # No releases and no configured namespace, but cluster operator objects exist.
    listings = (
        {
            "get:crd": (
                "customresourcedefinitions.apiextensions.k8s.io/"
                "gpuinstances.worker.gpustack.ai\n"
            )
        }
        if target_kind == "crds"
        else {
            "get:apiservice": (
                "apiservices.apiregistration.k8s.io/v1.worker.gpustack.ai\n"
            )
        }
    )
    executor = _StubExecutor(listings=listings)

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert not any("delete" in cmd for cmd in executor.commands if "kubectl" in cmd)
    assert not any("patch" in cmd for cmd in executor.commands if "kubectl" in cmd)


@pytest.mark.parametrize(
    "stderr",
    [
        "Error from server (Timeout): namespaces \"gpustack-system\" timed out",
        "Error from server (Forbidden): namespaces is forbidden",
        "dial tcp: i/o timeout",
    ],
)
def test_namespace_lookup_non_notfound_error_refuses_cleanup(stderr):
    executor = _StubExecutor(namespace_error=(1, stderr))

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert not any("delete" in cmd for cmd in executor.commands if "kubectl" in cmd)


def test_namespace_listings_use_all_namespaces_and_all_statuses():
    executor = _StubExecutor(
        listings={
            "helm:list": '[{"name":"gpustack-server","namespace":"gpustack-system"}]',
            "helm:list selector": '[{"name":"gpustack-server","namespace":"gpustack-system"}]',
        }
    )

    _cluster(executor).cleanup_release()

    lists = [cmd for cmd in executor.commands if "helm" in cmd and "list" in cmd]
    assert len(lists) == 2
    for cmd in lists:
        assert "-A" in cmd
        assert "--all" in cmd


def test_labeled_namespace_with_custom_named_foreign_gpu_chart_is_refused():
    executor = _StubExecutor(
        namespace_exists=True,
        namespace_labels={"gpustack.io/e2e-owned": "true"},
        listings={
            "helm:list": json.dumps(
                [
                    {
                        "name": "custom-gpu",
                        "namespace": "ai-prod",
                        "chart": "gpustack-2.4.0",
                    }
                ]
            ),
            "get:crd": (
                "customresourcedefinitions.apiextensions.k8s.io/"
                "models.worker.gpustack.ai\n"
            ),
        },
    )

    with pytest.raises(HelmClusterError, match="not installed by this suite"):
        _cluster(executor).cleanup_release()

    assert not any("delete" in cmd for cmd in executor.commands if "kubectl" in cmd)


def test_labeled_namespace_with_unrelated_release_in_other_namespace_proceeds():
    executor = _StubExecutor(
        namespace_exists=True,
        namespace_labels={"gpustack.io/e2e-owned": "true"},
        listings={
            "helm:list": json.dumps(
                [
                    {
                        "name": "prometheus",
                        "namespace": "monitoring",
                        "chart": "prometheus-27.0.0",
                    }
                ]
            ),
        },
    )

    _cluster(executor).cleanup_release()

    assert _namespace_deletes(executor)
