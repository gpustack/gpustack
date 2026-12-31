import math
from types import SimpleNamespace

import pytest

from gpustack.worker import pod_memory

_UID = "f6aed350-47d3-45e3-9d5d-d5fdaae7335d"
_ENGINE = "e" * 64


@pytest.fixture
def workload():
    engine = SimpleNamespace(
        name="default",
        state=SimpleNamespace(running=object()),
        container_id=f"containerd://{_ENGINE}",
    )
    pod = SimpleNamespace(
        metadata=SimpleNamespace(uid=_UID, deletion_timestamp=None),
        status=SimpleNamespace(
            qos_class="Burstable",
            container_statuses=[
                SimpleNamespace(name="injected-sidecar", container_id="wrong"),
                engine,
            ],
        ),
    )
    return SimpleNamespace(_k_pod=pod)


def _write_memory(directory, limit, usage, *, v1=False):
    directory.mkdir(exist_ok=True, parents=True)
    limit_file = "memory.limit_in_bytes" if v1 else "memory.max"
    usage_file = "memory.usage_in_bytes" if v1 else "memory.current"
    (directory / limit_file).write_text(f"{limit}\n")
    (directory / usage_file).write_text(f"{usage}\n")


@pytest.fixture(params=["systemd", "cgroupfs"])
def groups(workload, tmp_path, monkeypatch, request):
    monkeypatch.setattr(pod_memory, "_CGROUP_MOUNT", tmp_path)
    if request.param == "systemd":
        top = tmp_path / "kubepods.slice"
        qos = top / "kubepods-burstable.slice"
        pod = qos / f"kubepods-burstable-pod{_UID.replace('-', '_')}.slice"
        engine = pod / f"cri-containerd-{_ENGINE}.scope"
    else:
        top = tmp_path / "kubepods"
        qos = top / "burstable"
        pod = qos / f"pod{_UID}"
        engine = pod / _ENGINE
    (tmp_path / "cgroup.controllers").write_text("cpu memory")
    for group in (top, qos, pod, engine):
        _write_memory(group, "max", 0)
    return SimpleNamespace(top=top, qos=qos, pod=pod, engine=engine)


def test_container_and_pod_headroom_are_both_enforced(workload, groups):
    _write_memory(groups.pod, 9000, 4000)
    _write_memory(groups.engine, 8000, 3800)
    assert pod_memory.available_pod_memory(workload) == 4200
    # A sidecar needs memory, leaving less room in the Pod than in the engine.
    _write_memory(groups.pod, 9000, 6300)
    assert pod_memory.available_pod_memory(workload) == 2700
    _write_memory(groups.top, 14000, 17000)
    assert pod_memory.available_pod_memory(workload) == 0


def test_only_an_explicitly_unlimited_hierarchy_has_no_limit(workload, groups):
    assert pod_memory.available_pod_memory(workload) == math.inf
    # An unlimited container can be inside a limited Pod.
    _write_memory(groups.pod, 4000, 1000)
    assert pod_memory.available_pod_memory(workload) == 3000


@pytest.mark.parametrize("problem", ["missing_limit", "missing_usage", "bad_usage"])
def test_missing_or_bad_accounting_is_unknown(workload, groups, problem):
    _write_memory(groups.pod, 4000, 1000)
    if problem == "missing_limit":
        (groups.pod / "memory.max").unlink()
    elif problem == "missing_usage":
        (groups.pod / "memory.current").unlink()
    else:
        (groups.pod / "memory.current").write_text("-1")
    with pytest.raises((OSError, ValueError)):
        pod_memory.available_pod_memory(workload)


def test_a_missing_or_replaced_engine_is_unknown(workload, groups):
    workload._k_pod.status.container_statuses[-1].container_id = (
        f"containerd://{'f' * 64}"
    )
    with pytest.raises(ValueError, match="engine cgroup is unavailable"):
        pod_memory.available_pod_memory(workload)


def test_an_engine_path_cannot_escape_the_mount(workload, groups, tmp_path):
    (groups.engine / "memory.max").unlink()
    (groups.engine / "memory.current").unlink()
    groups.engine.rmdir()
    groups.engine.symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="outside allowed directory"):
        pod_memory.available_pod_memory(workload)


def test_cgroup_v1_uses_its_memory_controller_and_unlimited_sentinel(
    workload, tmp_path, monkeypatch
):
    monkeypatch.setattr(pod_memory, "_CGROUP_MOUNT", tmp_path)
    root = tmp_path / "memory"
    base = root / "kubepods"
    workload._k_pod.status.qos_class = "Guaranteed"
    pod = base / f"pod{_UID}"
    for group in (root, base, pod, pod / _ENGINE):
        _write_memory(group, pod_memory._V1_UNLIMITED, 1500, v1=True)
    assert pod_memory.available_pod_memory(workload) == math.inf
    _write_memory(pod, 5000, 1500, v1=True)
    assert pod_memory.available_pod_memory(workload) == 3500
