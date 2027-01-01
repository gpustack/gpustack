"""A check that the soak detectors report a fault when there is one.

An overnight run is read by what the observer and the evidence collector
report, so before a run is trusted they are pointed at a scratch replica
that is made to hang and then to crash. A detector that stays quiet here
would stay quiet at night too, and a clean verdict from this harness would
mean nothing.

The check needs Docker on the host under test: the faults are injected
into the run containers of the replica.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional

from e2e.utils.docker import SHARED_SERVER_ROLE
from e2e.utils.observe import (
    EvidenceCollector,
    InstanceObserver,
    direct_probe_reachable,
    run_containers,
)
from e2e.utils.soak_deployment import deployment_kwargs
from e2e.utils.soak_report import load_jsonl

logger = logging.getLogger(__name__)

# The check samples faster and gives a probe less time than a night does:
# a hung replica is meant to be caught in seconds here.
CHECK_INTERVAL = 10.0
PROBE_TIMEOUT = 5.0
POLL = 2.0
BASELINE_TIMEOUT = 180.0
# How long a fault may take to be reported; the hang is also given this
# long to be captured before it is lifted
REPORTED_TIMEOUT = 120.0

# Stops every process of the container except its init and the shell
# running the loop; the init is stopped from outside, as a process of the
# container's own namespace cannot signal it. The processes keep their
# memory and ports and answer nothing, which is what a hung engine looks
# like.
_STOP_OTHERS = (
    'for p in /proc/[0-9]*; do pid=${p#/proc/}; '
    '[ "$pid" != "$$" ] && kill -STOP "$pid" 2>/dev/null; done; true'
)
# Resuming runs in a cleanup path, where a failed command would hide the
# error being cleaned up after
_RESUME_OTHERS = "kill -CONT -1; true"


def _docker(docker, args: List[str], timeout: int = 60) -> str:
    """Run a command on the Docker host and fail on a non-zero exit."""
    result = docker.executor.run(
        args, timeout=timeout, check=True, sudo=docker.use_sudo
    )
    return (result.stdout or "").strip()


def _containers_of(docker, instance_name: str) -> List[str]:
    """Run containers of a replica that are up right now."""
    listed = _docker(docker, ["docker", "ps", "--format", "{{.Names}}\t{{.Status}}"])
    return run_containers(listed, instance_name)


def _hang(docker, containers: List[str]) -> None:
    for container in containers:
        _docker(docker, ["docker", "kill", "--signal=STOP", container])
        _docker(docker, ["docker", "exec", container, "sh", "-c", _STOP_OTHERS])


def _resume(docker, containers: List[str]) -> None:
    for container in containers:
        _docker(docker, ["docker", "exec", container, "sh", "-c", _RESUME_OTHERS])
        _docker(docker, ["docker", "kill", "--signal=CONT", container])


def _crash(docker, containers: List[str]) -> None:
    for container in containers:
        _docker(docker, ["docker", "kill", "--signal=KILL", container])


def _wait_for(what: str, predicate, timeout: float) -> float:
    """Wait until ``predicate`` holds and return how many seconds it took.

    Raises:
        AssertionError: The condition did not hold within ``timeout``.
    """
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if predicate():
            return round(time.monotonic() - started, 1)
        time.sleep(POLL)
    raise AssertionError(f"{what} within {timeout:.0f}s")


def _last_row(out_dir, instance_id: int) -> Optional[dict]:
    """The observer's latest sample of one replica, or None."""
    rows = [
        row
        for sample in load_jsonl(out_dir / "samples.jsonl")
        if sample.get("type") == "instances"
        for row in sample.get("instances", [])
        if row.get("id") == instance_id
    ]
    return rows[-1] if rows else None


def _incident(out_dir, instance_id: int, reason: str) -> Optional[dict]:
    """The first incident of one reason the observer wrote for a replica."""
    for record in load_jsonl(out_dir / "incidents.jsonl"):
        if record.get("instance_id") == instance_id and record.get("reason") == reason:
            return record
    return None


def _captured(manifest: List[dict], instance_id: int, reason: str) -> Optional[dict]:
    """The evidence capture taken for one reason, once it is written."""
    for entry in manifest:
        if entry.get("instance") == instance_id and entry.get("reason") == reason:
            return entry
    return None


def _serving(out_dir, instance_id: int, restarts: Optional[int] = None) -> bool:
    """Whether the observer's latest sample shows the replica running and
    answering; with ``restarts``, only once it has restarted that often."""
    row = _last_row(out_dir, instance_id)
    if not row or row.get("state") != "running" or not row.get("probe_ok"):
        return False
    return restarts is None or (row.get("restart_count") or 0) >= restarts


def run_detector_check(
    client,
    model_helper,
    e2e_config,
    soak,
    docker,
    version: Optional[str],
    name: str,
    out_dir,
) -> dict:
    """Make a scratch replica hang and then crash, and report what the soak
    detectors made of it.

    Args:
        client: Logged-in GPUStack client for the management API.
        model_helper: Model helper that deploys the scratch replica.
        e2e_config: E2E configuration (model defaults and deployment inputs).
        soak: Soak configuration (deployment and memory settings).
        docker: Docker manager of the host under test.
        version: Backend version the soak runs, or None for the default.
        name: Name of the scratch model; a model of that name is removed
            first and the scratch model is removed at the end, whatever
            happened.
        out_dir: Directory the check writes its records to.

    Returns:
        Timings and outcomes of both faults and the evidence manifest.

    Raises:
        AssertionError: A fault was not reported, not captured or not
            recovered from. The detectors are what a soak verdict is read
            by, so a run after a failed check is not to be trusted.
    """
    leftover = client.get_model_by_name(name)
    if leftover:
        model_helper.delete_model_and_wait(leftover["id"])
    evidence = EvidenceCollector(
        client,
        docker,
        server_container=(
            docker._get_container_name(SHARED_SERVER_ROLE) if docker else None
        ),
        model_id=None,
        out_dir=out_dir,
    )
    observer = None
    try:
        model = model_helper.deploy_model(
            **deployment_kwargs(e2e_config, soak, name, version)
        )
        evidence.model_id = model["id"]
        instance = model_helper.get_model_instances(model["id"])[0]
        instance_id = instance["id"]
        observer = InstanceObserver(
            client,
            docker,
            evidence.server_container,
            model["id"],
            name,
            out_dir,
            CHECK_INTERVAL,
            evidence,
            driver=None,
            probe_via_ssh=not direct_probe_reachable([instance]),
            probe_timeout=PROBE_TIMEOUT,
        )
        observer.start()
        _wait_for(
            "the replica did not serve before any fault",
            lambda: _serving(out_dir, instance_id),
            BASELINE_TIMEOUT,
        )
        recover_timeout = soak.deployment.detector_recovery_timeout
        report = {"model": name, "instance": instance["name"]}
        report["hang"] = _check_hang(
            docker, evidence, out_dir, instance, recover_timeout
        )
        report["crash"] = _check_crash(
            docker, evidence, out_dir, instance, recover_timeout
        )
        observer.stop()
        observer = None
        evidence.drain()
        report["evidence"] = evidence.manifest()
        report["passed"] = True
        return report
    except Exception:
        if observer:
            observer.stop()
        evidence.drain(timeout=60.0)
        raise
    finally:
        # The scratch model is the check's own, not part of the deployment
        # a soak leaves in place
        leftover = client.get_model_by_name(name)
        if leftover:
            model_helper.delete_model_and_wait(leftover["id"])


def _check_hang(
    docker, evidence, out_dir, instance: dict, recover_timeout: float
) -> dict:
    """Stop the replica's processes, and wait for the probe to be reported
    as failing and the scene to be captured; then let it run again."""
    containers = _containers_of(docker, instance["name"])
    assert containers, f"No run container found for {instance['name']}"
    instance_id = instance["id"]
    _hang(docker, containers)
    try:
        reported = _wait_for(
            "the hang was not reported as a failed probe",
            lambda: _incident(out_dir, instance_id, "probe_failed"),
            REPORTED_TIMEOUT,
        )
        # The scene is captured while the replica is still hung; lifting
        # the hang first would leave the capture with nothing to show
        _wait_for(
            "no evidence was captured for the hang",
            lambda: _captured(evidence.manifest(), instance_id, "probe_failed"),
            REPORTED_TIMEOUT,
        )
    finally:
        _resume(docker, containers)
    recovered = _wait_for(
        "the replica did not answer again after the hang was lifted",
        lambda: _serving(out_dir, instance_id),
        recover_timeout,
    )
    restarts = (_last_row(out_dir, instance_id) or {}).get("restart_count")
    return {
        "reported_after_s": reported,
        "captured": True,
        "recovered_after_s": recovered,
        "restart_count_after": restarts,
    }


def _check_crash(
    docker, evidence, out_dir, instance: dict, recover_timeout: float
) -> dict:
    """Kill the replica's containers, and wait for the restart to be
    reported with the crashed round's log, and for the replica to serve
    again."""
    containers = _containers_of(docker, instance["name"])
    assert containers, f"No run container found for {instance['name']}"
    instance_id = instance["id"]
    before = (_last_row(out_dir, instance_id) or {}).get("restart_count") or 0
    _crash(docker, containers)
    reported = _wait_for(
        "the crash was not reported as a restart",
        lambda: _incident(out_dir, instance_id, "restart_count"),
        REPORTED_TIMEOUT,
    )
    _wait_for(
        "no evidence was captured for the restart",
        lambda: _captured(evidence.manifest(), instance_id, "restart_count"),
        REPORTED_TIMEOUT,
    )
    entry = _captured(evidence.manifest(), instance_id, "restart_count")
    previous_log = any("previous" in name for name in _captured_files(entry))
    recovered = _wait_for(
        "the replica did not serve again after the crash",
        lambda: _serving(out_dir, instance_id, restarts=before + 1),
        recover_timeout,
    )
    return {
        "reported_after_s": reported,
        "previous_log_captured": previous_log,
        "recovered_after_s": recovered,
        "restart_count": [
            before,
            (_last_row(out_dir, instance_id) or {}).get("restart_count"),
        ],
    }


def _captured_files(entry: dict) -> List[str]:
    """Names of the files of one evidence capture."""
    return [path.name for path in sorted(Path(entry["folder"]).glob("*"))]
