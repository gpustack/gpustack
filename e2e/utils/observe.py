"""Observation of the deployed replicas during an engine soak run.

The observer samples every replica through the management API, probes each
one directly on its own port and samples host memory, and hands every
anomaly to the evidence collector. The gateway spreads requests over the
replicas, so a replica that stopped answering barely shows in a
gateway-level success rate while the others still serve; the direct probe
is what attributes a failure to one replica.
"""

import json
import logging
import queue
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from e2e.utils.load import CHAT_PATH, PROBE_EXPECTED, PROBE_PROMPT, answer_matches
from e2e.utils.ssh import ExecutorError

logger = logging.getLogger(__name__)

RUNNING = "running"

# The lines of a host log that matter when a replica dies: GPU faults,
# the kernel OOM killer and crashes.
HOST_LOG_PATTERN = (
    "xid|nvrm|oom|out of memory|killed process|segfault|hung task|I/O error"
)

# The largest single evidence file kept, so a runaway log cannot fill the
# disk that holds the report.
MAX_EVIDENCE_CHARS = 1_500_000

# ps -eo pid,etime,rss,args: PID, elapsed time, RSS in KB, command line.
_PS_PID = re.compile(r"^\s*(\d+)\s+[\d:.-]+\s+\d+\s+(.*)$")
_ENGINE_PROCESS = re.compile(r"python|vllm", re.IGNORECASE)
_STACK_DUMP_FIND = 'find / -xdev -name "VLLM_STACK_DUMP_for_*" 2>/dev/null | head -20'
_PS_SCRIPT = (
    "ps -eo pid,etime,rss,args 2>/dev/null | head -60; "
    'if ! command -v ps >/dev/null 2>&1; then for p in /proc/[0-9]*; do '
    'printf "%s " "$p"; tr "\\0" " " < "$p/cmdline" | cut -c1-200; echo; done '
    "| head -60; fi"
)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _to_float_or_none(text: str) -> Optional[float]:
    """Parse a sampler number; unparseable markers ([N/A], [ERR!]) are None."""
    try:
        return float(text)
    except ValueError:
        return None


def to_mib(text: str) -> Optional[float]:
    """Parse a docker/nvidia-smi memory amount such as ``1.2GiB`` or
    ``396`` (a plain number is MiB) into MiB."""
    text = text.strip()
    if re.fullmatch(r"[\d.]+", text):
        return float(text)
    match = re.fullmatch(r"([\d.]+)\s*([KMGT]?I?B)", text.upper())
    if not match:
        return None
    scale = {
        "B": 1,
        "KB": 1000,
        "KIB": 1024,
        "MB": 1000**2,
        "MIB": 1024**2,
        "GB": 1000**3,
        "GIB": 1024**3,
    }
    return round(float(match.group(1)) * scale[match.group(2)] / 1024**2, 1)


def address_of(instance: dict) -> Optional[str]:
    """Base URL of a replica's own serving port, or None before it has one."""
    worker_ip, ports = instance.get("worker_ip"), instance.get("ports") or []
    return f"http://{worker_ip}:{ports[0]}" if worker_ip and ports else None


def run_containers(listed: str, instance_name: str) -> List[str]:
    """Names of the run containers of a replica in a ``docker ps`` listing.

    Args:
        listed: Output of ``docker ps --format '{{.Names}}\\t{{.Status}}'``.
        instance_name: Name of the replica.

    Returns:
        The containers named after the replica that run the engine; the
        pause container that shares the prefix is not one of them.
    """
    return [
        line.split("\t")[0]
        for line in listed.splitlines()
        if line.startswith(f"{instance_name}-") and "-run" in line.split("\t")[0]
    ]


def direct_probe_reachable(instances: List[dict]) -> bool:
    """Whether this machine reaches a replica's own serving port."""
    for instance in instances:
        address = address_of(instance)
        if not address:
            continue
        try:
            httpx.get(f"{address}/health", timeout=5, trust_env=False)
            return True
        except httpx.HTTPError as e:
            logger.info(f"Direct probe of {address} failed from here: {e}")
            return False
    return False


class EvidenceCollector:
    """Capture the scene around an anomaly before it is cleaned up.

    GPUStack keeps the logs of the current restart and the one before it
    only, so the logs are pulled the moment a restart is seen rather than
    at the end of the run. Captures run on one background thread so a slow
    capture never delays sampling, and each (replica, reason) pair is
    captured at most once per ``min_interval`` seconds unless forced.
    """

    def __init__(
        self,
        client,
        docker_manager,
        server_container: Optional[str],
        model_id: int,
        out_dir: Path,
        *,
        log_tail: int = 800,
        min_interval: float = 300.0,
    ):
        self.client = client
        self.docker_manager = docker_manager
        self.server_container = server_container
        self.model_id = model_id
        self.out_dir = out_dir
        self.log_tail = log_tail
        self.min_interval = min_interval
        self._queue: "queue.Queue[Tuple[Optional[dict], str, dict]]" = queue.Queue()
        self._pending = 0
        self._idle = threading.Condition()
        self._lock = threading.Lock()
        self._last: Dict[Tuple[Optional[int], str], float] = {}
        self._manifest: List[dict] = []
        self._thread = threading.Thread(
            target=self._loop, name="soak-evidence", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        instance: Optional[dict],
        reason: str,
        details: Optional[dict] = None,
        force: bool = False,
    ) -> bool:
        """Queue a capture; False when the same pair was captured recently.

        Args:
            instance: Replica row (id, name, restart_count), or None for a
                server-wide capture.
            reason: Trigger name, used in the folder name.
            details: What was observed, stored in the manifest.
            force: Skip the rate limit, e.g. for the end-of-run capture.
        """
        key = ((instance or {}).get("id"), reason)
        now = time.monotonic()
        with self._lock:
            last = self._last.get(key)
            if last is not None and not force and now - last < self.min_interval:
                return False
            self._last[key] = now
            self._pending += 1
        self._queue.put((instance, reason, details or {}))
        return True

    def drain(self, timeout: float = 600.0) -> None:
        """Wait until every queued capture has been written."""
        deadline = time.monotonic() + timeout
        with self._idle:
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._idle.wait(remaining):
                    break

    def manifest(self) -> List[dict]:
        """What has been captured so far."""
        with self._lock:
            return list(self._manifest)

    def _loop(self) -> None:
        while True:
            instance, reason, details = self._queue.get()
            try:
                self._capture(instance, reason, details)
            except Exception:
                logger.exception(f"Evidence capture for {reason} failed")
            finally:
                with self._idle:
                    self._pending -= 1
                    self._idle.notify_all()

    def _capture(self, instance: Optional[dict], reason: str, details: dict) -> dict:
        name = (instance or {}).get("name") or "server"
        folder = (
            self.out_dir / "evidence" / (f"{time.strftime('%H%M%S')}-{name}-{reason}")
        )
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "captured_at": _iso(time.time()),
            "instance": (instance or {}).get("id"),
            "name": name,
            "reason": reason,
            "details": details,
            "files": [],
            "notes": [],
        }
        self._api_evidence(folder, instance, manifest)
        containers = self._container_evidence(folder, instance, reason, manifest)
        self._host_evidence(folder, containers, manifest)
        self._save(folder, "manifest.json", json.dumps(manifest, indent=2))
        with self._lock:
            self._manifest.append(
                {
                    "folder": str(folder),
                    **{
                        k: manifest[k]
                        for k in (
                            "captured_at",
                            "instance",
                            "name",
                            "reason",
                            "details",
                        )
                    },
                }
            )
        logger.info(f"Evidence captured: {folder}")
        return manifest

    def _api_evidence(self, folder: Path, instance: Optional[dict], manifest: dict):
        if instance is None:
            try:
                self._save(
                    folder,
                    "instances_api.json",
                    json.dumps(
                        self.client.list_model_instances(model_id=self.model_id),
                        indent=2,
                    ),
                )
            except Exception as e:
                manifest["notes"].append(f"instance list unavailable: {e}")
            return
        instance_id = instance["id"]
        try:
            self._save(
                folder,
                "instance_api.json",
                json.dumps(self.client.get_model_instance(instance_id), indent=2),
            )
        except Exception as e:
            manifest["notes"].append(f"instance row unavailable: {e}")
        # The restart that died is the previous one; pull its logs too when
        # there is one, before the next restart retires it.
        previous = (
            [False, True] if (instance.get("restart_count") or 0) > 0 else [False]
        )
        for flag in previous:
            filename = (
                "instance_logs_api_previous.txt" if flag else "instance_logs_api.txt"
            )
            try:
                self._save(
                    folder,
                    filename,
                    self.client.get_model_instance_logs(
                        instance_id, tail=self.log_tail, previous=flag
                    ),
                )
            except Exception as e:
                manifest["notes"].append(f"{filename} unavailable: {e}")

    def _container_evidence(
        self, folder: Path, instance: Optional[dict], reason: str, manifest: dict
    ) -> List[str]:
        if not self.docker_manager:
            manifest["notes"].append("Docker unavailable: no container evidence")
            return []
        listed, _ = self._run(
            ["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"]
        )
        self._save(folder, "docker_ps.txt", listed)
        containers = run_containers(listed, instance["name"]) if instance else []
        for container in containers:
            self._save(
                folder,
                f"container_log_{container}.txt",
                self._run(["docker", "logs", "--tail", str(self.log_tail), container])[
                    0
                ],
            )
            ps_output, _ = self._run(
                ["docker", "exec", container, "sh", "-c", _PS_SCRIPT]
            )
            self._save(folder, f"container_ps_{container}.txt", ps_output)
            self._stack_dumps(folder, container, manifest)
            if reason == "probe_failed":
                self._py_spy(folder, container, ps_output, manifest)
        return containers

    def _stack_dumps(self, folder: Path, container: str, manifest: dict) -> None:
        """Copy out the stack dumps vLLM's watchdog writes on a stalled
        engine (vLLM 0.33 and later)."""
        found, rc = self._run(
            ["docker", "exec", container, "sh", "-c", _STACK_DUMP_FIND]
        )
        if rc != 0:
            manifest["notes"].append(f"stack dump search failed (exit {rc})")
            return
        for path in [
            line.strip() for line in found.splitlines() if line.strip().startswith("/")
        ]:
            self._save(
                folder,
                f"stack_dump_{Path(path).name}",
                self._run(["docker", "exec", container, "cat", path])[0],
            )
            manifest["notes"].append(f"vLLM watchdog stack dump found: {path}")

    def _py_spy(
        self, folder: Path, container: str, ps_output: str, manifest: dict
    ) -> None:
        """Dump the Python stacks of the engine processes of a replica that
        stopped answering but is still alive."""
        pids = [
            match.group(1)
            for line in ps_output.splitlines()
            if (match := _PS_PID.match(line)) and _ENGINE_PROCESS.search(match.group(2))
        ][:4]
        if not pids:
            manifest["notes"].append("no engine process found for py-spy")
            return
        for pid in pids:
            output, rc = self._run(
                ["docker", "exec", container, "py-spy", "dump", "--pid", pid],
                timeout=60,
            )
            self._save(folder, f"py_spy_{pid}.txt", output)
            if rc != 0:
                manifest["notes"].append(
                    f"py-spy unavailable or failed for pid {pid} (exit {rc})"
                )
                return

    def _host_evidence(
        self, folder: Path, containers: List[str], manifest: dict
    ) -> None:
        if not self.docker_manager:
            return
        if self.server_container:
            self._save(
                folder,
                "server_log.txt",
                self._run(["docker", "logs", "--tail", "300", self.server_container])[
                    0
                ],
            )
        self._save(
            folder,
            "dmesg_filtered.txt",
            self._run(
                [
                    "sh",
                    "-c",
                    f"dmesg -T 2>&1 | grep -iE '{HOST_LOG_PATTERN}' | tail -80",
                ],
                sudo=True,
            )[0],
        )
        self._save(
            folder,
            "nvidia_smi_q.txt",
            self._run(
                [
                    "nvidia-smi",
                    "-q",
                    "-d",
                    "ECC,PAGE_RETIREMENT,MEMORY,TEMPERATURE,POWER",
                ]
            )[0],
        )
        self._save(
            folder,
            "host.txt",
            self._run(
                [
                    "sh",
                    "-c",
                    "free -m; echo ---; df -h /; echo ---; uptime; echo ---; "
                    "docker ps -a --format '{{.Names}}\t{{.Status}}' | head -60",
                ]
            )[0],
        )

    def _run(
        self, args: List[str], timeout: int = 90, sudo: bool = False
    ) -> Tuple[str, int]:
        """Run a command on the Docker host; errors come back as text."""
        try:
            result = self.docker_manager.executor.run(
                args,
                timeout=timeout,
                check=False,
                sudo=sudo or self.docker_manager.use_sudo,
            )
        except (ExecutorError, subprocess.TimeoutExpired) as e:
            return f"ERROR: {e}", 1
        return (
            (result.stdout or "") + (result.stderr or "")
        ).strip(), result.returncode

    def _save(self, folder: Path, name: str, content: str) -> None:
        if content is None:
            return
        if len(content) > MAX_EVIDENCE_CHARS:
            content = content[:MAX_EVIDENCE_CHARS] + "\n... truncated\n"
        (folder / name).write_text(content, encoding="utf-8")


class InstanceObserver(threading.Thread):
    """Sample every replica of a model and the host until stopped.

    Args:
        client: Logged-in GPUStack client for the management API.
        docker_manager: Docker manager of the host, or None when Docker is
            not available (host sampling and container evidence are then
            skipped).
        server_container: Name of the GPUStack server container.
        model_id: Model whose replicas are observed.
        model_name: Model name the direct probe asks for.
        out_dir: Report directory of the run.
        interval: Seconds between samples.
        evidence: Collector anomalies are handed to.
        driver: Load driver, asked for the recent server-error count.
        probe_via_ssh: Probe replicas with curl on the Docker host instead
            of from this machine.
        probe_timeout: Seconds a direct probe waits for the replica.
        engine_metrics: Reader of the replicas' engine metrics (see
            ``coverage.EngineMetrics``), or None to sample without them.
    """

    SERVER_ERROR_BURST = 5
    PROBE_FAILURES_BEFORE_CAPTURE = 2
    # Reasons that persist while a condition lasts are noted this often
    NOTE_INTERVAL = 300.0
    _THROTTLED = ("api_error", "server_errors_burst", "engine_metrics_unavailable")

    def __init__(
        self,
        client,
        docker_manager,
        server_container: Optional[str],
        model_id: int,
        model_name: str,
        out_dir: Path,
        interval: float,
        evidence: EvidenceCollector,
        driver,
        probe_via_ssh: bool = False,
        probe_timeout: float = 20.0,
        engine_metrics=None,
    ):
        super().__init__(name="soak-observer", daemon=True)
        self.client = client
        self.docker_manager = docker_manager
        self.server_container = server_container
        self.model_id = model_id
        self.model_name = model_name
        self.out_dir = out_dir
        self.interval = interval
        self.evidence = evidence
        self.driver = driver
        self.probe_via_ssh = probe_via_ssh
        self.probe_timeout = probe_timeout
        self.engine_metrics = engine_metrics
        self._http = httpx.Client(timeout=self.probe_timeout, trust_env=False)
        self._stop_event = threading.Event()
        self._previous: Dict[int, dict] = {}
        self._probe_failures: Dict[int, int] = {}
        self._noted: Dict[Tuple[Optional[int], str], float] = {}
        self._round = 0
        self._samples_path = out_dir / "samples.jsonl"
        self._incidents_path = out_dir / "incidents.jsonl"
        self._probe_gate = threading.Condition()
        self._probes_paused = False
        self._probes_inflight = 0

    def stop(self, timeout: float = 60.0) -> None:
        """Stop sampling and wait for the sample in progress."""
        self._stop_event.set()
        self.join(timeout=timeout)
        self._http.close()
        if self.engine_metrics:
            self.engine_metrics.close()

    def pause_probes(self, timeout: float = 120.0) -> bool:
        """Stop the direct chat probes; passive sampling continues.

        A measurement window needs every active request source quiet, and
        the probe is one: paused, a sample's rows carry ``probe_ok=None``
        — a window, not a replica failure. The API, exporter and host
        reads go on.

        Returns:
            True once no probe is in flight; False when the wait ran out
            (the probes stay paused either way, until ``resume_probes``).
        """
        with self._probe_gate:
            if self._probes_paused:
                return True
            self._probes_paused = True
            deadline = time.monotonic() + timeout
            while self._probes_inflight > 0 and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._probe_gate.wait(timeout=remaining)
            return True

    def resume_probes(self) -> None:
        """Probe the replicas again after a pause."""
        with self._probe_gate:
            self._probes_paused = False

    def run(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self._sample()
            except Exception:
                logger.exception("Soak observer sample failed")
            self._stop_event.wait(
                max(1.0, self.interval - (time.monotonic() - started))
            )

    def _sample(self) -> None:
        ts = time.time()
        try:
            items = self.client.list_model_instances(model_id=self.model_id).get(
                "items", []
            )
        except Exception as e:
            self._note(ts, None, "api_error", {"error": str(e)[:300]})
            self._write({"ts": ts, "type": "api_error", "error": str(e)[:300]})
            return
        engine = self._engine(ts, items)
        rows = [
            self._probe(instance, engine.get(instance.get("name")))
            for instance in items
        ]
        self._write({"ts": ts, "type": "instances", "instances": rows})
        self._evaluate(ts, rows)
        self._round += 1
        if self._round % 2 == 1:
            self._sample_host(ts, [instance.get("name") for instance in items])

    def _engine(self, ts: float, items: List[dict]) -> Dict[str, Optional[dict]]:
        """Engine metrics of the replicas by name, or an empty dict when no
        reader is given. Replicas whose metrics could not be read map to
        None and are noted once in a while."""
        if not self.engine_metrics:
            return {}
        try:
            metrics = self.engine_metrics.scrape(items)
        except Exception as e:
            logger.warning(f"Engine metrics scrape failed: {e}")
            metrics = {}
        missing = sorted(name for name, value in metrics.items() if value is None)
        if missing:
            self._note(
                ts,
                None,
                "engine_metrics_unavailable",
                {"count": len(missing), "replicas": missing[:5]},
            )
        return metrics

    def _probe(self, instance: dict, engine: Optional[dict]) -> dict:
        # last_restart_time is the server's own record of when the replica
        # was last restarted, exact to the second where sampling is not
        row = {
            key: instance.get(key)
            for key in ("id", "name", "state", "restart_count", "last_restart_time")
        }
        # The engine's own reading next to the probe: KV usage, requests
        # in flight and the counters, None when they could not be read
        row["engine"] = engine
        if instance.get("state") != RUNNING:
            row["state_message"] = (instance.get("state_message") or "")[:300]
        with self._probe_gate:
            paused = self._probes_paused
            if not paused:
                self._probes_inflight += 1
        if paused:
            # A measurement window: the row is still written (the engine
            # reading matters) but no probe was sent, which is not a
            # failure to probe.
            row.update(health_ok=None, probe_ok=None, probe_correct=None)
            return row
        address = address_of(instance)
        if not address:
            with self._probe_gate:
                self._probes_inflight -= 1
                self._probe_gate.notify_all()
            row.update(
                health_ok=None,
                probe_ok=False,
                probe_correct=None,
                probe_error="no address",
            )
            return row
        try:
            answered, code, _, ms = self._request(f"{address}/health", None)
            row["health_ok"] = answered and code == 200
            row["health_ms"] = ms
            answered, code, body, ms = self._request(
                f"{address}{CHAT_PATH}",
                {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": PROBE_PROMPT}],
                    "max_tokens": 48,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            row["probe_ms"] = ms
            row["probe_ok"] = answered and code == 200
            row["probe_correct"] = row["probe_ok"] and self._answer_matches(body)
            if not row["probe_ok"]:
                row["probe_error"] = f"{code or 'no response'} {body[:120]}"
            return row
        finally:
            with self._probe_gate:
                self._probes_inflight -= 1
                self._probe_gate.notify_all()

    @staticmethod
    def _answer_matches(body: str) -> bool:
        try:
            choice = (json.loads(body).get("choices") or [{}])[0]
        except ValueError:
            return False
        content = (choice.get("message") or {}).get("content") or ""
        return answer_matches("copy", content, PROBE_EXPECTED)

    def _request(self, url: str, body: Optional[dict]) -> Tuple[bool, int, str, float]:
        """One direct request to a replica: whether it answered, the status,
        the body and how long it took in ms."""
        started = time.monotonic()
        try:
            if self.probe_via_ssh:
                answered, code, text = self._request_via_ssh(url, body)
            else:
                response = (
                    self._http.get(url)
                    if body is None
                    else self._http.post(url, json=body)
                )
                answered, code, text = True, response.status_code, response.text
        except httpx.HTTPError as e:
            answered, code, text = False, 0, f"{type(e).__name__}: {e}"
        return answered, code, text, round((time.monotonic() - started) * 1000, 1)

    def _request_via_ssh(self, url: str, body: Optional[dict]) -> Tuple[bool, int, str]:
        curl = [
            "curl",
            "-sS",
            "-m",
            str(int(self.probe_timeout)),
            "-o",
            "-",
            "-w",
            "\n%{http_code}",
        ]
        if body is not None:
            curl += [
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps(body),
            ]
        output, rc = self._ssh(curl + [url])
        text, _, code = output.rpartition("\n")
        if rc != 0 or not code.strip().isdigit():
            return False, 0, output[:200]
        return True, int(code.strip()), text

    def _evaluate(self, ts: float, rows: List[dict]) -> None:
        for row in rows:
            instance_id = row["id"]
            previous = self._previous.get(instance_id)
            if previous and (row.get("restart_count") or 0) > (
                previous.get("restart_count") or 0
            ):
                self._note(
                    ts,
                    row,
                    "restart_count",
                    {
                        "from": previous.get("restart_count"),
                        "to": row.get("restart_count"),
                    },
                )
                self.evidence.submit(
                    row, "restart_count", {"restart_count": row.get("restart_count")}
                )
            if row.get("state") != RUNNING:
                reason = f"state_{row.get('state')}"
                self._note(ts, row, reason, {"state_message": row.get("state_message")})
                self.evidence.submit(row, reason, {"state": row.get("state")})
            if row.get("probe_ok") is False:
                failures = self._probe_failures.get(instance_id, 0) + 1
                self._probe_failures[instance_id] = failures
                if failures == self.PROBE_FAILURES_BEFORE_CAPTURE:
                    self._note(
                        ts, row, "probe_failed", {"probe_error": row.get("probe_error")}
                    )
                    self.evidence.submit(
                        row, "probe_failed", {"probe_error": row.get("probe_error")}
                    )
            else:
                self._probe_failures[instance_id] = 0
            self._previous[instance_id] = row
        if (
            self.driver
            and self.driver.recent_server_errors(60) >= self.SERVER_ERROR_BURST
        ):
            self._note(
                ts,
                None,
                "server_errors_burst",
                {"recent_server_errors": self.driver.recent_server_errors(60)},
            )
            self.evidence.submit(None, "server_errors_burst")

    def _note(self, ts: float, row: Optional[dict], reason: str, details: dict) -> None:
        """Record an anomaly; a lasting condition is noted once per interval."""
        key = ((row or {}).get("id"), reason)
        if reason in self._THROTTLED or reason.startswith("state_"):
            last = self._noted.get(key)
            if last is not None and ts - last < self.NOTE_INTERVAL:
                return
        self._noted[key] = ts
        record = {
            "ts": ts,
            "at": _iso(ts),
            "instance_id": (row or {}).get("id"),
            "instance_name": (row or {}).get("name"),
            "reason": reason,
            "details": details,
        }
        self._write(record, self._incidents_path)
        logger.warning(f"Soak incident: {record}")

    def _sample_host(self, ts: float, instance_names: List[str]) -> None:
        if not self.docker_manager:
            return
        row: dict = {"ts": ts, "type": "host"}
        listed, _ = self._ssh(["docker", "ps", "--format", "{{.Names}}"])
        names = [
            name
            for name in listed.splitlines()
            if any(name.startswith(f"{i}-run") for i in instance_names if i)
        ]
        script = (
            "echo ---GPU; nvidia-smi --query-gpu=index,memory.used,utilization.gpu,"
            "temperature.gpu,power.draw --format=csv,noheader,nounits; echo ---APPS; "
            "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,"
            "nounits; echo ---MEM; free -m | sed -n 2p; echo ---DISK; df -BM / | tail -1; "
            "echo ---LOAD; cut -d' ' -f1-3 /proc/loadavg"
        )
        if names:
            script = (
                "docker stats --no-stream --format '{{.Name}}\t{{.MemUsage}}' "
                + " ".join(shlex.quote(name) for name in names)
                + "; "
                + script
            )
        output, _ = self._ssh(["sh", "-c", script])
        row.update(self._parse_host(output))
        self._write(row)

    @staticmethod
    def _parse_host(output: str) -> dict:
        """Parse one host sample into containers, GPUs and host memory."""
        sections: Dict[str, List[str]] = {}
        current = "stats"
        sections[current] = []
        for line in output.splitlines():
            if line.startswith("---"):
                current = line[3:].lower()
                sections[current] = []
            else:
                sections[current].append(line)
        row: dict = {"containers": {}, "gpus": {}}
        for line in sections["stats"]:
            name, _, usage = line.partition("\t")
            rss = to_mib(usage.split("/")[0]) if usage.strip() else None
            row["containers"][name.strip()] = rss
        for line in sections.get("gpu", []):
            fields = [f.strip() for f in line.split(",")]
            if len(fields) == 5:
                # nvidia-smi answers [N/A] or [ERR!] for temperature and
                # power exactly when a GPU is in a bad state — the window
                # this sampler exists for. Record None instead of losing
                # the whole host row to a ValueError.
                row["gpus"][fields[0]] = {
                    "memory_used_mib": to_mib(fields[1]),
                    "utilization_pct": _to_float_or_none(fields[2]),
                    "temperature_c": _to_float_or_none(fields[3]),
                    "power_w": _to_float_or_none(fields[4]),
                }
        # free -m: total used free shared buff/cache available
        mem = (sections.get("mem") or [""])[0].split()
        if len(mem) >= 7:
            row["mem_available_mib"] = int(mem[6])
        disk = (sections.get("disk") or [""])[0].split()
        if len(disk) >= 4:
            row["disk_avail_mib"] = to_mib(disk[3].rstrip("M"))
        load = (sections.get("load") or [""])[0].split()
        if load:
            row["load1"] = float(load[0])
        return row

    def _ssh(self, args: List[str]) -> Tuple[str, int]:
        try:
            result = self.docker_manager.executor.run(
                args, timeout=60, check=False, sudo=self.docker_manager.use_sudo
            )
        except (ExecutorError, subprocess.TimeoutExpired) as e:
            return f"ERROR: {e}", 1
        return (
            (result.stdout or "") + (result.stderr or "")
        ).strip(), result.returncode

    def _write(self, record: dict, path: Optional[Path] = None) -> None:
        with open(path or self._samples_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
