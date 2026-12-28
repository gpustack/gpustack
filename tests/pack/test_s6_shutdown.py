import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import pytest
import yaml

from gpustack.usage_ingest import (
    _GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    _SHUTDOWN_BUDGET_SECONDS,
)

_UNIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32",
    reason="s6-overlay shell tests require a Unix-like environment with bash",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
S6_RC_DIR = REPO_ROOT / "pack" / "rootfs" / "etc" / "s6-overlay" / "s6-rc.d"
BASE_SH = REPO_ROOT / "pack" / "rootfs" / "etc" / "s6-overlay" / "scripts" / "base.sh"
ISTIO_MESH_CONFIG = REPO_ROOT / "pack" / "rootfs" / "etc" / "istio" / "config" / "mesh"
HIGRESS_DEFAULT_CONFIGMAP = (
    REPO_ROOT
    / "pack"
    / "rootfs"
    / "etc"
    / "gpustack"
    / "data"
    / "defaultConfig"
    / "configmaps"
    / "higress-config.yaml"
)

DEFAULT_TIMEOUT_FINISH_MS = 5000
MAX_TIMEOUT_KILL_MS = 20000
PILOT_MAX_TIMEOUT_KILL_MS = 3000
POSTGRES_MIN_TIMEOUT_KILL_MS = 40000
POSTGRES_MAX_TIMEOUT_KILL_MS = 50000
S6_KILL_GRACETIME_MS = 3000
DOCUMENTED_DOCKER_STOP_GRACE_MS = 60000


def _longrun_service_dirs() -> list[Path]:
    return sorted(
        d
        for d in S6_RC_DIR.iterdir()
        if d.is_dir()
        and (d / "type").is_file()
        and (d / "type").read_text(encoding="utf-8").strip() == "longrun"
    )


def _read_positive_int(path: Path) -> int:
    raw = path.read_text(encoding="utf-8").strip()
    assert raw.isdigit(), f"{path} must contain a positive integer, got {raw!r}"
    value = int(raw)
    assert value > 0, f"{path} must be positive, got {value}"
    return value


def test_every_s6_longrun_defines_bounded_timeout_kill():
    # s6-supervise never escalates down-signal to SIGKILL unless timeout-kill
    # is set; every s6-rc longrun must bound its own shutdown so a wedged
    # service cannot block container stop until Docker sends SIGKILL.
    longruns = _longrun_service_dirs()
    names = {d.name for d in longruns}
    assert {
        "pilot",
        "postgres",
        "tempo",
        "usage-ingest",
        "gateway",
        "apiserver",
    } <= names

    for svc_dir in longruns:
        timeout_kill_file = svc_dir / "timeout-kill"
        assert timeout_kill_file.is_file(), f"Missing timeout-kill for {svc_dir.name}"
        timeout_kill = _read_positive_int(timeout_kill_file)
        if svc_dir.name == "pilot":
            assert timeout_kill <= PILOT_MAX_TIMEOUT_KILL_MS, (
                f"pilot timeout-kill ({timeout_kill}ms) exceeds "
                f"{PILOT_MAX_TIMEOUT_KILL_MS}ms"
            )
        elif svc_dir.name == "postgres":
            assert (
                POSTGRES_MIN_TIMEOUT_KILL_MS
                <= timeout_kill
                <= POSTGRES_MAX_TIMEOUT_KILL_MS
            ), (
                f"postgres timeout-kill ({timeout_kill}ms) must be within "
                f"[{POSTGRES_MIN_TIMEOUT_KILL_MS}ms, {POSTGRES_MAX_TIMEOUT_KILL_MS}ms]"
            )
        else:
            assert timeout_kill <= MAX_TIMEOUT_KILL_MS, (
                f"{svc_dir.name} timeout-kill ({timeout_kill}ms) exceeds "
                f"{MAX_TIMEOUT_KILL_MS}ms"
            )

        timeout_down_file = svc_dir / "timeout-down"
        if timeout_down_file.is_file():
            timeout_finish_file = svc_dir / "timeout-finish"
            timeout_finish = (
                _read_positive_int(timeout_finish_file)
                if timeout_finish_file.is_file()
                else DEFAULT_TIMEOUT_FINISH_MS
            )
            timeout_down = _read_positive_int(timeout_down_file)
            assert timeout_down > timeout_kill + timeout_finish, (
                f"{svc_dir.name} timeout-down ({timeout_down}ms) must exceed "
                f"timeout-kill + timeout-finish ({timeout_kill + timeout_finish}ms)"
            )

    supercronic_kill = _read_positive_int(S6_RC_DIR / "supercronic" / "timeout-kill")
    gateway_kill = _read_positive_int(S6_RC_DIR / "gateway" / "timeout-kill")
    usage_ingest_kill = _read_positive_int(S6_RC_DIR / "usage-ingest" / "timeout-kill")
    postgres_kill = _read_positive_int(S6_RC_DIR / "postgres" / "timeout-kill")
    gpustack_stop_dir = S6_RC_DIR / "gpustack-stop"
    assert (gpustack_stop_dir / "type").read_text(encoding="utf-8").strip() == "oneshot"
    assert (gpustack_stop_dir / "up").read_text(encoding="utf-8").strip() == "/bin/true"
    assert (gpustack_stop_dir / "down").read_text(
        encoding="utf-8"
    ).strip() == "/etc/s6-overlay/scripts/gpustack-stop.sh"
    gpustack_stop_script = (
        REPO_ROOT
        / "pack"
        / "rootfs"
        / "etc"
        / "s6-overlay"
        / "scripts"
        / "gpustack-stop.sh"
    )
    assert gpustack_stop_script.is_file()
    if sys.platform != "win32":
        assert bool(gpustack_stop_script.stat().st_mode & stat.S_IXUSR)
    gpustack_stop_down = _read_positive_int(gpustack_stop_dir / "timeout-down")
    assert isinstance(_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS, int)
    assert (
        _GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS + _SHUTDOWN_BUDGET_SECONDS
    ) * 1000 < usage_ingest_kill
    # Sequential teardown chain fits inside the documented 60s stop grace for
    # both bundled PostgreSQL and external PostgreSQL deployments.
    assert (
        supercronic_kill
        + gateway_kill
        + max(usage_ingest_kill, gpustack_stop_down)
        + postgres_kill
        + S6_KILL_GRACETIME_MS
        < DOCUMENTED_DOCKER_STOP_GRACE_MS
    )
    assert (
        supercronic_kill
        + gateway_kill
        + max(usage_ingest_kill, gpustack_stop_down)
        + S6_KILL_GRACETIME_MS
        < DOCUMENTED_DOCKER_STOP_GRACE_MS
    )


def _parse_duration_seconds(raw: str) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m)", raw.strip())
    assert match is not None, f"Unsupported duration format: {raw!r}"
    value = float(match.group(1))
    unit = match.group(2)
    if unit == "ms":
        return value / 1000.0
    if unit == "m":
        return value * 60.0
    return value


def test_istio_mesh_drain_stops_listeners_before_envoy_termination():
    """Mesh config keeps Istio's default drainDuration (45s) so live LDS
    reloads do not cut long-running SSE streams, while setting
    terminationDrainDuration (5s) below gateway/timeout-kill so shutdown
    leaves a bounded window for in-flight requests and the Wasm 500ms flush
    tick after gateway/run stops listeners via Envoy admin."""
    mesh = yaml.safe_load(ISTIO_MESH_CONFIG.read_text(encoding="utf-8"))
    configmap = yaml.safe_load(HIGRESS_DEFAULT_CONFIGMAP.read_text(encoding="utf-8"))
    cm_mesh = yaml.safe_load(configmap["data"]["mesh"])
    gateway_kill_s = _read_positive_int(S6_RC_DIR / "gateway" / "timeout-kill") / 1000.0

    for source in (mesh, cm_mesh):
        default_config = source["defaultConfig"]
        assert "drainDuration" not in default_config
        termination_s = _parse_duration_seconds(
            default_config["terminationDrainDuration"]
        )
        assert 1.0 <= termination_s < gateway_kill_s

    assert (
        mesh["defaultConfig"]["terminationDrainDuration"]
        == cm_mesh["defaultConfig"]["terminationDrainDuration"]
    )


@_UNIX_ONLY
def test_drain_gateway_listeners_posts_graceful_then_stop(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "curl.log"
    curl_stub = bin_dir / "curl"
    curl_stub.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{log_file}'\n",
        encoding="utf-8",
    )
    curl_stub.chmod(curl_stub.stat().st_mode | stat.S_IXUSR)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "GPUSTACK_RUN_DIR": str(tmp_path / "run"),
    }

    result = subprocess.run(
        ["bash", "-c", f'source "{BASE_SH}" && drainGatewayListeners 15000'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = log_file.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert "--noproxy *" in calls[0]
    assert "-X POST http://127.0.0.1:15000/drain_listeners?graceful" in calls[0]
    assert "--noproxy *" in calls[1]
    assert "-X POST http://127.0.0.1:15000/drain_listeners" in calls[1]
    assert "?graceful" not in calls[1]


@_UNIX_ONLY
@pytest.mark.parametrize("drain_delay", [0.2, 0.0])
def test_run_gateway_with_drain_drains_then_forwards_term_and_waits(
    tmp_path, drain_delay
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events_file = tmp_path / "events.log"
    ready_file = tmp_path / "ready"

    curl_stub = bin_dir / "curl"
    curl_stub.write_text(
        f"#!/bin/sh\nfor arg in \"$@\"; do last=\"$arg\"; done\n"
        f"echo \"curl:$last\" >> '{events_file}'\n",
        encoding="utf-8",
    )
    curl_stub.chmod(curl_stub.stat().st_mode | stat.S_IXUSR)

    delay_cmd = f"sleep {drain_delay}; " if drain_delay > 0 else ""
    pilot_stub = bin_dir / "fake-pilot-agent"
    pilot_stub.write_text(
        "#!/bin/bash\n"
        f"trap 'echo pilot:term >> \"{events_file}\"; {delay_cmd}"
        f"echo pilot:exit >> \"{events_file}\"; exit 0' TERM\n"
        f"touch '{ready_file}'\n"
        "while true; do sleep 0.05; done\n",
        encoding="utf-8",
    )
    pilot_stub.chmod(pilot_stub.stat().st_mode | stat.S_IXUSR)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "GPUSTACK_RUN_DIR": str(tmp_path / "run"),
    }
    proc = subprocess.Popen(
        [
            "bash",
            "-c",
            f'set -e; source "{BASE_SH}"; set +e; '
            f'runGatewayWithDrain 15000 "{pilot_stub}"; exit $?',
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):
            if ready_file.exists():
                break
            subprocess.run(["sleep", "0.05"], check=False)
        assert ready_file.exists(), "fake pilot-agent did not start"
        proc.terminate()
        stdout, stderr = proc.communicate(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 0, f"stdout={stdout!r} stderr={stderr!r}"
    events = events_file.read_text(encoding="utf-8").splitlines()
    assert events == [
        "curl:http://127.0.0.1:15000/drain_listeners?graceful",
        "curl:http://127.0.0.1:15000/drain_listeners",
        "pilot:term",
        "pilot:exit",
    ]


@_UNIX_ONLY
def test_run_gateway_with_drain_preserves_first_wait_exit_127(tmp_path):
    """A genuine exit code 127 on the initial wait (e.g. missing binary) must
    still be returned to s6-supervise rather than suppressed."""
    env = {**os.environ, "GPUSTACK_RUN_DIR": str(tmp_path / "run")}
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{BASE_SH}" && runGatewayWithDrain 15000 '
            f'"{tmp_path / "nonexistent-pilot-agent"}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 127


@_UNIX_ONLY
def test_stop_gpustack_server_signals_and_waits_for_exit(tmp_path):
    ready_file = tmp_path / "ready"
    term_file = tmp_path / "term"
    pid_file = tmp_path / "server.pid"

    child = subprocess.Popen(
        [
            "bash",
            "-c",
            f"trap 'touch \"{term_file}\"; sleep 0.1; exit 0' TERM; "
            f"touch '{ready_file}'; while true; do sleep 0.05; done",
            "gpustack",
            "start",
        ]
    )
    try:
        for _ in range(100):
            if ready_file.exists():
                break
            subprocess.run(["sleep", "0.05"], check=False)
        assert ready_file.exists()
        pid_file.write_text(f"{child.pid}\n", encoding="utf-8")
        env = {**os.environ, "GPUSTACK_RUN_DIR": str(tmp_path / "run")}
        result = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{BASE_SH}" && stopGPUStackServer "{pid_file}" 3',
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert child.wait(timeout=3) == 0
        assert term_file.exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()

    # Missing or non-numeric PID file is a clean no-op.
    pid_file.write_text("not-a-pid\n", encoding="utf-8")
    env = {**os.environ, "GPUSTACK_RUN_DIR": str(tmp_path / "run")}
    noop = subprocess.run(
        ["bash", "-c", f'source "{BASE_SH}" && stopGPUStackServer "{pid_file}" 1'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert noop.returncode == 0


@_UNIX_ONLY
@pytest.mark.skipif(
    not Path(f"/proc/{os.getpid()}/cmdline").is_file(),
    reason="/proc/<pid>/cmdline guard only applies on Linux",
)
@pytest.mark.parametrize(
    "argv_suffix",
    [
        ["other", "proc"],
        ["gpustack", "serve-usage"],
    ],
)
def test_stop_gpustack_server_skips_unexpected_cmdline(tmp_path, argv_suffix):
    ready_file = tmp_path / "ready"
    pid_file = tmp_path / "server.pid"

    child = subprocess.Popen(
        [
            "bash",
            "-c",
            f"touch '{ready_file}'; while true; do sleep 0.05; done",
            *argv_suffix,
        ]
    )
    try:
        for _ in range(100):
            if ready_file.exists():
                break
            subprocess.run(["sleep", "0.05"], check=False)
        assert ready_file.exists()
        pid_file.write_text(f"{child.pid}\n", encoding="utf-8")
        env = {**os.environ, "GPUSTACK_RUN_DIR": str(tmp_path / "run")}
        result = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{BASE_SH}" && stopGPUStackServer "{pid_file}" 1',
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0
        assert "unexpected command line" in result.stderr
        assert child.poll() is None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@_UNIX_ONLY
def test_http_readiness_check_succeeds_after_transient_failure(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    counter = tmp_path / "attempts"
    args_file = tmp_path / "curl_args"
    curl_stub = bin_dir / "curl"
    curl_stub.write_text(
        f"#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{args_file}'\n"
        f"n=$(cat '{counter}' 2>/dev/null || echo 0)\n"
        f"n=$((n + 1))\n"
        f"echo \"$n\" > '{counter}'\n"
        f"[ \"$n\" -ge 2 ]\n",
        encoding="utf-8",
    )
    curl_stub.chmod(curl_stub.stat().st_mode | stat.S_IXUSR)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "GPUSTACK_RUN_DIR": str(tmp_path / "run"),
        "HTTP_PROXY": "http://proxy.invalid:3128",
        "http_proxy": "http://proxy.invalid:3128",
    }

    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{BASE_SH}" && httpReadinessCheck "usage-ingest" "http://127.0.0.1:30081/readyz" 5 0.05',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert int(counter.read_text(encoding="utf-8").strip()) == 2
    recorded_args = args_file.read_text(encoding="utf-8").splitlines()
    assert "--noproxy" in recorded_args
    assert recorded_args[recorded_args.index("--noproxy") + 1] == "*"


@_UNIX_ONLY
def test_http_readiness_check_times_out_with_error(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl_stub = bin_dir / "curl"
    curl_stub.write_text("#!/bin/sh\nexit 7\n", encoding="utf-8")
    curl_stub.chmod(curl_stub.stat().st_mode | stat.S_IXUSR)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "GPUSTACK_RUN_DIR": str(tmp_path / "run"),
    }

    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{BASE_SH}" && httpReadinessCheck "usage-ingest" "http://127.0.0.1:30081/readyz" 1 0.05',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "[ERROR] Timeout after 1s while waiting for usage-ingest" in result.stderr


@_UNIX_ONLY
@pytest.mark.parametrize("wanted,expected", [("true", 0), ("false", 125)])
def test_trace_ingest_backoff_only_on_restart(tmp_path, wanted, expected):
    finish = (S6_RC_DIR / "trace-ingest" / "finish").read_text()
    script = finish.replace("/etc/s6-overlay/scripts", str(BASE_SH.parent))
    result = subprocess.run(
        [
            "bash",
            "-c",
            "s6-svstat() { echo " + wanted + "; }\n"
            "sleep() { echo delay=$1; }\n" + script,
            "finish",
            "1",
            "0",
        ],
        env={**os.environ, "GPUSTACK_RUN_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=3,
    )
    assert result.returncode == expected
    assert ("delay=" in result.stdout) == (wanted == "true")


def _run_base_sh_handler(
    tmp_path: Path,
    *,
    handler: str,
    service: str,
    exit_code: int,
    exit_signal: int,
    wanted_up: str,
    initial_container_exit_code: int | None = 0,
) -> tuple[subprocess.CompletedProcess[str], str | None, bool]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)

    svstat = bin_dir / "s6-svstat"
    svstat.write_text(f"#!/bin/sh\necho {wanted_up}\n", encoding="utf-8")
    svstat.chmod(svstat.stat().st_mode | stat.S_IXUSR)

    halt_marker = tmp_path / "halt_called"
    halt_bin = bin_dir / "halt"
    halt_bin.write_text(f"#!/bin/sh\ntouch '{halt_marker}'\n", encoding="utf-8")
    halt_bin.chmod(halt_bin.stat().st_mode | stat.S_IXUSR)

    exit_code_file = tmp_path / "exitcode"
    if initial_container_exit_code is not None:
        exit_code_file.write_text(f"{initial_container_exit_code}\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "GPUSTACK_RUN_DIR": str(run_dir),
        "S6_EXIT_CODE_FILE": str(exit_code_file),
        "S6_HALT_BIN": str(halt_bin),
    }

    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{BASE_SH}" && {handler} "{service}" "{exit_code}" "{exit_signal}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    recorded_exit_code = (
        exit_code_file.read_text(encoding="utf-8").strip()
        if exit_code_file.exists()
        else None
    )
    return result, recorded_exit_code, halt_marker.exists()


@_UNIX_ONLY
@pytest.mark.parametrize(
    (
        "wanted_up",
        "exit_code",
        "exit_signal",
        "initial_exit_code",
        "expected_exit_code",
        "expect_halt",
        "expected_stderr",
    ),
    [
        # Intentional shutdown: SIGKILL from timeout-kill logs a warning,
        # preserves container exit code 0, and does not invoke halt.
        (
            "false",
            256,
            9,
            0,
            "0",
            False,
            "[WARN] Service 'pilot' terminated by signal 9",
        ),
        # Intentional shutdown: SIGTERM leaves container exit code 0.
        ("false", 256, 15, 0, "0", False, ""),
        # Intentional shutdown: non-zero exit logs a warning and preserves exit code.
        ("false", 1, 0, 0, "0", False, "[WARN] Service 'pilot' exited with code 1"),
        # Intentional shutdown: clean exit does not invoke halt.
        ("false", 0, 0, 0, "0", False, ""),
        # Intentional shutdown: preserves an existing non-zero container exit code.
        (
            "false",
            256,
            9,
            1,
            "1",
            False,
            "[WARN] Service 'pilot' terminated by signal 9",
        ),
        # Runtime SIGTERM: writes 0 (not 143) and halts container.
        ("true", 256, 15, 0, "0", True, ""),
        # Runtime SIGTERM does not clobber a prior non-zero container exit code.
        ("true", 256, 15, 1, "1", True, ""),
        # Runtime unexpected SIGKILL (e.g. OOM): propagates 137 and halts container.
        ("true", 256, 9, 0, "137", True, ""),
        # Runtime non-zero crash: propagates exit code and halts container.
        ("true", 2, 0, 0, "2", True, ""),
        # Runtime non-zero crash preserves an earlier failure exit code.
        ("true", 2, 0, 1, "1", True, ""),
    ],
)
def test_handle_service_exit(
    tmp_path,
    wanted_up,
    exit_code,
    exit_signal,
    initial_exit_code,
    expected_exit_code,
    expect_halt,
    expected_stderr,
):
    result, recorded_exit_code, halt_called = _run_base_sh_handler(
        tmp_path,
        handler="handleServiceExit",
        service="pilot",
        exit_code=exit_code,
        exit_signal=exit_signal,
        wanted_up=wanted_up,
        initial_container_exit_code=initial_exit_code,
    )

    assert result.returncode == 0, result.stderr
    assert recorded_exit_code == expected_exit_code
    assert halt_called is expect_halt
    if expected_stderr:
        assert expected_stderr in result.stderr


@_UNIX_ONLY
@pytest.mark.parametrize(
    ("exit_code", "exit_signal", "expected_stderr"),
    [
        (
            256,
            9,
            "[WARN] Service 'usage-ingest' terminated by signal 9 during shutdown",
        ),
        (256, 15, "[INFO] Service 'usage-ingest' stopped during shutdown"),
        (1, 0, "[WARN] Service 'usage-ingest' exited with code 1 during shutdown"),
    ],
)
def test_handle_optional_service_exit_during_shutdown(
    tmp_path, exit_code, exit_signal, expected_stderr
):
    result, _, halt_called = _run_base_sh_handler(
        tmp_path,
        handler="handleOptionalServiceExit",
        service="usage-ingest",
        exit_code=exit_code,
        exit_signal=exit_signal,
        wanted_up="false",
    )

    assert result.returncode == 125
    assert not halt_called
    assert expected_stderr in result.stderr
    assert "will be restarted" not in result.stderr
