"""Regression tests for embedded s6 service startup timeouts and Postgres collation reindex safety."""

import os
from pathlib import Path
import re
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
S6_RC_DIR = REPO_ROOT / "pack" / "rootfs" / "etc" / "s6-overlay" / "s6-rc.d"

EXPECTED_TIMEOUT_UP_MS = {
    "apiserver": 300000,
    "controller": 300000,
    "pilot": 300000,
    "postgres": 3600000,
}

_NOTIFY_RE = re.compile(
    r"s6-notifyoncheck((?:\\\n|[^\n])+)",
    re.MULTILINE,
)


def _extract_notify_window_ms(run_script: str) -> int:
    match = _NOTIFY_RE.search(run_script)
    assert match is not None, "Expected s6-notifyoncheck invocation in run script"
    tokens = match.group(1).replace("\\\n", " ").split()

    def _flag_int(flag: str, default: int) -> int:
        if flag in tokens:
            idx = tokens.index(flag)
            return int(tokens[idx + 1])
        return default

    wait_ms = _flag_int("-w", 1000)
    attempts = _flag_int("-n", 7)
    initial_ms = _flag_int("-s", 0)
    return initial_ms + attempts * wait_ms


@pytest.mark.parametrize("service,expected_ms", sorted(EXPECTED_TIMEOUT_UP_MS.items()))
def test_s6_longrun_services_define_timeout_up_and_matching_notify_window(
    service: str, expected_ms: int
):
    svc_dir = S6_RC_DIR / service
    run_file = svc_dir / "run"
    timeout_up_file = svc_dir / "timeout-up"

    syntax = subprocess.run(
        ["bash", "-n", str(run_file)],
        capture_output=True,
        text=True,
    )
    assert syntax.returncode == 0, syntax.stderr

    assert timeout_up_file.is_file(), f"Missing {timeout_up_file}"
    timeout_up_ms = int(timeout_up_file.read_text().strip())
    assert timeout_up_ms == expected_ms

    notify_window_ms = _extract_notify_window_ms(run_file.read_text())
    assert notify_window_ms >= timeout_up_ms, (
        f"{service}: s6-notifyoncheck polling window ({notify_window_ms}ms) "
        f"must cover timeout-up ({timeout_up_ms}ms)"
    )


def _prepare_postgres_harness(
    tmp_path: Path, *, fail_reindex: bool, recovery_seconds: int = 0
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    etc_pg = tmp_path / "etc-pg"
    etc_pg.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pg_data = data_dir / "postgres"
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    events_log = tmp_path / "events.log"

    pg_conf = etc_pg / "postgresql.conf"
    pg_conf.write_text("port = 5432\n#log_directory = 'log'\n")

    (scripts_dir / "base.sh").write_text("createDir() { mkdir -p \"$1\"; }\n")
    (scripts_dir / "default-variables.sh").write_text("")
    pg_env = tmp_path / "postgres-config.sh"
    pg_env.write_text(
        f"POSTGRES_DATA_DIR={pg_data}\n"
        f"LOG_DIR={log_dir}\n"
        f"DATA_DIR={data_dir}\n"
        "EMBEDDED_DATABASE_PORT=55432\n"
    )

    def _write_exe(name: str, body: str) -> None:
        p = bin_dir / name
        p.write_text("#!/usr/bin/env bash\nset -e\n" + body + "\n")
        p.chmod(0o755)

    _write_exe(
        "gosu",
        'shift\nexec "$@"',
    )
    _write_exe("chown", "exit 0")
    _write_exe(
        "sed",
        'if [ "$1" = "-i" ]; then\n' '  exit 0\n' 'fi\n' 'exec /usr/bin/sed "$@"',
    )
    _write_exe(
        "initdb",
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "-D" ]; then mkdir -p "$2"; echo 16 > "$2/PG_VERSION"; shift 2; else shift; fi\n'
        'done\n'
        f'echo "initdb" >> "{events_log}"',
    )
    _write_exe(
        "pg_ctl",
        # Like pg_ctl, give up on a start that outlasts -t (60s by default).
        'action="${@: -1}"\n'
        'wait_seconds=60\n'
        'while [ $# -gt 0 ]; do\n'
        '  if [ "$1" = "-t" ]; then wait_seconds="$2"; fi\n'
        '  shift\n'
        'done\n'
        f'echo "pg_ctl:$action" >> "{events_log}"\n'
        f'if [ "$action" = start ] && [ "$wait_seconds" -lt {recovery_seconds} ]; then\n'
        '  echo "pg_ctl: server did not start in time" >&2\n'
        '  exit 1\n'
        'fi',
    )
    reindex_action = (
        'echo "ERROR: could not create unique index" >&2; exit 1'
        if fail_reindex
        else "exit 0"
    )
    _write_exe(
        "psql",
        'query=""\n'
        'for arg in "$@"; do query="$arg"; done\n'
        'case "$query" in\n'
        '  *"FROM pg_roles"*)\n'
        '    echo "1" ;;\n'
        '  *"FROM pg_database WHERE datname"*)\n'
        '    echo "1" ;;\n'
        '  *"pg_database_collation_actual_version"*)\n'
        '    echo "gpustack|2.31|2.35" ;;\n'
        '  "REINDEX DATABASE"*)\n'
        f'    echo "psql:REINDEX" >> "{events_log}"\n'
        f'    {reindex_action} ;;\n'
        '  "ALTER DATABASE"*)\n'
        f'    echo "psql:REFRESH_COLLATION" >> "{events_log}" ;;\n'
        'esac',
    )
    _write_exe(
        "s6-notifyoncheck",
        f'echo "s6-notifyoncheck:$*" >> "{events_log}"',
    )

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "SCRIPT_ROOT": str(scripts_dir),
        "GPUSTACK_POSTGRES_CONFIG": str(pg_env),
        "PGCONFIG_FILE": str(pg_conf),
    }
    env.pop("POSTGRES_PASSWORD", None)
    return env, events_log, data_dir / "postgres_root_pass"


def test_postgres_run_aborts_without_refreshing_collation_when_reindex_fails(tmp_path):
    env, events_log, _ = _prepare_postgres_harness(tmp_path, fail_reindex=True)
    run_file = S6_RC_DIR / "postgres" / "run"

    res = subprocess.run(
        ["bash", str(run_file)],
        env=env,
        capture_output=True,
        text=True,
    )

    events = events_log.read_text().splitlines() if events_log.exists() else []
    assert res.returncode != 0
    assert "psql:REINDEX" in events
    assert "psql:REFRESH_COLLATION" not in events
    assert "pg_ctl:stop" in events
    assert not any(ev.startswith("s6-notifyoncheck:") for ev in events)
    assert "could not create unique index" in (res.stdout + res.stderr)


def test_postgres_run_generates_password_reindexes_and_execs_notifyoncheck(tmp_path):
    env, events_log, pass_file = _prepare_postgres_harness(tmp_path, fail_reindex=False)
    run_file = S6_RC_DIR / "postgres" / "run"

    res = subprocess.run(
        ["bash", str(run_file)],
        env=env,
        capture_output=True,
        text=True,
    )

    assert res.returncode == 0, res.stdout + res.stderr
    assert pass_file.is_file()
    assert len(pass_file.read_text().strip()) == 16
    events = events_log.read_text().splitlines()
    assert "psql:REINDEX" in events
    assert "psql:REFRESH_COLLATION" in events
    assert "pg_ctl:stop" in events
    assert any("s6-notifyoncheck:" in ev and "-n 720" in ev for ev in events)


def test_postgres_run_waits_for_long_crash_recovery(tmp_path):
    """Crash recovery that outlasts pg_ctl's default wait must not abort the
    service: every abort discards the replay and the next start begins again."""
    env, events_log, _ = _prepare_postgres_harness(
        tmp_path, fail_reindex=False, recovery_seconds=1800
    )

    res = subprocess.run(
        ["bash", str(S6_RC_DIR / "postgres" / "run")],
        env=env,
        capture_output=True,
        text=True,
    )

    assert res.returncode == 0, res.stdout + res.stderr
    events = events_log.read_text().splitlines()
    assert any(ev.startswith("s6-notifyoncheck:") for ev in events)
