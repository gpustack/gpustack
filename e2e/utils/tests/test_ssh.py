"""Unit tests for command secret redaction and streaming cleanup."""

import logging
import subprocess

import pytest

from e2e.utils import ssh as ssh_mod
from e2e.utils.ssh import SSHExecutor


def test_local_debug_log_masks_worker_token_and_bootstrap_password(monkeypatch, caplog):
    monkeypatch.setattr(
        ssh_mod.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="ok", stderr=""
        ),
    )
    executor = SSHExecutor("")

    with caplog.at_level(logging.DEBUG, logger="e2e.utils.ssh"):
        executor.run(
            [
                "docker",
                "run",
                "img",
                "--token",
                "worker-tok-secret",
                "--bootstrap-password=boot-secret",
            ]
        )

    assert "worker-tok-secret" not in caplog.text
    assert "boot-secret" not in caplog.text
    assert "***" in caplog.text


def test_remote_debug_log_masks_secrets_inside_joined_command(monkeypatch, caplog):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(ssh_mod.subprocess, "run", fake_run)
    executor = SSHExecutor("user@192.0.2.1")

    with caplog.at_level(logging.DEBUG, logger="e2e.utils.ssh"):
        executor.run(
            ["gpustack", "start", "--token", "worker-tok-secret"],
            sudo=True,
        )

    assert "worker-tok-secret" not in caplog.text
    # Execution command itself must still carry the real token
    assert "worker-tok-secret" in " ".join(captured["cmd"])


class _FakeStdout:
    def __init__(self, fd=99):
        self.fd = fd
        self.closed = False

    def fileno(self):
        return self.fd

    def close(self):
        self.closed = True


class _FakeProcess:
    def __init__(self, running=True):
        self.stdout = _FakeStdout()
        self.running = running
        self.killed = False
        self.waited = False
        self.returncode = None

    def poll(self):
        return None if self.running else 0

    def kill(self):
        self.killed = True
        self.running = False
        self.returncode = -9

    def wait(self):
        self.waited = True
        self.running = False
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_streaming_kills_and_reaps_child_when_on_line_raises(monkeypatch):
    import select

    fake = _FakeProcess(running=True)
    monkeypatch.setattr(ssh_mod.subprocess, "Popen", lambda *a, **kw: fake)
    monkeypatch.setattr(select, "select", lambda fds, r, w, t: (list(fds), [], []))

    reads = iter([b"line1\n", b""])
    monkeypatch.setattr(ssh_mod.os, "read", lambda fd, n: next(reads))

    def boom(line):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        ssh_mod.SSHExecutor._run_streaming(
            ["docker", "pull", "img"], timeout=5, input=None, on_line=boom
        )

    assert fake.killed is True
    assert fake.waited is True
    assert fake.stdout.closed is True


def test_streaming_normal_completion_returns_output_without_kill(monkeypatch):
    import select

    fake = _FakeProcess(running=True)
    monkeypatch.setattr(ssh_mod.subprocess, "Popen", lambda *a, **kw: fake)
    monkeypatch.setattr(select, "select", lambda fds, r, w, t: (list(fds), [], []))

    reads = iter([b"line1\nline2", b" rest\n", b""])
    monkeypatch.setattr(ssh_mod.os, "read", lambda fd, n: next(reads))

    lines = []
    result = ssh_mod.SSHExecutor._run_streaming(
        ["docker", "pull", "img"], timeout=5, input=None, on_line=lines.append
    )

    assert fake.killed is False
    assert fake.waited is True
    assert fake.stdout.closed is True
    assert result.returncode == 0
    assert result.stdout == "line1\nline2 rest"
    assert lines == ["line1", "line2 rest"]
