"""SSH remote execution utilities for E2E testing."""

import logging
import os
import shlex
import shutil
import subprocess
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_SECRET_FLAGS = ("--database-url", "--token", "--bootstrap-password")


def _redact_secrets(args: list) -> list:
    """Return a copy of ``args`` with secret-bearing option values masked."""
    redacted = list(args)
    for i, arg in enumerate(redacted):
        for flag in _SECRET_FLAGS:
            if arg == flag and i + 1 < len(redacted):
                redacted[i + 1] = "***"
            elif arg.startswith(f"{flag}="):
                redacted[i] = f"{flag}=***"
    return redacted


class ExecutorError(Exception):
    """Command execution error."""

    pass


class SSHExecutor:
    """Execute shell commands locally or on a remote host over SSH."""

    def __init__(self, ssh_host: str = "", ssh_port: int = 22):
        """
        Initialize the executor.

        Args:
            ssh_host: SSH target in [user@]host form; empty means local execution
            ssh_port: SSH port
        """
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port

    @property
    def is_remote(self) -> bool:
        """Whether commands run on a remote host."""
        return bool(self.ssh_host)

    @property
    def host(self) -> str:
        """Hostname part of the SSH target, without the user prefix."""
        if not self.ssh_host:
            return "localhost"
        return self.ssh_host.split("@")[-1]

    def run(
        self,
        args: list,
        timeout: int = 60,
        check: bool = True,
        sudo: bool = False,
        input: str = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> subprocess.CompletedProcess:
        """
        Run a command locally or over SSH.

        Args:
            args: Command and arguments
            timeout: Timeout in seconds
            check: Raise ExecutorError on non-zero exit code
            sudo: Run the command with sudo
            input: Text passed to the command's stdin
            on_line: Optional callback invoked with each stdout line as it
                arrives, for progress visibility during long-running
                commands. The final result still contains the full output.

        Returns:
            Completed process result
        """
        safe_args = _redact_secrets(args)
        if self.is_remote:
            cmd_str = shlex.join(args)
            log_cmd_str = shlex.join(safe_args)
            if sudo:
                cmd_str = f"sudo {cmd_str}"
                log_cmd_str = f"sudo {log_cmd_str}"
            cmd = [
                "ssh",
                "-p",
                str(self.ssh_port),
                # Fail fast instead of prompting for a password.
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                # Cap the connection phase so an unreachable/wrong host
                # fails in seconds with a clear error instead of hanging
                # until the command timeout (only covers TCP + auth, the
                # command itself still gets the full `timeout`).
                "-o",
                "ConnectTimeout=10",
                self.ssh_host,
                cmd_str,
            ]
            log_cmd = cmd[:-1] + [log_cmd_str]
        elif sudo:
            cmd = ["sudo"] + args
            log_cmd = ["sudo"] + safe_args
        else:
            cmd = args
            log_cmd = safe_args

        logger.debug(f"Executing: {shlex.join(log_cmd)}")

        if on_line is None:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                input=input,
            )
        else:
            result = self._run_streaming(cmd, timeout, input, on_line)

        if check and result.returncode != 0:
            # Streaming mode merges stderr into stdout and reports an
            # empty stderr; fall back to stdout so the error still carries
            # the failure evidence.
            detail = result.stderr.strip() or result.stdout.strip()
            raise ExecutorError(
                f"Command failed with exit code {result.returncode}: " f"{detail}"
            )

        return result

    @staticmethod
    def _run_streaming(
        cmd: list, timeout: int, input: Optional[str], on_line: Callable[[str], None]
    ) -> subprocess.CompletedProcess:
        """Run a command, forwarding stdout lines to ``on_line`` as they arrive.

        Behaves like subprocess.run (returns the full output, raises
        TimeoutExpired past the deadline) except that stdout is also
        streamed line by line, so long-running commands (image pulls,
        skopeo copies) show progress instead of blocking silently.

        Reading is done on the raw file descriptor: mixing a selector with
        the buffered text wrapper misreports readiness on some platforms,
        and docker-style ``\\r`` progress refreshes must be split into
        separate events anyway.
        """
        import select as _select

        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if input is not None:
            process.stdin.write(input.encode())
            process.stdin.close()

        fd = process.stdout.fileno()
        chunks: list = []
        pending = bytearray()

        def emit_pending() -> None:
            if pending:
                chunk = pending.decode(errors="replace")
                chunks.append(chunk)
                on_line(chunk.rstrip("\n"))
                pending.clear()

        deadline = time.monotonic() + timeout
        timed_out = False
        finished = False
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                ready, _, _ = _select.select([fd], [], [], min(remaining, 1.0))
                if not ready:
                    continue
                data = os.read(fd, 65536)
                if not data:
                    finished = True
                    break
                pending.extend(data)
                # docker pull refreshes one visual line via \r; emit each
                # refresh as its own progress event
                while True:
                    nl = pending.find(b"\n")
                    cr = pending.find(b"\r")
                    if nl == -1 and cr == -1:
                        break
                    if nl == -1 or (cr != -1 and cr < nl):
                        cut = cr
                    else:
                        cut = nl
                    line_bytes = bytes(pending[:cut])
                    del pending[: cut + 1]
                    chunk = line_bytes.decode(errors="replace")
                    chunks.append(chunk)
                    on_line(chunk.rstrip("\n"))
        finally:
            if timed_out or not finished:
                if process.poll() is None:
                    process.kill()
                # Reap the child and close the pipe on timeout and on any
                # abnormal exit so neither lingers when a callback raises.
                process.wait()
                process.stdout.close()
        if timed_out:
            raise subprocess.TimeoutExpired(cmd, timeout)

        emit_pending()
        process.wait()
        process.stdout.close()
        # Re-join with newlines: framing removed the \n/\r separators, and
        # without a separator the reconstructed stdout is one unreadable
        # blob that defeats failure evidence
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=process.returncode,
            stdout="\n".join(chunks),
            stderr="",
        )

    def ensure_dir(self, path: str, mode: str = None) -> None:
        """
        Create a directory on the executor's host.

        Args:
            path: Directory path
            mode: Optional permission mode, e.g. "777"
        """
        self.run(["mkdir", "-p", str(path)])
        if mode:
            self.run(["chmod", mode, str(path)])

    def remove_dir(self, path: str) -> None:
        """Remove a directory on the executor's host, ignoring errors."""
        path = str(path)
        if self.is_remote:
            self.run(["rm", "-rf", path], check=False)
        else:
            shutil.rmtree(path, ignore_errors=True)

    def get_uid_gid(self) -> tuple:
        """
        Get the uid/gid of the executing user on the executor's host.

        Returns:
            Tuple of (uid, gid)
        """
        if self.is_remote:
            uid = int(self.run(["id", "-u"]).stdout.strip())
            gid = int(self.run(["id", "-g"]).stdout.strip())
            return uid, gid
        return os.getuid(), os.getgid()
