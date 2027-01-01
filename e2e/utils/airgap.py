"""Airgap offline-deployment sandbox driver.

The sandbox (see ``e2e/fixtures/airgap/sandbox/``) reproduces the customer
airgap topology on a single GPU host: an internal-only Docker network holds
a Docker-in-Docker workspace plus a private registry; GPUStack runs inside
the workspace and pulls its images through the registry mirror, which is
the offline distribution path under test.

This module drives the sandbox scripts over SSH. All commands run on the
target host; the test runner only needs network access to the host's
published UI port.
"""

import json
import logging
import shlex
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import allure

from e2e.utils.config import AirgapConfig, AirgapVersionConfig
from e2e.utils.ssh import ExecutorError, SSHExecutor

logger = logging.getLogger(__name__)

SANDBOX_FIXTURE_DIR = (
    Path(__file__).resolve().parent.parent / "fixtures" / "airgap" / "sandbox"
)

# Files pushed to the target host, relative to the sandbox fixture dir.
# Directories are expressed by their path; parents are created on upload.
SANDBOX_FILES = (
    "docker-compose.yml",
    "Caddyfile",
    "dind/Dockerfile",
    "dind/daemon.json",
    "prep.sh",
    "run.sh",
    "reset.sh",
    "deploy.sh",
)


class AirgapError(Exception):
    """Airgap sandbox operation failure."""


class AirgapSandbox:
    """Drive the airgap sandbox on a GPU host via SSH.

    The scripts on the host are the source of truth for the mechanics;
    this class only uploads them, writes ``.env`` from e2e config and wraps
    the commands whose output the tests assert on.
    """

    def __init__(
        self, executor: SSHExecutor, config: AirgapConfig, version: AirgapVersionConfig
    ):
        self.executor = executor
        self.config = config
        self.version = version
        # Resolve ~ against the remote home: every command below passes
        # paths through shlex.quote, which would keep a literal tilde
        self.sandbox_dir = executor.run(
            ["bash", "-c", f"echo {config.sandbox_dir.replace('~', '$HOME')}"]
        ).stdout.strip()
        self.data_dir = executor.run(
            ["bash", "-c", f"echo {config.data_dir.replace('~', '$HOME')}"]
        ).stdout.strip()

    # ------------------------------------------------------------------
    # low-level helpers
    # ------------------------------------------------------------------

    def host(
        self,
        command: str,
        timeout: int = 120,
        check: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> subprocess.CompletedProcess:
        """Run a shell command inside the sandbox directory on the host."""
        wrapped = f"cd {shlex.quote(self.sandbox_dir)} && {command}"
        return self.executor.run(
            ["bash", "-c", wrapped], timeout=timeout, check=check, on_line=on_line
        )

    def inner(
        self,
        command: str,
        timeout: int = 120,
        check: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
    ):
        """Run a shell command inside the DinD workspace container."""
        quoted = shlex.quote(command)
        return self.host(
            f"docker compose exec -T workspace sh -c {quoted}",
            timeout=timeout,
            check=check,
            on_line=on_line,
        )

    def inner_docker(
        self,
        args: str,
        timeout: int = 120,
        check: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
    ):
        """Run a docker CLI command against the inner dockerd."""
        return self.inner(
            f"docker {args}", timeout=timeout, check=check, on_line=on_line
        )

    def attach(self, name: str, content: str) -> None:
        """Attach command output to the Allure report as evidence."""
        allure.attach(
            (content or "").strip(),
            name=name,
            attachment_type=allure.attachment_type.TEXT,
        )

    def run_attached(
        self, attachment_name: str, operation: Callable[[], str], tail: int = 0
    ) -> None:
        """Attach an operation's output, including failed command output."""
        try:
            output = operation()
        except Exception as e:
            self.attach(attachment_name, str(e))
            raise
        if tail:
            output = "\n".join(output.splitlines()[-tail:])
        self.attach(attachment_name, output)

    # ------------------------------------------------------------------
    # provisioning
    # ------------------------------------------------------------------

    def upload(self) -> None:
        """Copy the sandbox scripts to the target host (idempotent)."""
        if not SANDBOX_FIXTURE_DIR.is_dir():
            raise AirgapError(f"sandbox fixture dir missing: {SANDBOX_FIXTURE_DIR}")
        for rel in SANDBOX_FILES:
            path = SANDBOX_FIXTURE_DIR / rel
            if not path.is_file():
                raise AirgapError(f"sandbox fixture file missing: {path}")
            dest = f"{self.sandbox_dir}/{rel}"
            self.executor.run(
                ["bash", "-c", f"mkdir -p $(dirname {shlex.quote(dest)})"],
            )
            result = self.executor.run(
                ["bash", "-c", f"tee {shlex.quote(dest)} >/dev/null"],
                input=path.read_text(),
            )
            if result.returncode != 0:
                raise AirgapError(f"failed to upload {rel}: {result.stderr}")
            if rel.endswith(".sh"):
                self.executor.run(["bash", "-c", f"chmod +x {shlex.quote(dest)}"])
        logger.info(
            "sandbox uploaded to %s:%s", self.executor.ssh_host, self.sandbox_dir
        )

    def write_env(self, version: Optional[AirgapVersionConfig] = None) -> None:
        """Write the sandbox .env on the host for the given version triple."""
        version = version or self.version
        cfg = self.config
        env_values = [
            ("AIRGAP_DATA", self.data_dir),
            ("GPUSTACK_TAG", version.gpustack_tag),
            ("CUDA_VERSION", version.cuda_version),
            ("VLLM_VERSION", version.vllm_version),
            ("MODEL_REPO", cfg.model_repo),
            ("MODEL_NAME", cfg.model_name),
            ("CONTAINER_NAME", cfg.container_name),
            ("BOOTSTRAP_PASSWORD", cfg.bootstrap_password),
            ("GPU_MEM_UTIL", cfg.gpu_mem_util),
            ("REGISTRY_PORT", cfg.registry_port),
            ("UI_PORT", cfg.ui_port),
        ]
        env = (
            "\n".join(f"{key}={shlex.quote(str(value))}" for key, value in env_values)
            + "\n"
        )
        env_path = shlex.quote(self.sandbox_dir + '/.env')
        result = self.executor.run(
            [
                "bash",
                "-c",
                f"touch {env_path} && chmod 600 {env_path} && "
                f"tee {env_path} >/dev/null",
            ],
            input=env,
        )
        if result.returncode != 0:
            raise AirgapError(f"failed to write .env: {result.stderr}")
        self.version = version
        logger.info(
            "sandbox env: gpustack=%s cuda=%s vllm=%s",
            version.gpustack_tag,
            version.cuda_version,
            version.vllm_version,
        )

    # ------------------------------------------------------------------
    # round lifecycle (script wrappers)
    # ------------------------------------------------------------------

    @staticmethod
    def _progress_logger():
        """Line throttler for long-running script output.

        Streams interesting lines to the test log (pytest live log / CI
        console) as they arrive, so waits like multi-GB image pushes show
        progress instead of blocking silently. Noisy progress families are
        collapsed: docker ``\r`` refreshes to their final line, repeated
        ``Copying blob`` id-duplicates to one, and plain repeats are logged
        at most every 5 seconds.
        """
        last_log_at = 0.0
        last_line = None

        def emit(line: str) -> None:
            nonlocal last_log_at, last_line
            # docker pull refreshes the same visual line via \r; ssh
            # delivers them as one long "line" containing \r — keep the
            # final segment only
            if "\r" in line:
                line = line.split("\r")[-1]
            if not line.strip():
                return
            now = time.monotonic()
            # "Copying blob <id>" repeats per layer attempt; ids differ, so
            # also collapse consecutive identical lines to a 5s heartbeat
            if line == last_line and now - last_log_at < 5:
                return
            last_line = line
            last_log_at = now
            logger.info("[sandbox] %s", line)

        return emit

    def _run_script(self, script: str, timeout: int, progress: bool = False) -> str:
        result = self.host(
            f"./{script}",
            timeout=timeout,
            check=False,
            on_line=self._progress_logger() if progress else None,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise ExecutorError(
                f"{script} failed with exit code {result.returncode}:\n{output}"
            )
        return output

    def reset(self, timeout: int = 300) -> str:
        """Wipe the workspace filesystems; keep registry and model cache."""
        return self._run_script("reset.sh", timeout)

    def prep(self, timeout: int = 3600) -> str:
        """Build/start the stack and push the offline image set."""
        return self._run_script("prep.sh", timeout, progress=True)

    def start_gpustack(self, timeout: int = 600) -> str:
        """(Re)start the inner GPUStack container for the current .env tag."""
        return self._run_script("run.sh", timeout)

    def deploy_model(self, timeout: int = 1800) -> str:
        """Deploy the staged model and wait for the instance to run."""
        return self._run_script("deploy.sh", timeout)

    # ------------------------------------------------------------------
    # observation helpers
    # ------------------------------------------------------------------

    COMPOSE_SERVICES = ("registry", "workspace", "ui-proxy")

    def running_gpustack_image(self) -> str:
        """Image used by the current GPUStack container, if one exists."""
        result = self.inner_docker(
            f"ps --filter name={shlex.quote(self.config.container_name)} "
            "--format '{{.Image}}'",
            check=False,
        )
        return (result.stdout or "").strip()

    def round_reusable(self) -> bool:
        """Whether the sandbox from a previous round can be reused as-is.

        Reuse requires: all compose services running, the inner dockerd
        responsive, the gpustack container running the currently configured
        image tag, the runner tag for the configured cuda/vllm version
        already in the private registry, and the model staged in the cache.
        Any miss (or probe error) means the caller must run a full
        reset + prep + start round — reuse is a fast path, never a repair
        path.
        """
        try:
            ps = self.host(
                "docker compose ps --format '{{.Service}}:{{.Status}}'", check=False
            )
            running = {
                line.split(":", 1)[0]
                for line in (ps.stdout or "").splitlines()
                if ":Up" in line
            }
            if not all(s in running for s in self.COMPOSE_SERVICES):
                return False

            if self.inner("docker info >/dev/null", check=False).returncode != 0:
                return False

            expected_image = f"gpustack/gpustack:{self.version.gpustack_tag}"
            if self.running_gpustack_image() != expected_image:
                return False

            runner_tag = (
                f"cuda{self.version.cuda_version}" f"-vllm{self.version.vllm_version}"
            )
            if runner_tag not in self.registry_tags("gpustack/runner"):
                return False

            model_dir = self.config.model_repo.rstrip("/").split("/")[-1]
            staged = self.host(
                "test -f "
                + shlex.quote(
                    f"{self.data_dir}/gpustack/cache/{model_dir}/config.json"
                ),
                check=False,
            )
            return staged.returncode == 0
        except Exception:  # noqa: BLE001 - reuse is best-effort only
            logger.info(
                "round reuse probe failed; a full round will run", exc_info=True
            )
            return False

    def compose_ps(self) -> str:
        result = self.host(
            "docker compose ps --format '{{.Name}}|{{.Status}}'", check=False
        )
        return result.stdout + result.stderr

    def inner_registry_config(self) -> str:
        result = self.inner_docker(
            "info 2>/dev/null | grep -iA 10 Registry", check=False
        )
        return result.stdout + result.stderr

    def inner_images(self) -> str:
        result = self.inner_docker(
            "images --format '{{.Repository}}:{{.Tag}}'", check=False
        )
        return result.stdout + result.stderr

    def inner_pull(self, image: str, timeout: int = 900, check: bool = True):
        """Pull an image on the inner dockerd (through the registry mirror).

        Streams progress lines to the test log — multi-GB pulls are the
        longest waits in the suite.
        """
        quoted = shlex.quote(image)
        return self.inner(
            f"docker pull {quoted}",
            timeout=timeout,
            check=check,
            on_line=self._progress_logger(),
        )

    @staticmethod
    def pull_output(result: subprocess.CompletedProcess) -> str:
        """Readable pull output: split \r-separated docker progress into lines.

        The streamed stdout keeps docker's carriage-return refreshes as one
        blob (in-flight lines are already logged); for failure evidence the
        blob is unreadable, so re-split it here.
        """
        output = (result.stdout or "") + (result.stderr or "")
        return "\n".join(line for line in output.splitlines() if line.strip())

    def inner_rmi(self, image: str, timeout: int = 120) -> str:
        result = self.inner_docker(f"rmi -f {shlex.quote(image)}", check=False)
        return result.stdout + result.stderr

    def registry_tags(self, repo: str) -> list:
        """Tags present in the private registry for a repository."""
        port = self.config.registry_port
        result = self.host(
            f"curl -s http://localhost:{port}/v2/{shlex.quote(repo)}/tags/list",
            check=False,
        )
        try:
            return json.loads(result.stdout or "{}").get("tags") or []
        except json.JSONDecodeError:
            return []

    def registry_logs(self, grep: str = "", tail: int = 40) -> str:
        """Recent registry container logs, optionally filtered."""
        filter_cmd = f"| grep -E {shlex.quote(grep)}" if grep else ""
        result = self.host(
            f"docker compose logs --tail {int(tail)} registry 2>&1 {filter_cmd}",
            check=False,
        )
        return result.stdout + result.stderr

    def registry_blob_hits(self, repo: str = "gpustack", baseline: int = 0) -> int:
        """Count successful blob GETs served by the private registry.

        The count is cumulative for the lifetime of the registry container,
        and reset keeps the registry, so it spans sandbox rounds. To measure
        a single event (one pull), snapshot the count beforehand and pass it
        as ``baseline``; only requests served since then are counted. The
        result can go negative when the registry container was recreated in
        between; callers assert on it, so that surfaces as a failure.
        """
        result = self.host(
            "docker compose logs registry 2>&1 | grep -cE "
            f"'GET /v2/{repo}/.*blobs.* 200 '",
            check=False,
        )
        try:
            total = int((result.stdout or "0").strip().splitlines()[-1])
        except (ValueError, IndexError):
            total = 0
        return total - baseline

    def stop_registry(self) -> None:
        self.host("docker compose stop registry", timeout=120)

    def start_registry(self) -> None:
        self.host("docker compose start registry", timeout=120)

    # ------------------------------------------------------------------
    # access
    # ------------------------------------------------------------------

    @property
    def host_ip(self) -> str:
        return self.executor.host

    @property
    def ui_url(self) -> str:
        cfg = self.config
        if cfg.server_url:
            return cfg.server_url.rstrip("/")
        return f"http://{self.host_ip}:{cfg.ui_port}"
