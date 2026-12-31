"""Docker utilities for E2E testing."""

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from e2e.utils.ssh import ExecutorError, SSHExecutor

logger = logging.getLogger(__name__)


class DockerError(Exception):
    """Docker operation error."""

    pass


# Container role of the session-shared GPUStack server auto-deployed for
# client-based tests. It survives cleanup_all so its data persists.
SHARED_SERVER_ROLE = "shared-server"


_SECRET_FLAGS = ("--database-url", "--token", "--bootstrap-password")


def _redact_secrets(args: list) -> list:
    """Return a copy of the command with secret-bearing values masked."""
    redacted = list(args)
    for i, arg in enumerate(redacted):
        for flag in _SECRET_FLAGS:
            if arg == flag and i + 1 < len(redacted):
                redacted[i + 1] = "***"
            elif arg.startswith(f"{flag}="):
                redacted[i] = f"{flag}=***"
    return redacted


def _docker_volume_args(extra_volumes: list) -> list:
    """Expand volume bindings into --volume flag pairs.

    Args:
        extra_volumes: Entries in the same form docker --volume accepts,
            e.g. "/host/dir:/container/dir[:ro]".

    Returns:
        [--volume, v1, --volume, v2, ...] for the docker command line.
    """
    args = []
    for volume in extra_volumes or []:
        args.extend(["--volume", volume])
    return args


def _docker_env_args(env: dict) -> list:
    """Expand environment variables into -e flag pairs.

    Args:
        env: Mapping of variable names to values; values are rendered as-is.

    Returns:
        [-e, K1=V1, -e, K2=V2, ...] for the docker command line.
    """
    args = []
    for key, value in (env or {}).items():
        args.extend(["-e", f"{key}={value}"])
    return args


@dataclass
class ContainerInfo:
    """Container information."""

    id: str
    name: str
    image: str
    status: str


class DockerManager:
    """Docker manager for deployment testing."""

    def __init__(
        self,
        image: str = "gpustack/gpustack:dev",
        container_prefix: str = "gpustack-e2e",
        cache_dir: str = "/tmp/gpustack-e2e/cache",
        runtime: str = "nvidia",
        use_sudo: bool = False,
        executor: SSHExecutor = None,
    ):
        """
        Initialize Docker manager.

        Args:
            image: GPUStack image
            container_prefix: Container name prefix
            cache_dir: Cache directory path on the Docker host
            runtime: GPU runtime (nvidia, or empty string to disable)
            use_sudo: Whether to use sudo for docker commands
            executor: Command executor; defaults to local execution
        """
        self.image = image
        self.container_prefix = container_prefix
        self.cache_dir = Path(cache_dir)
        self.runtime = runtime
        self.use_sudo = use_sudo
        self.executor = executor or SSHExecutor()

        self._check_docker()

    def _check_docker(self):
        """Check if Docker is available."""
        try:
            result = self.executor.run(
                ["docker", "version"],
                timeout=10,
                check=False,
                sudo=self.use_sudo,
            )
        except FileNotFoundError as e:
            raise DockerError(f"Command not found: {e.filename}")
        except subprocess.TimeoutExpired:
            raise DockerError("Docker command timed out")
        if result.returncode != 0:
            raise DockerError(f"Docker not available: {result.stderr}")

    def _run_command(
        self,
        args: list,
        timeout: int = 60,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        """Run a Docker command."""
        try:
            return self.executor.run(
                ["docker"] + args,
                timeout=timeout,
                check=check,
                sudo=self.use_sudo,
            )
        except ExecutorError as e:
            raise DockerError(str(e))

    def _get_container_name(self, role: str = "server") -> str:
        """Get container name with prefix."""
        return f"{self.container_prefix}-{role}"

    def pull_image(self, image: str = None) -> None:
        """Pull Docker image."""
        image = image or self.image
        logger.info(f"Pulling image: {image}")
        self._run_command(["pull", image], timeout=600)

    def run_allinone(
        self,
        container_name: str = None,
        image: str = None,
        bootstrap_password: str = "Admin@123",
        cache_dir: str = None,
        data_dir: str = None,
        runtime: str = None,
        server_port: int = 80,
        privileged: bool = True,
        mount_docker_sock: bool = True,
        enable_worker: bool = True,
        debug: bool = True,
        disable_update_check: bool = True,
        extra_args: list = None,
        extra_volumes: list = None,
        env: dict = None,
    ) -> str:
        """
        Start GPUStack in all-in-one mode (Server + Worker).

        Equivalent to:
            docker run -d --name <name> \\
                --restart=unless-stopped \\
                --network host \\
                --privileged \\
                --runtime nvidia \\
                --volume /var/run/docker.sock:/var/run/docker.sock \\
            --volume <cache_dir>:/var/lib/gpustack/cache \\
            <image> --bootstrap-password <pwd> --enable-worker \\
                --debug --disable-update-check

        Args:
            container_name: Container name
            image: Docker image
            bootstrap_password: Admin password
            cache_dir: Cache directory path
            runtime: GPU runtime
            server_port: Host port exposed by the GPUStack gateway
            privileged: Enable privileged mode
            mount_docker_sock: Mount docker.sock
            enable_worker: Pass --enable-worker to GPUStack. Disable for
                pre-2.0.1 images, whose CLI does not know the flag; their
                embedded worker is on by default.
            debug: Enable debug mode
            disable_update_check: Disable update check
            extra_args: Extra GPUStack arguments
            extra_volumes: Extra volume bindings, e.g. "/host/dir:/container/dir:ro"
            env: Environment variables passed to the container

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("allinone")
        image = image or self.image
        cache_dir = cache_dir or str(self.cache_dir)
        runtime = runtime if runtime is not None else self.runtime

        # Ensure cache directory exists on the Docker host
        self.executor.ensure_dir(cache_dir)
        if data_dir:
            self.executor.ensure_dir(data_dir)

        # Build command
        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart=unless-stopped",
            "--network",
            "host",
        ]

        if privileged:
            cmd.append("--privileged")

        if runtime:
            cmd.extend(["--runtime", runtime])

        if mount_docker_sock:
            cmd.extend(["--volume", "/var/run/docker.sock:/var/run/docker.sock"])
        if data_dir:
            cmd.extend(["--volume", f"{data_dir}:/var/lib/gpustack"])

        # Mount cache directory
        cmd.extend(["--volume", f"{cache_dir}:/var/lib/gpustack/cache"])

        cmd.extend(_docker_volume_args(extra_volumes))
        cmd.extend(_docker_env_args(env))

        # Image
        cmd.append(image)

        # GPUStack arguments
        cmd.extend(["--bootstrap-password", bootstrap_password])
        if enable_worker:
            cmd.append("--enable-worker")

        if debug:
            cmd.append("--debug")

        if disable_update_check:
            cmd.append("--disable-update-check")

        if server_port != 80:
            cmd.extend(["--port", str(server_port)])

        if extra_args:
            cmd.extend(extra_args)

        logger.info(f"Starting GPUStack all-in-one container: {container_name}")
        logger.info(f"Image: {image}")
        logger.debug(f"Full command: docker {' '.join(_redact_secrets(cmd))}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"Container started: {container_id[:12]}")
        return container_id

    def run_server_only(
        self,
        container_name: str = None,
        image: str = None,
        bootstrap_password: str = "Admin@123",
        cache_dir: str = None,
        debug: bool = True,
        disable_update_check: bool = True,
        extra_args: list = None,
        extra_volumes: list = None,
        env: dict = None,
        use_host_network: bool = True,
        port_mappings: list = None,
    ) -> str:
        """
        Start GPUStack in server-only mode (without Worker).

        Equivalent to:
            docker run -d --name <name> \\
                --restart=unless-stopped \\
                --network host \\
                --volume <cache_dir>:/var/lib/gpustack/cache \\
                <image> --bootstrap-password <pwd> --debug --disable-update-check

        Args:
            container_name: Container name
            image: Docker image
            bootstrap_password: Admin password
            cache_dir: Cache directory path
            debug: Enable debug mode
            disable_update_check: Disable update check
            extra_args: Extra GPUStack arguments
            extra_volumes: Extra volume bindings, e.g. "/host/dir:/container/dir:ro"
            env: Environment variables passed to the container
            use_host_network: Use the host network instead of Docker's bridge
            port_mappings: Port bindings in docker --publish format

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("server")
        image = image or self.image
        cache_dir = cache_dir or str(self.cache_dir)

        self.executor.ensure_dir(cache_dir)

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart=unless-stopped",
        ]
        if use_host_network:
            cmd.extend(["--network", "host"])
        for mapping in port_mappings or []:
            cmd.extend(["--publish", mapping])
        cmd.extend(["--volume", f"{cache_dir}:/var/lib/gpustack/cache"])

        cmd.extend(_docker_volume_args(extra_volumes))
        cmd.extend(_docker_env_args(env))

        cmd.append(image)
        cmd.extend(["--bootstrap-password", bootstrap_password])

        if debug:
            cmd.append("--debug")

        if disable_update_check:
            cmd.append("--disable-update-check")

        if extra_args:
            cmd.extend(extra_args)

        logger.info(f"Starting GPUStack server-only container: {container_name}")
        logger.info(f"Image: {image}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"Container started: {container_id[:12]}")
        return container_id

    def run_worker(
        self,
        server_url: str,
        token: str,
        container_name: str = None,
        worker_name: str = None,
        image: str = None,
        cache_dir: str = None,
        runtime: str = None,
        privileged: bool = True,
        mount_docker_sock: bool = True,
        debug: bool = True,
        extra_args: list = None,
        extra_volumes: list = None,
        env: dict = None,
    ) -> str:
        """
        Start GPUStack Worker container.

        Equivalent to:
            docker run -d --name <name> \\
                --restart=unless-stopped \\
                --network host \\
                --privileged \\
                --runtime nvidia \\
                --volume /var/run/docker.sock:/var/run/docker.sock \\
                --volume <cache_dir>:/var/lib/gpustack/cache \\
                <image> --server-url <url> --token <token> --debug

        Args:
            server_url: GPUStack server URL
            token: Worker registration token
            container_name: Container name
            worker_name: Worker name
            image: Docker image
            cache_dir: Cache directory path
            runtime: GPU runtime
            privileged: Enable privileged mode
            mount_docker_sock: Mount docker.sock
            debug: Enable debug mode
            extra_args: Extra GPUStack arguments
            extra_volumes: Extra volume bindings, e.g. "/host/dir:/container/dir:ro"
            env: Environment variables passed to the container

        Returns:
            Container ID
        """
        worker_name = worker_name or "worker-1"
        container_name = container_name or self._get_container_name(
            f"worker-{worker_name}"
        )
        image = image or self.image
        cache_dir = cache_dir or str(self.cache_dir / f"worker-{worker_name}")
        runtime = runtime if runtime is not None else self.runtime

        # A custom-named worker container defeats the runtime's mirrored-
        # deployment auto-detection, and the failure is silent: the runner
        # gets no mounts and crashes treating the model path as a repo id.
        # Naming the deployer explicitly is the documented remedy.
        env = dict(env or {})
        env.setdefault("GPUSTACK_RUNTIME_DEPLOY_MIRRORED_NAME", container_name)

        self.executor.ensure_dir(cache_dir)

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart=unless-stopped",
            "--network",
            "host",
        ]

        if privileged:
            cmd.append("--privileged")

        if runtime:
            cmd.extend(["--runtime", runtime])

        if mount_docker_sock:
            cmd.extend(["--volume", "/var/run/docker.sock:/var/run/docker.sock"])

        cmd.extend(["--volume", f"{cache_dir}:/var/lib/gpustack/cache"])

        cmd.extend(_docker_volume_args(extra_volumes))
        cmd.extend(_docker_env_args(env))

        cmd.append(image)

        cmd.extend(
            [
                "--server-url",
                server_url,
                "--token",
                token,
            ]
        )

        if debug:
            cmd.append("--debug")

        if extra_args:
            cmd.extend(extra_args)

        logger.info(f"Starting GPUStack worker container: {container_name}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"Worker container started: {container_id[:12]}")
        return container_id

    def run_postgres(
        self,
        container_name: str = None,
        image: str = "postgres:13.0",
        port: int = 15432,
        user: str = "root",
        password: str = "Root123",
        database: str = "gpustack",
    ) -> str:
        """
        Start a PostgreSQL container for external database deployment tests.

        Equivalent to:
        docker run -d --name <name> \\
            --restart always \\
            -p <port>:5432 \\
            -e POSTGRES_PASSWORD=<password> \\
            -e POSTGRES_USER=<user> \\
            -e POSTGRES_DB=<database> \\
            <image>

        Args:
            container_name: Container name
            image: PostgreSQL image (tag selects the version)
            port: Host port mapped to container port 5432
            user: Superuser name
            password: Superuser password
            database: Database created for GPUStack

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("postgres")

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart",
            "always",
            "-p",
            f"{port}:5432",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "-e",
            f"POSTGRES_USER={user}",
            "-e",
            f"POSTGRES_DB={database}",
            image,
        ]

        logger.info(f"Starting PostgreSQL container: {container_name}")
        logger.info(f"Image: {image}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"PostgreSQL container started: {container_id[:12]}")
        return container_id

    def wait_for_postgres_ready(
        self,
        container_name: str,
        user: str = "root",
        database: str = "gpustack",
        timeout: int = 60,
        interval: int = 2,
    ) -> bool:
        """Wait until PostgreSQL accepts connections."""
        start_time = time.time()

        while time.time() - start_time < timeout:
            result = self._run_command(
                ["exec", container_name, "pg_isready", "-U", user, "-d", database],
                check=False,
            )
            if result.returncode == 0:
                logger.info(f"PostgreSQL container {container_name} is ready")
                return True
            time.sleep(interval)

        raise DockerError(
            f"Timeout waiting for PostgreSQL {container_name} to be ready"
        )

    def run_mysql(
        self,
        container_name: str = None,
        image: str = "mysql:8.0.36",
        port: int = 13306,
        root_password: str = "Root123",
        database: str = "gpustack",
    ) -> str:
        """
        Start a MySQL container for external database deployment tests.

        Equivalent to:
        docker run -d --name <name> \\
            --restart always \\
            -p <port>:3306 \\
            -e MYSQL_ROOT_PASSWORD=<root_password> \\
            -e MYSQL_DATABASE=<database> \\
            <image>

        Args:
            container_name: Container name
            image: MySQL image (tag selects the version)
            port: Host port mapped to container port 3306
            root_password: Root user password
            database: Database created for GPUStack

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("mysql")

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart",
            "always",
            "-p",
            f"{port}:3306",
            "-e",
            f"MYSQL_ROOT_PASSWORD={root_password}",
            "-e",
            f"MYSQL_DATABASE={database}",
            image,
        ]

        logger.info(f"Starting MySQL container: {container_name}")
        logger.info(f"Image: {image}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"MySQL container started: {container_id[:12]}")
        return container_id

    def wait_for_mysql_ready(
        self,
        container_name: str,
        password: str = "Root123",
        timeout: int = 120,
        interval: int = 3,
    ) -> bool:
        """Wait until MySQL accepts connections."""
        start_time = time.time()

        while time.time() - start_time < timeout:
            result = self._run_command(
                [
                    "exec",
                    container_name,
                    "mysqladmin",
                    "ping",
                    "-h",
                    "127.0.0.1",
                    "-uroot",
                    f"-p{password}",
                    "--silent",
                ],
                check=False,
            )
            if result.returncode == 0:
                logger.info(f"MySQL container {container_name} is ready")
                return True
            time.sleep(interval)

        raise DockerError(f"Timeout waiting for MySQL {container_name} to be ready")

    def run_opengauss(
        self,
        container_name: str = None,
        image: str = "opengauss:6.0.5",
        port: int = 15432,
        password: str = "Root@123",
    ) -> str:
        """
        Start an openGauss container for external database deployment tests.

        Equivalent to:
        docker run -d --name <name> \\
            --restart always \\
            --privileged \\
            -p <port>:5432 \\
            -e GS_PASSWORD=<password> \\
            <image>

        Args:
            container_name: Container name
            image: openGauss image (tag selects the version)
            port: Host port mapped to container port 5432
            password: Password of the initial database user

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("opengauss")

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart",
            "always",
            "--privileged",
            "-p",
            f"{port}:5432",
            "-e",
            f"GS_PASSWORD={password}",
            image,
        ]

        logger.info(f"Starting openGauss container: {container_name}")
        logger.info(f"Image: {image}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"openGauss container started: {container_id[:12]}")
        return container_id

    def wait_for_opengauss_ready(
        self,
        container_name: str,
        user: str = "gaussdb",
        password: str = "Root@123",
        database: str = "postgres",
        timeout: int = 180,
        interval: int = 5,
    ) -> bool:
        """Wait until openGauss accepts connections."""
        start_time = time.time()
        last_error = ""

        while time.time() - start_time < timeout:
            status = self.get_container_status(container_name)
            if status != "running":
                logs = self.get_container_logs(container_name, tail=100)
                raise DockerError(
                    f"openGauss container {container_name} is {status}, logs:\n{logs}"
                )
            result = self._run_command(
                [
                    "exec",
                    container_name,
                    "su",
                    "-",
                    "omm",
                    "-c",
                    f'gsql -U {user} -W {password} -d {database} -c "SELECT 1"',
                ],
                timeout=interval + 5,
                check=False,
            )
            if result.returncode == 0:
                logger.info(f"openGauss container {container_name} is ready")
                return True
            last_error = result.stderr.strip()
            time.sleep(interval)

        raise DockerError(
            f"Timeout waiting for openGauss {container_name} to be ready, "
            f"last error: {last_error}"
        )

    def run_oceanbase(
        self,
        container_name: str = None,
        image: str = "oceanbase/oceanbase-ce:4.3.5-lts",
        port: int = 2881,
        mode: str = "MINI",
    ) -> str:
        """
        Start an OceanBase container for external database deployment tests.

        Equivalent to:
        docker run -d --name <name> \\
            --restart always \\
            --ulimit nofile=65536:65536 \\
            -p <port>:2881 \\
            -e MODE=<mode> \\
            <image>

        Args:
            container_name: Container name
            image: OceanBase CE image (tag selects the version)
            port: Host port mapped to container port 2881
            mode: Deployment mode of the container (MINI uses less memory)

        Returns:
            Container ID
        """
        container_name = container_name or self._get_container_name("oceanbase")

        cmd = [
            "run",
            "-d",
            "--name",
            container_name,
            "--restart",
            "always",
            "--ulimit",
            "nofile=65536:65536",
            "-p",
            f"{port}:2881",
            "-e",
            f"MODE={mode}",
            image,
        ]

        logger.info(f"Starting OceanBase container: {container_name}")
        logger.info(f"Image: {image}")

        result = self._run_command(cmd, timeout=120)
        container_id = result.stdout.strip()
        logger.info(f"OceanBase container started: {container_id[:12]}")
        return container_id

    def wait_for_oceanbase_ready(
        self,
        container_name: str,
        timeout: int = 300,
        interval: int = 10,
    ) -> bool:
        """Wait until OceanBase finishes bootstrapping and accepts queries.

        Bootstrapping takes a few minutes; the container prints a
        "boot success" marker to its logs before SQL is served.
        """
        start_time = time.time()

        while time.time() - start_time < timeout:
            logs = self.get_container_logs(container_name, tail=50)
            if "boot success" in logs:
                result = self._run_command(
                    [
                        "exec",
                        container_name,
                        "obclient",
                        "-h",
                        "127.0.0.1",
                        "-P",
                        "2881",
                        "-uroot@sys",
                        "-e",
                        "SELECT 1",
                    ],
                    check=False,
                )
                if result.returncode == 0:
                    logger.info(f"OceanBase container {container_name} is ready")
                    return True
            time.sleep(interval)

        raise DockerError(f"Timeout waiting for OceanBase {container_name} to be ready")

    def stop_container(self, container_name: str, timeout: int = 30) -> None:
        """Stop a container."""
        logger.info(f"Stopping container: {container_name}")
        self._run_command(["stop", "-t", str(timeout), container_name], check=False)

    def remove_container(self, container_name: str, force: bool = True) -> None:
        """Remove a container."""
        logger.info(f"Removing container: {container_name}")
        cmd = ["rm"]
        if force:
            cmd.append("-f")
        cmd.append(container_name)
        self._run_command(cmd, check=False)

    def restart_container(self, container_name: str) -> None:
        """Restart a container."""
        logger.info(f"Restarting container: {container_name}")
        self._run_command(["restart", container_name])

    def get_container_logs(self, container_name: str, tail: int = 100) -> str:
        """Get container logs."""
        result = self._run_command(
            ["logs", "--tail", str(tail), container_name],
            check=False,
        )
        return result.stdout + result.stderr

    def list_container_names(self) -> list:
        """List names of running containers on the Docker host."""
        result = self._run_command(["ps", "--format", "{{.Names}}"])
        return [name for name in result.stdout.splitlines() if name]

    def inspect_container(self, container_name: str) -> dict:
        """Return the image reference, image ID and registry digest.

        ``image`` is the configured reference (Config.Image), ``image_id``
        the local content-addressed ID (.Image) and ``image_digest`` the
        registry manifest digest from the image's RepoDigests — empty for
        an image the host built or loaded directly, which never passed a
        registry. RepoDigests is an image-level field, so it is queried
        with image inspect; a container inspect template would abort on
        hosts where the key is absent.
        """
        result = self._run_command(
            ["inspect", "-f", "{{.Config.Image}}\t{{.Image}}", container_name]
        )
        image, image_id = result.stdout.strip().split("\t", 1)
        digest = ""
        digests = self._run_command(
            ["image", "inspect", "-f", "{{json .RepoDigests}}", image_id],
            check=False,
        )
        if digests.returncode == 0:
            for entry in json.loads(digests.stdout.strip() or "[]"):
                if "@" in entry:
                    digest = entry.split("@", 1)[1]
                    break
        return {
            "image": image,
            "image_id": image_id,
            "image_digest": digest,
        }

    def get_image_id(self, image: str) -> str:
        """Resolve an image reference to its immutable image ID."""
        result = self._run_command(["image", "inspect", "-f", "{{.Id}}", image])
        return result.stdout.strip()

    def get_container_status(self, container_name: str) -> Optional[str]:
        """Get container status."""
        result = self._run_command(
            ["inspect", "-f", "{{.State.Status}}", container_name],
            check=False,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    def is_container_running(self, container_name: str) -> bool:
        """Check if container is running."""
        return self.get_container_status(container_name) == "running"

    def wait_for_container_running(
        self,
        container_name: str,
        timeout: int = 60,
        interval: int = 2,
    ) -> bool:
        """Wait for container to be running."""
        start_time = time.time()

        while time.time() - start_time < timeout:
            if self.is_container_running(container_name):
                logger.info(f"Container {container_name} is running")
                return True
            time.sleep(interval)

        raise DockerError(f"Timeout waiting for container {container_name} to run")

    def cleanup_by_name(self, container_name: str) -> None:
        """Clean up a specific container."""
        self.remove_container(container_name, force=True)

    def cleanup_all(
        self,
        include_shared: bool = False,
        spare_prefixes: tuple = (),
        name_prefixes: Optional[tuple] = None,
    ) -> None:
        """Clean up all e2e test containers.

        Args:
            include_shared: Also remove the session-shared server. Tests that
                deploy their own host-network container need the server's
                ports free, so they must pass True; client-based tests keep
                the default so the shared server survives for reuse.
            spare_prefixes: Container-name prefixes to leave alone, for the
                model instances a server that is about to be reused still
                runs. Their containers are that server's to manage, and
                removing them makes it restart every instance at once.
            name_prefixes: Restrict cleanup to these prefixes. The default
                retains the legacy e2e-wide cleanup behavior.
        """
        logger.info(
            "Cleaning up all e2e containers"
            + (
                f" except {len(spare_prefixes)} live instance(s)"
                if spare_prefixes
                else ""
            )
        )

        result = self._run_command(
            ["ps", "-a", "--format", "{{.Names}}"],
            check=False,
        )

        # Model instance containers are named "<model-name>-<suffix>", so
        # models deployed by e2e tests show up with the e2e- prefix and can
        # outlive the worker container that created them.
        prefixes = name_prefixes or (f"{self.container_prefix}-", "e2e-")
        shared_server = self._get_container_name(SHARED_SERVER_ROLE)
        for name in result.stdout.strip().split("\n"):
            if name == shared_server and not include_shared:
                continue
            if (
                name
                and name.startswith(prefixes)
                and not name.startswith(spare_prefixes)
            ):
                self.remove_container(name, force=True)

    def cleanup_cache(self) -> None:
        """Clean up cache directory."""
        logger.info(f"Removing cache directory: {self.cache_dir}")
        self.executor.remove_dir(str(self.cache_dir))

    def exec_command(
        self,
        container_name: str,
        command: list,
        timeout: int = 60,
    ) -> subprocess.CompletedProcess:
        """Execute command in container."""
        cmd = ["exec", container_name] + command
        return self._run_command(cmd, timeout=timeout)

    # ==================== Convenience Methods ====================

    def deploy(self, mode: str = "allinone", **kwargs) -> str:
        """
        Deploy GPUStack.

        Args:
            mode: Deployment mode (allinone, server_only)
            **kwargs: Arguments passed to the corresponding method

        Returns:
            Container ID
        """
        if mode == "allinone":
            return self.run_allinone(**kwargs)
        elif mode == "server_only":
            return self.run_server_only(**kwargs)
        else:
            raise ValueError(f"Unknown deployment mode: {mode}")

    def get_server_url(self, host: str = None, port: int = 80) -> str:
        """Get server URL (for host network mode)."""
        if host is None:
            host = self.executor.host
        return f"http://{host}:{port}"
