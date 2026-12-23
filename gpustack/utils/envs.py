import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import unquote

SKIP_MODEL_EVALUATION_ENV = "GPUSTACK_SKIP_MODEL_EVALUATION"
_URL_CREDENTIALS_RE = re.compile(r"(://)([^/\s?#]+)@")
_COMMON_URL_USERNAMES = frozenset(
    {
        "admin",
        "api",
        "default",
        "git",
        "oauth2",
        "postgres",
        "proxy",
        "redis",
        "root",
        "token",
        "user",
    }
)
WORKER_CA_ENV_KEYS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
BENCHMARK_RESERVED_ENV_PREFIXES = ("GPUSTACK_",)


def is_reserved_benchmark_env_key(key: str) -> bool:
    """Return whether a key is reserved by GPUStack and disallowed in benchmark.env."""
    return key.startswith(BENCHMARK_RESERVED_ENV_PREFIXES) or key in WORKER_CA_ENV_KEYS


def extract_unix_vars_of_source(script_paths: List[Path]) -> Dict[str, str]:
    """
    Extracts the environment variables from a source-able script on *unix.
    Needs to be sourced in a bash shell.
    """
    # Assume the script exists and is executable
    for script_path in script_paths:
        if not script_path.is_file():
            raise Exception(
                f"The file '{script_path}' does not exist or is not a file."
            )

    # Parse the result output of executing "env"
    def parse_env(env_str):
        env = {}
        for line in env_str.splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                env[key] = value
        return env

    try:
        # Get original environment variables
        original_env_output = subprocess.check_output(
            ['bash', '-c', 'env'],
            stderr=subprocess.PIPE,
            text=True,
        )
        original = parse_env(original_env_output)

        # Merge all sourcing script paths in to one command
        source_command = ' && '.join(
            [f'source {script_path}' for script_path in script_paths]
        )

        # Get the environment variables after sourcing the script
        sourced_env_output = subprocess.check_output(
            ['bash', '-c', f'{source_command} && env'],
            stderr=subprocess.PIPE,
            text=True,
        )
        sourced = parse_env(sourced_env_output)

        # Get the difference
        diff = {
            k: v
            for k, v in sourced.items()
            if k not in original or original.get(k) != v
        }

        return diff
    except subprocess.CalledProcessError as e:
        raise Exception(
            f"Failed to extract environment variables from [{script_paths}]: {e.stderr}"
        )


def get_gpustack_env(env_var: str) -> Optional[str]:
    env_name = "GPUSTACK_" + env_var
    return os.getenv(env_name)


def get_gpustack_env_bool(env_var: str) -> Optional[bool]:
    env_name = "GPUSTACK_" + env_var
    env_value = os.getenv(env_name)
    if env_value is not None:
        return env_value.lower() in ["true", "1"]
    return None


def should_skip_model_evaluation(env: Optional[Dict[str, str]]) -> bool:
    """Enable the deployment opt-out for any non-empty value."""
    return bool(env and env.get(SKIP_MODEL_EVALUATION_ENV))


def is_docker_env() -> bool:
    return os.path.exists("/.dockerenv")


def iter_url_credentials(value: str) -> Iterable[str]:
    """Yield credential aliases in URL userinfo, skipping generic account names."""
    for match in _URL_CREDENTIALS_RE.finditer(value):
        # Split before decoding so escaped colons and literal plus signs survive.
        username, separator, password = match.group(2).partition(":")
        components = (password,)
        if not separator or unquote(username).lower() not in _COMMON_URL_USERNAMES:
            components = (username, password)
        for component in components:
            if component and component != "***":
                yield component
                yield unquote(component)


def redact_url_credentials(value: str) -> str:
    """Hide URL userinfo without changing addresses, paths or query strings."""
    return _URL_CREDENTIALS_RE.sub(r"\1***@", value)


def sanitize_env(env: Dict[str, str]) -> Dict[str, str]:
    """
    Sanitize environment variables for logging and export by dropping sensitive
    keys and redacting embedded credentials in URL values.
    """
    prefixes = ("GPUSTACK_",)
    suffixes = (
        "_KEY",
        "_key",
        "_TOKEN",
        "_token",
        "_SECRET",
        "_secret",
        "_PASSWORD",
        "_password",
        "_PASS",
        "_pass",
    )
    return {
        k: redact_url_credentials(v) if isinstance(v, str) else v
        for k, v in env.items()
        if not k.startswith(prefixes)
        and not k.endswith(suffixes)
        and k not in ("OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS")
    }


def launch_added_env(
    env: Dict[str, str],
    configured: Optional[Dict[str, str]] = None,
    inherited: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Select the variables a launch set beyond what it was given.

    A variable is given when it still holds the value it was given: the user's
    value when the user configured it, otherwise the value inherited from the
    host environment. Anything else was set by the launch itself — including a
    configured variable it overrode, even back to the host's value.

    Args:
        env: The environment the process is started with.
        configured: The user's variables, with their values as rendered.
        inherited: The host variables passed through to the process.

    Returns:
        The variables the launch set, with their final values.
    """
    configured = configured or {}
    inherited = inherited or {}
    added = {}
    for key, value in env.items():
        given = configured if key in configured else inherited
        if key not in given or given[key] != value:
            added[key] = value
    return added


def filter_env_vars(env_dict: dict) -> dict:
    """
    Filter out environment variables that should not be passed to the model
    instance or container.
    """
    return {
        k: v
        for k, v in env_dict.items()
        if not (
            k.startswith(
                (
                    "GPUSTACK_",
                    "PIP_",
                    "PIPX_",
                    "POETRY_",
                    "UV_",
                    "S6_",
                    "PGCONFIG_",
                    "POSTGRES_",
                )
            )
            or k.endswith(
                (
                    "_VISIBLE_DEVICES",
                    "_DISABLE_REQUIRE",
                    "_DRIVER_CAPABILITIES",
                    # MIG capability declarations authorize the NVIDIA runtime
                    # hook to expose the MIG subtree, but only in a privileged
                    # container. The worker declares them; inheriting them into
                    # a model pod makes the runtime's CDI modifier reject the
                    # pod outright.
                    "_MIG_CONFIG_DEVICES",
                    "_MIG_MONITOR_DEVICES",
                    "_PATH",
                    "_HOME",
                )
            )
            or (
                k
                in (
                    "DEBIAN_FRONTEND",
                    "LANG",
                    "LANGUAGE",
                    "LC_ALL",
                    "PYTHON_VERSION",
                    "HOME",
                    "HOSTNAME",
                    "PWD",
                    "_",
                    "TERM",
                    "SHLVL",
                    "LS_COLORS",
                    "PATH",
                )
            )
        )
    }
