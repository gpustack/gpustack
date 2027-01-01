from copy import copy
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlsplit

from pythonjsonlogger.json import JsonFormatter

from gpustack import envs

if TYPE_CHECKING:
    from gpustack.config.config import Config

# Suppress warnings from transformers
# https://github.com/huggingface/transformers/issues/27214
# Note: This should be set before importing transformers
if "TRANSFORMERS_NO_ADVISORY_WARNINGS" not in os.environ:
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

TRACE_LEVEL = 5
_TEXT_HANDLER_NAME = "gpustack-console"
logger = logging.getLogger(__name__)


class _ApplicationLogFormatter(JsonFormatter):
    _fields = (
        "request_id",
        "pd_coordinator_id",
        "trace_id",
        "span_id",
        "trace_flags",
        "cluster_id",
        "worker_id",
        "worker_name",
        "model_id",
        "model_route_id",
        "model_instance_id",
        "owner_principal_id",
        "restart_count",
        "method",
        "path",
        "response_code",
        "duration",
    )

    def __init__(self, role: str):
        super().__init__(json_ensure_ascii=False)
        self.role = role
        self.identity: dict = {}

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(record.msg, dict):
            # Keep dictionary messages as text and protect the caller's mapping.
            record = copy(record)
            record.msg = str(record.msg)
        return super().format(record)

    def add_fields(
        self, log_data: dict, record: logging.LogRecord, message_dict: dict
    ) -> None:
        log_data.update(
            timestamp=datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="microseconds"
            ),
            severity=record.levelname,
            service=f"gpustack.{self.role}",
            logger=record.name,
            message=record.message,
        )
        if record.exc_info:
            log_data["exception"] = message_dict["exc_info"]
        for field in self._fields:
            value = getattr(record, field, None)
            if isinstance(value, (str, int)):
                log_data[field] = value
        log_data.update(self.identity)


class _ApplicationLogHandler(logging.StreamHandler):
    def __init__(self, role: str):
        super().__init__()
        self.formatter = _ApplicationLogFormatter(role)


def _is_console_stream_handler(handler: logging.Handler) -> bool:
    if handler.name == _TEXT_HANDLER_NAME:
        return True
    return type(handler) is logging.StreamHandler and handler.stream in (
        sys.stdout,
        sys.stderr,
    )


def check_log_redact_patterns() -> None:
    """Raise ValueError for invalid redaction patterns without echoing their values."""
    name = "GPUSTACK_LOG_REDACT_PATTERNS"
    try:
        patterns = json.loads(envs.LOG_REDACT_PATTERNS)
    except json.JSONDecodeError:
        raise ValueError(f"{name} must be a JSON array of strings") from None
    if not isinstance(patterns, list):
        raise ValueError(f"{name} must be a JSON array of strings")
    for index, pattern in enumerate(patterns):
        # Alloy compiles the expressions with RE2 when it loads the pipeline.
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"{name}[{index}] must be a non-empty RE2 expression")


def validate_log_export_config(cfg: "Config") -> bool:
    """Return False for disabled export and raise a secret-free error for invalid settings."""
    if getattr(cfg, "managed_log_export", False) is True:
        if not cfg.log_pod_release:
            check_log_redact_patterns()
        return True
    endpoint = getattr(cfg, "log_otlp_endpoint", None)
    if not endpoint:
        return False
    try:
        url = urlsplit(endpoint)
        port = url.port
    except ValueError:
        raise ValueError("Invalid OTLP logs URL") from None
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or not url.path
        or url.username is not None
        or url.query
        or url.fragment
        or port == 0
        or any(character.isspace() for character in endpoint)
    ):
        raise ValueError("Expected a full OTLP/HTTP logs URL without credentials")

    authorization = (
        cfg.log_otlp_authorization.get_secret_value()
        if cfg.log_otlp_authorization
        else ""
    )
    if (authorization or cfg.log_otlp_ca_file) and url.scheme != "https":
        raise ValueError("OTLP log authentication and custom CAs require HTTPS")
    if any(ord(character) < 32 or ord(character) == 127 for character in authorization):
        raise ValueError("Invalid OTLP Authorization header")
    if not cfg.log_pod_release:
        check_log_redact_patterns()
    return True


def log_export_configured(cfg: "Config") -> bool:
    """Report whether the configured export settings permit log collection."""
    try:
        return validate_log_export_config(cfg)
    except ValueError:
        return False


def setup_application_logging(cfg: "Config", role: str) -> None:
    """Configure structured application output on the container console."""
    setup_logging(cfg.debug)
    try:
        if not validate_log_export_config(cfg):
            return
    except ValueError as exc:
        logger.error("Unable to enable application log collection: %s", exc)
        return
    root = logging.getLogger()
    if any(isinstance(handler, _ApplicationLogHandler) for handler in root.handlers):
        return
    for handler in root.handlers[:]:
        if _is_console_stream_handler(handler):
            root.removeHandler(handler)
            handler.close()
    root.addHandler(_ApplicationLogHandler(role))
    root.setLevel(logging.DEBUG if cfg.debug else logging.INFO)


def set_worker_log_identity(
    worker_id: int, cluster_id: Optional[int], name: str
) -> None:
    """Set Worker identity once its registration has been confirmed."""
    identity = {"worker_id": worker_id, "worker_name": name}
    if cluster_id is not None:
        identity["cluster_id"] = cluster_id
    for handler in logging.getLogger().handlers:
        if (
            isinstance(handler, _ApplicationLogHandler)
            and handler.formatter.role == "worker"
        ):
            handler.formatter.identity = identity


def uvicorn_log_config() -> Optional[dict]:
    """Preserve structured console output when an API listener starts."""
    # Uvicorn's default dictConfig closes previously installed handlers.
    if any(
        isinstance(handler, _ApplicationLogHandler)
        for handler in logging.getLogger().handlers
    ):
        return None
    from uvicorn.config import LOGGING_CONFIG

    return LOGGING_CONFIG


def setup_logging(debug: bool = False):
    level = logging.DEBUG if debug else logging.INFO

    if not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.name = _TEXT_HANDLER_NAME
        logging.basicConfig(
            level=level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[handler],
        )
    logging.addLevelName(TRACE_LEVEL, "TRACE")
    logging.Logger.trace = trace

    logging.Formatter.formatTime = (
        lambda self, record, datefmt=None: datetime.fromtimestamp(
            record.created, timezone.utc
        ).astimezone()
    )

    # Third-party loggers to disable
    disable_logger_names = [
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.proxy",
        "httpx",
        "httpcore2.connection",
        "httpcore2.http11",
        "httpcore2.proxy",
        "httpx2",
        "asyncio",
        "aiocache.base",
        "urllib3.connectionpool",
        "multipart.multipart",
        "apscheduler.scheduler",
        "apscheduler.executors.default",
        "tzlocal",
        "alembic.runtime.migration",
        "python_multipart.multipart",
        "filelock",
        "fastapi-cdn-host",
        "huggingface_hub.file_download",
        "docker.auth",
        "kubernetes_asyncio.client.rest",
        "kubernetes.client.rest",
        "azure.core.pipeline.policies.http_logging_policy",
        "websockets.client",
    ]

    for logger_name in disable_logger_names:
        logger = logging.getLogger(logger_name)
        logger.disabled = True

    # Third-party loggers to print on debug
    debug_logger_names = [
        "alembic.runtime.migration",
    ]

    for logger_name in debug_logger_names:
        logger = logging.getLogger(logger_name)
        if debug:
            logger.setLevel(logging.DEBUG)
        else:
            logger.disabled = True


def trace(self, message, *args, **kwargs):
    if self.isEnabledFor(TRACE_LEVEL):
        self._log(TRACE_LEVEL, message, args, **kwargs)


class RedirectStdoutStderr:
    def __init__(self, target):
        self.target = target

    def __enter__(self):
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        sys.stdout = self.target
        sys.stderr = self.target

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
