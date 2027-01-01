"""Enterprise license activation for deployment-based tests.

Enterprise-edition servers at version 2.3.1 or later restrict most API
operations until a license is imported, so tests that deploy their own
server (installation, upgrade) must activate one right after the server
becomes healthy. The license file path comes from the ``license_file``
config key (or the E2E_LICENSE_FILE environment variable).
"""

import logging
import re
import time
from pathlib import Path
from typing import Optional, Tuple

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig, ENTERPRISE_EDITION

logger = logging.getLogger(__name__)

# Enterprise servers at or beyond this version refuse most API operations
# until a license is imported.
LICENSE_REQUIRED_MIN_VERSION = (2, 3, 1)


def _parse_version(version: str) -> Optional[Tuple[int, int, int]]:
    """Extract the numeric major.minor.patch from a version label."""
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def license_required(version_info: dict) -> bool:
    """Whether the server described by /version needs a license to operate."""
    if version_info.get("edition") != ENTERPRISE_EDITION:
        return False
    parsed = _parse_version(version_info.get("version", ""))
    return parsed is not None and parsed >= LICENSE_REQUIRED_MIN_VERSION


def ensure_server_licensed(client: GPUStackClient, e2e_config: E2EConfig) -> bool:
    """Import the configured license when the server requires one.

    A license already active on the server (e.g. persisted in the database
    across an upgrade) is left untouched. Servers older than 2.3.1 need no
    license and reject the v2-schema fixtures outright, so nothing is
    imported on them even when a license file is configured.

    Returns:
        True when the server runs with an active license after the call,
        False when the server needs no license. Raises RuntimeError when the
        server requires a license but none is configured, the file is
        missing, or activation does not take effect.
    """
    version_info = client.get_version()
    if version_info.get("edition") != ENTERPRISE_EDITION:
        return False
    # Older enterprise servers accept no v2-schema license (their verifier
    # requires the v1 nbf/exp claims), and they need none: only import when
    # the server restricts API operations while unlicensed.
    if not license_required(version_info):
        return False

    if client.get_license_status().get("access_mode") == "normal":
        logger.info("Enterprise license already active")
        return True

    license_file = e2e_config.license_file
    if not license_file:
        raise RuntimeError(
            f"Enterprise server {version_info.get('version')} requires a "
            "license but none is configured; set license_file in the E2E "
            "config file or E2E_LICENSE_FILE"
        )
    path = Path(license_file).expanduser()
    if not path.is_file():
        raise RuntimeError(f"Configured license file not found: {path}")

    logger.info(f"Importing enterprise license from {path}")
    client.import_license(path.read_bytes(), path.name)

    deadline = time.monotonic() + 30
    while True:
        status = client.get_license_status()
        if status.get("access_mode") == "normal":
            logger.info("Enterprise license activated")
            return True
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"License imported from {path} but the server still reports "
                f"access_mode={status.get('access_mode')}"
            )
        time.sleep(2)
