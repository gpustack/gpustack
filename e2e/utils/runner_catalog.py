"""Server-side runner catalog injection for release runs.

A candidate catalog must drive the server itself, not only pytest's
local resolution: the release run writes the catalog as the server's
custom ``built-in-backend`` source and waits until the stored document's
canonical hash equals the candidate's. Only then may models deploy —
otherwise the run would silently select runners from the built-in
catalog and produce a PASS that proves nothing about the candidate.

The source API accepts a custom runner source only as a URL
(``allowed_types=(SourceTypeEnum.URL,)`` on ``BUILTIN_BACKEND_SPEC``)
and fetches it once at PUT time, so the candidate text is served from a
loopback HTTP server for the duration of the write: the release server
container runs with ``--network host`` and shares that loopback.
"""

import http.server
import json
import logging
import os
import threading
import time
from typing import Callable, Optional, Tuple

from e2e.utils.catalog_plan import (
    RUNNER_KIND,
    catalog_sha256,
)

logger = logging.getLogger(__name__)

# The PUT replaces the whole source configuration; the official refresh
# cadence is parked at 0 so no background refresh can swap the document
# mid-run. The PUT itself waits on the server fetching the source URL,
# which can far exceed a normal API call on a slow link.
INJECTION_TIMEOUT = 180
INJECTION_INTERVAL = 3
INJECTION_PUT_TIMEOUT = 90

# The path the loopback server publishes the candidate document under.
CANDIDATE_PATH = "candidate-runners.json"


class CatalogInjectionError(RuntimeError):
    """The candidate catalog could not be made effective on the server."""


class _CandidateHandler(http.server.BaseHTTPRequestHandler):
    """Serves exactly the candidate document and nothing else."""

    candidate_text = ""

    def do_GET(self):
        path = self.path.split("?", 1)[0].lstrip("/")
        if path != CANDIDATE_PATH:
            self.send_error(http.HTTPStatus.NOT_FOUND)
            return
        body = self.candidate_text.encode("utf-8")
        self.send_response(http.HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # The document is fetched once per PUT; request logging is noise.
        pass


def _serve_candidate(content: str) -> Tuple[str, Callable[[], None]]:
    """Publish the candidate text on an ephemeral loopback port.

    Args:
        content: Candidate catalog JSON text.

    Returns:
        The URL serving the document, and a callable that stops the
        server. The release server shares the host network namespace,
        so its loopback is this one.
    """

    # Cross-machine manual runs (pytest on a laptop, server on a GPU host)
    # cannot share the loopback with the server container; an explicit URL
    # to an externally reachable copy of the same document (e.g. an OTA
    # channel) replaces the local server. The sha256 verification below
    # still proves the fetched content equals the candidate.
    override_url = os.environ.get("E2E_CATALOG_URL", "")
    if override_url:
        return override_url, lambda: None

    class BoundHandler(_CandidateHandler):
        candidate_text = content

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BoundHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/{CANDIDATE_PATH}"

    def stop():
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

    return url, stop


def snapshot_runner_source(client) -> Optional[dict]:
    """The server's current runner-source configuration, for a later restore.

    None when the configuration cannot be read: nothing is restorable
    then, and the caller should treat the server as suite-owned for the
    rest of the run.
    """
    try:
        snapshot = client.get_ota_source(RUNNER_KIND)
    except Exception as exc:
        logger.warning(
            f"Could not read the current {RUNNER_KIND} source; "
            f"it cannot be restored after the run: {exc}"
        )
        return None
    return snapshot if isinstance(snapshot, dict) else None


def restore_runner_source(client, previous: Optional[dict]) -> bool:
    """Put a snapshotted source configuration back.

    The upsert endpoint refuses extra keys, so the body is rebuilt to the
    minimal shape from the state GET returned. The restore runs at run
    teardown, after the last model is gone; its own failures only log —
    the reason the run ended must stay the error the caller sees.

    Returns:
        Whether the previous configuration was sent back successfully.
    """
    if previous is None:
        return False
    custom = previous.get("custom") or None
    body = {
        "remote_enabled": bool(previous.get("remote_enabled", True)),
        "custom": (
            None
            if custom is None
            else {
                "source_type": custom.get("source_type") or "file",
                "url": custom.get("url"),
                "content": custom.get("content"),
                "auto_update_hours": int(custom.get("auto_update_hours") or 0),
            }
        ),
        "official": {
            "auto_update_hours": int(
                (previous.get("official") or {}).get("auto_update_hours") or 0
            )
        },
    }
    try:
        client.put_ota_source(RUNNER_KIND, body, timeout=INJECTION_PUT_TIMEOUT)
    except Exception as exc:
        logger.warning(f"Could not restore the {RUNNER_KIND} source: {exc}")
        return False
    return True


def inject_runner_catalog(
    client,
    content: str,
    expected_sha256: str,
    timeout: int = INJECTION_TIMEOUT,
    interval: int = INJECTION_INTERVAL,
) -> Tuple[dict, Callable[[], None]]:
    """Make the server serve exactly the candidate runner catalog.

    The candidate stays the effective source after this returns — the
    models deploy against it — and the source is a URL the server may
    re-fetch at any time (a manual reload, a restart), so the loopback
    server behind that URL keeps serving until the caller is done:
    restore the server's previous source first
    (``snapshot_runner_source`` before this call, ``restore_runner_source``
    after the last model is gone), then call the returned ``stop_serving``.
    On failure the loopback server is stopped before the error propagates.

    Args:
        client: GPUStack API client of the release server.
        content: Candidate catalog JSON text.
        expected_sha256: Canonical SHA256 the server content must reach.
        timeout: How long to wait for the stored document to match.
        interval: Poll interval in seconds.

    Returns:
        ``(evidence, stop_serving)`` — the evidence dict for the manifest
        provenance block, and the callable that retires the loopback
        server once the previous source is back.

    Raises:
        CatalogInjectionError: The document never matched (or the write
            failed); the caller must stop before model deployment.
    """
    url, stop_serving = _serve_candidate(content)
    try:
        body = {
            "remote_enabled": True,
            "custom": {
                "source_type": "url",
                "url": url,
                # The custom slot never auto-refreshes mid-run: a tick
                # would re-fetch this URL behind the run's back.
                "auto_update_hours": 0,
            },
            "official": {"auto_update_hours": 0},
        }
        try:
            client.put_ota_source(RUNNER_KIND, body, timeout=INJECTION_PUT_TIMEOUT)
        except Exception as exc:
            raise CatalogInjectionError(f"PUT {RUNNER_KIND} failed: {exc}") from exc

        deadline = time.monotonic() + timeout
        last = None
        while True:
            try:
                config = client.get_ota_source(RUNNER_KIND)
            except Exception as exc:
                raise CatalogInjectionError(f"GET {RUNNER_KIND} failed: {exc}") from exc
            custom = (config or {}).get("custom") or {}
            server_content = custom.get("content") or ""
            last = {
                "delivery": "custom-runner-source",
                "expected_sha256": expected_sha256,
                "server_sha256": "",
                "entry_count": 0,
            }
            if server_content:
                try:
                    entries = json.loads(server_content)
                except json.JSONDecodeError:
                    entries = None
                if isinstance(entries, list):
                    actual = catalog_sha256(entries)
                    last["server_sha256"] = actual
                    last["entry_count"] = len(entries)
                    if actual == expected_sha256:
                        return last, stop_serving
            if time.monotonic() >= deadline:
                raise CatalogInjectionError(
                    f"Server runner catalog did not reach the candidate hash "
                    f"within {timeout}s: expected {expected_sha256}, "
                    f"last seen {last}"
                )
            time.sleep(min(interval, max(deadline - time.monotonic(), 0.001)))
    except BaseException:
        stop_serving()
        raise
