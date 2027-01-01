"""Usage data-plane helpers: attributed traffic generation and usage polling.

Usage rows are not written synchronously with a request: the gateway pushes
metrics to the server and the server flushes rollups into ``model_usages`` on
a periodic cadence. Tests that assert on usage therefore first drive requests
through an API-key-authenticated client (unattributed traffic is dropped from
API-key-grouped views) and then poll the breakdown endpoint until the rows
show up.
"""

import logging
import time
from datetime import date
from typing import Optional, Tuple

from e2e.utils.client import GPUStackClient
from e2e.utils.wait import WaitTimeoutError, wait_for_model_serving

logger = logging.getLogger(__name__)


def usage_date_range(start: Optional[date] = None, end: Optional[date] = None) -> dict:
    """ISO date range for usage queries, defaulting to today only."""
    end = end or date.today()
    start = start or end
    return {"start_date": start.isoformat(), "end_date": end.isoformat()}


def message_text(message: dict) -> Optional[str]:
    """The visible output text of a chat message, wherever the backend
    put it.

    Backends with a reasoning parser move the whole output into a
    reasoning field and return null content, so a content-only check
    would count a served (and billed) request as not sent.
    """
    for key in ("content", "reasoning_content", "reasoning"):
        if message.get(key):
            return message[key]
    return None


def send_billable_requests(
    client: GPUStackClient,
    model_name: str,
    count: int,
    max_tokens: int = 32,
) -> int:
    """Send count chat completions and return how many succeeded.

    The first request goes through the serving-aware poll so a freshly
    synced route returning 503 is retried instead of failing the batch.
    """
    sent = 0
    for _ in range(count):
        response = wait_for_model_serving(client, model_name, max_tokens=max_tokens)
        if message_text(response["choices"][0]["message"]):
            sent += 1
    return sent


def find_usage_item_by_api_key(response: dict, api_key_id: int) -> Optional[dict]:
    """The breakdown item attributed to the given API key, if present."""
    for item in response.get("items", []):
        current = ((item.get("api_key") or {}).get("identity") or {}).get(
            "current"
        ) or {}
        if current.get("api_key_id") == api_key_id:
            return item
    return None


def wait_for_usage_requests(
    admin_client: GPUStackClient,
    *,
    min_requests: int,
    api_key_id: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    timeout: int = 300,
    interval: int = 5,
) -> Tuple[Optional[dict], dict]:
    """Poll the usage breakdown until usage rows become visible.

    Args:
        admin_client: Admin client; usage queries need management access.
        min_requests: Wait until this many API requests are aggregated.
        api_key_id: Restrict the wait to the row attributed to this key.
            ``None`` waits on the summary, which only covers attributed
            traffic in an API-key grouping.
        start_date: ISO date lower bound, today by default.
        end_date: ISO date upper bound, today by default.
        timeout: Total wait in seconds.
        interval: Poll interval in seconds.

    Returns:
        (matching breakdown item or ``None``, summary) once the threshold
        is reached.

    Raises:
        GPUStackClientError: The breakdown query itself failed — a 500 here
            is a regression signal (e.g. a migration dropped a column the
            aggregate reads), so it propagates instead of timing out.
        WaitTimeoutError: Rows did not show up within the timeout.
    """
    payload = {
        "group_by": ["api_key"],
        "page": 1,
        "perPage": 100,
        **usage_date_range(
            date.fromisoformat(start_date) if start_date else None,
            date.fromisoformat(end_date) if end_date else None,
        ),
    }
    deadline = time.monotonic() + timeout
    while True:
        response = admin_client.get_usage_breakdown(**payload)
        summary = response.get("summary") or {}
        item = None
        if api_key_id is not None:
            item = find_usage_item_by_api_key(response, api_key_id)
            observed = item["api_requests"] if item else 0
        else:
            observed = summary.get("api_requests", 0)
        if observed >= min_requests:
            return item, summary
        if time.monotonic() + interval > deadline:
            raise WaitTimeoutError(
                f"Usage rows did not reach {min_requests} requests within "
                f"{timeout}s (observed {observed})"
            )
        time.sleep(interval)


def drive_attributed_usage(
    admin_client: GPUStackClient,
    model_name: str,
    *,
    key_name: str,
    requests: int = 2,
) -> Tuple[dict, int]:
    """Create a dedicated API key and send attributed chats through it.

    Returns:
        (api_key, sent_count); the caller deletes the key when done. Usage
        rows keyed to a deleted key remain attributable, so deleting the key
        does not invalidate the usage assertions made along the way.
    """
    api_key = admin_client.create_api_key(
        name=key_name, description="Created by the e2e usage checks"
    )
    key_client = GPUStackClient(
        base_url=admin_client.base_url, api_key=api_key["value"]
    )
    try:
        with key_client:
            sent = send_billable_requests(key_client, model_name, requests)
    except BaseException:
        # The success path hands the key to the caller, which deletes it
        # after its assertions; a failure before that handoff must not
        # leave an orphaned key row on the server. Cleanup must not mask
        # the original failure, so its own errors only log.
        try:
            admin_client.delete_api_key(api_key["id"])
        except Exception as cleanup_error:
            logger.warning(
                f"Failed to clean up API key {api_key['id']}: {cleanup_error}"
            )
        raise
    return api_key, sent


def verify_usage_data_plane(
    admin_client: GPUStackClient,
    model_name: str,
    *,
    key_name: str = "e2e-usage-data-plane-key",
    requests: int = 2,
) -> dict:
    """End-to-end usage check for a freshly installed server.

    Drives attributed traffic through a dedicated key and asserts the usage
    aggregate reads it back — the query path that breaks when a database
    migration loses a column or a view goes empty on a supported datastore.
    """
    api_key, sent = drive_attributed_usage(
        admin_client, model_name, key_name=key_name, requests=requests
    )
    try:
        item, _ = wait_for_usage_requests(
            admin_client, min_requests=sent, api_key_id=api_key["id"]
        )
        assert item, (
            f"No usage row attributed to API key {api_key['name']} after "
            f"{sent} attributed requests"
        )
        assert (
            item["total_tokens"] > 0
        ), "Usage requests were counted but no tokens were aggregated"
        return item
    finally:
        admin_client.delete_api_key(api_key["id"])
