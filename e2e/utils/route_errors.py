"""The gateway LB plugin's documented rejection contracts.

The constants and the body check live here so the route tests and the soak
load driver judge a 429 by the same contract without the utils growing a
dependency on the test tree (e2e/tests/route/helpers.py imports from here,
not the other way around).
"""

import json
from typing import Optional

# Documented cap-rejection contract of the gateway LB plugin
# (gpustack-lb): HTTP 429 with this error body. 429 is the semantically
# correct verdict — back off and retry — where 0.1.1 wrongly answered
# 503, indistinguishable from a health failure.
CAP_REJECT_ERROR = {
    "message": "max inflight requests reached, please retry later",
    "type": "max_inflight",
    "code": 429,
}

# Documented ordinary-rejection bodies for a route with no candidate
# (HTTP 503, never 429 — the cap default must not leak here): with every
# target UNAVAILABLE the LB rule is withdrawn entirely and the server's
# OpenAI proxy answers with type "ServiceUnavailable"
# (gpustack/routes/openai.py); a live LB rule whose candidates are all
# unhealthy gets the gateway plugin's own "no_candidate" body instead.
NO_CANDIDATE_ERROR_TYPES = ("no_candidate", "ServiceUnavailable")


def parse_error_body(text: str) -> Optional[dict]:
    """A rejection body parsed as JSON, or None when it is not an object."""
    try:
        body = json.loads(text)
    except (TypeError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def matches_cap_reject(body: Optional[dict]) -> bool:
    """Whether a parsed body carries the documented cap rejection.

    Every field of the contract must be present and equal; fields the
    contract does not name are ignored, the same leniency the route tests
    assert with.
    """
    error = (body or {}).get("error") or {}
    return isinstance(error, dict) and all(
        error.get(key) == value for key, value in CAP_REJECT_ERROR.items()
    )


def assert_error_body(body: dict, expected: dict) -> None:
    """Assert a gateway rejection body matches the documented contract."""
    error = body.get("error") or {}
    for key, value in expected.items():
        assert error.get(key) == value, (
            f"Rejection body mismatch for '{key}': expected {value!r}, "
            f"got {error.get(key)!r} (full body: {body})"
        )
