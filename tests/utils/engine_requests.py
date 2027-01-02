"""Stand-ins for the HTTP requests a worker sends to its local engines."""

from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional
from unittest.mock import MagicMock, patch

import requests


def engine_request(method: str, handler: Callable[..., Any]) -> Callable[..., Any]:
    """A ``requests.Session.request`` that answers ``method`` with ``handler``.

    Requests with another method go to whatever was in place before, so stubs
    for GET and POST can be stacked. ``handler`` is called as
    ``handler(url, **kwargs)``.
    """
    previous = requests.Session.request

    def request(self, request_method, url, **kwargs):
        if request_method.upper() == method.upper():
            return handler(url, **kwargs)
        return previous(self, request_method, url, **kwargs)

    return request


@contextmanager
def patch_engine_request(
    method: str, handler: Optional[MagicMock] = None, **mock_kwargs: Any
) -> Iterator[MagicMock]:
    """Patch ``method`` requests and yield the mock that receives them."""
    mock = handler or MagicMock(**mock_kwargs)
    with patch.object(requests.Session, "request", engine_request(method, mock)):
        yield mock
