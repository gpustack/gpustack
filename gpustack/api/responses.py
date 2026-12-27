import logging
from typing import List, Tuple
from anyio import BrokenResourceError, ClosedResourceError
from fastapi.responses import StreamingResponse
from fastapi import status
from starlette.requests import ClientDisconnect
from starlette.types import Send

from gpustack.api.exceptions import (
    OpenAIAPIError,
    OpenAIAPIErrorResponse,
)

logger = logging.getLogger(__name__)


class StreamInterrupted(Exception):
    """An upstream failure that must leave the HTTP response incomplete."""


class StreamingResponseWithStatusCode(StreamingResponse):
    '''
    Variation of StreamingResponse that can dynamically decide the HTTP status code, based on the returns from the content iterator (parameter 'content').
    Expects the content to yield tuples of (content: str, status_code: int), instead of just content as it was in the original StreamingResponse.
    The parameter status_code in the constructor is ignored, but kept for compatibility with StreamingResponse.
    '''

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return

        started = False

        async def send_with_state(message) -> None:
            nonlocal started
            await send(message)
            if message["type"] == "http.response.start":
                started = True

        await super().__call__(scope, receive, send_with_state)
        if started:
            return
        # The status is only known once the first chunk arrives, so the response
        # has sent nothing while it waits for that chunk. If the client goes
        # away during the wait, Starlette cancels the streaming task and returns
        # without sending any ASGI message; a BaseHTTPMiddleware that buffers
        # the response then has nothing to forward and reports "No response
        # returned." as a server error. Close the response here, where the
        # missing start is known, with nginx's client-closed status.
        await self._close_abandoned_response(send)

    async def _close_abandoned_response(self, send: Send) -> None:
        try:
            await send(
                {
                    "type": "http.response.start",
                    "status": 499,
                    "headers": [(b"content-length", b"0")],
                }
            )
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except (OSError, ClientDisconnect, ClosedResourceError, BrokenResourceError):
            # Best effort: the peer is already gone, so a transport that has
            # closed in the meantime is expected. Failing to tell it about the
            # abandoned response must not become an unhandled server error.
            logger.debug("Could not close an abandoned stream response", exc_info=True)

    async def stream_response(self, send: Send) -> None:
        started = False
        try:
            first_chunk_content, headers, self.status_code = (
                await self.body_iterator.__anext__()
            )

            if not isinstance(first_chunk_content, bytes):
                first_chunk_content = first_chunk_content.encode(self.charset)

            # ASGI header names are lower case, and middlewares look them up so.
            asgi_headers: List[Tuple[bytes, bytes]] = [
                (key.lower().encode("latin-1"), value.encode("latin-1"))
                for key, value in headers.items()
            ]
            await send(
                {
                    "type": "http.response.start",
                    "status": self.status_code,
                    "headers": asgi_headers,
                }
            )
            started = True
            await send(
                {
                    "type": "http.response.body",
                    "body": first_chunk_content,
                    "more_body": True,
                }
            )

            async for chunk_content, _, _ in self.body_iterator:
                if not isinstance(chunk_content, bytes):
                    chunk_content = chunk_content.encode(self.charset)
                await send(
                    {
                        "type": "http.response.body",
                        "body": chunk_content,
                        "more_body": True,
                    }
                )

            await send({"type": "http.response.body", "body": b"", "more_body": False})

        except StopAsyncIteration:
            self.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            await send(
                {
                    "type": "http.response.start",
                    "status": self.status_code,
                    "headers": self.raw_headers,
                }
            )

            error_response = OpenAIAPIErrorResponse(
                error=OpenAIAPIError(
                    message="Service unavailable. Please retry your requests after a brief wait.",
                    code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    type="ServiceUnavailable",
                ),
            )

            await send(
                {
                    "type": "http.response.body",
                    "body": error_response.model_dump_json().encode(),
                    "more_body": False,
                }
            )
        except StreamInterrupted:
            # Let the ASGI server close the transport without a final body frame.
            raise
        except Exception as e:
            logger.error(f"Error while streaming response: {e}", exc_info=True)
            # Only start the response if streaming has not begun; once the first
            # chunk is sent the ASGI response has started and sending
            # http.response.start again crashes the server.
            if not started:
                self.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
                await send(
                    {
                        "type": "http.response.start",
                        "status": self.status_code,
                        "headers": self.raw_headers,
                    }
                )

            error_response = OpenAIAPIErrorResponse(
                error=OpenAIAPIError(
                    message="Internal server error.",
                    code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    type="InternalServerError",
                ),
            )

            await send(
                {
                    "type": "http.response.body",
                    "body": error_response.model_dump_json().encode(),
                    "more_body": False,
                }
            )
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                await close()
