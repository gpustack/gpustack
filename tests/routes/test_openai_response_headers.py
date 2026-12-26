from types import SimpleNamespace

import pytest

from gpustack.api.auth import GATEWAY_ENTRY_TOKEN_HEADER
from gpustack.routes import openai as openai_route

ANSWER = {
    "X-GPUStack-Request-Untouched": "n",
    "x-gpustack-refusal-nonce": "n",
    "Content-Type": "application/json",
}


def test_a_client_does_not_see_what_the_worker_says_about_sending_again():
    relayed = openai_route._worker_response_headers(ANSWER)
    assert relayed == {"Content-Type": "application/json"}


@pytest.mark.asyncio
async def test_a_client_that_streams_does_not_see_it_either(monkeypatch):
    async def stream(**_):
        yield b"data: 1\n\n", ANSWER, 200
        yield b"data: 2\n\n", ANSWER, 200

    monkeypatch.setattr(openai_route, "stream_to_worker", stream)
    relayed = openai_route._stream_response(
        SimpleNamespace(id=1), "POST", "v1/chat/completions", {}, b"", None, None
    )
    headers = [headers async for _, headers, _ in relayed]
    assert headers == [{"Content-Type": "application/json"}] * 2


def test_a_client_cannot_ask_the_worker_about_sending_again():
    sent = openai_route.filter_headers({**ANSWER, "Accept": "text/plain"})
    assert sent == {"Accept": "text/plain"}


def test_the_credential_of_an_entry_goes_no_further_than_the_server():
    sent = openai_route.filter_headers(
        {GATEWAY_ENTRY_TOKEN_HEADER: "t", "Accept": "text/plain"}
    )
    assert sent == {"Accept": "text/plain"}
