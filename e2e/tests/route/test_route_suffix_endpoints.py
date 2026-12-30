"""Gateway serves path-suffix gated endpoints beyond chat (ref #6819).

/v1/messages/count_tokens is one of the suffix endpoints the gateway
must serve through a route alongside /v1/chat/completions; a route that
chats fine but 404s/500s the suffix endpoint is a regression of the
suffix gate.
"""

import logging

import allure
import pytest

from e2e.utils.client import GPUStackClient

from .helpers import (
    delete_route_if_exists,
    get_or_create_route,
    route_chat,
)

logger = logging.getLogger(__name__)


@pytest.mark.route
@pytest.mark.nvidia
@allure.feature("Route")
@allure.story("Suffix endpoints")
class TestRouteSuffixEndpoints:
    """The count_tokens suffix endpoint answers through a route."""

    ROUTE = "e2e-route-count-tokens"

    @allure.title("count_tokens is served and counted through the route")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_count_tokens_endpoint_served_through_route(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config,
    ):
        route = get_or_create_route(
            gpustack_client,
            name=self.ROUTE,
            categories=["llm"],
            targets=[{"model_id": live_shared_vllm_model["id"]}],
        )
        assert route, "Failed to create the suffix-endpoint route"

        try:
            # Warm the route so a slow first chat is not mistaken for a
            # suffix-endpoint failure.
            route_chat(gpustack_client, self.ROUTE)

            with allure.step("count_tokens answers through the gateway"):
                response = gpustack_client._post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": self.ROUTE,
                        "messages": [
                            {
                                "role": "user",
                                "content": "Hello, suffix endpoint.",
                            }
                        ],
                    },
                )
                allure.attach(
                    str(response),
                    name="count_tokens response",
                    attachment_type=allure.attachment_type.TEXT,
                )
                token_counts = [
                    response[field]
                    for field in ("input_tokens", "total_tokens")
                    if isinstance(response.get(field), int)
                ]
                assert token_counts and token_counts[0] > 0, (
                    f"count_tokens response lacks a positive token count: "
                    f"{response}"
                )
                if "model" in response:
                    assert response["model"], (
                        f"count_tokens response has an empty model field: "
                        f"{response}"
                    )
        finally:
            if e2e_config.test.cleanup:
                delete_route_if_exists(gpustack_client, self.ROUTE)
