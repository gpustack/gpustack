"""Usage data-plane tests: per-API-key aggregation, filters and export.

The class fixture drives a fixed number of chats through a dedicated API key
(unattributed traffic is dropped from API-key-grouped views), so every test
asserts only on rows that key produced and stays independent of whatever
else shares the server.
"""

import csv
import io
from datetime import date, timedelta

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig
from e2e.utils.usage import (
    find_usage_item_by_api_key,
    send_billable_requests,
    usage_date_range,
    wait_for_usage_requests,
)

ATTRIBUTED_REQUESTS = 3


@allure.feature("Usage")
@allure.story("Usage Data Plane")
@pytest.mark.usage
@pytest.mark.regression
@pytest.mark.nvidia
class TestUsageDataPlane:
    """Usage aggregation, filtering and export over attributed traffic."""

    @pytest.fixture(scope="class")
    def usage_key_context(
        self,
        gpustack_client: GPUStackClient,
        live_shared_vllm_model,
        e2e_config: E2EConfig,
    ):
        """Dedicated API key with a known number of attributed requests."""
        api_key = gpustack_client.create_api_key(
            name="e2e-usage-data-plane-key",
            description="Key attributed to the usage data-plane traffic",
        )
        key_client = GPUStackClient(
            base_url=gpustack_client.base_url, api_key=api_key["value"]
        )
        try:
            with key_client:
                sent = send_billable_requests(
                    key_client,
                    live_shared_vllm_model["name"],
                    ATTRIBUTED_REQUESTS,
                )
            assert sent == ATTRIBUTED_REQUESTS
            yield {"api_key": api_key, "requests": sent}
        finally:
            if e2e_config.test.cleanup:
                gpustack_client.delete_api_key(api_key["id"])

    def _wait_for_key_usage(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ) -> dict:
        """Poll until this key's usage rows are visible, return the item."""
        item, _ = wait_for_usage_requests(
            gpustack_client,
            min_requests=usage_key_context["requests"],
            api_key_id=usage_key_context["api_key"]["id"],
        )
        assert item, "Expected a usage breakdown row for the dedicated key"
        return item

    @allure.title("Usage breakdown aggregates attributed requests per API key")
    @allure.severity(allure.severity_level.BLOCKER)
    def test_usage_breakdown_by_api_key(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ):
        """The per-API-key breakdown counts the attributed requests."""
        item, summary = wait_for_usage_requests(
            gpustack_client,
            min_requests=usage_key_context["requests"],
            api_key_id=usage_key_context["api_key"]["id"],
        )
        assert item, "Expected a usage breakdown row for the dedicated key"
        assert item["api_requests"] >= usage_key_context["requests"]
        assert item["total_tokens"] > 0
        assert summary["api_requests"] >= item["api_requests"]

    @allure.title("Usage meta exposes options including this API key")
    def test_usage_meta_options(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ):
        """The meta endpoint lists dimensions and this key as a filter."""
        self._wait_for_key_usage(gpustack_client, usage_key_context)

        meta = gpustack_client.get_usage_meta()
        group_by_keys = [option["key"] for option in meta.get("group_bys", [])]
        assert "api_key" in group_by_keys
        assert meta.get("metrics"), "Usage meta lists no metrics"

        api_key_filters = (meta.get("filters") or {}).get("api_keys", [])
        key_name = usage_key_context["api_key"]["name"]
        assert any(
            key_name in (option.get("label") or "") for option in api_key_filters
        ), f"API key {key_name} missing from usage filter options"

    @allure.title("Usage breakdown filters narrow to one API key")
    def test_usage_filter_by_api_key(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ):
        """Filtering by this key's identity returns only its usage."""
        item = self._wait_for_key_usage(gpustack_client, usage_key_context)
        identity = {"identity": item["api_key"]["identity"]}
        key_id = usage_key_context["api_key"]["id"]

        response = gpustack_client.get_usage_breakdown(
            group_by=["api_key"],
            filters={"api_keys": [identity]},
            page=1,
            perPage=100,
            **usage_date_range(),
        )
        assert find_usage_item_by_api_key(
            response, key_id
        ), "API key filter dropped the key's own usage row"
        assert response["summary"]["api_requests"] >= usage_key_context["requests"]

    @allure.title("Usage breakdown filters by inference operation")
    @pytest.mark.parametrize(
        "operations,expect_row",
        [
            (["chat_completion"], True),
            (["embedding"], False),
        ],
    )
    def test_usage_filter_by_operation(
        self,
        gpustack_client: GPUStackClient,
        usage_key_context: dict,
        operations: list,
        expect_row: bool,
    ):
        """The operation filter matches the operations actually driven."""
        # Servers without the operations filter silently drop the key from
        # the request payload, which would read as a pass on the positive
        # leg and a false failure on the negative one; probe meta instead.
        meta = gpustack_client.get_usage_meta()
        if not meta.get("operations"):
            pytest.skip("Server does not support the operations usage filter yet")

        self._wait_for_key_usage(gpustack_client, usage_key_context)
        key_id = usage_key_context["api_key"]["id"]

        response = gpustack_client.get_usage_breakdown(
            group_by=["api_key"],
            filters={"operations": operations},
            page=1,
            perPage=100,
            **usage_date_range(),
        )
        item = find_usage_item_by_api_key(response, key_id)
        if expect_row:
            assert item, "No usage row for chat completion traffic"
            assert item["api_requests"] >= usage_key_context["requests"]
        else:
            assert item is None, "Embedding filter matched chat traffic"
            assert response["summary"]["api_requests"] == 0

    @allure.title("Usage date range excludes rows outside the window")
    def test_usage_date_range_excludes_past(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ):
        """A window that ends yesterday sees none of today's traffic."""
        item = self._wait_for_key_usage(gpustack_client, usage_key_context)
        identity = {"identity": item["api_key"]["identity"]}
        today = date.today()

        response = gpustack_client.get_usage_breakdown(
            group_by=["api_key"],
            filters={"api_keys": [identity]},
            page=1,
            perPage=100,
            **usage_date_range(
                start=today - timedelta(days=30), end=today - timedelta(days=1)
            ),
        )
        assert response["summary"]["api_requests"] == 0
        assert response["items"] == []

    @allure.title("Usage export streams a CSV containing this key's row")
    def test_usage_export_csv(
        self, gpustack_client: GPUStackClient, usage_key_context: dict
    ):
        """The CSV export carries the same numbers as the breakdown."""
        self._wait_for_key_usage(gpustack_client, usage_key_context)
        key_id = usage_key_context["api_key"]["id"]

        response = gpustack_client.export_usage_breakdown(
            group_by=["api_key"],
            format="csv",
            **usage_date_range(),
        )
        assert response.status_code == 200

        # The export is written for spreadsheet consumers and carries a
        # UTF-8 BOM; strip it so csv parsing sees clean headers.
        reader = csv.DictReader(io.StringIO(response.text.lstrip("\ufeff")))
        assert "API Key ID" in (reader.fieldnames or [])
        row = next(
            (row for row in reader if row.get("API Key ID") == str(key_id)),
            None,
        )
        assert row, "Dedicated API key missing from the usage export"
        assert int(row["API Requests"]) >= usage_key_context["requests"]
        assert int(row["Total Tokens"]) > 0
