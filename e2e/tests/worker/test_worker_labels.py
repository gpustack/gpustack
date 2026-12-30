"""Worker label filtering semantics on the list API.

Covers the exact-match key=value grammar shared by list queries and watch
streams: same-key filters combine with OR, different keys with AND, and a
malformed filter is rejected instead of silently ignored.
"""

import logging

import allure
import pytest

from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig

logger = logging.getLogger(__name__)

LABEL_KEY = "e2e-test-env"
LABEL_KEY_2 = "e2e-test-tier"
LABEL_VALUE = "partition-prod"


def _listed_worker_ids(client: GPUStackClient, label: list) -> set:
    return {
        worker["id"] for worker in client.list_workers(label=label).get("items", [])
    }


@allure.feature("Worker")
@allure.story("Label Filtering")
@pytest.mark.worker
@pytest.mark.regression
class TestWorkerLabelFiltering:
    """The worker list label filter matches exactly what it is asked for."""

    @pytest.fixture
    def labeled_worker(
        self, gpustack_client: GPUStackClient, e2e_config: E2EConfig
    ) -> dict:
        """The first ready worker, labeled for the test and restored after."""
        workers = gpustack_client.list_workers().get("items", [])
        ready = [w for w in workers if w.get("state") == "ready"]
        if not ready:
            pytest.skip("No ready worker to label")
        worker = ready[0]
        original_labels = worker.get("labels") or {}

        gpustack_client.update_worker(
            worker["id"],
            name=worker["name"],
            labels={
                **original_labels,
                LABEL_KEY: LABEL_VALUE,
                LABEL_KEY_2: "gold",
            },
        )
        stored = gpustack_client.get_worker(worker["id"])
        assert stored.get("labels", {}).get(LABEL_KEY) == LABEL_VALUE

        yield worker

        if e2e_config.test.cleanup:
            gpustack_client.update_worker(
                worker["id"],
                name=worker["name"],
                labels=original_labels,
            )

    @allure.title("Label filter matches the exact key=value pair")
    def test_exact_match_and_miss(
        self, gpustack_client: GPUStackClient, labeled_worker: dict
    ):
        """A matching pair lists the worker; a wrong value does not."""
        worker_id = labeled_worker["id"]

        assert worker_id in _listed_worker_ids(
            gpustack_client, label=[f"{LABEL_KEY}={LABEL_VALUE}"]
        ), "Exact label match did not list the labeled worker"

        assert worker_id not in _listed_worker_ids(
            gpustack_client, label=[f"{LABEL_KEY}=other-value"]
        ), "A wrong label value still listed the worker"

    @allure.title("Same-key filters combine with OR")
    def test_same_key_filters_or(
        self, gpustack_client: GPUStackClient, labeled_worker: dict
    ):
        """Either of two values for one key lists the worker."""
        worker_id = labeled_worker["id"]

        assert worker_id in _listed_worker_ids(
            gpustack_client,
            label=[f"{LABEL_KEY}=other-value", f"{LABEL_KEY}={LABEL_VALUE}"],
        ), "OR of same-key filters dropped the matching value"

    @allure.title("Different-key filters combine with AND")
    def test_different_key_filters_and(
        self, gpustack_client: GPUStackClient, labeled_worker: dict
    ):
        """All keys must match; one wrong pair excludes the worker."""
        worker_id = labeled_worker["id"]

        assert worker_id in _listed_worker_ids(
            gpustack_client,
            label=[f"{LABEL_KEY}={LABEL_VALUE}", f"{LABEL_KEY_2}=gold"],
        ), "AND of matching keys dropped the labeled worker"

        assert worker_id not in _listed_worker_ids(
            gpustack_client,
            label=[f"{LABEL_KEY}={LABEL_VALUE}", f"{LABEL_KEY_2}=silver"],
        ), "AND admitted the worker although one key did not match"

    @allure.title("Label matching is case-sensitive on key and value")
    def test_filter_is_case_sensitive(
        self, gpustack_client: GPUStackClient, labeled_worker: dict
    ):
        """Only the exact spelling matches; case variants do not."""
        worker_id = labeled_worker["id"]

        assert worker_id not in _listed_worker_ids(
            gpustack_client, label=[f"{LABEL_KEY.upper()}={LABEL_VALUE}"]
        ), "Uppercased key still matched"

        assert worker_id not in _listed_worker_ids(
            gpustack_client, label=[f"{LABEL_KEY}={LABEL_VALUE.upper()}"]
        ), "Uppercased value still matched"

    @allure.title("A malformed label filter is rejected")
    def test_malformed_filter_rejected(
        self, gpustack_client: GPUStackClient, labeled_worker: dict
    ):
        """A filter without '=' fails with 422 instead of being ignored."""
        with pytest.raises(GPUStackClientError) as excinfo:
            gpustack_client.list_workers(label=["no-equals-sign"])
        assert excinfo.value.status_code == 422, (
            f"Malformed label filter returned {excinfo.value.status_code}, "
            "expected 422"
        )
