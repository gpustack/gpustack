"""Scheduled scaling: cron windows drive a model's replica count.

A schedule rule with a minute-granularity ``start_cron`` and a window
duration must actually move ``replicas`` when the window opens, and the
update path must refuse malformed schedules with a structured error instead
of storing them.
"""

import logging

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.wait import wait_for_condition

from ..route.helpers import free_gpu_for

logger = logging.getLogger(__name__)

# The rule fires at a minute boundary (at most 60s away) and the window
# stays open long enough for the polling assertions below.
WINDOW_SECONDS = 300
WINDOW_REPLICAS = 2
BASELINE_REPLICAS = 1

# Firing every minute keeps the wait bounded regardless of when the rule
# is attached.
EVERY_MINUTE_CRON = "* * * * *"

# Stable fragments of the server's rejection messages, one per malformed
# shape: the rejection must be structured (the ErrorResponse envelope's
# ``message`` names the offending part), not just an opaque status code.
EXPECTED_MESSAGE_FRAGMENTS = {
    "enabled-without-baseline": "baseline_replicas is required",
    "six-field-cron": "Invalid cron expression",
    "unsatisfiable-cron": "Invalid cron expression",
}


def _put_schedule(
    gpustack_client: GPUStackClient,
    model: dict,
    schedule: dict,
) -> dict:
    """Attach a scaling schedule to the model, echoing required PUT fields."""
    payload = {
        "name": model["name"],
        "source": model.get("source") or "huggingface",
        "scaling_schedule": schedule,
    }
    repo_id = model.get("huggingface_repo_id") or model.get("repo_id")
    if repo_id:
        # The update path validates the source-specific field name.
        payload["huggingface_repo_id"] = repo_id
    return gpustack_client.update_model(model["id"], **payload)


@allure.feature("Model")
@allure.story("Scheduled Scaling")
@pytest.mark.model
@pytest.mark.vllm
@pytest.mark.regression
@pytest.mark.slow
class TestScalingSchedule:
    """Cron scaling windows change replicas; malformed schedules are refused."""

    @pytest.fixture(scope="class")
    def schedule_model(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
    ) -> dict:
        """A dedicated one-replica model the schedule acts on."""
        name = model_name(e2e_config, "e2e-scaling-schedule")
        free_gpu_for(gpustack_client, model_helper, [name])
        model, created = model_helper.get_or_deploy_model(
            repo_id=e2e_config.models.default_model,
            source=e2e_config.models.source,
            name=name,
            backend="vLLM",
            backend_version=resolve_backend_version(e2e_config, "vLLM"),
            replicas=BASELINE_REPLICAS,
            wait=True,
            timeout=e2e_config.models.deploy_timeout,
        )
        assert not created or model["id"] > 0
        yield model
        if e2e_config.test.cleanup:
            model_helper.stop_model(model["id"], wait=True)
            model_helper.delete_model_and_wait(model["id"])

    @allure.title("A cron window scales the model up to the rule's replicas")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_window_scales_replicas(
        self,
        gpustack_client: GPUStackClient,
        schedule_model: dict,
    ):
        """An every-minute window drives replicas to the rule's value."""
        schedule = {
            "enabled": True,
            "baseline_replicas": BASELINE_REPLICAS,
            "rules": [
                {
                    "name": "e2e-window",
                    "start_cron": EVERY_MINUTE_CRON,
                    "duration_seconds": WINDOW_SECONDS,
                    "replicas": WINDOW_REPLICAS,
                }
            ],
        }
        with allure.step("Attach the scaling schedule"):
            updated = _put_schedule(gpustack_client, schedule_model, schedule)
            stored = updated.get("scaling_schedule") or {}
            assert stored.get("enabled") is True
            assert stored.get("rules")[0]["start_cron"] == EVERY_MINUTE_CRON

        try:
            with allure.step("Wait for the window to raise the replica count"):
                # The window opens at the next minute boundary; scaling to a
                # second replica adds instance startup on top.
                reached = wait_for_condition(
                    lambda: gpustack_client.get_model(schedule_model["id"]).get(
                        "replicas"
                    )
                    == WINDOW_REPLICAS,
                    timeout=WINDOW_SECONDS + 180,
                    interval=10,
                    description="scheduled window to raise replicas",
                )
                assert reached, "Scheduled window never raised the model's replicas"
        finally:
            with allure.step("Detach the schedule"):
                _put_schedule(
                    gpustack_client,
                    schedule_model,
                    {
                        "enabled": False,
                        "baseline_replicas": BASELINE_REPLICAS,
                        "rules": [],
                    },
                )

    @allure.title("Malformed scaling schedules are rejected")
    @pytest.mark.parametrize(
        "label,schedule",
        [
            (
                "enabled-without-baseline",
                {"enabled": True, "rules": []},
            ),
            (
                "six-field-cron",
                {
                    "enabled": True,
                    "baseline_replicas": 1,
                    "rules": [
                        {
                            "start_cron": "* * * * * *",
                            "duration_seconds": 60,
                            "replicas": 2,
                        }
                    ],
                },
            ),
            (
                "unsatisfiable-cron",
                {
                    "enabled": True,
                    "baseline_replicas": 1,
                    "rules": [
                        {
                            "start_cron": "0 0 31 2 *",
                            "duration_seconds": 60,
                            "replicas": 2,
                        }
                    ],
                },
            ),
        ],
    )
    def test_invalid_schedule_rejected(
        self,
        gpustack_client: GPUStackClient,
        schedule_model: dict,
        label: str,
        schedule: dict,
    ):
        """Each malformed shape is rejected with a structured error."""
        with pytest.raises(GPUStackClientError) as excinfo:
            _put_schedule(gpustack_client, schedule_model, schedule)
        # Malformed crons are refused by the route handler (400) before the
        # schema validator (422); both prove the rejection.
        assert excinfo.value.status_code in (
            400,
            422,
        ), f"Schedule {label} returned {excinfo.value.status_code}, expected 400 or 422"

        # Both rejection paths share the ErrorResponse envelope, so the body
        # must carry a non-empty ``message`` naming the offending part.
        body = excinfo.value.response.json()
        message = body.get("message") if isinstance(body, dict) else None
        assert (
            isinstance(message, str) and message
        ), f"Schedule {label} rejection carries no error message: {body!r}"
        expected_fragment = EXPECTED_MESSAGE_FRAGMENTS[label]
        assert expected_fragment in message, (
            f"Schedule {label} rejection message lacks "
            f"{expected_fragment!r}: {message}"
        )

        stored = gpustack_client.get_model(schedule_model["id"]).get("scaling_schedule")
        assert not (stored or {}).get(
            "enabled"
        ), f"Schedule {label} was rejected but a schedule is still attached"
