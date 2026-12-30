"""Shared helpers for the distributed deployment tests.

A distributed deployment typically needs most of the GPUs in the
environment, so every deployment first stops any other model still
holding replicas before its own model is created.
"""

import json
from typing import List, Optional

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.models import ModelHelper
from e2e.utils.wait import wait_for_model_serving


def stop_running_models(
    model_helper: ModelHelper, exclude_ids: Optional[List[int]] = None
) -> None:
    """Scale every model with replicas != 0 down to zero.

    Frees the GPU resources held by other models so the model about to be
    deployed can be scheduled.

    Args:
        exclude_ids: Model IDs to leave running, e.g. the model the
            caller is about to reuse.
    """
    stopped = model_helper.stop_running_models(exclude_ids=exclude_ids)
    allure.attach(
        "\n".join(stopped) if stopped else "no running models",
        name="Stopped models",
        attachment_type=allure.attachment_type.TEXT,
    )


def gpu_ids(gpustack_client: GPUStackClient) -> List[str]:
    """IDs of every GPU device in the environment, attached to the report."""
    result = gpustack_client.list_gpu_devices()
    items = result.get("items", [])
    ids = [g["id"] for g in items]
    allure.attach(
        json.dumps(
            [
                {
                    "id": g.get("id"),
                    "name": g.get("name"),
                    "worker": g.get("worker_name"),
                    "vendor": g.get("vendor"),
                }
                for g in items
            ],
            indent=2,
        ),
        name=f"GPU inventory ({len(ids)} devices)",
        attachment_type=allure.attachment_type.JSON,
    )
    return ids


def require_gpus(
    gpustack_client: GPUStackClient, count: int, purpose: str
) -> List[str]:
    """GPU IDs, skipping the test when the environment has too few."""
    with allure.step(f"Check GPU inventory (need >= {count} for {purpose})"):
        ids = gpu_ids(gpustack_client)
        if len(ids) < count:
            pytest.skip(f"Need at least {count} GPUs for {purpose}")
        return ids


def verify_chat_inference(
    gpustack_client: GPUStackClient,
    model_name: str,
    timeout: int = 180,
    prompt: str = "Hello, how are you?",
) -> None:
    """Verify chat inference returns non-empty content.

    A ready model state does not guarantee the gateway has synced the
    route to the backend, so this polls through the transient 502/503/504
    window instead of failing on the first request.
    """
    with allure.step(f"Run chat inference on model {model_name}"):
        response = wait_for_model_serving(
            gpustack_client,
            model_name,
            timeout=timeout,
            prompt=prompt,
        )
        allure.attach(
            json.dumps(response, indent=2, ensure_ascii=False, default=str),
            name="Inference response",
            attachment_type=allure.attachment_type.JSON,
        )
        message = response["choices"][0]["message"]
        assert message.get("content") or message.get(
            "reasoning_content"
        ), "Empty inference response"


def verify_instance_logs(
    model_helper: ModelHelper, model_id: int, min_instances: int = 1
) -> None:
    """Verify every instance of a model serves its logs."""
    with allure.step(f"Verify instance logs of model {model_id}"):
        instances = model_helper.get_model_instances(model_id)
        allure.attach(
            json.dumps(
                [
                    {
                        "id": i.get("id"),
                        "name": i.get("name"),
                        "role": i.get("role"),
                        "state": i.get("state"),
                        "worker": i.get("worker_name"),
                    }
                    for i in instances
                ],
                indent=2,
            ),
            name=f"Model instances ({len(instances)})",
            attachment_type=allure.attachment_type.JSON,
        )
        assert len(instances) >= min_instances, (
            f"Expected at least {min_instances} instances, " f"got {len(instances)}"
        )
        for instance in instances:
            logs = model_helper.get_instance_logs(instance["id"])
            assert logs is not None, f"Failed to get logs for instance {instance['id']}"
