"""Worker-only client for the private Motor launch contract."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from gpustack.schemas.motor import MotorConductorEndpoint
from gpustack.server.pd.motor_config import launch_fence


class MotorLaunchMaterial(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    launch_identity: dict
    coordinator_config: dict
    management_key: SecretStr
    conductor_endpoint: Optional[MotorConductorEndpoint] = None


def get_motor_launch_material(clientset, instance) -> MotorLaunchMaterial:
    response = clientset.http_client.get_httpx_client().get(
        f"/model-instances/{instance.id}/router-launch-config",
        params={
            "pd_revision_id": instance.pd_revision_id,
            "group_id": instance.group_id,
            "restart_count": instance.restart_count or 0,
            "spec_digest": instance.spec_digest,
        },
    )
    if response.is_error:
        message = (
            "Motor launch generation or its KV Conductor is not ready"
            if response.status_code == 409
            else "Could not retrieve Motor launch configuration"
        )
        raise ValueError(f"{message} (HTTP {response.status_code})")
    try:
        material = MotorLaunchMaterial.model_validate(response.json())
    except ValidationError as exc:
        raise ValueError(
            f"Invalid Motor launch configuration ({exc.error_count()} validation errors)"
        ) from None
    except ValueError:
        raise ValueError("Motor launch configuration is not valid JSON") from None
    if material.launch_identity != launch_fence(instance):
        raise ValueError("Motor launch generation changed")
    return material
