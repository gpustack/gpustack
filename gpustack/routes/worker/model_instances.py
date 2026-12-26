from fastapi import APIRouter, Depends, HTTPException, Request

from gpustack.api.auth import worker_auth
from gpustack.schemas.models import (
    ModelInstanceLifecycleRequest,
    ModelInstanceLifecycleResult,
)

router = APIRouter(dependencies=[Depends(worker_auth)])


# Not async: it lasts as long as the engine needs.
@router.post("/worker/model-instances/{instance_id}/lifecycle")
def change_lifecycle(
    instance_id: int, body: ModelInstanceLifecycleRequest, request: Request
) -> ModelInstanceLifecycleResult:
    """Put the engine of an instance on this Worker to sleep, or wake it."""
    manager = request.app.state.serve_manager
    instance = manager.local_model_instance(instance_id)
    if instance is None:
        raise HTTPException(
            status_code=404, detail="Model instance is not assigned here"
        )
    result = manager.change_sleep(instance, body)
    if result is None:
        raise HTTPException(status_code=409, detail="Model instance has changed")
    return result
