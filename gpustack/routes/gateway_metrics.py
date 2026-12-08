import logging
from typing import Annotated, List, Union

from fastapi import APIRouter, Depends
from pydantic import Field

from gpustack.api.auth import gateway_token_auth
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    accumulate_gateway_metrics,
)

logger = logging.getLogger(__name__)

MAX_GATEWAY_METRICS_BATCH_SIZE = 1000

router = APIRouter()


@router.post(
    "/gateway-metrics",
    include_in_schema=False,
    dependencies=[Depends(gateway_token_auth)],
)
async def report_gateway_metrics(
    payload: Union[
        ModelUsageMetrics,
        Annotated[
            List[ModelUsageMetrics],
            Field(max_length=MAX_GATEWAY_METRICS_BATCH_SIZE),
        ],
    ],
):
    items = payload if isinstance(payload, list) else [payload]
    if items:
        await accumulate_gateway_metrics(items)
