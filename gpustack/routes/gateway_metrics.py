import logging
from typing import Annotated, List, Union

from fastapi import APIRouter, Depends
from pydantic import Field

from gpustack.api.auth import gateway_metrics_token_auth
from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    ReportsClosedError,
    ingest_gateway_metrics,
)

logger = logging.getLogger(__name__)

MAX_GATEWAY_METRICS_BATCH_SIZE = 1000

router = APIRouter()


@router.post(
    "/gateway-metrics",
    include_in_schema=False,
    dependencies=[Depends(gateway_metrics_token_auth)],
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
        # Per-report receipt log, keyed on request_id / upstream_response_id so
        # a report seen here can be matched against the Higress access log and
        # the database. If a request appears in the access log's ai_log but not
        # here, the gateway's usage POST never reached the ingest process.
        # One line per report is the whole point of the log, so it is DEBUG
        # only: at the request rates this endpoint is built for, INFO would
        # bury the failures it is meant to be read against.
        if logger.isEnabledFor(logging.DEBUG):
            for item in items:
                logger.debug(
                    "usage ingest received report: request_id=%s "
                    "upstream_response_id=%s model=%s model_id=%s model_route_id=%s "
                    "user_id=%s completed=%s status_code=%s input_token=%s "
                    "output_token=%s total_token=%s ttft_ms=%s",
                    item.request_id,
                    item.upstream_response_id,
                    item.model,
                    item.model_id,
                    item.model_route_id,
                    item.user_id,
                    item.completed,
                    item.status_code,
                    item.input_token,
                    item.output_token,
                    item.total_token,
                    item.ttft_ms,
                )
        try:
            await ingest_gateway_metrics(items)
        except ReportsClosedError as e:
            # The plugin sends the batch again, to another server if there is one.
            raise ServiceUnavailableException(message=str(e))
