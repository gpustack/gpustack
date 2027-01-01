import logging
from typing import List, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel

from gpustack.routes.openai import proxy_request_by_model
from gpustack.server.deps import CurrentUserDep

router = APIRouter()

logger = logging.getLogger(__name__)


class RerankRequest(BaseModel):
    model: str
    query: str
    documents: List[str]
    top_n: Optional[int] = None
    return_documents: Optional[bool] = True


class RerankUsage(BaseModel):
    total_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None


class RerankResultDocument(BaseModel):
    # Null for a multimodal document, whose parts are returned beside it.
    text: Optional[str] = None


class RerankResult(BaseModel):
    index: int
    # Absent when the request sets ``return_documents`` to false.
    document: Optional[RerankResultDocument] = None
    relevance_score: float


class RerankResponse(BaseModel):
    model: str
    # object: str
    usage: RerankUsage
    results: List[RerankResult]


@router.post("/rerank", response_model=RerankResponse)
async def rerank(
    request: Request,
    user: CurrentUserDep,
):
    return await proxy_request_by_model(request, user)
