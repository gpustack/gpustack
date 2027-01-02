import logging
from typing import List, Optional

from sqlalchemy.orm import defer
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.base import ModelInstanceScore, ModelInstanceScorer
from gpustack.schemas.models import Model, ModelInstance, ModelInstanceStateEnum
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)


class StatusScorer(ModelInstanceScorer):
    def __init__(
        self,
        model: Model,
        model_instance: Optional[ModelInstance] = None,
        max_score: float = 100.0,
        *,
        session: Optional[AsyncSession] = None,
    ):
        self._model = model
        self._model_instance = model_instance
        self._max_score = max_score
        self._session = session

    async def score_instances(
        self, instances: List[ModelInstance]
    ) -> List[ModelInstanceScore]:
        """
        Score the instances with the worker and instance status.
        """

        logger.debug(f"model {self._model.name}, score instances with status policy")

        worker_ids = sorted(
            {
                instance.worker_id
                for instance in instances
                if instance.worker_id is not None
            }
        )
        worker_map = {}
        if worker_ids:
            if self._session is None:
                async with async_session() as db_session:
                    workers = await Worker.all_by_ids(
                        db_session, worker_ids, options=[defer(Worker.status)]
                    )
            else:
                workers = await Worker.all_by_ids(
                    self._session, worker_ids, options=[defer(Worker.status)]
                )
            worker_map = {worker.id: worker for worker in workers}

        scored_instances = []
        for instance in instances:
            if instance.worker_id is None:
                scored_instances.append(
                    ModelInstanceScore(model_instance=instance, score=0)
                )
                continue

            score = 0
            worker = worker_map.get(instance.worker_id)
            if worker is None:
                scored_instances.append(
                    ModelInstanceScore(model_instance=instance, score=0)
                )
                continue

            if worker.state == WorkerStateEnum.NOT_READY:
                score = 0
            elif instance.state == ModelInstanceStateEnum.ERROR:
                score = 0
            elif (
                worker.state == WorkerStateEnum.READY
                and instance.state == ModelInstanceStateEnum.RUNNING
            ):
                score = self._max_score
            else:
                score = self._max_score * 0.5

            scored_instances.append(
                ModelInstanceScore(model_instance=instance, score=score)
            )

        return scored_instances
