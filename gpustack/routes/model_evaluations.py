from fastapi import APIRouter, Request
from sqlmodel import select

from gpustack.api.tenant import (
    assert_cluster_visible,
    assert_resource_visible,
    cluster_visibility_conditions,
    tenant_list_conditions,
    tenant_stream_filter,
)
from gpustack.config.config import Config
from gpustack.scheduler.evaluator import evaluate_models
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import Model
from gpustack.schemas.workers import Worker
from gpustack.schemas.model_evaluations import (
    ModelEvaluationRequest,
    ModelEvaluationResponse,
)

from gpustack.api.exceptions import (
    InternalServerErrorException,
    BadRequestException,
    NotFoundException,
)
from gpustack.server.deps import SessionDep, TenantContextDep

router = APIRouter()


@router.post("", response_model=ModelEvaluationResponse)
async def create_model_evaluation(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    model_evaluation_in: ModelEvaluationRequest,
):
    config: Config = request.app.state.server_config
    model_specs = model_evaluation_in.model_specs

    # If a specific cluster was named, gate access through cluster visibility.
    cluster = None
    visible_clusters = None
    if model_evaluation_in.cluster_id is not None:
        cluster = await Cluster.one_by_id(session, model_evaluation_in.cluster_id)
        assert_cluster_visible(ctx, cluster, not_found_message="Cluster not found")
    else:
        visible_clusters = select(Cluster.id).where(
            Cluster.deleted_at.is_(None), *cluster_visibility_conditions(ctx, Cluster)
        )

    placement_options = {
        "worker_visible": tenant_stream_filter(ctx, Worker),
    }
    if model_evaluation_in.include_placement:
        if cluster is None:
            raise BadRequestException(message="Placement preview requires a cluster.")
        # Shared-cluster visibility alone does not grant access to its workers.
        assert_resource_visible(ctx, cluster, not_found_message="Cluster not found")
        placement_options.update(
            include_placement=True,
            worker_conditions=tenant_list_conditions(ctx, Worker),
        )

    # Stamp the owner the model would be created under (mirrors
    # create_model's resolution: current Org context, else the target
    # cluster's owner Org). Server-authoritative — a client-supplied
    # value is overwritten, so a caller can't probe another Org's
    # backend versions through evaluation results. With the owner set,
    # compatibility checks resolve the same Org-scoped backend versions
    # an actual deploy would.
    owner_principal_id = ctx.current_principal_id
    if owner_principal_id is None and cluster is not None:
        owner_principal_id = cluster.owner_principal_id
    replacement_id = model_evaluation_in.replacement_model_id
    if replacement_id is not None:
        replacement = await Model.one_by_id(session, replacement_id)
        assert_resource_visible(ctx, replacement, not_found_message="Model not found")
        if replacement.deleted_at is not None:
            raise NotFoundException(message="Model not found")
        if cluster is None or replacement.cluster_id != cluster.id:
            raise BadRequestException(
                message="Replacement evaluation requires the model's current cluster."
            )
        owner_principal_id = replacement.owner_principal_id
    for spec in model_specs:
        spec.owner_principal_id = owner_principal_id
        # The spec schema deliberately carries no cluster, but vGPU
        # (InstanceType) checks resolve pools per cluster — stamp the
        # request's cluster so those checks see it.
        spec.cluster_id = model_evaluation_in.cluster_id

    try:
        results = await evaluate_models(
            cluster_id=model_evaluation_in.cluster_id,
            config=config,
            session=session,
            model_specs=model_specs,
            visible_clusters=visible_clusters,
            **placement_options,
            **(
                {"replacement_model_id": replacement_id}
                if replacement_id is not None
                else {}
            ),
        )
    except Exception as e:
        raise InternalServerErrorException(
            message="Failed to evaluate model compatibility."
        ) from e

    return ModelEvaluationResponse(results=results)
