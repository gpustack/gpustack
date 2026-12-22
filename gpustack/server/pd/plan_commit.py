"""Validate versioned deployment writes against the preview and current inputs."""

from typing import Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.models import (
    Model,
    ModelWriteBase,
    PDCommitContext,
    canonicalize_model_backend_names,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.server.model_revisions import pd_revision_status
from gpustack.server.pd.mode_resolver import (
    PDModelProbe,
    load_pd_deployment_resolution,
    resolution_can_commit,
    verify_pd_preview_token,
)
from gpustack.server.pd.mode_resolver import prepare_pd_plan_probe  # noqa: F401


async def pd_commit_context(
    session: AsyncSession, model: Optional[Model], *, for_update: bool = False
) -> PDCommitContext:
    if model is None:
        return PDCommitContext()
    status = await pd_revision_status(
        session, model, include_legacy=True, for_update=for_update
    )
    return PDCommitContext(
        expected_saved_revision=status.saved_revision,
        expected_running_revision=status.running_revision,
        expected_target_revision=status.target_revision,
    )


async def confirm_pd_plan(
    session: AsyncSession,
    deployment: ModelWriteBase,
    context: PDCommitContext,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int] = None,
    stored: Optional[Model] = None,
    probe: Optional[PDModelProbe] = None,
) -> PDDeploymentPlan:
    """Recompute the authorized plan under the same transaction as the write."""
    deployment = canonicalize_model_backend_names(deployment)
    commit = deployment.pd_plan_commit
    expected = PDCommitContext.model_validate(
        commit.model_dump(include=set(PDCommitContext.model_fields))
    )
    if expected != context:
        raise ConflictException(
            message="The deployment revision changed. Refresh the PD preview."
        )
    resolve_options = {}
    if probe is not None:
        resolve_options["probe"] = probe
    if stored is not None:
        resolve_options["stored"] = stored
    resolution = await load_pd_deployment_resolution(
        session,
        deployment,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        skip_remote_probes=True,
        **resolve_options,
    )
    if not resolution_can_commit(resolution):
        raise ConflictException(
            message="The PD execution requirements must be confirmed before saving."
        )
    plan = resolution.plan
    if not verify_pd_preview_token(
        commit.preview_token,
        deployment,
        plan,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        model_id=model_id,
        context=context,
        resolution=resolution,
    ):
        raise ConflictException(
            message="The PD preview expired or the deployment inputs changed. Refresh the preview."
        )
    return plan
