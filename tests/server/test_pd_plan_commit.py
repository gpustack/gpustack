from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.models import ModelCreate, PDCommitContext, PDPlanCommit
from gpustack.schemas.pd_mode_resolution import (
    PDDeploymentPlan,
    PDDeploymentResolution,
    PDResolutionReason,
)
from gpustack.server import pd_plan_commit
from gpustack.server import pd_mode_resolver


@pytest.fixture
def draft():
    return ModelCreate(
        name="qa-model",
        source="local_path",
        local_path="/models/qa",
        cluster_id=2,
        backend="vLLM",
        roles=[{"name": "prefill"}, {"name": "decode"}, {"name": "router"}],
        disaggregation={"mode": "vllm-nixl"},
    )


@pytest.fixture
def preview(monkeypatch, draft):
    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )
    context = PDCommitContext(expected_saved_revision=13, expected_running_revision=12)
    plan = PDDeploymentPlan(
        mode="vllm-nixl",
        topology="pd",
        recipe_revision=1,
        router="vLLM Router",
        mode_spec={"name": "vllm-nixl"},
        catalog_digest="fixture",
        roles={
            "prefill": {
                "command_source": "image_entrypoint",
                "artifact": {"image_name": "example/runner:release"},
            }
        },
    )
    resolution = AsyncMock(
        return_value=PDDeploymentResolution(status="satisfied", plan=plan)
    )
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolution)
    token = pd_mode_resolver.prepare_pd_preview_token(
        draft, plan, owner_principal_id=5, cluster_id=2, model_id=7, context=context
    )
    return SimpleNamespace(
        context=context,
        plan=plan,
        resolution=resolution,
        commit=PDPlanCommit(preview_token=token, **context.model_dump()),
    )


@pytest.mark.asyncio
async def test_commit_recomputes_plan_and_excludes_write_credentials(draft, preview):
    draft.pd_plan_commit = preview.commit
    result = await pd_plan_commit.confirm_pd_plan(
        None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
    )
    assert result == preview.plan
    preview.resolution.assert_awaited_once()
    assert "pd_plan_commit" not in draft.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed", ["saved", "running", "target", "draft", "facts", "eligibility"]
)
async def test_commit_rejects_changed_context_or_inputs(draft, preview, changed):
    draft.pd_plan_commit = preview.commit
    context = preview.context
    if changed in ("saved", "running", "target"):
        context = context.model_copy(update={f"expected_{changed}_revision": 14})
    elif changed == "draft":
        draft.local_path = "/models/changed"
    elif changed == "facts":
        preview.resolution.return_value.plan.catalog_digest = "changed"
    else:
        preview.resolution.return_value.status = "needs_confirmation"
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, context, owner_principal_id=5, cluster_id=2, model_id=7
        )


@pytest.mark.asyncio
async def test_commit_accepts_only_admitted_image_warnings(draft, preview):
    draft.pd_plan_commit = preview.commit
    result = preview.resolution.return_value
    result.status = "needs_confirmation"
    result.reasons = [
        PDResolutionReason(code=code, role="prefill", message="verification needed")
        for code in ("connector_dependency_unconfirmed", "image_identity_unconfirmed")
    ]
    assert (
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )
        == preview.plan
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocker",
    [
        "connector_dependency_missing",
        "worker_unconfirmed",
        "router_bundle_unconfirmed",
        "feature_capability_unavailable",
        "image_unresolved",
        "version_unconfirmed",
    ],
)
async def test_commit_never_accepts_image_warning_with_a_blocker(
    draft, preview, blocker
):
    draft.pd_plan_commit = preview.commit
    result = preview.resolution.return_value
    result.status = "needs_confirmation"
    result.reasons = [
        PDResolutionReason(code=code, role="prefill", message="verification needed")
        for code in ("image_identity_unconfirmed", blocker)
    ]
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )
