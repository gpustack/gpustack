from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    PDLegacyStatus,
    PDRevisionState,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDDeploymentResolution
from gpustack.server import pd_catalog_updates
from gpustack.server.pd_catalog_updates import check_catalog_update_allowed


def test_catalog_update_waits_for_pending_saved_revision():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    with pytest.raises(ConflictException) as err:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=13, plan={"fixture": True})
        )
    assert "saved" in err.value.message


def test_catalog_update_keeps_pinned_recipes():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl", recipe_revision=1),
    )
    with pytest.raises(ConflictException) as err:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=12, plan={"fixture": True})
        )
    assert "pinned" in err.value.message


def test_catalog_update_accepts_the_active_automatic_revision():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    check_catalog_update_allowed(model, SimpleNamespace(id=12, plan={"fixture": True}))


def test_catalog_update_needs_a_frozen_plan_even_after_legacy_acknowledgment():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(
            legacy_review_required=True,
            legacy_registration=PDLegacyStatus(
                status="registered", known=["Observed legacy metadata"]
            ),
        ),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )

    with pytest.raises(NotFoundException) as absent:
        check_catalog_update_allowed(model, SimpleNamespace(id=12, plan=None))
    assert "no verified PD baseline" in absent.value.message
    with pytest.raises(ConflictException) as pending:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=13, plan={"pending": True})
        )
    assert "Apply or discard" in pending.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("selectable", [False, True])
async def test_catalog_suggestion_reuses_the_head_and_checks_only_selectable_recipes(
    monkeypatch, selectable
):
    model = Model(
        id=1,
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    head = ModelRevision(id=12, model_id=1, revision=4, spec={}, plan=plan.model_dump())
    recipes = [
        SimpleNamespace(
            topology="pd",
            router="vLLM Router",
            revisions=[
                SimpleNamespace(revision=2, status="active", auto_select=selectable),
                SimpleNamespace(revision=3, status="deprecated", auto_select=True),
            ],
        ),
        SimpleNamespace(
            topology="pd",
            router="Other Router",
            revisions=[SimpleNamespace(revision=4, status="active", auto_select=True)],
        ),
    ]
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(recipes={plan.mode: recipes}),
    )
    latest = AsyncMock(side_effect=AssertionError("catalog list already has a head"))
    monkeypatch.setattr(pd_catalog_updates, "latest_revision", latest)
    resolve = AsyncMock(
        return_value=PDDeploymentResolution(
            status="satisfied", plan=plan.model_copy(update={"recipe_revision": 2})
        )
    )
    monkeypatch.setattr(pd_catalog_updates, "load_pd_deployment_resolution", resolve)
    session = object()

    assert await pd_catalog_updates.pd_catalog_update_revision(
        session, model, head
    ) == (2 if selectable else None)
    latest.assert_not_awaited()
    if selectable:
        resolve.assert_awaited_once()
        assert resolve.await_args.kwargs == {"owner_principal_id": 5, "cluster_id": 7}
    else:
        resolve.assert_not_awaited()
