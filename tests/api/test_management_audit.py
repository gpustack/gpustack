import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import Request

from gpustack.api.exceptions import BadRequestException
from gpustack.api import management_audit
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.tenant import TenantContext
from gpustack.schemas.principals import Principal, PrincipalType


@pytest.fixture
def ctx(caplog):
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    return TenantContext(
        user=Principal(id=3, name="auditor", kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )


def test_audit_projects_resource_and_drops_unrecognized_client_headers(ctx, caplog):
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"authorization", b"Bearer fixture-token"),
                (b"x-gpustack-source", b"fixture-source"),
                (b"x-gpustack-correlation-id", b"fixture-correlation"),
            ],
        }
    )
    request.state.api_key = SimpleNamespace(id=31, access_key="fixture-key")
    resource = SimpleNamespace(
        id=42,
        owner_principal_id=7,
        replicas=2,
        backend="fixture-private-backend",
        cluster_id=5,
        generic_proxy=False,
        env={"SECRET": "fixture-env"},
        run_command="fixture-command",
        backend_parameters=["fixture-key"],
    )
    with ManagementAudit(ctx, "model.update", request, resource.id) as audit:
        audit.bind_owner(resource)
        audit.record("committed", resource=resource)

    event = json.loads(caplog.records[-1].getMessage())
    record = caplog.records[-1]
    assert record.model_id == 42
    assert record.cluster_id == 5
    assert record.owner_principal_id == 7
    assert event["api_key_id"] == 31
    assert event["actor_id"] == 3
    assert event["actor_kind"] == "user"
    assert event["actor_tenant_id"] is None
    assert event["tenant_id"] == 7
    assert event["resource_id"] == 42
    assert event["config"] == {"replicas": 2, "cluster_id": 5, "generic_proxy": False}
    assert "client_source" not in event
    assert "client_correlation_id" not in event
    assert "fixture-" not in caplog.text


@pytest.mark.parametrize("committed", [True, False])
def test_audit_preserves_confirmed_result_and_omits_exception_detail(
    ctx, caplog, committed
):
    with pytest.raises(BadRequestException):
        with ManagementAudit(
            ctx, "model.rollback", None, 42, target_revision=3
        ) as audit:
            if committed:
                audit.record("committed")
            raise BadRequestException(message="SQL parameters: fixture-secret")

    assert len(caplog.records) == 1
    event = json.loads(caplog.records[0].getMessage())
    assert event["target_revision"] == 3
    assert event["result"] == ("committed" if committed else "failed")
    assert event.get("status_code") == (None if committed else 400)
    assert "fixture-secret" not in caplog.text


@pytest.mark.parametrize(
    "action,model_id",
    [
        ("model.delete", 42),
        ("model_route.delete", None),
        ("model_route_target.delete", None),
    ],
)
def test_audit_does_not_use_route_id_as_model_id(ctx, caplog, action, model_id):
    with ManagementAudit(ctx, action, None, 42) as audit:
        audit.record("committed")
    record = caplog.records[-1]
    assert getattr(record, "model_id", None) == model_id
    assert "api_key_id" not in json.loads(record.getMessage())


@pytest.mark.parametrize("warning_fails", [False, True])
def test_audit_sink_failure_preserves_completed_mutation(
    ctx, monkeypatch, warning_fails
):
    logger = Mock()
    logger.info.side_effect = RuntimeError("fixture-secret")
    if warning_fails:
        logger.warning.side_effect = RuntimeError("sink unavailable")
    monkeypatch.setattr(management_audit, "logger", logger)

    with ManagementAudit(ctx, "model.delete", None, 42) as audit:
        audit.record("committed")

    logger.info.assert_called_once()
    logger.warning.assert_called_once_with(
        "Failed to emit management audit event (action=%s)", "model.delete"
    )
