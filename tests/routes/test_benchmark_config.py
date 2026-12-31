"""Portable benchmark configuration through the HTTP API."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from asyncpg import UniqueViolationError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, StatementError

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import benchmarks as route
from gpustack.schemas.benchmark import Benchmark, BenchmarkSnapshot, BenchmarkStateEnum
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.server.db import get_session


@pytest.fixture
def session():
    return AsyncMock()


@pytest.fixture
def client(monkeypatch, session):
    app = FastAPI()
    register_handlers(app)
    app.include_router(route.router, prefix="/benchmarks")
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user=None, is_platform_admin=False, current_principal_id=10, org_role=None
    )
    model = Model(
        id=2,
        name="destination",
        cluster_id=3,
        owner_principal_id=10,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
    )
    instance = ModelInstance(
        id=4,
        name="destination-1",
        model_name=model.name,
        model_id=model.id,
        state=ModelInstanceStateEnum.RUNNING,
        worker_id=5,
        cluster_id=3,
        owner_principal_id=10,
    )
    monkeypatch.setattr(Model, "all_by_fields", AsyncMock(return_value=[model]))
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance, "all_by_fields", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        route, "get_benchmark_snapshot", AsyncMock(return_value=BenchmarkSnapshot())
    )
    monkeypatch.setattr(Benchmark, "one_by_field", AsyncMock(return_value=None))

    def save(session, row, *, auto_commit):
        assert not auto_commit
        row.id = 9
        row.created_at = row.updated_at = datetime.now(timezone.utc)
        return row

    monkeypatch.setattr(Benchmark, "create", AsyncMock(side_effect=save))
    with TestClient(app) as api:
        yield api


def _source(**overrides):
    data = dict(
        id=1,
        name="original",
        worker_id=11,
        model_id=12,
        cluster_id=13,
        owner_principal_id=10,
        model_name="old",
        model_instance_name="old-1",
        run_id="old-run",
        state=BenchmarkStateEnum.COMPLETED,
        progress=100,
        gpu_summary="gpu",
        peak_rate=12,
        request_total=42,
        snapshot=BenchmarkSnapshot(gateway_url="https://old.example"),
        dataset_name="Random",
        dataset_input_tokens=128,
        dataset_output_tokens=64,
        dataset_seed=42,
        dataset_seed_increment=False,
        stages=[{"rate": 2, "max_requests": 10}],
        slo_p95_ttft_ms=100,
        env={"API_KEY": "secret", "INDEX": "https://user:pass@example.com", "A": "B"},
    )
    return Benchmark(**{**data, **overrides})


def test_round_trip_retargets_and_preserves_seed_policy(client, monkeypatch, session):
    rows = [
        _source(dataset_seed_random=False),
        _source(id=2, name="random", dataset_seed_random=True),
    ]
    monkeypatch.setattr(Benchmark, "all_by_fields", AsyncMock(return_value=rows))
    monkeypatch.setattr(route, "generate_dataset_seed", Mock(return_value=123))
    monkeypatch.setattr(route, "enroll_archive", Mock())

    response = client.post("/benchmarks/export-config", json=[1, 2])
    assert response.status_code == 200
    configs = response.json()
    assert len(configs) == 2
    assert configs[0]["source"] == {"model_name": "old", "model_instance_name": "old-1"}
    assert configs[0]["env"] == {"INDEX": "https://***@example.com", "A": "B"}
    assert "secret" not in response.text and "user:pass" not in response.text
    assert rows[0].env["API_KEY"] == "secret"
    assert (
        not {
            "id",
            "run_id",
            "cluster_id",
            "worker_id",
            "model_id",
            "owner_principal_id",
            "state",
            "progress",
            "gpu_summary",
            "peak_rate",
            "request_total",
            "snapshot",
            "stage_results",
        }
        & configs[0].keys()
    )
    conditions = Benchmark.all_by_fields.await_args.kwargs["extra_conditions"]
    assert any(
        condition.left.key == "owner_principal_id" and condition.right.value == 10
        for condition in conditions
    )

    assert client.post("/benchmarks/import-config", json=configs).status_code == 422
    for config in configs:
        config["target"] = {"model_name": "destination"}
    response = client.post("/benchmarks/import-config", json=configs)
    assert response.status_code == 200, response.text
    pinned, random = response.json()
    assert (pinned["dataset_seed"], pinned["dataset_seed_random"]) == (42, False)
    assert (random["dataset_seed"], random["dataset_seed_random"]) == (123, True)
    route.generate_dataset_seed.assert_called_once_with()
    assert pinned["dataset_seed_increment"] is False
    assert pinned["stages"] == rows[0].stages
    assert pinned["slo_p95_ttft_ms"] == 100
    assert pinned["model_name"] == "destination"
    assert pinned["model_instance_name"] == "destination-1"
    assert (pinned["model_id"], pinned["worker_id"], pinned["cluster_id"]) == (2, 5, 3)
    assert pinned["owner_principal_id"] == 10
    assert pinned["state"] == "pending"
    assert len({pinned["run_id"], random["run_id"], "old-run"}) == 3
    assert route.enroll_archive.call_count == 2
    session.commit.assert_awaited_once()


def _config(**overrides):
    return {
        "name": "copy",
        "dataset_name": "Random",
        "dataset_input_tokens": 16,
        "dataset_output_tokens": 32,
        "target": {"model_name": "destination"},
        **overrides,
    }


@pytest.mark.parametrize("env", [None, {}, {"API_KEY": "secret"}])
def test_export_omits_empty_env(client, monkeypatch, env):
    monkeypatch.setattr(
        Benchmark, "all_by_fields", AsyncMock(return_value=[_source(env=env)])
    )
    response = client.post("/benchmarks/export-config", json=[1])
    assert response.status_code == 200
    assert "env" not in response.json()[0]


def test_export_defaults_null_target_mode_to_instance(client, monkeypatch):
    row = _source(target_mode=None)
    monkeypatch.setattr(Benchmark, "all_by_fields", AsyncMock(return_value=[row]))
    response = client.post("/benchmarks/export-config", json=[1])
    assert response.status_code == 200
    assert response.json()[0]["target_mode"] == "model_instance"
    assert row.target_mode is None


def test_only_full_export_loads_raw_metrics(client, session):
    row = _source(raw_metrics={"requests": [1, 2]})
    session.exec.return_value = Mock()
    session.exec.return_value.all.return_value = [row]

    config = client.post("/benchmarks/export-config", json=[1])
    assert config.status_code == 200
    assert "benchmarks.raw_metrics" not in str(session.exec.await_args.args[0])
    assert "raw_metrics" not in config.json()[0]

    full = client.post("/benchmarks/export", json=[1])
    assert full.status_code == 200
    assert "benchmarks.raw_metrics" in str(session.exec.await_args.args[0])
    assert yaml.safe_load(full.text)["benchmarks"][0]["raw_metrics"] == row.raw_metrics


@pytest.mark.parametrize(
    "target, expected_route",
    [
        ({"model_id": 2, "route_name": "new-route"}, "new-route"),
        ({"model_id": 2}, "default-route"),
    ],
)
def test_route_reference_is_display_only(
    client, monkeypatch, session, target, expected_route
):
    row = _source(
        target_mode=route.BenchmarkTargetModeEnum.ROUTE,
        snapshot=BenchmarkSnapshot(route_name="old-route"),
    )
    monkeypatch.setattr(Benchmark, "all_by_fields", AsyncMock(return_value=[row]))
    monkeypatch.setattr(
        route, "_resolve_named_route", AsyncMock(return_value="new-route")
    )
    monkeypatch.setattr(
        route, "_resolve_route_name", AsyncMock(return_value="default-route")
    )
    monkeypatch.setattr(
        route,
        "_resolve_benchmark_gateway_url",
        AsyncMock(return_value="https://new.example"),
    )
    (config,) = client.post("/benchmarks/export-config", json=[1]).json()
    assert config["source"]["route_name"] == "old-route"
    config["target"] = target
    response = client.post("/benchmarks/import-config", json=config)
    assert response.status_code == 200
    Model.one_by_id.assert_awaited_once_with(session, 2)
    model = Model.one_by_id.return_value
    if "route_name" in target:
        route._resolve_named_route.assert_awaited_once_with(session, model, "new-route")
        route._resolve_route_name.assert_not_awaited()
    else:
        route._resolve_route_name.assert_awaited_once_with(session, model)
        route._resolve_named_route.assert_not_awaited()
    assert (
        route.get_benchmark_snapshot.await_args.kwargs["route_name"] == expected_route
    )


def test_explicit_seed_without_provenance_is_pinned(client):
    response = client.post("/benchmarks/import-config", json=_config(dataset_seed=42))
    assert response.status_code == 200
    assert response.json()[0]["dataset_seed"] == 42
    assert response.json()[0]["dataset_seed_random"] is False


@pytest.mark.parametrize(
    "fields, status",
    [
        ({"target": {}}, 400),
        ({"model_id": 1}, 422),
        ({"cluster_id": 1}, 422),
        ({"worker_id": 1}, 422),
        ({"state": "completed"}, 422),
        ({"snapshot": {}}, 422),
        ({"target": {"owner_principal_id": 7}}, 422),
        ({"load_type": "other"}, 422),
        ({"env": {"GPUSTACK_TOKEN": "secret"}}, 422),
        ({"auto_tune": True, "stages": [{"rate": 1}]}, 400),
        ({"dataset_seed": -1, "dataset_seed_random": False}, 400),
    ],
)
def test_rejects_invalid_config_before_writing(client, session, fields, status):
    response = client.post(
        "/benchmarks/import-config", json=[_config(), _config(name="second", **fields)]
    )
    assert response.status_code == status
    Benchmark.create.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.parametrize("count", [0, 21])
def test_batch_limits(client, count):
    assert (
        client.post("/benchmarks/export-config", json=list(range(count))).status_code
        == 400
    )
    assert (
        client.post("/benchmarks/import-config", json=[_config()] * count).status_code
        == 400
    )
    Benchmark.create.assert_not_awaited()


@pytest.mark.parametrize(
    "target, lookup_setup, expected_message",
    [
        (
            {"model_id": 6},
            lambda: setattr(Model.one_by_id, "return_value", None),
            "Model 6 not found",
        ),
        (
            {"model_id": 6},
            lambda: setattr(
                Model.one_by_id,
                "return_value",
                Model(id=6, name="other-org-model", owner_principal_id=11),
            ),
            "Model 6 not found",
        ),
        (
            {"model_name": "destination"},
            lambda: setattr(Model.all_by_fields, "return_value", []),
            "Model 'destination' not found",
        ),
        (
            {"model_name": "destination"},
            lambda: setattr(
                Model.all_by_fields,
                "return_value",
                [Model(id=6, name="destination", owner_principal_id=11)],
            ),
            "Model 'destination' not found",
        ),
        (
            {"model_instance_name": "other-1"},
            lambda: setattr(ModelInstance.all_by_fields, "return_value", []),
            "Model instance 'other-1' not found",
        ),
        (
            {"model_instance_name": "other-1"},
            lambda: setattr(
                ModelInstance.all_by_fields,
                "return_value",
                [
                    ModelInstance(
                        id=8,
                        name="other-1",
                        model_id=6,
                        model_name="other-org-model",
                        owner_principal_id=11,
                    )
                ],
            ),
            "Model instance 'other-1' not found",
        ),
    ],
)
def test_missing_and_hidden_destination_return_identical_errors(
    client, target, lookup_setup, expected_message
):
    lookup_setup()
    response = client.post("/benchmarks/import-config", json=_config(target=target))
    assert response.status_code == 400
    assert response.json()["message"] == expected_message
    assert "other-org-model" not in response.text
    Benchmark.create.assert_not_awaited()


def test_create_benchmark_hides_other_org_models_with_identical_error(client):
    Model.one_by_id.return_value = None
    missing = client.post(
        "/benchmarks",
        json={
            "name": "probe-missing",
            "model_id": 9999,
            "model_instance_name": "",
        },
    )
    Model.one_by_id.return_value = Model(
        id=9999, name="secret-org-model", owner_principal_id=11
    )
    hidden = client.post(
        "/benchmarks",
        json={
            "name": "probe-hidden",
            "model_id": 9999,
            "model_instance_name": "",
        },
    )
    assert missing.status_code == hidden.status_code == 400
    assert (
        missing.json()["message"] == hidden.json()["message"] == "Model 9999 not found"
    )
    assert "secret-org-model" not in hidden.text
    Benchmark.create.assert_not_awaited()


def test_hidden_target_rejected_before_name_conflict_check(client):
    Model.one_by_id.return_value = Model(
        id=6, name="secret-org-model", owner_principal_id=11
    )
    Benchmark.one_by_field.return_value = _source(name="taken", owner_principal_id=11)
    response = client.post(
        "/benchmarks",
        json={
            "name": "taken",
            "model_id": 6,
            "model_instance_name": "",
        },
    )
    assert response.status_code == 400
    assert response.json()["message"] == "Model 6 not found"
    Benchmark.one_by_field.assert_not_awaited()
    Benchmark.create.assert_not_awaited()


@pytest.mark.parametrize("name", ["Bench", "bench"])
def test_duplicate_batch_names_rejected_before_writing(client, session, name):
    response = client.post(
        "/benchmarks/import-config", json=[_config(name="Bench"), _config(name=name)]
    )
    assert response.status_code == 409
    assert (
        response.json()["message"]
        == f"Duplicate benchmark name '{name}' in this batch."
    )
    Benchmark.create.assert_not_awaited()
    session.commit.assert_not_awaited()


def test_existing_name_rejected_before_writing(client):
    Benchmark.one_by_field.return_value = _source(name="copy")
    response = client.post("/benchmarks/import-config", json=_config())
    assert response.status_code == 409
    assert response.json()["message"] == "Benchmark with name 'copy' already exists."
    Benchmark.create.assert_not_awaited()


@pytest.mark.parametrize(
    "error, status, message",
    [
        (route.ConflictException(message="Name conflict"), 409, "Name conflict"),
        (RuntimeError("write failed"), 500, "Failed to create benchmark"),
    ],
)
def test_batch_write_failure_rolls_back(client, session, error, status, message):
    Benchmark.create.side_effect = [_source(), error]
    response = client.post(
        "/benchmarks/import-config", json=[_config(), _config(name="second")]
    )
    assert response.status_code == status
    assert response.json()["message"] == message
    assert Benchmark.create.await_count == 2
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.parametrize(
    "driver, key, status",
    [
        ("asyncpg", "ix_benchmarks_name", 409),
        ("asyncpg", "other_key", 500),
        ("asyncmy", "ix_benchmarks_name", 409),
        ("asyncmy", "benchmarks.ix_benchmarks_name", 409),
        ("asyncmy", "other_key", 500),
    ],
)
def test_only_name_conflicts_return_409_on_write(
    client, session, caplog, driver, key, status
):
    if driver == "asyncpg":
        cause = UniqueViolationError()
        cause.constraint_name = key
        original = Exception()
        original.__cause__ = cause
    else:
        original = Exception(1062, f"Duplicate entry 'second' for key '{key}'")
    error = IntegrityError("INSERT INTO benchmarks ...", {"env": "secret"}, original)
    Benchmark.create.side_effect = [_source(), error]

    response = client.post(
        "/benchmarks/import-config", json=[_config(), _config(name="second")]
    )
    assert response.status_code == status
    assert "secret" not in response.text and "secret" not in caplog.text
    assert Benchmark.create.await_count == 2
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


def test_write_failure_logs_traceback_without_sql_parameters(client, caplog):
    error = StatementError(
        "write failed", "INSERT INTO benchmarks ...", {"env": "secret"}, None
    )
    Benchmark.create.side_effect = error
    response = client.post("/benchmarks/import-config", json=_config())
    assert response.status_code == 500
    assert "write failed" not in response.text
    assert any(
        record.exc_info and record.exc_info[1] is error for record in caplog.records
    )
    assert "secret" not in caplog.text


@pytest.mark.parametrize(
    "driver, key, status, message",
    [
        (
            "asyncpg",
            "ix_benchmarks_name",
            409,
            "Benchmark with name 'taken' already exists.",
        ),
        ("asyncpg", "other_key", 500, "Failed to update benchmark"),
        (
            "asyncmy",
            "ix_benchmarks_name",
            409,
            "Benchmark with name 'taken' already exists.",
        ),
        (
            "asyncmy",
            "benchmarks.ix_benchmarks_name",
            409,
            "Benchmark with name 'taken' already exists.",
        ),
        ("asyncmy", "other_key", 500, "Failed to update benchmark"),
    ],
)
def test_update_benchmark_maps_name_conflict_to_409_and_hides_db_errors(
    client, monkeypatch, session, caplog, driver, key, status, message
):
    client.app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user=None,
        is_platform_admin=False,
        current_principal_id=10,
        org_role=OrgRole.OWNER,
    )
    if driver == "asyncpg":
        cause = UniqueViolationError()
        cause.constraint_name = key
        original = Exception()
        original.__cause__ = cause
    else:
        original = Exception(1062, f"Duplicate entry 'taken' for key '{key}'")
    error = IntegrityError("UPDATE benchmarks ...", {"env": "secret"}, original)
    row = _source(id=1, name="original", owner_principal_id=10)
    monkeypatch.setattr(Benchmark, "one_by_id", AsyncMock(return_value=row))
    monkeypatch.setattr(Benchmark, "update", AsyncMock(side_effect=error))

    response = client.put("/benchmarks/1", json={"name": "taken"})
    assert response.status_code == status
    assert response.json()["message"] == message
    assert "UPDATE benchmarks" not in response.text
    assert "secret" not in response.text and "secret" not in caplog.text
    session.rollback.assert_awaited_once()


def test_update_benchmark_hides_generic_error_and_rolls_back(
    client, monkeypatch, session, caplog
):
    client.app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user=None,
        is_platform_admin=False,
        current_principal_id=10,
        org_role=OrgRole.OWNER,
    )
    error = StatementError(
        "db exploded", "UPDATE benchmarks ...", {"env": "secret"}, None
    )
    row = _source(id=1, name="original", owner_principal_id=10)
    monkeypatch.setattr(Benchmark, "one_by_id", AsyncMock(return_value=row))
    monkeypatch.setattr(Benchmark, "update", AsyncMock(side_effect=error))

    response = client.put("/benchmarks/1", json={"name": "renamed"})
    assert response.status_code == 500
    assert response.json()["message"] == "Failed to update benchmark"
    assert "db exploded" not in response.text
    assert "secret" not in caplog.text
    assert any(
        record.exc_info and record.exc_info[1] is error for record in caplog.records
    )
    session.rollback.assert_awaited_once()
