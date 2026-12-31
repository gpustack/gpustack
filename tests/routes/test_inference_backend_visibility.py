"""Global backends are shared; organization overrides stay within read scope."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import yaml
from sqlalchemy.orm.evaluator import _EvaluatorCompiler

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.mixins import active_record
from gpustack.routes import inference_backend as route
from gpustack.schemas.common import ListParams
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum, BackendSourceEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.server.bus import Event, EventType
from gpustack.server.db import get_session

SCOPES = [
    "org-a",
    "org-b",
    "cluster",
    "cluster-no-owner",
    "admin",
    "admin-org",
    "server",
]
BACKEND_PATH = "/v2/inference-backends"


def _context(scope):
    return TenantContext(
        user=SimpleNamespace(
            kind=(
                PrincipalType.SYSTEM
                if scope.startswith("cluster") or scope == "server"
                else PrincipalType.USER
            )
        ),
        is_platform_admin=scope.startswith("admin"),
        current_principal_id=(
            10 if scope in ("org-a", "admin-org") else 20 if scope == "org-b" else None
        ),
        org_role=None,
        scoped_cluster_id=1 if scope.startswith("cluster") else None,
        scoped_cluster_owner_id=10 if scope == "cluster" else None,
    )


def _visible_ids(scope):
    if scope in ("admin", "server"):
        return [1, 2, 3]
    if scope == "cluster-no-owner":
        return [1]
    return [1, 3] if scope == "org-b" else [1, 2]


@pytest.fixture
def backends(monkeypatch):
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        InferenceBackend(
            id=row_id,
            backend_name=name,
            owner_principal_id=owner,
            backend_source=BackendSourceEnum.CUSTOM,
            default_run_command=f"run-{name}",
            created_at=timestamp,
            updated_at=timestamp,
        )
        for row_id, name, owner in (
            (1, "global-custom", None),
            (2, "org-a-custom", 10),
            (3, "org-b-custom", 20),
        )
    ]
    session = AsyncMock()

    @asynccontextmanager
    async def open_session():
        yield session

    async def filtered_rows(session, fields, extra_conditions):
        matches = _EvaluatorCompiler(InferenceBackend).process(*extra_conditions)
        return [row for row in rows if matches(row) is True]

    async def by_fields(session, fields):
        return next(
            (
                row
                for row in rows
                if all(getattr(row, k) == v for k, v in fields.items())
            ),
            None,
        )

    monkeypatch.setattr(route, "async_session", open_session)
    monkeypatch.setattr(route.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(route.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(route.RunnerOverrideEntry, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(InferenceBackend, "all", AsyncMock(return_value=rows))
    monkeypatch.setattr(
        InferenceBackend, "all_by_fields", AsyncMock(side_effect=filtered_rows)
    )
    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(side_effect=by_fields)
    )
    monkeypatch.setattr(
        InferenceBackend,
        "one_by_id",
        AsyncMock(side_effect=lambda session, id: rows[id - 1]),
    )
    app = FastAPI()
    register_handlers(app)
    app.include_router(route.router, prefix=BACKEND_PATH)
    app.dependency_overrides[get_session] = lambda: session
    return SimpleNamespace(app=app, rows=rows)


@pytest.mark.parametrize("from_yaml", [False, True])
def test_backend_family_crud_round_trip(backends, monkeypatch, from_yaml):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")

    async def create(session, row):
        row.id = len(backends.rows) + 1
        row.created_at = row.updated_at = backends.rows[0].created_at
        backends.rows.append(row)
        return row

    async def update(row, session, values):
        for field, value in values.items():
            setattr(row, field, value)

    monkeypatch.setattr(InferenceBackend, "create", create)
    monkeypatch.setattr(InferenceBackend, "update", update)
    name = "vendor-custom"
    backend = {
        "backend_name": name,
        "backend_family": "vLLM",
        "backend_source": "custom",
        "version_configs": {"nightly": {"image_name": "vendor:nightly"}},
    }

    def payload(data):
        return {"content": yaml.safe_dump(data)} if from_yaml else data

    suffix = "/from-yaml" if from_yaml else ""
    with TestClient(backends.app) as client:
        created = client.post(BACKEND_PATH + suffix, json=payload(backend))
        assert created.status_code == 200
        assert created.json()["backend_family"] == "vLLM"
        assert backends.rows[-1].backend_family is BackendEnum.VLLM
        backend_id = created.json()["id"]

        detail = client.get(f"{BACKEND_PATH}/{backend_id}").json()
        assert detail["backend_name"] == name
        assert detail["backend_family"] == "vLLM"
        assert detail["backend_source"] == "custom"
        assert detail["version_configs"]["nightly"]["image_name"] == "vendor:nightly"

        # The detail response can be exported to YAML and submitted for editing.
        edit = detail.copy()
        exported = client.put(
            f"{BACKEND_PATH}/{backend_id}{suffix}", json=payload(edit)
        )
        assert exported.status_code == 200
        assert exported.json()["backend_family"] == "vLLM"
        edit["backend_family"] = "SGLang"
        changed = client.put(f"{BACKEND_PATH}/{backend_id}{suffix}", json=payload(edit))
        assert changed.status_code == 200
        assert changed.json()["backend_family"] == "SGLang"
        assert backends.rows[-1].backend_family is BackendEnum.SGLANG

        omitted = client.put(
            f"{BACKEND_PATH}/{backend_id}{suffix}",
            json=payload({k: v for k, v in edit.items() if k != "backend_family"}),
        )
        assert omitted.json()["backend_family"] == "SGLang"

        cleared = client.put(
            f"{BACKEND_PATH}/{backend_id}{suffix}",
            json=payload({**edit, "backend_family": None}),
        )
        assert cleared.status_code == 200
        assert cleared.json()["backend_family"] is None


@pytest.mark.parametrize("family", ["Custom", "MindIE", "VoxBox", "vllm", "other"])
@pytest.mark.parametrize("from_yaml", [False, True])
def test_backend_family_rejects_unsupported_values(
    backends, monkeypatch, family, from_yaml
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    create = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    data = {"backend_name": "vendor-custom", "backend_family": family}
    with TestClient(backends.app) as client:
        if from_yaml:
            response = client.post(
                BACKEND_PATH + "/from-yaml", json={"content": yaml.safe_dump(data)}
            )
        else:
            response = client.post(BACKEND_PATH, json=data)
    assert response.status_code in (400, 422)
    assert "backend_family" in response.text
    create.assert_not_awaited()


@pytest.mark.parametrize("from_yaml", [False, True])
def test_builtin_backend_cannot_be_reassigned(backends, monkeypatch, from_yaml):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    backends.rows[0].backend_name = "vLLM"
    backends.rows[0].is_built_in = True
    backends.rows[0].backend_source = BackendSourceEnum.BUILT_IN
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "update", update)
    data = {"backend_name": "vLLM", "backend_family": "SGLang"}
    with TestClient(backends.app) as client:
        if from_yaml:
            response = client.put(
                BACKEND_PATH + "/1/from-yaml", json={"content": yaml.safe_dump(data)}
            )
        else:
            response = client.put(BACKEND_PATH + "/1", json=data)
    assert response.status_code == (400 if from_yaml else 422)
    assert "backend_family cannot be set on a built-in backend" in response.text
    update.assert_not_awaited()


@pytest.mark.parametrize("path", ["", "/list"])
@pytest.mark.parametrize(
    "scope,expected", [("org-a", "vLLM"), ("org-b", "SGLang"), ("admin", "vLLM")]
)
def test_backend_lists_use_effective_family(backends, path, scope, expected):
    for backend in backends.rows:
        backend.backend_name = "shared-custom"
    backends.rows[0].backend_family = BackendEnum.VLLM
    backends.rows[1].backend_family = None
    backends.rows[2].backend_family = BackendEnum.SGLANG
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    with TestClient(backends.app) as client:
        response = client.get(BACKEND_PATH + path)
    assert response.status_code == 200
    items = [
        item
        for item in response.json()["items"]
        if item["backend_name"] == "shared-custom"
    ]
    if scope == "admin" and not path:
        assert {item["id"]: item["backend_family"] for item in items} == {
            1: "vLLM",
            2: None,
            3: "SGLang",
        }
    else:
        assert [item["backend_family"] for item in items] == [expected]

    assert backends.rows[1].backend_family is None


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("path", ["", "/all", "/list"])
def test_backend_lists_preserve_global_and_org_visibility(backends, scope, path):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    with TestClient(backends.app) as client:
        response = client.get(f"/v2/inference-backends{path}")
    assert response.status_code == 200
    items = response.json() if path == "/all" else response.json()["items"]
    expected_ids = (
        [1] if path == "/list" and scope in ("admin", "server") else _visible_ids(scope)
    )
    expected_names = {backends.rows[i - 1].backend_name for i in expected_ids}
    if path == "/list":
        expected_names.add(BackendEnum.CUSTOM.value)
    assert {item["backend_name"] for item in items} == expected_names


@pytest.mark.parametrize("scope", ["admin", "org-a"])
@pytest.mark.parametrize("path", ["", "/all"])
def test_backend_lists_keep_legacy_and_configured_rows(
    backends, read_backend_version_configs, scope, path
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    backends.rows[0].version_configs = read_backend_version_configs("null")
    backends.rows[1].version_configs = read_backend_version_configs(
        '{"v1-custom": {"image_name": "engine:1"}}'
    )
    with TestClient(backends.app) as client:
        response = client.get(f"{BACKEND_PATH}{path}")
    assert response.status_code == 200
    items = response.json() if path == "/all" else response.json()["items"]
    configs = {item["id"]: item["version_configs"] for item in items}
    assert set(configs) == set(_visible_ids(scope))
    assert configs[1] == {}
    assert configs[2]["v1-custom"]["image_name"] == "engine:1"


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("row_id", [1, 2, 3])
def test_backend_detail_matches_list_visibility(backends, scope, row_id):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    with TestClient(backends.app) as client:
        response = client.get(f"/v2/inference-backends/{row_id}")
    if row_id in _visible_ids(scope):
        assert response.status_code == 200
        assert (
            response.json()["default_run_command"]
            == backends.rows[row_id - 1].default_run_command
        )
    else:
        assert response.status_code == 404
        assert "run-org" not in response.text


def test_backend_detail_returns_not_found_when_missing(backends, monkeypatch):
    monkeypatch.setattr(InferenceBackend, "one_by_id", AsyncMock(return_value=None))
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends/999")
    assert response.status_code == 404


@pytest.mark.parametrize("per_page", [0, -1])
def test_backend_list_treats_page_size_below_one_as_unpaginated(backends, per_page):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends", params={"perPage": per_page})
    assert response.status_code == 200
    body = response.json()
    assert {item["backend_name"] for item in body["items"]} == {
        row.backend_name for row in backends.rows
    }
    assert body["pagination"]["totalPage"] == 1


@pytest.mark.parametrize("per_page", [0, -1])
def test_backend_list_with_no_results_has_no_pages(backends, per_page):
    backends.rows.clear()
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends", params={"perPage": per_page})
    assert response.status_code == 200
    body = response.json()
    assert body["items"] == []
    assert body["pagination"] == {
        "page": 1,
        "perPage": per_page,
        "total": 0,
        "totalPage": 0,
    }


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("has_override", [False, True])
def test_backend_name_prefers_own_override_then_global(backends, scope, has_override):
    backends.rows[0].backend_name = "shared-custom"
    for row in backends.rows[1:]:
        if has_override:
            row.backend_name = "shared-custom"
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends/backend_name/shared-custom")
    assert response.status_code == 200
    expected_id = 1
    if has_override and scope in ("org-a", "cluster", "admin-org"):
        expected_id = 2
    elif has_override and scope == "org-b":
        expected_id = 3
    assert response.json()["id"] == expected_id


@pytest.mark.parametrize("scope", ["org-a", "cluster", "admin-org", "cluster-no-owner"])
def test_backend_name_does_not_resolve_another_org(backends, scope):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends/backend_name/org-b-custom")
    assert response.status_code == 400
    assert "run-org-b" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", SCOPES)
async def test_backend_watch_scopes_replay_and_live_events(
    backends, monkeypatch, scope
):
    cached_all = AsyncMock(return_value=backends.rows)
    backends.rows[1].backend_family = BackendEnum.SGLANG
    monkeypatch.setattr(InferenceBackend, "cached_all", cached_all)
    events = [
        Event(type=kind, data=row)
        for kind in (EventType.CREATED, EventType.UPDATED, EventType.DELETED)
        for row in backends.rows
    ]
    events.append(Event(type=EventType.HEARTBEAT, data=None))
    subscriber = SimpleNamespace(
        receive=AsyncMock(side_effect=[*events, asyncio.CancelledError()])
    )
    bus = MagicMock()
    bus.subscribe.return_value = subscriber
    monkeypatch.setattr(active_record, "event_bus", bus)
    response = await route.get_inference_backends(
        ctx=_context(scope), params=ListParams(watch=True)
    )
    frames = []
    with pytest.raises(asyncio.CancelledError):
        async for frame in response.body_iterator:
            frames.append(frame)
    assert frames[-1] == "\n\n"
    payloads = [json.loads(frame) for frame in frames[:-1]]
    assert [(event["type"], event["data"]["id"]) for event in payloads] == [
        (kind.value, row_id)
        for kind in (
            EventType.CREATED,
            EventType.CREATED,
            EventType.UPDATED,
            EventType.DELETED,
        )
        for row_id in _visible_ids(scope)
    ]
    for event in payloads:
        expected_family = "SGLang" if event["data"]["id"] == 2 else None
        assert event["data"]["backend_family"] == expected_family
    cached_all.assert_awaited_once()
    bus.unsubscribe.assert_called_once_with("inferencebackend", subscriber)


@pytest.mark.parametrize("scope", ["org-a", "cluster", "admin-org", "cluster-no-owner"])
def test_backend_events_without_ownership_are_not_treated_as_global(scope):
    assert not route._is_backend_visible(_context(scope), SimpleNamespace(id=99))


@pytest.mark.parametrize("cluster_id", [None, 0, -1, -(2**31) - 1])
def test_backend_list_scopes_worker_reads_without_a_cluster(
    backends, monkeypatch, cluster_id
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("org-a")
    fetch = AsyncMock()
    monkeypatch.setattr(route.Cluster, "one_by_id", fetch)
    workers = AsyncMock(return_value=[])
    monkeypatch.setattr(route.Worker, "all_by_fields", workers)
    params = {} if cluster_id is None else {"cluster_id": cluster_id}
    with TestClient(backends.app) as client:
        response = client.get("/v2/inference-backends/list", params=params)

    assert response.status_code == 200
    fetch.assert_not_awaited()
    assert workers.await_args.args[1] == {"deleted_at": None}
    matches = _EvaluatorCompiler(route.Worker).process(
        *workers.await_args.kwargs["extra_conditions"]
    )
    assert matches(route.Worker(owner_principal_id=10)) is True
    assert matches(route.Worker(owner_principal_id=20)) is False


@pytest.mark.parametrize(
    "cluster_id,status",
    [(1, 200), (2, 404), (3, 404), (2**31 - 1, 200), (2**31, 422), (10**20, 422)],
)
def test_backend_list_checks_cluster_visibility_before_reading_workers(
    backends, monkeypatch, cluster_id, status
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("org-a")
    max_cluster_id = 2**31 - 1
    clusters = {
        1: SimpleNamespace(id=1, owner_principal_id=10, deleted_at=None),
        2: SimpleNamespace(id=2, owner_principal_id=20, deleted_at=None),
        3: SimpleNamespace(
            id=3, owner_principal_id=10, deleted_at=datetime.now(timezone.utc)
        ),
        max_cluster_id: SimpleNamespace(
            id=max_cluster_id, owner_principal_id=10, deleted_at=None
        ),
    }
    fetch = AsyncMock(side_effect=lambda session, id: clusters[id])
    workers = AsyncMock(return_value=[])
    monkeypatch.setattr(route.Cluster, "one_by_id", fetch)
    monkeypatch.setattr(route.Worker, "all_by_fields", workers)

    with TestClient(backends.app) as client:
        response = client.get(
            "/v2/inference-backends/list", params={"cluster_id": cluster_id}
        )
    assert response.status_code == status
    if status == 200:
        assert workers.await_args.args[1] == {
            "deleted_at": None,
            "cluster_id": cluster_id,
        }
    elif status == 404:
        assert response.json()["message"] == "Cluster not found"
        workers.assert_not_awaited()
    else:
        fetch.assert_not_awaited()
        workers.assert_not_awaited()


@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize(
    ("version_configs", "expected_field", "omitted_value"),
    [
        ({"v1-custom": None}, "v1-custom", None),
        ({"v1-custom": "secret-bad-entry"}, "v1-custom", "secret-bad-entry"),
        ({"v1-custom": []}, "v1-custom", None),
        (
            {"v1-custom": {"image_name": ["secret-bad-image"]}},
            "image_name",
            "secret-bad-image",
        ),
        ({"v1-custom": {"env": {"PORT": 8080}}}, "PORT", "8080"),
        ({1: {"image_name": "engine:1"}}, "version_configs", None),
        ("secret-bad-root", "version_configs", "secret-bad-root"),
        ([], "version_configs", None),
    ],
    ids=[
        "entry-null",
        "entry-string",
        "entry-list",
        "entry-field-wrong-type",
        "entry-env-int-value",
        "numeric-version-key",
        "root-string",
        "root-list",
    ],
)
def test_from_yaml_rejects_invalid_version_configs_with_400(
    backends, monkeypatch, method, version_configs, expected_field, omitted_value
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    create = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    monkeypatch.setattr(InferenceBackend, "update", update)
    backend_name = "qa-yaml-custom" if method == "POST" else "global-custom"
    data = {
        "backend_name": backend_name,
        "backend_family": "vLLM",
        "default_entrypoint": "vllm",
        "default_run_command": "serve {{model_path}}",
        "version_configs": version_configs,
    }
    path = BACKEND_PATH + ("/from-yaml" if method == "POST" else "/1/from-yaml")
    with TestClient(backends.app) as client:
        response = client.request(method, path, json={"content": yaml.safe_dump(data)})
    assert response.status_code == 400, response.text
    assert expected_field in response.text
    assert "version_configs" in response.text
    if omitted_value is not None:
        assert omitted_value not in response.text
    create.assert_not_awaited()
    update.assert_not_awaited()


@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("content", ["- a\n- b\n", "just-a-string"])
def test_from_yaml_rejects_non_mapping_root_with_400(
    backends, monkeypatch, method, content
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    create = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    monkeypatch.setattr(InferenceBackend, "update", update)
    path = BACKEND_PATH + ("/from-yaml" if method == "POST" else "/1/from-yaml")
    with TestClient(backends.app) as client:
        response = client.request(method, path, json={"content": content})
    assert response.status_code == 400, response.text
    assert "mapping" in response.text
    create.assert_not_awaited()
    update.assert_not_awaited()


@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("content", [123, ["a"], {"a": 1}, True, False, 0, [], {}])
def test_from_yaml_rejects_non_string_content_with_400(
    backends, monkeypatch, method, content
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")
    create = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    monkeypatch.setattr(InferenceBackend, "update", update)
    path = BACKEND_PATH + ("/from-yaml" if method == "POST" else "/1/from-yaml")
    with TestClient(backends.app) as client:
        response = client.request(method, path, json={"content": content})
    assert response.status_code == 400, response.text
    assert "string" in response.text
    create.assert_not_awaited()
    update.assert_not_awaited()


@pytest.mark.parametrize(
    ("scope", "backend_name", "expected_status"),
    [
        ("admin", "global-custom", 409),
        ("org-a", "org-global-attempt", 422),
    ],
    ids=["duplicate-backend-409", "non-admin-global-422"],
)
def test_from_yaml_preserves_http_exceptions_409_and_422(
    backends, monkeypatch, scope, backend_name, expected_status
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context(scope)
    create = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "create", create)
    data = {
        "backend_name": backend_name,
        "backend_family": "vLLM",
        "default_run_command": "serve {{model_path}}",
    }
    with TestClient(backends.app) as client:
        response = client.post(
            BACKEND_PATH + "/from-yaml", json={"content": yaml.safe_dump(data)}
        )
    assert response.status_code == expected_status, response.text
    create.assert_not_awaited()


@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("version_configs", [None, "omitted"])
def test_from_yaml_accepts_null_or_omitted_version_configs(
    backends, monkeypatch, method, version_configs
):
    backends.app.dependency_overrides[get_tenant_context] = lambda: _context("admin")

    async def create(session, row):
        row.id = len(backends.rows) + 1
        row.created_at = row.updated_at = backends.rows[0].created_at
        backends.rows.append(row)
        return row

    async def update(row, session, values):
        for field, value in values.items():
            setattr(row, field, value)

    monkeypatch.setattr(InferenceBackend, "create", create)
    monkeypatch.setattr(InferenceBackend, "update", update)
    backend_name = "qa-yaml-empty-custom" if method == "POST" else "global-custom"
    data = {
        "backend_name": backend_name,
        "backend_family": "vLLM",
        "default_run_command": "serve {{model_path}}",
    }
    if version_configs != "omitted":
        data["version_configs"] = version_configs
    path = BACKEND_PATH + ("/from-yaml" if method == "POST" else "/1/from-yaml")
    with TestClient(backends.app) as client:
        response = client.request(method, path, json={"content": yaml.safe_dump(data)})
    assert response.status_code == 200, response.text
    assert response.json()["version_configs"] == {}
