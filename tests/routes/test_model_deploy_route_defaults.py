"""Deploy-time routes: policy load-balancing defaults.

A model deployed with replicas > 1 spawns a route whose traffic is
scheduled between the deployment's instances by the gateway — the
auto-created target carries no split weight and the least-load and
session-affinity capabilities are enabled by default. Single-replica
deployments keep the plain weighted shape.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gpustack.routes.models as models_routes
from gpustack.schemas.models import ModelCreate, SourceEnum


class _Recorder:
    def __init__(self):
        self.hook_calls = []

    async def on_route_write(self, action, route, section, session, removed=False):
        self.hook_calls.append((action, section))


def _model_in(
    replicas: int, name: str = "qwen", enable_model_route: bool = True
) -> ModelCreate:
    return ModelCreate(
        name=name,
        replicas=replicas,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="repo/qwen",
        backend="vLLM",
        cluster_id=1,
        enable_model_route=enable_model_route,
    )


async def _run_create(
    monkeypatch, replicas: int, name: str = "qwen", enable_model_route: bool = True
):
    recorders = {"least-load": _Recorder(), "session-affinity": _Recorder()}
    created = {}

    async def fake_model_create(cls, session, source, auto_commit=True):
        from gpustack.schemas.models import Model

        model = Model(**source)
        model.id = 1
        created["model"] = model
        return model

    async def fake_route_create(cls, session, source, auto_commit=True):
        source.id = 3
        created["route"] = source
        return source

    async def fake_target_create(cls, session, source, auto_commit=True):
        # Flush assigns the relationship foreign keys before history validation.
        source.model_id = source.model.id
        source.route_id = source.model_route.id
        cls.model_validate(source.model_dump())
        created["target"] = source
        return source

    def fake_get_plugin(name):
        return recorders[name]

    session = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    ctx = SimpleNamespace(current_principal_id=1)
    monkeypatch.setattr(models_routes, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(models_routes, "validate_model_in", AsyncMock())
    monkeypatch.setattr(models_routes, "validate_shared_kv_cache", AsyncMock())
    monkeypatch.setattr(
        models_routes, "apply_scaling_schedule_baseline", lambda m: None
    )
    monkeypatch.setattr(models_routes, "append_revision", AsyncMock())
    monkeypatch.setattr(models_routes, "revoke_model_access_cache", AsyncMock())
    monkeypatch.setattr(models_routes, "create_lora_model_routes", AsyncMock())
    monkeypatch.setattr(
        models_routes.Model, "one_by_fields", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        models_routes.ModelRoute, "one_by_fields", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(models_routes.Model, "create", classmethod(fake_model_create))
    monkeypatch.setattr(
        models_routes.ModelRoute, "create", classmethod(fake_route_create)
    )
    monkeypatch.setattr(
        models_routes.ModelRouteTarget, "create", classmethod(fake_target_create)
    )
    monkeypatch.setattr("gpustack.routes.plugins.get_route_plugin", fake_get_plugin)

    await models_routes.create_model(
        session=session, ctx=ctx, model_in=_model_in(replicas, name, enable_model_route)
    )
    return created, recorders


@pytest.mark.asyncio
async def test_multi_replica_route_enables_least_load(monkeypatch):
    created, recorders = await _run_create(monkeypatch, replicas=2)

    # no split weight: capability scoring decides between instances
    assert created["target"].weight == 0
    # the least-load capability rides the plugin's own write path
    assert recorders["least-load"].hook_calls == [("create", {"enabled": True})]


@pytest.mark.asyncio
async def test_multi_replica_route_enables_session_affinity(monkeypatch):
    from gpustack.routes.plugins.session_affinity.config import (
        DEFAULT_SESSION_KEYS,
        SessionAffinityConfig,
    )

    _, recorders = await _run_create(monkeypatch, replicas=2)

    assert recorders["session-affinity"].hook_calls == [
        (
            "create",
            {"enabled": True, "sessionKeys": [dict(k) for k in DEFAULT_SESSION_KEYS]},
        )
    ]
    # the default chain parses: header sources first, body source last
    section = recorders["session-affinity"].hook_calls[0][1]
    config = SessionAffinityConfig.model_validate(section)
    assert [k.model_dump(exclude_none=True) for k in config.sessionKeys] == [
        {"header": "session-id"},
        {"header": "x-client-request-id"},
        {"bodyKey": "prompt_cache_key"},
    ]


@pytest.mark.asyncio
async def test_single_replica_route_keeps_weighted_shape(monkeypatch):
    created, recorders = await _run_create(monkeypatch, replicas=1)

    assert created["target"].weight == 100
    # nothing to schedule between instances — no capability default
    assert all(r.hook_calls == [] for r in recorders.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["qwen", "Qwen3-0.6B", "a"])
async def test_letter_prefixed_deployment_name_creates_same_named_route(
    monkeypatch, name
):
    created, _ = await _run_create(monkeypatch, replicas=1, name=name)

    assert created["route"].name == name
    assert created["target"].route_name == name
    assert created["target"].model.name == name


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["31231213", "3-model", "1"])
async def test_numeric_deployment_name_is_allowed_without_auto_route(monkeypatch, name):
    created, recorders = await _run_create(
        monkeypatch, replicas=1, name=name, enable_model_route=False
    )

    assert created["model"].name == name
    assert "route" not in created
    assert "target" not in created
    assert all(r.hook_calls == [] for r in recorders.values())
