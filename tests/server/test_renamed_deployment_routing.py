"""Routing and ai-proxy invariants when a deployment is renamed with live instances."""

import asyncio
import io
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from fastapi import Request
from starlette.datastructures import FormData, Headers, State, UploadFile

from gpustack.gateway import utils as mcp_handler
from gpustack.routes import openai as openai_route
from gpustack.routes.plugins.lb import reconciler as lb_reconciler
from gpustack.schemas.autoscaling import ModelInstanceSleepStatus, SleepPhaseEnum
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget, TargetStateEnum
from gpustack.schemas.models import (
    DistributedServers,
    LoraListEntry,
    ModelInstanceStateEnum,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import controllers
from gpustack.server.bus import Event, EventType
from gpustack.server.replicas import cold_start
from tests.utils.mock import mock_async_session
from tests.utils.model import new_model, new_model_instance

MODEL_ID = 7
CLUSTER_ID = 3


def _cluster() -> Cluster:
    return Cluster(id=CLUSTER_ID, name="cluster-3", registration_token="cluster-token")


def _worker(worker_id: int) -> Worker:
    return Worker(
        id=worker_id,
        name=f"worker-{worker_id}",
        state=WorkerStateEnum.READY,
        hostname=f"host-{worker_id}",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id}",
        cluster_id=CLUSTER_ID,
    )


def _instance(
    instance_id: int,
    model_name,
    *,
    state: ModelInstanceStateEnum = ModelInstanceStateEnum.RUNNING,
    worker_id: int = 1,
    mounted_loras=None,
    deleted_at=None,
):
    inst = new_model_instance(
        instance_id,
        f"instance-{instance_id}",
        MODEL_ID,
        worker_id=worker_id,
        state=state,
    )
    inst.model_name = model_name
    inst.worker_ip = f"10.0.0.{worker_id}"
    inst.port = 8000 + instance_id
    inst.mounted_loras = mounted_loras
    inst.deleted_at = deleted_at
    return inst


def _model(name: str = "new-name", lora_list=None):
    model = new_model(MODEL_ID, name, huggingface_repo_id="repo/base")
    model.cluster_id = CLUSTER_ID
    model.lora_list = lora_list
    return model


def _target(
    target_id: int = 1,
    route_id: int = 10,
    overridden_model_name=None,
    weight: int = 1,
):
    return ModelRouteTarget(
        id=target_id,
        route_id=route_id,
        name=f"t-{target_id}",
        route_name="route-a",
        model_id=MODEL_ID,
        overridden_model_name=overridden_model_name,
        weight=weight,
        state=TargetStateEnum.ACTIVE,
    )


class _Cfg:
    gateway_namespace = "higress-system"


async def _run_ai_proxy_sync(
    model,
    instances,
    targets=None,
    *,
    cluster_registry=None,
    synced_cache=None,
):
    captured = {}

    async def fake_ensure(api, name, namespace, spec_diff, extra_labels=None):
        captured["kwargs"] = dict(spec_diff.keywords)

    ensure_mock = AsyncMock(side_effect=fake_ensure)
    inst_mock = AsyncMock(return_value=instances)
    worker_ids = sorted(
        {inst.worker_id for inst in instances if inst.worker_id is not None}
    )
    workers = [_worker(worker_id) for worker_id in worker_ids]

    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(return_value=targets if targets is not None else [_target()]),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            inst_mock,
        ),
        patch(
            "gpustack.server.controllers.get_cluster_registry",
            AsyncMock(return_value=cluster_registry),
        ),
        patch(
            "gpustack.server.controllers.Worker.all_by_fields",
            AsyncMock(return_value=workers),
        ),
        patch(
            "gpustack.server.controllers.Cluster.one_by_id",
            AsyncMock(return_value=_cluster()),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_wasm_plugin",
            ensure_mock,
        ),
    ):
        await controllers.sync_model_ai_proxy(
            cfg=_Cfg(),
            session=object(),
            extensions_api=object(),
            model_id=model.id,
            synced_cache=synced_cache,
        )
    provider = (
        captured["kwargs"]["expected_providers"][0] if "kwargs" in captured else None
    )
    return provider, ensure_mock, inst_mock


@pytest.mark.asyncio
async def test_calculate_model_destinations_uses_instance_model_name_after_rename(
    monkeypatch,
):
    model = _model("new-name")
    old_inst = _instance(1, "old-name", worker_id=1)
    new_inst = _instance(2, "new-name", worker_id=2)
    empty_inst = _instance(3, "", worker_id=3)
    workers = [_worker(1), _worker(2), _worker(3)]

    monkeypatch.setattr(
        controllers, "get_cluster_registry", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        controllers.Worker, "all_by_fields", AsyncMock(return_value=workers)
    )

    monkeypatch.setattr(
        controllers.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[old_inst]),
    )
    single = await controllers.calculate_model_destinations(object(), model)
    assert [(w, n, r.get_service_name()) for w, n, r in single] == [
        (1, "old-name", "model-7-1.static")
    ]

    monkeypatch.setattr(
        controllers.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[old_inst, new_inst, empty_inst]),
    )
    mixed = await controllers.calculate_model_destinations(object(), model)
    assert [(w, n, r.get_service_name()) for w, n, r in mixed] == [
        (1, "old-name", "model-7-1.static"),
        (1, "new-name", "model-7-2.static"),
        (1, "new-name", "model-7-3.static"),
    ]

    overridden = await controllers.calculate_model_destinations(
        object(), model, overridden_model_name="old-name:adapter"
    )
    assert [n for _, n, _ in overridden] == ["old-name:adapter"] * 3

    entry = mcp_handler.McpBridgeRegistry(name="model-7-0", type="static")
    monkeypatch.setattr(cold_start, "covers", lambda m: True)
    monkeypatch.setattr(cold_start, "entry_registry", lambda mid: entry)
    assert await controllers.calculate_model_destinations(object(), model) == [
        (1, "new-name", entry)
    ]

    monkeypatch.setattr(cold_start, "covers", lambda m: False)
    remote = mcp_handler.McpBridgeRegistry(name="cluster-3", type="static")
    monkeypatch.setattr(
        controllers, "get_cluster_registry", AsyncMock(return_value=remote)
    )
    assert await controllers.calculate_model_destinations(object(), model) == [
        (1, "new-name", remote)
    ]


@pytest.mark.asyncio
async def test_lb_and_fallback_rules_preserve_per_instance_served_name_after_rename(
    monkeypatch,
):
    model = _model("new-name")
    old_inst = _instance(1, "old-name", worker_id=1)
    new_inst = _instance(2, "new-name", worker_id=2)
    route = ModelRoute(id=10, name="route-a")
    target = _target(1, route_id=10)

    monkeypatch.setattr(
        controllers, "get_cluster_registry", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        controllers.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[old_inst]),
    )
    monkeypatch.setattr(
        controllers.Worker,
        "all_by_fields",
        AsyncMock(return_value=[_worker(1), _worker(2)]),
    )
    monkeypatch.setattr(
        lb_reconciler.ModelRouteTarget,
        "all_by_field",
        AsyncMock(return_value=[target]),
    )
    monkeypatch.setattr(controllers.Model, "one_by_id", AsyncMock(return_value=model))

    rendered = await lb_reconciler.render_route(object(), route)
    assert rendered is not None
    assert [c["modelName"] for c in rendered.candidates] == ["old-name"]
    assert rendered.model_mappers == {"1": {"*": "old-name"}}

    destinations = await controllers.calculate_model_destinations(object(), model)
    main_map = {}
    for _, name, registry in destinations:
        main_map.setdefault(name, []).append(registry.get_service_name())
    rules = mcp_handler.get_expected_match_list(
        route_name="route-a",
        ingress_prefix="",
        ingress_name="route-a",
        fallback_model_name_to_registries={},
        model_name_to_registries=main_map,
    )
    assert len(rules) == 1
    assert rules[0].config["modelMapping"] == {"route-a": "old-name"}

    for ordered in ([old_inst, new_inst], [new_inst, old_inst]):
        monkeypatch.setattr(
            controllers.ModelInstance,
            "all_by_field",
            AsyncMock(return_value=ordered),
        )
        mixed_rendered = await lb_reconciler.render_route(object(), route)
        assert mixed_rendered is not None
        assert {c["modelName"] for c in mixed_rendered.candidates} == {
            "old-name",
            "new-name",
        }
        assert mixed_rendered.model_mappers == {"1": {"*": "new-name"}}

    mixed_destinations = await controllers.calculate_model_destinations(object(), model)
    mixed_map = {}
    for _, name, registry in mixed_destinations:
        mixed_map.setdefault(name, []).append(registry.get_service_name())
    mixed_rules = mcp_handler.get_expected_match_list(
        route_name="route-a",
        ingress_prefix="",
        ingress_name="route-a",
        fallback_model_name_to_registries={},
        model_name_to_registries=mixed_map,
    )
    assert {rule.config["modelMapping"]["route-a"] for rule in mixed_rules} == {
        "old-name",
        "new-name",
    }


@pytest.mark.asyncio
async def test_sync_model_ai_proxy_keeps_running_instance_served_name_after_rename():
    model = _model("new-name")
    old_running = _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
    new_starting = _instance(
        2, "new-name", state=ModelInstanceStateEnum.STARTING, worker_id=2
    )
    new_running = _instance(
        2, "new-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
    )
    unnamed_running = _instance(
        3, None, state=ModelInstanceStateEnum.RUNNING, worker_id=3
    )
    old_error = _instance(1, "old-name", state=ModelInstanceStateEnum.ERROR)

    single_provider, _, single_query = await _run_ai_proxy_sync(model, [old_running])
    assert single_query.await_count == 1
    assert single_provider["modelMapping"] == {
        "old-name": "old-name",
        "*": "old-name",
    }
    assert "new-name" not in single_provider["modelMapping"]

    rolling_provider, _, rolling_query = await _run_ai_proxy_sync(
        model, [old_running, new_starting]
    )
    assert rolling_query.await_count == 1
    assert rolling_provider["modelMapping"] == {
        "old-name": "old-name",
        "*": "old-name",
    }

    mixed_provider, _, mixed_query = await _run_ai_proxy_sync(
        model, [old_running, new_running]
    )
    assert mixed_query.await_count == 1
    assert mixed_provider["modelMapping"] == {
        "new-name": "new-name",
        "old-name": "old-name",
        "*": "new-name",
    }

    unnamed_provider, _, unnamed_query = await _run_ai_proxy_sync(
        model, [old_running, unnamed_running]
    )
    assert unnamed_query.await_count == 1
    assert unnamed_provider["modelMapping"] == {
        "new-name": "new-name",
        "old-name": "old-name",
        "*": "new-name",
    }

    replaced_provider, _, replaced_query = await _run_ai_proxy_sync(
        model, [old_error, new_running]
    )
    assert replaced_query.await_count == 1
    assert replaced_provider["modelMapping"] == {
        "new-name": "new-name",
        "*": "new-name",
    }

    remote = mcp_handler.McpBridgeRegistry(name="cluster-3", type="static")
    remote_provider, _, remote_query = await _run_ai_proxy_sync(
        model, [old_running], cluster_registry=remote
    )
    assert remote_query.await_count == 1
    assert remote_provider["modelMapping"] == {
        "old-name": "old-name",
        "*": "old-name",
    }

    cache = {}
    _, ensure1, _ = await _run_ai_proxy_sync(model, [old_running], synced_cache=cache)
    _, ensure2, _ = await _run_ai_proxy_sync(model, [old_running], synced_cache=cache)
    after_provider, ensure3, _ = await _run_ai_proxy_sync(
        model, [old_error, new_running], synced_cache=cache
    )
    assert ensure1.await_count == 1
    assert ensure2.await_count == 0
    assert ensure3.await_count == 1
    assert after_provider["modelMapping"] == {
        "new-name": "new-name",
        "*": "new-name",
    }


def test_model_served_names_includes_live_instance_and_mounted_loras():
    model = _model(
        "new-name",
        lora_list=[LoraListEntry(lora_name="new-name:adapter-a")],
    )
    assert controllers.model_served_names(model, None) == {
        "new-name",
        "new-name:adapter-a",
    }
    assert controllers.model_served_names(model, []) == {
        "new-name",
        "new-name:adapter-a",
    }
    instances = [
        _instance(
            1,
            "old-name",
            state=ModelInstanceStateEnum.RUNNING,
            mounted_loras=[LoraListEntry(lora_name="old-name:legacy-lora")],
        ),
        _instance(
            2,
            "errored-name",
            state=ModelInstanceStateEnum.ERROR,
            mounted_loras=[LoraListEntry(lora_name="errored-name:bad-lora")],
        ),
        _instance(
            3,
            "starting-name",
            state=ModelInstanceStateEnum.STARTING,
            mounted_loras=[LoraListEntry(lora_name="starting-name:pending-lora")],
        ),
        _instance(
            4,
            "deleted-name",
            state=ModelInstanceStateEnum.RUNNING,
            mounted_loras=[LoraListEntry(lora_name="deleted-name:gone-lora")],
            deleted_at=datetime.now(timezone.utc),
        ),
    ]

    names = controllers.model_served_names(model, instances)
    assert names == {
        "new-name:adapter-a",
        "old-name",
        "old-name:adapter-a",
        "old-name:legacy-lora",
    }

    colon_model = _model(
        "new-name",
        lora_list=[LoraListEntry(lora_name="my:lora")],
    )
    colon_inst = _instance(
        5,
        "old-name",
        state=ModelInstanceStateEnum.RUNNING,
        mounted_loras=[LoraListEntry(lora_name="   ")],
    )
    assert controllers.model_served_names(colon_model, [colon_inst]) == {
        "old-name",
        "old-name:my:lora",
        "new-name:my:lora",
    }
    assert controllers._lora_suffix(None, {"old-name", "new-name"}) == ""
    assert controllers._lora_suffix("", {"old-name", "new-name"}) == ""


def test_model_ai_proxy_base_name_falls_back_when_no_uniform_running_name():
    model = _model("new-name")
    assert controllers.model_ai_proxy_base_name(model, None) == "new-name"
    assert controllers.model_ai_proxy_base_name(model, []) == "new-name"
    assert (
        controllers.model_ai_proxy_base_name(
            model,
            [
                _instance(1, "old-name", state=ModelInstanceStateEnum.STARTING),
                _instance(2, "old-name", state=ModelInstanceStateEnum.ERROR),
                _instance(3, "old-name", state=ModelInstanceStateEnum.SLEEPING),
            ],
        )
        == "new-name"
    )
    assert (
        controllers.model_ai_proxy_base_name(
            model,
            [_instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)],
        )
        == "old-name"
    )
    assert (
        controllers.model_ai_proxy_base_name(
            model,
            [
                _instance(
                    1, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=1
                ),
                _instance(
                    2, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
                ),
            ],
        )
        == "old-name"
    )
    assert (
        controllers.model_ai_proxy_base_name(
            model,
            [
                _instance(
                    1, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=1
                ),
                _instance(
                    2, "new-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
                ),
            ],
        )
        == "new-name"
    )


@pytest.mark.asyncio
async def test_notify_model_route_target_notifies_on_model_name_change():
    model = _model("new-name")
    publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_fields",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await controllers.notify_model_route_target(
            session=None,
            model=model,
            event=Event(
                type=EventType.UPDATED,
                data=model,
                changed_fields={"name": ("old-name", "new-name")},
            ),
        )
    publish.assert_awaited_once()
    topic, published_event = publish.await_args.args
    assert topic == "modelroutetarget"
    assert published_event.type == EventType.UPDATED
    assert published_event.changed_fields["model"][1]["name"] == "new-name"


def test_mutate_request_prefers_override_then_served_model_name_then_model_name():
    request = MagicMock()
    request.state = State()
    request.state.model = _model("new-name")
    request.state.overridden_model_name = None

    body_json = {"model": "new-name", "messages": []}
    openai_route.mutate_request(
        request, "new-name", body_json, None, served_model_name="old-name"
    )
    assert body_json["model"] == "old-name"

    form_data = aiohttp.FormData(default_to_multipart=True)
    form_data.add_field("model", "new-name")
    form_data.add_field("model", "stale-alias")
    form_data.add_field("file", b"\x00\xff", filename="a.wav", content_type="audio/wav")
    openai_route.mutate_request(
        request, "new-name", None, form_data, served_model_name="old-name"
    )
    assert [
        (opts["name"], value)
        for opts, _, value in form_data._fields
        if opts.get("name") == "model"
    ] == [("model", "old-name")]

    fallback_json = {"model": "route-alias"}
    openai_route.mutate_request(request, "route-alias", fallback_json, None)
    assert fallback_json["model"] == "new-name"

    request.state.overridden_model_name = "old-name:adapter-a"
    lora_json = {"model": "new-name:adapter-a"}
    openai_route.mutate_request(
        request, "new-name:adapter-a", lora_json, None, served_model_name="old-name"
    )
    assert lora_json["model"] == "old-name:adapter-a"


def _stub_proxy_request_deps(
    monkeypatch,
    model,
    instance,
    route_name: str,
    overridden_model_name=None,
):
    route = ModelRoute(id=10, name=route_name)
    target = SimpleNamespace(
        weight=100, model_id=MODEL_ID, overridden_model_name=overridden_model_name
    )
    span = MagicMock()
    span.is_recording.return_value = True
    forward = AsyncMock(return_value=(SimpleNamespace(status=200, headers={}), b"{}"))

    monkeypatch.setattr(openai_route, "async_session", lambda: mock_async_session())
    monkeypatch.setattr(
        openai_route.UserService,
        "model_allowed_for_user",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "resolve_route_targets",
        AsyncMock(return_value=[target]),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_by_name",
        AsyncMock(return_value=route),
    )
    monkeypatch.setattr(
        openai_route.ModelService,
        "get_by_id",
        AsyncMock(return_value=model),
    )
    monkeypatch.setattr(
        openai_route, "get_running_instance", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(openai_route, "get_model_instance_workloads", lambda _: None)
    monkeypatch.setattr(
        openai_route.WorkerService,
        "get_by_id",
        AsyncMock(return_value=_worker(1)),
    )
    monkeypatch.setattr(openai_route, "current_inference_span", lambda: span)
    monkeypatch.setattr(
        openai_route, "get_worker_http_clients", lambda _: (object(), object())
    )
    monkeypatch.setattr(openai_route, "request_to_worker", forward)
    return forward


@pytest.mark.asyncio
@pytest.mark.parametrize("incoming_model_name", ["new-name", "old-name", "route-alias"])
async def test_proxy_request_by_model_forwards_running_instance_model_name_after_rename(
    monkeypatch,
    incoming_model_name,
):
    model = _model("new-name")
    instance = _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
    forward = _stub_proxy_request_deps(
        monkeypatch, model, instance, route_name=incoming_model_name
    )

    request = MagicMock()
    request.state = State()
    request.url.path = "/v1-openai/chat/completions"
    request.method = "POST"
    request.headers = {"Content-Type": "application/json"}
    request.app.state = State()
    request.json = AsyncMock(
        return_value={
            "model": incoming_model_name,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    request.receive = AsyncMock(side_effect=asyncio.Event().wait)

    await openai_route.proxy_request_by_model(
        request=request, user=SimpleNamespace(id=1)
    )

    forward.assert_awaited_once()
    sent_payload = json.loads(forward.call_args.kwargs["data"].decode("utf-8"))
    assert sent_payload["model"] == "old-name"


@pytest.mark.asyncio
async def test_proxy_request_by_model_preserves_lora_override_and_rewrites_multipart(
    monkeypatch,
):
    model = _model("new-name")
    instance = _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
    lora_forward = _stub_proxy_request_deps(
        monkeypatch,
        model,
        instance,
        route_name="new-name:adapter-a",
        overridden_model_name="old-name:adapter-a",
    )

    json_request = MagicMock()
    json_request.state = State()
    json_request.url.path = "/v1-openai/chat/completions"
    json_request.method = "POST"
    json_request.headers = {"Content-Type": "application/json"}
    json_request.app.state = State()
    json_request.json = AsyncMock(
        return_value={"model": "new-name:adapter-a", "messages": []}
    )
    json_request.receive = AsyncMock(side_effect=asyncio.Event().wait)

    await openai_route.proxy_request_by_model(
        request=json_request, user=SimpleNamespace(id=1)
    )
    lora_payload = json.loads(lora_forward.call_args.kwargs["data"].decode("utf-8"))
    assert lora_payload["model"] == "old-name:adapter-a"

    multipart_forward = _stub_proxy_request_deps(
        monkeypatch, model, instance, route_name="new-name"
    )
    upload = UploadFile(
        io.BytesIO(b"\x00\xff"),
        filename="a.wav",
        headers=Headers({"content-type": "audio/wav"}),
    )
    incoming_form = FormData(
        [("model", "new-name"), ("model", "stale-alias"), ("file", upload)]
    )
    multipart_request = MagicMock()
    multipart_request.state = State()
    multipart_request.url.path = "/v1/audio/transcriptions"
    multipart_request.method = "POST"
    multipart_request.headers = Headers(
        {"content-type": "multipart/form-data; boundary=test"}
    )
    multipart_request.app.state = State()
    multipart_request.form = AsyncMock(return_value=incoming_form)
    multipart_request.receive = AsyncMock(side_effect=asyncio.Event().wait)

    await openai_route.proxy_request_by_model(
        request=multipart_request, user=SimpleNamespace(id=1)
    )
    sent_form = multipart_forward.call_args.kwargs["data"]
    assert isinstance(sent_form, aiohttp.FormData)
    body = await sent_form().as_bytes()
    assert body.count(b'name="model"') == 1
    assert b"old-name" in body
    assert b"new-name" not in body
    assert b"stale-alias" not in body
    assert b"\x00\xff" in body


@pytest.mark.asyncio
@pytest.mark.parametrize("instance_model_name", ["", None])
async def test_proxy_request_by_model_falls_back_to_model_name_when_instance_name_empty(
    monkeypatch,
    instance_model_name,
):
    model = _model("new-name")
    instance = _instance(1, instance_model_name, state=ModelInstanceStateEnum.RUNNING)
    forward = _stub_proxy_request_deps(
        monkeypatch, model, instance, route_name="route-alias"
    )

    request = MagicMock()
    request.state = State()
    request.url.path = "/v1-openai/chat/completions"
    request.method = "POST"
    request.headers = {"Content-Type": "application/json"}
    request.app.state = State()
    request.json = AsyncMock(return_value={"model": "route-alias", "messages": []})
    request.receive = AsyncMock(side_effect=asyncio.Event().wait)

    await openai_route.proxy_request_by_model(
        request=request, user=SimpleNamespace(id=1)
    )
    sent_payload = json.loads(forward.call_args.kwargs["data"].decode("utf-8"))
    assert sent_payload["model"] == "new-name"


def test_ai_proxy_names_filter_non_servable_addressless_draining_and_empty_lora():
    pd_model = _model("new-name")
    pd_model.roles = [
        {"name": "prefill"},
        {"name": "decode"},
        {"name": "router"},
    ]
    old_router = _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
    old_router.role = "router"
    new_prefill = _instance(
        2, "new-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
    )
    new_prefill.role = "prefill"
    new_router_starting = _instance(
        3, "new-name", state=ModelInstanceStateEnum.STARTING, worker_id=3
    )
    new_router_starting.role = "router"
    pd_instances = [old_router, new_prefill, new_router_starting]
    assert controllers.model_ai_proxy_base_name(pd_model, pd_instances) == "old-name"
    assert controllers.model_served_names(pd_model, pd_instances) == {"old-name"}

    draining_old_router = _instance(
        10, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=1
    )
    draining_old_router.role = "router"
    draining_old_router.draining_since = datetime.now(timezone.utc)
    active_mid_router = _instance(
        11, "mid-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
    )
    active_mid_router.role = "router"
    stopped_stale_router = _instance(
        12, "stale-name", state=ModelInstanceStateEnum.RUNNING, worker_id=3
    )
    stopped_stale_router.role = "router"
    stopped_stale_router.draining_since = datetime.now(timezone.utc)
    stopped_stale_router.distributed_servers = DistributedServers(stop_requested=True)
    pd_lifecycle_instances = [
        draining_old_router,
        active_mid_router,
        stopped_stale_router,
    ]
    assert (
        controllers.model_ai_proxy_base_name(pd_model, pd_lifecycle_instances)
        == "mid-name"
    )
    assert controllers.model_served_names(pd_model, pd_lifecycle_instances) == {
        "old-name",
        "mid-name",
    }
    assert (
        controllers.model_ai_proxy_base_name(pd_model, [stopped_stale_router])
        == "new-name"
    )
    assert controllers.model_served_names(pd_model, [stopped_stale_router]) == {
        "new-name"
    }

    plain_model = _model(
        "new-name",
        lora_list=[
            LoraListEntry(lora_name="new-name:"),
            LoraListEntry(lora_name="new-name: "),
        ],
    )
    addressless = _instance(
        4, "stale-name", state=ModelInstanceStateEnum.RUNNING, worker_id=4
    )
    addressless.worker_ip = None
    addressless.port = None
    broken_managed = _instance(
        5, "new-name", state=ModelInstanceStateEnum.RUNNING, worker_id=5
    )
    broken_managed.distributed_servers = DistributedServers(
        orchestration_mode="managed", workloads=[]
    )
    old_inst = _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
    assert (
        controllers.model_ai_proxy_base_name(plain_model, [old_inst, broken_managed])
        == "old-name"
    )
    assert controllers.model_served_names(plain_model, [old_inst, broken_managed]) == {
        "old-name"
    }
    resting_old = _instance(
        6, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=6
    )
    resting_old.sleep_status = ModelInstanceSleepStatus(phase=SleepPhaseEnum.ASLEEP)
    assert (
        controllers.model_ai_proxy_base_name(plain_model, [resting_old]) == "new-name"
    )
    assert controllers.model_served_names(plain_model, [resting_old]) == {"new-name"}
    draining_old = _instance(
        1, "old-name", state=ModelInstanceStateEnum.RUNNING, worker_id=1
    )
    draining_old.draining_since = datetime.now(timezone.utc)
    active_new = _instance(
        2, "new-name", state=ModelInstanceStateEnum.RUNNING, worker_id=2
    )
    assert (
        controllers.model_ai_proxy_base_name(
            plain_model, [draining_old, active_new, addressless]
        )
        == "new-name"
    )
    assert controllers.model_served_names(
        plain_model, [draining_old, active_new, addressless]
    ) == {"old-name", "new-name"}
    assert (
        controllers.model_ai_proxy_base_name(plain_model, [draining_old, addressless])
        == "old-name"
    )
    assert controllers.model_served_names(plain_model, [draining_old, addressless]) == {
        "old-name"
    }
    assert (
        controllers.model_ai_proxy_base_name(plain_model, [addressless]) == "new-name"
    )
    assert controllers.model_served_names(plain_model, [addressless]) == {"new-name"}


@pytest.mark.asyncio
async def test_held_by_gate_rewrites_payload_without_duplicate_multipart_model(
    monkeypatch,
):
    model = _model("new-name")
    monkeypatch.setattr(cold_start, "takes_over", lambda m: True)
    monkeypatch.setattr(cold_start, "is_limited", AsyncMock(return_value=True))
    monkeypatch.setattr(
        openai_route.ModelInstanceService,
        "get_running_instances",
        AsyncMock(return_value=[]),
    )

    json_request = Request({"type": "http", "method": "POST", "headers": []})
    json_request.state.stream = False
    json_request.state.model = model
    json_request.state.overridden_model_name = None
    body_json = {"model": "route-alias", "messages": []}
    form_data = aiohttp.FormData(default_to_multipart=True)
    form_data.add_field("model", "route-alias")
    form_data.add_field("file", b"\x00\xff", filename="a.wav", content_type="audio/wav")

    async with mock_async_session() as session:
        assert (
            await openai_route._held_by_gate(
                session,
                json_request,
                model,
                "chat/completions",
                body_json,
                None,
                model_name="route-alias",
            )
            is None
        )
        assert (
            await openai_route._held_by_gate(
                session,
                json_request,
                model,
                "audio/transcriptions",
                None,
                form_data,
                model_name="route-alias",
            )
            is None
        )
    assert body_json["model"] == "route-alias"
    assert [
        (opts["name"], value)
        for opts, _, value in form_data._fields
        if opts.get("name") == "model"
    ] == [("model", "route-alias")]

    monkeypatch.setattr(cold_start, "is_limited", AsyncMock(return_value=False))
    monkeypatch.setattr(
        openai_route.ModelInstanceService,
        "get_running_instances",
        AsyncMock(
            return_value=[
                _instance(1, "old-name", state=ModelInstanceStateEnum.RUNNING)
            ]
        ),
    )
    async with mock_async_session() as session:
        assert (
            await openai_route._held_by_gate(
                session,
                json_request,
                model,
                "chat/completions",
                body_json,
                None,
                model_name="route-alias",
            )
            is None
        )
        assert (
            await openai_route._held_by_gate(
                session,
                json_request,
                model,
                "audio/transcriptions",
                None,
                form_data,
                model_name="route-alias",
            )
            is None
        )
    assert body_json["model"] == "route-alias"
    assert [
        (opts["name"], value)
        for opts, _, value in form_data._fields
        if opts.get("name") == "model"
    ] == [("model", "route-alias")]

    monkeypatch.setattr(
        openai_route.ModelInstanceService,
        "get_running_instances",
        AsyncMock(return_value=[]),
    )
    async with mock_async_session() as session:
        json_response = await openai_route._held_by_gate(
            session,
            json_request,
            model,
            "chat/completions",
            body_json,
            None,
            model_name="route-alias",
        )
    assert isinstance(json_response, cold_start.GateResponse)
    assert json.loads(json_response._content.decode("utf-8"))["model"] == "new-name"

    multipart_request = Request({"type": "http", "method": "POST", "headers": []})
    multipart_request.state.stream = False
    multipart_request.state.model = model
    multipart_request.state.overridden_model_name = None

    async with mock_async_session() as session:
        multipart_response = await openai_route._held_by_gate(
            session,
            multipart_request,
            model,
            "audio/transcriptions",
            None,
            form_data,
            model_name="route-alias",
        )
    assert isinstance(multipart_response, cold_start.GateResponse)
    assert multipart_response._content.count(b'name="model"') == 1
    assert b"new-name" in multipart_response._content
    assert b"route-alias" not in multipart_response._content
    assert b"\x00\xff" in multipart_response._content
