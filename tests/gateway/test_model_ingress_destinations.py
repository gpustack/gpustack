import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from kubernetes_asyncio.client import ApiException, V1Ingress, V1ObjectMeta

from gpustack.gateway.utils import (
    add_model_ingress_destinations,
    ensure_model_ingress,
    hold_shared_object_lock,
)
from gpustack.server.bus import EventType

DESTINATIONS = "higress.io/destination"


def _ingress(version, destinations):
    return V1Ingress(
        metadata=V1ObjectMeta(
            resource_version=version, annotations={DESTINATIONS: destinations}
        )
    )


def _destination(name):
    return 100, "model", SimpleNamespace(get_service_name_with_port=lambda: name)


@pytest.mark.asyncio
async def test_upstream_prewrite_rebases_a_conflicted_ingress_on_the_current_version():
    versions = [
        _ingress("1", "100% existing.static:80"),
        _ingress("2", "50% existing.static:80\n50% introduced-elsewhere.static:80"),
    ]
    api = SimpleNamespace(
        read_namespaced_ingress=AsyncMock(side_effect=versions),
        replace_namespaced_ingress=AsyncMock(
            side_effect=[ApiException(status=409), None]
        ),
    )
    only_if = AsyncMock(return_value=True)

    assert await add_model_ingress_destinations(
        "route", "ns", [_destination("new.static:80")], api, only_if
    )

    assert api.read_namespaced_ingress.await_count == only_if.await_count == 2
    replacements = [
        call.kwargs["body"] for call in api.replace_namespaced_ingress.await_args_list
    ]
    assert [body.metadata.resource_version for body in replacements] == ["1", "2"]
    assert {
        annotation.split()[1]
        for annotation in replacements[1]
        .metadata.annotations[DESTINATIONS]
        .splitlines()
    } == {"existing.static:80", "introduced-elsewhere.static:80", "new.static:80"}


@pytest.mark.asyncio
async def test_prewrite_and_reconcile_respect_the_same_ingress_lock():
    api = SimpleNamespace(
        read_namespaced_ingress=AsyncMock(return_value=_ingress("1", "")),
        replace_namespaced_ingress=AsyncMock(),
        delete_namespaced_ingress=AsyncMock(),
    )
    async with hold_shared_object_lock("Ingress", "ns", "route"):
        prewrite = asyncio.create_task(
            add_model_ingress_destinations("route", "ns", [_destination("new")], api)
        )
        delete = asyncio.create_task(
            ensure_model_ingress(
                "route", "higress", "m", "ns", [], EventType.DELETED, api
            )
        )
        await asyncio.sleep(0)
        api.read_namespaced_ingress.assert_not_awaited()
        api.delete_namespaced_ingress.assert_not_awaited()

    assert await prewrite
    await delete
    api.replace_namespaced_ingress.assert_awaited_once()
    api.delete_namespaced_ingress.assert_awaited_once()
