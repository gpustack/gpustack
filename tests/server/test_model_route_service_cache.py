from types import SimpleNamespace

import pytest

from gpustack.server import services
from gpustack.server.services import ModelRouteService


@pytest.mark.asyncio
async def test_rename_clears_route_caches_under_old_and_new_names(monkeypatch):
    # The route caches are keyed by the name a request used, so a rename must
    # clear the entries for the old name (raw and Org-prefixed) as well as
    # the new one.
    route = SimpleNamespace(id=7, name="old")

    async def fake_update(session, source, auto_commit=True):
        route.name = source["name"]

    route.update = fake_update

    collected_after_update = []

    async def fake_collect(session, route_id, route_name):
        collected_after_update.append(route.name == "new")
        return {route_name, f"acme/{route_name}"}

    deleted = set()

    async def fake_delete(func, name, **kwargs):
        deleted.add((func.__name__, name))

    monkeypatch.setattr(services, "collect_route_cache_names", fake_collect)
    monkeypatch.setattr(services, "delete_cache_by_key", fake_delete)

    await ModelRouteService(session=None).update(route, {"name": "new"})

    # Names are resolved only after the update, never before it.
    assert collected_after_update and all(collected_after_update)
    for func in ("get_model_auth_info_by_name", "resolve_route_targets", "get_by_name"):
        for name in ("old", "acme/old", "new", "acme/new"):
            assert (func, name) in deleted
    assert ("get_model_auth_info_by_id", 7) in deleted
