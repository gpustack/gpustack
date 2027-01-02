from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.server import services
from gpustack.server.cache import delete_cache_by_key
from gpustack.server.services import ModelRouteService


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route_id,model_ids,expected',
    [
        (9101, [42, 42], [42]),
        (9102, [42, 43], [42, 43]),
        (9103, [42, None], [42, None]),
        (9104, [None], [None]),
        (9105, [], []),
    ],
)
async def test_get_live_target_model_ids(monkeypatch, route_id, model_ids, expected):
    lookup = AsyncMock(
        return_value=[SimpleNamespace(model_id=model_id) for model_id in model_ids]
    )
    monkeypatch.setattr(services.ModelRouteTarget, 'all_by_fields', lookup)
    service = ModelRouteService(MagicMock())
    await delete_cache_by_key(service.get_live_target_model_ids, route_id)

    assert await service.get_live_target_model_ids(route_id) == expected
    lookup.assert_awaited_once()
    assert lookup.call_args.kwargs['fields'] == {
        'route_id': route_id,
        'deleted_at': None,
    }

    await delete_cache_by_key(service.get_live_target_model_ids, route_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route_id,model_ids,expected',
    [
        (9110, [42], [42]),
        (9111, [42, 43], [42, 43]),
        (9112, [], []),
    ],
)
async def test_get_live_target_model_ids_caches_every_result(
    monkeypatch, route_id, model_ids, expected
):
    lookup = AsyncMock(
        return_value=[SimpleNamespace(model_id=model_id) for model_id in model_ids]
    )
    monkeypatch.setattr(services.ModelRouteTarget, 'all_by_fields', lookup)
    service = ModelRouteService(MagicMock())
    await delete_cache_by_key(service.get_live_target_model_ids, route_id)

    assert await service.get_live_target_model_ids(route_id) == expected
    assert await service.get_live_target_model_ids(route_id) == expected
    lookup.assert_awaited_once()

    await delete_cache_by_key(service.get_live_target_model_ids, route_id)


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['update', 'delete'])
async def test_route_write_invalidates_single_target_model_cache(
    monkeypatch, operation
):
    route = SimpleNamespace(id=9120, name='route')
    route.update = AsyncMock(return_value=route)
    route.delete = AsyncMock(return_value=route)
    monkeypatch.setattr(
        services,
        'collect_route_cache_names',
        AsyncMock(return_value={'route'}),
    )
    invalidate = AsyncMock()
    monkeypatch.setattr(services, 'delete_cache_by_key', invalidate)
    service = ModelRouteService(MagicMock())

    await getattr(service, operation)(route)

    assert any(
        call.args[0].__name__ == 'get_live_target_model_ids'
        and call.args[1] == route.id
        for call in invalidate.await_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'route_name,targets,expected',
    [
        pytest.param(
            'weighted-with-fallback',
            [
                SimpleNamespace(
                    route_id=101,
                    model_id=1,
                    overridden_model_name=None,
                    weight=80,
                    fallback_status_codes=None,
                ),
                SimpleNamespace(
                    route_id=101,
                    model_id=2,
                    overridden_model_name=None,
                    weight=20,
                    fallback_status_codes=['5xx'],
                ),
            ],
            [
                services.RouteTargetResolution(
                    model_id=1, overridden_model_name=None, weight=80
                )
            ],
            id='weighted-primary-and-fallback',
        ),
        pytest.param(
            'unweighted-with-fallback',
            [
                SimpleNamespace(
                    route_id=102,
                    model_id=1,
                    overridden_model_name=None,
                    weight=0,
                    fallback_status_codes=None,
                ),
                SimpleNamespace(
                    route_id=102,
                    model_id=2,
                    overridden_model_name=None,
                    weight=0,
                    fallback_status_codes=['5xx'],
                ),
            ],
            [
                services.RouteTargetResolution(
                    model_id=1, overridden_model_name=None, weight=0
                )
            ],
            id='unweighted-primary-and-fallback',
        ),
        pytest.param(
            'only-active-fallback',
            [
                SimpleNamespace(
                    route_id=103,
                    model_id=2,
                    overridden_model_name=None,
                    weight=100,
                    fallback_status_codes=['5xx'],
                ),
            ],
            [],
            id='fallback-only-leaves-primary-set-empty',
        ),
    ],
)
async def test_resolve_route_targets_excludes_fallback_targets(
    monkeypatch, route_name, targets, expected
):
    """Fallback targets never enter the normal active candidate pool."""
    monkeypatch.setattr(services, 'platform_principal_id', lambda: 1)
    monkeypatch.setattr(
        services.ModelRouteTarget,
        'all_by_fields',
        AsyncMock(return_value=targets),
    )
    monkeypatch.setattr(
        services.ModelRoute,
        'all_by_fields',
        AsyncMock(
            return_value=[
                SimpleNamespace(id=101),
                SimpleNamespace(id=102),
                SimpleNamespace(id=103),
            ]
        ),
    )
    service = ModelRouteService(MagicMock())
    await delete_cache_by_key(service.resolve_route_targets, route_name)

    assert await service.resolve_route_targets(route_name) == expected

    await delete_cache_by_key(service.resolve_route_targets, route_name)
