from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.schemas.inference_backend import (
    InferenceBackend,
    VersionConfig,
    VersionConfigDict,
)
from gpustack.schemas.models import BackendEnum, BackendSourceEnum
from gpustack.server.bus import Event, EventType
from gpustack.worker.inference_backend_manager import InferenceBackendManager


def create_backend(
    id=1,
    backend_name="vLLM",
    owner_principal_id=None,
    version_configs=None,
    is_built_in=True,
    health_check_path=None,
    enabled=None,
):
    backend = InferenceBackend(
        id=id,
        backend_name=backend_name,
        owner_principal_id=owner_principal_id,
        is_built_in=is_built_in,
        health_check_path=health_check_path,
        enabled=enabled,
    )
    backend.version_configs = VersionConfigDict(root=version_configs or {})
    return backend


def built_in_version(image_name="built-in:img"):
    return VersionConfig(image_name=image_name, built_in_frameworks=["cuda"])


def custom_version(image_name="custom:img"):
    return VersionConfig(image_name=image_name, custom_framework="cuda")


def create_manager(rows):
    """Build a manager whose initial cache is seeded from the given rows,
    mimicking the uncollapsed per-row payload of /inference-backends/all."""
    clientset = MagicMock()
    resp = MagicMock()
    resp.json.return_value = [row.model_dump(mode="json") for row in rows]
    clientset.http_client.get_httpx_client.return_value.get.return_value = resp
    return InferenceBackendManager(clientset)


def serve_rows(manager, rows):
    """Point the manager's mocked /inference-backends/all at new rows."""
    resp = MagicMock()
    resp.json.return_value = [row.model_dump(mode="json") for row in rows]
    manager._clientset.http_client.get_httpx_client.return_value.get.return_value = resp


def test_get_backend_merges_platform_and_owner_scope():
    platform_row = create_backend(
        id=1,
        version_configs={"0.11.0": built_in_version()},
        health_check_path="/health",
    )
    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"0.11.0-custom": custom_version()},
    )
    manager = create_manager([platform_row, org_row])

    merged = manager.get_backend_by_name("vLLM", 42)
    assert merged is not None
    assert set(merged.version_configs.root.keys()) == {"0.11.0", "0.11.0-custom"}

    # Without an owner only the Platform row is visible.
    platform_only = manager.get_backend_by_name("vLLM")
    assert set(platform_only.version_configs.root.keys()) == {"0.11.0"}

    # Another Org doesn't see Org 42's custom version.
    other_org = manager.get_backend_by_name("vLLM", 7)
    assert set(other_org.version_configs.root.keys()) == {"0.11.0"}


def test_owner_version_overrides_platform_on_key_collision():
    platform_row = create_backend(
        id=1,
        version_configs={"0.11.0-custom": custom_version("platform:img")},
    )
    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"0.11.0-custom": custom_version("org:img")},
    )
    manager = create_manager([platform_row, org_row])

    merged = manager.get_backend_by_name("vLLM", 42)
    assert merged.version_configs.root["0.11.0-custom"].image_name == "org:img"
    # The merge must not leak back into the cached Platform row.
    assert (
        manager.get_backend_by_name("vLLM")
        .version_configs.root["0.11.0-custom"]
        .image_name
        == "platform:img"
    )


def test_org_update_event_does_not_clobber_other_scopes():
    platform_row = create_backend(
        id=1,
        version_configs={
            "0.11.0": built_in_version(),
            "0.10.0-custom": custom_version("platform:img"),
        },
    )
    org_a_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version("org-a:img")},
    )
    org_b_row = create_backend(
        id=3,
        owner_principal_id=43,
        version_configs={"b-custom": custom_version("org-b:img")},
    )
    manager = create_manager([platform_row, org_a_row, org_b_row])

    # Org A updates its row: renames its custom version.
    updated_org_a = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a2-custom": custom_version("org-a:img2")},
    )
    manager._handle_event(
        Event(type=EventType.UPDATED, data=updated_org_a.model_dump(mode="json"))
    )

    # Org A sees its renamed version plus the Platform versions.
    org_a_view = manager.get_backend_by_name("vLLM", 42)
    assert set(org_a_view.version_configs.root.keys()) == {
        "0.11.0",
        "0.10.0-custom",
        "a2-custom",
    }

    # Org B's custom version and the Platform's custom version survive.
    org_b_view = manager.get_backend_by_name("vLLM", 43)
    assert set(org_b_view.version_configs.root.keys()) == {
        "0.11.0",
        "0.10.0-custom",
        "b-custom",
    }


def test_update_event_preserves_built_in_versions_within_scope():
    platform_row = create_backend(
        id=1,
        version_configs={
            "0.11.0": built_in_version(),
            "old-custom": custom_version(),
        },
    )
    manager = create_manager([platform_row])

    # An update event carries only the raw DB row (custom versions, no
    # runner enrichment); built-in entries must be preserved and stale
    # custom entries dropped.
    updated = create_backend(
        id=1,
        version_configs={"new-custom": custom_version()},
    )
    manager._handle_event(
        Event(type=EventType.UPDATED, data=updated.model_dump(mode="json"))
    )

    view = manager.get_backend_by_name("vLLM")
    assert set(view.version_configs.root.keys()) == {"0.11.0", "new-custom"}


def test_delete_event_removes_only_that_scope():
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
    )
    manager = create_manager([platform_row, org_row])

    manager._handle_event(
        Event(type=EventType.DELETED, data=org_row.model_dump(mode="json"))
    )

    # Platform row survives; Org scope is gone.
    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0"}

    # Deleting the last scope drops the backend entirely.
    manager._handle_event(
        Event(type=EventType.DELETED, data=platform_row.model_dump(mode="json"))
    )
    assert manager.get_backend_by_name("vLLM") is None


def test_scope_miss_triggers_cache_refresh():
    """A lookup for an owner scope the cache doesn't hold refreshes from
    the server — covers visibility granted after worker startup (e.g.
    the Org's first deploy on this cluster)."""
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    manager = create_manager([platform_row])

    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
    )
    serve_rows(manager, [platform_row, org_row])
    manager._last_refresh = 0.0  # lift the startup throttle

    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0", "a-custom"}


def test_scope_miss_refresh_is_throttled():
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    manager = create_manager([platform_row])
    http = manager._clientset.http_client.get_httpx_client.return_value

    # Within the refresh interval (set at init) the miss serves the
    # Platform fallback without another fetch.
    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0"}
    assert http.get.call_count == 1  # the init fetch only


def test_confirmed_scope_miss_is_negative_cached():
    """Once a refresh confirms the owner has no row, repeated lookups
    (e.g. the per-cycle health-check path resolution) must not keep
    re-fetching /inference-backends/all."""
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    manager = create_manager([platform_row])
    http = manager._clientset.http_client.get_httpx_client.return_value

    manager._last_refresh = 0.0
    manager.get_backend_by_name("vLLM", 42)
    assert http.get.call_count == 2  # init + the confirming refresh

    # Lift the throttle again: the negative cache, not the throttle,
    # must prevent further fetches.
    manager._last_refresh = 0.0
    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0"}
    assert http.get.call_count == 2


@pytest.mark.parametrize(
    "scopes",
    [
        [("vLLM", 42), ("vLLM", 43)],
        [("vLLM", 42), ("SGLang", 42)],
    ],
    ids=["multiple-owners", "multiple-backends"],
)
def test_confirmed_scope_misses_survive_other_scope_refreshes(scopes):
    rows = [
        create_backend(id=1, backend_name="vLLM"),
        create_backend(id=2, backend_name="SGLang"),
    ]
    manager = create_manager(rows)
    http = manager._clientset.http_client.get_httpx_client.return_value

    for backend_name, owner in scopes:
        manager._last_refresh = 0.0
        manager.get_backend_by_name(backend_name, owner)

    assert http.get.call_count == 3
    for _ in range(3):
        for backend_name, owner in scopes:
            manager._last_refresh = 0.0
            view = manager.get_backend_by_name(backend_name, owner)
            assert view.backend_name == backend_name
            assert view.owner_principal_id is None
    assert http.get.call_count == 3


@pytest.mark.asyncio
async def test_failed_watch_connections_preserve_negative_cache(monkeypatch):
    manager = create_manager([create_backend()])
    http = manager._clientset.http_client.get_httpx_client.return_value
    manager._last_refresh = 0.0
    manager.get_backend_by_name("vLLM", 42)
    manager._running = True
    watch = AsyncMock(side_effect=ConnectionError("connect failed"))
    manager._clientset.inference_backends.awatch = watch

    async def retry(seconds):
        manager._last_refresh = 0.0
        manager.get_backend_by_name("vLLM", 42)
        assert http.get.call_count == 2
        if watch.call_count == 2:
            manager._running = False

    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager.asyncio.sleep", retry
    )
    await manager._watch_changes()

    assert watch.call_count == 2
    assert ("vLLM", 42) in manager._missing_scopes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_available,replay_org_row",
    [(False, False), (True, False), (True, True)],
    ids=["no-override", "stale-replay", "current-replay"],
)
async def test_watch_reconnect_revalidates_scope_once(
    monkeypatch, org_available, replay_org_row
):
    platform_row = create_backend(health_check_path="/platform/health")
    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        health_check_path="/org/health",
    )
    manager = create_manager([platform_row])
    http = manager._clientset.http_client.get_httpx_client.return_value
    manager._last_refresh = 0.0
    manager.get_backend_by_name("vLLM", 42)
    manager._running = True
    missing_on_connect = []
    health_paths = []

    async def replay(*, callback):
        missing_on_connect.append(set(manager._missing_scopes))
        callback(
            Event(type=EventType.CREATED, data=platform_row.model_dump(mode="json"))
        )
        if len(missing_on_connect) == 2 and replay_org_row:
            callback(
                Event(type=EventType.CREATED, data=org_row.model_dump(mode="json"))
            )
        for _ in range(3):
            manager._last_refresh = 0.0
            view = manager.get_backend_by_name("vLLM", 42)
            health_paths.append(view.health_check_path)
            callback(
                Event(type=EventType.UPDATED, data=platform_row.model_dump(mode="json"))
            )
        if len(missing_on_connect) == 1:
            raise ConnectionError("watch disconnected")
        manager._running = False

    watch = AsyncMock(side_effect=replay)
    manager._clientset.inference_backends.awatch = watch

    async def retry(seconds):
        if org_available:
            serve_rows(manager, [platform_row, org_row])
        if watch.await_count >= 2:
            manager._running = False

    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager.asyncio.sleep", retry
    )
    await manager._watch_changes()

    assert missing_on_connect == [{("vLLM", 42)}, {("vLLM", 42)}]
    expected_path = "/org/health" if org_available else "/platform/health"
    assert health_paths == ["/platform/health"] * 3 + [expected_path] * 3
    assert (("vLLM", 42) in manager._missing_scopes) is not org_available
    assert http.get.call_count == (3 if replay_org_row else 4)


@pytest.mark.parametrize("event_type", [EventType.CREATED, EventType.UPDATED])
def test_org_row_event_clears_negative_cache(event_type):
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    manager = create_manager([platform_row])

    manager._last_refresh = 0.0
    manager.get_backend_by_name("vLLM", 42)
    assert ("vLLM", 42) in manager._missing_scopes

    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
    )
    manager._handle_event(Event(type=event_type, data=org_row.model_dump(mode="json")))
    assert ("vLLM", 42) not in manager._missing_scopes
    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0", "a-custom"}


def test_sparse_org_row_inherits_platform_scalars():
    """An Org row created directly (not via the edit-redirect path) may
    carry only its custom versions; unset scalar fields fall back to the
    Platform row instead of shadowing it with None."""
    platform_row = create_backend(
        id=1,
        version_configs={"0.11.0": built_in_version()},
        health_check_path="/health",
    )
    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
        health_check_path=None,
    )
    manager = create_manager([platform_row, org_row])

    merged = manager.get_backend_by_name("vLLM", 42)
    assert merged.health_check_path == "/health"

    # An explicitly set owner value still wins.
    org_row_with_path = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
        health_check_path="/org-health",
    )
    manager = create_manager([platform_row, org_row_with_path])
    merged = manager.get_backend_by_name("vLLM", 42)
    assert merged.health_check_path == "/org-health"


def test_backend_family_watch_refreshes_only_the_changed_scope():
    name = "community-vllm"
    platform = create_backend(id=1, backend_name=name, is_built_in=False)
    platform.backend_source = BackendSourceEnum.COMMUNITY
    platform.backend_family = BackendEnum.VLLM
    org_a = create_backend(
        id=2, backend_name=name, owner_principal_id=42, is_built_in=False
    )
    org_b = create_backend(
        id=3, backend_name=name, owner_principal_id=43, is_built_in=False
    )
    org_b.backend_family = BackendEnum.SGLANG
    manager = create_manager([platform, org_a, org_b])

    assert manager.get_backend_by_name(name, 42).backend_family is BackendEnum.VLLM
    assert manager.get_backend_by_name(name, 43).backend_family is BackendEnum.SGLANG
    manager._clientset.reset_mock()

    def publish(row, family):
        manager._handle_event(
            Event(
                type=EventType.UPDATED,
                data={**row.model_dump(mode="json"), "backend_family": family},
            )
        )

    publish(platform, None)
    assert manager.get_backend_by_name(name, 42).backend_family is None
    assert manager.get_backend_by_name(name, 43).backend_family is BackendEnum.SGLANG

    publish(org_a, "SGLang")
    publish(platform, "vLLM")
    assert manager.get_backend_by_name(name, 42).backend_family is BackendEnum.SGLANG

    publish(org_a, None)
    assert manager.get_backend_by_name(name, 42).backend_family is BackendEnum.VLLM
    assert (
        manager.get_backend_by_name(name).backend_source is BackendSourceEnum.COMMUNITY
    )
    assert manager._clientset.mock_calls == []


def test_merged_booleans_follow_collapse_semantics():
    """enabled is OR'd and is_built_in sticks when the Platform row is
    built-in — mirrors the server's _collapse_by_backend_name so the
    worker and the UI agree on the merged backend."""
    platform_row = create_backend(
        id=1,
        version_configs={"0.11.0": built_in_version()},
        is_built_in=True,
        enabled=True,
    )
    sparse_org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
        is_built_in=False,
        enabled=False,
    )
    manager = create_manager([platform_row, sparse_org_row])

    merged = manager.get_backend_by_name("vLLM", 42)
    assert merged.enabled is True
    assert merged.is_built_in is True


def test_create_event_adds_new_org_scope():
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})
    manager = create_manager([platform_row])

    org_row = create_backend(
        id=2,
        owner_principal_id=42,
        version_configs={"a-custom": custom_version()},
    )
    manager._handle_event(
        Event(type=EventType.CREATED, data=org_row.model_dump(mode="json"))
    )

    view = manager.get_backend_by_name("vLLM", 42)
    assert set(view.version_configs.root.keys()) == {"0.11.0", "a-custom"}


def test_init_rejects_error_envelope_dict_and_retries_until_list_returned(monkeypatch):
    """An HTTP-200 JSON error object (e.g. {'code': 500, 'message': '...'})
    must not iterate over dict keys as InferenceBackend models, and transient
    init failures must retry rather than crashing the worker."""
    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager._INIT_RETRY_WAIT_SECONDS", 0.0
    )
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})

    error_resp = MagicMock()
    error_resp.json.return_value = {
        "code": 503,
        "reason": "ServiceUnavailable",
        "message": "upstream busy",
    }
    ok_resp = MagicMock()
    ok_resp.json.return_value = [platform_row.model_dump(mode="json")]

    clientset = MagicMock()
    clientset.http_client.get_httpx_client.return_value.get.side_effect = [
        error_resp,
        ok_resp,
    ]

    manager = InferenceBackendManager(clientset)

    assert clientset.http_client.get_httpx_client.return_value.get.call_count == 2
    view = manager.get_backend_by_name("vLLM")
    assert view is not None
    assert set(view.version_configs.root.keys()) == {"0.11.0"}


def test_init_exhaustion_degrades_to_empty_cache_and_self_heals_on_lookup(monkeypatch):
    """When all startup attempts fail under a fleet registration burst, the
    manager keeps the worker alive with an empty cache and populates on demand
    once the server becomes reachable."""
    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager._INIT_MAX_ATTEMPTS", 3
    )
    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager._INIT_RETRY_WAIT_SECONDS", 0.0
    )
    platform_row = create_backend(id=1, version_configs={"0.11.0": built_in_version()})

    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = RuntimeError("503 Service Unavailable")

    clientset = MagicMock()
    http = clientset.http_client.get_httpx_client.return_value
    http.get.return_value = bad_resp

    manager = InferenceBackendManager(clientset)
    assert http.get.call_count == 3
    assert manager.backends_cache == {}
    assert manager._last_refresh == 0.0

    # Server recovers: even a Platform-scoped lookup (owner_principal_id=None)
    # triggers an immediate refresh and populates the cache.
    serve_rows(manager, [platform_row])
    view = manager.get_backend_by_name("vLLM")
    assert view is not None
    assert set(view.version_configs.root.keys()) == {"0.11.0"}
    assert http.get.call_count == 4


@pytest.mark.parametrize("owner", [None, 42])
def test_confirmed_unknown_backend_is_negative_cached_until_its_row_appears(owner):
    """A name the server does not know is asked for once, not on every health
    check, and resolves as soon as the watch delivers its row."""
    manager = create_manager([])
    http = manager._clientset.http_client.get_httpx_client.return_value
    fetched = http.get.call_count

    for _ in range(3):
        manager._last_refresh = float("-inf")
        assert manager.get_backend_by_name("later", owner) is None
    assert http.get.call_count == fetched + 1

    row = create_backend(
        id=9,
        backend_name="later",
        owner_principal_id=owner,
        version_configs={"1.0": built_in_version()},
    )
    manager._handle_event(
        Event(type=EventType.CREATED, data=row.model_dump(mode="json"))
    )
    assert manager.get_backend_by_name("later", owner) is not None
    assert ("later", owner) not in manager._missing_scopes


def test_init_retries_are_spread(monkeypatch):
    """Workers that start together must not retry in lockstep."""
    module = "gpustack.worker.inference_backend_manager"
    sleeps = []
    monkeypatch.setattr(f"{module}.time.sleep", sleeps.append)
    monkeypatch.setattr(f"{module}._INIT_MAX_ATTEMPTS", 4)
    clientset = MagicMock()
    clientset.http_client.get_httpx_client.return_value.get.side_effect = RuntimeError(
        "503"
    )

    InferenceBackendManager(clientset)

    assert len(sleeps) == 3
    assert len(set(sleeps)) > 1
    assert all(1.0 <= seconds <= 3.0 for seconds in sleeps)


def test_instance_start_lookup_fails_at_once_when_the_server_is_down(monkeypatch):
    """Starting an instance loads the backends for one lookup. It must report the
    failure immediately, neither sleeping between retries nor resolving an image
    as though the server had no such backend."""
    from gpustack.worker.backends.base import InferenceServer

    sleeps = []
    monkeypatch.setattr(
        "gpustack.worker.inference_backend_manager.time.sleep", sleeps.append
    )
    server = SimpleNamespace(inference_backend=None, _clientset=MagicMock())
    http = server._clientset.http_client.get_httpx_client.return_value
    http.get.side_effect = RuntimeError("503")
    spec = SimpleNamespace(backend="vLLM", owner_principal_id=None)

    with pytest.raises(RuntimeError, match="503"):
        InferenceServer._engine_inference_backend(server, spec)

    assert http.get.call_count == 1
    assert sleeps == []
