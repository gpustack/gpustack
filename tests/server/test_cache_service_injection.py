import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.server.cache_provider_catalog import asset_providers
from gpustack.schemas.cache_providers import (
    CacheProvider,
    CacheProviderHealthCheck,
    CacheProviderIntegration,
    CacheProviderInjection,
    CacheProviderKVTransferConfig,
)
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceConfig,
    CacheServiceEndpoint,
    CacheServiceInstance,
    CacheServiceStateEnum,
)
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import (
    BackendEnum,
    ExtendedKVCacheConfig,
    KVCacheModeEnum,
    RoleSpec,
    role_effective_model,
)
from gpustack.server.cache_services import (
    resolve_instance_cache_config,
    resolve_instance_cache_config_safe,
)
from tests.utils.model import new_model


@pytest.fixture(autouse=True)
def catalog_lookup(monkeypatch):
    """The catalog is a table, and these tests hand their code a mock session.
    Default to what this installation carries — the packaged declarations are
    what a cluster serves with no document configured — and let a test install
    a declaration of its own over it."""

    async def lookup(_session, name=None):
        wanted = (name or "").lower()
        return next(
            (
                provider
                for provider in asset_providers()
                if provider.name.lower() == wanted
            ),
            None,
        )

    for target in ("gpustack.server.cache_services.get_cache_provider",):
        monkeypatch.setattr(target, lookup)


def shared_cache_model(cache_service_id=5, chunk_size=None):
    return new_model(
        1,
        "test-model",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True,
            mode=KVCacheModeEnum.SHARED,
            cache_service_id=cache_service_id,
            chunk_size=chunk_size,
        ),
    )


def managed_cache_service(**overrides):
    fields = dict(
        id=5,
        name="lmcache-svc",
        provider_name="LMCache",
        provider_version="v0.5.2",
        cluster_id=1,
        worker_id=2,
        state=CacheServiceStateEnum.RUNNING,
        config=CacheServiceConfig(fields={"ram_size": 8, "chunk_size": 256}),
    )
    fields.update(overrides)
    return CacheService(**fields)


def cache_service_instance(**overrides):
    fields = dict(
        id=11,
        name="lmcache-svc-a1b2c",
        cache_service_id=5,
        worker_id=2,
        cluster_id=1,
        port=9000,
        # LMCache's cache servers are its "server" component; engines
        # attach to that one.
        component="server",
        state=CacheServiceStateEnum.RUNNING,
    )
    fields.update(overrides)
    return CacheServiceInstance(**fields)


@contextmanager
def patch_lookups(service, worker=..., instances=...):
    """Back the service / cache-instance-worker / instance lookups the
    resolver performs. ``worker`` is the worker row returned for a cache
    instance's worker_id; ``instances`` are the managed service's
    CacheServiceInstance rows."""
    if worker is ...:
        worker = SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None)
    if instances is ...:
        instances = [cache_service_instance()]
    with (
        patch(
            "gpustack.server.cache_services.CacheService.one_by_id",
            AsyncMock(return_value=service),
        ),
        patch(
            "gpustack.server.cache_services.Worker.one_by_id",
            AsyncMock(return_value=worker),
        ),
        patch(
            "gpustack.server.cache_services.CacheServiceInstance.all_by_fields",
            AsyncMock(return_value=instances),
        ),
    ):
        yield


@pytest.mark.asyncio
async def test_resolve_returns_none_without_extended_kv_cache():
    model = new_model(1, "m", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    assert await resolve_instance_cache_config(MagicMock(), model) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["Custom", "custom-frontend"])
async def test_non_model_workload_does_not_resolve_shared_cache(backend):
    model = shared_cache_model()
    model.backend = backend
    model.env = {"GPUSTACK_NON_MODEL_WORKLOAD": "true"}
    with patch(
        "gpustack.server.cache_services.CacheService.one_by_id", AsyncMock()
    ) as lookup:
        assert await resolve_instance_cache_config(MagicMock(), model) is None

    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_returns_none_for_local_mode():
    model = new_model(
        1,
        "m",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.LOCAL
        ),
    )
    assert await resolve_instance_cache_config(MagicMock(), model) is None


@pytest.mark.asyncio
async def test_resolve_injects_for_running_managed_instance():
    model = shared_cache_model()
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot is not None
    assert snapshot.injected is True
    assert snapshot.reason is None
    assert snapshot.cache_service_id == 5
    assert snapshot.cache_service_name == "lmcache-svc"
    assert snapshot.provider_name == "LMCache"
    assert snapshot.provider_version == "v0.5.2"
    assert snapshot.endpoint == CacheServiceEndpoint(
        host="127.0.0.1", port=9000, params={"locality": "node_local"}
    )
    # A pinned hash seed keeps chunk keys consistent across engine
    # processes on the builtin-hash fallback path — without it,
    # cross-instance sharing silently never hits.
    assert snapshot.env == {"PYTHONHASHSEED": "0"}
    assert snapshot.args[0] == "--kv-transfer-config"
    assert '"lmcache.mp.host":"tcp://127.0.0.1"' in snapshot.args[1]
    assert '"lmcache.mp.port":9000' in snapshot.args[1]


@pytest.mark.asyncio
async def test_resolve_injects_cann_vllm_with_grpc_and_legacy_ipc():
    """CANN vLLM workers >= 0.34.0 receive gRPC transport and
    lmcache.mp.use_vmm_api=false; older versions degrade cleanly."""
    cann_worker = SimpleNamespace(
        id=2,
        ip="10.0.0.5",
        deleted_at=None,
        status=SimpleNamespace(gpu_devices=[SimpleNamespace(type="cann")]),
    )
    model = shared_cache_model()
    model.backend_version = "0.34.0"
    with patch_lookups(managed_cache_service(provider_version="0.5.9")):
        snapshot = await resolve_instance_cache_config(
            MagicMock(), model, worker=cann_worker
        )

    assert snapshot is not None
    assert snapshot.injected is True
    assert snapshot.env == {"PYTHONHASHSEED": "0"}
    assert snapshot.args[0] == "--kv-transfer-config"
    assert json.loads(snapshot.args[1]) == {
        "kv_connector": "LMCacheMPConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "lmcache.mp.host": "grpc://127.0.0.1",
            "lmcache.mp.port": 9000,
            "lmcache.mp.mp_transfer_mode": "auto",
            "lmcache.mp.use_vmm_api": False,
        },
    }
    assert snapshot.args[2:] == ["--shutdown-timeout", "20"]

    older = shared_cache_model()
    older.backend_version = "0.32.0"
    with patch_lookups(managed_cache_service(provider_version="0.5.9")):
        degraded = await resolve_instance_cache_config(
            MagicMock(), older, worker=cann_worker
        )
    assert degraded is not None
    assert degraded.injected is False
    assert ">=0.34.0" in degraded.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family,version,shared_argument",
    [
        (BackendEnum.VLLM, "0.26.0", "--kv-transfer-config"),
        (BackendEnum.VLLM, None, "--kv-transfer-config"),
        (BackendEnum.SGLANG, "0.5.13", "--enable-lmcache"),
        (BackendEnum.VLLM, "nightly", "--kv-transfer-config"),
        (BackendEnum.VLLM, "0.20.0", "--kv-transfer-config"),
        (BackendEnum.VLLM, "0.23.0-custom", "--kv-transfer-config"),
        (BackendEnum.SGLANG, "26.0.0", "--enable-lmcache"),
    ],
)
async def test_scoped_role_family_resolves_and_supplies_worker_cache_arguments(
    monkeypatch, family, version, shared_argument
):
    from gpustack.worker.backends.sglang import SGLangServer
    from gpustack.worker.backends.vllm import VLLMServer

    model = shared_cache_model()
    model.backend = BackendEnum.VLLM
    model.owner_principal_id = 42
    model.roles = [
        RoleSpec(
            name="prefill",
            backend="community-engine",
            backend_version=version,
            image_name="community/engine:custom" if version else None,
        ),
        RoleSpec(name="decode", extended_kv_cache=ExtendedKVCacheConfig(enabled=False)),
    ]
    definitions = AsyncMock(
        return_value=[
            InferenceBackend(
                backend_name="community-engine",
                backend_family=family,
                owner_principal_id=42,
                default_version="0.26.0",
                version_configs=VersionConfigDict.model_validate(
                    {"0.26.0": {"image_name": "community/engine:custom"}}
                ),
            ),
            InferenceBackend(
                backend_name="community-engine",
                backend_family=(
                    BackendEnum.VLLM
                    if family == BackendEnum.SGLANG
                    else BackendEnum.SGLANG
                ),
                owner_principal_id=99,
            ),
        ]
    )
    monkeypatch.setattr(InferenceBackend, "cached_all", definitions)
    worker = SimpleNamespace(
        id=2,
        ip="10.0.0.5",
        deleted_at=None,
        status=SimpleNamespace(gpu_devices=[SimpleNamespace(type="cuda")]),
    )
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(), model, worker=worker, role="prefill"
        )
        assert (
            await resolve_instance_cache_config(
                MagicMock(), model, worker=worker, role="decode"
            )
            is None
        )

    assert model.backend == BackendEnum.VLLM
    assert model.roles[0].backend == "community-engine"
    assert model.roles[0].backend_version == version
    assert definitions.await_count == 1
    server_class = VLLMServer if family == BackendEnum.VLLM else SGLangServer
    server = server_class.__new__(server_class)
    server._model = role_effective_model(model, "prefill")
    server._model_instance = SimpleNamespace(cache_config=snapshot)
    server.inference_backend = definitions.return_value[0]
    image, selected_version = server._resolve_image()
    assert image == "community/engine:custom"
    assert selected_version == ("0.26.0" if version is None else None)
    assert server._resolved_image_dependencies is None
    args = (
        server._build_extended_kv_cache_arguments(None)
        if family == BackendEnum.VLLM
        else server._get_hicache_arguments()
    )
    if shared_argument:
        assert snapshot.injected
        assert snapshot.env == {"PYTHONHASHSEED": "0"}
        assert shared_argument in args
        assert args == snapshot.args
    else:
        assert not snapshot.injected
        assert "cannot verify" in snapshot.reason.lower()
        assert not args


@pytest.mark.asyncio
async def test_resolve_per_node_pending_before_scheduling():
    """per_node attaches node-local only, so a pre-scheduling resolve
    (no worker yet) yields an explicit pending snapshot; the scheduler
    re-resolves once the instance has a worker."""
    model = shared_cache_model()
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.injected is False
    assert "resolves with the instance's worker" in snapshot.reason


@pytest.mark.asyncio
async def test_resolve_managed_ignores_lagging_aggregate_state():
    """The managed decision rides on instances, not the service-level
    aggregate: a RUNNING instance serves even while the aggregate lags."""
    model = shared_cache_model()
    service = managed_cache_service(state=CacheServiceStateEnum.PENDING)
    with patch_lookups(service):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is True
    assert snapshot.endpoint == CacheServiceEndpoint(
        host="127.0.0.1", port=9000, params={"locality": "node_local"}
    )


@pytest.mark.asyncio
async def test_resolve_degrades_without_running_instance():
    model = shared_cache_model()
    instances = [
        cache_service_instance(state=CacheServiceStateEnum.PENDING),
        cache_service_instance(id=12, worker_id=3, state=CacheServiceStateEnum.ERROR),
    ]
    with patch_lookups(managed_cache_service(), instances=instances):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.injected is False
    assert "no running instance" in snapshot.reason
    assert snapshot.cache_service_name == "lmcache-svc"


@pytest.mark.asyncio
async def test_resolve_prefers_instance_on_model_worker():
    """A per-node deployment should keep the engine attached to the cache
    server on its own node when that one is RUNNING."""
    model = shared_cache_model()
    instances = [
        cache_service_instance(id=11, worker_id=2, port=9000),
        cache_service_instance(id=12, worker_id=3, port=9001),
    ]
    workers = {
        2: SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        3: SimpleNamespace(id=3, ip="10.0.0.6", deleted_at=None),
    }
    model_worker = SimpleNamespace(id=3, ip="10.0.0.6", deleted_at=None)
    with (
        patch(
            "gpustack.server.cache_services.CacheService.one_by_id",
            AsyncMock(return_value=managed_cache_service()),
        ),
        patch(
            "gpustack.server.cache_services.Worker.one_by_id",
            AsyncMock(side_effect=lambda session, id: workers.get(id)),
        ),
        patch(
            "gpustack.server.cache_services.CacheServiceInstance.all_by_fields",
            AsyncMock(return_value=instances),
        ),
    ):
        snapshot = await resolve_instance_cache_config(
            MagicMock(), model, worker=model_worker
        )

    assert snapshot.injected is True
    assert snapshot.endpoint == CacheServiceEndpoint(
        host="127.0.0.1", port=9001, params={"locality": "node_local"}
    )
    # Same-node attach may negotiate the CUDA-IPC zero-copy path.
    assert any('"lmcache.mp.mp_transfer_mode":"auto"' in arg for arg in snapshot.args)


@pytest.mark.asyncio
async def test_resolve_passes_worker_framework_to_injection():
    """The engine worker's accelerator framework reaches the injection
    lookup, so a provider can scope an integration entry per framework
    (e.g. a cann-specific vLLM contract)."""
    model = shared_cache_model()
    model_worker = SimpleNamespace(
        id=2,
        ip="10.0.0.5",
        deleted_at=None,
        status=SimpleNamespace(gpu_devices=[SimpleNamespace(type="cann")]),
    )
    captured = {}

    def fake_render_injection(provider, backend, params, framework=None):
        captured["framework"] = framework
        return {}, [], {}

    with (
        patch_lookups(managed_cache_service()),
        patch(
            "gpustack.server.cache_services.render_injection",
            side_effect=fake_render_injection,
        ),
    ):
        snapshot = await resolve_instance_cache_config(
            MagicMock(), model, worker=model_worker
        )

    assert snapshot.injected is True
    assert captured["framework"] == "cann"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_parameters",
    [
        # every legal backend_parameters spelling of the same override —
        # the contract is a semantically concatenated argv, so detection
        # must flatten exactly like the worker does
        ["--kv-transfer-config", '{"kv_connector":"MyConnector"}'],
        ['--kv-transfer-config={"kv_connector":"MyConnector"}'],
        ['--kv-transfer-config {"kv_connector":"MyConnector"}'],
        ['--max-model-len 8192 --kv-transfer-config {"kv_connector":"MyConnector"}'],
    ],
)
async def test_resolve_marks_user_kv_transfer_override_as_takeover(
    backend_parameters,
):
    """A user-supplied connector-slot parameter is a deliberate escape
    hatch (user args win the single-value flag), but never a silent one:
    the snapshot degrades with a takeover reason and none of the
    injection applies — the user owns the whole connector wiring."""
    model = shared_cache_model()
    model.backend_parameters = backend_parameters
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is False
    assert "takes over the KV connector" in snapshot.reason
    assert not snapshot.args
    assert not snapshot.env


@pytest.mark.asyncio
async def test_resolve_degrades_when_engine_version_below_floor():
    """Existing models bypass creation-time validation, so the resolver
    re-checks the integration's version floor: an engine below it would
    crash on injected args (e.g. --shutdown-timeout) — degrading keeps
    it running, just without the cache."""
    model = shared_cache_model()
    model.backend_version = "0.24.1"
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is False
    assert "outside the cache provider's supported" in snapshot.reason
    assert not snapshot.args


@pytest.mark.asyncio
async def test_resolve_degrades_when_instance_spans_workers():
    """The distributed permission flag rides on most vLLM/SGLang models;
    only an instance actually placed across workers conflicts with the
    per_node providers' node-local contract — decided here with the real
    placement, and degrading keeps the engine running without the
    cache."""
    model = shared_cache_model()
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            spans_workers=True,
        )

    assert snapshot.injected is False
    assert "spans multiple workers" in snapshot.reason
    assert not snapshot.args


@pytest.mark.asyncio
async def test_resolve_per_node_degrades_without_node_local_instance():
    """per_node never attaches across nodes: the engine-driven copy path
    measures slower than running without the cache, and a silent
    fallback would funnel every uncovered engine onto one instance —
    so a worker without a RUNNING cache instance degrades explicitly."""
    model = shared_cache_model()
    instances = [
        cache_service_instance(id=11, worker_id=2, state=CacheServiceStateEnum.ERROR),
        cache_service_instance(id=12, worker_id=3, port=9001),
    ]
    with patch_lookups(
        managed_cache_service(),
        worker=SimpleNamespace(id=3, ip="10.0.0.6", deleted_at=None),
        instances=instances,
    ):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is False
    assert "No running cache instance on worker" in snapshot.reason


@pytest.mark.asyncio
async def test_resolve_degrades_when_service_missing():
    model = shared_cache_model()
    with patch_lookups(None):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.injected is False
    assert snapshot.cache_service_id == 5
    assert "not found" in snapshot.reason


@pytest.mark.asyncio
async def test_resolve_degrades_when_instance_worker_missing():
    model = shared_cache_model()
    with patch_lookups(managed_cache_service(), worker=None):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.injected is False
    assert "worker" in snapshot.reason


def cluster_attach_provider() -> CacheProvider:
    """A pool engines reach over the network: its endpoint is one address
    for the whole cluster, not one per node."""
    return CacheProvider(
        name="Pool",
        attach_locality="cluster",
        default_image="repo/pool:v1",
        versions={"v1.0": {}},
        inference_backend_integrations=[
            {
                "backend": "vLLM",
                "injection": {
                    "kv_transfer_config": {
                        "kv_connector": "PoolStoreConnector",
                        "kv_connector_extra_config": {
                            "master_server_address": "{{host}}:{{port}}"
                        },
                    }
                },
            }
        ],
    )


@pytest.mark.asyncio
async def test_resolve_cluster_attach_provider_serves_spanning_instances():
    """Node-locality is the per_node providers' contract, not a
    shared-cache property: a pool engines reach over the network serves
    multi-worker instances by design — every subordinate worker's engine
    reaches the same endpoint."""
    model = shared_cache_model()
    instance_worker = SimpleNamespace(id=7, ip="10.0.0.7", deleted_at=None)
    pool_worker = SimpleNamespace(id=9, ip="10.0.0.9", deleted_at=None)
    with (
        patch(
            "gpustack.server.cache_services.get_cache_provider",
            return_value=cluster_attach_provider(),
        ),
        patch_lookups(
            managed_cache_service(provider_name="Pool", provider_version="v1.0"),
            worker=pool_worker,
            instances=[cache_service_instance(worker_id=9, port=50051, component="")],
        ),
    ):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=instance_worker,
            spans_workers=True,
        )

    assert snapshot.injected is True
    assert '"kv_connector":"PoolStoreConnector"' in snapshot.args[1]
    assert '"master_server_address":"10.0.0.9:50051"' in snapshot.args[1]


@pytest.mark.asyncio
async def test_resolve_safe_degrades_on_unexpected_error():
    model = shared_cache_model()
    with patch(
        "gpustack.server.cache_services.CacheService.one_by_id",
        AsyncMock(side_effect=RuntimeError("db down")),
    ):
        snapshot = await resolve_instance_cache_config_safe(MagicMock(), model)

    assert snapshot is not None
    assert snapshot.injected is False
    assert snapshot.cache_service_id == 5
    assert "db down" in snapshot.reason


@pytest.mark.asyncio
async def test_resolve_safe_returns_none_without_shared_cache():
    model = new_model(1, "m", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    assert await resolve_instance_cache_config_safe(MagicMock(), model) is None


@pytest.mark.asyncio
async def test_resolve_degrades_for_unknown_provider():
    model = shared_cache_model()
    service = managed_cache_service(provider_name="no-such-provider")
    with patch_lookups(service):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.injected is False
    assert "no-such-provider" in snapshot.reason


@pytest.mark.asyncio
async def test_resolve_chunk_size_is_service_scoped():
    # extended_kv_cache.chunk_size is in-process vocabulary; in shared
    # mode the service value is the single source, so the engine always
    # chunks the way the cache server does — a deployment-side value
    # (e.g. residue from switching modes) must not leak in.
    model = shared_cache_model(chunk_size=512)
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.chunk_size == 256

    model = shared_cache_model(chunk_size=None)
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(MagicMock(), model)

    assert snapshot.chunk_size == 256


def tcp_provider():
    return CacheProvider(
        custom_version=True,
        name="tcp-provider",
        health_check=CacheProviderHealthCheck(scheme="tcp"),
    )


def http_provider(path=None, target="port"):
    return CacheProvider(
        custom_version=True,
        name="http-provider",
        health_check=CacheProviderHealthCheck(scheme="http", path=path, target=target),
    )


# --- the floor a composed connector needs ---------------------------------- #


def disaggregated_shared_cache_model(backend_version):
    from gpustack.schemas.models import DisaggregationSpec, PDModeEnum

    model = shared_cache_model()
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL)
    model.backend_version = backend_version
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,version",
    [
        (BackendEnum.VLLM, "0.24.1"),
        (BackendEnum.VLLM, "0.25.3"),
        (BackendEnum.VLLM, "0.26.0"),
        (BackendEnum.VLLM, "0.25.3-custom"),
        (BackendEnum.VLLM, None),
        ("community-vllm", "nightly"),
    ],
)
async def test_pd_explicit_engine_ranges_do_not_drop_requested_cache(
    monkeypatch, backend, version
):
    model = disaggregated_shared_cache_model(version)
    model.backend = backend
    if backend != BackendEnum.VLLM:
        monkeypatch.setattr(
            InferenceBackend,
            "cached_all",
            AsyncMock(
                return_value=[
                    InferenceBackend(
                        backend_name=backend, backend_family=BackendEnum.VLLM
                    )
                ]
            ),
        )
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="prefill",
        )

    assert snapshot.injected is True
    assert snapshot.args


@pytest.mark.asyncio
async def test_the_composed_floor_admits_the_version_that_carries_the_fix():
    model = disaggregated_shared_cache_model("0.26.0")
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="prefill",
        )

    assert snapshot.injected is True


@pytest.mark.asyncio
async def test_the_composed_floor_is_not_applied_to_sglang():
    """SGLang attaches through --enable-lmcache and a config file, nowhere near
    MultiConnector — and its own version numbers are all below 0.26.0, so a
    floor applied to the wrong backend would disable the cache outright."""
    model = disaggregated_shared_cache_model("0.5.13")
    model.backend = "SGLang"
    model.disaggregation.mode = "sglang-mooncake"
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="prefill",
        )

    assert snapshot.injected is True


@pytest.mark.asyncio
async def test_the_composed_floor_does_not_apply_without_disaggregation():
    """Nothing else writes the connector flag, so there is no composition to be
    too old for — the integration's own floor is the only one that applies."""
    model = shared_cache_model()
    model.backend_version = "0.25.3"
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is True


# --- the side that already loads KV must not take a second loader ---------- #


@pytest.mark.asyncio
async def test_decode_shared_lmcache_is_not_injected():
    model = disaggregated_shared_cache_model("0.27.1")
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="decode",
        )

    assert not snapshot.injected
    assert not snapshot.args
    assert "does not support LMCache on role 'decode'" in snapshot.reason
    assert snapshot.reason.endswith("instance starts without shared KV cache")


@pytest.mark.asyncio
async def test_the_other_role_keeps_its_cache():
    """Standing down is per role, not per deployment: prefill is where the
    reuse pays and it is unaffected."""
    model = disaggregated_shared_cache_model("0.27.1")
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="prefill",
        )

    assert snapshot.injected is True


@pytest.mark.asyncio
async def test_a_sglang_pair_takes_a_cache_on_both_roles():
    """SGLang attaches through --enable-lmcache and a config file, never
    composing into the PD connector's flag, so neither role ends up with two
    loaders — verified on a live pair."""
    model = disaggregated_shared_cache_model("0.5.13")
    model.backend = "SGLang"
    model.disaggregation.mode = "sglang-mooncake"
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="decode",
        )

    assert snapshot.injected is True


@pytest.mark.asyncio
async def test_a_non_disaggregated_model_is_untouched():
    """Nothing else writes the connector flag, so a lone cache connector is the
    only loader and the rule must not fire."""
    model = shared_cache_model()
    model.backend_version = "0.27.1"
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
        )

    assert snapshot.injected is True


# --- which sides of a disaggregated pair take a cache ---------------------- #


@pytest.mark.asyncio
async def test_a_role_that_takes_no_cache_resolves_to_nothing():
    """Attaching a shared cache to prefill alone is a normal disaggregated
    configuration — it is the side where it pays. Reading the deployment's own
    value for every member would hand the whole group whatever the model said,
    which is the opposite of what the per-role override asked for."""
    from gpustack.schemas.models import (
        DisaggregationSpec,
        ExtendedKVCacheConfig,
        KVCacheModeEnum,
        PDModeEnum,
        RoleSpec,
    )

    model = new_model(1, "m", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL)
    model.roles = [
        RoleSpec(
            name="prefill",
            extended_kv_cache=ExtendedKVCacheConfig(
                enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=7
            ),
        ),
        RoleSpec(name="decode"),
    ]

    assert (
        await resolve_instance_cache_config(MagicMock(), model, role="decode") is None
    )


@pytest.mark.asyncio
async def test_a_role_only_cache_is_resolved_for_that_role():
    """The mirror of the above: the Model declares none, so a resolver reading
    the Model would find nothing for the role that asked for one."""
    from gpustack.schemas.models import (
        DisaggregationSpec,
        ExtendedKVCacheConfig,
        KVCacheModeEnum,
        PDModeEnum,
        RoleSpec,
    )

    model = new_model(1, "m", huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct")
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL)
    model.roles = [
        RoleSpec(
            name="prefill",
            extended_kv_cache=ExtendedKVCacheConfig(
                enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=None
            ),
        ),
        RoleSpec(name="decode"),
    ]

    snapshot = await resolve_instance_cache_config(MagicMock(), model, role="prefill")

    assert snapshot is not None
    # No service id on the role, so it degrades rather than silently skipping.
    assert snapshot.injected is False


@pytest.mark.asyncio
async def test_decode_shared_lmcache_is_refused_even_on_a_recent_engine():
    model = disaggregated_shared_cache_model("0.29.0")
    with patch_lookups(managed_cache_service(provider_version="0.5.4")):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="decode",
        )
    assert not snapshot.injected
    assert not snapshot.args
    assert "decode" in snapshot.reason
    assert snapshot.reason.endswith("instance starts without shared KV cache")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode_available,message",
    [(True, "does not support cache provider"), (False, "Unknown PD mode")],
)
async def test_pd_mode_rejects_an_incompatible_provider_at_resolution(
    monkeypatch, mode_available, message
):
    model = disaggregated_shared_cache_model("0.29.0")
    model.disaggregation.mode = "vllm-mooncake"
    if not mode_available:
        monkeypatch.setattr(
            "gpustack.server.cache_services.get_pd_mode", lambda _: None
        )
    with patch_lookups(managed_cache_service(provider_version="0.5.4")):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role="prefill",
        )
    assert not snapshot.injected
    assert not snapshot.args
    assert message in snapshot.reason
    assert snapshot.reason.endswith("instance starts without shared KV cache")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,engine,role,store_role",
    [
        ("vllm-mooncake", "0.29.0", "prefill", "kv_both"),
        ("vllm-mooncake", "0.29.0", "decode", "kv_consumer"),
        ("vllm-mooncake", "0.27.1", "decode", "kv_consumer"),
        ("vllm-mooncake", "0.27.1-custom", "prefill", "kv_both"),
        ("vllm-ascend-mooncake", "0.23.0", "prefill", "kv_producer"),
        ("vllm-ascend-mooncake", "0.23.0", "decode", "kv_consumer"),
        ("vllm-ascend-mooncake", "0.20.2", "prefill", "kv_producer"),
    ],
)
async def test_mooncake_store_role_follows_mode_recipe(mode, engine, role, store_role):
    provider = CacheProvider(
        name="Mooncake",
        custom_version=True,
        inference_backend_integrations=[
            CacheProviderIntegration(
                backend="vLLM",
                injection=CacheProviderInjection(
                    kv_transfer_config=CacheProviderKVTransferConfig(
                        kv_connector="MooncakeStoreConnector", kv_role="kv_both"
                    )
                ),
            )
        ],
    )
    model = disaggregated_shared_cache_model(engine)
    model.disaggregation.mode = mode
    with (
        patch_lookups(
            managed_cache_service(provider_name="Mooncake", provider_version="0.3.10"),
            instances=[cache_service_instance(component="")],
        ),
        patch(
            "gpustack.server.cache_services.get_cache_provider",
            AsyncMock(return_value=provider),
        ),
    ):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            role=role,
        )
    assert snapshot.injected, snapshot.reason
    assert json.loads(snapshot.args[1])["kv_role"] == store_role
    assert (
        provider.integration_for("vLLM").injection.kv_transfer_config.kv_role
        == "kv_both"
    )


@pytest.mark.parametrize("has_integration", [False, True])
def test_pd_store_settings_cannot_be_silently_ignored(has_integration):
    from gpustack.server.cache_services import _pd_cache_configuration

    provider = CacheProvider(
        name="Mooncake",
        custom_version=True,
        inference_backend_integrations=(
            [
                CacheProviderIntegration(
                    backend="vLLM",
                    injection=CacheProviderInjection(
                        args=["--cache-host", "localhost"]
                    ),
                )
            ]
            if has_integration
            else []
        ),
    )
    model = disaggregated_shared_cache_model("0.29.0")
    model.disaggregation.mode = "vllm-mooncake"
    original = provider.model_dump()
    _, _, reason = _pd_cache_configuration(model, provider, "vLLM", None, "decode")
    assert reason is not None
    assert "Store connector" in reason
    assert provider.model_dump() == original


def test_pd_empty_store_settings_allow_argument_based_cache_integration():
    from gpustack.server.cache_services import _pd_cache_configuration

    provider = CacheProvider(
        name="LMCache",
        custom_version=True,
        inference_backend_integrations=[
            CacheProviderIntegration(
                backend="SGLang",
                injection=CacheProviderInjection(args=["--enable-lmcache"]),
            )
        ],
    )
    model = disaggregated_shared_cache_model("0.5.13")
    model.backend = "SGLang"
    model.disaggregation.mode = "sglang-mooncake"
    result, _, reason = _pd_cache_configuration(
        model, provider, "SGLang", None, "prefill"
    )
    assert reason is None
    assert result.integration_for("SGLang").injection.args == ["--enable-lmcache"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,mode", [("vLLM", "vllm-mooncake"), ("SGLang", "sglang-mooncake")]
)
async def test_router_never_attaches_the_models_shared_cache(backend, mode):
    from gpustack.schemas.models import RoleSpec

    model = disaggregated_shared_cache_model("0.29.0")
    model.backend = backend
    model.disaggregation.mode = mode
    model.roles = [
        RoleSpec(name="prefill"),
        RoleSpec(name="decode"),
        RoleSpec(name="router"),
    ]
    with patch_lookups(managed_cache_service()):
        assert (
            await resolve_instance_cache_config(MagicMock(), model, role="router")
            is None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved,mandate,injected",
    [
        ("warn", "strict", True),
        ("strict", "warn", False),
        (None, "warn", True),
        (None, "strict", False),
    ],
)
async def test_cache_refresh_follows_placement(
    config, monkeypatch, caplog, saved, mandate, injected
):
    from gpustack.schemas.models import ModelInstanceStateEnum
    from gpustack.server import controllers
    from gpustack.server.services import ModelInstanceService
    from gpustack.validation.scheduler import EngineValidation
    from tests.utils.model import new_model_instance

    monkeypatch.setattr(config, "scheduler_validation", mandate)
    model = shared_cache_model()
    model.backend_version = "0.24.1"
    model.env = {"API_KEY": model.backend_version}
    issue = "outside the cache provider's supported"
    service = managed_cache_service()
    worker = SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None)
    instance = new_model_instance(31, "test", model.id, worker_id=worker.id)
    if saved:
        instance.scheduler_validation_result = EngineValidation(
            mode=saved, warnings=["placement rule"] if saved == "warn" else []
        )
    monkeypatch.setattr(
        controllers.Model, "all_by_fields", AsyncMock(return_value=[model])
    )
    monkeypatch.setattr(
        controllers.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        controllers.ModelInstance, "all_by_fields", AsyncMock(return_value=[instance])
    )
    update = AsyncMock()
    monkeypatch.setattr(ModelInstanceService, "update", update)
    controller = controllers.CacheServiceController(MagicMock())
    session = AsyncMock()
    instance.state = ModelInstanceStateEnum.DOWNLOADING
    with patch_lookups(service, worker=worker, instances=[]):
        await controller._refresh_attached_snapshots(session, service)
        assert not instance.cache_config.injected
        assert issue not in caplog.text
    update.reset_mock()
    with patch_lookups(service, worker=worker):
        await controller._refresh_attached_snapshots(session, service)
        assert instance.cache_config.injected is injected
        assert caplog.text.count(issue) == int(injected)
        assert model.backend_version not in caplog.text
        if saved == "warn":
            warnings = instance.scheduler_validation_result.warnings
            assert len(warnings) == 2 and warnings[0] == "placement rule"
            assert issue in warnings[1] and model.backend_version not in warnings[1]
        caplog.clear()
        await controller._refresh_attached_snapshots(session, service)
        update.assert_awaited_once()
        assert issue not in caplog.text

        instance.state = ModelInstanceStateEnum.RUNNING
        # The running engine's original decision is immutable even when a
        # newly resolved version would add another warning.
        model.backend_version = "0.23.0"
        decision = instance.scheduler_validation_result
        if decision:
            decision = decision.model_copy(deep=True)
        await controller._refresh_attached_snapshots(session, service)
        assert instance.cache_config.endpoint_live is not False
        assert controller._CACHE_READY_HINT not in (instance.cache_config.reason or "")
        assert issue not in caplog.text
        update.assert_awaited_once()

    assert instance.scheduler_validation_result == decision


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved,preference,mandate,expected",
    [
        ("warn", "warn", "strict", "strict"),
        ("strict", "strict", "warn", "warn"),
        ("warn", None, None, "strict"),
        ("strict", "warn", None, "warn"),
    ],
)
async def test_managed_rebind_uses_new_cache_policy(
    config, monkeypatch, caplog, saved, preference, mandate, expected
):
    from gpustack.server.services import ModelInstanceService
    from gpustack.validation.scheduler import EngineValidation
    from tests.utils.model import new_model_instance

    monkeypatch.setattr(config, "scheduler_validation", mandate)
    monkeypatch.setattr(
        "gpustack.utils.model_source.get_draft_model_source",
        AsyncMock(return_value=None),
    )
    model = shared_cache_model()
    model.backend_version = "0.24.1"
    model.scheduler_validation = preference
    model.env = {"API_KEY": model.backend_version}
    instance = new_model_instance(31, "test", model.id, worker_id=2)
    instance.scheduler_validation_result = EngineValidation(
        mode=saved, warnings=["old configuration"] if saved == "warn" else []
    )
    service = ModelInstanceService(AsyncMock())
    with patch_lookups(managed_cache_service()):
        rebound = await service._managed_restart_configuration(
            instance, model, backend_family=BackendEnum.VLLM
        )

    assert rebound["cache_config"].injected is (expected == "warn")
    decision = rebound["scheduler_validation_result"]
    assert decision.mode == expected
    issue = "outside the cache provider's supported"
    if expected == "warn":
        assert len(decision.warnings) == 1 and issue in decision.warnings[0]
        assert caplog.text.count(issue) == 1
        assert model.backend_version not in decision.warnings[0]
        assert model.backend_version not in caplog.text
    else:
        assert not decision.warnings
        assert issue not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", [False, True])
async def test_warn_keeps_requested_cache_injection_below_engine_floor(
    placement, caplog
):
    from gpustack.validation.scheduler import EngineValidation

    model = shared_cache_model()
    model.backend_version = "0.24.1"
    model.scheduler_validation = "warn"
    validation = EngineValidation.for_model(model) if placement else None
    with patch_lookups(managed_cache_service()):
        snapshot = await resolve_instance_cache_config(
            MagicMock(),
            model,
            worker=SimpleNamespace(id=2, ip="10.0.0.5", deleted_at=None),
            validation=validation,
        )
    assert snapshot.injected and snapshot.args
    issue = "outside the cache provider's supported"
    if placement:
        assert len(validation.warnings) == 1 and issue in validation.warnings[0]
        assert issue not in caplog.text
    else:
        assert caplog.text.count(issue) == 1
        assert "10.0.0.5" not in caplog.text
