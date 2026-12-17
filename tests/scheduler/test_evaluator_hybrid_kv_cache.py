"""Compatibility reporting for hybrid-attention models and extended KV cache.

``evaluate_hybrid_model_kv_cache`` answers the check the UI runs before a
deploy. It is a warning the user may deploy through, so what it stays silent
about matters as much as what it reports: vLLM's local offload connector
supports hybrid models natively and needs no warning, while a shared LMCache
service is reported only until it carries the settings a hybrid model needs.
"""

import types
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import evaluator
from gpustack.schemas.cache_providers import (
    CacheProvider,
    CacheProviderComponent,
    CacheProviderIntegration,
)
from gpustack.schemas.cache_services import CacheServiceConfig
from gpustack.schemas.model_evaluations import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    ExtendedKVCacheConfig,
    KVCacheModeEnum,
    RoleSpec,
    SourceEnum,
)

HYBRID_CONFIG = types.SimpleNamespace(
    layer_types=["linear_attention", "full_attention"]
)
PLAIN_CONFIG = types.SimpleNamespace(architectures=["LlamaForCausalLM"])

OWNER = 42


@pytest.mark.asyncio
@pytest.mark.parametrize("role_only", [False, True])
async def test_hybrid_verdict_checks_the_effective_vllm_family(monkeypatch, role_only):
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service()
    model = _model(_shared(service.id), backend="community-vllm")
    if role_only:
        model.backend = BackendEnum.SGLANG
        model.extended_kv_cache = None
        model.roles = [
            RoleSpec(
                name="prefill",
                backend="community-vllm",
                extended_kv_cache=_shared(service.id),
            ),
            RoleSpec(name="decode"),
        ]
    backend_families = {"community-vllm": BackendEnum.VLLM}

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, [_worker("nvidia")], service, backend_families=backend_families
    )

    assert not compatible
    assert evaluator.LMCACHE_HYBRID_SERVICE_NOTE in messages[0]


def _model(
    ext,
    backend=BackendEnum.VLLM,
    gpu_ids=None,
    owner_principal_id=OWNER,
    backend_version=None,
):
    return ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3.5-0.8B",
        name="qwen3-5",
        backend=backend,
        backend_version=backend_version,
        extended_kv_cache=ext,
        owner_principal_id=owner_principal_id,
        gpu_selector=({"gpu_ids": gpu_ids} if gpu_ids is not None else None),
    )


def _local():
    return ExtendedKVCacheConfig(enabled=True, ram_size=20)


def _shared(cache_service_id=9):
    return ExtendedKVCacheConfig(
        enabled=True, mode=KVCacheModeEnum.SHARED, cache_service_id=cache_service_id
    )


def _worker(*vendors, name="worker-1", runtime_version=None, labels=None):
    return types.SimpleNamespace(
        name=name,
        labels=labels,
        status=types.SimpleNamespace(
            gpu_devices=[
                types.SimpleNamespace(
                    vendor=vendor,
                    arch_family=None,
                    runtime_version=runtime_version,
                    type="cann" if vendor == "ascend" else "cuda",
                    index=index,
                )
                for index, vendor in enumerate(vendors)
            ]
        ),
    )


def _service(
    config=None, name="lmcache", provider_name="LMCache", owner_principal_id=OWNER
):
    return types.SimpleNamespace(
        id=9,
        name=name,
        deleted_at=None,
        owner_principal_id=owner_principal_id,
        provider_name=provider_name,
        config=config,
    )


def _provider(name="LMCache"):
    return CacheProvider(
        name=name,
        custom_version=True,
        components={"server": CacheProviderComponent(attach_endpoint=True)},
        inference_backend_integrations=[CacheProviderIntegration(backend="vLLM")],
    )


def _patch_config(monkeypatch, config=HYBRID_CONFIG, raises=None):
    async def fetch(
        model, workers=None, trust_remote_code=False, *, backend_family=None
    ):
        if raises is not None:
            raise raises
        return config

    monkeypatch.setattr(evaluator, "get_pretrained_config_with_workers", fetch)


def _patch_provider(monkeypatch, provider=None, missing=False):
    async def lookup(_session, name=None):
        if missing:
            return None
        return provider if provider is not None else _provider()

    monkeypatch.setattr(evaluator, "get_cache_provider", lookup)


def _patch_config_unreachable(monkeypatch):
    async def unreachable(*_args, **_kwargs):
        raise AssertionError("a deployment with no verdict to give must not read")

    monkeypatch.setattr(evaluator, "get_pretrained_config_with_workers", unreachable)


def _patch_query(monkeypatch, row):
    """Answer like the database: a row only comes back when it matches every
    condition the query carries, so a scope left out of the query is a scope
    the test does not see applied."""

    async def query(_session, fields, options=None):
        if row is None:
            return None
        if any(getattr(row, key, None) != value for key, value in fields.items()):
            return None
        return row

    monkeypatch.setattr(evaluator.CacheService, "one_by_fields", query)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ext",
    [None, ExtendedKVCacheConfig(enabled=False)],
    ids=["absent", "disabled"],
)
async def test_cache_not_enabled_reports_nothing(monkeypatch, ext):
    _patch_config(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(ext), [_worker("nvidia")]
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_plain_model_reports_nothing(monkeypatch):
    _patch_config(monkeypatch, PLAIN_CONFIG)
    _patch_provider(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], _service()
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_unreadable_config_reports_nothing(monkeypatch):
    """A gated repo or an offline hub must not turn into a claim about the
    model's architecture."""
    _patch_config(monkeypatch, raises=ValueError("no config"))
    _patch_provider(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], _service()
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vendor, backend_version",
    [
        ("nvidia", "0.33.0"),
        ("nvidia", "0.34.0"),
        ("amd", "0.33.0"),
        ("amd", "0.34.0"),
        ("ascend", "0.23.0"),
        ("ascend", None),
    ],
)
async def test_local_mode_on_simple_cpu_offload_reports_nothing(
    monkeypatch, vendor, backend_version
):
    """vLLM local extended KV cache uses SimpleCPUOffloadConnector on Ascend
    and on CUDA/ROCm >= 0.33.0, which supports vLLM's hybrid memory allocator."""
    _patch_config_unreachable(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_local(), backend_version=backend_version), [_worker(vendor)]
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_local_mode_on_legacy_lmcache_version_is_refused(monkeypatch):
    """CUDA/ROCm vLLM < 0.33.0 retains LMCacheConnectorV1, which does not
    support vLLM's hybrid memory allocator."""
    _patch_config(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_local(), backend_version="0.32.0"), [_worker("nvidia")]
    )

    assert compatible is False
    assert "cannot run with the local extended KV cache" in messages[0]
    assert "0.33.0" in messages[0]
    assert evaluator.HYBRID_MODEL_DOC_URL in messages[0]


@pytest.mark.asyncio
async def test_local_mode_auto_on_old_cuda_runtime_is_refused_for_hybrid(monkeypatch):
    """Auto on CUDA 12.9 resolves to vLLM 0.32.0 (< 0.33.0, legacy LMCache)."""
    _patch_config(monkeypatch)
    worker = _worker(
        "nvidia", runtime_version="12.9", labels={"os": "linux", "arch": "amd64"}
    )

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_local(), backend_version=None), [worker]
    )

    assert compatible is False
    assert "cannot run with the local extended KV cache" in messages[0]


@pytest.mark.asyncio
async def test_local_mode_auto_without_runtime_version_uses_runner_fallback(
    monkeypatch,
):
    """Missing runtime_version still resolves via runner fallback so hybrid
    models targeting a single 0.32.0 runner cannot bypass the LMCache check."""
    from types import SimpleNamespace
    import gpustack.schemas.runner_source as runner_source

    _patch_config(monkeypatch)
    single_runner = SimpleNamespace(
        versions=[
            SimpleNamespace(
                version="12.9",
                variants=[
                    SimpleNamespace(
                        services=[
                            SimpleNamespace(
                                versions=[SimpleNamespace(version="0.32.0")]
                            )
                        ]
                    )
                ],
            )
        ]
    )
    monkeypatch.setattr(
        runner_source, "merged_backend_runners", lambda *_, **__: [single_runner]
    )
    worker = _worker(
        "nvidia", runtime_version=None, labels={"os": "linux", "arch": "amd64"}
    )

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_local(), backend_version=None), [worker]
    )

    assert compatible is False
    assert "cannot run with the local extended KV cache" in messages[0]


@pytest.mark.asyncio
async def test_local_mode_with_another_backend_reports_nothing(monkeypatch):
    _patch_config(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_local(), backend=BackendEnum.SGLANG), [_worker("nvidia")]
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_shared_mode_reports_an_unconfigured_service(monkeypatch):
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service()

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], service
    )

    assert compatible is False
    assert "lmcache" in messages[0]
    assert evaluator.LMCACHE_HYBRID_SERVICE_NOTE in messages[0]
    assert evaluator.HYBRID_MODEL_DOC_URL in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        CacheServiceConfig(fields={"chunk_size": 544}),
        CacheServiceConfig(parameters={"server": ["--separate-object-groups"]}),
        # The flag belongs to the component engines attach to; on another
        # component it is not what the engine talks to.
        CacheServiceConfig(
            fields={"chunk_size": 544},
            parameters={"coordinator": ["--separate-object-groups"]},
        ),
    ],
    ids=["chunk_size_only", "flag_only", "flag_on_another_component"],
)
async def test_shared_mode_reports_a_half_configured_service(monkeypatch, config):
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service(config)

    compatible, _ = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], service
    )

    assert compatible is False


@pytest.mark.asyncio
async def test_shared_mode_accepts_a_configured_service(monkeypatch):
    """The user already configured the service for a hybrid model; whether
    the chunk size is the right multiple is the engine's to answer."""
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service(
        CacheServiceConfig(
            fields={"chunk_size": 544},
            parameters={"server": ["--separate-object-groups"]},
        )
    )

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], service
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_role_cache_service_configuration_invalidates_the_evaluation(monkeypatch):
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service()
    _patch_query(monkeypatch, service)
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator, "evaluate_model_metadata", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    worker = _worker("nvidia")
    worker.id = 1
    worker.cluster_id = 1
    worker.status.gpu_devices[0].compute_capability = "8.0"
    worker.model_dump = lambda **_: {"id": worker.id}
    claim = evaluator.ResourceClaim(ram=1, vram=1)
    monkeypatch.setattr(
        evaluator,
        "evaluate_group",
        AsyncMock(return_value=evaluator.GroupEvaluation(total=claim)),
    )
    model = _model(None, backend=BackendEnum.SGLANG)
    model.roles = [
        RoleSpec(
            name="prefill",
            backend="community-vllm",
            extended_kv_cache=_shared(service.id),
        ),
        RoleSpec(name="decode"),
    ]
    backend_families = {"community-vllm": BackendEnum.VLLM}

    result = await evaluator.evaluate_model_with_cache(
        None,
        None,
        model,
        [worker],
        [],
        families_by_owner={model.owner_principal_id: backend_families},
    )
    assert not result.compatible
    assert service.name in result.compatibility_messages[0]

    service.config = CacheServiceConfig(
        fields={"chunk_size": 544},
        parameters={"server": ["--separate-object-groups"]},
    )
    result = await evaluator.evaluate_model_with_cache(
        None,
        None,
        model,
        [worker],
        [],
        families_by_owner={model.owner_principal_id: backend_families},
    )
    assert result.compatible
    assert result.resource_claim == claim
    assert len(evaluator.evaluate_cache) == 2


@pytest.mark.asyncio
async def test_another_provider_reports_nothing(monkeypatch):
    """The constraint belongs to LMCache's connector. A provider nobody has
    run against a hybrid model is not guessed about."""
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch, _provider(name="Mooncake"))
    service = _service(provider_name="Mooncake")

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], service
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_shared_mode_with_another_backend_reports_nothing(monkeypatch):
    """SGLang attaches to the same server, but its adapter has not been run
    against a hybrid model."""
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)
    service = _service()

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None,
        _model(_shared(), backend=BackendEnum.SGLANG),
        [_worker("nvidia")],
        service,
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_shared_mode_without_a_service_reports_nothing(monkeypatch):
    """No service attached, or none its Org can see: the deployment is
    rejected on create/update, and this has nothing to add."""
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], None
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_another_orgs_service_is_not_loaded(monkeypatch):
    """Evaluation runs no shared-cache validation of its own, so the Org has
    to be a condition on the query: the verdict carries the service's name,
    and answering at all would tell the caller whether the id exists."""
    _patch_query(monkeypatch, _service(owner_principal_id=OWNER + 1))

    assert await evaluator.visible_cache_service(None, _model(_shared())) is None


@pytest.mark.asyncio
async def test_the_orgs_own_service_is_loaded(monkeypatch):
    service = _service()
    _patch_query(monkeypatch, service)

    assert await evaluator.visible_cache_service(None, _model(_shared())) is service


@pytest.mark.asyncio
async def test_platform_admin_sees_the_service_by_id(monkeypatch):
    """An evaluation with no Org resolved is the platform admin's."""
    service = _service(owner_principal_id=OWNER + 1)
    _patch_query(monkeypatch, service)

    model = _model(_shared(), owner_principal_id=None)

    assert await evaluator.visible_cache_service(None, model) is service


@pytest.mark.asyncio
async def test_a_local_deployment_queries_no_service(monkeypatch):
    def unreachable(*_args, **_kwargs):
        raise AssertionError("a deployment attaching to no service must not query")

    monkeypatch.setattr(evaluator.CacheService, "one_by_fields", unreachable)

    assert await evaluator.visible_cache_service(None, _model(_local())) is None


def test_the_cache_key_follows_what_the_verdict_reads():
    """Everything the message or the verdict reads belongs in the key, or a
    user who acts on a verdict gets it back unchanged until the entry
    expires."""
    base = _service(CacheServiceConfig(fields={"chunk_size": 544}))
    key = evaluator.cache_service_verdict_key(base)

    configured = _service(
        CacheServiceConfig(
            fields={"chunk_size": 544},
            parameters={"server": ["--separate-object-groups"]},
        )
    )
    renamed = _service(CacheServiceConfig(fields={"chunk_size": 544}), name="renamed")
    other_provider = _service(
        CacheServiceConfig(fields={"chunk_size": 544}), provider_name="Mooncake"
    )

    assert key != evaluator.cache_service_verdict_key(configured)
    assert key != evaluator.cache_service_verdict_key(renamed)
    assert key != evaluator.cache_service_verdict_key(other_provider)
    assert evaluator.cache_service_verdict_key(None) is None


def test_the_cache_key_is_stable_for_an_unchanged_service():
    service = _service(CacheServiceConfig(fields={"chunk_size": 544}))

    assert evaluator.cache_service_verdict_key(
        service
    ) == evaluator.cache_service_verdict_key(service)


@pytest.mark.asyncio
async def test_an_unknown_provider_reports_nothing(monkeypatch):
    """A catalog that no longer declares the provider leaves the component
    the parameters belong to unknown. Reading the wrong one would report a
    configured service as unconfigured — the one direction this check must
    not fail in."""
    _patch_config(monkeypatch)
    _patch_provider(monkeypatch, missing=True)
    service = _service(
        CacheServiceConfig(
            fields={"chunk_size": 544},
            parameters={"server": ["--separate-object-groups"]},
        )
    )

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, _model(_shared()), [_worker("nvidia")], service
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, service",
    [
        (_model(_local(), backend=BackendEnum.VLLM), None),
        (_model(_local(), backend=BackendEnum.SGLANG), None),
        (_model(_shared(), backend=BackendEnum.SGLANG), _service()),
        (_model(_shared()), None),
        (_model(_shared()), _service(provider_name="Mooncake")),
        (_model(ExtendedKVCacheConfig(enabled=False)), None),
    ],
    ids=[
        "vllm_local",
        "sglang_local",
        "sglang_shared",
        "no_service",
        "other_provider",
        "disabled",
    ],
)
async def test_a_deployment_with_no_verdict_to_give_reads_no_config(
    monkeypatch, model, service
):
    """The model's config can be a hub round-trip whenever the local cache is
    cold. A deployment these checks can only stay silent about is recognized
    from the spec and the resolved service, before paying for it."""
    _patch_config_unreachable(monkeypatch)
    _patch_provider(monkeypatch)

    compatible, messages = await evaluator.evaluate_hybrid_model_kv_cache(
        None, model, [_worker("nvidia")], service
    )

    assert (compatible, messages) == (True, [])


@pytest.mark.asyncio
async def test_a_failed_service_lookup_reports_the_spec_not_the_request(monkeypatch):
    """Specs are evaluated concurrently over one session, so a query raising
    out of this function would fail the whole request rather than the one
    spec it belongs to."""

    async def boom(*_args, **_kwargs):
        raise RuntimeError("this session is already running an operation")

    monkeypatch.setattr(evaluator.CacheService, "one_by_fields", boom)

    result = await evaluator.evaluate_model_with_cache(
        None, None, _model(_shared()), [], []
    )

    assert result.error is True
    assert "already running" in result.error_message


@pytest.mark.asyncio
async def test_placed_check_refuses_hybrid_model_landed_on_legacy_cuda_in_mixed_cluster(
    monkeypatch,
):
    """In a mixed CUDA 12.9 + CUDA 13.0 cluster, pre-placement evaluation sees
    CUDA 13.0 and passes, but if placement lands on CUDA 12.9 (e.g. via
    worker_selector or gpu_type_selector), post-placement verification must
    refuse the hybrid model."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )

    _patch_config(monkeypatch)
    worker_old = _worker(
        "nvidia",
        runtime_version="12.9",
        labels={"os": "linux", "arch": "amd64", "pool": "old"},
    )
    worker_new = _worker(
        "nvidia",
        runtime_version="13.0",
        labels={"os": "linux", "arch": "amd64", "pool": "new"},
    )
    model = _model(_local(), backend_version=None)
    candidate_old = ModelInstanceScheduleCandidate(
        worker=worker_old,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
    )
    candidate_new = ModelInstanceScheduleCandidate(
        worker=worker_new,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
    )

    # Placed on CUDA 12.9 -> resolves to 0.32.0 (LMCacheConnectorV1) -> refused.
    message = await evaluator._check_placed_vllm_local_kv_cache(
        model=model,
        cluster_workers=[worker_old, worker_new],
        candidate=candidate_old,
        candidates_by_role=None,
        backend_families={},
    )
    assert message is not None
    assert "cannot run with the local extended KV cache" in message

    # Placed on CUDA 13.0 -> resolves to 0.34.0 (SimpleCPUOffloadConnector) -> allowed.
    assert (
        await evaluator._check_placed_vllm_local_kv_cache(
            model=model,
            cluster_workers=[worker_old, worker_new],
            candidate=candidate_new,
            candidates_by_role=None,
            backend_families={},
        )
        is None
    )


@pytest.mark.asyncio
async def test_placed_check_refuses_prefix_caching_conflict_on_placed_cuda_13():
    """In a mixed CUDA 12.9 + CUDA 13.0 cluster with --no-enable-prefix-caching,
    placement onto CUDA 13.0 (0.34.0, SimpleCPUOffloadConnector) must be
    refused even though CUDA 12.9 exists elsewhere in the cluster."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )

    worker_old = _worker(
        "nvidia",
        runtime_version="12.9",
        labels={"os": "linux", "arch": "amd64"},
    )
    worker_new = _worker(
        "nvidia",
        runtime_version="13.0",
        labels={"os": "linux", "arch": "amd64"},
    )
    model = _model(_local(), backend_version=None)
    model.backend_parameters = ["--no-enable-prefix-caching"]
    candidate_new = ModelInstanceScheduleCandidate(
        worker=worker_new,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
    )

    message = await evaluator._check_placed_vllm_local_kv_cache(
        model=model,
        cluster_workers=[worker_old, worker_new],
        candidate=candidate_new,
        candidates_by_role=None,
        backend_families={},
    )
    assert message is not None
    assert "prefix caching" in message


@pytest.mark.asyncio
async def test_placed_check_narrows_mixed_device_subordinate_by_gpu_type_and_index(
    monkeypatch,
):
    """A subordinate worker holding both cuda:0 (12.9) and rocm:0 (7.2) must
    filter by (gpu_type, index) so an unselected rocm:0 does not mask the
    incompatible cuda:0 for a hybrid-attention model."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus

    _patch_config(monkeypatch)
    main_worker = Worker(
        id=1,
        name="worker-main",
        labels={"os": "linux", "arch": "amd64"},
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    vendor="nvidia",
                    type="cuda",
                    index=0,
                    name="GPU",
                    runtime_version="13.0",
                )
            ]
        ),
    )
    sub_worker = Worker(
        id=2,
        name="worker-sub",
        labels={"os": "linux", "arch": "amd64"},
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    vendor="nvidia",
                    type="cuda",
                    index=0,
                    name="GPU",
                    runtime_version="12.9",
                ),
                GPUDeviceStatus(
                    vendor="amd",
                    type="rocm",
                    index=0,
                    name="GPU",
                    runtime_version="7.2",
                ),
            ]
        ),
    )
    model = _model(_local(), backend_version=None)
    candidate = ModelInstanceScheduleCandidate(
        worker=main_worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_type="cuda",
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
            )
        ],
    )

    message = await evaluator._check_placed_vllm_local_kv_cache(
        model=model,
        cluster_workers=[main_worker, sub_worker],
        candidate=candidate,
        candidates_by_role=None,
        backend_families={},
    )
    assert message is not None
    assert "cannot run with the local extended KV cache" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_parameters, backend_version, blocked",
    [
        # Dual-node Ascend 910B (1 card each): 0.32.0 defaults to Ray -> auto PP=2.
        (None, "0.32.0", True),
        # Explicit Ray executor with no explicit tp/pp/dp -> auto PP=2.
        (["--distributed-executor-backend", "ray"], "0.32.0", True),
        # Explicit MP on 2x1 cards with no parallelism flags derives DP=2, PP=1.
        (["--distributed-executor-backend", "mp"], "0.32.0", False),
        # Underscore alias and last-wins executor precedence match worker behavior.
        (["--distributed_executor_backend=mp"], "0.32.0", False),
        (
            [
                "--distributed-executor-backend",
                "ray",
                "--distributed-executor-backend",
                "mp",
            ],
            "0.32.0",
            False,
        ),
        (
            [
                "--distributed-executor-backend",
                "mp",
                "--distributed-executor-backend",
                "ray",
            ],
            "0.32.0",
            True,
        ),
        # Explicit TP=2 (hyphen or underscore) skips auto PP -> PP=1.
        (["--tensor-parallel-size", "2"], "0.32.0", False),
        (["--tensor_parallel_size=2"], "0.32.0", False),
        # Version >= 0.33.0 allows auto PP=2.
        (None, "0.33.0", False),
    ],
)
async def test_placed_check_enforces_auto_derived_multinode_pp(
    backend_parameters, backend_version, blocked
):
    """Multi-node placements that auto-derive PP > 1 without explicit --pp
    must enforce the vLLM >= 0.33.0 PP safety floor in post-placement checks."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus

    def _ascend_worker(wid: int) -> Worker:
        return Worker(
            id=wid,
            name=f"worker-{wid}",
            labels={"os": "linux", "arch": "arm64"},
            status=WorkerStatus(
                gpu_devices=[
                    GPUDeviceStatus(
                        vendor="ascend",
                        type="cann",
                        index=0,
                        name="Ascend910B3",
                        arch_family="Ascend910B3",
                        runtime_version="9.2",
                    )
                ]
            ),
        )

    w1, w2 = _ascend_worker(1), _ascend_worker(2)
    model = _model(_local(), backend_version=backend_version)
    model.backend_parameters = backend_parameters
    candidate = ModelInstanceScheduleCandidate(
        worker=w1,
        gpu_type="cann",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_type="cann",
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
            )
        ],
    )

    message = await evaluator._check_placed_vllm_local_kv_cache(
        model=model,
        cluster_workers=[w1, w2],
        candidate=candidate,
        candidates_by_role=None,
        backend_families={},
    )
    if blocked:
        assert message is not None
        assert "0.33.0" in message
    else:
        assert message is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vendor, gpu_type, arch, backend_version, run_command, backend_parameters, expected",
    [
        # Prefix caching disabled via run_command on CUDA 0.33.0 -> blocked.
        (
            "nvidia",
            "cuda",
            None,
            "0.33.0",
            "vllm serve {{model_path}} --no-enable-prefix-caching",
            None,
            "prefix caching",
        ),
        # User backend_parameters re-enabling prefix caching wins (last-wins).
        (
            "nvidia",
            "cuda",
            None,
            "0.33.0",
            "vllm serve {{model_path}} --no-enable-prefix-caching",
            ["--enable-prefix-caching"],
            None,
        ),
        # Explicit PP=2 in run_command on Ascend 0.32.0 (2 cards, TP=1) -> blocked.
        (
            "ascend",
            "cann",
            "Ascend910B3",
            "0.32.0",
            "vllm serve {{model_path}} --pipeline-parallel-size=2",
            ["--tensor-parallel-size", "1"],
            "0.33.0",
        ),
        # User backend_parameters overriding run_command PP=2 to PP=1 wins.
        (
            "ascend",
            "cann",
            "Ascend910B3",
            "0.32.0",
            "vllm serve {{model_path}} --pipeline-parallel-size=2",
            ["--tensor-parallel-size", "2", "--pipeline-parallel-size", "1"],
            None,
        ),
    ],
)
async def test_placed_check_inspects_run_command_with_user_last_wins(
    vendor,
    gpu_type,
    arch,
    backend_version,
    run_command,
    backend_parameters,
    expected,
):
    """Startup flags inside run_command must be checked alongside
    backend_parameters in worker launch order (user params win last)."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus

    worker = Worker(
        id=1,
        name="worker-1",
        labels={"os": "linux", "arch": "amd64"},
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    vendor=vendor,
                    type=gpu_type,
                    index=i,
                    name=arch or "GPU",
                    arch_family=arch,
                )
                for i in range(2)
            ]
        ),
    )
    model = _model(_local(), backend_version=backend_version)
    model.run_command = run_command
    model.backend_parameters = backend_parameters
    candidate = ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_type=gpu_type,
        gpu_indexes=[0, 1],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9, 1: 10**9}),
    )

    message = await evaluator._check_placed_vllm_local_kv_cache(
        model=model,
        cluster_workers=[worker],
        candidate=candidate,
        candidates_by_role=None,
        backend_families={},
    )
    if expected is None:
        assert message is None
    else:
        assert message is not None
        assert expected in message


def test_narrow_worker_gpus_prefers_strict_intersection_then_index_fallback():
    """Strict (gpu_type, index) intersection isolates same-index devices of
    another type, while a mismatched type falls back to index rather than
    exposing unselected devices of gpu_type."""
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus

    worker = Worker(
        id=1,
        name="worker-1",
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(vendor="nvidia", type="cuda", index=0, name="A100"),
                GPUDeviceStatus(vendor="amd", type="rocm", index=0, name="MI300"),
                GPUDeviceStatus(vendor="amd", type="rocm", index=2, name="MI300"),
            ]
        ),
    )

    exact = evaluator._narrow_worker_gpus(worker, [0], "cuda")
    assert [(g.type, g.index) for g in exact.status.gpu_devices] == [("cuda", 0)]

    fallback = evaluator._narrow_worker_gpus(worker, [2], "cuda")
    assert [(g.type, g.index) for g in fallback.status.gpu_devices] == [("rocm", 2)]


def test_candidate_has_pipeline_parallel_respects_epd_extra_arguments():
    """EPD deployments fold entrypoint/run_command args into parallelism
    detection, matching vllm._build_command_args."""
    from gpustack.policies.base import (
        ComputedResourceClaim,
        ModelInstanceScheduleCandidate,
    )
    from gpustack.schemas.models import (
        DisaggregationSpec,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus

    def _ascend_worker(wid: int) -> Worker:
        return Worker(
            id=wid,
            name=f"worker-{wid}",
            labels={"os": "linux", "arch": "arm64"},
            status=WorkerStatus(
                gpu_devices=[
                    GPUDeviceStatus(
                        vendor="ascend",
                        type="cann",
                        index=0,
                        name="Ascend910B3",
                        arch_family="Ascend910B3",
                    )
                ]
            ),
        )

    w1, w2 = _ascend_worker(1), _ascend_worker(2)
    candidate = ModelInstanceScheduleCandidate(
        worker=w1,
        gpu_type="cann",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_type="cann",
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 10**9}),
            )
        ],
    )
    epd_model = _model(_local(), backend_version="0.32.0")
    epd_model.backend_parameters = ["--distributed-executor-backend", "ray"]
    epd_model.disaggregation = DisaggregationSpec(mode="vllm-nixl", topology="epd")

    assert (
        evaluator._candidate_has_pipeline_parallel(
            epd_model,
            candidate,
            [w1, w2],
            extra_arguments=["--tensor-parallel-size", "2"],
        )
        is False
    )
    assert (
        evaluator._candidate_has_pipeline_parallel(
            epd_model,
            candidate,
            [w1, w2],
            extra_arguments=None,
        )
        is True
    )
