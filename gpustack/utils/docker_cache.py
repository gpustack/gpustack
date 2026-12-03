"""Shared placement and transfer facts for cache services on Docker slice Workers."""

from gpustack_runtime.envs import to_bool

from gpustack.schemas.cache_providers import CUSTOM_VERSION, CacheProviderSourceEnum

DOCKER_CACHE_TRANSFER_LABEL = "gpustack.ai/lmcache-host-transfer"
DOCKER_CACHE_HOST_TRANSFER = "engine_driven"
DOCKER_CACHE_LOOPBACK = "127.0.0.1"


def cache_component_needs_gpu(provider, component: str) -> bool:
    spec = provider.get_component(component) if provider else None
    return spec is None or spec.gpu_access


def supports_docker_cache_host_transfer(service, provider, component: str) -> bool:
    """Use the built-in socket transport on node-local, managed LMCache servers."""
    return (
        provider is not None
        and provider.name == "LMCache"
        and provider.source == CacheProviderSourceEnum.BUILT_IN
        and service.provider_version != CUSTOM_VERSION
        and component == "server"
        and not to_bool(
            str(
                ((service.config.fields if service.config else None) or {}).get(
                    "enable_p2p"
                )
            )
        )
    )


def worker_has_docker_cache_pool(worker) -> bool:
    status = getattr(worker, "status", None)
    return bool(getattr(status, "docker_slice_cache_pool", False)) or any(
        getattr(device, "docker_slice_supported", False)
        for device in (getattr(status, "gpu_devices", None) or [])
    )
