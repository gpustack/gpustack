"""Offline tests for the Fluence cluster create/update rules.

No database and no network: the checks operate on the request models plus the
cluster row the caller is editing.
"""

from unittest.mock import MagicMock

import pytest

import gpustack.routes.clusters as clusters
from gpustack.api.exceptions import InvalidException
from gpustack.routes.clusters import apply_fluence_defaults, create_update_check
from gpustack.schemas.clusters import (
    Cluster,
    ClusterCreate,
    ClusterProvider,
    ClusterUpdate,
    CloudOptions,
    Volume,
    WorkerPoolCreate,
)
from gpustack.schemas.config import (
    ModelInstanceProxyModeEnum,
    PredefinedConfigNoDefaults,
)


@pytest.fixture
def server_config(monkeypatch):
    """Server-level settings the checks read, with nothing configured."""
    cfg = MagicMock()
    cfg.server_external_url = "https://gpustack.test"
    cfg.system_default_container_registry = None
    cfg.image_name_override = None
    monkeypatch.setattr(clusters, "get_global_config", lambda: cfg)
    return cfg


def test_provider_is_a_cluster_provider():
    assert ClusterProvider("Fluence") is ClusterProvider.Fluence


def test_create_defaults_proxy_mode_to_tunnel():
    """A VM's host and ports are known only once it runs, so tunnel is the safe default."""
    request = ClusterCreate(name="c", provider=ClusterProvider.Fluence, credential_id=1)

    apply_fluence_defaults(request)

    assert request.worker_config.proxy_mode is ModelInstanceProxyModeEnum.TUNNEL


def test_create_fills_only_an_empty_proxy_mode():
    request = ClusterCreate(
        name="c",
        provider=ClusterProvider.Fluence,
        credential_id=1,
        worker_config={"proxy_mode": "direct"},
    )

    apply_fluence_defaults(request)

    assert request.worker_config.proxy_mode is ModelInstanceProxyModeEnum.DIRECT


def test_update_without_worker_config_is_left_alone():
    request = ClusterUpdate(name="renamed")

    apply_fluence_defaults(request, existing=Cluster(name="c"))

    assert request.worker_config is None
    assert "worker_config" not in request.model_fields_set


def test_update_keeps_the_stored_proxy_mode():
    stored = Cluster(
        name="c",
        worker_config=PredefinedConfigNoDefaults(
            proxy_mode=ModelInstanceProxyModeEnum.WORKER
        ),
    )
    request = ClusterUpdate(name="c", worker_config={"debug": True})

    apply_fluence_defaults(request, existing=stored)

    assert request.worker_config.proxy_mode is ModelInstanceProxyModeEnum.WORKER


def test_create_update_check_applies_the_defaults_without_a_registry(server_config):
    """Nothing here claims Docker Hub is unreachable, so no registry is demanded."""
    request = ClusterCreate(name="c", provider=ClusterProvider.Fluence, credential_id=1)

    create_update_check(ClusterProvider.Fluence, request)

    assert request.worker_config.proxy_mode is ModelInstanceProxyModeEnum.TUNNEL
    assert request.system_default_container_registry is None


@pytest.mark.parametrize(
    "provider", [ClusterProvider.Docker, ClusterProvider.DigitalOcean]
)
def test_other_providers_do_not_get_the_fluence_default(server_config, provider):
    request = ClusterCreate(name="c", provider=provider, credential_id=1)

    create_update_check(provider, request)

    assert (
        request.worker_config is None
        or request.worker_config.proxy_mode is not ModelInstanceProxyModeEnum.TUNNEL
    )


def _pool(volumes):
    return WorkerPoolCreate(
        name="p",
        instance_type="offer",
        os_image="ubuntu-22.04",
        image_name="img",
        cloud_options=CloudOptions(volumes=volumes),
    )


def test_fluence_pool_with_volumes_is_refused_before_anything_is_rented():
    with pytest.raises(InvalidException) as caught:
        clusters._reject_unsupported_pool_volumes(
            ClusterProvider.Fluence, _pool([Volume(size_gb=10)]).cloud_options
        )

    assert "volumes" in caught.value.message


@pytest.mark.parametrize("volumes", [None, []])
def test_fluence_pool_without_volumes_is_accepted(volumes):
    clusters._reject_unsupported_pool_volumes(
        ClusterProvider.Fluence, _pool(volumes).cloud_options
    )
    clusters._reject_unsupported_pool_volumes(ClusterProvider.Fluence, None)


def test_other_providers_keep_their_volumes():
    clusters._reject_unsupported_pool_volumes(
        ClusterProvider.DigitalOcean, _pool([Volume(size_gb=10)]).cloud_options
    )
